"""Voice activity detection.

Two backends:

- energy: dependency-free, frame RMS with a relative dB floor. It runs on any
  machine and finds cut points well enough to chunk on.
- silero: faster-whisper's ONNX VAD, for noisy lecture recordings with
  background murmur. It loads lazily so its runtime is not a hard dependency.

Callers use the VAD output for two things: skipping silence, and giving the
chunk planner cut points so it never slices through the middle of a word.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lecturetron.config.settings import VADConfig
from lecturetron.errors import AudioError
from lecturetron.logging_setup import get_logger

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

__all__ = [
    "SpeechRegion",
    "VADResult",
    "detect_speech",
    "energy_profile",
    "merge_regions",
]

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SpeechRegion:
    start: float
    end: float
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(slots=True)
class VADResult:
    regions: list[SpeechRegion] = field(default_factory=list)
    total_duration: float = 0.0
    backend: str = "energy"
    silence_ratio: float = 1.0

    @property
    def speech_duration(self) -> float:
        return sum(r.duration for r in self.regions)

    @property
    def is_empty(self) -> bool:
        return not self.regions

    def spans(self) -> list[tuple[float, float]]:
        return [(r.start, r.end) for r in self.regions]

    def coverage(self, start: float, end: float) -> float:
        """Fraction of [start, end) covered by speech."""
        span = max(1e-9, end - start)
        covered = 0.0
        for region in self.regions:
            covered += max(0.0, min(end, region.end) - max(start, region.start))
        return min(1.0, covered / span)


def merge_regions(
    regions: Iterable[SpeechRegion],
    *,
    min_gap: float = 0.0,
    pad: float = 0.0,
) -> list[SpeechRegion]:
    """Merge touching/overlapping regions, optionally padding each side."""
    ordered = sorted(regions, key=lambda r: r.start)
    if not ordered:
        return []

    out: list[SpeechRegion] = []
    current_start, current_end, confidence = ordered[0].start, ordered[0].end, ordered[0].confidence

    for region in ordered[1:]:
        if region.start <= current_end + min_gap:
            current_end = max(current_end, region.end)
            confidence = max(confidence, region.confidence)
        else:
            out.append(_padded(current_start, current_end, pad, confidence))
            current_start, current_end, confidence = region.start, region.end, region.confidence

    out.append(_padded(current_start, current_end, pad, confidence))
    return [r for r in out if r.duration > 0.0]


def _padded(start: float, end: float, pad: float, confidence: float) -> SpeechRegion:
    return SpeechRegion(start=max(0.0, start - pad), end=end + pad, confidence=confidence)


# ---------------------------------------------------------------------------
# energy backend
# ---------------------------------------------------------------------------
def energy_profile(
    samples: np.ndarray,
    sample_rate: int,
    window_ms: int = 30,
) -> tuple[np.ndarray, int]:
    """Frame RMS in dBFS. Returns (rms_db, frame_length_in_samples)."""
    import numpy as np

    if sample_rate <= 0 or window_ms <= 0:
        raise AudioError("VAD sample_rate and window_ms must be positive")
    frame = max(1, round(sample_rate * window_ms / 1000.0))
    # A block of more than one channel is flattened first. The slice counted
    # the rows, so the reshape could not fit.
    flat = samples.reshape(-1) if samples.ndim > 1 else samples
    count = flat.size // frame
    if count == 0:
        return np.empty(0, dtype="float32"), frame
    trimmed = flat[: count * frame].reshape(count, frame)
    rms = np.sqrt(np.mean(np.square(trimmed), axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-12), frame


def _energy_regions(
    samples: np.ndarray,
    sample_rate: int,
    cfg: VADConfig,
    total_duration: float,
) -> VADResult:

    db, frame = energy_profile(samples, sample_rate, cfg.window_ms)
    return _regions_from_profile(db, frame, sample_rate, cfg, total_duration)


def _regions_from_profile(
    db: np.ndarray,
    frame: int,
    sample_rate: int,
    cfg: VADConfig,
    total_duration: float,
) -> VADResult:
    """Turn a frame energy profile into speech regions."""
    peak = float(db.max()) if db.size else 0.0
    threshold = max(cfg.energy_floor_db, peak - cfg.energy_rel_db)
    voiced = db > threshold

    regions = _frame_flags_to_regions(
        voiced,
        sample_rate=sample_rate,
        frame=frame,
        total_duration=total_duration,
        min_speech=cfg.min_speech_ms / 1000.0,
        min_silence=cfg.min_silence_ms / 1000.0,
        pad=cfg.speech_pad_ms / 1000.0,
        max_speech=cfg.max_speech_s,
    )
    speech = sum(r.duration for r in regions)
    return VADResult(
        regions=regions,
        total_duration=total_duration,
        backend="energy",
        silence_ratio=1.0 - (speech / max(1e-9, total_duration)),
    )


def _energy_profile_from_store(
    store: Any,
    sample_rate: int,
    window_ms: int,
) -> tuple[np.ndarray, int]:
    """Frame RMS in dBFS, read one block at a time.

    Loading a three-hour file whole cost 1.4 GB, and the frames are all the
    VAD needs. The blocks hold whole frames, so the profile matches the
    in-memory path sample for sample.
    """
    import numpy as np

    frame = max(1, round(sample_rate * window_ms / 1000.0))
    # A block of whole frames keeps every frame boundary on a block boundary.
    block_frames = max(1, (1 << 20) // frame)
    block_seconds = block_frames * frame / sample_rate

    levels: list[np.ndarray] = []
    pending = np.empty(0, dtype="float32")
    for _offset, block in store.iter_blocks(block_seconds):
        if pending.size:
            block = np.concatenate((pending, block))
        usable = (block.size // frame) * frame
        if usable:
            trimmed = block[:usable].reshape(-1, frame)
            rms = np.sqrt(np.mean(np.square(trimmed), axis=1) + 1e-12)
            levels.append(20.0 * np.log10(rms + 1e-12))
        pending = block[usable:].copy()

    if levels:
        return np.concatenate(levels), frame
    return np.empty(0, dtype="float32"), frame


def _frame_flags_to_regions(
    flags: np.ndarray,
    *,
    sample_rate: int,
    frame: int,
    total_duration: float,
    min_speech: float,
    min_silence: float,
    pad: float,
    max_speech: float,
) -> list[SpeechRegion]:
    import numpy as np

    if flags.size == 0:
        return []

    frame_seconds = frame / sample_rate

    padded = np.concatenate(([False], flags.astype(bool), [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    raw: list[SpeechRegion] = []
    for s_i, e_i in zip(changes[0::2], changes[1::2], strict=True):
        start = max(0.0, float(s_i) * frame_seconds)
        end = float(e_i) * frame_seconds
        if total_duration:
            end = min(end, total_duration)
        if end > start:
            raw.append(SpeechRegion(start=start, end=end))

    # Order matters: bridge short gaps before dropping short regions, otherwise a
    # syllable-rate signal (each voiced burst runs about 100 ms) gets discarded
    # instead of reading as continuous speech.
    bridged = merge_regions(raw, min_gap=min_silence, pad=0.0)

    out: list[SpeechRegion] = []
    for region in bridged:
        if region.duration < min_speech:
            continue
        start, end = region.start - pad, region.end + pad
        start = max(0.0, start)
        if total_duration:
            end = min(end, total_duration)
        while end - start > max_speech:
            out.append(SpeechRegion(start=start, end=start + max_speech))
            start += max_speech
        if end > start:
            out.append(SpeechRegion(start=start, end=end))
    return out


# ---------------------------------------------------------------------------
# silero backend
# ---------------------------------------------------------------------------
_SILERO_API: Any = None
_SILERO_FAILED = False


def _load_silero() -> Any:
    global _SILERO_API, _SILERO_FAILED
    if _SILERO_API is not None or _SILERO_FAILED:
        return _SILERO_API
    try:  # pragma: no cover - depends on optional downloads
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        _SILERO_API = (VadOptions, get_speech_timestamps)
    except Exception as exc:
        log.warning("silero VAD unavailable (%s); using energy VAD", exc)
        _SILERO_FAILED = True
    return _SILERO_API


def _silero_regions(
    path: str,
    cfg: VADConfig,
    total_duration: float,
) -> VADResult | None:
    loaded = _load_silero()
    if loaded is None:
        return None
    options_type, get_timestamps = loaded
    try:
        from lecturetron.audio.io import load_audio

        # faster-whisper's get_speech_timestamps() loads and caches its own ONNX
        # model, and it wants mono samples at 16 kHz rather than a file path.
        vad_rate = 16_000
        samples = load_audio(path, sample_rate=vad_rate, mono=True)
        timestamps = get_timestamps(
            audio=samples,
            vad_options=options_type(
                threshold=cfg.threshold,
                min_speech_duration_ms=cfg.min_speech_ms,
                min_silence_duration_ms=cfg.min_silence_ms,
                speech_pad_ms=cfg.speech_pad_ms,
                max_speech_duration_s=cfg.max_speech_s,
            ),
            sampling_rate=vad_rate,
        )
    except Exception as exc:
        log.warning("silero VAD failed (%s); using energy VAD", exc)
        return None

    regions = [SpeechRegion(t["start"] / vad_rate, t["end"] / vad_rate) for t in timestamps]
    regions = merge_regions(regions, min_gap=cfg.min_silence_ms / 1000.0)
    speech = sum(r.duration for r in regions)
    return VADResult(
        regions=regions,
        total_duration=total_duration,
        backend="silero",
        silence_ratio=1.0 - (speech / max(1e-9, total_duration)),
    )


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def detect_speech(
    source: np.ndarray | str | Path,
    sample_rate: int = 16_000,
    cfg: VADConfig | None = None,
    total_duration: float | None = None,
) -> VADResult:
    """Find speech regions in a numpy block or an audio file path."""
    if sample_rate <= 0:
        raise AudioError("VAD sample_rate must be positive")
    cfg = cfg or VADConfig()
    duration = total_duration or 0.0

    if cfg.backend == "none":
        if duration <= 0:
            msg = "VAD backend 'none' requires a known total_duration"
            raise AudioError(msg)
        return VADResult(
            regions=[SpeechRegion(0.0, duration)],
            total_duration=duration,
            backend="none",
            silence_ratio=0.0,
        )

    if isinstance(source, (str, Path)):
        result = _silero_regions(str(source), cfg, duration) if cfg.backend == "silero" else None
        if result is not None:
            return result

        from lecturetron.audio.io import AudioStore, load_audio

        path = Path(source)
        # The prepared audio already sits at the target rate, so the frames
        # can be read one block at a time instead of holding the whole file.
        store = AudioStore(path, sample_rate=sample_rate, memory_threshold_s=0.0)
        if store.info.sample_rate == sample_rate:
            db, frame = _energy_profile_from_store(store, sample_rate, cfg.window_ms)
            span = duration or store.duration
            return _regions_from_profile(db, frame, sample_rate, cfg, span)
        samples = load_audio(path, sample_rate=sample_rate, mono=True)
    else:
        samples = source

    duration = duration or float(samples.size) / sample_rate
    return _energy_regions(samples, sample_rate, cfg, duration)
