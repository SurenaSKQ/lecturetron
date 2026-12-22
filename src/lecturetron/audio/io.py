"""Audio I/O.

Everything downstream assumes mono, 16 kHz, float32 samples in [-1, 1]. This
module is the only place allowed to touch the filesystem for audio.

An hour-long file loads whole only when it is already 16 kHz mono wav.
Otherwise it streams and slices, so peak memory stays in the tens of MB even
for multi-hour lectures.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lecturetron.errors import AudioError
from lecturetron.logging_setup import get_logger
from lecturetron.types import MediaInfo, TimeSpan

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

__all__ = [
    "AudioStore",
    "decode_to_wav",
    "load_audio",
    "probe",
    "read_slice",
    "resample_for",
    "to_mono_16k",
    "waveform_peaks",
    "write_wav",
]

log = get_logger(__name__)

_FFMPEG_FORMATS = {
    ".m4a",
    ".mp4",
    ".aac",
    ".mp3",
    ".mov",
    ".mkv",
    ".webm",
    ".ogg",
    ".opus",
    ".flac",
    ".wma",
    ".avi",
    ".amr",
    ".3gp",
    ".amr-wb",
    ".caf",
    ".au",
}
_STREAM_COPY_EXT = {".m4a": ".m4a", ".mp4": ".mp4", ".aac": ".aac", ".mp3": ".mp3"}


# ---------------------------------------------------------------------------
# probing
# ---------------------------------------------------------------------------
def probe(path: str | Path, ffprobe_binary: str = "ffprobe") -> MediaInfo:
    """Read duration / rate / channels / codec without decoding the payload."""
    p = Path(path)
    if not p.is_file():
        msg = f"audio file not found: {p}"
        raise AudioError(msg)

    # Prefer in-process decoding: soundfile reads wav/flac/ogg/opus, so the
    # common cases need no external binary. ffprobe is the fallback for
    # containers only it understands (m4a, mp3, mkv, ...).
    native = _probe_soundfile(p)
    if native is not None:
        log.debug("probed %s via soundfile", p.name)
        return native

    return _probe_ffprobe(p, ffprobe_binary)


def _probe_soundfile(path: Path) -> MediaInfo | None:
    """Read container metadata without decoding, when soundfile can."""
    try:
        import soundfile as sf
    except ImportError:
        return _probe_wav(path) if path.suffix.lower() in {".wav", ".wave"} else None

    try:
        info = sf.info(str(path))
    except Exception:
        return _probe_wav(path) if path.suffix.lower() in {".wav", ".wave"} else None

    if not info.frames or not info.samplerate:
        return None
    return MediaInfo(
        path=str(path),
        duration=info.frames / float(info.samplerate),
        sample_rate=info.samplerate,
        channels=info.channels,
        codec=str(info.format),
        size_bytes=path.stat().st_size,
        container=str(info.format),
    )


def _probe_wav(path: Path) -> MediaInfo:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate() or 1
        return MediaInfo(
            path=str(path),
            duration=frames / float(rate),
            sample_rate=rate,
            channels=wf.getnchannels(),
            codec=f"pcm_s{wf.getsampwidth() * 8}",
            size_bytes=path.stat().st_size,
            container="wav",
        )


def _probe_ffprobe(path: Path, ffprobe_binary: str) -> MediaInfo:
    exe = shutil.which(ffprobe_binary)
    if exe is None:
        if path.suffix.lower() in _FFMPEG_FORMATS:
            msg = (
                f"cannot read {path.name}: {ffprobe_binary} is not on PATH. "
                "Install ffmpeg, or use WAV/FLAC input."
            )
            raise AudioError(msg)
        raise AudioError(f"cannot read {path.name}")

    cmd = [
        exe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired as exc:
        msg = f"ffprobe timed out on {path.name}"
        raise AudioError(msg) from exc
    except OSError as exc:
        raise AudioError(f"could not run ffprobe: {exc}") from exc

    if proc.returncode != 0:
        msg = f"ffprobe failed on {path.name}: {proc.stderr.strip()[:400]}"
        raise AudioError(msg)

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        msg = f"ffprobe returned invalid JSON for {path.name}"
        raise AudioError(msg) from exc

    streams = payload.get("streams") or []
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio is None:
        msg = f"{path.name} has no audio stream"
        raise AudioError(msg)

    fmt = payload.get("format") or {}
    duration = _to_float(fmt.get("duration")) or _to_float(audio.get("duration")) or 0.0

    return MediaInfo(
        path=str(path),
        duration=duration,
        sample_rate=int(_to_float(audio.get("sample_rate")) or 0),
        channels=int(audio.get("channels") or 0),
        codec=str(audio.get("codec_name") or "unknown"),
        size_bytes=int(_to_float(fmt.get("size")) or path.stat().st_size),
        container=str(fmt.get("format_name") or path.suffix.lstrip(".")),
    )


def _to_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    # NaN is the only float that differs from itself
    return None if out != out else out


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------
def decode_to_wav(
    src: str | Path,
    dst: str | Path,
    *,
    sample_rate: int = 16_000,
    channels: int = 1,
    ffmpeg_binary: str = "ffmpeg",
    sample_fmt: str = "s16le",
    extra_args: list[str] | None = None,
    overwrite: bool = True,
) -> Path:
    """Normalize any input into a PCM wav usable by soundfile."""
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if dst_p.exists() and not overwrite:
        log.debug("reusing existing decode %s", dst_p)
        return dst_p

    exe = shutil.which(ffmpeg_binary)
    if exe is None:
        if src_p.suffix.lower() == ".wav":
            return _copy_wav_that_already_matches(
                src_p, dst_p, sample_rate, channels, ffmpeg_binary
            )
        msg = f"{ffmpeg_binary} not found on PATH; cannot decode {src_p.name}"
        raise AudioError(msg)

    # The decode lands in a scratch file and is renamed into place, so a
    # reader never sees a half-written wav. The plan view and a live run can
    # prepare the same project at the same time. The scratch keeps the
    # suffix, because ffmpeg reads the format from it.
    scratch = dst_p.with_name(f"{dst_p.stem}.part{dst_p.suffix}")
    cmd = [
        exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(src_p),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_" + sample_fmt,
        str(scratch),
    ]
    if extra_args:
        cmd[1:1] = extra_args

    log.info("decoding %s -> %s (%s Hz, %s ch)", src_p.name, dst_p.name, sample_rate, channels)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3 * 3600, check=False)
    except subprocess.TimeoutExpired as exc:
        scratch.unlink(missing_ok=True)
        msg = f"ffmpeg timed out decoding {src_p.name}"
        raise AudioError(msg) from exc
    except OSError as exc:
        scratch.unlink(missing_ok=True)
        # A binary that exists but cannot run gives a raw OSError otherwise.
        msg = f"could not run {ffmpeg_binary}: {exc}"
        raise AudioError(msg) from exc

    if proc.returncode != 0 or not scratch.is_file():
        scratch.unlink(missing_ok=True)
        msg = f"ffmpeg failed to decode {src_p.name}: {proc.stderr.strip()[:600]}"
        raise AudioError(msg)
    os.replace(scratch, dst_p)
    return dst_p


def _copy_wav_that_already_matches(
    src_p: Path,
    dst_p: Path,
    sample_rate: int,
    channels: int,
    ffmpeg_binary: str,
) -> Path:
    """Copy a wav that already has the target format, or refuse.

    A byte-for-byte copy used to stand in for a conversion, so a 48 kHz
    stereo source reached the planner as if it were 16 kHz mono, and the
    chunk boundaries landed in the wrong place.
    """
    try:
        info = probe(src_p)
    except AudioError as exc:
        msg = f"could not read {src_p.name}: {exc}"
        raise AudioError(msg) from exc

    if info.sample_rate != sample_rate or info.channels != channels:
        if info.channels != channels:
            msg = (
                f"{ffmpeg_binary} not found on PATH and {src_p.name} is "
                f"{info.sample_rate} Hz {info.channels} ch, while the run needs "
                f"{sample_rate} Hz {channels} ch. Install ffmpeg, or use a source "
                "that already matches."
            )
            raise AudioError(msg)
        try:
            import numpy as np
            import soundfile as sf

            data, rate = sf.read(str(src_p), dtype="float32", always_2d=True)
            if rate != sample_rate:
                data = _resample(data, int(rate), sample_rate)
            scratch = dst_p.with_name(f"{dst_p.stem}.part{dst_p.suffix}")
            sf.write(str(scratch), np.clip(data, -1.0, 1.0), sample_rate, subtype="PCM_16")
            os.replace(scratch, dst_p)
            return dst_p
        except (ImportError, OSError, ValueError) as exc:
            msg = (
                f"{ffmpeg_binary} not found on PATH and {src_p.name} is "
                f"{info.sample_rate} Hz {info.channels} ch, while the run needs "
                f"{sample_rate} Hz {channels} ch. Install ffmpeg, or use a source "
                "that already matches."
            )
            raise AudioError(msg) from exc

    scratch = dst_p.with_name(f"{dst_p.stem}.part{dst_p.suffix}")
    shutil.copy2(src_p, scratch)
    os.replace(scratch, dst_p)
    return dst_p


def load_audio(
    path: str | Path,
    *,
    sample_rate: int = 16_000,
    mono: bool = True,
    offset: float = 0.0,
    duration: float | None = None,
) -> np.ndarray:
    """Load (a slice of) an audio file as float32.

    offset and duration are in seconds. Slicing runs inside the decode, so
    asking for 30 s out of a 3 h file does not read 3 h into memory.
    """
    try:
        import numpy as np
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover - optional extra
        msg = "audio support needs `pip install 'lecturetron[audio]'` (numpy + soundfile)"
        raise AudioError(msg) from exc

    p = Path(path)
    if not p.is_file():
        msg = f"audio file not found: {p}"
        raise AudioError(msg)

    # The read counts the frames of the file, so the slice has to be computed
    # in the rate of the file and not in the rate of the target. A 48 kHz
    # source read at 16 kHz started at a third of the offset it was asked for
    # and returned a third of the duration.
    try:
        native_rate = int(sf.info(str(p)).samplerate)
    except Exception as exc:
        msg = f"could not read audio from {p.name}: {exc}"
        raise AudioError(msg) from exc

    frames = -1
    start_frame = 0
    crop_start = 0
    crop_frames: int | None = None
    if duration is not None:
        requested_frames = max(1, round(duration * sample_rate))
        if native_rate != sample_rate:
            # Resampling a short slice independently changes its filter edges
            # compared with resampling the full recording and then slicing.
            # Read a bounded context around the request, resample that block,
            # and crop the requested target-rate interval afterwards.
            context = 1.0
            context_start = max(0.0, offset - context)
            start_frame = max(0, round(context_start * native_rate))
            end_frame = round((offset + duration + context) * native_rate)
            frames = max(1, end_frame - start_frame)
            crop_start = max(0, round((offset - start_frame / native_rate) * sample_rate))
            crop_frames = requested_frames
        else:
            frames = max(1, round(duration * native_rate))
            start_frame = max(0, round(offset * native_rate))
    elif offset:
        start_frame = max(0, round(offset * native_rate))

    try:
        data, rate = sf.read(
            str(p),
            dtype="float32",
            always_2d=True,
            start=int(start_frame),
            frames=frames,
        )
    except Exception as exc:
        msg = f"could not read audio from {p.name}: {exc}"
        raise AudioError(msg) from exc

    if rate != sample_rate:
        data = _resample(data, rate, sample_rate)
        if crop_frames is not None:
            data = data[crop_start : crop_start + crop_frames]
    if mono and data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    return np.ascontiguousarray(data, dtype="float32").reshape(-1)


def _resample(data: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Deterministically resample a block with linear interpolation.

    The sample grid uses source-rate coordinates directly, so a slice and the
    corresponding range of a full-file resample produce identical samples.
    """
    import numpy as np

    if src_rate == dst_rate or data.size == 0:
        return data
    n_out = round(data.shape[0] * dst_rate / src_rate)
    source_positions = np.arange(n_out, dtype="float64") * src_rate / dst_rate
    source_grid = np.arange(data.shape[0], dtype="float64")
    channels = [
        np.interp(source_positions, source_grid, data[:, channel])
        for channel in range(data.shape[1])
    ]
    return np.stack(channels, axis=1).astype("float32")


def to_mono_16k(
    path: str | Path,
    *,
    sample_rate: int = 16_000,
    target: str | Path | None = None,
    ffmpeg_binary: str = "ffmpeg",
) -> Path:
    """Ensure a 16 kHz mono wav exists for path and return its path."""
    src = Path(path)
    if target is not None:
        dst = Path(target)
    elif src.suffix.lower() == ".wav":
        dst = src.with_name(f"{src.stem}.16k-mono.wav")
    else:
        dst = src.with_name(f"{src.stem}.16k-mono.wav")

    if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst

    if src.suffix.lower() == ".wav":
        info = probe(src)
        if info.sample_rate == sample_rate and info.channels == 1:
            if src != dst:
                shutil.copy2(src, dst)
            return dst

    return decode_to_wav(src, dst, sample_rate=sample_rate, channels=1, ffmpeg_binary=ffmpeg_binary)


def resample_for(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample a mono float32 block to a backend's native rate.

    Callers pass the backend's own rate: VibeVoice wants 24 kHz, most others
    16 kHz.
    """
    import numpy as np

    if src_rate == dst_rate:
        return np.asarray(audio, dtype="float32").reshape(-1)
    return _resample(np.asarray(audio, dtype="float32").reshape(-1, 1), src_rate, dst_rate).reshape(
        -1
    )


def write_wav(
    path: str | Path,
    data: np.ndarray,
    sample_rate: int = 16_000,
    subtype: str = "PCM_16",
) -> Path:
    """Write float samples to disk, converting multi-channel input to mono float32."""
    import numpy as np

    try:
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover - optional extra
        msg = "writing audio needs `pip install 'lecturetron[audio]'`"
        raise AudioError(msg) from exc

    arr = np.asarray(data, dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1) if arr.shape[1] <= 2 else arr[:, 0]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(p), np.clip(arr, -1.0, 1.0), sample_rate, subtype=subtype)
    return p


def waveform_peaks(path: str | Path, buckets: int = 2_000) -> list[tuple[float, float]]:
    """The peak envelope of a wav, one (low, high) pair per bucket.

    A waveform is drawn as a column per bucket, from the loudest and the
    quietest sample in it. The file is read in blocks, so a three hour
    lecture never sits in memory.
    """
    try:
        import numpy as np
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover - optional extra
        msg = "audio support needs `pip install 'lecturetron[audio]'` (numpy + soundfile)"
        raise AudioError(msg) from exc

    file_path = Path(path)
    if not file_path.is_file():
        msg = f"no audio at {file_path}"
        raise AudioError(msg)

    buckets = max(1, buckets)
    with sf.SoundFile(str(file_path)) as handle:
        total = len(handle)
        if total == 0:
            return [(0.0, 0.0)] * buckets
        edges = np.linspace(0, total, buckets + 1).astype("int64")
        lows = np.zeros(buckets, dtype="float32")
        highs = np.zeros(buckets, dtype="float32")
        for first in range(0, buckets, 64):
            last = min(buckets, first + 64)
            start = int(edges[first])
            end = int(edges[last])
            handle.seek(start)
            data = handle.read(end - start, dtype="float32", always_2d=True)
            mono = data.mean(axis=1) if data.size else data.reshape(0)
            for index in range(first, last):
                piece = mono[int(edges[index]) - start : int(edges[index + 1]) - start]
                if piece.size:
                    lows[index] = piece.min()
                    highs[index] = piece.max()
    return [(float(low), float(high)) for low, high in zip(lows, highs, strict=True)]


def read_slice(
    path: str | Path,
    span: TimeSpan,
    sample_rate: int = 16_000,
) -> np.ndarray:
    """Load exactly span from a wav, clamped to the file bounds."""
    return load_audio(
        path,
        sample_rate=sample_rate,
        mono=True,
        offset=max(0.0, span.start),
        duration=span.duration,
    )


# ---------------------------------------------------------------------------
# streaming helpers
# ---------------------------------------------------------------------------
class AudioStore:
    """Random access over a normalized wav, plus block iteration.

    The chunk planner and the runner use this class. It holds a decoded copy in
    memory only while the file is shorter than memory_threshold_s, and reads
    slices on demand otherwise.
    """

    def __init__(
        self,
        wav_path: str | Path,
        *,
        sample_rate: int = 16_000,
        memory_threshold_s: float = 900.0,
    ) -> None:
        self.path = Path(wav_path)
        self.sample_rate = sample_rate
        if not self.path.is_file():
            msg = f"normalized audio not found: {self.path}"
            raise AudioError(msg)
        self.info = probe(self.path)
        self.duration = self.info.duration
        self._memory: np.ndarray | None = None
        if self.duration <= memory_threshold_s:
            self._memory = load_audio(self.path, sample_rate=sample_rate, mono=True)

    def __len__(self) -> int:
        return round(self.duration * self.sample_rate)

    def slice(self, span: TimeSpan, *, sample_rate: int | None = None) -> np.ndarray:
        """Read span, optionally resampled for a backend's native rate.

        VibeVoice wants 24 kHz, most engines 16 kHz. Resampling here rather than
        per backend keeps prepared.wav canonical at 16 kHz so the cache key
        does not change with the model.
        """
        target = sample_rate or self.sample_rate
        if target == self.sample_rate:
            if self._memory is not None:
                import numpy as np

                start = max(0, round(span.start * self.sample_rate))
                end = min(len(self._memory), round(span.end * self.sample_rate))
                return np.ascontiguousarray(self._memory[start:end])
            return read_slice(self.path, span, self.sample_rate)

        audio = (
            self.slice(span)
            if self._memory is not None
            else read_slice(self.path, span, self.sample_rate)
        )
        if audio.size == 0:
            return audio
        return _resample(audio.reshape(-1, 1), self.sample_rate, target).reshape(-1)

    def iter_blocks(
        self, block_seconds: float, *, start: float = 0.0
    ) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (offset_seconds, block) for streaming stages such as VAD."""
        step = max(1, round(block_seconds * self.sample_rate))
        pos = 0
        total = len(self)
        while pos < total:
            if self._memory is not None:
                import numpy as np

                block = np.ascontiguousarray(self._memory[pos : pos + step])
            else:
                block = load_audio(
                    self.path,
                    sample_rate=self.sample_rate,
                    mono=True,
                    offset=pos / self.sample_rate,
                    duration=block_seconds,
                )
            if block.size == 0:
                break
            yield start + pos / self.sample_rate, block
            pos += step
