"""The ASR backend contract.

One class per engine family. A backend is responsible for exactly two things:

* load(): get weights onto the resolved device,
* transcribe(): turn one audio block into lecturetron.types.Segment objects with
  timestamps relative to the start of that block.

Everything above a backend (chunking, retries, OOM recovery, merging,
post-processing, export) is backend-agnostic. That is what makes "swap Whisper
for an omni LLM" a one-line change in the CLI.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from lecturetron.config.settings import ModelConfig, Settings
from lecturetron.device import resolve_device
from lecturetron.errors import (
    BackendError,
    ModelLoadError,
    NonRetryableError,
    OutOfMemoryError,
)
from lecturetron.logging_setup import get_logger
from lecturetron.types import DeviceSpec, Segment, Word

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

__all__ = [
    "ASRBackend",
    "BackendCapabilities",
    "TranscribeRequest",
    "TranscribeResult",
    "envelope_untimed_segments",
    "torch_oom_is_recoverable",
]

log = get_logger(__name__)

#: The smallest acoustic-tokenizer window a retry may use, in samples.
MIN_TOKENIZER_CHUNK = 64_000


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """What a backend can do, used for validation and UI hints."""

    word_timestamps: bool = False
    diarization: bool = False
    hotwords: bool = False
    streaming: bool = False
    batch: bool = False
    temperature_ladder: bool = True
    task_translate: bool = False
    prompt: bool = False
    max_audio_seconds: float | None = None
    #: True when the model accepts a whole lecture in one call, which lets the
    #: planner emit a single chunk and skip overlap merging entirely.
    long_form: bool = False
    #: Sample rate the model wants. 24 kHz for VibeVoice, 16 kHz for the Whisper
    #: and Qwen families.
    native_sample_rate: int = 16_000
    languages: tuple[str, ...] = ()
    persian: str = "unknown"
    notes: str = ""


@dataclass(slots=True)
class TranscribeRequest:
    """One unit of work handed to a backend."""

    audio: np.ndarray
    sample_rate: int = 16_000
    language: str | None = None
    task: str = "transcribe"
    prompt: str | None = None
    #: Engine-level context: proper nouns, course jargon, lecturer names. Fed to
    #: Whisper's initial_prompt, VibeVoice's prompt=, and the LLM corrector's
    #: glossary.
    hotwords: tuple[str, ...] = ()
    previous_text: str | None = None
    word_timestamps: bool = True
    beam_size: int = 5
    temperature: float = 0.0
    fallback_temperatures: tuple[float, ...] = ()
    #: Decode budget for generative ASR, derived from the chunk length by the
    #: runner. A constant truncates long chunks mid-sentence.
    max_new_tokens: int | None = None
    #: Acoustic-tokenizer window, for models that chunk internally.
    tokenizer_chunk_size: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return float(self.audio.size) / max(1, self.sample_rate)

    def scaled(self, gain: float) -> TranscribeRequest:
        """Return a copy for a retry: a smaller window and a cheaper decode.

        The window is the acoustic-tokenizer window of the engines that cut
        the audio themselves. Cutting it lowers the peak memory without
        dropping any of the audio, which truncating the request would do.
        The beam size comes down with it.
        """
        chunk = self.tokenizer_chunk_size
        if chunk is not None and gain < 1.0:
            smaller = int(chunk * gain)
            # The floor is the smallest window the engine takes. A window
            # that shrinks below it cannot shrink, and the floor must not
            # raise a window that already sits under it.
            if smaller >= MIN_TOKENIZER_CHUNK:
                chunk = smaller
        return TranscribeRequest(
            audio=self.audio,
            sample_rate=self.sample_rate,
            language=self.language,
            task=self.task,
            prompt=self.prompt,
            hotwords=self.hotwords,
            previous_text=None if gain < 1.0 else self.previous_text,
            word_timestamps=self.word_timestamps,
            beam_size=max(1, round(self.beam_size * gain)),
            temperature=self.temperature,
            fallback_temperatures=self.fallback_temperatures if gain >= 1.0 else (),
            max_new_tokens=self.max_new_tokens,
            tokenizer_chunk_size=chunk,
            extra=dict(self.extra),
        )


@dataclass(slots=True)
class TranscribeResult:
    """Backend output for one block."""

    segments: list[Segment]
    language: str | None = None
    duration: float = 0.0
    model_id: str | None = None
    device: str = "cpu"
    realtime_factor: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_words(
        cls,
        words: Sequence[Word],
        *,
        language: str | None = None,
        **kwargs: Any,
    ) -> TranscribeResult:
        from lecturetron.transcribe.merge import segments_from_words

        return cls(segments=segments_from_words(list(words)), language=language, **kwargs)


def torch_oom_is_recoverable(exc: BaseException) -> bool:
    """Recognise the ways torch reports VRAM exhaustion."""
    if isinstance(exc, OutOfMemoryError):
        return True
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    needles = ("out of memory", "cuda oom", "cublas_status_alloc_failed", "alloc_failed")
    return name in {"outofmemoryerror", "runtimeerror"} and any(n in text for n in needles)


class ASRBackend(abc.ABC):
    """Base class for every engine.

    Subclasses must implement _load and _transcribe, and may override unload.
    The public load and transcribe wrappers add logging, device resolution and
    OOM-aware retries that every backend wants.
    """

    #: catalog id, e.g. "whisper-large-v3-turbo"
    model_id: str = ""
    capabilities: BackendCapabilities = BackendCapabilities()

    def __init__(self, settings: Settings, device: DeviceSpec | None = None) -> None:
        self.settings = settings
        self.device = device or resolve_device(settings.model.device, dtype=settings.model.dtype)
        self.model_config: ModelConfig = settings.model
        self._loaded = False
        self._handle: Any = None

    # -- catalog-derived properties ----------------------------------------
    @property
    def spec(self) -> Any:
        """The ModelSpec in lecturetron.types.model this backend implements."""
        from lecturetron.types.model import get_spec

        return get_spec(self.model_id)

    @property
    def variant(self) -> Any:
        """The resolved QuantSpec, if one was selected."""
        return self._variant

    @variant.setter
    def variant(self, value: Any) -> None:
        self._variant = value

    _variant: Any = None

    @property
    def sample_rate(self) -> int:
        """Sample rate this backend wants. The runner resamples chunks to it.

        The catalog is authoritative: a class may override it, but the default
        comes from ModelSpec.native_sample_rate so there is one place to fix
        when a model's input rate is wrong.
        """
        override = getattr(self, "_sample_rate", None)
        if override:
            return int(override)
        try:
            return int(self.spec.native_sample_rate)
        except KeyError:  # pragma: no cover - backend with no catalog entry
            return int(self.capabilities.native_sample_rate)

    @sample_rate.setter
    def sample_rate(self, value: int) -> None:
        self._sample_rate = int(value)

    @property
    def window_seconds(self) -> float | None:
        """Longest audio this backend accepts in one call."""
        return self.capabilities.max_audio_seconds

    @property
    def accepts_whole_lecture(self) -> bool:
        """True when the backend can take the entire recording in one pass."""
        limit = self.capabilities.max_audio_seconds
        return bool(self.capabilities.long_form and limit and limit > 0)

    @property
    def hotword_capable(self) -> bool:
        """True when the engine accepts a hotword / context prompt."""
        return bool(self.capabilities.hotwords or self.capabilities.prompt)

    # -- lifecycle ---------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> ASRBackend:
        if self._loaded:
            return self
        log.info(
            "loading %s on %s (%s)", self.model_id, self.device.kind, self.device.name or "cpu"
        )
        try:
            self._handle = self._load()
        except OutOfMemoryError:
            raise
        except MemoryError as exc:
            raise OutOfMemoryError(f"host RAM exhausted loading {self.model_id}") from exc
        except Exception as exc:
            msg = f"could not load {self.model_id}: {exc}"
            raise ModelLoadError(msg) from exc
        self._loaded = True
        return self

    def unload(self) -> None:
        if not self._loaded:
            return
        log.debug("unloading %s", self.model_id)
        try:
            self._free()
        finally:
            self._handle = None
            self._loaded = False
            _free_vram()

    def __enter__(self) -> ASRBackend:
        return self.load()

    def __exit__(self, *exc: object) -> None:
        self.unload()

    # -- inference ---------------------------------------------------------
    def transcribe(self, request: TranscribeRequest) -> TranscribeResult:
        """Transcribe with automatic recovery from transient failures."""
        if not self._loaded:
            self.load()

        attempts = self.model_config.retries + 1
        gains = [1.0, 0.75, 0.5]
        last_error: BaseException | None = None

        for attempt in range(attempts):
            req = request if attempt == 0 else request.scaled(gains[min(attempt, len(gains) - 1)])
            try:
                result = self._run(req)
                result.meta["attempts"] = attempt + 1
                return result
            except NonRetryableError:
                # A 4xx, a malformed response or a missing model will not improve
                # on a second attempt; retrying only costs wall clock.
                raise
            except Exception as exc:
                last_error = exc
                if isinstance(exc, OutOfMemoryError) or torch_oom_is_recoverable(exc):
                    self._recover_from_oom()
                    last_error = OutOfMemoryError(f"{self.model_id}: {exc}")
                    if attempt + 1 < attempts:
                        gain = gains[min(attempt + 1, len(gains) - 1)]
                        log.warning(
                            "%s ran out of memory on %s; retrying with a beam of %s "
                            "and a smaller window (attempt %s/%s)",
                            self.model_id,
                            self.device.kind,
                            max(1, round(req.beam_size * gain)),
                            attempt + 2,
                            attempts,
                        )
                        continue
                    break
                if attempt + 1 < attempts:
                    log.warning(
                        "%s failed (%s); retrying in %ss (attempt %s/%s)",
                        self.model_id,
                        exc,
                        self.model_config.retry_backoff_s,
                        attempt + 2,
                        attempts,
                    )
                    _sleep(self.model_config.retry_backoff_s)
                    continue
                break

        msg = f"{self.model_id} failed after {attempts} attempts: {last_error}"
        raise BackendError(msg, attempts=attempts) from last_error

    def _run(self, request: TranscribeRequest) -> TranscribeResult:
        started = _now()
        result = self._transcribe(request)
        result.segments = envelope_untimed_segments(result.segments, request.duration)
        elapsed = max(1e-6, _now() - started)
        result.realtime_factor = round(request.duration / elapsed, 3)
        result.model_id = result.model_id or self.model_id
        result.device = self.device.kind
        return result

    def _recover_from_oom(self) -> None:
        """Free the weights, empty the cache, and load them again.

        The old weights go before the new ones arrive. The base free did
        nothing, so the qwen3, the vibevoice and the http backends held
        their weights while the replacement allocated, and the peak reached
        twice the model size at the moment the card had the least room.

        The dtype stays as it is. Switching from float16 to float32 doubles
        the weights, and a card that ran out of memory has no room for that.
        The memory comes back from the narrower beam and the smaller window
        of the retry.
        """
        _free_vram()
        try:
            self._free()
            self._handle = self._load()
            self._loaded = True
        except Exception as exc:  # pragma: no cover - depends on driver
            log.error("could not re-load %s after OOM: %s", self.model_id, exc)
            self._loaded = False

    def _device_fields(self) -> dict[str, Any]:
        return {
            "kind": self.device.kind,
            "name": self.device.name,
            "index": self.device.index,
            "total_vram_gb": self.device.total_vram_gb,
            "free_vram_gb": self.device.free_vram_gb,
            "compute_capability": self.device.compute_capability,
        }

    # -- subclass hooks ----------------------------------------------------
    @abc.abstractmethod
    def _load(self) -> Any:
        """Fetch and prepare weights. Return whatever _transcribe needs."""

    @abc.abstractmethod
    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
        """Run inference on request.audio."""

    def _free(self) -> None:
        """Release the weights.

        The handle goes, so the next load starts from nothing. A subclass
        that holds the memory somewhere else releases it here too.
        """
        self._handle = None
        self._loaded = False

    def info(self) -> dict[str, Any]:
        variant = self._variant
        return {
            "model_id": self.model_id,
            "variant": variant.id if variant is not None else "base",
            "repo": variant.repo if variant is not None else self.spec.repo,
            "loaded": self._loaded,
            "device": self.device.kind,
            "device_name": self.device.name,
            "dtype": self.device.dtype,
            "capabilities": {
                "word_timestamps": self.capabilities.word_timestamps,
                "diarization": self.capabilities.diarization,
                "hotwords": self.capabilities.hotwords,
                "streaming": self.capabilities.streaming,
                "batch": self.capabilities.batch,
                "long_form": self.capabilities.long_form,
                "native_sample_rate": self.capabilities.native_sample_rate,
                "max_audio_seconds": self.capabilities.max_audio_seconds,
                "persian": self.capabilities.persian,
            },
        }

    def validate_request(self, request: TranscribeRequest) -> None:
        limit = self.capabilities.max_audio_seconds
        if limit and request.duration > limit + 0.5:
            msg = (
                f"{self.model_id} accepts at most {limit}s of audio per call "
                f"but received {request.duration:.1f}s; lower chunking.max_seconds"
            )
            raise BackendError(msg)
        if request.language and self.capabilities.languages:
            langs = {lang.lower() for lang in self.capabilities.languages}
            if (
                langs
                and langs.isdisjoint({"multilingual", "auto"})
                and request.language not in langs
            ):
                log.warning(
                    "%s does not advertise language %r; transcribing anyway",
                    self.model_id,
                    request.language,
                )


# ---------------------------------------------------------------------------
# small helpers shared by backends
# ---------------------------------------------------------------------------
def _free_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # pragma: no cover
        pass


def _now() -> float:
    import time

    return time.perf_counter()


def _sleep(seconds: float) -> None:
    if seconds > 0:
        import time

        time.sleep(seconds)


def normalize_segments(
    segments: Sequence[Segment],
    *,
    model_id: str | None = None,
    language: str | None = None,
) -> list[Segment]:
    """Attach model metadata, clamp timestamps, drop empties."""
    out: list[Segment] = []
    for segment in segments:
        text = (segment.text or "").strip()
        if not text:
            continue
        start = max(0.0, float(segment.start))
        end = max(start, float(segment.end))
        out.append(
            segment.model_copy(
                update={
                    "text": text,
                    "start": start,
                    "end": end,
                    "model": model_id,
                    "language": segment.language or language,
                }
            )
        )
    return sorted(out, key=lambda s: (s.start, s.end))


def envelope_untimed_segments(segments: Sequence[Segment], duration: float) -> list[Segment]:
    """Give untimed text the full request span before chunk merging.

    Several engines return a text-only segment as 0..0. Once the runner
    offsets that segment to a later chunk, the merger quite correctly sees no
    overlap with the chunk's audio and drops it. The backend contract has the
    request duration available, so it is the right boundary for assigning a
    conservative envelope while retaining the no-timestamps marker.
    """
    span = max(0.0, float(duration))
    out: list[Segment] = []
    for segment in segments:
        untimed = "no-timestamps" in segment.flags or (
            not segment.words and segment.end <= segment.start
        )
        if not untimed:
            out.append(segment)
            continue
        if segment.end <= segment.start:
            segment = segment.model_copy(update={"start": 0.0, "end": span})
        out.append(segment.flagged("no-timestamps"))
    return out
