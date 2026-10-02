"""The ASR backend contract.

One class per engine family. A backend is responsible for exactly two things:

* ``load()``  - get weights onto the resolved device,
* ``transcribe()`` - turn one audio block into :class:`~lecturetron.types.Segment`
  objects with timestamps **relative to the start of that block**.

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
from lecturetron.errors import BackendError, ModelLoadError, OutOfMemoryError
from lecturetron.logging_setup import get_logger
from lecturetron.types import DeviceSpec, Segment, Word

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

__all__ = [
    "ASRBackend",
    "BackendCapabilities",
    "TranscribeRequest",
    "TranscribeResult",
    "torch_oom_is_recoverable",
]

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """What a backend can actually do, used for validation and UI hints."""

    word_timestamps: bool = False
    streaming: bool = False
    batch: bool = False
    temperature_ladder: bool = True
    task_translate: bool = False
    prompt: bool = False
    max_audio_seconds: float | None = None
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
    previous_text: str | None = None
    word_timestamps: bool = True
    beam_size: int = 5
    temperature: float = 0.0
    fallback_temperatures: tuple[float, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return float(self.audio.size) / max(1, self.sample_rate)

    def scaled(self, gain: float) -> TranscribeRequest:
        """Return a copy for a retry: smaller window, cheaper decoding."""
        return TranscribeRequest(
            audio=self.audio,
            sample_rate=self.sample_rate,
            language=self.language,
            task=self.task,
            prompt=self.prompt,
            previous_text=None if gain < 1.0 else self.previous_text,
            word_timestamps=self.word_timestamps,
            beam_size=max(1, round(self.beam_size * gain)),
            temperature=self.temperature,
            fallback_temperatures=self.fallback_temperatures if gain >= 1.0 else (),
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
    """Recognise the various ways torch reports VRAM exhaustion."""
    if isinstance(exc, OutOfMemoryError):
        return True
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    needles = ("out of memory", "cuda oom", "cublas_status_alloc_failed", "alloc_failed")
    return name in {"outofmemoryerror", "runtimeerror"} and any(n in text for n in needles)


class ASRBackend(abc.ABC):
    """Base class for every engine.

    Subclasses must implement :meth:`_load`, :meth:`_transcribe` and may override
    :meth:`unload`. The public :meth:`load` / :meth:`transcribe` wrappers add
    logging, device resolution and OOM-aware retries that every backend wants.
    """

    #: catalog id, e.g. ``"whisper-large-v3-turbo"``
    model_id: str = ""
    #: optional override of the catalog entry
    spec: Any = None
    capabilities: BackendCapabilities = BackendCapabilities()

    def __init__(self, settings: Settings, device: DeviceSpec | None = None) -> None:
        self.settings = settings
        self.device = device or resolve_device(settings.model.device)
        self.model_config: ModelConfig = settings.model
        self._loaded = False
        self._handle: Any = None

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
            req = (
                request if attempt == 0 else request.scaled(gains[min(attempt - 1, len(gains) - 1)])
            )
            try:
                return self._run(req)
            except Exception as exc:
                last_error = exc
                if isinstance(exc, OutOfMemoryError) or torch_oom_is_recoverable(exc):
                    self._recover_from_oom()
                    last_error = OutOfMemoryError(f"{self.model_id}: {exc}")
                    if attempt + 1 < attempts:
                        log.warning(
                            "%s ran out of memory on %s; retrying with a smaller window "
                            "(attempt %s/%s)",
                            self.model_id,
                            self.device.kind,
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
        raise BackendError(msg) from last_error

    def _run(self, request: TranscribeRequest) -> TranscribeResult:
        started = _now()
        result = self._transcribe(request)
        elapsed = max(1e-6, _now() - started)
        result.realtime_factor = round(request.duration / elapsed, 3)
        result.model_id = result.model_id or self.model_id
        result.device = self.device.kind
        return result

    def _recover_from_oom(self) -> None:
        """Free caches and drop to a cheaper decode mode."""
        _free_vram()
        if self.device.is_cuda and self.device.dtype == "float16":
            log.warning("switching to fp32 after OOM")
            self.device = type(self.device)(**{**self._device_fields(), "dtype": "float32"})
        try:
            self._free()
            self._handle = self._load()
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
        """Fetch and prepare weights. Return whatever ``_transcribe`` needs."""

    @abc.abstractmethod
    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
        """Run inference on ``request.audio``."""

    def _free(self) -> None:  # noqa: B027 - optional hook, no-op by default
        """Release weights. Default implementation is generic."""

    def info(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "loaded": self._loaded,
            "device": self.device.kind,
            "device_name": self.device.name,
            "dtype": self.device.dtype,
            "capabilities": {
                "word_timestamps": self.capabilities.word_timestamps,
                "streaming": self.capabilities.streaming,
                "batch": self.capabilities.batch,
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
