"""Edge0 ``Audio8-ASR-Infinite`` backend.

Status: **skeleton**, plus the streaming scaffolding the pipeline will need.

This is the most interesting candidate for the "hours of audio" goal: a
long-form/streaming ASR means we could push audio through incrementally and let
the model carry context across the whole lecture instead of chunking
independently. :class:`StreamingSession` below is the interface the runner will
use once the real API is known; today it buffers and re-chunks, which is
equivalent to the offline path.

TODO(docs) - see ``docs/research/audio8.md``:
  1. repo id / package name and license
  2. the streaming API: how audio is pushed (callback? generator?), what the
     return type is, and how partial hypotheses are exposed
  3. whether there is an explicit "finalise" call and what "infinite" means for
     context length (sliding window? block-wise?)
  4. whether it accepts raw 16 kHz mono float32 (Whisper-style) or wants its
     own feature extraction
  5. word timestamps and speaker labels
  6. Persian support / training data
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from lecturetron.backends.base import (
    ASRBackend,
    BackendCapabilities,
    TranscribeRequest,
    TranscribeResult,
)
from lecturetron.backends.registry import register
from lecturetron.errors import BackendError
from lecturetron.logging_setup import get_logger
from lecturetron.types.model import get_spec

__all__ = ["Audio8Backend", "StreamingSession", "is_available"]

log = get_logger(__name__)


def is_available() -> bool:
    try:
        return bool(get_spec("audio8-infinite").usable)
    except KeyError:  # pragma: no cover
        return False


@dataclass(slots=True)
class StreamingSession:
    """Feed audio incrementally, get back segments as they stabilise.

    Fallback implementation: accumulates blocks and re-transcribes with a small
    overlap, keeping only segments that end before the confirmed frontier. This
    gives correct output with today's backends and can be replaced with a true
    streaming call once the upstream API is documented.
    """

    backend: Audio8Backend
    sample_rate: int = 16_000
    block_seconds: float = 20.0
    overlap_seconds: float = 2.0
    frontier: float = 0.0
    buffer: list[float] = field(default_factory=list)
    emitted: list[Any] = field(default_factory=list)

    def push(self, block: Any) -> list[Any]:
        import numpy as np

        arr = np.asarray(block, dtype="float32").reshape(-1)
        self.buffer.extend(arr.tolist())
        return self._maybe_flush(final=False)

    def flush(self) -> list[Any]:
        return self._maybe_flush(final=True)

    def _maybe_flush(self, *, final: bool) -> list[Any]:
        import numpy as np

        available = len(self.buffer) / self.sample_rate
        if not final and available < self.block_seconds:
            return []

        window = self.block_seconds if not final else available
        start = max(0.0, self.frontier - self.overlap_seconds)
        offset = int(start * self.sample_rate)
        audio = np.asarray(self.buffer[offset:], dtype="float32")

        request = TranscribeRequest(
            audio=audio,
            sample_rate=self.sample_rate,
            language=self.backend.model_config.language,
            word_timestamps=self.backend.capabilities.word_timestamps,
            beam_size=1,
        )
        result = self.backend.transcribe(request)

        new_segments = []
        for segment in result.segments:
            absolute = segment.offset(start)
            if absolute.end > self.frontier + 1e-6:
                new_segments.append(absolute)

        self.emitted.extend(new_segments)
        self.frontier = start + window
        drop = int(self.frontier * self.sample_rate)
        if not final and len(self.buffer) > drop:
            self.buffer = self.buffer[drop:]
        return new_segments

    def close(self) -> Iterator[Any]:
        return iter(self.emitted)


@register
class Audio8Backend(ASRBackend):
    family = "audio8"
    model_id = "audio8-infinite"
    capabilities = BackendCapabilities(
        word_timestamps=True,
        streaming=True,
        batch=False,
        temperature_ladder=False,
        task_translate=False,
        prompt=False,
        max_audio_seconds=None,
        languages=(),
        persian="unknown",
        notes="Skeleton - awaiting upstream docs.",
    )

    def _load(self) -> Any:
        spec = get_spec(self.model_id)
        if not spec.repo:
            msg = (
                "audio8-infinite is not wired up yet. Fill in `repo` for "
                "'audio8-infinite' in lecturetron/types/model.py, then implement "
                f"_load/_transcribe in {__file__} (see {spec.docs}). "
                "StreamingSession above is the interface to target."
            )
            raise BackendError(msg)
        try:  # pragma: no cover
            import torch  # noqa: F401
        except ImportError as exc:
            msg = "the audio8 backend needs torch"
            raise BackendError(msg) from exc
        raise BackendError(msg)  # pragma: no cover

    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:  # pragma: no cover
        msg = "audio8-infinite transcription is not implemented yet"
        raise BackendError(msg)

    def stream(self, sample_rate: int = 16_000, block_seconds: float = 20.0) -> StreamingSession:
        """Create a streaming session bound to this loaded backend."""
        if not self._loaded:
            self.load()
        return StreamingSession(backend=self, sample_rate=sample_rate, block_seconds=block_seconds)

    def info(self) -> dict[str, Any]:
        base = super().info()
        base["implemented"] = is_available()
        base["streaming"] = True
        return base
