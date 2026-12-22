"""Core data types shared by every layer of the pipeline.

Design notes:

* Timestamps are always float seconds, relative to the project timeline rather
  than the chunk that produced them.
* Segment is the atom of the whole system. Exporters, the merger and the
  post-processors all operate on lists of Segment.
* This module imports neither torch nor numpy, so importing it costs nothing
  on the CLI startup path.
"""

from __future__ import annotations

import enum
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "ChunkKind",
    "ChunkPlan",
    "DeviceSpec",
    "JobState",
    "MediaInfo",
    "ModelRequirements",
    "Segment",
    "TimeSpan",
    "Word",
    "digest_of",
    "short_digest",
    "stable_segment_id",
]

CHUNK_DIGEST_LENGTH = 16
_FILE_DIGEST_CHUNK = 1024 * 1024


class JobState(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    INTERRUPTED = "interrupted"
    DONE = "done"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in {JobState.DONE, JobState.FAILED}


class ChunkKind(str, enum.Enum):
    """How a chunk relates to its neighbours."""

    FIRST = "first"
    MIDDLE = "middle"
    LAST = "last"
    ONLY = "only"


@dataclass(frozen=True, slots=True)
class TimeSpan:
    """Half-open interval [start, end) in seconds."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if self.end < self.start:
            msg = f"TimeSpan end ({self.end}) precedes start ({self.start})"
            raise ValueError(msg)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def offset(self, delta: float) -> TimeSpan:
        return TimeSpan(self.start + delta, self.end + delta)

    def intersection(self, other: TimeSpan) -> TimeSpan | None:
        start = max(self.start, other.start)
        end = min(self.end, other.end)
        if end <= start:
            return None
        return TimeSpan(start, end)

    def contains(self, t: float) -> bool:
        return self.start <= t < self.end


class Word(BaseModel):
    """A single recognized word with its timing.

    The probability field is optional because not every backend reports one.
    """

    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    word: str
    probability: float | None = Field(default=None, ge=0.0, le=1.0)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class Segment(BaseModel):
    """One transcript line: the atom of the whole pipeline."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: list[Word] = Field(default_factory=list)
    speaker: str | None = None
    language: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    no_speech_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    avg_logprob: float | None = None
    temperature: float | None = None
    model: str | None = None
    chunk_id: str | None = None
    flags: list[str] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    def flagged(self, *names: str) -> Segment:
        """Return a copy with additional quality flags attached."""
        merged = sorted({*self.flags, *names})
        return self.model_copy(update={"flags": merged})

    def offset(self, delta: float) -> Segment:
        """Shift every timestamp by delta seconds."""
        return self.model_copy(
            update={
                "start": max(0.0, self.start + delta),
                "end": max(0.0, self.end + delta),
                "words": [
                    w.model_copy(
                        update={
                            "start": max(0.0, w.start + delta),
                            "end": max(0.0, w.end + delta),
                        }
                    )
                    for w in self.words
                ],
            }
        )

    def clip_to(self, span: TimeSpan) -> Segment | None:
        """Clip to span; returns None if nothing remains.

        When word timings are present, text is rebuilt from the surviving words.
        Leaving the original text in place would keep words whose timestamps the
        clip removed, and the merger de-duplicates on words, so a segment
        straddling the boundary would leak padding words into every text-based
        export while text and words disagreed. Segments with no word timings keep
        their text: nothing finer-grained exists to trim it.
        """
        if span.start >= self.end or span.end <= self.start:
            return None
        words = [w for w in self.words if w.end > span.start and w.start < span.end]
        if self.words and not words:
            return None
        update: dict[str, Any] = {
            "start": max(self.start, span.start),
            "end": min(self.end, span.end),
            "words": words,
        }
        if self.words:
            update["text"] = " ".join(w.word for w in words).strip()
        return self.model_copy(update=update)


def stable_segment_id(segment: Segment, index: int = 0) -> str:
    """Return a deterministic identifier for a transcript segment.

    Engine output from older projects has no identifier. The timing, chunk and
    text fields provide enough identity to keep edits attached after a reload;
    the index breaks ties for genuinely identical adjacent segments.
    """
    if segment.id:
        return segment.id
    return f"seg-{digest_of(index, round(segment.start, 6), round(segment.end, 6), segment.text, segment.chunk_id)}"


@dataclass(frozen=True, slots=True)
class MediaInfo:
    """Facts about an input file, obtained without fully decoding it."""

    path: str
    duration: float
    sample_rate: int
    channels: int
    codec: str = "unknown"
    size_bytes: int = 0
    container: str = "unknown"

    @property
    def hours(self) -> float:
        return self.duration / 3600.0


@dataclass(frozen=True, slots=True)
class DeviceSpec:
    """A resolved compute target."""

    kind: str
    name: str = ""
    index: int = 0
    total_vram_gb: float | None = None
    free_vram_gb: float | None = None
    dtype: str = "float32"
    compute_capability: str | None = None

    @property
    def is_cuda(self) -> bool:
        return self.kind == "cuda"

    @property
    def is_cpu(self) -> bool:
        return self.kind == "cpu"


@dataclass(frozen=True, slots=True)
class ModelRequirements:
    """Static requirements of a model, used for scheduling and safety checks."""

    min_vram_gb: float = 0.0
    recommended_vram_gb: float = 0.0
    min_ram_gb: float = 2.0
    quantization: str | None = None
    ctx_size: float | None = None
    max_audio_seconds: float | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ChunkPlan:
    """The result of chunk planning: an ordered list of transcript work items."""

    chunks: tuple[PlannedChunk, ...] = field(default_factory=tuple)
    source_digest: str = ""
    fingerprint: str = ""
    speech_ratio: float = 0.0

    def __len__(self) -> int:
        return len(self.chunks)

    def __iter__(self) -> Iterator[PlannedChunk]:
        return iter(self.chunks)

    @property
    def total_audio_seconds(self) -> float:
        return sum(c.audio.duration for c in self.chunks)

    @property
    def covered_seconds(self) -> float:
        return sum(c.core.duration for c in self.chunks)

    def describe(self) -> str:
        return (
            f"{len(self.chunks)} chunks covering "
            f"{self.covered_seconds / 60.0:.1f} min of audio "
            f"({self.total_audio_seconds / 60.0:.1f} min with context)"
        )


@dataclass(frozen=True, slots=True)
class PlannedChunk:
    """One unit of transcription work.

    core is the part whose text we keep. audio is what we feed the model: it is
    padded with extra context on both sides so the model has acoustic warm-up and
    the first and last words do not get clipped.
    """

    index: int
    id: str
    kind: ChunkKind
    core: TimeSpan
    audio: TimeSpan
    overlap_before: float = 0.0
    overlap_after: float = 0.0
    speech_ratio: float = 0.0

    @property
    def duration(self) -> float:
        return self.core.duration


def short_digest(payload: bytes | str) -> str:
    """Stable short digest used in cache keys and file names."""
    data = payload.encode("utf-8") if isinstance(payload, str) else payload
    return hashlib.sha256(data).hexdigest()[:CHUNK_DIGEST_LENGTH]


def digest_of(*parts: Any) -> str:
    """Build a stable digest from arbitrary JSON-able parts."""
    import json

    blob = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return short_digest(blob)
