"""Shared type definitions."""

from __future__ import annotations

from lecturetron.types.core import (
    ChunkKind,
    ChunkPlan,
    DeviceSpec,
    JobState,
    MediaInfo,
    ModelRequirements,
    PlannedChunk,
    Segment,
    TimeSpan,
    Word,
    digest_of,
    short_digest,
    stable_segment_id,
)
from lecturetron.types.model import (
    CATALOG,
    ModelKind,
    ModelSpec,
    PersianSupport,
    get_spec,
    list_specs,
    specs_for_stack,
)

__all__ = [
    "CATALOG",
    "ChunkKind",
    "ChunkPlan",
    "DeviceSpec",
    "JobState",
    "MediaInfo",
    "ModelKind",
    "ModelRequirements",
    "ModelSpec",
    "PersianSupport",
    "PlannedChunk",
    "Segment",
    "TimeSpan",
    "Word",
    "digest_of",
    "get_spec",
    "list_specs",
    "short_digest",
    "specs_for_stack",
    "stable_segment_id",
]
