"""Exception hierarchy.

Everything LECTURETRON raises on purpose inherits from LectureTronError, so the CLI
can render a clean message instead of a traceback.
"""

from __future__ import annotations

__all__ = [
    "AudioError",
    "BackendError",
    "ChunkPlanError",
    "ConfigError",
    "ExportError",
    "LectureTronError",
    "ModelCatalogError",
    "ModelLoadError",
    "NonRetryableError",
    "OutOfMemoryError",
    "ProjectNotFoundError",
    "ResumeMismatchError",
    "UnsupportedModelError",
]


class LectureTronError(Exception):
    """Base class for all expected failures."""


class ConfigError(LectureTronError):
    """Invalid or contradictory configuration."""


class AudioError(LectureTronError):
    """Audio could not be decoded, resampled, or written."""


class ChunkPlanError(LectureTronError):
    """The chunk planner could not produce a usable plan."""


class ModelCatalogError(LectureTronError):
    """Unknown model id, or a catalog entry that is not usable yet."""


class UnsupportedModelError(ModelCatalogError):
    """Requested model exists but is not supported on this machine."""


class ModelLoadError(LectureTronError):
    """Weights could not be fetched or loaded."""


class BackendError(LectureTronError):
    """The inference backend failed while transcribing."""

    def __init__(self, message: str, *, attempts: int | None = None) -> None:
        super().__init__(message)
        self.attempts = attempts


class OutOfMemoryError(BackendError):
    """CUDA/VRAM exhaustion. Callers may retry with a degraded profile."""


class NonRetryableError(BackendError):
    """A failure that will not improve on a second attempt.

    Retrying a 400, a malformed response or a missing model burns three times the
    wall clock and adds three identical log lines.
    """


class ProjectNotFoundError(LectureTronError):
    """No project directory at the requested location."""


class ResumeMismatchError(LectureTronError):
    """Cached work cannot be reused because inputs or settings changed."""


class ExportError(LectureTronError):
    """Failed to serialize the transcript to the requested format."""
