"""Inference backends."""

from __future__ import annotations

from lecturetron.backends.base import (
    ASRBackend,
    BackendCapabilities,
    TranscribeRequest,
    TranscribeResult,
)
from lecturetron.backends.registry import (
    REGISTRY,
    available_backends,
    create_backend,
    describe_registry,
    ensure_loaded,
    register,
    resolve_model_id,
)

ensure_loaded()

__all__ = [
    "REGISTRY",
    "ASRBackend",
    "BackendCapabilities",
    "TranscribeRequest",
    "TranscribeResult",
    "available_backends",
    "create_backend",
    "describe_registry",
    "ensure_loaded",
    "register",
    "resolve_model_id",
]
