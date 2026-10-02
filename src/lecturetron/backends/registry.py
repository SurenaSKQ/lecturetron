"""Backend registry.

Backends register themselves on import. :func:`ensure_loaded` imports every
module in this package once, which is cheap because each backend defers its
heavy imports to ``_load()``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lecturetron.errors import UnsupportedModelError
from lecturetron.logging_setup import get_logger
from lecturetron.types.model import ModelSpec, get_spec, list_specs

if TYPE_CHECKING:  # pragma: no cover
    from lecturetron.backends.base import ASRBackend
    from lecturetron.config.settings import Settings

__all__ = [
    "REGISTRY",
    "available_backends",
    "create_backend",
    "ensure_loaded",
    "register",
    "resolve_model_id",
]

log = get_logger(__name__)

REGISTRY: dict[str, type[ASRBackend]] = {}
_MODULES = (
    "whisper",
    "nezamisafa",
    "vibevoice",
    "parakeet",
    "audio8",
    "qwen3",
    "echo",
)
_loaded = False


def register(cls: type[ASRBackend]) -> type[ASRBackend]:
    """Class decorator: map ``cls.model_id`` to ``cls``."""
    model_id = getattr(cls, "model_id", "")
    if not model_id:
        msg = f"{cls.__name__} must define a non-empty model_id"
        raise ValueError(msg)
    if model_id in REGISTRY and REGISTRY[model_id] is not cls:
        log.warning("backend %r re-registered by %s", model_id, cls.__name__)
    REGISTRY[model_id] = cls
    return cls


def ensure_loaded() -> None:
    """Import all backend modules so the registry is complete."""
    global _loaded
    if _loaded:
        return
    import importlib

    for name in _MODULES:
        try:
            importlib.import_module(f"{__package__}.{name}")
        except ImportError as exc:  # pragma: no cover - defensive
            log.debug("backend module %s not importable: %s", name, exc)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("backend module %s failed to import: %s", name, exc)
    _loaded = True


def available_backends() -> tuple[str, ...]:
    ensure_loaded()
    return tuple(sorted(REGISTRY))


def resolve_model_id(model_id: str | None = None, *, backend: str | None = None) -> str:
    """Map a user-supplied ``--model``/``--backend`` value onto a catalog id."""
    ensure_loaded()
    if model_id:
        if model_id in REGISTRY:
            return model_id
        try:
            get_spec(model_id)
        except KeyError:
            msg = f"unknown model {model_id!r}. Registered: {', '.join(available_backends())}"
            raise UnsupportedModelError(msg) from None
        return model_id

    if backend and backend not in {"auto", "default"}:
        if backend in REGISTRY:
            return backend
        for model_id_, cls in REGISTRY.items():
            if getattr(cls, "family", None) == backend:
                return model_id_
        msg = f"no backend registered for {backend!r}"
        raise UnsupportedModelError(msg)

    return default_model_id()


def default_model_id() -> str:
    """Whisper large-v3 turbo: the safest default for a 4 GB card."""
    ensure_loaded()
    preferred = "whisper-large-v3-turbo"
    if preferred in REGISTRY:
        return preferred
    return sorted(REGISTRY)[0] if REGISTRY else "echo"


def create_backend(
    settings: Settings,
    *,
    model_id: str | None = None,
    backend: str | None = None,
) -> ASRBackend:
    """Instantiate (but do not load) the backend for ``settings``."""
    ensure_loaded()
    resolved = resolve_model_id(
        model_id or settings.model.model_id, backend=backend or settings.model.backend
    )
    cls = REGISTRY.get(resolved)
    if cls is None:
        catalog = {s.id: s for s in list_specs()}
        spec = catalog.get(resolved)
        hint = f" (catalog entry has no repo yet - see {spec.docs})" if spec else ""
        msg = f"backend {resolved!r} is registered in the catalog but not implemented{hint}"
        raise UnsupportedModelError(msg)
    return cls(settings)


def spec_for(model_id: str) -> ModelSpec:
    return get_spec(model_id)


def describe_registry() -> list[dict[str, Any]]:
    """Rows for ``lecturetron models``."""
    ensure_loaded()
    rows: list[dict[str, Any]] = []
    for spec in list_specs():
        rows.append(
            {
                "id": spec.id,
                "label": spec.label,
                "family": spec.family,
                "kind": spec.kind,
                "stack": spec.stack,
                "repo": spec.repo or "-",
                "verified": spec.repo_verified,
                "implemented": spec.id in REGISTRY,
                "usable": spec.usable,
                "persian": spec.persian,
                "min_vram_gb": spec.requirements.min_vram_gb,
                "max_audio_seconds": spec.requirements.max_audio_seconds,
                "notes": spec.notes,
            }
        )
    return rows
