"""Backend registry.

Backends register themselves on import. ensure_loaded imports every module in
this package once, which is cheap because each backend defers its heavy imports
to _load().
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
    "qwen3",
    "omniasr",
    "http_asr",
    "echo",
)
_loaded = False

# A quantization can only be loaded in-process when its declared runtime is
# the stack implemented by the model backend.  GGUF variants remain available
# through the explicit HTTP transport, but they must never be handed to a
# native loader that cannot read that format.
_NATIVE_RUNTIME_ALIASES: dict[str, frozenset[str]] = {
    "faster-whisper": frozenset({"faster-whisper", "ctranslate2"}),
    "transformers": frozenset({"transformers"}),
    "qwen-asr": frozenset({"qwen-asr"}),
}


def register(cls: type[ASRBackend]) -> type[ASRBackend]:
    """Class decorator: map cls.model_id to cls."""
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
    """Resolve a user-supplied --model or --backend to a catalog id.

    Accepts id, id@variant (qwen3-asr-1.7b@gguf-q6_k_xl) or a family name. The
    @variant part is validated here so a typo fails immediately, before any
    weights are downloaded.
    """
    ensure_loaded()
    if model_id:
        base, _, variant = model_id.partition("@")
        if base in REGISTRY or base in _catalog_ids():
            if variant:
                from lecturetron.types.model import get_spec

                try:
                    get_spec(base).variant(variant)
                except KeyError as exc:
                    raise UnsupportedModelError(str(exc)) from None
            return base
        msg = f"unknown model {model_id!r}. Registered: {', '.join(available_backends())}"
        raise UnsupportedModelError(msg)

    if backend and backend not in {"auto", "default"}:
        if backend in REGISTRY:
            return backend
        for model_id_, cls in REGISTRY.items():
            if getattr(cls, "family", None) == backend:
                return model_id_
        msg = f"no backend registered for {backend!r}"
        raise UnsupportedModelError(msg)

    return default_model_id()


def _catalog_ids() -> set[str]:
    from lecturetron.types.model import list_specs

    return {spec.id for spec in list_specs()}


def resolve_variant(
    model_id: str | None = None,
    *,
    backend: str | None = None,
    quantization: str | None = "auto",
    runtime: str | None = None,
) -> tuple[Any, Any]:
    """Resolve (spec, variant) for a requested model and quantization.

    quantization may be a variant id, auto (the smallest variant loadable by the
    selected runtime), or None or none to keep the base checkpoint. Auto uses
    the native backend unless runtime is explicitly http.
    """
    from lecturetron.types.model import get_spec

    base_id = resolve_model_id(model_id, backend=backend)
    spec = get_spec(base_id)

    if quantization in {None, "none", "default"}:
        return spec, None
    if quantization == "auto":
        candidates = [q for q in spec.quantizations if _variant_for_runtime(spec, q, runtime)]
        best = min(candidates, key=lambda q: q.approx_weights_gb or 99.0, default=None)
        return spec, best
    try:
        return spec, spec.variant(quantization)
    except KeyError as exc:
        raise UnsupportedModelError(str(exc)) from None


def _native_variant(spec: ModelSpec, variant: Any) -> bool:
    """Return whether ``variant`` can be passed to the registered native backend."""
    runtimes = _NATIVE_RUNTIME_ALIASES.get(spec.stack, frozenset({spec.stack}))
    return variant.runtime in runtimes


def _variant_for_runtime(spec: ModelSpec, variant: Any, runtime: str | None) -> bool:
    if runtime == "http":
        from lecturetron.backends.http_asr import RUNTIME_ROUTES_HERE

        return variant.runtime in RUNTIME_ROUTES_HERE
    return _native_variant(spec, variant)


def default_model_id() -> str:
    """Whisper large-v3 turbo: the safest default for a 4 GB card."""
    ensure_loaded()
    preferred = "whisper-large-v3-turbo"
    if preferred in REGISTRY:
        return preferred
    # The echo backend is a stub for the tests and the dry runs, and the http
    # transport is not a model. Both sort ahead of the real models, so a
    # registration that failed made a run produce pseudo-words or reach for
    # a server that is not there.
    real = [name for name in sorted(REGISTRY) if name not in {"echo", "http-asr"}]
    return real[0] if real else "echo"


def create_backend(
    settings: Settings,
    *,
    model_id: str | None = None,
    backend: str | None = None,
) -> ASRBackend:
    """Instantiate (but do not load) the backend for settings.

    Also resolves the quantization variant and pins it onto the backend, so
    backend.variant tells it which repo to open.
    """
    ensure_loaded()
    requested = model_id or settings.model.model_id
    quantization = settings.model.quantization
    if requested and "@" in requested:
        requested, _, inline = requested.partition("@")
        quantization = inline or quantization

    spec, variant = resolve_variant(
        requested,
        backend=backend or settings.model.backend,
        quantization=quantization,
        runtime=settings.model.runtime,
    )

    if settings.model.runtime == "http":
        # One transport for every HTTP-served runtime, including the GGUF ones.
        # The model id still selects what the server runs; it does not select a
        # loader.
        cls = REGISTRY.get("http-asr")
        if cls is None:  # pragma: no cover - module always registers
            msg = "the HTTP backend failed to register"
            raise UnsupportedModelError(msg)
        instance = cls(settings)
        instance.variant = variant
        log.info(
            "model.runtime=http: POST %s/audio/transcriptions serving %s",
            settings.model.base_url,
            variant.repo if variant is not None else spec.repo,
        )
        return instance

    if variant is not None and not _native_variant(spec, variant):
        msg = (
            f"{spec.id}@{variant.id} uses runtime {variant.runtime!r}, but the native "
            "backend cannot load it; set model.runtime='http' and configure "
            "model.base_url for an OpenAI-compatible server"
        )
        raise UnsupportedModelError(msg)

    cls = REGISTRY.get(spec.id)
    if cls is None:
        hint = f" (see {spec.docs})" if spec.docs else ""
        msg = f"backend {spec.id!r} has no implementation yet{hint}"
        raise UnsupportedModelError(msg)

    if variant is not None:
        log.info(
            "%s: variant %r -> %s (%s, ~%.1f GB)",
            spec.id,
            variant.id,
            variant.repo,
            variant.runtime,
            variant.approx_weights_gb,
        )

    instance = cls(settings)
    instance.variant = variant
    if variant is not None:
        instance.sample_rate = spec.native_sample_rate
    return instance


def spec_for(model_id: str) -> ModelSpec:
    return get_spec(model_id)


def describe_registry() -> list[dict[str, Any]]:
    """Rows for the lecturetron models command."""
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
