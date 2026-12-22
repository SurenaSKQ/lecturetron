"""Read-only inspection: doctor, model catalog, profiles, probe and plans."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lecturetron.audio.io import AudioStore, probe
from lecturetron.audio.plan import ChunkPlanner
from lecturetron.audio.vad import detect_speech
from lecturetron.config.settings import Settings
from lecturetron.logging_setup import get_logger
from lecturetron.ops.common import RequestOptions, settings_for
from lecturetron.pipeline.project import Project
from lecturetron.pipeline.runner import prepare_audio
from lecturetron.types import ChunkPlan, MediaInfo

log = get_logger(__name__)

__all__ = [
    "DoctorCheck",
    "DoctorReport",
    "ModelVariantRow",
    "PlanInfo",
    "ProbeRow",
    "doctor_report",
    "models_rows",
    "plan_for_project",
    "probe_files",
    "profiles_rows",
    "variant_rows",
]


@dataclass(slots=True)
class DoctorCheck:
    """One machine requirement, with the detail that explains the verdict."""

    name: str
    ok: bool
    detail: str


@dataclass(slots=True)
class DoctorReport:
    """The doctor output, renderable as a table or as JSON."""

    environment: dict[str, Any]
    settings: dict[str, Any]
    checks: list[DoctorCheck] = field(default_factory=list)
    models: list[dict[str, Any]] = field(default_factory=list)
    config_dir: Path = field(default_factory=Path)

    def as_json(self) -> dict[str, Any]:
        """The machine readable shape, stable for scripts and bug reports."""
        return {
            "environment": self.environment,
            "settings": self.settings,
            "checks": [
                {"check": check.name, "ok": check.ok, "detail": check.detail}
                for check in self.checks
            ],
            "models": self.models,
        }


@dataclass(slots=True)
class ModelVariantRow:
    """One row of the quantized variant listing."""

    model: str
    variant: str
    format: str
    runtime: str
    bits: str
    approx_gb: str
    repo: str
    base_checkpoint: bool = False
    verified: bool = False

    def as_json(self) -> dict[str, Any]:
        """The machine readable shape of this row."""
        return {
            "model": self.model,
            "variant": self.variant,
            "format": self.format,
            "runtime": self.runtime,
            "bits": self.bits,
            "approx_gb": self.approx_gb,
            "repo": self.repo,
            "base_checkpoint": self.base_checkpoint,
            "verified": self.verified,
        }


@dataclass(slots=True)
class PlanInfo:
    """A chunk plan plus what it was built from."""

    project: str
    plan: ChunkPlan
    prepared_audio: Path
    total_seconds: float
    needs_run_first: bool = False
    profile: str = ""
    chunk_seconds: float = 0.0

    def describe(self) -> str:
        """Where the plan came from, so a reader knows which settings built it."""
        source = f"profile {self.profile}" if self.profile else "default settings"
        return f"{source}, {self.chunk_seconds:g}s chunks"

    def as_json(self) -> dict[str, Any]:
        """The machine readable shape of the plan.

        The chunks carry the spans and the overlap, so a script can draw
        the same timeline the window draws.
        """
        return {
            "project": self.project,
            "profile": self.profile,
            "chunk_seconds": self.chunk_seconds,
            "total_seconds": self.total_seconds,
            "speech_ratio": self.plan.speech_ratio,
            "fingerprint": self.plan.fingerprint,
            "prepared_audio": str(self.prepared_audio),
            "needs_run_first": self.needs_run_first,
            "chunks": [
                {
                    "index": chunk.index,
                    "id": chunk.id,
                    "kind": chunk.kind.value,
                    "core": {"start": chunk.core.start, "end": chunk.core.end},
                    "audio": {"start": chunk.audio.start, "end": chunk.audio.end},
                    "overlap_before": chunk.overlap_before,
                    "overlap_after": chunk.overlap_after,
                    "speech_ratio": chunk.speech_ratio,
                }
                for chunk in self.plan.chunks
            ],
        }


@dataclass(slots=True)
class ProbeRow:
    """One probed file, or the error that stopped the probe."""

    path: Path
    info: MediaInfo | None = None
    error: str = ""


def doctor_report(
    options: RequestOptions | None = None, *, log_to_console: bool = True
) -> DoctorReport:
    """Check the machine: GPU, ffmpeg, python dependencies, model fit."""
    from lecturetron.backends.registry import ensure_loaded
    from lecturetron.device import describe_environment
    from lecturetron.types.model import CATALOG

    settings = settings_for(options or RequestOptions(), log_to_console=log_to_console)
    ensure_loaded()

    env = describe_environment()
    raw_gpus = env["gpus"]
    gpus: list[dict[str, Any]] = list(raw_gpus) if isinstance(raw_gpus, list) else []

    report = DoctorReport(
        environment=env,
        settings=_settings_digest(settings),
        config_dir=settings.paths.config_dir,
    )
    report.checks.append(
        DoctorCheck("python >= 3.10", sys.version_info >= (3, 10), str(env["python"]))
    )
    report.checks.append(
        DoctorCheck("ffmpeg on PATH", bool(env["ffmpeg"]), str(env["ffmpeg"] or "missing"))
    )
    report.checks.append(
        DoctorCheck("numpy", env.get("numpy") is not None, str(env.get("numpy") or "missing"))
    )
    report.checks.append(
        DoctorCheck(
            "soundfile", env.get("soundfile") is not None, str(env.get("soundfile") or "missing")
        )
    )
    report.checks.append(
        DoctorCheck(
            "CUDA available", bool(env["cuda_available"]), str(env.get("torch_cuda") or "-")
        )
    )

    if settings.model.runtime == "http":
        base_url = settings.model.base_url
        reachable = _probe_http(base_url)
        served = _served_model_hint(settings)
        detail = f"{base_url}"
        if served:
            detail += f" serving {served}"
        detail += " (reachable)" if reachable else " (not reachable)"
        report.checks.append(DoctorCheck("ASR server", reachable, detail))
    # Vulkan cards are not CUDA devices, but they are the cards that run the
    # transcription when model.runtime is http. Name them so the report does
    # not say "no GPU" on an AMD machine.
    from lecturetron.device import query_nvidia_smi, query_vulkan

    if not query_nvidia_smi():
        for gpu in query_vulkan():
            report.checks.append(
                DoctorCheck(
                    f"Vulkan GPU {gpu['index']} {gpu['name']}",
                    True,
                    f"{gpu['total_mib'] / 1024:.1f} GiB VRAM, "
                    f"{gpu['used_mib'] / 1024:.1f} GiB used (held by the ASR server)",
                )
            )
    for gpu in gpus:
        report.checks.append(
            DoctorCheck(
                f"GPU {gpu['index']} {gpu['name']}",
                True,
                f"{gpu['total_mib'] / 1024:.1f} GiB, driver {gpu['driver']}",
            )
        )
    report.models = [
        {
            "id": spec.id,
            "label": spec.label,
            "usable": spec.usable,
            "min_vram_gb": spec.requirements.min_vram_gb,
            "repo": spec.repo,
            "docs": spec.docs,
        }
        for spec in CATALOG
    ]
    return report


def models_rows() -> list[dict[str, Any]]:
    """The model catalog, one row per engine."""
    from lecturetron.backends.registry import describe_registry

    return describe_registry()


def vram_picture() -> dict[str, Any]:
    """The VRAM of the machine: the total and the free.

    The verdict on a model belongs to the free memory. A model that fits in
    the total does not fit while the card holds something else, and the
    three surfaces used the total where the free belonged.
    """
    from lecturetron.device import query_nvidia_smi

    gpus = query_nvidia_smi()
    if not gpus:
        from lecturetron.device import query_vulkan

        vgpus = query_vulkan()
        if vgpus:
            gpus = [
                {
                    "index": g["index"],
                    "name": g["name"],
                    "total_mib": g["total_mib"],
                    "free_mib": g["total_mib"] - g["used_mib"],
                    "driver": "vulkan",
                    "compute_capability": "vulkan",
                }
                for g in vgpus
            ]
    if not gpus:
        return {"total_gb": 0.0, "free_gb": 0.0, "gpus": []}
    return {
        "total_gb": round(float(str(gpus[0]["total_mib"])) / 1024, 1),
        "free_gb": round(float(str(gpus[0]["free_mib"])) / 1024, 1),
        "gpus": gpus,
    }


def model_fits(needed: float | None, free_gb: float) -> bool:
    """Whether a model fits in the free memory of the card."""
    return not needed or needed <= free_gb


def hub_check() -> list[str]:
    """Ask the Hub for the size of every checkpoint and report what moved.

    The catalog holds the sizes the Hub reported when the entries were
    written, and a checkpoint grows. The check needs the llm-local extra to
    talk to the Hub.
    """
    from huggingface_hub import HfApi

    from lecturetron.types.model import CATALOG

    api = HfApi()
    lines: list[str] = []
    for spec in CATALOG:
        entries: list[tuple[str, str, float]] = [(spec.id, spec.repo or "", 0.0)]
        entries += [
            (f"{spec.id}@{variant.id}", variant.repo, variant.approx_weights_gb)
            for variant in spec.quantizations
        ]
        for label, repo, declared in entries:
            if not repo:
                continue
            try:
                info = api.model_info(repo, files_metadata=True)
            except Exception as exc:
                lines.append(f"{label}: the Hub did not answer ({exc})")
                continue
            siblings = info.siblings or []
            total = sum(
                int(sibling.size or 0)
                for sibling in siblings
                if sibling.rfilename.endswith((".safetensors", ".bin", ".gguf", ".onnx"))
            )
            if not total:
                continue
            size = total / (1024**3)
            if declared and abs(size - declared) > 0.05:
                lines.append(
                    f"{label}: the catalog says {declared:.1f} GB, the Hub says {size:.1f} GB"
                )
            else:
                lines.append(f"{label}: {size:.1f} GB, unchanged")
    return lines


def variant_rows() -> list[ModelVariantRow]:
    """Declared quantized variants, smallest first per model."""
    from lecturetron.types.model import CATALOG

    rows: list[ModelVariantRow] = []
    for spec in CATALOG:
        if not spec.quantizations:
            rows.append(
                ModelVariantRow(
                    model=spec.id,
                    variant="(base checkpoint)",
                    format=spec.stack,
                    runtime="-",
                    bits="-",
                    approx_gb="-",
                    repo=spec.repo or "-",
                    base_checkpoint=True,
                )
            )
            continue
        for variant in sorted(spec.quantizations, key=lambda q: q.approx_weights_gb or 99.0):
            rows.append(
                ModelVariantRow(
                    model=spec.id,
                    variant=variant.id,
                    format=variant.format,
                    runtime=variant.runtime,
                    bits=f"{variant.bits:g}" if variant.bits else "-",
                    approx_gb=f"{variant.approx_weights_gb:.2f}"
                    if variant.approx_weights_gb
                    else "?",
                    repo=variant.repo,
                    verified=variant.verified,
                )
            )
    return rows


def profiles_rows() -> list[tuple[str, str]]:
    """Built-in profiles as (name, description) pairs."""
    from lecturetron.config import PROFILES, profile_names

    return [(name, PROFILES[name].describe()) for name in profile_names()]


def probe_files(paths: list[Path]) -> list[ProbeRow]:
    """Probe audio files, collecting one row per file, failures included."""
    rows: list[ProbeRow] = []
    for path in paths:
        candidate = Path(path)
        try:
            rows.append(ProbeRow(path=candidate, info=probe(candidate)))
        except Exception as exc:
            rows.append(ProbeRow(path=candidate, error=str(exc)))
    return rows


def plan_for_project(project: Project, settings: Settings) -> PlanInfo:
    """Build the chunk plan without loading any model.

    A single-source project gets its audio prepared on the spot, the same
    preparation a run performs, so the plan describes the audio the run will
    read. A multi-source project needs a run first, and the returned PlanInfo
    says so instead of planning against silence.
    """
    target = project.prepared_audio
    if not target.is_file():
        if len(project.sources) != 1:
            return PlanInfo(
                project=project.name,
                plan=ChunkPlan(),
                prepared_audio=target,
                total_seconds=project.total_duration,
                needs_run_first=True,
            )
        # A run prepares the same audio, and the plan view can run at the
        # same time as a run. The preparation takes the lock and checks the
        # file again, so one of the two waits and the other reads the file
        # the first one wrote.
        target = prepare_audio(project, settings).path

    store = AudioStore(target, sample_rate=settings.audio.target_sample_rate)
    vad = detect_speech(
        store.path,
        sample_rate=store.sample_rate,
        cfg=settings.chunking.vad,
        total_duration=store.duration,
    )
    # A plan printed with a different window than run would use is worse than
    # no plan at all, so ask the selected backend for its ceiling without
    # loading any weights.
    window = _backend_window_seconds(settings)
    plan = ChunkPlanner(
        cfg=settings.chunking,
        source_digest=project.audio_digest(),
        window_seconds=window,
    ).plan(vad, store.duration)
    return PlanInfo(
        project=project.name,
        plan=plan,
        prepared_audio=target,
        total_seconds=store.duration,
    )


def _backend_window_seconds(settings: Settings) -> float | None:
    """The selected backend's per-call audio ceiling, without loading weights.

    A backend that cannot be built yet has no window to ask for, so None is
    the answer and the planner falls back on chunking.max_seconds.
    """
    from lecturetron.backends.registry import create_backend

    try:
        return create_backend(settings).window_seconds
    except Exception as exc:
        log.debug("no backend window for this configuration: %s", exc)
        return None


def _probe_http(base_url: str) -> bool:
    """Report whether the configured ASR server answers.

    The models route is the one an OpenAI-compatible server serves. A
    whisper.cpp server serves no such route and answers the health route
    instead, so the probe tries both before it calls the server absent.
    """
    try:
        import httpx
    except ImportError:  # pragma: no cover - optional extra
        return False

    root = base_url.rstrip("/")
    for route in ("/health", "/models"):
        try:
            with httpx.Client(timeout=2.0) as client:
                response = client.get(f"{root}{route}")
            if response.status_code < 400:
                return True
        except Exception:
            continue
    return False


def _served_model_hint(settings: Settings) -> str:
    """What an HTTP run would ask the server to load."""
    from lecturetron.backends.registry import resolve_variant

    try:
        spec, variant = resolve_variant(
            settings.model.model_id,
            quantization=settings.model.quantization,
            runtime="http",
        )
    except Exception:
        return ""
    return variant.repo if variant is not None else (spec.repo or "")


def _settings_digest(settings: Settings) -> dict[str, Any]:
    return {
        "data_dir": str(settings.paths.data_dir),
        "projects_dir": str(settings.paths.projects_root),
        "model": settings.model.model_id or settings.model.backend,
        "device": settings.model.device,
        "language": settings.model.language,
        "chunk_seconds": settings.chunking.target_seconds,
        "denoise": settings.denoise.method if settings.denoise.active else "off",
    }
