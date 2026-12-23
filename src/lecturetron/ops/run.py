"""Running a project: the full option set, resumable and cancellable."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition
from typing import Any

from lecturetron.config.settings import Settings
from lecturetron.logging_setup import get_logger
from lecturetron.ops.common import RequestOptions, resolve_project, settings_for
from lecturetron.ops.info import PlanInfo, plan_for_project
from lecturetron.pipeline.project import Project
from lecturetron.pipeline.runner import PipelineRunner, ProgressReporter, RunSummary
from lecturetron.types import ChunkPlan

log = get_logger(__name__)

__all__ = [
    "RunControl",
    "RunOptions",
    "RunOutcome",
    "plan_for",
    "resume_project",
    "run_project",
    "settings_for_run",
]


@dataclass(slots=True)
class RunOptions:
    """Everything a run accepts beyond the shared request options."""

    formats: tuple[str, ...] | None = None
    quantization: str | None = None
    chunk_seconds: float | None = None
    beam_size: int | None = None
    temperature: float | None = None
    no_denoise: bool = False
    no_cache: bool = False
    keep_chunks: bool = False
    parallel: int | None = None
    dry_run: bool = False
    plan_only: bool = False
    no_postprocess: bool = False


@dataclass(slots=True)
class RunControl:
    """Pause and cancellation handle shared by a surface and pipeline.

    Cancellation unwinds at the next reporter or chunk checkpoint. Pausing
    waits for the current chunk checkpoint, then blocks before more work is
    scheduled. Committed chunks remain reusable after either action.
    """

    cancel_requested: bool = False
    cancelled: bool = False
    pause_requested: bool = False
    paused: bool = False
    _condition: Condition = field(default_factory=Condition, init=False, repr=False)

    def request_cancel(self) -> None:
        with self._condition:
            self.cancel_requested = True
            self.pause_requested = False
            self._condition.notify_all()

    def request_pause(self) -> None:
        """Pause after the currently active chunk checkpoint."""
        with self._condition:
            if not self.cancel_requested:
                self.pause_requested = True

    def request_resume(self) -> None:
        """Continue a run paused at a chunk checkpoint."""
        with self._condition:
            self.pause_requested = False
            self._condition.notify_all()

    def wait_until_resumed(self) -> bool:
        """Wait while paused and return false when cancellation wakes the run."""
        with self._condition:
            while self.pause_requested and not self.cancel_requested:
                self.paused = True
                self._condition.notify_all()
                self._condition.wait()
            self.paused = False
            return not self.cancel_requested


@dataclass(slots=True)
class RunOutcome:
    """What a run produced, whatever the surface that started it."""

    project: str
    summary: RunSummary | None = None
    plan: ChunkPlan | None = None
    dry_run: bool = False
    plan_only: bool = False
    cancelled: bool = False
    formats: list[str] = field(default_factory=list)


def settings_for_run(
    name: str,
    *,
    options: RequestOptions,
    run: RunOptions,
    projects_dir: Path | None = None,
    log_to_console: bool = True,
) -> tuple[Path, Settings]:
    """Settings for a run of the named project, with every run flag applied."""
    root = resolve_project(name, projects_dir=projects_dir)

    overrides: dict[str, Any] = {}
    chunk_overrides: dict[str, Any] = {}
    model_overrides: dict[str, Any] = {}

    if run.beam_size:
        model_overrides["beam_size"] = run.beam_size
    if run.temperature is not None:
        model_overrides["temperature"] = run.temperature
    if run.parallel:
        chunk_overrides["parallel_chunks"] = run.parallel
    if run.no_denoise:
        overrides["denoise"] = {"enabled": False, "method": "none"}
    if run.no_postprocess:
        overrides["postprocess"] = {"enabled": False}
    runtime_overrides: dict[str, Any] = {}
    if run.keep_chunks:
        runtime_overrides["keep_chunks"] = True
    if run.no_cache:
        runtime_overrides["use_cache"] = False
    if runtime_overrides:
        overrides["runtime"] = runtime_overrides
    if run.quantization:
        model_overrides["quantization"] = run.quantization

    settings = settings_for(
        options,
        project_dir=root,
        overrides=overrides,
        log_to_console=log_to_console,
    )
    # One chunking section carries both flags, so a chunk length and a worker
    # count no longer overwrite each other.
    if run.chunk_seconds:
        chunk_overrides.update(_chunk_overrides(settings, run.chunk_seconds))
    if chunk_overrides:
        settings = settings.with_overrides(chunking=chunk_overrides)
    if model_overrides:
        settings = settings.with_overrides(model=model_overrides)
    return root, settings


def _with_echo_backend(settings: Settings) -> Settings:
    """Swap the engine for the echo backend and keep every other model setting."""
    model = settings.model.model_dump()
    model["model_id"] = "echo"
    return settings.with_overrides(model=model)


def run_project(
    name: str,
    *,
    options: RequestOptions,
    run: RunOptions | None = None,
    projects_dir: Path | None = None,
    reporter: ProgressReporter | None = None,
    control: RunControl | None = None,
    settings: Settings | None = None,
    log_to_console: bool = True,
    force_range: tuple[float, float] | None = None,
) -> RunOutcome:
    """Transcribe a project, resuming whatever a previous run left uncached.

    plan_only stops after the chunk plan, so no model loads. dry_run keeps
    every stage and swaps in the echo backend. A caller that already resolved
    settings passes them in, and the resolution runs once.

    A run stopped through control returns an outcome with cancelled set. A run
    stopped by Ctrl+C re-raises, so the surface that owns the terminal decides
    what an interrupt means to it.
    """
    run = run or RunOptions()
    if settings is None:
        root, settings = settings_for_run(
            name,
            options=options,
            run=run,
            projects_dir=projects_dir,
            log_to_console=log_to_console,
        )
    else:
        root = resolve_project(name, projects_dir=projects_dir)
    project = Project.open(root)

    if run.plan_only:
        info = plan_for_project(project, settings)
        return RunOutcome(
            project=project.name,
            plan=info.plan,
            plan_only=True,
            formats=list(run.formats or settings.export.default_formats),
        )

    if run.dry_run:
        settings = _with_echo_backend(settings)

    chosen = [f.strip() for f in (run.formats or ()) if f.strip()] or None
    runner = PipelineRunner(
        project,
        settings,
        reporter=_ControlledReporter(reporter, control),
        pause_control=control,
    )
    try:
        summary = runner.run(formats=chosen, force_range=force_range)
    except KeyboardInterrupt:
        if control is None or not control.cancel_requested:
            raise
        control.cancelled = True
        log.info("run of %s cancelled; committed chunks stay cached", project.name)
        return RunOutcome(project=project.name, cancelled=True, dry_run=run.dry_run)
    return RunOutcome(
        project=project.name,
        summary=summary,
        dry_run=run.dry_run,
        formats=list(chosen or settings.export.default_formats),
    )


def resume_project(
    name: str,
    *,
    options: RequestOptions,
    run: RunOptions | None = None,
    projects_dir: Path | None = None,
    reporter: ProgressReporter | None = None,
    control: RunControl | None = None,
    settings: Settings | None = None,
    log_to_console: bool = True,
) -> RunOutcome:
    """Continue an interrupted run, with the cached chunks reused.

    A resume is a run under the same options, so it takes the same run
    options. A caller that already resolved the settings passes them in, so
    the resolution runs once and every surface sees the same configuration.
    """
    return run_project(
        name,
        options=options,
        run=run or RunOptions(),
        projects_dir=projects_dir,
        reporter=reporter,
        control=control,
        settings=settings,
        log_to_console=log_to_console,
    )


def plan_for(
    name: str,
    *,
    options: RequestOptions,
    run: RunOptions | None = None,
    projects_dir: Path | None = None,
    settings: Settings | None = None,
    log_to_console: bool = True,
) -> PlanInfo:
    """The chunk plan a run would use, under the given options.

    The plan and the run resolve their settings through the same call, so a
    plan shown on screen describes the run that follows it. A surface that
    builds its plan from the project configuration alone shows a plan the run
    will not reproduce.

    A caller that already resolved the settings passes them in, so the
    resolution runs once.
    """
    run = run or RunOptions()
    if settings is None:
        root, settings = settings_for_run(
            name,
            options=options,
            run=run,
            projects_dir=projects_dir,
            log_to_console=log_to_console,
        )
    else:
        root = resolve_project(name, projects_dir=projects_dir)
    info = plan_for_project(Project.open(root), settings)
    info.profile = options.profile or ""
    info.chunk_seconds = settings.chunking.target_seconds
    return info


class _ControlledReporter(ProgressReporter):
    """Reporter decorator that turns a cancel request into KeyboardInterrupt."""

    def __init__(self, inner: ProgressReporter | None, control: RunControl | None) -> None:
        self._inner = inner
        self._control = control

    def _check(self) -> None:
        if self._control is not None and self._control.cancel_requested:
            raise KeyboardInterrupt

    def on_start(self, plan: ChunkPlan, *, model_id: str, device: str) -> None:
        self._check()
        if self._inner is not None:
            self._inner.on_start(plan, model_id=model_id, device=device)

    def on_chunk(self, chunk: Any, result: Any) -> None:
        self._check()
        if self._inner is not None:
            self._inner.on_chunk(chunk, result)

    def on_phase(self, phase: str, message: str = "") -> None:
        self._check()
        if self._inner is not None:
            self._inner.on_phase(phase, message)

    def on_chunk_failed(self, chunk: Any, exc: BaseException | None = None) -> None:
        self._check()
        if self._inner is not None:
            self._inner.on_chunk_failed(chunk, exc)

    def on_finish(self, summary: RunSummary) -> None:
        if self._inner is not None:
            self._inner.on_finish(summary)

    def on_error(self, exc: BaseException) -> None:
        if self._inner is not None:
            self._inner.on_error(exc)


def _chunk_overrides(settings: Settings, chunk_seconds: float) -> dict[str, Any]:
    """A chunk-seconds flag sets a coherent target / max / min triple."""
    current = settings.chunking
    max_seconds = max(30.0, chunk_seconds * 1.5)
    return {
        "target_seconds": chunk_seconds,
        "max_seconds": max_seconds,
        "min_seconds": min(current.min_seconds, max(1.0, chunk_seconds * 0.5)),
    }
