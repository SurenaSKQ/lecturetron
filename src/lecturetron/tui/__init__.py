"""The Textual application."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, ClassVar

from lecturetron.logging_setup import get_logger
from lecturetron.pipeline.runner import ProgressReporter

__all__ = ["build_app"]

log = get_logger(__name__)


def build_app(project_name: str | None = None) -> Any:
    """Import textual lazily and assemble the app class."""
    try:
        from textual.app import App, ComposeResult
        from textual.containers import Horizontal, Vertical
        from textual.widgets import (
            DataTable,
            Footer,
            Header,
            ListItem,
            ListView,
            Static,
            TabbedContent,
            TabPane,
        )
    except ImportError as exc:  # pragma: no cover - optional extra
        msg = "the TUI needs `pip install 'lecturetron[tui]'`"
        raise ImportError(msg) from exc

    from lecturetron.tui.app import PROJECT_CSS, TranscriptView

    class LectureTronTextualApp(App):
        """Browse projects, inspect plans, run transcription, read transcripts."""

        CSS = PROJECT_CSS
        TITLE = "LECTURETRON"
        SUB_TITLE = "long-form lecture transcription"

        BINDINGS: ClassVar[list[Any]] = [
            ("q", "quit", "Quit"),
            ("r", "run", "Run"),
            ("p", "refresh", "Refresh"),
            ("t", "show_tab('transcript')", "Transcript"),
            ("c", "show_tab('plan')", "Chunk plan"),
            ("l", "show_tab('log')", "Log"),
        ]

        def __init__(self, project_name: str | None = None) -> None:
            super().__init__()
            self.selected_project = project_name
            self.run_log: list[tuple[str, str]] = []
            self._runner_thread: threading.Thread | None = None

        # -- layout ---------------------------------------------------------
        def compose(self) -> ComposeResult:
            yield Header()
            with Horizontal():
                with Vertical(id="sidebar"):
                    yield Static("PROJECTS", id="sidebar-title")
                    yield ListView(id="project-list")
                    yield Static("", id="detail")
                with TabbedContent(id="tabs"):
                    with TabPane("Transcript", id="transcript"):
                        yield Static("no project selected", id="transcript")
                    with TabPane("Chunk plan", id="plan"):
                        yield DataTable(id="plan-table")
                    with TabPane("Log", id="log"):
                        yield Static("", id="log-body")
            yield Static("ready", id="status")
            yield Footer()

        def on_mount(self) -> None:
            self.title = "LECTURETRON"
            table: DataTable = self.query_one("#plan-table", DataTable)
            table.add_columns("#", "core", "audio", "pad L/R", "kind")
            self.refresh_projects()

        # -- data -----------------------------------------------------------
        def refresh_projects(self) -> None:
            from lecturetron.pipeline.project import Project
            from lecturetron.tui.app import default_projects_dir

            listing: list = self.query_one("#project-list", ListView)
            listing.clear()
            roots = Project.discover(default_projects_dir())
            if not roots:
                listing.append(ListItem(Static("[dim]no projects[/]")))
                return
            for root in roots:
                try:
                    project = Project.open(root)
                except Exception as exc:
                    listing.append(ListItem(Static(f"[red]{root.name}[/]")))
                    log.debug("skipping %s: %s", root, exc)
                    continue
                marker = {
                    "done": "[green]ok[/]",
                    "failed": "[red]fail[/]",
                    "interrupted": "[yellow]part[/]",
                }.get(project.state.value, "[dim]--[/]")
                listing.append(ListItem(Static(f"{marker} {project.name}")))

        def on_list_view_selected(self, event: Any) -> None:
            _ = event
            self.selected_project = None
            self.load_selected()

        def load_selected(self) -> None:
            from lecturetron.pipeline.project import Project
            from lecturetron.tui.app import default_projects_dir

            listing: Any = self.query_one("#project-list", ListView)
            index = listing.index
            roots = Project.discover(default_projects_dir())
            if index is None or index < 0 or index >= len(roots):
                return
            try:
                project = Project.open(roots[index])
            except Exception:
                return
            self.selected_project = project.name
            self._render_detail(project)
            self._render_transcript(project)
            self._render_plan(project)

        def _render_detail(self, project: Any) -> None:
            info = self.query_one("#detail", Static)
            hours = f"{project.total_hours:.2f} h"
            info.update(
                f"[b]{project.title}[/b]\n{project.state.value} | {hours} | {len(project.sources)} file(s)"
            )

        def _render_transcript(self, project: Any) -> None:
            import json

            from lecturetron.types import Segment

            view: Static = self.query_one("#transcript", Static)
            source = project.final_transcript()
            if not source.is_file():
                source = project.raw_transcript()
            if not source.is_file():
                view.update("[dim]no transcript yet - press r to run[/]")
                return
            payload = json.loads(Path(source).read_text(encoding="utf-8"))
            segments = [Segment.model_validate(item) for item in payload.get("segments", [])]
            view.update(TranscriptView.render(segments))

        def _render_plan(self, project: Any) -> None:
            table: DataTable = self.query_one("#plan-table", DataTable)
            table.clear()
            try:
                from lecturetron.audio.io import AudioStore, to_mono_16k
                from lecturetron.audio.plan import ChunkPlanner
                from lecturetron.audio.vad import detect_speech
                from lecturetron.cli.main import _print_plan  # noqa: F401

                settings = project.settings()
                target = project.prepared_audio
                if not target.is_file() and project.sources:
                    target = to_mono_16k(project.sources[0].resolved, target=target)
                if not Path(target).is_file():
                    return
                store = AudioStore(target, sample_rate=settings.audio.target_sample_rate)
                vad = detect_speech(
                    store.path,
                    sample_rate=store.sample_rate,
                    cfg=settings.chunking.vad,
                    total_duration=store.duration,
                )
                plan = ChunkPlanner(
                    cfg=settings.chunking, source_digest=project.audio_digest()
                ).plan(vad, store.duration)
            except Exception as exc:
                log.debug("plan unavailable: %s", exc)
                return
            for chunk in plan.chunks[:500]:
                table.add_row(
                    str(chunk.index),
                    f"{chunk.core.start:.1f}-{chunk.core.end:.1f}",
                    f"{chunk.audio.start:.1f}-{chunk.audio.end:.1f}",
                    f"{chunk.overlap_before:.1f}/{chunk.overlap_after:.1f}",
                    chunk.kind.value,
                )

        # -- actions --------------------------------------------------------
        def action_refresh(self) -> None:
            self.refresh_projects()
            self.load_selected()

        def action_run(self) -> None:
            if not self.selected_project:
                self.notify("select a project first", severity="warning")
                return
            if self._runner_thread and self._runner_thread.is_alive():
                self.notify("a run is already in progress", severity="warning")
                return
            self.notify(f"running {self.selected_project}...")
            self._runner_thread = threading.Thread(target=self._run, daemon=True)
            self._runner_thread.start()

        def _run(self) -> None:
            from lecturetron.pipeline.project import Project
            from lecturetron.pipeline.runner import PipelineRunner

            runner_app = self

            class Reporter(ProgressReporter):
                def post(self, message: str) -> None:
                    runner_app.run_log.append(("info", message))
                    runner_app.app.call_from_thread(runner_app._update_log)

                def on_start(self, plan: Any, *, model_id: str, device: str) -> None:
                    self.post(f"plan: {plan.describe()} | {model_id} on {device}")

                def on_chunk(self, chunk: Any, result: Any) -> None:
                    first = result.segments[0].text[:50] if result.segments else ""
                    state = "cached" if result.cached else "done"
                    self.post(f"{chunk.core.start:8.1f}s {state:<7} {first}")

                def on_phase(self, phase: str, message: str = "") -> None:
                    self.post(f"[{phase}] {message}")

                def on_finish(self, summary: Any) -> None:
                    self.post(summary.line())

                def on_error(self, exc: BaseException) -> None:
                    self.post(f"[error] {exc}")

            try:
                root = next(
                    p for p in Project.discover(_projects_root()) if p.name == self.selected_project
                )
                project = Project.open(root)
                PipelineRunner(project, project.settings(), reporter=Reporter()).run()
            except Exception as exc:
                self.run_log.append(("error", str(exc)))
                self.app.call_from_thread(self._update_log)

        def _update_log(self) -> None:
            body = self.query_one("#log-body", Static)
            body.update("\n".join(message for _, message in self.run_log[-200:]))
            body.scroll_end(animate=False)

    return LectureTronTextualApp(project_name=project_name)


def _projects_root() -> Path:
    from lecturetron.config import load_settings

    return load_settings().paths.projects_dir
