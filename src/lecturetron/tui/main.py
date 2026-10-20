"""The Textual application.

Imports textual at module level, so only lecturetron.tui.build_app may pull
this module in. Every command routes through lecturetron.ops, the same layer
the CLI and the GUI use, which is what keeps the surfaces in step.
"""

from __future__ import annotations

import contextlib
import functools
import json
import threading
from pathlib import Path
from typing import Any, ClassVar

from textual import on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import (
    DataTable,
    Footer,
    Header,
    ListItem,
    ListView,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
)

from lecturetron.errors import LectureTronError
from lecturetron.logging_setup import get_logger
from lecturetron.ops import (
    ConvertResult,
    ExportResult,
    ProjectRow,
    RecordResult,
    RequestOptions,
    RunControl,
    RunOptions,
    RunOutcome,
    add_sources,
    clean_project,
    config_env_vars,
    config_get,
    config_init,
    config_paths,
    config_set,
    config_view,
    convert_model,
    create_project,
    doctor_report,
    export_transcript,
    format_hms,
    list_projects,
    model_fits,
    models_rows,
    open_project,
    plan_for,
    probe_files,
    profiles_rows,
    project_info,
    projects_root_label,
    record_audio,
    remove_project,
    resume_project,
    run_project,
    settings_for,
    transcript_window,
    user_config_path,
    variant_rows,
    vram_picture,
)
from lecturetron.pipeline.runner import ProgressReporter
from lecturetron.tui.app import DIALOG_CSS, PROJECT_CSS, RunLog, parse_path_list
from lecturetron.tui.forms import (
    CommandPaletteScreen,
    ConfirmScreen,
    Field,
    FormScreen,
    InfoScreen,
)

log = get_logger(__name__)

__all__ = ["LectureTronTextualApp"]

TRANSCRIPT_LIMIT = 2_000
PLAN_ROW_LIMIT = 1_000
EXPORT_FORMATS = ("txt", "srt", "vtt", "md", "json", "csv", "docx")
DEVICE_CHOICES = (
    ("blank keeps the profile's", ""),
    ("auto", "auto"),
    ("cuda", "cuda"),
    ("cpu", "cpu"),
)
LANGUAGE_DEFAULT = "fa"

STATE_MARKS = {
    "done": "[green]ok[/]",
    "running": "[cyan]..[/]",
    "failed": "[red]fail[/]",
    "interrupted": "[yellow]part[/]",
    "broken": "[red]broken[/]",
}

LOG_STYLES = {
    "info": "",
    "phase": "cyan",
    "start": "bold cyan",
    "chunk": "dim",
    "cached": "yellow",
    "error": "bold red",
    "finish": "bold green",
}


class LectureTronTextualApp(App):
    """Browse projects, run transcription, export and read transcripts.

    One key per frequent command, and every other command reachable from the
    palette, so nothing the CLI offers is hidden here.
    """

    CSS = PROJECT_CSS + DIALOG_CSS
    TITLE = "LECTURETRON"
    SUB_TITLE = "long-form lecture transcription"

    BINDINGS: ClassVar[list[Any]] = [
        ("q", "quit", "Quit"),
        ("o", "open_commands", "Commands"),
        ("r", "prompt_run", "Run"),
        ("R", "prompt_resume", "Resume"),
        ("n", "prompt_new_project", "New"),
        ("a", "prompt_add_sources", "Add audio"),
        ("x", "prompt_remove_project", "Remove"),
        ("e", "prompt_export", "Export"),
        ("k", "prompt_clean", "Clean"),
        ("g", "prompt_probe", "Probe"),
        ("d", "prompt_record", "Record"),
        ("v", "prompt_convert", "Convert"),
        ("p", "action_refresh_projects", "Refresh"),
        ("t", "show_tab('transcript')", "Transcript"),
        ("c", "show_tab('plan')", "Plan"),
        ("s", "show_tab('status')", "Status"),
        ("l", "show_tab('log')", "Log"),
    ]

    def __init__(self, project_name: str | None = None) -> None:
        super().__init__()
        self.selected_project: str | None = project_name
        self._loaded_project: str | None = None
        self._plan_generation = 0
        self.project_rows: list[ProjectRow] = []
        self.run_log = RunLog()
        self._run_control: RunControl | None = None
        self._run_thread: threading.Thread | None = None
        self._record_stop: threading.Event | None = None
        self._record_thread: threading.Thread | None = None
        self._plan_thread: threading.Thread | None = None
        self._plan_pending = False
        # The profile the plan view and the run form both use, so the plan on
        # screen describes the run that follows it.
        self._profile: str = ""

    # -- layout -----------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            with Vertical(id="sidebar"):
                yield Static("PROJECTS", id="sidebar-title")
                yield Static(f"[dim]{projects_root_label()}[/]", id="sidebar-root")
                yield ListView(id="project-list")
                yield Static("no project selected", id="detail")
            with TabbedContent(id="tabs"):
                with TabPane("Transcript", id="transcript"):
                    yield RichLog(id="transcript-view", markup=True, wrap=True)
                with TabPane("Chunk plan", id="plan"):
                    yield DataTable(id="plan-table")
                with TabPane("Status", id="status"):
                    yield RichLog(id="status-view", markup=True, wrap=True)
                with TabPane("Log", id="log"):
                    yield RichLog(id="log-view", markup=True, wrap=True)
        yield Static("ready", id="status")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#plan-table", DataTable)
        table.add_columns("#", "core", "audio", "pad L/R", "kind")
        self.action_refresh_projects()

    # -- plumbing ---------------------------------------------------------
    def _set_status(self, message: str) -> None:
        with contextlib.suppress(Exception):  # the app may be tearing down
            self.query_one("#status", Static).update(message or "ready")

    def _post(self, callback: Any, *args: Any) -> None:
        """Run a callback on the UI thread, from a worker thread.

        A worker that outlives the app finds the loop gone. The update is
        dropped rather than raised, because the work it was reporting has
        already finished and the user has already left.
        """
        if not self.is_running:
            log.debug("dropped a UI update, the app is gone")
            return
        try:
            self.call_from_thread(callback, *args)
        except RuntimeError:  # pragma: no cover - the app exited under the worker
            log.debug("dropped a UI update, the app is gone")

    def _background(self, target: Any) -> threading.Thread:
        """Run target on a daemon thread, reporting anything it throws.

        The workers below each catch LectureTronError, so what reaches this
        wrapper is a bug or a Ctrl+C. Either way the thread must report it
        and end, or the interface sits on a spinner for a task nobody
        finished.
        """
        thread = threading.Thread(target=self._guard(target), daemon=True)
        thread.start()
        return thread

    def _guard(self, target: Any) -> Any:
        def runner() -> None:
            try:
                target()
            except KeyboardInterrupt:
                log.debug("background task interrupted")
            except BaseException:  # pragma: no cover - the worker reported its own
                log.error("a background task died", exc_info=True)

        return runner

    def _busy(self) -> bool:
        return bool(self._run_thread and self._run_thread.is_alive())

    def _require_project(self) -> bool:
        if not self.selected_project:
            self.notify("select a project first", severity="warning")
            return False
        return True

    def _show_info(self, title: str, body: str) -> None:
        self.push_screen(InfoScreen(title, body))

    def _show_error(self, message: str) -> None:
        self.append_log("error", message)
        self.notify(message, severity="error", timeout=8)

    def _default_formats(self) -> tuple[str, ...]:
        try:
            return tuple(
                settings_for(RequestOptions(), log_to_console=False).export.default_formats
            )
        except LectureTronError:
            return ("txt", "srt", "vtt", "md", "json")

    # -- project list -----------------------------------------------------
    def action_refresh_projects(self) -> None:
        try:
            self.project_rows = list_projects()
        except LectureTronError as exc:
            self.project_rows = []
            self._show_error(str(exc))
            return

        listing = self.query_one("#project-list", ListView)
        listing.clear()
        if not self.project_rows:
            listing.append(ListItem(Static("[dim]no projects yet: press n[/]")))
            return
        for row in self.project_rows:
            mark = STATE_MARKS.get(row.state, "[dim]--[/]")
            listing.append(ListItem(Static(f"{mark} {row.name} [dim]{row.total_hms}[/]")))
        wanted = self.selected_project
        for index, row in enumerate(self.project_rows):
            if row.name == wanted:
                listing.index = index
                break
        else:
            listing.index = 0

    @on(ListView.Highlighted, "#project-list")
    def project_highlighted(self, event: ListView.Highlighted) -> None:
        """Load a project as the cursor moves, not only on Enter.

        The window behaves the same way, and a reader expects the pane to
        follow the highlight.
        """
        index = event.list_view.index
        if index is None or not (0 <= index < len(self.project_rows)):
            return
        name = self.project_rows[index].name
        if name == self.selected_project and self._loaded_project == name:
            return
        self.selected_project = name
        self._loaded_project = name
        self.load_project_views()

    def load_project_views(self) -> None:
        name = self.selected_project
        if not name:
            return
        try:
            project = open_project(name)
        except LectureTronError as exc:
            self.query_one("#detail", Static).update(f"[red]{exc}[/]")
            return
        self._render_detail(project)
        self._render_transcript()
        self._render_status()
        self._start_plan()

    def _start_plan(self) -> None:
        """Build the plan for the selected project, one at a time.

        A plan prepares the audio, which costs a decode of the whole
        recording. Clicking through five projects must not queue five
        decodes, so a plan asked for while one runs is coalesced into a
        single follow-up.
        """
        name = self.selected_project
        if not name:
            return
        if self._plan_thread is not None and self._plan_thread.is_alive():
            self._plan_pending = True
            return
        self._plan_pending = False
        self._plan_generation += 1
        generation = self._plan_generation
        self._plan_thread = self._background(functools.partial(self._plan_worker, name, generation))

    def _render_detail(self, project: Any) -> None:
        detail = self.query_one("#detail", Static)
        mark = STATE_MARKS.get(project.state.value, "[dim]--[/]")
        detail.update(
            f"[b]{project.title}[/b]\n"
            f"{mark} {project.state.value} | {format_hms(project.total_duration)} | "
            f"{len(project.sources)} file(s)\n"
            f"[dim]{project.root}[/dim]"
        )

    def _render_transcript(
        self,
        *,
        start: float = 0.0,
        end: float | None = None,
        limit: int = TRANSCRIPT_LIMIT,
    ) -> None:
        view = self.query_one("#transcript-view", RichLog)
        view.clear()
        if not self.selected_project:
            return
        try:
            window = transcript_window(self.selected_project, start=start, end=end, limit=limit)
        except LectureTronError as exc:
            view.write(f"[dim]{exc}[/dim]")
            return
        origin = "final" if window.from_final else "raw"
        view.write(
            f"[dim]{window.total_matches} segment(s) from {window.source.name} ({origin})[/dim]"
        )
        for segment in window.segments:
            view.write(f"[dim]{format_hms(segment.start)}[/dim] {segment.text}")
        if window.has_more:
            remaining = window.total_matches - len(window.segments)
            view.write(f"[dim]... {remaining} more: raise the limit or narrow the range[/dim]")

    def _render_status(self) -> None:
        view = self.query_one("#status-view", RichLog)
        view.clear()
        if not self.selected_project:
            return
        try:
            details = project_info(self.selected_project)
        except LectureTronError as exc:
            view.write(f"[red]{exc}[/red]")
            return
        view.write(f"[b]{details.title}[/b]\n[dim]{details.path}[/dim]")
        view.write(
            f"state {details.state} | language {details.language} | "
            f"audio {details.total_hms} in {len(details.sources)} file(s)"
        )
        view.write(f"created {details.created_at} | updated {details.updated_at}")
        if details.state_db:
            db = details.state_db
            speed = f", {db['realtime_factor']}x realtime" if db["realtime_factor"] else ""
            view.write(
                f"[b]cache[/b] {db['chunks']} chunk(s), {db['segments']} segment(s), "
                f"{format_hms(db['audio_seconds'])} audio, "
                f"{db['size_bytes'] / 1024:.1f} KiB db{speed}"
            )
        else:
            view.write("[dim]no runs recorded yet[/dim]")
        if details.runs:
            view.write("[b]recent runs[/b]")
            for run in details.runs:
                view.write(
                    f"  #{run['id']} {run['state']} {run.get('model') or '-'} "
                    f"{run.get('chunks') or '-'} " + (f"{run['rtf']}x" if run.get("rtf") else "-")
                )
        if details.sources:
            view.write("[b]sources[/b]")
            for source in details.sources:
                view.write(
                    f"  {source['name']} {source['hours']:.2f} h {source['size_mb']:.1f} MiB"
                )
        if details.exports:
            view.write("[b]exports[/b]")
            for entry in details.exports:
                view.write(f"  {entry['name']} {entry['size_bytes'] / 1024:.1f} KiB")

    def _plan_worker(self, name: str, generation: int) -> None:
        """Build a plan off the UI thread and hand it back only if it is current.

        Preparing audio for a long lecture takes seconds. Without the
        generation check, a plan for the project you just left lands in the
        table beside the project you are now reading.

        The plan comes from the same settings resolution a run uses, under
        the profile in effect, so the plan matches the run.
        """
        try:
            info = plan_for(
                name,
                options=RequestOptions(profile=self._profile or None),
                log_to_console=False,
            )
        except LectureTronError as exc:
            self._post(self._show_error, str(exc))
        except Exception as exc:  # pragma: no cover - unexpected planner failure
            log.debug("plan unavailable: %s", exc, exc_info=True)
            self._post(self._set_status, f"chunk plan unavailable: {exc}")
        else:
            self._post(self._render_plan_if_current, name, generation, info)
        self._post(self._plan_finished)

    def _plan_finished(self) -> None:
        """Start the plan that was asked for while this one was running."""
        self._plan_thread = None
        if not self._plan_pending:
            return
        self._start_plan()

    def _render_plan_if_current(self, name: str, generation: int, info: Any) -> None:
        if generation != self._plan_generation or name != self.selected_project:
            log.debug("dropped a stale plan for %s", name)
            return
        self._render_plan(info)

    def _render_plan(self, info: Any) -> None:
        if info.needs_run_first:
            self.query_one("#plan-table", DataTable).clear()
            self._set_status("multi-file project: run it once to prepare the audio")
            return
        self.fill_plan(info.plan, note=info.describe())

    def fill_plan(self, plan: Any, note: str = "") -> None:
        """Show a ChunkPlan in the plan tab."""
        table = self.query_one("#plan-table", DataTable)
        table.clear()
        for chunk in plan.chunks[:PLAN_ROW_LIMIT]:
            table.add_row(
                str(chunk.index),
                f"{chunk.core.start:.1f}-{chunk.core.end:.1f}",
                f"{chunk.audio.start:.1f}-{chunk.audio.end:.1f}",
                f"{chunk.overlap_before:.1f}/{chunk.overlap_after:.1f}",
                chunk.kind.value,
            )
        parts = [f"plan: {len(plan)} chunk(s)"]
        if note:
            parts.append(note)
        parts.append(f"fingerprint {plan.fingerprint[:12]}")
        self._set_status(", ".join(parts))

    # -- run log ----------------------------------------------------------
    def append_log(self, kind: str, message: str) -> None:
        self.run_log.add(kind, message)
        try:
            view = self.query_one("#log-view", RichLog)
        except Exception:  # pragma: no cover - the app is tearing down
            return
        style = LOG_STYLES.get(kind, "")
        view.write(f"[{style}]{message}[/]" if style else message)
        stripped = message.strip()
        self._set_status(stripped.splitlines()[0][:160] if stripped else "ready")

    # -- commands palette -------------------------------------------------
    def _commands(self) -> list[tuple[str, str, str]]:
        return [
            ("New project", "create a project and attach audio", "prompt_new_project"),
            ("Add audio files", "attach more audio to the project", "prompt_add_sources"),
            ("Remove project", "delete this project directory", "prompt_remove_project"),
            ("Refresh project list", "re-read the projects directory", "refresh_projects"),
            ("Project info and status", "manifest, cache and run journal", "show_tab('status')"),
            ("Run project", "transcribe with the full option set", "prompt_run"),
            ("Resume project", "continue an interrupted run", "prompt_resume"),
            ("Cancel run", "stop after the chunk in flight", "cancel_run"),
            ("Stop recording", "finish the microphone recording", "stop_recording"),
            ("Show transcript range", "read a window of the transcript", "prompt_show_range"),
            ("Export transcript", "write txt srt vtt md json csv docx", "prompt_export"),
            ("Clean derived artefacts", "drop prepared audio, chunks and cache", "prompt_clean"),
            ("Probe audio files", "duration, rate, channels, codec", "prompt_probe"),
            ("Record from microphone", "capture a wav for a project", "prompt_record"),
            ("Convert Whisper checkpoint", "build a CTranslate2 model", "prompt_convert"),
            ("Chunk plan tab", "chunks the planner would use", "show_tab('plan')"),
            ("Doctor", "GPU, ffmpeg, deps, model fit", "prompt_doctor"),
            ("Model catalog", "engines, VRAM, Persian support", "prompt_models"),
            ("Quantized variants", "declared variants and their sizes", "prompt_variants"),
            ("Profiles", "the built-in settings profiles", "prompt_profiles"),
            ("Config: show", "the effective configuration", "prompt_config_show"),
            ("Config: paths", "config, data, projects, models, cache", "prompt_config_paths"),
            ("Config: get one value", "read a dotted key", "prompt_config_get"),
            ("Config: set a value", "persist one dotted key", "prompt_config_set"),
            ("Config: write starter file", "create a commented config", "prompt_config_init"),
            ("Config: env overrides", "LECTURETRON_* in effect", "prompt_config_env"),
            ("Transcript tab", "read the transcript", "show_tab('transcript')"),
            ("Run log tab", "phases and chunk results", "show_tab('log')"),
        ]

    def action_open_commands(self) -> None:
        self.push_screen(CommandPaletteScreen(self._commands()), self._palette_choice)

    def _palette_choice(self, action: str | None) -> None:
        if not action:
            return
        target, _, argument = action.partition("(")
        method = getattr(self, f"action_{target}", None)
        if method is None:  # pragma: no cover - palette and actions agree
            return
        if argument:
            method(argument.strip("'\" "))
        else:
            method()

    def action_show_tab(self, tab: str) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        try:
            tabs.get_pane(tab)
        except Exception:
            log.debug("no tab named %r", tab)
            return
        tabs.active = tab

    # -- project lifecycle ------------------------------------------------
    def action_prompt_new_project(self) -> None:
        fields = [
            Field("name", "name", "text", "", placeholder="CS101 week 3"),
            Field("title", "title", "text", "", placeholder="blank uses the name"),
            Field(
                "language",
                "language",
                "select",
                LANGUAGE_DEFAULT,
                options=(("fa", "fa"), ("en", "en")),
            ),
            Field(
                "sources",
                "audio files",
                "text",
                "",
                placeholder="one path per line, or separated by commas",
            ),
            Field("move", "move the files instead of copying", "checkbox", False),
            Field("dry_run", "probe only, write nothing", "checkbox", False),
        ]
        self.push_screen(
            FormScreen("New project", fields, submit_label="Create"),
            self._new_project_submitted,
        )

    def _new_project_submitted(self, values: dict[str, Any] | None) -> None:
        if not values:
            return
        sources = parse_path_list(values["sources"])
        if not sources:
            self._show_error("give at least one audio file")
            return
        try:
            result = create_project(
                values["name"],
                sources,
                title=values["title"] or None,
                language=str(values["language"] or LANGUAGE_DEFAULT),
                move=bool(values["move"]),
                dry_run=bool(values["dry_run"]),
            )
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        lines = [
            f"{name}: {format_hms(info.duration)}, {info.channels}ch @ "
            f"{info.sample_rate} Hz, {info.codec}"
            for name, info in result.files
        ]
        lines.append("")
        if result.dry_run:
            lines.append(
                f"ok: {len(result.files)} file(s), {result.total_hms} total. Nothing written."
            )
        else:
            self.selected_project = result.name
            self.action_refresh_projects()
            lines.append(f"created {result.name} at {result.root}")
            lines.append(f"{result.total_hms} of audio in {len(result.files)} file(s)")
            lines.append("press r to run it")
        self._show_info("New project", "\n".join(lines))

    def action_prompt_add_sources(self) -> None:
        if not self._require_project():
            return
        fields = [
            Field(
                "sources",
                "audio files",
                "text",
                "",
                placeholder="one path per line, or separated by commas",
            ),
            Field("move", "move the files instead of copying", "checkbox", False),
        ]
        self.push_screen(
            FormScreen("Add audio", fields, submit_label="Attach"),
            self._add_sources_submitted,
        )

    def _add_sources_submitted(self, values: dict[str, Any] | None) -> None:
        if not values or not self.selected_project:
            return
        sources = parse_path_list(values["sources"])
        if not sources:
            self._show_error("give at least one audio file")
            return
        try:
            result = add_sources(self.selected_project, sources, move=bool(values["move"]))
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        lines = [f"+ {name} ({format_hms(info.duration)})" for name, info in result.files]
        lines.append("")
        lines.append(f"project now holds {result.total_hms}")
        self.load_project_views()
        self._show_info("Add audio", "\n".join(lines))

    def action_prompt_remove_project(self) -> None:
        if not self._require_project():
            return
        try:
            project = open_project(self.selected_project)
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        self.push_screen(
            ConfirmScreen(f"delete {project.root} and everything in it?", danger=True),
            self._remove_project_confirmed,
        )

    def _remove_project_confirmed(self, confirmed: bool | None) -> None:
        if not confirmed or not self.selected_project:
            return
        name = self.selected_project
        try:
            root = remove_project(name)
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        self.selected_project = None
        self.action_refresh_projects()
        self._set_status(f"removed {root}")

    def action_prompt_clean(self) -> None:
        if not self._require_project():
            return
        fields = [Field("cache", "also drop the chunk cache", "checkbox", False)]
        self.push_screen(
            FormScreen("Clean", fields, submit_label="Show targets"),
            self._clean_submitted,
        )

    def _clean_submitted(self, values: dict[str, Any] | None) -> None:
        if not values or not self.selected_project:
            return
        name = self.selected_project
        cache = bool(values["cache"])
        try:
            planned = clean_project(name, cache=cache, dry_run=True)
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        if not planned.removed:
            self._show_info("Clean", "nothing to clean")
            return
        listing = "\n".join(f"  remove {path.name}" for path in planned.removed)
        self.push_screen(
            ConfirmScreen(
                f"remove {len(planned.removed)} item(s) from {name}?\n\n{listing}",
                danger=True,
            ),
            lambda confirmed: self._clean_confirmed(name, cache, bool(confirmed)),
        )

    def _clean_confirmed(self, name: str, cache: bool, confirmed: bool | None) -> None:
        if not confirmed:
            return
        try:
            result = clean_project(name, cache=cache)
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        self.append_log("phase", f"cleaned {result.project}: {len(result.removed)} item(s)")
        self.load_project_views()

    # -- running ----------------------------------------------------------
    def action_prompt_run(self) -> None:
        if not self._require_project():
            return
        if self._busy():
            self.notify("a run is already in progress", severity="warning")
            return
        fields = [
            Field(
                "profile",
                "profile",
                "text",
                self._profile,
                placeholder="tiny-vram, persian, noisy",
            ),
            Field("model", "model", "text", "", placeholder="catalog id, or id@variant"),
            Field("device", "device", "select", "", options=DEVICE_CHOICES),
            Field(
                "language", "language", "text", "", placeholder=f"blank keeps {LANGUAGE_DEFAULT}"
            ),
            Field("config", "config file", "text", "", placeholder="optional .toml path"),
            Field(
                "quantization",
                "quantization",
                "text",
                "",
                placeholder="blank keeps the configured one",
            ),
            Field("chunk_seconds", "chunk seconds", "number", ""),
            Field("beam_size", "beam size", "int", ""),
            Field("temperature", "temperature", "number", ""),
            Field("parallel", "parallel workers", "int", "", placeholder="CPU only"),
            Field(
                "formats",
                "export formats",
                "formats",
                self._default_formats(),
                options=tuple((name, name) for name in EXPORT_FORMATS),
            ),
            Field("no_denoise", "no denoise", "checkbox", False),
            Field("no_cache", "no chunk cache", "checkbox", False),
            Field("keep_chunks", "keep per-chunk wavs", "checkbox", False),
            Field("no_postprocess", "skip post-processing (raw)", "checkbox", False),
            Field("dry_run", "dry run with the echo backend", "checkbox", False),
            Field("plan_only", "plan only, load no model", "checkbox", False),
        ]
        self.push_screen(
            FormScreen(f"Run {self.selected_project}", fields, submit_label="Run"),
            self._run_submitted,
        )

    def _run_submitted(self, values: dict[str, Any] | None) -> None:
        if not values or not self.selected_project:
            return
        options = RequestOptions(
            config=Path(values["config"]) if values["config"] else None,
            profile=values["profile"] or None,
            model=values["model"] or None,
            device=values["device"] or None,
            language=values["language"] or None,
        )
        run = RunOptions(
            formats=tuple(values["formats"]) or None,
            quantization=values["quantization"] or None,
            chunk_seconds=values["chunk_seconds"],
            beam_size=values["beam_size"],
            temperature=values["temperature"],
            parallel=values["parallel"],
            no_denoise=bool(values["no_denoise"]),
            no_cache=bool(values["no_cache"]),
            keep_chunks=bool(values["keep_chunks"]),
            no_postprocess=bool(values["no_postprocess"]),
            dry_run=bool(values["dry_run"]),
            plan_only=bool(values["plan_only"]),
        )
        # The profile the run uses becomes the profile the plan view shows,
        # so the plan on screen keeps describing the run.
        self._profile = values["profile"] or ""
        self._start_run(options, run)

    def action_prompt_resume(self) -> None:
        if not self._require_project():
            return
        if self._busy():
            self.notify("a run is already in progress", severity="warning")
            return
        # The profile the run uses becomes the profile the resume uses.
        # Without it the settings fingerprint moves, every chunk misses the
        # cache, and the whole lecture is transcribed again.
        self._start_run(RequestOptions(profile=self._profile or None), None, resume=True)

    def _start_run(
        self,
        options: RequestOptions,
        run: RunOptions | None,
        *,
        resume: bool = False,
    ) -> None:
        control = RunControl()
        self._run_control = control
        name = self.selected_project or ""
        self._run_thread = threading.Thread(
            target=self._run_worker,
            args=(name, options, run, resume, control),
            daemon=True,
        )
        self._run_thread.start()
        self.append_log("start", f"{'resuming' if resume else 'running'} {name}")
        self.action_show_tab("log")

    def _run_worker(
        self,
        name: str,
        options: RequestOptions,
        run: RunOptions | None,
        resume: bool,
        control: RunControl,
    ) -> None:
        reporter = _TuiReporter(self)
        try:
            if resume:
                outcome = resume_project(
                    name,
                    options=options,
                    reporter=reporter,
                    control=control,
                    log_to_console=False,
                )
            else:
                outcome = run_project(
                    name,
                    options=options,
                    run=run,
                    reporter=reporter,
                    control=control,
                    log_to_console=False,
                )
        except KeyboardInterrupt:
            self._post(self.append_log, "error", "interrupted: progress is saved, rerun to resume")
            return
        except LectureTronError as exc:
            self._post(self._show_error, str(exc))
            return
        except Exception as exc:  # pragma: no cover - unexpected backend failure
            log.error("the run failed", exc_info=True)
            self._post(self._show_error, str(exc))
            return
        self._post(self._run_finished, outcome)

    def _run_finished(self, outcome: RunOutcome) -> None:
        self._run_control = None
        if outcome.cancelled:
            self.append_log("phase", f"cancelled {outcome.project}: cached chunks stay reusable")
            self.notify("run cancelled", severity="warning")
            self.action_refresh_projects()
            return
        if outcome.plan_only and outcome.plan is not None:
            self.fill_plan(outcome.plan)
            self.append_log("finish", "plan only: no model loaded")
            return
        summary = outcome.summary
        if summary is None:  # pragma: no cover - a completed run always has one
            self._show_error("the run produced no summary")
            return
        self.append_log("finish", summary.line())
        for note in summary.notes:
            self.append_log("info", f"  {note}")
        for path in summary.exports:
            self.append_log("phase", f"  -> {path}")
        if summary.state.value == "done":
            self.notify("run finished")
        else:
            self.notify(f"run finished with state {summary.state.value}", severity="warning")
        self.action_refresh_projects()
        self._render_transcript()

    def action_cancel_run(self) -> None:
        control = self._run_control
        if control is None or not self._busy():
            self.notify("no run in progress")
            return
        control.request_cancel()
        self._set_status("cancelling: the chunk in flight finishes first")

    # -- transcripts and exports ------------------------------------------
    def action_prompt_show_range(self) -> None:
        if not self._require_project():
            return
        fields = [
            Field("start", "from seconds", "number", "0"),
            Field("end", "to seconds", "number", "", placeholder="blank runs to the end"),
            Field("limit", "max segments", "int", "30"),
        ]
        self.push_screen(
            FormScreen("Transcript range", fields, submit_label="Show"),
            self._show_range_submitted,
        )

    def _show_range_submitted(self, values: dict[str, Any] | None) -> None:
        if not values:
            return
        self._render_transcript(
            start=float(values["start"] or 0.0),
            end=values["end"],
            limit=int(values["limit"] or 30),
        )
        self.action_show_tab("transcript")

    def action_prompt_export(self) -> None:
        if not self._require_project():
            return
        fields = [
            Field(
                "formats",
                "formats",
                "formats",
                self._default_formats(),
                options=tuple((name, name) for name in EXPORT_FORMATS),
            ),
            Field(
                "out", "output directory", "text", "", placeholder="blank writes into the project"
            ),
            Field(
                "input", "transcript json", "text", "", placeholder="blank uses the project final"
            ),
            Field("dry_run", "dry run, write nothing", "checkbox", False),
        ]
        self.push_screen(
            FormScreen(f"Export {self.selected_project}", fields, submit_label="Export"),
            self._export_submitted,
        )

    def _export_submitted(self, values: dict[str, Any] | None) -> None:
        if not values or not self.selected_project:
            return
        name = self.selected_project
        self._background(lambda: self._export_worker(name, values))

    def _export_worker(self, name: str, values: dict[str, Any]) -> None:
        try:
            settings = settings_for(RequestOptions(), log_to_console=False)
            result = export_transcript(
                name,
                settings=settings,
                formats=[str(item) for item in values["formats"]] or None,
                out=Path(values["out"]) if values["out"] else None,
                input_path=Path(values["input"]) if values["input"] else None,
                dry_run=bool(values["dry_run"]),
            )
        except LectureTronError as exc:
            self._post(self._show_error, str(exc))
            return
        except Exception as exc:  # pragma: no cover - unexpected export failure
            log.error("the export failed", exc_info=True)
            self._post(self._show_error, str(exc))
            return
        self._post(self._export_finished, result)

    def _export_finished(self, result: ExportResult) -> None:
        if result.dry_run:
            self._show_info(
                "Export",
                f"{result.segment_count} segment(s), formats: {', '.join(result.formats)}",
            )
            return
        for path in result.paths:
            self.append_log("phase", f"exported -> {path}")
        self.append_log("finish", f"exported {len(result.paths)} file(s) for {result.project}")
        self._render_status()

    # -- audio tools ------------------------------------------------------
    def action_prompt_probe(self) -> None:
        fields = [
            Field(
                "paths",
                "files",
                "text",
                "",
                placeholder="one path per line, or separated by commas",
            ),
        ]
        self.push_screen(
            FormScreen("Probe audio", fields, submit_label="Probe"),
            self._probe_submitted,
        )

    def _probe_submitted(self, values: dict[str, Any] | None) -> None:
        if not values:
            return
        paths = parse_path_list(values["paths"])
        if not paths:
            self._show_error("give at least one file")
            return
        rows = probe_files(paths)
        lines: list[str] = []
        for row in rows:
            if row.error:
                lines.append(f"{row.path}: {row.error}")
                continue
            info = row.info
            assert info is not None
            lines.append(
                f"{row.path.name}: {format_hms(info.duration)}, {info.channels}ch @ "
                f"{info.sample_rate} Hz, {info.codec}, "
                f"{info.size_bytes / 1024 / 1024:.1f} MiB"
            )
        self._show_info("Probe", "\n".join(lines))

    def action_prompt_record(self) -> None:
        fields = [
            Field("output", "output wav", "text", "recording.wav"),
            Field("device", "input device index", "int", "", placeholder="blank uses the default"),
            Field("sample_rate", "sample rate", "int", "16000"),
            Field("channels", "channels", "int", "1"),
            Field("duration", "seconds", "number", "", placeholder="blank records until stopped"),
        ]
        self.push_screen(
            FormScreen("Record", fields, submit_label="Record"),
            self._record_submitted,
        )

    def _record_submitted(self, values: dict[str, Any] | None) -> None:
        if not values:
            return
        stop = threading.Event()
        self._record_stop = stop
        self._record_thread = threading.Thread(
            target=self._record_worker, args=(values, stop), daemon=True
        )
        self._record_thread.start()
        self.append_log("start", f"recording to {values['output']}")
        self.notify("recording: run the stop recording command to finish", timeout=6)

    def _record_worker(self, values: dict[str, Any], stop: threading.Event) -> None:
        def on_progress(elapsed: float) -> None:
            self._post(self._set_status, f"recording {elapsed:.0f}s: stop recording to finish")

        try:
            result = record_audio(
                Path(values["output"]),
                device=int(values["device"]) if values["device"] else None,
                sample_rate=int(values["sample_rate"] or 16_000),
                channels=int(values["channels"] or 1),
                duration=values["duration"],
                on_progress=on_progress,
                stop_event=stop,
            )
        except LectureTronError as exc:
            self._post(self._show_error, str(exc))
            return
        except Exception as exc:  # pragma: no cover - sounddevice failure
            log.error("the recording failed", exc_info=True)
            self._post(self._show_error, str(exc))
            return
        self._post(self._record_finished, result)

    def _record_finished(self, result: RecordResult) -> None:
        self._record_stop = None
        self.append_log("finish", f"recorded {result.elapsed_s:.0f}s -> {result.path}")
        self.notify(f"recorded {result.elapsed_s:.0f}s to {result.path}")

    def action_stop_recording(self) -> None:
        stop = self._record_stop
        if stop is None:
            self.notify("no recording in progress")
            return
        stop.set()
        self._set_status("finishing the recording...")

    def action_prompt_convert(self) -> None:
        fields = [
            Field("repo", "HF repo id", "text", "", placeholder="owner/model"),
            Field("out", "output directory", "text", "", placeholder="where the build goes"),
            Field("quantization", "quantization", "text", "int8"),
            Field("compute_type", "compute type", "text", "int8_float16"),
            Field("force", "overwrite an existing conversion", "checkbox", False),
            Field("dry_run", "dry run, convert nothing", "checkbox", False),
        ]
        self.push_screen(
            FormScreen("Convert model", fields, submit_label="Convert"),
            self._convert_submitted,
        )

    def _convert_submitted(self, values: dict[str, Any] | None) -> None:
        if not values:
            return
        if not values["repo"] or not values["out"]:
            self._show_error("a repo id and an output directory are both required")
            return
        self._background(lambda: self._convert_worker(values))

    def _convert_worker(self, values: dict[str, Any]) -> None:
        try:
            result = convert_model(
                str(values["repo"]),
                Path(values["out"]),
                quantization=str(values["quantization"] or "int8"),
                compute_type=str(values["compute_type"] or "int8_float16"),
                force=bool(values["force"]),
                dry_run=bool(values["dry_run"]),
            )
        except LectureTronError as exc:
            self._post(self._show_error, str(exc))
            return
        except Exception as exc:  # pragma: no cover - unexpected converter failure
            log.error("the conversion failed", exc_info=True)
            self._post(self._show_error, str(exc))
            return
        self._post(self._convert_finished, result)

    def _convert_finished(self, result: ConvertResult) -> None:
        if result.dry_run:
            self._show_info(
                "Convert model",
                f"source {result.source}\noutput {result.output}\n"
                f"quantization {result.quantization}\ncompute type {result.compute_type}\n\n"
                "dry run: nothing written",
            )
            return
        self._show_info(
            "Convert model",
            "\n".join(
                [
                    f"converted {result.source}",
                    f"into {result.path}",
                    "",
                    "point LECTURETRON at it:",
                    "  config set model.model_id whisper-small",
                    f"  # then set the spec repo in lecturetron/types/model.py to: {result.path}",
                ]
            ),
        )

    # -- machine, catalog and configuration -------------------------------
    def action_prompt_doctor(self) -> None:
        self._background(self._doctor_worker)

    def _doctor_worker(self) -> None:
        try:
            report = doctor_report(RequestOptions(), log_to_console=False)
        except LectureTronError as exc:
            self._post(self._show_error, str(exc))
            return
        lines = [
            f"{'ok  ' if check.ok else 'MISS'}  {check.name}: {check.detail}"
            for check in report.checks
        ]
        vram = vram_picture()
        free = vram["free_gb"]
        ready = [model for model in report.models if model["usable"]]
        if ready:
            lines.append("")
            lines.append(
                f"Available models for this machine "
                f"(~{vram['total_gb']:.1f} GiB VRAM, {free:.1f} GiB free)"
            )
            for model in ready:
                needed = model["min_vram_gb"]
                fits = model_fits(needed, free)
                lines.append(
                    f"  {'fits' if fits else 'tight':<6} {model['id']:<26} {needed or '-'}"
                )
        else:
            lines.append("")
            lines.append("No catalog entry has a checkpoint id configured.")
        lines.append("")
        lines.append(f"config dir: {report.config_dir}")
        self._post(self._show_info, "doctor", "\n".join(lines))

    def action_prompt_models(self) -> None:
        self._background(self._models_worker)

    def _models_worker(self) -> None:
        try:
            rows = models_rows()
        except LectureTronError as exc:
            self._post(self._show_error, str(exc))
            return
        lines = [f"{'id':<28}{'family':<12}{'persian':<10}{'min vram':<10}state"]
        for row in rows:
            if row["implemented"] and row["usable"]:
                state = "ready"
            elif row["implemented"]:
                state = "no repo id"
            elif row["usable"]:
                state = "not implemented"
            else:
                state = "skeleton"
            vram = f"{row['min_vram_gb']:.1f}G" if row["min_vram_gb"] else "-"
            lines.append(f"{row['id']:<28}{row['family']:<12}{row['persian']:<10}{vram:<10}{state}")
        self._post(self._show_info, "model catalog", "\n".join(lines))

    def action_prompt_variants(self) -> None:
        self._background(self._variants_worker)

    def _variants_worker(self) -> None:
        try:
            rows = variant_rows()
        except LectureTronError as exc:
            self._post(self._show_error, str(exc))
            return
        lines = [f"{'model':<28}{'variant':<20}{'format':<12}{'bits':<8}~GB repo"]
        for row in rows:
            if row.base_checkpoint:
                variant = "(base checkpoint)"
            else:
                variant = ("*" if row.verified else " ") + row.variant
            lines.append(
                f"{row.model:<28}{variant:<20}{row.format:<12}{row.bits:<8}"
                f"{row.approx_gb} {row.repo}"
            )
        lines.append("")
        lines.append("* = repo checked against upstream docs or the Hub API.")
        self._post(self._show_info, "quantized variants", "\n".join(lines))

    def action_prompt_profiles(self) -> None:
        try:
            rows = profiles_rows()
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        body = "\n\n".join(f"{name}\n    {description}" for name, description in rows)
        self._show_info("profiles", body)

    def action_prompt_config_show(self) -> None:
        try:
            view = config_view()
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        state = "exists" if view.exists else "may not exist"
        self._show_info("config", f"{view.as_json_text()}\n\nuser config: {view.path} ({state})")

    def action_prompt_config_paths(self) -> None:
        try:
            rows = config_paths()
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        self._show_info("config paths", "\n".join(f"{kind:<10}{path}" for kind, path in rows))

    def action_prompt_config_env(self) -> None:
        found = config_env_vars()
        if not found:
            self._show_info("env overrides", "no LECTURETRON_* variables set")
            return
        self._show_info(
            "env overrides", "\n".join(f"{key}={value}" for key, value in sorted(found.items()))
        )

    def action_prompt_config_get(self) -> None:
        fields = [Field("key", "dotted key", "text", "", placeholder="chunking.target_seconds")]
        self.push_screen(
            FormScreen("Config get", fields, submit_label="Get"),
            self._config_get_submitted,
        )

    def _config_get_submitted(self, values: dict[str, Any] | None) -> None:
        if not values:
            return
        try:
            value = config_get(str(values["key"]))
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        self._show_info("Config get", f"{values['key']} = {json.dumps(value, default=str)}")

    def action_prompt_config_set(self) -> None:
        fields = [
            Field("key", "dotted key", "text", "", placeholder="chunking.target_seconds"),
            Field("value", "value", "text", "", placeholder="18, true, or any text"),
        ]
        self.push_screen(
            FormScreen("Config set", fields, submit_label="Set"),
            self._config_set_submitted,
        )

    def _config_set_submitted(self, values: dict[str, Any] | None) -> None:
        if not values:
            return
        try:
            path, parsed = config_set(str(values["key"]), str(values["value"]))
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        self.append_log("finish", f"set {values['key']} = {parsed!r} in {path}")

    def action_prompt_config_init(self) -> None:
        path = user_config_path()
        if path.exists():
            self.push_screen(
                ConfirmScreen(f"{path} exists. overwrite it?", danger=True),
                self._config_init_confirmed,
            )
        else:
            self._config_init_confirmed(True)

    def _config_init_confirmed(self, confirmed: bool | None) -> None:
        if not confirmed:
            return
        try:
            path = config_init(force=True)
        except LectureTronError as exc:
            self._show_error(str(exc))
            return
        self.append_log("finish", f"wrote {path}")


class _TuiReporter(ProgressReporter):
    """Marshals pipeline progress onto the Textual event loop."""

    def __init__(self, app: LectureTronTextualApp) -> None:
        self._app = app

    def on_start(self, plan: Any, *, model_id: str, device: str) -> None:
        self._app._post(
            self._app.append_log,
            "start",
            f"plan: {plan.describe()} | {model_id} on {device}",
        )

    def on_chunk(self, chunk: Any, result: Any) -> None:
        first = result.segments[0].text[:50] if result.segments else ""
        kind = "cached" if result.cached else "chunk"
        speed = f" {result.realtime_factor:.1f}x" if result.realtime_factor else ""
        self._app._post(
            self._app.append_log,
            kind,
            f"{chunk.core.start / 60:8.1f}m {kind:<7}{speed:<7} {first}",
        )

    def on_phase(self, phase: str, message: str = "") -> None:
        self._app._post(self._app.append_log, "phase", f"[{phase}] {message}".rstrip())

    def on_chunk_failed(self, chunk: Any, exc: BaseException | None = None) -> None:
        """A chunk that failed. The run carries on, and the reader sees it."""
        detail = f" {exc}" if exc else ""
        self._app._post(
            self._app.append_log,
            "error",
            f"{chunk.core.start / 60:8.1f}m failed{detail}",
        )

    def on_finish(self, summary: Any) -> None:
        self._app._post(self._app.append_log, "finish", summary.line())

    def on_error(self, exc: BaseException) -> None:
        self._app._post(self._app.append_log, "error", str(exc))
