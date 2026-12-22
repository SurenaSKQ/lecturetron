"""The main window.

Projects sit on the left, and transcript, chunk plan, status and run log fill
four tabs on the right. Every action calls lecturetron.ops, so the window
offers the commands the CLI and the TUI offer. BackgroundTask runs the long
ones on their own thread and reports back over signals, and RunControl stops a
run the way Ctrl+C does in a terminal.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from lecturetron import __app_name__, __version__
from lecturetron.audio.io import waveform_peaks
from lecturetron.config import load_settings
from lecturetron.errors import LectureTronError
from lecturetron.gui.audio import AudioPanel
from lecturetron.gui.dialogs import (
    AddSourcesDialog,
    CleanDialog,
    ConfigGetDialog,
    ConfigSetDialog,
    ConfirmDialog,
    ConvertDialog,
    ExportDialog,
    InfoDialog,
    NewProjectDialog,
    ProbeDialog,
    RecordDialog,
    RunDialog,
    TableDialog,
    TranscriptRangeDialog,
)
from lecturetron.gui.theme import state_label
from lecturetron.gui.views import ChunkGrid, ProjectDelegate, RunProgressPanel, TranscriptView
from lecturetron.gui.worker import BackgroundTask, ChunkProgress, RunStarted, SignalReporter
from lecturetron.gui.workspace import NAVIGATION, InspectorPanel
from lecturetron.logging_setup import get_logger
from lecturetron.ops import (
    ConvertResult,
    ExportResult,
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

log = get_logger(__name__)

__all__ = ["LectureTronWindow"]

#: How long closeEvent waits for a worker thread to notice a cancel.
_CLOSE_WAIT_MS = 3_000


class LectureTronWindow(QMainWindow):
    """Browse projects, run transcription, export and read transcripts."""

    def __init__(self, project_name: str | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"{__app_name__} {__version__}")
        self.project_rows: list[Any] = []
        self.selected_project: str | None = project_name
        self._task: BackgroundTask | None = None
        self._plan_task: BackgroundTask | None = None
        #: Every plan thread, so the window waits for the stale ones too.
        self._plan_tasks: list[BackgroundTask] = []
        self._plan_generation = 0
        self._loaded_project: str | None = None
        self._project: Any = None
        self._run_control: RunControl | None = None
        self._record_stop: threading.Event | None = None
        # A close asked for while a task runs waits for the task to end.
        self._close_requested = False
        # The profile the plan view and the run dialog both use, so the plan
        # on screen describes the run that follows it.
        self._profile: str = ""
        # The catalog rows for the combo boxes of the run dialog.
        self._catalog_rows: dict[str, Any] | None = None
        # How long the audio of the selected project is.
        self._audio_seconds = 0.0

        self._build_ui()
        self._build_toolbar()
        self._build_menu()
        self.refresh_projects()

    # -- construction ------------------------------------------------------
    def _build_ui(self) -> None:
        self.workspace_nav = QListWidget()
        self.workspace_nav.setAccessibleName("Workspace navigation")
        self.workspace_nav.setMaximumHeight(190)
        for nav_label in NAVIGATION:
            item = QListWidgetItem(nav_label)
            item.setData(Qt.ItemDataRole.UserRole, nav_label)
            self.workspace_nav.addItem(item)
        self.workspace_nav.currentRowChanged.connect(self._navigate_workspace)
        self.workspace_nav.setCurrentRow(1)

        self.projects = QListWidget()
        self.projects.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.projects.currentRowChanged.connect(self._on_project_selected)
        self.projects.setItemDelegate(ProjectDelegate(self.projects))

        self.detail = QLabel("no project selected")
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet("padding: 4px; color: palette(mid);")

        sidebar = QWidget()
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.addWidget(self.workspace_nav)
        sidebar_layout.addWidget(QLabel("PROJECTS"))
        # The directory that was looked at, so a reader who sees no
        # projects knows where to look.
        self.projects_root = QLabel(projects_root_label())
        self.projects_root.setStyleSheet("padding: 0 6px 4px 6px; color: palette(mid);")
        self.projects_root.setToolTip(projects_root_label(full=True))
        sidebar_layout.addWidget(self.projects_root)
        sidebar_layout.addWidget(self.projects, 1)
        sidebar_layout.addWidget(self.detail)

        self.transcript = TranscriptView()
        self.status_view = _read_only_view()
        self.log_view = _read_only_view()
        self.plan_table = QTableWidget(0, 5)
        self.plan_table.setHorizontalHeaderLabels(["#", "core", "audio", "pad L/R", "kind"])
        self.plan_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.plan_table.verticalHeader()
        if header is not None:
            header.setVisible(False)

        # The plan is a picture first and a table second: the timeline
        # shows where the speech in the recording is, and the table gives
        # the numbers behind a band that looks wrong.
        self.plan_grid = ChunkGrid()
        self.plan_grid.chunkPicked.connect(self._on_chunk_picked)
        plan_pane = QWidget()
        self.plan_pane = plan_pane
        plan_layout = QVBoxLayout(plan_pane)
        plan_layout.setContentsMargins(0, 0, 0, 0)
        plan_layout.setSpacing(4)
        plan_layout.addWidget(self.plan_grid)
        plan_layout.addWidget(self.plan_table, 1)

        self.tabs = QTabWidget()
        # The audio sits above the transcript, because the two belong
        # together: a reader clicks a line to hear it, and hears the
        # audio to know which line to look at.
        self.audio = AudioPanel()
        self.audio.seekRequested.connect(self._play_from)
        self.transcript.seekRequested.connect(self._play_from)
        self.audio.positionChanged.connect(self._follow_audio)

        transcript_pane = QWidget()
        transcript_layout = QVBoxLayout(transcript_pane)
        transcript_layout.setContentsMargins(8, 8, 8, 8)
        transcript_layout.setSpacing(6)
        transcript_layout.addWidget(self.audio)
        transcript_layout.addWidget(self.transcript, 1)
        self.transcript_pane = transcript_pane

        self.tabs.addTab(transcript_pane, "Transcript")
        self.tabs.addTab(plan_pane, "Chunk plan")
        self.tabs.addTab(self.status_view, "Status")
        self.tabs.addTab(self.log_view, "Run log")

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(sidebar)
        splitter.addWidget(self.tabs)
        self.inspector = InspectorPanel(self)
        self.inspector.set_record("Selection", "Select a segment, chunk, run, or export to inspect it.")
        splitter.addWidget(self.inspector)
        splitter.setStretchFactor(1, 3)

        # The progress of a run belongs above everything, where it is
        # seen without changing tabs. It is hidden until a run starts.
        self.progress = RunProgressPanel()
        self.progress.cancelRequested.connect(self.cancel_run)
        self.progress.setVisible(False)

        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.progress)
        central_layout.addWidget(splitter, 1)
        self.setCentralWidget(central)
        self.status = QStatusBar()
        self.setStatusBar(self.status)

        # The status bar holds the state of the window, so a message that
        # comes and goes does not wipe out what the reader needs to know.
        self._state_project = QLabel("")
        self._state_model = QLabel("")
        self._state_device = QLabel("")
        for label in (self._state_project, self._state_model, self._state_device):
            label.setStyleSheet("padding: 0 10px; color: palette(mid);")
            self.status.addPermanentWidget(label)

        # The elapsed time and the estimate need a tick of their own, or
        # they only move when a chunk finishes, which can be minutes.
        self._clock = QTimer(self)
        self._clock.setInterval(1_000)
        self._clock.timeout.connect(self._tick_clock)
        self._run_started_at = 0.0
        self._run_total = 0

    def _navigate_workspace(self, row: int) -> None:
        """Map persistent workspace navigation onto the existing views."""
        if row < 0:
            return
        item = self.workspace_nav.item(row)
        if item is None:
            return
        page = item.data(Qt.ItemDataRole.UserRole)
        targets = {"Overview": 2, "Transcript": 0, "Audio": 0, "Runs": 1, "Exports": 0, "Settings": 2}
        if page in targets and hasattr(self, "tabs"):
            self.tabs.setCurrentIndex(targets[page])

    def _build_toolbar(self) -> None:
        """The actions a reader reaches for, on the window and not in a menu.

        A reader who opens the application should be able to see that it
        transcribes, and should not have to read the menu bar to find the
        button that starts a run.
        """
        bar = QToolBar("Main", self)
        bar.setObjectName("main-toolbar")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(bar)
        self.toolbar = bar

        _tool_action(bar, "New project", self.new_project, "Ctrl+N")
        _tool_action(bar, "Add audio", self.add_sources, "Ctrl+A")
        bar.addSeparator()
        _tool_action(bar, "Run", self.run_project, "Ctrl+R")
        _tool_action(bar, "Resume", self.resume_project, "Ctrl+Shift+R")
        self.cancel_action = _tool_action(bar, "Cancel", self.cancel_run, "Ctrl+.")
        bar.addSeparator()
        _tool_action(bar, "Export", self.export_transcript, "Ctrl+E")
        _tool_action(bar, "Refresh", self.refresh_projects, "F5")
        self.cancel_action.setEnabled(False)

    def _build_menu(self) -> None:
        bar = self.menuBar()
        assert bar is not None

        project_menu = _menu(bar, "&Project")
        _add_action(project_menu, "&New project...", self.new_project, "Ctrl+N")
        _add_action(project_menu, "&Add audio...", self.add_sources, "Ctrl+A")
        _add_action(project_menu, "&Remove project...", self.remove_project)
        project_menu.addSeparator()
        _add_action(project_menu, "&Info and status...", self.show_info_and_status, "Ctrl+I")
        _add_action(project_menu, "Chunk &plan...", self.show_chunk_plan, "Ctrl+P")
        project_menu.addSeparator()
        _add_action(project_menu, "&Refresh", self.refresh_projects, "F5")
        project_menu.addSeparator()
        _add_action(project_menu, "&Quit", self.close, "Ctrl+Q")

        run_menu = _menu(bar, "&Run")
        _add_action(run_menu, "&Run project...", self.run_project, "Ctrl+R")
        _add_action(run_menu, "&Resume project", self.resume_project, "Ctrl+Shift+R")
        _add_action(run_menu, "&Cancel run", self.cancel_run, "Ctrl+.")
        _add_action(run_menu, "&Stop recording", self.stop_recording)

        transcript_menu = _menu(bar, "&Transcript")
        _add_action(transcript_menu, "Show &range...", self.show_range)
        _add_action(transcript_menu, "&Export...", self.export_transcript, "Ctrl+E")
        transcript_menu.addSeparator()
        _add_action(transcript_menu, "&Probe audio files...", self.probe_files)
        transcript_menu.addSeparator()
        _add_action(transcript_menu, "&Clean derived artefacts...", self.clean)

        tools_menu = _menu(bar, "&Tools")
        _add_action(tools_menu, "&Record from microphone...", self.record)
        _add_action(tools_menu, "&Convert checkpoint...", self.convert_model)

        info_menu = _menu(bar, "&Machine")
        _add_action(info_menu, "&Doctor...", self.show_doctor)
        _add_action(info_menu, "&Model catalog...", self.show_models)
        _add_action(info_menu, "&Quantized variants...", self.show_variants)
        _add_action(info_menu, "&Profiles...", self.show_profiles)

        config_menu = _menu(bar, "&Config")
        _add_action(config_menu, "&Show...", self.show_config)
        _add_action(config_menu, "&Paths...", self.show_config_paths)
        _add_action(config_menu, "Read a &value...", self.show_config_get)
        _add_action(config_menu, "&Env overrides...", self.show_config_env)
        config_menu.addSeparator()
        _add_action(config_menu, "&Set a value...", self.set_config_value)
        _add_action(config_menu, "Write &starter file...", self.init_config)

        help_menu = _menu(bar, "&Help")
        _add_action(help_menu, "&About", self.show_about)

    # -- plumbing ----------------------------------------------------------
    def _say(self, message: str) -> None:
        """A message that comes and goes."""
        self.status.showMessage(message, 8_000)

    def _set_state(
        self,
        *,
        project: str | None = None,
        model: str | None = None,
        device: str | None = None,
    ) -> None:
        """Say what the window is looking at and what is running."""
        if project is not None:
            self._state_project.setText(project)
        if model is not None:
            self._state_model.setText(f"model: {model}" if model else "")
        if device is not None:
            self._state_device.setText(f"device: {device}" if device else "")

    def _log(self, message: str) -> None:
        self.log_view.appendPlainText(message)
        self._say(message.splitlines()[0][:160] if message else "")

    def _error(self, message: str) -> None:
        self._log(f"error: {message}")
        QMessageBox.warning(self, __app_name__, message)

    def _info(self, title: str, body: str) -> None:
        InfoDialog(title, body, self).exec()

    def _busy(self) -> bool:
        return self._task is not None and self._task.isRunning()

    def _require_project(self) -> str | None:
        """The selected project name, or None after telling the user to pick one."""
        name = self.selected_project
        if not name:
            self._say("select a project first")
            return None
        return name

    def _start(
        self,
        target: Callable[[], Any] | None = None,
        *,
        on_success: Callable[[Any], None],
        reporter: SignalReporter | None = None,
        task: BackgroundTask | None = None,
    ) -> None:
        """Run one ops call on a worker thread."""
        if self._busy():
            self._say("a task is already running")
            return
        if task is None:
            assert target is not None
            task = BackgroundTask(target, self)
        if reporter is not None:
            task.chunk.connect(self._on_chunk)
            task.chunkFailed.connect(self._on_chunk)
            task.runStarted.connect(self._run_begun)
        task.succeeded.connect(on_success)
        task.failed.connect(self._error)
        task.phase.connect(self._log)
        task.finished.connect(self._task_finished)
        self._task = task
        task.start()

    def _task_finished(self) -> None:
        self._run_control = None
        self._record_stop = None
        self._task = None
        self._run_ended()
        self._close_when_idle()

    def _running_tasks(self) -> list[BackgroundTask]:
        """The worker threads that are still running.

        Every plan thread counts, not only the newest one. A plan that was
        already running keeps going, and the window must not be destroyed
        while it does.
        """
        running = []
        for task in [self._task, *self._plan_tasks, self._plan_task]:
            if task is not None and task.isRunning() and task not in running:
                running.append(task)
        return running

    def _close_when_idle(self) -> None:
        """Close the window once no worker thread is running.

        A QThread that is destroyed while it runs aborts the process, so a
        close asked for during a task waits for the task to end.
        """
        if not self._close_requested:
            return
        if self._running_tasks():
            return
        self._close_requested = False
        self.close()

    def closeEvent(self, event: Any) -> None:
        """Ask before leaving a running task, then let it unwind.

        A QThread that is destroyed while it runs aborts the whole process,
        so the window refuses to close until the workers have stopped. A
        close asked for during a task is remembered, and the window closes by
        itself when the task ends. A run cancelled here keeps every chunk
        already committed, the same outcome Ctrl+C gives in the terminal.
        """
        running = self._running_tasks()
        if not running:
            super().closeEvent(event)
            return
        question = QMessageBox.question(
            self,
            __app_name__,
            "A task is still running. Stop it and close?",
        )
        if question != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        if self._run_control is not None:
            self._run_control.request_cancel()
        if self._record_stop is not None:
            self._record_stop.set()
        self._close_requested = True
        for task in running:
            task.wait(_CLOSE_WAIT_MS)
        if self._running_tasks():
            self._say("stopping the task; the window closes when it finishes")
            event.ignore()
            return
        self._close_requested = False
        super().closeEvent(event)

    def _on_chunk(self, progress: ChunkProgress) -> None:
        """A chunk of the run finished."""
        self.progress.chunk_done(progress.index, progress.state)
        if progress.state == "failed":
            self._log(f"  chunk {progress.index} failed: {progress.error}")
            return
        # The transcript fills in as the chunks arrive, so a three hour
        # run shows its text while it is still going.
        self.transcript.append_segments(progress.segments)
        rate = f" {progress.realtime_factor:.1f}x" if progress.realtime_factor else ""
        self._log(f"  {progress.start / 60:.1f}m {progress.state}{rate}")

    def _run_begun(self, info: RunStarted) -> None:
        """The run told the window how big the job is."""
        self._run_started_at = time.monotonic()
        self._run_total = info.total_chunks
        self.progress.begin(info.total_chunks, info.total_seconds)
        self.progress.setVisible(True)
        self._clock.start()
        self.cancel_action.setEnabled(True)
        self._set_state(model=info.model_id, device=info.device)

    def _tick_clock(self) -> None:
        """Say how long the run has taken and how long it will take."""
        if not self._run_started_at:
            return
        elapsed = time.monotonic() - self._run_started_at
        done = self.progress.grid.done()
        remaining: float | None = None
        if done > 0 and self._run_total > done:
            remaining = elapsed * (self._run_total - done) / done
        self.progress.set_elapsed(elapsed, remaining)

    def _run_ended(self) -> None:
        """The run is over, so the progress panel goes away."""
        self._clock.stop()
        self._run_started_at = 0.0
        self._run_total = 0
        self.progress.setVisible(False)
        self.progress.grid.clear()
        self.cancel_action.setEnabled(False)

    def _refresh_after_change(self) -> None:
        self.refresh_projects()
        self.load_project_views()

    # -- projects ----------------------------------------------------------
    def refresh_projects(self) -> None:
        try:
            self.project_rows = list_projects()
        except LectureTronError as exc:
            self.project_rows = []
            self._error(str(exc))
            return

        wanted = self.selected_project
        self.projects.blockSignals(True)
        self.projects.clear()
        for row in self.project_rows:
            item = QListWidgetItem(row.name)
            item.setData(Qt.ItemDataRole.UserRole, row.name)
            item.setData(ProjectDelegate.RowRole, row)
            item.setToolTip(
                f"{row.name}\n"
                f"{state_label(row.state)}\n"
                f"{row.total_hms} of audio in {row.source_count} file(s)\n"
                f"updated {row.updated_at}"
            )
            self.projects.addItem(item)
            if row.name == wanted:
                self.projects.setCurrentRow(self.projects.count() - 1)
        if self.projects.currentRow() < 0 and self.project_rows:
            self.projects.setCurrentRow(0)
        self.projects.blockSignals(False)

        index = self.projects.currentRow()
        if 0 <= index < len(self.project_rows):
            # Signals are blocked above, so the pane is loaded here whatever
            # the row the window opened on.
            self.selected_project = self.project_rows[index].name
            self.load_project_views()
        else:
            self.selected_project = None
        self._say(f"{len(self.project_rows)} project(s)")

    def _on_project_selected(self, row: int) -> None:
        if not (0 <= row < len(self.project_rows)):
            return
        name = self.project_rows[row].name
        if name == self.selected_project and self._loaded_project == name:
            return
        self.selected_project = name
        self._loaded_project = name
        self.load_project_views()

    def load_project_views(self) -> None:
        name = self.selected_project
        if name is None:
            return
        try:
            project = open_project(name)
        except LectureTronError as exc:
            self.detail.setText(str(exc))
            return
        self._project = project
        self.detail.setText(
            f"{project.title}\n{project.state.value} | "
            f"{format_hms(project.total_duration)} | {len(project.sources)} file(s)\n"
            f"{project.root}"
        )
        self._set_state(project=f"{project.name} ({state_label(project.state.value)})")
        self.render_transcript()
        self._load_audio(project)
        self.render_status()
        self._load_plan(name)

    def _load_plan(self, name: str) -> None:
        """Build a plan off the GUI thread and keep it only if it is current.

        Preparing audio for a long lecture takes seconds, and the plan must
        not block a run or a second selection.

        The plan comes from the same settings resolution a run uses, under
        the profile in effect, so the plan matches the run.
        """
        self._plan_generation += 1
        generation = self._plan_generation
        self._start_plan(
            lambda: plan_for(
                name,
                options=RequestOptions(profile=self._profile or None),
                log_to_console=False,
            ),
            on_success=lambda info: self._plan_if_current(generation, name, info),
        )

    def _plan_if_current(self, generation: int, name: str, info: Any) -> None:
        """Show a plan only when it belongs to the project on screen."""
        if generation != self._plan_generation or name != self.selected_project:
            log.debug("dropped a stale plan for %s", name)
            return
        self.render_plan(info)

    def _start_plan(self, target: Callable[[], Any], *, on_success: Callable[[Any], None]) -> None:
        """Run a plan build on its own thread, independent of the busy task.

        A plan that is already running keeps going. Its result is dropped by
        the generation check, and the prepared audio it writes is replaced
        atomically, so a stale plan cannot tear the file a live run reads.
        """
        task = BackgroundTask(target, self)
        task.succeeded.connect(on_success)
        task.failed.connect(self._plan_failed)
        self._plan_task = task
        self._plan_tasks.append(task)
        task.finished.connect(lambda: self._plan_task_finished(task))
        task.start()

    def _plan_task_finished(self, task: BackgroundTask) -> None:
        # Only the task that is still the current one clears the reference.
        # An older plan that finishes late must not hide the newer one.
        if self._plan_task is task:
            self._plan_task = None
        if task in self._plan_tasks:
            self._plan_tasks.remove(task)
        self._close_when_idle()

    def _plan_failed(self, message: str) -> None:
        self.plan_table.setRowCount(0)
        self.plan_grid.clear_plan()
        self._say(f"chunk plan unavailable: {message}")

    def show_info_and_status(self) -> None:
        """One pane for lecturetron project info and lecturetron status.

        Both commands read the manifest, the cache statistics and the run
        journal, so one menu action covers the pair.
        """
        name = self._require_project()
        if name is None:
            return
        self.render_status()
        self.tabs.setCurrentWidget(self.status_view)
        self._say(f"info and status for {name}")

    def show_chunk_plan(self) -> None:
        if self._require_project() is None:
            return
        self.tabs.setCurrentWidget(self.plan_pane)

    def new_project(self) -> None:
        dialog = NewProjectDialog(self)
        if not dialog.exec():
            return
        values = dialog.values()
        if not values["sources"]:
            self._error("give at least one audio file")
            return

        def target() -> Any:
            return create_project(
                values["name"],
                values["sources"],
                title=values["title"],
                language=values["language"],
                move=values["move"],
                dry_run=values["dry_run"],
            )

        def done(result: Any) -> None:
            lines = [
                f"{name}: {format_hms(info.duration)}, {info.channels}ch @ "
                f"{info.sample_rate} Hz, {info.codec}"
                for name, info in result.files
            ]
            if result.dry_run:
                lines.append(f"ok: {result.total_hms} total. Nothing written.")
            else:
                self.selected_project = result.name
                self._refresh_after_change()
                lines.append(f"created {result.name} at {result.root}")
            self._info("New project", "\n".join(lines))

        self._start(target, on_success=done)

    def add_sources(self) -> None:
        name = self._require_project()
        if name is None:
            return
        dialog = AddSourcesDialog(self)
        if not dialog.exec():
            return
        values = dialog.values()
        if not values["sources"]:
            self._error("give at least one audio file")
            return

        def done(result: Any) -> None:
            lines = [f"+ {file} ({format_hms(info.duration)})" for file, info in result.files]
            lines.append(f"project now holds {result.total_hms}")
            self._refresh_after_change()
            self._info("Add audio", "\n".join(lines))

        self._start(
            lambda: add_sources(name, values["sources"], move=values["move"]),
            on_success=done,
        )

    def remove_project(self) -> None:
        name = self._require_project()
        if name is None:
            return
        try:
            project = open_project(name)
        except LectureTronError as exc:
            self._error(str(exc))
            return
        question = f"Delete {project.root} and everything in it?"
        if ConfirmDialog(question, self).exec() != ConfirmDialog.DialogCode.Accepted:
            return
        self.selected_project = None
        self._start(lambda: remove_project(name), on_success=self._project_gone)

    def _project_gone(self, root: Any) -> None:
        self._log(f"removed {root}")
        self._refresh_after_change()

    # -- running -----------------------------------------------------------
    def run_project(self) -> None:
        name = self._require_project()
        if name is None:
            return
        dialog = RunDialog(
            name,
            self,
            self._profile,
            default_formats=self._default_formats(),
            **self._catalog(),
        )
        if not dialog.exec():
            return
        values = dialog.options()
        # The profile the run uses becomes the profile the plan view shows,
        # so the plan on screen keeps describing the run.
        self._profile = values.get("profile") or ""
        self._launch_run(values, resume=False)

    def _default_formats(self) -> tuple[str, ...]:
        """The export formats of the configuration.

        The dialogs used a hard-coded list, and a user who set
        export.default_formats saw the window ignore it.
        """
        try:
            return tuple(load_settings().export.default_formats)
        except Exception:
            return ("txt", "srt", "vtt", "md", "json")

    def _catalog(self) -> dict[str, Any]:
        """The catalog, for the combo boxes of the run dialog.

        The rows are fetched once and kept, because the backend modules
        are imported the first time the catalog is asked for and the
        reader should not wait for that every time the dialog opens.
        """
        if self._catalog_rows is None:
            try:
                models = models_rows()
            except LectureTronError as exc:
                self._error(str(exc))
                models = []
            variants = [row.variant for row in variant_rows() if not row.base_checkpoint]
            self._catalog_rows = {
                "profiles": profiles_rows(),
                "models": [row["id"] for row in models],
                "variants": variants,
            }
        return self._catalog_rows

    def resume_project(self) -> None:
        if self._require_project() is None:
            return
        # The profile the run uses becomes the profile the resume uses.
        # Without it the settings fingerprint moves, every chunk misses the
        # cache, and the whole lecture is transcribed again.
        self._launch_run({"profile": self._profile or None}, resume=True)

    def _launch_run(self, values: dict[str, Any], *, resume: bool) -> None:
        if self._busy():
            self._say("a run is already in progress")
            return
        # Windows keeps the prepared wav locked while QMediaPlayer has it as
        # its source. Release that handle before preparation replaces the file.
        self.audio.player.clear()
        name = self.selected_project or ""
        control = RunControl()
        self._run_control = control
        options = RequestOptions(
            config=values.get("config"),
            profile=values.get("profile"),
            model=values.get("model"),
            device=values.get("device"),
            language=values.get("language"),
        )
        run = RunOptions(
            formats=tuple(values["formats"]) if values.get("formats") else None,
            quantization=values.get("quantization"),
            chunk_seconds=values.get("chunk_seconds"),
            beam_size=values.get("beam_size"),
            temperature=values.get("temperature"),
            parallel=values.get("parallel"),
            no_denoise=bool(values.get("no_denoise")),
            no_cache=bool(values.get("no_cache")),
            keep_chunks=bool(values.get("keep_chunks")),
            no_postprocess=bool(values.get("no_postprocess")),
            dry_run=bool(values.get("dry_run")),
            plan_only=bool(values.get("plan_only")),
        )
        self._log("resuming" if resume else f"running {name}")

        task = BackgroundTask(lambda: None, self)
        reporter = SignalReporter(task)

        def target() -> RunOutcome:
            if resume:
                return resume_project(
                    name,
                    options=options,
                    reporter=reporter,
                    control=control,
                    log_to_console=False,
                )
            return run_project(
                name,
                options=options,
                run=run,
                reporter=reporter,
                control=control,
                log_to_console=False,
            )

        task.target = target
        self._start(on_success=self._run_finished, reporter=reporter, task=task)

    def _run_finished(self, outcome: RunOutcome) -> None:
        if outcome.cancelled:
            self._log(f"cancelled {outcome.project}: cached chunks stay reusable")
            self._refresh_after_change()
            return
        if outcome.plan_only and outcome.plan is not None:
            self.fill_plan(outcome.plan)
            self._log("plan only: no model loaded")
            return
        summary = outcome.summary
        if summary is None:
            self._error("the run produced no summary")
            return
        for note in summary.notes:
            self._log(f"  {note}")
        for path in summary.exports:
            self._log(f"  -> {path}")
        if summary.state.value != "done":
            self._say(f"run finished with state {summary.state.value}")
        self._refresh_after_change()

    def cancel_run(self) -> None:
        control = self._run_control
        if control is None or not self._busy():
            self._say("no run in progress")
            return
        control.request_cancel()
        self._say("cancelling: the chunk in flight finishes first")

    def stop_recording(self) -> None:
        stop = self._record_stop
        if stop is None:
            self._say("no recording in progress")
            return
        stop.set()
        self._say("finishing the recording...")

    # -- transcript and exports -------------------------------------------
    def render_transcript(
        self, *, start: float = 0.0, end: float | None = None, limit: int = 2_000
    ) -> None:
        """Show the transcript of the selected project.

        The rows are painted rather than printed, so the timings, the
        confidences and the doubtful words reach the reader.
        """
        if not self.selected_project:
            self.transcript.set_segments([])
            return
        try:
            window = transcript_window(self.selected_project, start=start, end=end, limit=limit)
        except LectureTronError as exc:
            self.transcript.set_segments([])
            self._say(str(exc))
            return
        self.transcript.set_segments(window.segments)
        origin = "final" if window.from_final else "raw"
        extra = ""
        if window.has_more:
            extra = f", {window.total_matches - len(window.segments)} more"
        self._say(f"{window.total_matches} segment(s) from {window.source.name} ({origin}){extra}")

    def _play_from(self, seconds: float) -> None:
        """Play the audio from a time, because a line of the transcript was picked."""
        self.audio.seek(seconds)
        self.audio.play()

    def _follow_audio(self, seconds: float) -> None:
        """Move the transcript to the line that is being heard."""
        self.transcript.set_current_time(seconds)

    def _load_audio(self, project: Any) -> None:
        """Point the player at the prepared audio of the project.

        The prepared file is the 16 kHz mono wav the pipeline works on, so
        it is the one that matches the timings in the transcript.
        """
        path = project.prepared_audio
        if not path.is_file():
            self.audio.clear()
            self._audio_seconds = 0.0
            self._say("no prepared audio yet; run the project once")
            return
        self._audio_seconds = project.total_duration
        self.audio.set_audio(path, project.total_duration)
        self._load_peaks(path)

    def _load_peaks(self, path: Any) -> None:
        """Draw the waveform, off the GUI thread.

        The envelope of a three hour lecture is a pass over the whole
        file, which must not happen on the thread that draws the window.
        """
        self._start(
            lambda: waveform_peaks(path),
            on_success=self._peaks_loaded,
        )

    def _peaks_loaded(self, peaks: list[tuple[float, float]]) -> None:
        """Show the envelope of the recording."""
        self.audio.set_peaks(peaks, self._audio_seconds)

    def _on_chunk_picked(self, index: int) -> None:
        """Show the numbers behind a band of the plan."""
        if not (0 <= index < self.plan_grid.chunk_count):
            return
        self.tabs.setCurrentWidget(self.plan_pane)
        chunk = self.plan_grid._chunks[index]
        self.inspector.set_record(
            f"Chunk {index}",
            {
                "core": f"{format_hms(chunk.core.start)} - {format_hms(chunk.core.end)}",
                "audio": f"{format_hms(chunk.audio.start)} - {format_hms(chunk.audio.end)}",
                "speech": f"{chunk.speech_ratio:.0%}",
            },
        )
        self._say(f"chunk {index} of the plan")

    def show_range(self) -> None:
        if self._require_project() is None:
            return
        dialog = TranscriptRangeDialog(self)
        if not dialog.exec():
            return
        self.render_transcript(**dialog.values())

    def render_status(self) -> None:
        self.status_view.clear()
        name = self.selected_project
        if name is None:
            return
        try:
            details = project_info(name)
        except LectureTronError as exc:
            self.status_view.setPlainText(str(exc))
            return
        lines = [
            details.title,
            details.path,
            "",
            f"state       {details.state}",
            f"language    {details.language}",
            f"audio       {details.total_hms} in {len(details.sources)} file(s)",
            f"created     {details.created_at}",
            f"updated     {details.updated_at}",
        ]
        if details.state_db:
            db = details.state_db
            speed = f", {db['realtime_factor']}x realtime" if db["realtime_factor"] else ""
            lines.append(
                f"cache       {db['chunks']} chunk(s), {db['segments']} segment(s), "
                f"{format_hms(db['audio_seconds'])} audio, "
                f"{db['size_bytes'] / 1024:.1f} KiB db{speed}"
            )
        else:
            lines.append("cache       no runs recorded yet")
        if details.runs:
            lines.append("")
            lines.append("recent runs")
            for run in details.runs:
                rate = f"{run['rtf']}x" if run.get("rtf") else "-"
                lines.append(
                    f"  #{run['id']} {run['state']} {run.get('model') or '-'} "
                    f"{run.get('chunks') or '-'} {rate}"
                )
        if details.sources:
            lines.append("")
            lines.append("sources")
            for source in details.sources:
                lines.append(
                    f"  {source['name']} {source['hours']:.2f} h {source['size_mb']:.1f} MiB"
                )
        if details.exports:
            lines.append("")
            lines.append("exports")
            for entry in details.exports:
                lines.append(f"  {entry['name']} {entry['size_bytes'] / 1024:.1f} KiB")
        self.status_view.setPlainText("\n".join(lines))

    def render_plan(self, info: Any) -> None:
        if info.needs_run_first:
            self.plan_table.setRowCount(0)
            self.plan_grid.clear_plan()
            self.audio.set_chunks([])
            self._say("multi-file project: run it once to prepare the audio")
            return
        self.fill_plan(info.plan, note=info.describe(), duration=info.total_seconds)
        # The plan prepares the audio, so a project that had none a moment
        # ago has some now.
        if self._project is not None and not self.audio.waveform.has_audio:
            self._load_audio(self._project)

    def fill_plan(self, plan: Any, note: str = "", duration: float = 0.0) -> None:
        """Show a ChunkPlan in the plan tab."""
        chunks = plan.chunks
        self.plan_grid.set_plan(plan, duration)
        # The same chunks are drawn behind the waveform, so the reader can
        # see where the model found speech in the recording itself.
        self.audio.set_chunks(
            [(chunk.core.start, chunk.core.end, chunk.speech_ratio) for chunk in chunks]
        )
        self.plan_table.setRowCount(len(chunks))
        for row, chunk in enumerate(chunks):
            cells = (
                str(chunk.index),
                f"{chunk.core.start:.1f}-{chunk.core.end:.1f}",
                f"{chunk.audio.start:.1f}-{chunk.audio.end:.1f}",
                f"{chunk.overlap_before:.1f}/{chunk.overlap_after:.1f}",
                chunk.kind.value,
            )
            for column, text in enumerate(cells):
                self.plan_table.setItem(row, column, QTableWidgetItem(text))
        self.plan_table.resizeColumnsToContents()
        parts = [f"plan: {len(chunks)} chunk(s)"]
        if note:
            parts.append(note)
        parts.append(f"fingerprint {plan.fingerprint[:12]}")
        self._say(", ".join(parts))

    def export_transcript(self) -> None:
        name = self._require_project()
        if name is None:
            return
        dialog = ExportDialog(name, self, default_formats=self._default_formats())
        if not dialog.exec():
            return
        values = dialog.values()

        def target() -> ExportResult:
            return export_transcript(
                name, settings=settings_for(RequestOptions(), log_to_console=False), **values
            )

        self._start(target, on_success=self._export_finished)

    def _export_finished(self, result: ExportResult) -> None:
        if result.dry_run:
            self._info(
                "Export",
                f"{result.segment_count} segment(s), formats: {', '.join(result.formats)}",
            )
            return
        for path in result.paths:
            self._log(f"exported -> {path}")
        self.render_status()

    def clean(self) -> None:
        name = self._require_project()
        if name is None:
            return
        dialog = CleanDialog(self)
        if not dialog.exec():
            return
        cache = dialog.drop_cache()
        try:
            planned = clean_project(name, cache=cache, dry_run=True)
        except LectureTronError as exc:
            self._error(str(exc))
            return
        if not planned.removed:
            self._info("Clean", "nothing to clean")
            return
        listing = "\n".join(f"  {path.name}" for path in planned.removed)
        question = f"Remove {len(planned.removed)} item(s) from {name}?\n\n{listing}"
        if ConfirmDialog(question, self).exec() != ConfirmDialog.DialogCode.Accepted:
            return

        def done(result: Any) -> None:
            self._log(f"cleaned {result.project}: {len(result.removed)} item(s)")
            self.load_project_views()

        self._start(lambda: clean_project(name, cache=cache), on_success=done)

    # -- audio tools -------------------------------------------------------
    def probe_files(self) -> None:
        dialog = ProbeDialog(self)
        if not dialog.exec():
            return
        paths = dialog.values()
        if not paths:
            self._error("give at least one file")
            return
        # The probe reads the files, and a long recording takes a while. The
        # window kept drawing on the GUI thread, so it froze for the time the
        # probe took.
        self._start(
            lambda: probe_files(paths),
            on_success=self._show_probe_rows,
        )

    def _show_probe_rows(self, rows: Any) -> None:
        table = []
        for row in rows:
            if row.error:
                table.append([row.path.name, "error", row.error])
                continue
            info = row.info
            if info is None:  # pragma: no cover - a row is one or the other
                continue
            table.append(
                [
                    row.path.name,
                    format_hms(info.duration),
                    f"{info.channels}ch @ {info.sample_rate} Hz",
                    info.codec,
                    f"{info.size_bytes / 1024 / 1024:.1f} MiB",
                ]
            )
        TableDialog(
            "probe",
            [("", ["file", "length", "format", "codec", "size"], table)],
            self,
        ).exec()

    def record(self) -> None:
        dialog = RecordDialog(self)
        if not dialog.exec():
            return
        values = dialog.values()
        stop = threading.Event()
        self._record_stop = stop

        def target() -> RecordResult:
            return record_audio(stop_event=stop, **values)

        self._start(target, on_success=self._record_finished)

    def _record_finished(self, result: RecordResult) -> None:
        self._log(f"recorded {result.elapsed_s:.0f}s -> {result.path}")

    def convert_model(self) -> None:
        dialog = ConvertDialog(self)
        if not dialog.exec():
            return
        values = dialog.values()
        if not values["repo"] or not str(values["out"]):
            self._error("a repo id and an output directory are both required")
            return
        self._start(lambda: convert_model(**values), on_success=self._convert_finished)

    def _convert_finished(self, result: ConvertResult) -> None:
        if result.dry_run:
            self._info(
                "Convert model",
                f"source {result.source}\noutput {result.output}\n"
                f"quantization {result.quantization}\ncompute type {result.compute_type}\n\n"
                "dry run: nothing written",
            )
            return
        self._info(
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
    def show_doctor(self) -> None:
        self._start(
            lambda: doctor_report(RequestOptions(), log_to_console=False),
            on_success=self._show_doctor_report,
        )

    def _show_doctor_report(self, report: Any) -> None:
        """The doctor output as two tables: the checks and the models."""
        checks = [
            [check.name, "ok" if check.ok else "missing", check.detail] for check in report.checks
        ]
        vram = vram_picture()
        free = vram["free_gb"]
        models = []
        for model in report.models:
            needed = model.get("min_vram_gb")
            fits = model_fits(needed, free)
            models.append(
                [
                    model.get("id", "-"),
                    model.get("label", ""),
                    f"{needed:.1f}G" if needed else "-",
                    "fits" if fits else "tight" if needed else "-",
                    "ready" if model.get("usable") else "no repository",
                ]
            )
        TableDialog(
            "doctor",
            [
                ("checks", ["check", "verdict", "detail"], checks),
                (
                    f"models for this machine ({free:.1f} GiB of VRAM)",
                    ["model", "label", "vram", "fit", "state"],
                    models,
                ),
            ],
            self,
        ).exec()

    def show_models(self) -> None:
        self._start(models_rows, on_success=self._show_model_catalog)

    def _show_model_catalog(self, rows: list[dict[str, Any]]) -> None:
        """The catalog as a table, so the columns can be sorted."""
        table = []
        for row in rows:
            if row["implemented"] and row["usable"]:
                state = "ready"
            elif row["implemented"]:
                state = "no repository"
            elif row["usable"]:
                state = "not implemented"
            else:
                state = "skeleton"
            vram = f"{row['min_vram_gb']:.1f}G" if row["min_vram_gb"] else "-"
            table.append(
                [
                    row["id"],
                    row["family"],
                    str(row["persian"] or ""),
                    vram,
                    state,
                ]
            )
        TableDialog(
            "model catalog",
            [("", ["model", "family", "persian", "min vram", "state"], table)],
            self,
        ).exec()

    def show_variants(self) -> None:
        self._start(variant_rows, on_success=self._show_variants_table)

    def _show_variants_table(self, rows: list[Any]) -> None:
        """The quantized variants as a table."""
        table = []
        for row in rows:
            variant = (
                "(base checkpoint)"
                if row.base_checkpoint
                else ("*" if row.verified else "") + row.variant
            )
            table.append([row.model, variant, row.format, row.bits, row.approx_gb, row.repo])
        TableDialog(
            "quantized variants",
            [("", ["model", "variant", "format", "bits", "~GB", "repository"], table)],
            self,
        ).exec()

    def show_profiles(self) -> None:
        try:
            rows = profiles_rows()
        except LectureTronError as exc:
            self._error(str(exc))
            return
        TableDialog(
            "profiles",
            [("", ["profile", "what it is for"], [[name, text] for name, text in rows])],
            self,
        ).exec()

    def show_config(self) -> None:
        try:
            view = config_view()
        except LectureTronError as exc:
            self._error(str(exc))
            return
        state = "exists" if view.exists else "may not exist"
        self._info("config", f"{view.as_json_text()}\n\nuser config: {view.path} ({state})")

    def show_config_paths(self) -> None:
        try:
            rows = config_paths()
        except LectureTronError as exc:
            self._error(str(exc))
            return
        TableDialog(
            "config paths",
            [("", ["kind", "path"], [[kind, path] for kind, path in rows])],
            self,
        ).exec()

    def show_config_env(self) -> None:
        found = config_env_vars()
        if not found:
            self._info("env overrides", "no LECTURETRON_* variables set")
            return
        TableDialog(
            "env overrides",
            [("", ["variable", "value"], [[key, value] for key, value in sorted(found.items())])],
            self,
        ).exec()

    def show_config_get(self) -> None:
        dialog = ConfigGetDialog(self)
        if not dialog.exec():
            return
        key = dialog.value()
        if not key:
            self._error("a dotted key is required")
            return
        try:
            value = config_get(key)
        except LectureTronError as exc:
            self._error(str(exc))
            return
        self._info("Config get", f"{key} = {json.dumps(value, default=str)}")

    def set_config_value(self) -> None:
        dialog = ConfigSetDialog(self)
        if not dialog.exec():
            return
        key, value = dialog.values()
        if not key:
            self._error("a dotted key is required")
            return
        try:
            path, parsed = config_set(key, value)
        except LectureTronError as exc:
            self._error(str(exc))
            return
        self._log(f"set {key} = {parsed!r} in {path}")

    def init_config(self) -> None:
        path = user_config_path()
        if path.exists():
            question = f"{path} exists. Overwrite it?"
            if ConfirmDialog(question, self).exec() != ConfirmDialog.DialogCode.Accepted:
                return
        try:
            written = config_init(force=True)
        except LectureTronError as exc:
            self._error(str(exc))
            return
        self._log(f"wrote {written}")

    def show_about(self) -> None:
        self._info(
            "about",
            "\n".join(
                [
                    f"{__app_name__} {__version__}",
                    "Terminal-first transcription for long lectures.",
                    "",
                    "The CLI, this window and the terminal UI call the same",
                    "commands, so each one covers the same ground.",
                ]
            ),
        )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _menu(bar: QMenuBar, title: str) -> QMenu:
    menu = bar.addMenu(title)
    assert menu is not None
    return menu


def _add_action(menu: QMenu, label: str, slot: Callable[[], Any], shortcut: str = "") -> QAction:
    action = QAction(label, menu)
    action.triggered.connect(slot)
    if shortcut:
        action.setShortcut(shortcut)
    menu.addAction(action)
    return action


def _tool_action(bar: QToolBar, label: str, slot: Callable[[], Any], shortcut: str = "") -> QAction:
    """One button on the toolbar."""
    action = QAction(label, bar)
    action.triggered.connect(slot)
    if shortcut:
        action.setShortcut(shortcut)
    bar.addAction(action)
    return action


def _read_only_view() -> QPlainTextEdit:
    view = QPlainTextEdit()
    view.setReadOnly(True)
    view.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
    return view
