"""The persistent desktop workspace for project, transcript and run workflows.

Every data operation goes through ``lecturetron.ops``. BackgroundTask runs
long actions on worker threads and reports their progress through Qt signals.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lecturetron import __app_name__, __version__
from lecturetron.audio.io import waveform_peaks
from lecturetron.config import load_settings
from lecturetron.errors import LectureTronError
from lecturetron.gui.audio import AudioPanel
from lecturetron.gui.dialogs import (
    EXPORT_FORMATS,
    CleanDialog,
    ConfigGetDialog,
    ConfigSetDialog,
    ConfirmDialog,
    ConvertDialog,
    InfoDialog,
    ProbeDialog,
    RecordDialog,
    TableDialog,
    TranscriptRangeDialog,
    path_list,
)
from lecturetron.gui.export_page import ExportComposer
from lecturetron.gui.project_import import ProjectImportPanel
from lecturetron.gui.revision_editor import RevisionEditor
from lecturetron.gui.run_page import RunOptionsForm
from lecturetron.gui.state import WorkspaceEvent, WorkspaceState, WorkspaceStateStore
from lecturetron.gui.theme import apply_partow_theme, state_label
from lecturetron.gui.views import ChunkGrid, ProjectDelegate, RunProgressPanel, TranscriptView
from lecturetron.gui.worker import BackgroundTask, ChunkProgress, RunStarted, SignalReporter
from lecturetron.gui.workspace import (
    NAVIGATION,
    CommandPalette,
    InlineAlert,
    InspectorPanel,
    WorkspaceRail,
    workspace_card,
)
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
    chunk_diagnostics,
    clean_project,
    config_env_vars,
    config_get,
    config_init,
    config_paths,
    config_set,
    config_view,
    convert_model,
    create_project,
    create_revision,
    diff_revisions,
    doctor_report,
    export_history,
    export_transcript,
    format_hms,
    list_projects,
    list_revisions,
    load_revision,
    model_fits,
    models_rows,
    open_export_folder,
    open_project,
    plan_for,
    probe_files,
    profiles_rows,
    project_config_overrides,
    project_config_reset,
    project_config_set,
    project_config_set_many,
    project_info,
    projects_root_label,
    record_audio,
    remove_project,
    rerun_range,
    retry_failed_chunks,
    reveal_export,
    run_history,
    run_project,
    settings_for,
    transcript_window,
    user_config_path,
    variant_rows,
    vram_picture,
    workspace_snapshot,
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
        self.setMinimumSize(900, 620)
        self.resize(1180, 760)
        self.inspector: InspectorPanel
        self.workspace_state = WorkspaceStateStore()
        self.workspace_state.subscribe(self._workspace_state_changed)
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
        self._selected_range: tuple[float, float] | None = None
        self._pending_run_range: tuple[float, float] | None = None
        self._engine_segment_ranges: list[tuple[float, float]] = []
        self._settings_effective: dict[str, Any] = {}
        self._settings_overrides: dict[str, Any] = {}

        self._build_ui()
        self._build_toolbar()
        self._build_menu()
        self._navigate_workspace(self.workspace_nav.current_page)
        self.refresh_projects()

    # -- construction ------------------------------------------------------
    def _build_ui(self) -> None:
        self.workspace_nav = WorkspaceRail()
        self.workspace_nav.pageChanged.connect(self._navigate_workspace)

        self.projects = QListWidget()
        self.projects.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.projects.currentRowChanged.connect(self._on_project_selected)
        self.projects.setItemDelegate(ProjectDelegate(self.projects))

        self.detail = QLabel("no project selected")
        self.detail.setWordWrap(True)
        self.detail.setProperty("role", "muted")
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.project_filter = QLineEdit()
        self.project_filter.setAccessibleName("Filter projects")
        self.project_filter.setPlaceholderText("Filter projects…")
        self.project_filter.textChanged.connect(self._filter_projects)
        self.projects_root = QLabel(projects_root_label())
        self.projects_root.setProperty("role", "muted")
        self.projects_root.setToolTip(projects_root_label(full=True))
        self.explorer = QFrame()
        self.explorer.setObjectName("workspace-explorer")
        self.explorer.setMinimumWidth(200)
        self.explorer.setMaximumWidth(300)
        explorer_layout = QVBoxLayout(self.explorer)
        explorer_layout.setContentsMargins(10, 10, 10, 10)
        explorer_layout.setSpacing(8)
        explorer_heading = QHBoxLayout()
        explorer_title = QLabel("Projects")
        explorer_title.setProperty("role", "section-title")
        explorer_heading.addWidget(explorer_title, 1)
        self.explorer_new_button = QPushButton("+ New")
        self.explorer_new_button.setAccessibleName("Create new project")
        self.explorer_new_button.clicked.connect(self.new_project)
        explorer_heading.addWidget(self.explorer_new_button)
        explorer_layout.addLayout(explorer_heading)
        explorer_layout.addWidget(self.project_filter)
        self.projects.setMinimumHeight(100)
        explorer_layout.addWidget(self.projects, 1)
        explorer_layout.addWidget(self.projects_root)
        explorer_layout.addWidget(self.detail)

        projects_page = QWidget()
        projects_page.setObjectName("page-projects")
        projects_layout = QVBoxLayout(projects_page)
        projects_layout.setContentsMargins(14, 14, 14, 14)
        self.project_import = ProjectImportPanel(projects_page)
        self.project_import.submitted.connect(self._submit_project_import)
        projects_layout.addWidget(self.project_import)
        project_list_heading = QLabel("All projects", projects_page)
        project_list_heading.setProperty("role", "section-title")
        projects_layout.addWidget(project_list_heading)
        self.projects_table = _history_table(
            ["Project", "Language", "State", "Duration", "Sources", "Updated"]
        )
        self.projects_table.setAccessibleName("All lecture projects")
        self.projects_table.setMinimumHeight(118)
        self.projects_table.setMaximumHeight(230)
        self.projects_table.cellClicked.connect(self._on_project_table_selected)
        projects_layout.addWidget(self.projects_table)
        self.projects_empty = QLabel("No projects yet. Create one above to get started.")
        self.projects_empty.setProperty("role", "muted")
        self.projects_empty.setWordWrap(True)
        projects_layout.addWidget(self.projects_empty)
        projects_layout.addStretch(1)

        self.transcript = TranscriptView()
        self.transcript.list.clicked.connect(self._inspect_transcript_row)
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
        self.audio = AudioPanel()
        self.audio.seekRequested.connect(self._play_from)
        self.transcript.seekRequested.connect(self._play_from)
        self.audio.positionChanged.connect(self._follow_audio)
        self.audio.rangeSelected.connect(self._range_selected)
        self.audio.rangeCleared.connect(self._clear_selected_range)

        transcript_pane = QWidget()
        transcript_pane.setObjectName("page-transcript")
        transcript_layout = QVBoxLayout(transcript_pane)
        transcript_layout.setContentsMargins(8, 8, 8, 8)
        transcript_modes = QTabWidget(transcript_pane)
        transcript_modes.addTab(self.transcript, "Read transcript")
        revision_page = QWidget(transcript_modes)
        revision_layout = QVBoxLayout(revision_page)
        revision_actions = QHBoxLayout()
        self.revision_choice = QComboBox(revision_page)
        self.revision_choice.setAccessibleName("Transcript revision")
        self.revision_choice.currentIndexChanged.connect(self._open_selected_revision)
        self.compare_revision_choice = QComboBox(revision_page)
        self.compare_revision_choice.setAccessibleName("Revision to compare from")
        self.compare_revision_choice.setMinimumWidth(150)
        self.compare_revision_choice.addItem("Compare from: engine output", "engine")
        self.compare_revision_button = QPushButton("Compare revisions", revision_page)
        self.compare_revision_button.clicked.connect(self._compare_revisions)
        self.compare_revision_button.setEnabled(False)
        self.create_revision_button = QPushButton("Create revision", revision_page)
        self.create_revision_button.clicked.connect(self._create_revision)
        revision_actions.addWidget(self.revision_choice, 1)
        revision_actions.addWidget(self.compare_revision_choice)
        revision_actions.addWidget(self.compare_revision_button)
        revision_actions.addWidget(self.create_revision_button)
        revision_layout.addLayout(revision_actions)
        self.revision_editor = RevisionEditor(revision_page)
        self.revision_editor.seekRequested.connect(self._play_from)
        self.revision_editor.selectionChanged.connect(self._revision_selection_changed)
        self.revision_editor.saved.connect(self._revision_saved)
        self.revision_editor.dirtyChanged.connect(
            lambda dirty: self.workspace_state.update(dirty=dirty)
        )
        self.revision_editor.saveFailed.connect(self._say)
        revision_layout.addWidget(self.revision_editor, 1)
        transcript_modes.addTab(revision_page, "Edit revision")
        transcript_layout.addWidget(transcript_modes, 1)
        self.transcript_pane = transcript_pane

        self.tabs.addTab(plan_pane, "Chunk plan")
        self.tabs.addTab(self.status_view, "Status")
        self.tabs.addTab(self.log_view, "Run log")

        self.page_stack = QStackedWidget()
        self.page_stack.setObjectName("workspace-page-stack")
        self.page_stack.setAccessibleName("Workspace pages")
        self.overview_view = QListWidget()
        self.overview_view.setObjectName("overview-activity")
        self.overview_view.setAccessibleName("Project activity timeline")
        overview_page = QWidget()
        overview_page.setObjectName("page-overview")
        overview_layout = QVBoxLayout(overview_page)
        self.overview_cards = QWidget(overview_page)
        self.overview_cards_layout = QGridLayout(self.overview_cards)
        self.overview_cards_layout.setContentsMargins(0, 0, 0, 0)
        self.overview_cards_layout.setSpacing(12)
        overview_layout.addWidget(self.overview_cards)
        self.overview_action = QPushButton("Choose a next action")
        self.overview_action.setProperty("primary", True)
        self.overview_action.clicked.connect(self._run_overview_action)
        overview_layout.addWidget(self.overview_action)

        overview_sections = QWidget(overview_page)
        overview_sections_layout = QGridLayout(overview_sections)
        overview_sections_layout.setContentsMargins(0, 0, 0, 0)
        overview_sections_layout.setSpacing(10)
        timeline_section = QWidget(overview_sections)
        timeline_layout = QVBoxLayout(timeline_section)
        timeline_layout.setContentsMargins(0, 0, 0, 0)
        timeline_layout.setSpacing(5)
        timeline_heading = QLabel("Audio chunk map")
        timeline_heading.setProperty("role", "section-title")
        timeline_layout.addWidget(timeline_heading)
        self.overview_chunk_grid = ChunkGrid(timeline_section)
        self.overview_chunk_grid.setAccessibleName("Project chunk timeline")
        self.overview_chunk_grid.chunkPicked.connect(self._on_overview_chunk_picked)
        timeline_layout.addWidget(self.overview_chunk_grid)
        source_section = QWidget(overview_sections)
        source_layout = QVBoxLayout(source_section)
        source_layout.setContentsMargins(0, 0, 0, 0)
        source_layout.setSpacing(5)
        source_heading = QLabel("Source audio")
        source_heading.setProperty("role", "section-title")
        source_layout.addWidget(source_heading)
        self.overview_sources_table = _history_table(["File", "Duration", "Size"])
        self.overview_sources_table.setAccessibleName("Project source audio files")
        self.overview_sources_table.setMaximumHeight(156)
        source_layout.addWidget(self.overview_sources_table, 1)
        overview_sections_layout.addWidget(timeline_section, 0, 0)
        overview_sections_layout.addWidget(source_section, 0, 1)
        overview_sections_layout.setColumnStretch(0, 3)
        overview_sections_layout.setColumnStretch(1, 2)
        overview_layout.addWidget(overview_sections)
        recent_runs_heading = QLabel("Recent runs")
        recent_runs_heading.setProperty("role", "section-title")
        overview_layout.addWidget(recent_runs_heading)
        self.overview_runs_table = _history_table(["Run", "Model", "Chunks", "RTF", "State"])
        self.overview_runs_table.setAccessibleName("Recent project runs")
        self.overview_runs_table.setMinimumHeight(76)
        self.overview_runs_table.setMaximumHeight(194)
        self.overview_runs_table.cellClicked.connect(self._inspect_overview_run_row)
        overview_layout.addWidget(self.overview_runs_table)
        recent_exports_heading = QHBoxLayout()
        recent_exports_title = QLabel("Recent exports")
        recent_exports_title.setProperty("role", "section-title")
        recent_exports_heading.addWidget(recent_exports_title, 1)
        self.overview_open_exports_button = QPushButton("Open export folder")
        self.overview_open_exports_button.clicked.connect(self._open_export_folder)
        recent_exports_heading.addWidget(self.overview_open_exports_button)
        overview_layout.addLayout(recent_exports_heading)
        self.overview_exports_table = _history_table(["Created", "Revision", "Files", "State"])
        self.overview_exports_table.setAccessibleName("Recent transcript exports")
        self.overview_exports_table.setMinimumHeight(76)
        self.overview_exports_table.setMaximumHeight(194)
        self.overview_exports_table.cellClicked.connect(self._inspect_overview_export_row)
        self.overview_exports_table.cellDoubleClicked.connect(self._reveal_overview_export_row)
        overview_layout.addWidget(self.overview_exports_table)
        activity_heading = QLabel("Project activity")
        activity_heading.setProperty("role", "section-title")
        overview_layout.addWidget(activity_heading)
        self.overview_view.setMinimumHeight(72)
        self.overview_view.setMaximumHeight(144)
        overview_layout.addWidget(self.overview_view, 1)
        self._overview_action_callback: Callable[[], Any] | None = None
        self.runs_table = _history_table(
            ["Run", "State", "Model", "Device", "Chunks", "Elapsed", "RTF"]
        )
        self.exports_table = _history_table(["Created", "Revision", "Range", "Files", "State"])
        self.export_composer = ExportComposer()
        self.export_composer.previewRequested.connect(self._preview_export)
        self.export_composer.writeRequested.connect(self._write_export)
        self._export_preview_context: tuple[str, Any, dict[str, Any]] | None = None
        self.settings_tree = QTreeWidget()
        self.settings_tree.setHeaderLabels(["Setting", "Global default", "Effective value"])
        self.settings_tree.setAccessibleName("Effective project settings")
        self.settings_tree.setColumnWidth(0, 260)
        self.settings_tree.currentItemChanged.connect(self._select_setting_item)
        self.settings_profile = QComboBox()
        self.settings_profile.setAccessibleName("Default profile for the next run")
        self.settings_profile.addItem("Keep configured profile", "")
        self.settings_profile_button = QPushButton("Use for next run")
        self.settings_profile_button.setToolTip(
            "Use this profile as the default in run dialogs for this workspace session"
        )
        self.settings_profile_button.clicked.connect(self._apply_settings_profile)
        self.settings_model = QComboBox()
        self.settings_model.setAccessibleName("Project model override")
        self.settings_model.addItem("Keep configured model", "")
        self.settings_model.currentIndexChanged.connect(self._update_model_fit_hint)
        self.settings_device = QComboBox()
        self.settings_device.setAccessibleName("Project compute device override")
        self.settings_device.addItem("Keep configured device", "")
        for device in ("auto", "cuda", "cpu"):
            self.settings_device.addItem(device, device)
        self.settings_fit = QLabel("Hardware fit is checked when model details are available")
        self.settings_fit.setWordWrap(True)
        self.settings_fit.setProperty("role", "muted")
        self.apply_compute_button = QPushButton("Save project model/device")
        self.apply_compute_button.clicked.connect(self._apply_compute_overrides)
        self._settings_model_rows: dict[str, dict[str, Any]] = {}
        self._settings_free_vram_gb = 0.0
        self.denoise_enabled = QCheckBox("Prepare audio with denoising")
        self.denoise_method = QComboBox()
        for method in ("none", "spectral_gate", "noisereduce", "afftdn"):
            self.denoise_method.addItem(method.replace("_", " ").title(), method)
        self.audio_sample_rate = QSpinBox()
        self.audio_sample_rate.setRange(8_000, 48_000)
        self.audio_sample_rate.setSingleStep(1_000)
        self.audio_sample_rate.setSuffix(" Hz")
        self.audio_sample_rate.setAccessibleName("Prepared audio sample rate")
        self.audio_sample_rate.setToolTip("Speech models usually expect 16 kHz audio.")
        self.audio_channels = QComboBox()
        self.audio_channels.addItem("Mono", 1)
        self.audio_channels.addItem("Stereo", 2)
        self.audio_channels.setAccessibleName("Prepared audio channels")
        self.denoise_strength = QDoubleSpinBox()
        self.denoise_strength.setRange(0.0, 1.0)
        self.denoise_strength.setSingleStep(0.05)
        self.denoise_strength.setDecimals(2)
        self.denoise_strength.setAccessibleName("Noise reduction strength")
        self.denoise_strength.setToolTip(
            "Higher values remove more background noise but can introduce speech artifacts."
        )
        self.highpass_hz = QDoubleSpinBox()
        self.highpass_hz.setRange(0.0, 1_000.0)
        self.highpass_hz.setSingleStep(5.0)
        self.highpass_hz.setDecimals(0)
        self.highpass_hz.setSuffix(" Hz")
        self.highpass_hz.setAccessibleName("Denoise high-pass filter cutoff")
        self.highpass_hz.setToolTip(
            "Removes low-frequency rumble below this cutoff; use 0 to disable it."
        )
        self.vad_backend = QComboBox()
        self.vad_backend.setAccessibleName("Speech detection method")
        for method in ("energy", "silero", "none"):
            self.vad_backend.addItem(method.title(), method)
        self.vad_threshold = QDoubleSpinBox()
        self.vad_threshold.setRange(0.0, 1.0)
        self.vad_threshold.setSingleStep(0.05)
        self.vad_threshold.setDecimals(2)
        self.vad_threshold.setAccessibleName("Speech detection sensitivity threshold")
        self.vad_threshold.setToolTip(
            "Raise the threshold to ignore more background sound; lower it to keep quieter speech."
        )
        self.chunk_target = QDoubleSpinBox()
        self.chunk_target.setRange(2.0, 1800.0)
        self.chunk_target.setDecimals(1)
        self.chunk_target.setSuffix(" s")
        self.chunk_target.setAccessibleName("Target chunk duration in seconds")
        self.chunk_min = QDoubleSpinBox()
        self.chunk_min.setRange(0.1, 1_800.0)
        self.chunk_min.setDecimals(1)
        self.chunk_min.setSuffix(" s")
        self.chunk_min.setAccessibleName("Minimum chunk duration in seconds")
        self.chunk_max = QDoubleSpinBox()
        self.chunk_max.setRange(0.1, 1_800.0)
        self.chunk_max.setDecimals(1)
        self.chunk_max.setSuffix(" s")
        self.chunk_max.setAccessibleName("Maximum chunk duration in seconds")
        self.chunk_context_before = QDoubleSpinBox()
        self.chunk_context_before.setRange(0.0, 30.0)
        self.chunk_context_before.setDecimals(1)
        self.chunk_context_before.setSuffix(" s")
        self.chunk_context_before.setAccessibleName("Audio context before each chunk")
        self.chunk_context_before.setToolTip(
            "Audio included before a chunk to help the model recognize its opening words."
        )
        self.chunk_context_after = QDoubleSpinBox()
        self.chunk_context_after.setRange(0.0, 30.0)
        self.chunk_context_after.setDecimals(1)
        self.chunk_context_after.setSuffix(" s")
        self.chunk_context_after.setAccessibleName("Audio context after each chunk")
        self.chunk_context_after.setToolTip(
            "Audio included after a chunk to help the model recognize its final words."
        )
        self.parallel_chunks = QSpinBox()
        self.parallel_chunks.setRange(1, 16)
        self.parallel_chunks.setAccessibleName("Parallel transcription chunks")
        self.postprocess_enabled = QCheckBox("Apply transcript cleanup")
        self.persian_normalize = QCheckBox("Normalize Persian spelling and spacing")
        self.persian_digits = QCheckBox("Use Persian digits")
        preparation_group = QGroupBox("Audio preparation and transcript cleanup")
        preparation_layout = QVBoxLayout(preparation_group)
        audio_group = QGroupBox("Audio conversion and denoising")
        audio_form = QFormLayout(audio_group)
        audio_form.addRow("Prepared sample rate", self.audio_sample_rate)
        audio_form.addRow("Prepared channels", self.audio_channels)
        audio_form.addRow(self.denoise_enabled)
        audio_form.addRow("Denoise method", self.denoise_method)
        audio_form.addRow("Noise reduction strength", self.denoise_strength)
        audio_form.addRow("High-pass filter", self.highpass_hz)
        chunking_group = QGroupBox("Speech detection and chunking")
        chunking_form = QFormLayout(chunking_group)
        chunking_form.addRow("Speech detection", self.vad_backend)
        chunking_form.addRow("Speech sensitivity", self.vad_threshold)
        chunking_form.addRow("Target chunk length", self.chunk_target)
        chunking_form.addRow("Minimum chunk length", self.chunk_min)
        chunking_form.addRow("Maximum chunk length", self.chunk_max)
        chunking_form.addRow("Context before chunk", self.chunk_context_before)
        chunking_form.addRow("Context after chunk", self.chunk_context_after)
        chunking_form.addRow("Parallel chunks", self.parallel_chunks)
        transcript_group = QGroupBox("Transcript cleanup")
        transcript_layout = QVBoxLayout(transcript_group)
        transcript_layout.addWidget(self.postprocess_enabled)
        transcript_layout.addWidget(self.persian_normalize)
        transcript_layout.addWidget(self.persian_digits)
        preparation_layout.addWidget(audio_group)
        preparation_layout.addWidget(chunking_group)
        preparation_layout.addWidget(transcript_group)
        self._settings_control_map: dict[str, QWidget] = {
            "audio.target_sample_rate": self.audio_sample_rate,
            "audio.channels": self.audio_channels,
            "denoise.enabled": self.denoise_enabled,
            "denoise.method": self.denoise_method,
            "denoise.noise_reduction_strength": self.denoise_strength,
            "denoise.highpass_hz": self.highpass_hz,
            "chunking.vad.backend": self.vad_backend,
            "chunking.vad.threshold": self.vad_threshold,
            "chunking.target_seconds": self.chunk_target,
            "chunking.min_seconds": self.chunk_min,
            "chunking.max_seconds": self.chunk_max,
            "chunking.context_before": self.chunk_context_before,
            "chunking.context_after": self.chunk_context_after,
            "chunking.parallel_chunks": self.parallel_chunks,
            "postprocess.enabled": self.postprocess_enabled,
            "postprocess.persian_normalize": self.persian_normalize,
            "postprocess.persian_digits": self.persian_digits,
        }
        self.export_format_checks: dict[str, QCheckBox] = {}
        export_formats_widget = QWidget()
        export_formats_layout = QGridLayout(export_formats_widget)
        export_formats_layout.setContentsMargins(0, 0, 0, 0)
        for index, name in enumerate(EXPORT_FORMATS):
            check = QCheckBox(name)
            check.stateChanged.connect(self._update_structured_settings_dirty)
            self.export_format_checks[name] = check
            export_formats_layout.addWidget(check, index // 4, index % 4)
        self.export_write_both_ends = QCheckBox("Write both caption endpoints")
        self.export_max_chars = QSpinBox()
        self.export_max_chars.setRange(10, 200)
        self.export_max_chars.setAccessibleName("Maximum characters per caption line")
        self.export_max_lines = QSpinBox()
        self.export_max_lines.setRange(1, 8)
        self.export_max_lines.setAccessibleName("Maximum lines per caption")
        self.export_min_duration = QDoubleSpinBox()
        self.export_min_duration.setRange(0.1, 60.0)
        self.export_min_duration.setDecimals(1)
        self.export_min_duration.setSuffix(" s")
        self.export_min_duration.setAccessibleName("Minimum caption duration in seconds")
        self.export_gap = QDoubleSpinBox()
        self.export_gap.setRange(0.0, 30.0)
        self.export_gap.setDecimals(1)
        self.export_gap.setSuffix(" s")
        self.export_gap.setAccessibleName("Gap between captions in seconds")
        self.export_filename = QLineEdit()
        self.export_filename.setAccessibleName("Export filename template")
        self._settings_control_map.update(
            {
                "export.write_both_ends": self.export_write_both_ends,
                "export.max_chars_per_line": self.export_max_chars,
                "export.max_lines_per_caption": self.export_max_lines,
                "export.min_caption_duration_s": self.export_min_duration,
                "export.gap_s": self.export_gap,
                "export.filename_template": self.export_filename,
            }
        )
        export_group = QGroupBox("Export defaults and caption layout")
        export_form = QFormLayout(export_group)
        export_form.addRow("Default formats", export_formats_widget)
        export_form.addRow(self.export_write_both_ends)
        export_form.addRow("Characters per line", self.export_max_chars)
        export_form.addRow("Lines per caption", self.export_max_lines)
        export_form.addRow("Minimum caption duration", self.export_min_duration)
        export_form.addRow("Caption gap", self.export_gap)
        export_form.addRow("Filename template", self.export_filename)
        self._settings_form_baseline: dict[str, Any] = {}
        for control in self._settings_control_map.values():
            signal = (
                control.currentIndexChanged
                if isinstance(control, QComboBox)
                else control.valueChanged
                if isinstance(control, (QDoubleSpinBox, QSpinBox))
                else control.textChanged
                if isinstance(control, QLineEdit)
                else control.toggled
                if isinstance(control, QCheckBox)
                else None
            )
            if signal is not None:
                signal.connect(self._update_structured_settings_dirty)
        self.save_preparation_button = QPushButton("Save changed project settings")
        self.save_preparation_button.setToolTip(
            "Only changed controls become project overrides; unchanged global defaults stay inherited"
        )
        self.save_preparation_button.setEnabled(False)
        self.save_preparation_button.clicked.connect(self._save_structured_settings)
        quick_settings = QVBoxLayout()
        profile_row = QHBoxLayout()
        profile_row.addWidget(QLabel("Next-run profile"))
        profile_row.addWidget(self.settings_profile, 1)
        profile_row.addWidget(self.settings_profile_button)
        model_row = QHBoxLayout()
        model_row.addWidget(self.settings_model, 2)
        model_row.addWidget(self.settings_device)
        model_row.addWidget(self.settings_fit, 2)
        model_row.addWidget(self.apply_compute_button)
        quick_settings.addLayout(profile_row)
        quick_settings.addLayout(model_row)
        settings_editor = QHBoxLayout()
        self.setting_key_label = QLabel("Select a setting to edit a project override")
        self.setting_key_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setting_value = QLineEdit()
        self.setting_value.setAccessibleName("Project setting value")
        self.setting_value.setPlaceholderText('Enter a TOML value, for example 30 or "fa"')
        self.apply_project_override_button = QPushButton("Set project override")
        self.apply_project_override_button.clicked.connect(self._set_project_override)
        self.reset_project_override_button = QPushButton("Reset override")
        self.reset_project_override_button.clicked.connect(self._reset_project_override)
        self.apply_project_override_button.setEnabled(False)
        self.reset_project_override_button.setEnabled(False)
        settings_editor.addWidget(self.setting_key_label, 1)
        settings_editor.addWidget(self.setting_value, 2)
        settings_editor.addWidget(self.apply_project_override_button)
        settings_editor.addWidget(self.reset_project_override_button)
        projects_scroll = QScrollArea()
        projects_scroll.setObjectName("page-projects-scroll")
        projects_scroll.setWidgetResizable(True)
        projects_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        projects_scroll.setAccessibleName("Scrollable project list and import form")
        projects_scroll.setWidget(projects_page)
        self.page_stack.addWidget(projects_scroll)
        overview_scroll = QScrollArea()
        overview_scroll.setObjectName("page-overview")
        overview_scroll.setWidgetResizable(True)
        overview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        overview_scroll.setAccessibleName("Scrollable project overview")
        overview_scroll.setWidget(overview_page)
        self.page_stack.addWidget(overview_scroll)
        self.page_stack.addWidget(transcript_pane)
        audio_page = QWidget()
        audio_page.setObjectName("page-audio")
        audio_layout = QVBoxLayout(audio_page)
        audio_layout.setContentsMargins(8, 8, 8, 8)
        audio_layout.addWidget(self.audio)
        range_actions = QHBoxLayout()
        self.range_status = QLabel("Drag across the waveform to select a range")
        self.review_range_button = QPushButton("Review range")
        self.review_range_button.clicked.connect(self._review_selected_range)
        self.rerun_range_button = QPushButton("Retranscribe range")
        self.rerun_range_button.setToolTip(
            "Re-run chunks that overlap this selection; chunk boundaries can extend past it"
        )
        self.rerun_range_button.clicked.connect(self._rerun_selected_range)
        self.review_range_button.setEnabled(False)
        self.rerun_range_button.setEnabled(False)
        range_actions.addWidget(self.range_status, 1)
        range_actions.addWidget(self.review_range_button)
        range_actions.addWidget(self.rerun_range_button)
        audio_layout.addLayout(range_actions)
        audio_layout.addWidget(self.plan_grid, 1)
        self.page_stack.addWidget(audio_page)
        runs_page = QWidget()
        runs_page.setObjectName("page-runs")
        runs_layout = QVBoxLayout(runs_page)
        runs_controls = QHBoxLayout()
        runs_controls.addWidget(QLabel("Run history"))
        self.run_filter = QComboBox()
        self.run_filter.setAccessibleName("Filter run history")
        for label, state in (
            ("All runs", "all"),
            ("Running", "running"),
            ("Complete", "done"),
            ("Failed", "failed"),
            ("Interrupted", "interrupted"),
        ):
            self.run_filter.addItem(label, state)
        self.run_filter.currentIndexChanged.connect(self._filter_run_rows)
        runs_controls.addWidget(self.run_filter)
        self.start_run_button = QPushButton("Start run")
        self.start_run_button.setAccessibleName("Start transcription with these settings")
        self.start_run_button.clicked.connect(self._start_configured_run)
        runs_controls.addWidget(self.start_run_button)
        runs_controls.addStretch(1)
        self.retry_failed_button = QPushButton("Retry failed chunks")
        self.retry_failed_button.clicked.connect(self.resume_project)
        runs_controls.addWidget(self.retry_failed_button)
        self.chunk_diagnostics_button = QPushButton("Chunk diagnostics")
        self.chunk_diagnostics_button.setToolTip(
            "Inspect persisted timing and output metrics for the selected run"
        )
        self.chunk_diagnostics_button.clicked.connect(self._show_run_diagnostics)
        runs_controls.addWidget(self.chunk_diagnostics_button)
        runs_layout.addLayout(runs_controls)
        self.run_options = RunOptionsForm(default_formats=self._default_formats())
        runs_layout.addWidget(self.run_options)
        self._run_options_catalog_loaded = False
        runs_layout.addWidget(self.runs_table, 1)
        runs_layout.addWidget(self.tabs, 1)
        self.page_stack.addWidget(runs_page)
        self.runs_table.cellClicked.connect(self._inspect_run_row)
        exports_page = QWidget()
        exports_page.setObjectName("page-exports")
        exports_layout = QVBoxLayout(exports_page)
        export_actions = QHBoxLayout()
        export_actions.addWidget(QLabel("Export history"))
        export_actions.addStretch(1)
        self.copy_export_button = QPushButton("Copy path")
        self.copy_export_button.clicked.connect(self._copy_export_path)
        self.reexport_button = QPushButton("Re-export")
        self.reexport_button.clicked.connect(self._reexport_selected)
        export_actions.addWidget(self.copy_export_button)
        export_actions.addWidget(self.reexport_button)
        self.open_exports_button = QPushButton("Open export folder")
        self.open_exports_button.clicked.connect(self._open_export_folder)
        export_actions.addWidget(self.open_exports_button)
        exports_layout.addLayout(export_actions)
        exports_layout.addWidget(self.export_composer)
        exports_layout.addWidget(self.exports_table, 1)
        self.exports_table.cellDoubleClicked.connect(self._reveal_export_row)
        self.exports_table.cellClicked.connect(self._inspect_export_row)
        self.page_stack.addWidget(exports_page)
        settings_page = QWidget()
        settings_layout = QVBoxLayout(settings_page)
        settings_layout.addWidget(
            QLabel("Effective configuration · global defaults and resolved project values")
        )
        settings_layout.addLayout(quick_settings)
        settings_layout.addWidget(preparation_group)
        settings_layout.addWidget(self.save_preparation_button, 0, Qt.AlignmentFlag.AlignRight)
        settings_layout.addWidget(export_group)
        settings_layout.addWidget(self.settings_tree, 1)
        settings_layout.addLayout(settings_editor)
        diagnostics_group = QGroupBox("Machine diagnostics")
        diagnostics_layout = QVBoxLayout(diagnostics_group)
        diagnostics_intro = QLabel(
            "Check runtime dependencies and model fit for this machine. Select a row to inspect its details."
        )
        diagnostics_intro.setWordWrap(True)
        diagnostics_layout.addWidget(diagnostics_intro)
        self.doctor_button = QPushButton("Run machine diagnostics")
        self.doctor_button.clicked.connect(self.show_doctor)
        diagnostics_layout.addWidget(self.doctor_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.diagnostics_status = QLabel("Diagnostics have not been run in this session.")
        self.diagnostics_status.setProperty("role", "muted")
        diagnostics_layout.addWidget(self.diagnostics_status)
        self.diagnostics_checks_table = QTableWidget(0, 3)
        self.diagnostics_checks_table.setHorizontalHeaderLabels(["Check", "Status", "Details"])
        self.diagnostics_checks_table.setAccessibleName("Machine dependency diagnostics")
        self.diagnostics_checks_table.setSortingEnabled(True)
        diagnostics_layout.addWidget(self.diagnostics_checks_table)
        self.diagnostics_models_table = QTableWidget(0, 5)
        self.diagnostics_models_table.setHorizontalHeaderLabels(
            ["Model", "Label", "VRAM", "Fit", "Availability"]
        )
        self.diagnostics_models_table.setAccessibleName("Model hardware fit diagnostics")
        self.diagnostics_models_table.setSortingEnabled(True)
        diagnostics_layout.addWidget(self.diagnostics_models_table)
        settings_layout.addWidget(diagnostics_group)
        settings_scroll = QScrollArea()
        settings_scroll.setObjectName("page-settings")
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setAccessibleName("Scrollable settings page")
        settings_scroll.setWidget(settings_page)
        self.page_stack.addWidget(settings_scroll)

        self.page_title = QLabel("Projects")
        self.page_title.setObjectName("page-title")
        self.page_subtitle = QLabel("Your local lecture workspaces")
        self.page_subtitle.setObjectName("page-subtitle")
        self.page_subtitle.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        page_heading = QWidget()
        page_heading.setObjectName("page-heading")
        page_heading_layout = QHBoxLayout(page_heading)
        page_heading_layout.setContentsMargins(14, 8, 14, 8)
        page_heading_layout.setSpacing(4)
        page_labels = QVBoxLayout()
        page_labels.setSpacing(1)
        page_labels.addWidget(self.page_title)
        page_labels.addWidget(self.page_subtitle)
        page_heading_layout.addLayout(page_labels, 1)

        self.page_frame = QFrame()
        self.page_frame.setObjectName("workspace-page")
        page_frame_layout = QVBoxLayout(self.page_frame)
        page_frame_layout.setContentsMargins(0, 0, 0, 0)
        page_frame_layout.setSpacing(0)
        page_frame_layout.addWidget(page_heading)
        page_frame_layout.addWidget(self.page_stack, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.workspace_nav)
        splitter.addWidget(self.explorer)
        splitter.addWidget(self.page_frame)
        self.inspector = InspectorPanel(self)
        self.inspector.setObjectName("workspace-inspector")
        self._set_inspector_record(
            "Selection", "Select a segment, chunk, run, or export to inspect it."
        )
        splitter.addWidget(self.inspector)
        self.inspector.setMinimumWidth(244)
        self.inspector.setMaximumWidth(284)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(2, 1)
        splitter.setSizes([46, 232, 770, 284])
        self.workspace_splitter = splitter

        # The progress of a run belongs above everything, where it is
        # seen without changing tabs. It is hidden until a run starts.
        self.progress = RunProgressPanel()
        self.progress.cancelRequested.connect(self.cancel_run)
        self.progress.pauseRequested.connect(self.pause_run)
        self.progress.resumeRequested.connect(self.resume_run)
        self.progress.setVisible(False)
        self.workspace_header = QLabel("")
        self.workspace_header.setObjectName("workspace-header")
        self.workspace_context = QLabel("Projects")
        self.workspace_context.setObjectName("workspace-context")
        self.workspace_context.setProperty("role", "muted")
        self.workspace_context.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._page_subtitles = {
            "Projects": "Create a project, import sources, or open recent lecture work.",
            "Overview": "Project health, recent activity, and the next recommended action.",
            "Transcript": "Review confidence, edit a versioned transcript, and preserve engine output.",
            "Audio": "Listen, inspect the chunk plan, and select a range for review or rerun.",
            "Runs": "Run configuration, checkpoint status, and persisted job history.",
            "Exports": "Choose a transcript revision, formats, caption options, and destination.",
            "Settings": "Effective project configuration, model fit, and machine diagnostics.",
        }
        self.navigation_toggle = QToolButton()
        self.navigation_toggle.setText("Projects")
        self.navigation_toggle.setAccessibleName("Toggle project explorer")
        self.navigation_toggle.setCheckable(True)
        self.navigation_toggle.setChecked(True)
        self.navigation_toggle.setToolTip("Show or hide the project explorer (Ctrl+B)")
        self.navigation_toggle.toggled.connect(self.explorer.setVisible)
        self.inspector_toggle = QToolButton()
        self.inspector_toggle.setText("Inspector")
        self.inspector_toggle.setAccessibleName("Toggle selection inspector")
        self.inspector_toggle.setCheckable(True)
        self.inspector_toggle.setChecked(True)
        self.inspector_toggle.setToolTip("Show or hide the selection inspector (Ctrl+I)")
        self.inspector_toggle.toggled.connect(self.inspector.setVisible)
        self.theme_toggle = QToolButton()
        self.theme_toggle.setText("◐")
        self.theme_toggle.setAccessibleName("Toggle light and dark theme")
        self.theme_toggle.setToolTip("Switch between the Partow light and dark palettes")
        self.theme_toggle.clicked.connect(self._toggle_theme)
        self.command_button = QToolButton()
        self.command_button.setText("Search commands…  Ctrl+K")
        self.command_button.setAccessibleName("Open command palette")
        self.command_button.clicked.connect(self._show_command_palette)
        self.more_button = QToolButton()
        self.more_button.setText("More")
        self.more_button.setAccessibleName("Open additional workspace commands")
        self.more_button.setToolTip("Project, run, transcript, machine, and configuration commands")
        self.brand_label = QLabel(f"LectureTron {__version__}")
        self.brand_label.setObjectName("brand-name")
        self.header_new_button = QToolButton()
        self.header_new_button.setText("New")
        self.header_new_button.setToolTip("Create a project and import audio (Ctrl+N)")
        self.header_new_button.clicked.connect(self.new_project)
        self.header_add_button = QToolButton()
        self.header_add_button.setText("Add audio")
        self.header_add_button.setToolTip("Add source audio to this project (Ctrl+A)")
        self.header_add_button.clicked.connect(self.add_sources)
        self.header_run_button = QToolButton()
        self.header_run_button.setText("Run")
        self.header_run_button.setProperty("primary", True)
        self.header_run_button.setToolTip("Start transcription (Ctrl+R)")
        self.header_run_button.clicked.connect(self.run_project)
        self.header_export_button = QToolButton()
        self.header_export_button.setText("Export")
        self.header_export_button.setToolTip("Export a transcript (Ctrl+E)")
        self.header_export_button.clicked.connect(self.export_transcript)
        header_row = QHBoxLayout()
        header_row.setContentsMargins(10, 5, 10, 5)
        header_row.setSpacing(8)
        header_row.addWidget(self.brand_label)
        header_row.addWidget(QLabel("/"))
        header_row.addWidget(self.workspace_header)
        header_row.addWidget(self.workspace_context, 1)
        header_row.addWidget(self.header_new_button)
        header_row.addWidget(self.header_add_button)
        header_row.addWidget(self.header_run_button)
        header_row.addWidget(self.header_export_button)
        header_row.addWidget(self.command_button)
        header_row.addWidget(self.more_button)
        header_row.addWidget(self.theme_toggle)
        header_row.addWidget(self.navigation_toggle)
        header_row.addWidget(self.inspector_toggle)

        central = QWidget()
        central.setObjectName("central-workspace")
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addLayout(header_row)
        self.workspace_alert = InlineAlert(central)
        central_layout.addWidget(self.workspace_alert)
        central_layout.addWidget(self.progress)
        central_layout.addWidget(splitter, 1)
        self.setCentralWidget(central)
        self._theme_mode = apply_partow_theme(self, "system")
        self.workspace_nav.set_theme_mode(self._theme_mode)
        self.status = QStatusBar()
        self.setStatusBar(self.status)

        # The status bar holds the state of the window, so a message that
        # comes and goes does not wipe out what the reader needs to know.
        self._state_project = QLabel("")
        self._state_model = QLabel("")
        self._state_device = QLabel("")
        for state_widget in (self._state_project, self._state_model, self._state_device):
            state_widget.setStyleSheet("padding: 0 10px; color: palette(mid);")
            self.status.addPermanentWidget(state_widget)
        self._update_page_heading("Projects")

        # The elapsed time and the estimate need a tick of their own, or
        # they only move when a chunk finishes, which can be minutes.
        self._clock = QTimer(self)
        self._clock.setInterval(1_000)
        self._clock.timeout.connect(self._tick_clock)
        self._run_started_at = 0.0
        self._run_total = 0
        self._run_terminal_state: str | None = None

    def _navigate_workspace(self, page: str) -> None:
        """Show the page named by persistent workspace navigation."""
        if page not in NAVIGATION:
            return
        if hasattr(self, "page_stack"):
            self.page_stack.setCurrentIndex(NAVIGATION.index(page))
        self._update_page_heading(page)
        if hasattr(self, "workspace_context"):
            self._render_workspace_context(page=page)
        self.workspace_state.update(page=page)

    def _update_page_heading(self, page: str) -> None:
        """Keep the page heading and its project context aligned to navigation."""
        if not hasattr(self, "page_title"):
            return
        self.page_title.setText("Audio & Chunk Plan" if page == "Audio" else page)
        if self._project is None:
            subtitle = self._page_subtitles[page]
        else:
            subtitle = f"{self._project.title} · {self._page_subtitles[page]}"
        self.page_subtitle.setText(subtitle)

    def _workspace_state_changed(self, state: WorkspaceState) -> None:
        """Render shared header state from the latest immutable snapshot."""
        if not hasattr(self, "workspace_header"):
            return
        if state.project is None:
            self.workspace_header.clear()
            self._render_workspace_context(page=state.page)
            return
        snapshot = state.snapshot
        title = snapshot.get("title")
        project_state = snapshot.get("state")
        if title and project_state:
            active = snapshot.get("active_run") or snapshot.get("latest_run") or {}
            self.workspace_header.setText(str(title))
            self._update_page_heading(state.page)
            self._render_workspace_context(
                page=state.page,
                project_state=state_label(str(project_state)),
                duration=format_hms(float(snapshot.get("duration", 0.0))),
                sources=int(snapshot.get("source_count", 0)),
                active_run=str(active.get("state", "not started")),
            )

    def _render_workspace_context(
        self,
        *,
        page: str,
        project_state: str = "",
        duration: str = "",
        sources: int = 0,
        active_run: str = "",
    ) -> None:
        """Keep page location and project health readable as separate cues."""
        if not hasattr(self, "workspace_context"):
            return
        details = [page]
        if project_state:
            details.extend([project_state, duration, f"{sources} source(s)", f"run {active_run}"])
        if page == "Transcript" and hasattr(self, "revision_choice"):
            revision = self.revision_choice.currentText()
            if revision:
                details.append(revision)
        self.workspace_context.setText("  /  ".join(details))
        self._update_page_heading(page)

    def _set_inspector_record(self, title: str, record: Any) -> None:
        self.inspector.set_record(title, record)
        selected = record if isinstance(record, dict) else {"details": str(record)}
        self.workspace_state.update(selected=selected)

    def _revision_saved(self, snapshot: Any) -> None:
        self.workspace_state.apply_event(
            WorkspaceEvent(
                "transcript.revision_saved",
                self.selected_project,
                {"revision_id": snapshot.record.id},
            )
        )
        self._refresh_workspace_pages({"overview"})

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
        bar.hide()

        _tool_action(bar, "New project", self.new_project, "Ctrl+N")
        _tool_action(bar, "Add audio", self.add_sources, "Ctrl+A")
        bar.addSeparator()
        _tool_action(bar, "Run", self.run_project, "Ctrl+R")
        _tool_action(bar, "Resume", self.resume_workflow, "Ctrl+Shift+R")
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
        _add_action(project_menu, "&Info and status...", self.show_info_and_status, "Ctrl+Shift+I")
        _add_action(project_menu, "Chunk &plan...", self.show_chunk_plan, "Ctrl+P")
        project_menu.addSeparator()
        _add_action(project_menu, "&Refresh", self.refresh_projects, "F5")
        project_menu.addSeparator()
        _add_action(project_menu, "&Quit", self.close, "Ctrl+Q")

        run_menu = _menu(bar, "&Run")
        _add_action(run_menu, "&Run project...", self.run_project, "Ctrl+R")
        _add_action(run_menu, "&Resume project", self.resume_workflow, "Ctrl+Shift+R")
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
        self.more_menu = QMenu(self)
        for menu_action in bar.actions():
            menu = menu_action.menu()
            if menu is not None:
                self.more_menu.addMenu(menu)
        self.more_button.setMenu(self.more_menu)
        self.more_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        bar.hide()
        self._add_shortcut("Ctrl+K", self._show_command_palette)
        self._add_shortcut("Ctrl+B", self._toggle_explorer)
        self._add_shortcut("Ctrl+I", self._toggle_inspector)
        self._add_shortcut("F6", self.audio.toggle)
        self._add_shortcut("Alt+Left", self._skip_back)
        self._add_shortcut("Alt+Right", self._skip_forward)
        for index, page in enumerate(NAVIGATION[1:], start=1):
            self._add_shortcut(f"Ctrl+{index}", partial(self._show_page, page))

    def _add_shortcut(self, sequence: str, callback: Callable[[], Any]) -> QAction:
        action = QAction(self)
        action.setShortcut(sequence)
        action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        action.triggered.connect(callback)
        self.addAction(action)
        return action

    def _show_page(self, page: str) -> None:
        self.workspace_nav.set_page(page)

    def _toggle_theme(self) -> None:
        self._theme_mode = apply_partow_theme(
            self, "dark" if self._theme_mode == "light" else "light"
        )
        self.workspace_nav.set_theme_mode(self._theme_mode)
        self.theme_toggle.setToolTip(
            f"Switch to the Partow {'light' if self._theme_mode == 'dark' else 'dark'} palette"
        )

    def _toggle_explorer(self) -> None:
        self.navigation_toggle.setChecked(not self.navigation_toggle.isChecked())

    def _toggle_inspector(self) -> None:
        self.inspector_toggle.setChecked(not self.inspector_toggle.isChecked())

    def _filter_projects(self, query: str) -> None:
        needle = query.casefold().strip()
        for index in range(self.projects.count()):
            item = self.projects.item(index)
            if item is not None:
                item.setHidden(needle not in item.text().casefold())

    def _skip_back(self) -> None:
        self.audio.skip(-5.0)

    def _skip_forward(self) -> None:
        self.audio.skip(5.0)

    def _show_command_palette(self) -> None:
        commands = [
            "Projects",
            "Overview",
            "Transcript",
            "Audio",
            "Runs",
            "Exports",
            "Settings",
            "New project",
            "Add audio",
            "Run",
            "Resume",
            "Pause",
            "Cancel",
            "Export",
            "Doctor",
            "Model catalog",
            "Profiles",
            "Record audio",
            "Probe audio files",
            "Clean derived files",
            "Convert checkpoint",
            "Project status",
            "Chunk plan",
            "Refresh projects",
            "Switch theme",
            "Open export folder",
        ]
        palette = CommandPalette(commands, self)
        if not palette.exec() or palette.command is None:
            return
        command = palette.command
        pages = set(NAVIGATION)
        if command in pages:
            self._show_page(command)
            return
        actions = {
            "New project": self.new_project,
            "Add audio": self.add_sources,
            "Run": self.run_project,
            "Resume": self.resume_workflow,
            "Pause": self.pause_run,
            "Cancel": self.cancel_run,
            "Export": self.export_transcript,
            "Doctor": self.show_doctor,
            "Model catalog": self.show_models,
            "Profiles": self.show_profiles,
            "Record audio": self.record,
            "Probe audio files": self.probe_files,
            "Clean derived files": self.clean,
            "Convert checkpoint": self.convert_model,
            "Project status": self.show_info_and_status,
            "Chunk plan": self.show_chunk_plan,
            "Refresh projects": self.refresh_projects,
            "Switch theme": self._toggle_theme,
            "Open export folder": self._open_export_folder,
        }
        actions[command]()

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
        self.log_view.appendPlainText(f"error: {message}")
        self.status.showMessage(message, 8_000)
        self.workspace_alert.show_message(message, "error")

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
        on_failure: Callable[[str], None] | None = None,
        reporter: SignalReporter | None = None,
        task: BackgroundTask | None = None,
    ) -> None:
        """Run one ops call on a worker thread."""
        if self._busy():
            self._say("a task is already running")
            return
        self.workspace_alert.show_message("Working…", "busy")
        if task is None:
            assert target is not None
            task = BackgroundTask(target, self)
        if reporter is not None:
            task.chunk.connect(self._on_chunk)
            task.chunkFailed.connect(self._on_chunk)
            task.runStarted.connect(self._run_begun)
        task.succeeded.connect(on_success)
        task.failed.connect(on_failure or self._error)
        task.phase.connect(self._on_task_phase)
        task.finished.connect(self._task_finished)
        self._task = task
        task.start()

    def _task_finished(self) -> None:
        self._run_control = None
        self._record_stop = None
        self._task = None
        if self.workspace_alert.severity == "busy":
            self.workspace_alert.clear()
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

    def _on_task_phase(self, message: str) -> None:
        phase, separator, detail = message.partition(":")
        phase_key = phase.strip().casefold()
        labels = {
            "prepare": "Preparing audio",
            "plan": "Planning speech chunks",
            "transcribe": "Transcribing chunks",
            "postprocess": "Cleaning transcript",
            "export": "Writing run exports",
        }
        if phase_key == "paused":
            self.progress.set_paused()
            self._refresh_workspace_pages({"overview", "runs"})
        elif phase_key == "resume":
            self.progress.set_running("Resuming from saved checkpoint")
            self._refresh_workspace_pages({"overview", "runs"})
        elif phase_key in labels:
            self.progress.set_running(
                f"{labels[phase_key]} · {detail.strip()}"
                if separator and detail.strip()
                else labels[phase_key]
            )
        self._log(message)

    def _run_begun(self, info: RunStarted) -> None:
        """The run told the window how big the job is."""
        if self.workspace_alert.severity == "busy":
            self.workspace_alert.clear()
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
        """Hide transient progress or leave the terminal run result visible."""
        self._clock.stop()
        self._run_started_at = 0.0
        self._run_total = 0
        if self._run_terminal_state is None:
            self.progress.setVisible(False)
            self.progress.grid.clear()
        else:
            self.progress.finish(self._run_terminal_state)
            self.progress.setVisible(True)
        self.cancel_action.setEnabled(False)
        self._refresh_workspace_pages({"overview", "runs", "exports"})

    def _refresh_after_change(self) -> None:
        self.workspace_state.apply_event(WorkspaceEvent("project.changed", self.selected_project))
        self.refresh_projects()
        self.load_project_views()

    def _refresh_workspace_pages(self, sections: set[str] | None = None) -> None:
        """Refresh only the read models invalidated by a workflow event."""
        requested = sections or {"overview", "runs", "exports", "settings"}
        name = self.selected_project
        if name is None:
            if "overview" in requested:
                self.workspace_state.update(
                    project=None,
                    snapshot={},
                    selected={},
                    dirty=False,
                    last_event=WorkspaceEvent("project.cleared"),
                )
                self.overview_view.clear()
                self.overview_view.addItem("Select or create a project to begin.")
                self.overview_chunk_grid.clear_plan()
                self.overview_sources_table.setRowCount(0)
                self.overview_runs_table.setRowCount(0)
                self.overview_exports_table.setRowCount(0)
                self._set_overview_cards(
                    [
                        (
                            "Project health",
                            "No project selected",
                            "Choose a project to see its next step.",
                        )
                    ]
                )
                self.overview_action.setText("Create or select a project")
                self.overview_action.setEnabled(False)
            if "runs" in requested:
                self.runs_table.setRowCount(0)
            if "exports" in requested:
                self.exports_table.setRowCount(0)
                self.export_composer.set_project_data([], ())
            if "settings" in requested:
                self.settings_tree.clear()
            return
        try:
            if "overview" in requested:
                self._render_overview(workspace_snapshot(name))
            if "runs" in requested:
                self._render_run_history(name)
            if "exports" in requested:
                self._render_export_history(name)
            if "settings" in requested:
                global_config = config_view().settings.model_dump(mode="json")
                effective = settings_for(
                    RequestOptions(profile=self._profile or None),
                    project_dir=self._project.root if self._project is not None else None,
                    log_to_console=False,
                ).model_dump(mode="json")
                overrides = project_config_overrides(name)
                self._render_settings_tree(global_config, effective, overrides)
        except (LectureTronError, OSError, ValueError) as exc:
            message = f"Could not load workspace details: {exc}"
            self.overview_view.clear()
            self.overview_view.addItem(message)
            self.overview_runs_table.setRowCount(0)
            self.overview_exports_table.setRowCount(0)
            self.overview_sources_table.setRowCount(0)
            self.overview_chunk_grid.clear_plan()
            self.workspace_alert.show_message(message, "error")

    def _render_overview(self, overview: Any) -> None:
        name = self.selected_project
        if name is None:
            return
        self.workspace_state.apply_event(
            WorkspaceEvent("workspace.snapshot", name, overview.as_dict())
        )
        latest = overview.latest_run or {}
        next_action = (
            "Import audio"
            if not overview.source_count
            else "View active run"
            if overview.active_run is not None
            else "Resume run"
            if overview.state in {"failed", "interrupted"}
            else "Run transcription"
            if not overview.transcript_available
            else "Review transcript"
            if overview.doubtful_segments or overview.unresolved_items
            else "Export transcript"
        )
        callbacks = {
            "Import audio": self.add_sources,
            "View active run": lambda: self._show_page("Runs"),
            "Resume run": self.resume_project,
            "Run transcription": self.run_project,
            "Review transcript": lambda: self._show_page("Transcript"),
            "Export transcript": self.export_transcript,
        }
        self.overview_action.setText(next_action)
        self.overview_action.setEnabled(True)
        self._overview_action_callback = callbacks[next_action]
        self._set_overview_cards(
            [
                (
                    "Project health",
                    state_label(overview.state),
                    f"{overview.source_count} sources · prepared audio {'ready' if overview.prepared else 'needed'} · transcript {'available' if overview.transcript_available else 'not available'}",
                ),
                (
                    "Audio",
                    format_hms(overview.duration),
                    f"{overview.source_count} source(s) · estimated speech ratio {'unknown' if overview.speech_ratio is None else f'{overview.speech_ratio:.0%}'}",
                ),
                (
                    "Needs review",
                    str(
                        overview.doubtful_segments
                        + overview.flagged_segments
                        + overview.unresolved_items
                    ),
                    f"{overview.doubtful_segments} doubtful segments · {overview.low_probability_words} low-probability words · {overview.flagged_segments} flagged · {overview.unresolved_items} unresolved",
                ),
                (
                    "Latest run",
                    str(latest.get("state", "No runs yet")),
                    f"{latest.get('model_id') or 'Model unavailable'} · {latest.get('device') or 'device unavailable'} · {latest.get('chunks_cached', 0)} cached · {latest.get('chunks_failed', 0)} failed · {latest.get('elapsed_s', 0):.1f}s · {latest.get('realtime_factor') or '—'}× realtime",
                ),
            ]
        )
        self.overview_view.clear()
        for item in overview.activity[:8]:
            activity_row = QListWidgetItem(f"{item.at}  ·  {item.label}")
            if item.details:
                activity_row.setToolTip(item.details)
            activity_row.setData(Qt.ItemDataRole.UserRole, item.kind)
            self.overview_view.addItem(activity_row)
        if not overview.activity:
            self.overview_view.addItem("No project activity recorded yet.")

        self.overview_sources_table.setRowCount(len(overview.sources))
        for source_row, source in enumerate(overview.sources):
            source_values = (
                str(source.get("name", "Audio source")),
                format_hms(float(source.get("duration", 0) or 0)),
                f"{int(source.get('size_bytes', 0) or 0) / 1024:.1f} KiB",
            )
            for column, value in enumerate(source_values):
                self.overview_sources_table.setItem(source_row, column, QTableWidgetItem(value))
        self.overview_sources_table.resizeColumnsToContents()
        self.overview_runs_table.setRowCount(min(5, len(overview.runs)))
        for row, run in enumerate(overview.runs[:5]):
            rtf = run.get("realtime_factor")
            run_values = (
                str(run.get("id", "—")),
                str(run.get("model_id") or "—"),
                f"{run.get('chunks_done', 0)}/{run.get('chunks_total', 0)}",
                f"{rtf:.2f}×" if isinstance(rtf, (int, float)) else "—",
                state_label(str(run.get("state", "unknown"))),
            )
            for column, value in enumerate(run_values):
                cell = QTableWidgetItem(value)
                cell.setData(Qt.ItemDataRole.UserRole, run)
                self.overview_runs_table.setItem(row, column, cell)
        self.overview_runs_table.resizeColumnsToContents()
        self.overview_exports_table.setRowCount(min(5, len(overview.exports)))
        for row, record in enumerate(overview.exports[:5]):
            paths = record.get("paths", record.get("files", []))
            if not paths and record.get("path"):
                paths = [record["path"]]
            if isinstance(paths, str):
                paths = [paths]
            export_values = (
                str(record.get("created_at", record.get("at", "—"))),
                str(record.get("revision_id") or "Engine output"),
                str(len(paths)),
                str(record.get("state", "complete")),
            )
            for column, value in enumerate(export_values):
                cell = QTableWidgetItem(value)
                cell.setData(Qt.ItemDataRole.UserRole, record)
                self.overview_exports_table.setItem(row, column, cell)
        self.overview_exports_table.resizeColumnsToContents()
        # fill_plan updates the overview map from the same async plan used by
        # the Audio workspace. No extra audio preparation is triggered here.

    def _on_overview_chunk_picked(self, index: int) -> None:
        self._show_page("Audio")
        self._on_chunk_picked(index)

    def _inspect_overview_run_row(self, row: int, _column: int) -> None:
        item = self.overview_runs_table.item(row, 0)
        if item is not None:
            self._set_inspector_record("Run", item.data(Qt.ItemDataRole.UserRole))

    def _inspect_overview_export_row(self, row: int, _column: int) -> None:
        item = self.overview_exports_table.item(row, 0)
        if item is not None:
            self._set_inspector_record("Export", item.data(Qt.ItemDataRole.UserRole))

    def _reveal_overview_export_row(self, row: int, _column: int) -> None:
        item = self.overview_exports_table.item(row, 0)
        record = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not isinstance(record, dict):
            return
        paths = record.get("paths", record.get("files", []))
        if not paths and record.get("path"):
            paths = [record["path"]]
        if isinstance(paths, str):
            paths = [paths]
        if not paths:
            self._say("this export has no file path to reveal")
            return
        try:
            reveal_export(paths[0])
        except (OSError, LectureTronError, ValueError) as exc:
            self._error(str(exc))
        else:
            self._say(f"revealed {paths[0]}")

    def _render_run_history(self, name: str) -> None:
        runs = run_history(name)
        self.runs_table.setRowCount(len(runs))
        for row, run in enumerate(runs):
            run_values = (
                str(run.id),
                run.state,
                run.model_id or "—",
                run.device or "—",
                f"{run.chunks_done}/{run.chunks_total}",
                f"{run.elapsed_s:.1f}s",
                f"{run.realtime_factor:.2f}x" if run.realtime_factor is not None else "—",
            )
            for column, value in enumerate(run_values):
                self.runs_table.setItem(row, column, QTableWidgetItem(value))
        self.runs_table.resizeColumnsToContents()
        self._filter_run_rows()

    def _render_export_history(self, name: str) -> None:
        exports = export_history(name)
        revisions = [(revision.id, revision.name) for revision in list_revisions(name)]
        settings = self._export_settings()
        self.export_composer.set_project_data(
            revisions,
            tuple(settings.export.default_formats),
            self._project.exports_dir if self._project is not None else None,
            settings.export.model_dump(mode="json"),
        )
        self.exports_table.setRowCount(len(exports))
        for row, record in enumerate(exports):
            paths = record.get("paths", record.get("files", []))
            if not paths and record.get("path"):
                paths = [record["path"]]
            if isinstance(paths, str):
                paths = [paths]
            export_values = (
                str(record.get("created_at", record.get("at", "—"))),
                str(record.get("revision_id") or "Engine output"),
                f"{record.get('start', 0)}–{record.get('end', 'end')}",
                "; ".join(str(path) for path in paths),
                str(record.get("state", "complete")),
            )
            for column, value in enumerate(export_values):
                cell = QTableWidgetItem(value)
                cell.setData(Qt.ItemDataRole.UserRole, record)
                self.exports_table.setItem(row, column, cell)
        self.exports_table.resizeColumnsToContents()

    def _set_overview_cards(self, cards: list[tuple[str, str, str]]) -> None:
        while self.overview_cards_layout.count():
            item = self.overview_cards_layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for index, (title, value, detail) in enumerate(cards):
            self.overview_cards_layout.addWidget(
                workspace_card(title, value, detail, self.overview_cards), index // 2, index % 2
            )

    def _render_settings_tree(
        self, defaults: dict[str, Any], effective: dict[str, Any], overrides: dict[str, Any]
    ) -> None:
        self._load_settings_choices()
        self.settings_tree.clear()
        self._settings_effective = effective
        self._settings_overrides = overrides

        def add_values(
            parent: QTreeWidgetItem | None,
            default_value: Any,
            effective_value: Any,
            prefix: str = "",
        ) -> None:
            keys = (
                sorted(set(default_value) | set(effective_value))
                if isinstance(default_value, dict) and isinstance(effective_value, dict)
                else []
            )
            if keys:
                for key in keys:
                    left = default_value.get(key) if isinstance(default_value, dict) else None
                    right = effective_value.get(key) if isinstance(effective_value, dict) else None
                    title = str(key)
                    if isinstance(left, dict) or isinstance(right, dict):
                        node = QTreeWidgetItem([title, "", ""])
                        if parent is None:
                            self.settings_tree.addTopLevelItem(node)
                        else:
                            parent.addChild(node)
                        add_values(node, left or {}, right or {}, f"{prefix}{title}.")
                        continue
                    cell = QTreeWidgetItem([title, _setting_value(left), _setting_value(right)])
                    full_key = f"{prefix}{title}"
                    cell.setToolTip(0, full_key)
                    is_project_override = _has_setting(overrides, full_key)
                    if is_project_override or left != right:
                        source = "project override" if is_project_override else "resolved override"
                        cell.setText(0, f"{title} · {source}")
                    if parent is None:
                        self.settings_tree.addTopLevelItem(cell)
                    else:
                        parent.addChild(cell)

        add_values(None, defaults, effective)
        self.settings_tree.expandToDepth(1)
        self.settings_profile.blockSignals(True)
        profile_index = self.settings_profile.findData(self._profile)
        self.settings_profile.setCurrentIndex(max(0, profile_index))
        self.settings_profile.blockSignals(False)
        model_value = _setting_at(effective, "model.model_id") or ""
        model_index = self.settings_model.findData(model_value)
        if model_index < 0 and model_value:
            self.settings_model.addItem(f"{model_value} · configured", model_value)
            model_index = self.settings_model.count() - 1
        self.settings_model.blockSignals(True)
        self.settings_model.setCurrentIndex(max(0, model_index))
        self.settings_model.blockSignals(False)
        device_value = _setting_at(effective, "model.device") or ""
        device_index = self.settings_device.findData(device_value)
        if device_index < 0 and device_value:
            self.settings_device.addItem(f"{device_value} · configured", device_value)
            device_index = self.settings_device.count() - 1
        self.settings_device.blockSignals(True)
        self.settings_device.setCurrentIndex(max(0, device_index))
        self.settings_device.blockSignals(False)
        self._update_model_fit_hint()
        baseline: dict[str, Any] = {}
        for key, control in self._settings_control_map.items():
            value = _setting_at(effective, key)
            self._set_structured_control(control, value)
            baseline[key] = value
        formats = list(_setting_at(effective, "export.default_formats") or [])
        for name, check in self.export_format_checks.items():
            check.blockSignals(True)
            check.setChecked(name in formats)
            check.blockSignals(False)
        baseline["export.default_formats"] = formats
        self._settings_form_baseline = baseline
        self._update_structured_settings_dirty()
        self.setting_key_label.setText("Select a setting to edit a project override")
        self.setting_value.clear()
        self.apply_project_override_button.setEnabled(False)
        self.reset_project_override_button.setEnabled(False)

    def _set_structured_control(self, control: QWidget, value: Any) -> None:
        control.blockSignals(True)
        if isinstance(control, QCheckBox):
            control.setChecked(bool(value))
        elif isinstance(control, QComboBox):
            index = control.findData(value)
            if index < 0:
                control.addItem(str(value), value)
                index = control.count() - 1
            control.setCurrentIndex(index)
        elif isinstance(control, QDoubleSpinBox):
            control.setValue(float(value))
        elif isinstance(control, QSpinBox):
            control.setValue(int(value))
        elif isinstance(control, QLineEdit):
            control.setText(str(value or ""))
        control.blockSignals(False)

    def _structured_control_value(self, control: QWidget) -> Any:
        if isinstance(control, QCheckBox):
            return control.isChecked()
        if isinstance(control, QComboBox):
            return control.currentData()
        if isinstance(control, (QDoubleSpinBox, QSpinBox)):
            return control.value()
        if isinstance(control, QLineEdit):
            return control.text()
        return None

    def _update_structured_settings_dirty(self, *_args: Any) -> None:
        changed = [
            key
            for key, control in self._settings_control_map.items()
            if key in self._settings_form_baseline
            and self._structured_control_value(control) != self._settings_form_baseline[key]
        ]
        current_formats = [
            name for name, check in self.export_format_checks.items() if check.isChecked()
        ]
        if (
            "export.default_formats" in self._settings_form_baseline
            and current_formats != self._settings_form_baseline["export.default_formats"]
        ):
            changed.append("export.default_formats")
        self.save_preparation_button.setEnabled(bool(changed) and self.selected_project is not None)
        self.save_preparation_button.setToolTip(
            "Changed: " + ", ".join(changed)
            if changed
            else "Only changed controls become project overrides; unchanged global defaults stay inherited"
        )

    def _save_structured_settings(self) -> None:
        name = self._require_project()
        if name is None:
            return
        values = {
            key: json.dumps(self._structured_control_value(control))
            for key, control in self._settings_control_map.items()
            if key in self._settings_form_baseline
            and self._structured_control_value(control) != self._settings_form_baseline[key]
        }
        current_formats = [
            name for name, check in self.export_format_checks.items() if check.isChecked()
        ]
        if current_formats != self._settings_form_baseline.get("export.default_formats"):
            if not current_formats:
                self._error("Select at least one default export format.")
                return
            values["export.default_formats"] = json.dumps(current_formats)
        if not values:
            self._say("no preparation settings have changed")
            return
        try:
            project_config_set_many(name, values)
        except (LectureTronError, OSError, ValueError) as exc:
            self._error(str(exc))
            return
        self.workspace_state.apply_event(
            WorkspaceEvent("settings.project_override_set", name, {"settings": list(values)})
        )
        self._say(f"Saved {len(values)} project setting(s)")
        self._refresh_workspace_pages({"settings", "overview"})

    def _load_settings_choices(self) -> None:
        """Load model/profile catalog metadata through ops, once per window."""
        if self._settings_model_rows:
            return
        try:
            profiles = profiles_rows()
            models = models_rows()
            hardware = vram_picture()
        except LectureTronError as exc:
            self.settings_fit.setText(f"Catalog unavailable: {exc}")
            return
        self._settings_free_vram_gb = float(hardware.get("free_gb", 0.0))
        self.settings_profile.blockSignals(True)
        for name, description in profiles:
            self.settings_profile.addItem(name, name)
            self.settings_profile.setItemData(
                self.settings_profile.count() - 1, description, Qt.ItemDataRole.ToolTipRole
            )
        self.settings_profile.blockSignals(False)
        self.settings_model.blockSignals(True)
        for row in models:
            model_id = str(row.get("id", ""))
            if not model_id:
                continue
            self._settings_model_rows[model_id] = row
            required = row.get("min_vram_gb")
            fit = (
                "fits available VRAM"
                if required and model_fits(float(required), self._settings_free_vram_gb)
                else "may exceed available VRAM"
                if required and self._settings_free_vram_gb > 0
                else "VRAM requirement not listed"
            )
            status = "ready" if row.get("implemented") and row.get("usable") else "catalog only"
            hint = f"{fit} · {status}"
            if required:
                hint += f" · minimum {float(required):.1f} GiB"
            self.settings_model.addItem(model_id, model_id)
            self.settings_model.setItemData(
                self.settings_model.count() - 1, hint, Qt.ItemDataRole.ToolTipRole
            )
        self.settings_model.blockSignals(False)

    def _update_model_fit_hint(self, _index: int = -1) -> None:
        model_id = str(self.settings_model.currentData() or "")
        row = self._settings_model_rows.get(model_id)
        if row is None:
            self.settings_fit.setText("Keep the configured model; see its effective value below.")
            return
        needed = row.get("min_vram_gb")
        if not needed:
            fit = "No minimum VRAM estimate is listed."
        elif self._settings_free_vram_gb <= 0:
            fit = f"Estimated minimum: {float(needed):.1f} GiB; GPU memory is unavailable."
        elif model_fits(float(needed), self._settings_free_vram_gb):
            fit = f"Fits: {float(needed):.1f} GiB minimum, {self._settings_free_vram_gb:.1f} GiB free."
        else:
            fit = f"Tight: {float(needed):.1f} GiB minimum, {self._settings_free_vram_gb:.1f} GiB free."
        if not row.get("implemented") or not row.get("usable"):
            fit += " Model backend or weights may not be ready."
        self.settings_fit.setText(fit)

    def _apply_settings_profile(self) -> None:
        self._profile = str(self.settings_profile.currentData() or "")
        self._refresh_workspace_pages({"settings"})
        self._say(f"Next-run profile: {self._profile or 'configured defaults'}")

    def _apply_compute_overrides(self) -> None:
        name = self._require_project()
        if name is None:
            return
        model_id = str(self.settings_model.currentData() or "")
        device = str(self.settings_device.currentData() or "")
        if not model_id and not device:
            self._say("choose a model or device to save a project override")
            return
        values: dict[str, str] = {}
        if model_id:
            values["model.model_id"] = json.dumps(model_id)
        if device:
            values["model.device"] = json.dumps(device)
        try:
            project_config_set_many(name, values)
        except (LectureTronError, OSError, ValueError) as exc:
            self._error(str(exc))
            return
        self.workspace_state.apply_event(
            WorkspaceEvent("settings.project_override_set", name, {"setting": "model"})
        )
        self._say("Saved project model/device override")
        self._refresh_workspace_pages({"settings", "overview"})

    def _select_setting_item(
        self, current: QTreeWidgetItem | None, _previous: QTreeWidgetItem | None
    ) -> None:
        key = current.toolTip(0) if current is not None else ""
        if not key:
            self.setting_key_label.setText("Select a setting to edit a project override")
            self.setting_value.clear()
            self.apply_project_override_button.setEnabled(False)
            self.reset_project_override_button.setEnabled(False)
            return
        value = _setting_at(self._settings_effective, key)
        self.setting_key_label.setText(key)
        self.setting_value.setText(json.dumps(value, ensure_ascii=False))
        self.apply_project_override_button.setEnabled(self.selected_project is not None)
        self.reset_project_override_button.setEnabled(_has_setting(self._settings_overrides, key))

    def _set_project_override(self) -> None:
        name = self._require_project()
        item = self.settings_tree.currentItem()
        key = item.toolTip(0) if item is not None else ""
        if name is None or not key:
            return
        try:
            project_config_set(name, key, self.setting_value.text())
        except (LectureTronError, OSError, ValueError) as exc:
            self._error(str(exc))
            return
        self.workspace_state.apply_event(
            WorkspaceEvent("settings.project_override_set", name, {"setting": key})
        )
        self._say(f"Saved project override for {key}")
        self._refresh_workspace_pages({"settings"})

    def _reset_project_override(self) -> None:
        name = self._require_project()
        item = self.settings_tree.currentItem()
        key = item.toolTip(0) if item is not None else ""
        if name is None or not key:
            return
        try:
            _path, removed = project_config_reset(name, key)
        except (LectureTronError, OSError, ValueError) as exc:
            self._error(str(exc))
            return
        if not removed:
            self._say(f"No project override is set for {key}")
            return
        self.workspace_state.apply_event(
            WorkspaceEvent("settings.project_override_reset", name, {"setting": key})
        )
        self._say(f"Reset project override for {key}")
        self._refresh_workspace_pages({"settings"})

    def _open_export_folder(self) -> None:
        name = self._require_project()
        if name is None:
            return
        try:
            open_export_folder(name)
        except (LectureTronError, OSError) as exc:
            self._error(str(exc))

    def _run_overview_action(self) -> None:
        if self._overview_action_callback is not None:
            self._overview_action_callback()

    def _reveal_export_row(self, row: int, _column: int) -> None:
        item = self.exports_table.item(row, 3)
        if item is None or not item.text():
            return
        self._set_inspector_record("Export", item.data(Qt.ItemDataRole.UserRole))
        path = item.text().split("; ", 1)[0]
        try:
            reveal_export(path)
        except (LectureTronError, OSError) as exc:
            self._error(str(exc))

    def _inspect_export_row(self, row: int, _column: int) -> None:
        item = self.exports_table.item(row, 3)
        if item is not None:
            self._set_inspector_record("Export", item.data(Qt.ItemDataRole.UserRole))

    def _inspect_transcript_row(self, index: Any) -> None:
        segment = self.transcript.model.segment_at(index.row())
        if segment is not None:
            self._set_inspector_record(
                "Transcript segment",
                {
                    "time": f"{segment.start:.2f}–{segment.end:.2f}s",
                    "speaker": segment.speaker or "unknown",
                    "confidence": segment.confidence,
                    "text": segment.text,
                },
            )

    def _inspect_run_row(self, row: int, _column: int) -> None:
        if self.selected_project is None:
            return
        item = self.runs_table.item(row, 0)
        if item is None:
            return
        run_id = item.text()
        try:
            details = next(
                (run for run in run_history(self.selected_project) if str(run.id) == run_id), None
            )
        except LectureTronError as exc:
            self._error(str(exc))
            return
        if details is not None:
            self._set_inspector_record("Run", details.as_dict())

    def _show_run_diagnostics(self) -> None:
        if self.selected_project is None:
            return
        row = self.runs_table.currentRow()
        item = self.runs_table.item(row, 0) if row >= 0 else None
        if item is None:
            self._say("select a run to inspect its chunk diagnostics")
            return
        run_id = item.text()
        try:
            run = next(
                (entry for entry in run_history(self.selected_project) if str(entry.id) == run_id),
                None,
            )
            if run is None:
                self._say("that run is no longer available")
                return
            chunks = chunk_diagnostics(self.selected_project, run.id)
        except (LectureTronError, OSError, ValueError) as exc:
            self._error(str(exc))
            return
        if not chunks:
            detail = (
                f"Run {run.id}: {run.chunks_done} completed, {run.chunks_failed} failed.\n"
                "No per-chunk checkpoint records are available for this run."
            )
            if run.notes:
                detail += f"\n\nRun notes: {run.notes}"
            self._info("Chunk diagnostics", detail)
            return
        rows = [
            [
                str(chunk["state"]),
                str(chunk["chunk_id"]),
                f"{chunk['start']:.2f}–{chunk['end']:.2f}s",
                str(chunk["segments"]),
                str(chunk["words"]),
                f"{chunk['elapsed_s']:.2f}s",
                f"{chunk['realtime_factor']:.2f}x" if chunk["realtime_factor"] is not None else "—",
                str(chunk["attempts"]),
                "yes" if chunk["cached"] else "no",
                str(chunk["device"] or "—"),
                str(chunk["error"] or "—"),
            ]
            for chunk in chunks
        ]
        TableDialog(
            f"Chunk diagnostics · run {run.id}",
            [
                (
                    f"{run.chunks_done} completed · {run.chunks_failed} failed",
                    [
                        "State",
                        "Chunk",
                        "Time",
                        "Segments",
                        "Words",
                        "Elapsed",
                        "RTF",
                        "Attempts",
                        "Cached",
                        "Device",
                        "Error",
                    ],
                    rows,
                )
            ],
            self,
        ).exec()

    def _filter_run_rows(self, _index: int = -1) -> None:
        if not hasattr(self, "run_filter"):
            return
        state = str(self.run_filter.currentData() or "all")
        for row in range(self.runs_table.rowCount()):
            item = self.runs_table.item(row, 1)
            self.runs_table.setRowHidden(
                row, state != "all" and item is not None and item.text() != state
            )

    def _copy_export_path(self) -> None:
        row = self.exports_table.currentRow()
        item = self.exports_table.item(row, 3) if row >= 0 else None
        if item is None or not item.text():
            self._say("select an export first")
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(item.text())
        self._say("export path copied")

    def _reexport_selected(self) -> None:
        row = self.exports_table.currentRow()
        item = self.exports_table.item(row, 0) if row >= 0 else None
        record = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not isinstance(record, dict):
            self.export_transcript()
            return
        self._show_page("Exports")
        self._refresh_workspace_pages({"exports"})
        self.export_composer.set_from_record(record)

    # -- projects ----------------------------------------------------------
    def refresh_projects(self) -> None:
        try:
            self.project_rows = list_projects()
        except LectureTronError as exc:
            self.project_rows = []
            self._render_projects_table()
            self._error(str(exc))
            return

        self._render_projects_table()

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
        has_projects = bool(self.project_rows)
        self.projects.setVisible(has_projects)
        self.projects_empty.setVisible(not has_projects)

        index = self.projects.currentRow()
        if 0 <= index < len(self.project_rows):
            # Signals are blocked above, so the pane is loaded here whatever
            # the row the window opened on.
            self.selected_project = self.project_rows[index].name
            self.project_import.set_existing_project_available(True)
            self.load_project_views()
        else:
            self.selected_project = None
            self.project_import.set_existing_project_available(False)
            self.workspace_header.setText("Projects")
            self._refresh_workspace_pages()
        self._say(f"{len(self.project_rows)} project(s)")

    def _render_projects_table(self) -> None:
        self.projects_table.setRowCount(len(self.project_rows))
        for row_index, project in enumerate(self.project_rows):
            values = (
                project.title,
                project.language,
                state_label(project.state),
                project.total_hms,
                str(project.source_count),
                project.updated_at,
            )
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                cell.setData(Qt.ItemDataRole.UserRole, project.name)
                cell.setToolTip(project.path)
                self.projects_table.setItem(row_index, column, cell)
            if project.name == self.selected_project:
                self.projects_table.selectRow(row_index)
        self.projects_table.resizeColumnsToContents()

    def _on_project_table_selected(self, row: int, _column: int) -> None:
        if 0 <= row < len(self.project_rows):
            self.projects.setCurrentRow(row)
            self._on_project_selected(row)

    def _on_project_selected(self, row: int) -> None:
        if not (0 <= row < len(self.project_rows)):
            return
        name = self.project_rows[row].name
        if name == self.selected_project and self._loaded_project == name:
            return
        if self.revision_editor.has_unsaved_changes:
            answer = QMessageBox.question(
                self,
                "Unsaved transcript edit",
                "Save this segment before switching projects?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                previous = next(
                    (
                        i
                        for i, item in enumerate(self.project_rows)
                        if item.name == self._loaded_project
                    ),
                    -1,
                )
                self.projects.blockSignals(True)
                self.projects.setCurrentRow(previous)
                self.projects.blockSignals(False)
                return
            if answer == QMessageBox.StandardButton.Save:
                self.revision_editor.save()
                if self.revision_editor.has_unsaved_changes:
                    previous = next(
                        (
                            i
                            for i, item in enumerate(self.project_rows)
                            if item.name == self._loaded_project
                        ),
                        -1,
                    )
                    self.projects.blockSignals(True)
                    self.projects.setCurrentRow(previous)
                    self.projects.blockSignals(False)
                    return
            elif answer == QMessageBox.StandardButton.Discard:
                self.revision_editor.discard_changes()
        self.selected_project = name
        self.project_import.set_existing_project_available(True)
        self._loaded_project = name
        self.workspace_state.apply_event(WorkspaceEvent("project.selected", name))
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
        self._apply_transcript_layout_direction(project.language)
        self.workspace_state.update(project=name)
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
        self._load_revision_choices()
        self._refresh_workspace_pages()

    def _apply_transcript_layout_direction(self, language: str) -> None:
        """Set page direction from the project language; keep workspace chrome LTR."""
        rtl = language.split("-", 1)[0].casefold() in {
            "ar",
            "fa",
            "he",
            "ps",
            "sd",
            "ur",
            "yi",
        }
        direction = Qt.LayoutDirection.RightToLeft if rtl else Qt.LayoutDirection.LeftToRight
        self.transcript_pane.setLayoutDirection(direction)
        self.revision_editor.setLayoutDirection(direction)
        self.transcript.setLayoutDirection(direction)

    def _load_revision_choices(self) -> None:
        name = self.selected_project
        if name is None:
            return
        try:
            revisions = list_revisions(name)
        except LectureTronError as exc:
            self._error(str(exc))
            return
        try:
            engine = load_revision(name, "engine")
            self._engine_segment_ranges = [
                (segment.start, segment.end) for segment in engine.segments
            ]
        except LectureTronError:
            self._engine_segment_ranges = []
        self.revision_choice.blockSignals(True)
        self.revision_choice.clear()
        self.compare_revision_choice.blockSignals(True)
        self.compare_revision_choice.clear()
        self.compare_revision_choice.addItem("Compare from: engine output", "engine")
        for revision in revisions:
            self.revision_choice.addItem(revision.name, revision.id)
            self.compare_revision_choice.addItem(revision.name, revision.id)
        if revisions:
            self.revision_choice.setCurrentIndex(self.revision_choice.count() - 1)
        else:
            self.revision_choice.addItem("No saved revisions", "")
        self.revision_choice.blockSignals(False)
        self.compare_revision_choice.blockSignals(False)
        self.compare_revision_button.setEnabled(bool(revisions))
        if revisions:
            self.revision_editor.load(name, revisions[-1].id)
        else:
            self.revision_editor.clear()
            self.audio.set_ab_ranges(None, None)

    def _revision_selection_changed(self, record: dict[str, Any]) -> None:
        """Keep the inspector and A/B audio context on the selected revision row."""
        self._set_inspector_record("Transcript segment", record)
        segment_id = record.get("id")
        segment = self.revision_editor.model.segment_by_id(
            str(segment_id) if segment_id is not None else None
        )
        if segment is None:
            self.audio.set_ab_ranges(None, None)
            return
        source_ranges = [
            (start, end)
            for start, end in self._engine_segment_ranges
            if end > segment.start and start < segment.end
        ]
        engine_range = (
            (min(start for start, _end in source_ranges), max(end for _start, end in source_ranges))
            if source_ranges
            else None
        )
        self.audio.set_ab_ranges(engine_range, (segment.start, segment.end))

    def _compare_revisions(self) -> None:
        name = self._require_project()
        left_id = self.compare_revision_choice.currentData()
        right_id = self.revision_choice.currentData()
        if name is None or not left_id or not right_id:
            return
        if str(left_id) == str(right_id):
            self._say("choose two different revisions to compare")
            return
        try:
            changes = diff_revisions(name, str(left_id), str(right_id))
        except (LectureTronError, OSError, ValueError) as exc:
            self._error(str(exc))
            return
        rows: list[list[str]] = []
        for change in changes:
            before = change.get("before")
            after = change.get("after")
            segment = after or before
            if segment is None:
                continue
            if before is None:
                state = "Added"
            elif after is None:
                state = "Deleted"
            else:
                state = "Changed"
            start = getattr(segment, "start", 0.0)
            end = getattr(segment, "end", start)
            rows.append(
                [
                    state,
                    str(change.get("segment_id") or "—"),
                    f"{start:.2f}–{end:.2f}s",
                    getattr(before, "text", "") if before is not None else "",
                    getattr(after, "text", "") if after is not None else "",
                ]
            )
        if not rows:
            self._info("Revision comparison", "These revisions contain no segment changes.")
            return
        left_label = self.compare_revision_choice.currentText()
        right_label = self.revision_choice.currentText()
        TableDialog(
            f"Compare {left_label} → {right_label}",
            [("Changed segments", ["Change", "Segment", "Time", "Before", "After"], rows)],
            self,
        ).exec()

    def _open_selected_revision(self, _index: int) -> None:
        name = self.selected_project
        revision_id = self.revision_choice.currentData()
        if name is None or not revision_id:
            return
        try:
            if not self.revision_editor.load(name, str(revision_id)):
                current = self.revision_choice.findData(self.revision_editor.revision_id)
                self.revision_choice.blockSignals(True)
                self.revision_choice.setCurrentIndex(current)
                self.revision_choice.blockSignals(False)
        except LectureTronError as exc:
            self._error(str(exc))

    def _create_revision(self) -> None:
        name = self._require_project()
        if name is None:
            return
        revision_name, accepted = QInputDialog.getText(
            self, "Create transcript revision", "Revision name:"
        )
        if not accepted:
            return
        try:
            snapshot = create_revision(name, revision_name or "Working revision")
        except LectureTronError as exc:
            self._error(str(exc))
            return
        self.workspace_state.apply_event(
            WorkspaceEvent("transcript.revision_created", name, {"revision_id": snapshot.record.id})
        )
        self._load_revision_choices()
        self._refresh_workspace_pages({"overview"})
        index = self.revision_choice.findData(snapshot.record.id)
        if index >= 0:
            self.revision_choice.setCurrentIndex(index)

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
        self.overview_chunk_grid.clear_plan()
        self.workspace_alert.show_message(f"Chunk plan unavailable: {message}", "error")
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
        self.workspace_nav.set_page("Runs")
        self.tabs.setCurrentWidget(self.status_view)
        self._say(f"info and status for {name}")

    def show_chunk_plan(self) -> None:
        if self._require_project() is None:
            return
        self.workspace_nav.set_page("Runs")
        self.tabs.setCurrentWidget(self.plan_pane)

    def new_project(self) -> None:
        self._show_page("Projects")
        if self.workspace_alert.severity != "busy":
            self.workspace_alert.clear()
        self.project_import.set_mode("create")
        self.project_import.name.setFocus(Qt.FocusReason.OtherFocusReason)

    def add_sources(self) -> None:
        if self._require_project() is None:
            return
        self._show_page("Projects")
        if self.workspace_alert.severity != "busy":
            self.workspace_alert.clear()
        self.project_import.set_mode("add")
        self.project_import.sources.setFocus(Qt.FocusReason.OtherFocusReason)

    def _submit_project_import(self, values: dict[str, Any]) -> None:
        try:
            sources = path_list(values["sources_text"])
        except (TypeError, ValueError) as exc:
            self.workspace_alert.show_message(f"Audio paths are invalid: {exc}", "error")
            return
        if not sources:
            self.workspace_alert.show_message("Choose or paste at least one audio file.", "error")
            self.project_import.sources.setFocus(Qt.FocusReason.OtherFocusReason)
            return
        if values["mode"] == "create":
            if not values["name"]:
                self.workspace_alert.show_message("Enter a name for the new project.", "error")
                self.project_import.name.setFocus(Qt.FocusReason.OtherFocusReason)
                return

            def target() -> Any:
                return create_project(
                    values["name"],
                    sources,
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
                self.project_import.clear_sources()
                self.workspace_alert.show_message("\n".join(lines), "success")
                self._say(
                    f"created project {result.name}" if not result.dry_run else "preview complete"
                )

            self._start(target, on_success=done)
            return

        name = self._require_project()
        if name is None:
            return

        def add_done(result: Any) -> None:
            lines = [f"+ {file} ({format_hms(info.duration)})" for file, info in result.files]
            lines.append(f"project now holds {result.total_hms}")
            self._refresh_after_change()
            self.project_import.clear_sources()
            self.workspace_alert.show_message("\n".join(lines), "success")
            self._say(f"added {len(result.files)} audio file(s) to {name}")

        self._start(
            lambda: add_sources(name, sources, move=values["move"]),
            on_success=add_done,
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
        self._prepare_run_options()
        self._pending_run_range = None
        self.workspace_nav.set_page("Runs")
        self.start_run_button.setFocus(Qt.FocusReason.OtherFocusReason)

    def _prepare_run_options(self) -> None:
        if not self._run_options_catalog_loaded:
            self.run_options.set_catalog(**self._catalog())
            self._run_options_catalog_loaded = True
        if self._profile and self.run_options.selected_profile() is None:
            self.run_options.select_profile(self._profile)

    def _start_configured_run(self) -> None:
        name = self._require_project()
        if name is None:
            return
        self._prepare_run_options()
        values = self.run_options.options()
        # The profile the run uses becomes the profile the plan view shows,
        # so the plan on screen keeps describing the run.
        self._profile = values.get("profile") or ""
        requested_range = getattr(self, "_pending_run_range", None)
        self._pending_run_range = None
        self._launch_run(values, resume=False, requested_range=requested_range)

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

    def resume_workflow(self) -> None:
        """Resume a paused live run, or retry saved work after interruption."""
        if self._busy() and self._run_control is not None and self._run_control.pause_requested:
            self.resume_run()
            return
        self.resume_project()

    def _launch_run(
        self,
        values: dict[str, Any],
        *,
        resume: bool,
        requested_range: tuple[float, float] | None = None,
    ) -> None:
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
        self._run_terminal_state = None
        self.progress.begin(0, 0.0)
        self.progress.setVisible(True)
        self.progress.set_phase("Preparing audio")
        self.cancel_action.setEnabled(True)

        def target() -> RunOutcome:
            if resume:
                return retry_failed_chunks(
                    name,
                    options=options,
                    run=run,
                    reporter=reporter,
                    control=control,
                    log_to_console=False,
                )
            if requested_range is not None:
                return rerun_range(
                    name,
                    requested_range[0],
                    requested_range[1],
                    options=options,
                    run=run,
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
        self._start(
            on_success=self._run_finished,
            on_failure=self._run_failed,
            reporter=reporter,
            task=task,
        )

    def _run_finished(self, outcome: RunOutcome) -> None:
        run_state = (
            "cancelled"
            if outcome.cancelled
            else outcome.summary.state.value
            if outcome.summary is not None
            else "planned"
            if outcome.plan_only
            else "finished"
        )
        self.workspace_state.apply_event(
            WorkspaceEvent(
                "run.finished",
                self.selected_project,
                {"run_state": run_state},
            )
        )
        self._run_terminal_state = run_state
        self.progress.finish(run_state)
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

    def _run_failed(self, message: str) -> None:
        self._run_terminal_state = "failed"
        self.progress.finish("failed", message)
        self._error(message)

    def cancel_run(self) -> None:
        control = self._run_control
        if control is None or not self._busy():
            self._say("no run in progress")
            return
        control.request_cancel()
        self.progress.pause.setEnabled(False)
        self.progress.resume.setEnabled(False)
        self.progress.set_phase("Cancelling · the current chunk will finish first")
        self._say("cancelling: the chunk in flight finishes first")

    def pause_run(self) -> None:
        control = self._run_control
        if control is None or not self._busy():
            self._say("no run in progress")
            return
        if control.pause_requested or control.paused:
            self._say("the run is already pausing or paused")
            return
        control.request_pause()
        self.progress.set_pause_pending()

    def resume_run(self) -> None:
        control = self._run_control
        if control is None or not self._busy() or not control.pause_requested:
            self._say("the run is not paused")
            return
        control.request_resume()
        self.progress.set_running("Resuming from saved checkpoint")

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

    def _range_selected(self, start: float, end: float) -> None:
        self._selected_range = (start, end)
        self.range_status.setText(f"Selected {format_hms(start)} to {format_hms(end)}")
        self.review_range_button.setEnabled(True)
        self.rerun_range_button.setEnabled(True)
        self._set_inspector_record(
            "Audio range", {"start": format_hms(start), "end": format_hms(end)}
        )

    def _clear_selected_range(self) -> None:
        self._selected_range = None
        self.range_status.setText("Drag across the waveform to select a range")
        self.review_range_button.setEnabled(False)
        self.rerun_range_button.setEnabled(False)

    def _review_selected_range(self) -> None:
        if self._selected_range is None:
            return
        self.workspace_nav.set_page("Transcript")
        self.render_transcript(start=self._selected_range[0], end=self._selected_range[1])

    def _rerun_selected_range(self) -> None:
        if self._selected_range is None:
            return
        name = self._require_project()
        if name is None:
            return
        self._prepare_run_options()
        self._pending_run_range = self._selected_range
        self.workspace_nav.set_page("Runs")
        start, end = self._selected_range
        self.status.showMessage(
            f"Range queued: {format_hms(start)} to {format_hms(end)} · review settings, then start run",
            8000,
        )
        self.start_run_button.setFocus(Qt.FocusReason.OtherFocusReason)

    def _follow_audio(self, seconds: float) -> None:
        """Move the transcript to the line that is being heard."""
        self.transcript.set_current_time(seconds)

    def _load_audio(self, project: Any) -> None:
        """Point the player at the prepared audio of the project.

        The prepared file is the 16 kHz mono wav the pipeline works on, so
        it is the one that matches the timings in the transcript.
        """
        self._clear_selected_range()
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
        chunk = self.plan_grid._chunks[index]
        self._play_from(chunk.core.start)
        self._set_inspector_record(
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
            self.overview_chunk_grid.clear_plan()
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
        self.overview_chunk_grid.set_plan(plan, duration)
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
        if self._require_project() is None:
            return
        self._show_page("Exports")
        if self._selected_range is not None:
            self.export_composer.set_range(*self._selected_range)
        self._refresh_workspace_pages({"exports"})

    def _export_settings(self, caption_settings: dict[str, Any] | None = None) -> Any:
        settings = settings_for(
            RequestOptions(profile=self._profile or None),
            project_dir=self._project.root if self._project is not None else None,
            log_to_console=False,
        )
        if caption_settings:
            export = settings.export.model_copy(update=caption_settings)
            return settings.model_copy(update={"export": export})
        return settings

    def _preview_export(self, values: dict[str, Any]) -> None:
        name = self._require_project()
        if name is None:
            self.export_composer.operation_failed()
            return
        if self._busy():
            self._say("a task is already running")
            self.export_composer.operation_failed()
            return
        settings = self._export_settings(values.get("caption_settings"))
        export_values = {key: value for key, value in values.items() if key != "caption_settings"}

        def preview() -> ExportResult:
            return export_transcript(
                name,
                settings=settings,
                **cast(Any, export_values | {"dry_run": True}),
            )

        self._start(
            preview,
            on_success=partial(self._export_preview_ready, name, settings, values),
            on_failure=self._export_failed,
        )

    def _export_preview_ready(
        self,
        name: str,
        settings: Any,
        values: dict[str, Any],
        preview: ExportResult,
    ) -> None:
        """Render resolved export metadata before enabling the write action."""
        output = values["out"] or (
            self._project.exports_dir if self._project else "project exports"
        )
        self._export_preview_context = (name, settings, values.copy())
        self.export_composer.preview_ready(preview, Path(output))

    def _write_export(self, values: dict[str, Any]) -> None:
        context = self._export_preview_context
        if context is None or context[0] != self.selected_project or context[2] != values:
            self.export_composer.operation_failed()
            return
        if self._busy():
            self._say("a task is already running")
            self.export_composer.operation_failed()
            return
        name, settings, _previewed_values = context
        export_values = {key: value for key, value in values.items() if key != "caption_settings"}

        def write_export() -> ExportResult:
            return export_transcript(name, settings=settings, **export_values)

        self._start(
            write_export,
            on_success=self._export_finished,
            on_failure=self._export_failed,
        )

    def _export_failed(self, message: str) -> None:
        self._error(message)
        self.export_composer.operation_failed()

    def _export_finished(self, result: ExportResult) -> None:
        if result.dry_run:
            return
        self._export_preview_context = None
        self.workspace_state.apply_event(
            WorkspaceEvent("export.created", self.selected_project, {"paths": result.paths})
        )
        for path in result.paths:
            self._log(f"exported -> {path}")
        self.render_status()
        self._refresh_workspace_pages({"overview", "exports"})
        self.export_composer.write_finished(result.paths)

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
        self.workspace_nav.set_page("Settings")
        self.diagnostics_status.setText("Checking dependencies and model hardware fit…")
        self._start(
            lambda: doctor_report(RequestOptions(), log_to_console=False),
            on_success=self._show_doctor_report,
        )

    def _show_doctor_report(self, report: Any) -> None:
        """Render dependency and model fit results in the Settings workspace."""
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
        self._fill_diagnostics_table(self.diagnostics_checks_table, checks)
        self._fill_diagnostics_table(self.diagnostics_models_table, models)
        self.diagnostics_status.setText(
            f"Diagnostics complete · {len(checks)} checks · {free:.1f} GiB VRAM available"
        )

    @staticmethod
    def _fill_diagnostics_table(table: QTableWidget, rows: list[list[str]]) -> None:
        table.setSortingEnabled(False)
        table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            for column_index, value in enumerate(row):
                table.setItem(row_index, column_index, QTableWidgetItem(value))
        table.setSortingEnabled(True)
        table.resizeColumnsToContents()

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


def _history_table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    vertical_header = table.verticalHeader()
    if vertical_header is not None:
        vertical_header.setVisible(False)
    return table


def _setting_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _setting_at(values: dict[str, Any], key: str) -> Any:
    value: Any = values
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _has_setting(values: dict[str, Any], key: str) -> bool:
    value: Any = values
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return False
        value = value[part]
    return True
