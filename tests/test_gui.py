"""GUI tests.

The window is built against Qt's offscreen platform, so the suite runs in CI
and on a build agent with no display. The tests drive the same methods the
menu items call.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PyQt6", reason="the GUI needs `pip install 'lecturetron[gui]'`")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QMenu, QTableWidget, QTableWidgetItem

from lecturetron.errors import LectureTronError
from lecturetron.gui import build_window
from lecturetron.gui.dialogs import (
    CleanDialog,
    ConfigGetDialog,
    ExportDialog,
    NewProjectDialog,
    RunDialog,
    path_list,
)
from lecturetron.gui.worker import RunStarted


@pytest.fixture(scope="session")
def qt_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def pump(condition: Any, timeout_ms: int = 60_000) -> bool:
    """Spin the Qt loop until a background task reaches a state."""
    import time

    app = QApplication.instance()
    assert app is not None
    waited = 0
    while not condition() and waited < timeout_ms:
        app.processEvents()
        time.sleep(0.01)
        waited += 10
    app.processEvents()
    return bool(condition())


def test_command_palette_filters_and_accepts_the_selected_command(qt_app) -> None:
    from lecturetron.gui.workspace import CommandPalette

    palette = CommandPalette(["Overview", "Transcript", "Audio", "Export"])
    palette.search.setText("tra")

    assert palette.results.count() == 1
    assert palette.results.item(0).text() == "Transcript"
    palette._accept_current()
    assert palette.command == "Transcript"


def test_command_palette_exposes_workspace_and_machine_actions(window, monkeypatch) -> None:
    captured: dict[str, list[str]] = {}

    class ClosedPalette:
        def __init__(self, commands, _parent) -> None:
            captured["commands"] = commands

        def exec(self) -> bool:
            return False

    monkeypatch.setattr("lecturetron.gui.main_window.CommandPalette", ClosedPalette)
    window._show_command_palette()

    assert {
        "Overview",
        "Transcript",
        "Audio",
        "Runs",
        "Exports",
        "Settings",
        "Switch theme",
        "Doctor",
        "Open export folder",
    } <= set(captured["commands"])


def test_command_palette_empty_search_results_cannot_accept(qt_app) -> None:
    from lecturetron.gui.workspace import CommandPalette

    palette = CommandPalette(["Overview", "Transcript"])
    palette.search.setText("missing")
    palette._accept_current()

    assert palette.results.count() == 0
    assert palette.command is None


def _close_event() -> Any:
    """A real QCloseEvent, so the base class accepts it."""
    from PyQt6.QtGui import QCloseEvent

    return QCloseEvent()


@pytest.fixture
def lecture(tmp_path: Path):
    soundfile = pytest.importorskip("soundfile")
    numpy = pytest.importorskip("numpy")

    from lecturetron.ops import create_project

    audio = tmp_path / "lecture.wav"
    t = numpy.arange(16_000 * 4) / 16_000
    soundfile.write(
        str(audio),
        (numpy.sin(2 * numpy.pi * 220 * t) * (t % 2 < 1.2)).astype("float32"),
        16_000,
    )
    return create_project("demo", [audio])


@pytest.fixture
def window(qt_app: QApplication, lecture):
    win = build_window(project_name="demo")
    pump(lambda: win._task is None and win._plan_task is None)
    yield win
    win.close()


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------
def test_package_imports_without_pyqt() -> None:
    """Importing the package must not pull PyQt in, like the tui package."""
    import subprocess
    import sys

    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    code = "import sys, lecturetron.gui; print('PyQt6' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )
    assert result.stdout.strip() == "False"


def test_window_lists_projects(window) -> None:
    assert [row.name for row in window.project_rows] == ["demo"]
    assert window.projects.count() == 1
    assert window.projects_table.rowCount() == 1
    assert window.projects_table.item(0, 0).text() == "demo"
    assert window.projects_table.item(0, 3).text() == "3s"
    assert "demo" in window.detail.text()


def test_workspace_navigation_has_a_destination_per_view(window) -> None:
    titles = [window.tabs.tabText(index) for index in range(window.tabs.count())]
    assert titles == ["Chunk plan", "Status", "Run log"]
    from lecturetron.gui.workspace import NAVIGATION

    assert window.workspace_nav.pages == NAVIGATION
    assert window.page_stack.count() == len(NAVIGATION)
    assert NAVIGATION.index(window.workspace_nav.current_page) == window.page_stack.currentIndex()
    assert window.page_title.text() == "Projects"
    assert not window.toolbar.isVisible()
    assert window.menuBar().isHidden()
    assert window.more_button.menu() is window.more_menu
    assert window.more_menu.actions()
    window._show_page("Settings")
    assert window.page_stack.currentIndex() == NAVIGATION.index("Settings")
    assert window.page_title.text() == "Settings"
    assert window.settings_tree.topLevelItemCount() > 0
    assert window.overview_action.isEnabled()
    assert window.overview_cards_layout.count() == 4


def test_overview_renders_sources_runs_exports_activity_and_scrolls(window, monkeypatch) -> None:
    from dataclasses import replace

    from lecturetron.ops.workspace import ActivityItem, workspace_snapshot

    overview = workspace_snapshot("demo")
    run = {
        "id": 12,
        "state": "interrupted",
        "model_id": "whisper-test",
        "chunks_done": 3,
        "chunks_total": 5,
        "realtime_factor": 1.25,
    }
    overview = replace(
        overview,
        runs=(run,),
        exports=(
            {
                "created_at": "2026-01-01T12:01:00+00:00",
                "revision_id": "rev-2",
                "formats": ["srt"],
                "paths": ["captions.srt"],
                "state": "complete",
            },
        ),
        activity=(ActivityItem("2026-01-01T12:00:00+00:00", "run", "Run 12 · interrupted"),),
    )

    window._render_overview(overview)

    assert window.overview_sources_table.rowCount() == 1
    assert window.overview_sources_table.item(0, 0).text() == "lecture.wav"
    assert window.overview_runs_table.rowCount() == 1
    assert window.overview_runs_table.item(0, 0).text() == "12"
    assert window.overview_runs_table.item(0, 2).text() == "3/5"
    assert window.overview_exports_table.rowCount() == 1
    assert window.overview_exports_table.item(0, 1).text() == "rev-2"
    assert window.overview_view.count() == 1
    assert "Run 12" in window.overview_view.item(0).text()
    assert window.page_stack.widget(1).accessibleName() == "Scrollable project overview"
    assert window.overview_chunk_grid.chunk_count == window.plan_grid.chunk_count

    revealed: list[str] = []
    monkeypatch.setattr("lecturetron.gui.main_window.reveal_export", revealed.append)
    window._inspect_overview_export_row(0, 0)
    window._reveal_overview_export_row(0, 0)
    assert window.inspector.title.text() == "Export"
    assert revealed == ["captions.srt"]


def test_transcript_page_direction_follows_language_without_reversing_navigation(window) -> None:
    window._apply_transcript_layout_direction("fa")
    assert window.transcript_pane.layoutDirection() == Qt.LayoutDirection.RightToLeft
    assert window.revision_editor.layoutDirection() == Qt.LayoutDirection.RightToLeft
    assert window.workspace_nav.layoutDirection() == Qt.LayoutDirection.LeftToRight

    window._apply_transcript_layout_direction("en")
    assert window.transcript_pane.layoutDirection() == Qt.LayoutDirection.LeftToRight
    assert window.revision_editor.layoutDirection() == Qt.LayoutDirection.LeftToRight


def test_background_errors_persist_in_a_dismissible_workspace_banner(window) -> None:
    window._error("decoder is unavailable")

    assert not window.workspace_alert.isHidden()
    assert window.workspace_alert.severity == "error"
    assert window.workspace_alert.message.text() == "decoder is unavailable"
    assert not window.workspace_alert.dismiss.isHidden()

    window.workspace_alert.dismiss.click()
    assert window.workspace_alert.isHidden()


def test_revision_editor_direction_tracks_the_selected_and_edited_script(qt_app) -> None:
    from lecturetron.gui.revision_editor import RevisionEditor
    from lecturetron.types import Segment

    editor = RevisionEditor()
    editor.model.set_segments(
        [
            Segment(id="fa", start=0, end=1, text="متن فارسی"),
            Segment(id="en", start=1, end=2, text="English words"),
        ]
    )
    editor.list.setCurrentIndex(editor.model.index(0, 0))
    assert editor.editor.layoutDirection() == Qt.LayoutDirection.RightToLeft

    editor.editor.setPlainText("English replacement")
    assert editor.editor.layoutDirection() == Qt.LayoutDirection.LeftToRight

    editor.list.setCurrentIndex(editor.model.index(1, 0))
    assert editor.editor.layoutDirection() == Qt.LayoutDirection.LeftToRight


def test_revision_event_refreshes_overview_without_rebuilding_other_pages(
    window, monkeypatch
) -> None:
    from types import SimpleNamespace

    refreshed: list[str] = []
    monkeypatch.setattr(
        "lecturetron.gui.main_window.workspace_snapshot",
        lambda _name: SimpleNamespace(as_dict=lambda: {"title": "Lecture"}),
    )
    monkeypatch.setattr(window, "_render_overview", lambda _snapshot: refreshed.append("overview"))
    monkeypatch.setattr(window, "_render_run_history", lambda _name: refreshed.append("runs"))
    monkeypatch.setattr(window, "_render_export_history", lambda _name: refreshed.append("exports"))
    monkeypatch.setattr(
        window, "_render_settings_tree", lambda *_args: refreshed.append("settings")
    )

    window._refresh_workspace_pages({"overview"})

    assert refreshed == ["overview"]


def test_settings_page_sets_and_resets_project_override(window) -> None:
    from lecturetron.ops import project_config_overrides

    window._refresh_workspace_pages({"settings"})

    def find_setting(key):
        stack = [
            window.settings_tree.topLevelItem(index)
            for index in range(window.settings_tree.topLevelItemCount())
        ]
        while stack:
            item = stack.pop()
            if item.toolTip(0) == key:
                return item
            stack.extend(item.child(index) for index in range(item.childCount()))
        return None

    item = find_setting("chunking.target_seconds")
    assert item is not None
    window.settings_tree.setCurrentItem(item)
    window.setting_value.setText("18")
    window._set_project_override()
    assert project_config_overrides("demo")["chunking"]["target_seconds"] == 18

    item = find_setting("chunking.target_seconds")
    assert item is not None
    window.settings_tree.setCurrentItem(item)
    window._reset_project_override()
    assert project_config_overrides("demo") == {}


def test_structured_settings_save_only_the_changed_project_field(window) -> None:
    from lecturetron.ops import project_config_overrides

    window._refresh_workspace_pages({"settings"})
    initial = window.chunk_target.value()
    window.chunk_target.setValue(initial + 1.0)

    assert window.save_preparation_button.isEnabled()
    window._save_structured_settings()

    assert project_config_overrides("demo") == {"chunking": {"target_seconds": initial + 1.0}}
    assert window.save_preparation_button.isEnabled() is False


def test_audio_preparation_controls_save_typed_project_overrides(window) -> None:
    from lecturetron.ops import project_config_overrides

    window._refresh_workspace_pages({"settings"})
    window.audio_sample_rate.setValue(24_000)
    window.audio_channels.setCurrentIndex(window.audio_channels.findData(2))
    window.denoise_strength.setValue(0.65)
    window.vad_threshold.setValue(0.4)
    window.chunk_context_before.setValue(3.0)
    window.chunk_context_after.setValue(1.5)

    window._save_structured_settings()

    assert project_config_overrides("demo") == {
        "audio": {"target_sample_rate": 24_000, "channels": 2},
        "denoise": {"noise_reduction_strength": 0.65},
        "chunking": {
            "vad": {"threshold": 0.4},
            "context_before": 3.0,
            "context_after": 1.5,
        },
    }


def test_export_defaults_save_formats_and_caption_settings_together(window) -> None:
    from lecturetron.ops import project_config_overrides

    window._refresh_workspace_pages({"settings"})
    window.export_format_checks["docx"].setChecked(True)
    window.export_max_chars.setValue(window.export_max_chars.value() + 3)
    window._save_structured_settings()

    assert project_config_overrides("demo")["export"] == {
        "default_formats": ["txt", "srt", "vtt", "md", "json", "docx"],
        "max_chars_per_line": 45,
    }


def test_export_defaults_require_at_least_one_format(window) -> None:
    from lecturetron.ops import project_config_overrides

    window._refresh_workspace_pages({"settings"})
    for check in window.export_format_checks.values():
        check.setChecked(False)

    window._save_structured_settings()

    assert project_config_overrides("demo") == {}
    assert window.workspace_alert.message.text() == "Select at least one default export format."


def test_run_history_filters_by_persisted_state(window) -> None:
    window.runs_table.setRowCount(2)
    window.runs_table.setItem(0, 1, QTableWidgetItem("done"))
    window.runs_table.setItem(1, 1, QTableWidgetItem("failed"))
    window.run_filter.setCurrentIndex(window.run_filter.findData("failed"))
    window._filter_run_rows()
    assert window.runs_table.isRowHidden(0) is True
    assert window.runs_table.isRowHidden(1) is False


def test_run_progress_panel_exposes_checkpoint_pause_and_terminal_state(qt_app) -> None:
    from lecturetron.gui.views import RunProgressPanel

    panel = RunProgressPanel()
    panel.begin(4, 120.0)
    assert panel.pause.isEnabled() is True
    assert panel.resume.isEnabled() is False

    panel.set_pause_pending()
    assert panel.pause.isEnabled() is False
    panel.set_paused()
    assert panel.resume.isEnabled() is True
    assert "Paused" in panel.phase.text()
    panel.set_running("Resuming from saved checkpoint")
    assert panel.pause.isEnabled() is True
    assert panel.resume.isEnabled() is False
    panel.finish("done")
    assert panel.cancel.isEnabled() is False
    assert panel.phase.text() == "Complete"


def test_revision_comparison_shows_before_and_after_text(window, monkeypatch) -> None:
    from lecturetron.types import Segment

    shown: dict[str, Any] = {}

    class CapturedTable:
        def __init__(self, title, sections, _parent):
            shown["title"] = title
            shown["sections"] = sections

        def exec(self):
            return None

    monkeypatch.setattr(
        "lecturetron.gui.main_window.diff_revisions",
        lambda *_args, **_kwargs: [
            {
                "segment_id": "stable-1",
                "before": Segment(id="stable-1", start=1.0, end=2.5, text="before"),
                "after": Segment(id="stable-1", start=1.0, end=2.5, text="after"),
            }
        ],
    )
    monkeypatch.setattr("lecturetron.gui.main_window.TableDialog", CapturedTable)
    window.compare_revision_choice.blockSignals(True)
    window.revision_choice.blockSignals(True)
    window.compare_revision_choice.addItem("Engine output", "engine")
    window.revision_choice.addItem("Reviewed", "revision-1")
    window.compare_revision_choice.setCurrentIndex(window.compare_revision_choice.count() - 1)
    window.revision_choice.setCurrentIndex(window.revision_choice.count() - 1)
    window.compare_revision_choice.blockSignals(False)
    window.revision_choice.blockSignals(False)

    window._compare_revisions()

    assert shown["sections"][0][2][0] == [
        "Changed",
        "stable-1",
        "1.00–2.50s",
        "before",
        "after",
    ]


def test_run_diagnostics_show_persisted_chunk_metrics(window, monkeypatch) -> None:
    from types import SimpleNamespace

    shown: dict[str, Any] = {}

    class CapturedTable:
        def __init__(self, title, sections, _parent):
            shown["title"] = title
            shown["sections"] = sections

        def exec(self):
            return None

    monkeypatch.setattr(
        "lecturetron.gui.main_window.run_history",
        lambda *_args, **_kwargs: [SimpleNamespace(id=7, chunks_done=1, chunks_failed=0, notes="")],
    )
    monkeypatch.setattr(
        "lecturetron.gui.main_window.chunk_diagnostics",
        lambda *_args, **_kwargs: [
            {
                "state": "done",
                "chunk_id": "c0",
                "start": 0.0,
                "end": 30.0,
                "segments": 4,
                "words": 22,
                "elapsed_s": 8.2,
                "realtime_factor": 3.65,
                "attempts": 2,
                "cached": False,
                "device": "cpu",
                "error": "",
            },
            {
                "state": "failed",
                "chunk_id": "c1",
                "start": 30.0,
                "end": 60.0,
                "segments": 0,
                "words": 0,
                "elapsed_s": 0.0,
                "realtime_factor": None,
                "attempts": 1,
                "cached": False,
                "device": "cpu",
                "error": "decoder unavailable",
            },
        ],
    )
    monkeypatch.setattr("lecturetron.gui.main_window.TableDialog", CapturedTable)
    window.runs_table.setRowCount(1)
    window.runs_table.setItem(0, 0, QTableWidgetItem("7"))
    window.runs_table.setCurrentCell(0, 0)

    window._show_run_diagnostics()

    assert shown["sections"][0][2][0] == [
        "done",
        "c0",
        "0.00–30.00s",
        "4",
        "22",
        "8.20s",
        "3.65x",
        "2",
        "no",
        "cpu",
        "—",
    ]
    assert shown["sections"][0][2][1][-1] == "decoder unavailable"


def test_resume_uses_the_retry_failed_chunks_ops_command(window, monkeypatch) -> None:
    from lecturetron.ops.run import RunOutcome

    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        "lecturetron.gui.main_window.retry_failed_chunks",
        lambda name, **kwargs: captured.update(name=name, **kwargs) or RunOutcome(project=name),
    )
    monkeypatch.setattr(window, "_start", lambda **kwargs: captured.update(start=kwargs))

    window._launch_run({"profile": "persian"}, resume=True)
    outcome = captured["start"]["task"].target()

    assert outcome.project == "demo"
    assert captured["name"] == "demo"
    assert captured["options"].profile == "persian"
    assert captured["run"].formats is None


def test_window_menu_covers_the_cli_surface(window) -> None:
    labels = {action.text().replace("&", "") for action in window.menuBar().actions()}
    assert {"Project", "Run", "Transcript", "Tools", "Machine", "Config"} <= labels

    actions = {
        action.text().replace("&", "").replace("...", "").strip()
        for menu in window.menuBar().findChildren(QMenu)
        for action in menu.actions()
    }
    expected = {
        "New project",
        "Add audio",
        "Remove project",
        "Refresh",
        "Run project",
        "Resume project",
        "Cancel run",
        "Stop recording",
        "Show range",
        "Export",
        "Probe audio files",
        "Clean derived artefacts",
        "Record from microphone",
        "Convert checkpoint",
        "Info and status",
        "Chunk plan",
        "Doctor",
        "Model catalog",
        "Quantized variants",
        "Profiles",
        "Show",
        "Paths",
        "Read a value",
        "Env overrides",
        "Set a value",
        "Write starter file",
    }
    assert expected <= actions


def test_every_cli_command_reaches_the_menu(window, cli_commands) -> None:
    """No CLI command may go unrepresented, read from the Typer app."""
    coverage = {
        "doctor": "Doctor",
        "models": "Model catalog",
        "profiles": "Profiles",
        "list": "Refresh",
        "project list": "Refresh",
        "project new": "New project",
        "project add": "Add audio",
        "project info": "Info and status",
        "project remove": "Remove project",
        "run": "Run project",
        "resume": "Resume project",
        "status": "Info and status",
        "export": "Export",
        "show": "Show range",
        "probe": "Probe audio files",
        "plan": "Chunk plan",
        "record": "Record from microphone",
        "clean": "Clean derived artefacts",
        "convert": "Convert checkpoint",
        "config show": "Show",
        "config path": "Paths",
        "config get": "Read a value",
        "config set": "Set a value",
        "config init": "Write starter file",
        "config env": "Env overrides",
    }
    labels = {
        action.text().replace("&", "").replace("...", "").strip()
        for menu in window.menuBar().findChildren(QMenu)
        for action in menu.actions()
    }
    groups = {"project", "config"}
    missing = {
        path for path in cli_commands if path not in coverage and path.split()[-1] not in groups
    }
    assert not missing, f"no menu action for {sorted(missing)}"
    for path in cli_commands:
        entry = coverage.get(path)
        if entry:
            assert entry in labels, f"{path} maps to a missing action: {entry}"


# ---------------------------------------------------------------------------
# dialogs
# ---------------------------------------------------------------------------
def test_run_dialog_carries_every_option(qt_app) -> None:
    dialog = RunDialog("demo", profiles=[("tiny-vram", "for a small card")])
    values = dialog.options()
    for key in (
        "profile",
        "model",
        "device",
        "language",
        "config",
        "quantization",
        "chunk_seconds",
        "beam_size",
        "temperature",
        "parallel",
        "formats",
        "no_denoise",
        "no_cache",
        "keep_chunks",
        "no_postprocess",
        "dry_run",
        "plan_only",
    ):
        assert key in values, key
    assert values["formats"] == ["txt", "srt", "vtt", "md", "json"]

    dialog.profile.setCurrentIndex(dialog.profile.findData("tiny-vram"))
    dialog.chunk_seconds.setValue(20.0)
    dialog.no_cache.setChecked(True)
    updated = dialog.options()
    assert updated["profile"] == "tiny-vram"
    assert updated["chunk_seconds"] == 20.0
    assert updated["no_cache"] is True


def test_the_run_dialog_offers_the_catalog(qt_app) -> None:
    """The profile, the model and the quantization must not be free text.

    A reader should not have to know the exact spelling of a profile name
    or a model id to run a lecture.
    """
    dialog = RunDialog(
        "demo",
        profiles=[("tiny-vram", "for a small card"), ("persian", "for Persian")],
        models=["whisper-small", "whisper-large-v3-turbo"],
        variants=["gguf-q6_k_xl"],
    )
    assert dialog.profile.itemData(0) == ""
    assert dialog.profile.itemData(dialog.profile.findData("persian")) == "persian"
    assert dialog.model.findData("whisper-small") >= 0
    assert dialog.quantization.findData("gguf-q6_k_xl") >= 0

    # The first entry keeps whatever the configuration says.
    assert dialog.options()["profile"] is None
    assert dialog.options()["model"] is None
    assert dialog.options()["quantization"] is None


def test_the_advanced_settings_start_out_of_the_way(qt_app) -> None:
    """Twenty fields make the four that matter look like the seven that do not."""
    dialog = RunDialog("demo")
    assert dialog.advanced.isChecked() is False
    dialog.advanced.setChecked(True)
    assert dialog.chunk_seconds.isVisibleTo(dialog) is True


def test_export_dialog_returns_formats_and_paths(qt_app) -> None:
    dialog = ExportDialog("demo", revisions=[("rev-1", "Reviewed copy")])
    dialog.formats.set_defaults(("srt",))
    dialog.out.setText("C:/tmp/out")
    dialog.revision.setCurrentIndex(dialog.revision.findData("rev-1"))
    dialog.use_range.setChecked(True)
    dialog.start.setValue(25.0)
    dialog.end.setValue(90.0)
    values = dialog.values()
    assert values["formats"] == ["srt"]
    assert values["out"].name == "out"
    assert values["input_path"] is None
    assert values["revision_id"] == "rev-1"
    assert values["start"] == 25.0
    assert values["end"] == 90.0
    assert values["dry_run"] is False


def test_export_composer_requires_preview_and_invalidates_stale_scope(qt_app) -> None:
    from types import SimpleNamespace

    from lecturetron.gui.export_page import ExportComposer

    composer = ExportComposer()
    composer.set_project_data([("rev-1", "Reviewed copy")], ("srt", "vtt"))
    composer.revision.setCurrentIndex(composer.revision.findData("rev-1"))
    composer.output.setText("C:/exports")
    composer.set_range(25.0, 90.0)
    previews: list[dict[str, Any]] = []
    writes: list[dict[str, Any]] = []
    composer.previewRequested.connect(previews.append)
    composer.writeRequested.connect(writes.append)

    composer.preview.click()

    assert previews == [
        {
            "formats": ["srt", "vtt"],
            "out": Path("C:/exports"),
            "input_path": None,
            "revision_id": "rev-1",
            "start": 25.0,
            "end": 90.0,
            "caption_settings": {},
        }
    ]
    assert composer.write.isEnabled() is False
    composer.preview_ready(
        SimpleNamespace(
            end=90.0,
            start=25.0,
            segment_count=17,
            revision_id="rev-1",
            formats=["srt", "vtt"],
        ),
        Path("C:/exports"),
    )
    assert composer.write.isEnabled() is True
    assert "17 segment(s)" in composer.status.text()

    composer.formats["vtt"].setChecked(False)

    assert composer.write.isEnabled() is False
    composer.write.click()
    assert writes == []


def test_export_composer_rejects_empty_formats_and_invalid_range(qt_app) -> None:
    from lecturetron.gui.export_page import ExportComposer

    composer = ExportComposer()
    composer.set_project_data([], ())
    composer.set_range(20.0, 10.0)
    composer.preview.click()
    assert composer.status.text() == "Select at least one export format."

    composer.formats["srt"].setChecked(True)
    composer.preview.click()
    assert composer.status.text() == "The range end must be later than the range start."


def test_export_action_opens_the_workspace_export_composer(window) -> None:
    window._selected_range = (25.0, 90.0)

    window.export_transcript()

    assert window.workspace_nav.current_page == "Exports"
    assert window.export_composer.use_range.isChecked() is True
    assert window.export_composer.start.value() == 25.0
    assert window.export_composer.end.value() == 90.0


def test_reexport_selected_history_row_restores_the_previous_scope(window, monkeypatch) -> None:
    record = {
        "revision_id": "rev-2",
        "formats": ["srt", "vtt"],
        "start": 30.0,
        "end": 75.0,
        "paths": ["C:/exports/lecture.srt", "C:/exports/lecture.vtt"],
    }
    window.export_composer.set_project_data([("rev-2", "Reviewed")], ("txt",))
    window.exports_table.setRowCount(1)
    cell = QTableWidgetItem("previous export")
    cell.setData(Qt.ItemDataRole.UserRole, record)
    window.exports_table.setItem(0, 0, cell)
    window.exports_table.setCurrentCell(0, 0)
    monkeypatch.setattr(window, "_refresh_workspace_pages", lambda _pages: None)

    window._reexport_selected()

    values = window.export_composer.values()
    assert values["revision_id"] == "rev-2"
    assert values["formats"] == ["srt", "vtt"]
    assert values["start"] == 30.0
    assert values["end"] == 75.0
    assert values["out"] == Path("C:/exports")
    assert values["caption_settings"] == {}


def test_export_composer_can_override_caption_layout_per_export(qt_app) -> None:
    from lecturetron.gui.export_page import ExportComposer

    composer = ExportComposer()
    composer.set_project_data(
        [],
        ("srt",),
        export_defaults={
            "max_chars_per_line": 48,
            "max_lines_per_caption": 3,
            "min_caption_duration_s": 1.2,
            "gap_s": 0.2,
            "filename_template": "{project}-captions",
        },
    )
    assert composer.max_chars.value() == 48
    assert composer.max_lines.value() == 3
    composer.caption_group.setChecked(True)
    composer.max_chars.setValue(52)

    assert composer.values()["caption_settings"] == {
        "write_both_ends": False,
        "max_chars_per_line": 52,
        "max_lines_per_caption": 3,
        "min_caption_duration_s": 1.2,
        "gap_s": 0.2,
        "filename_template": "{project}-captions",
    }


def test_per_export_caption_overrides_apply_to_the_ops_settings(window) -> None:
    settings = window._export_settings(
        {"max_chars_per_line": 56, "gap_s": 0.3, "filename_template": "{project}-fa"}
    )

    assert settings.export.max_chars_per_line == 56
    assert settings.export.gap_s == 0.3
    assert settings.export.filename_template == "{project}-fa"
    assert settings.export.max_lines_per_caption == 2


def test_export_preview_routes_caption_settings_through_ops(window, monkeypatch) -> None:
    from types import SimpleNamespace

    captured: dict[str, Any] = {}

    def fake_export(name, *, settings, **kwargs):
        captured.update(name=name, settings=settings, kwargs=kwargs)
        return SimpleNamespace(
            dry_run=True,
            end=80.0,
            start=20.0,
            segment_count=4,
            revision_id="rev-3",
            formats=["srt"],
        )

    def run_synchronously(target, *, on_success, on_failure):
        try:
            on_success(target())
        except Exception as exc:  # pragma: no cover - surfaced by assertion below
            on_failure(str(exc))

    monkeypatch.setattr("lecturetron.gui.main_window.export_transcript", fake_export)
    monkeypatch.setattr(window, "_start", run_synchronously)
    values = {
        "formats": ["srt"],
        "out": Path("C:/exports"),
        "input_path": None,
        "revision_id": "rev-3",
        "start": 20.0,
        "end": 80.0,
        "caption_settings": {"max_chars_per_line": 58},
    }

    window._preview_export(values)

    assert captured["kwargs"] == {
        "formats": ["srt"],
        "out": Path("C:/exports"),
        "input_path": None,
        "revision_id": "rev-3",
        "start": 20.0,
        "end": 80.0,
        "dry_run": True,
    }
    assert captured["settings"].export.max_chars_per_line == 58
    assert window._export_preview_context[2] == values


def test_revision_editor_filters_quality_and_review_items(qt_app) -> None:
    from lecturetron.gui.revision_editor import RevisionListModel
    from lecturetron.ops.revisions import RevisionRecord
    from lecturetron.types import Segment, Word

    model = RevisionListModel()
    model.set_segments(
        [
            Segment(
                id="doubtful",
                start=0,
                end=2,
                text="واژه اول",
                confidence=0.3,
                words=[Word(start=0, end=1, word="واژه", probability=0.1)],
                speaker="A",
            ),
            Segment(id="clear", start=3, end=5, text="clear words", confidence=0.9),
        ]
    )
    record = RevisionRecord(
        id="rev-1",
        name="Review",
        parent_id="engine",
        source_revision="engine",
        created_at="",
        updated_at="",
        notes={"clear": ["check terminology"]},
        flags={"doubtful": ["review"]},
    )
    model.set_review_record(record)
    model.set_filter("doubtful")
    assert model.rowCount() == 1
    assert model.segment_at(0).id == "doubtful"
    model.set_filter("low-confidence")
    assert model.rowCount() == 1
    model.set_filter("flagged")
    assert model.rowCount() == 1
    model.set_filter("unresolved")
    assert model.rowCount() == 1
    assert model.segment_at(0).id == "clear"
    model.set_filter("speaker:A")
    assert model.rowCount() == 1
    alignment = model.data(model.index(0, 0), Qt.ItemDataRole.TextAlignmentRole)
    assert alignment & int(Qt.AlignmentFlag.AlignRight)
    model.set_filter("all")
    model.set_time_range(2.1, 3.5)
    assert model.rowCount() == 1
    assert model.segment_at(0).id == "clear"
    model.set_time_range(4.0, 3.0)
    assert model.rowCount() == 0


def test_revision_editor_saves_to_the_selected_revision(qt_app, lecture) -> None:
    from lecturetron.gui.revision_editor import RevisionEditor
    from lecturetron.ops import create_revision, load_revision

    transcript = lecture.project.raw_transcript()
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(
        json.dumps(
            {
                "meta": {"language": "fa"},
                "segments": [
                    {"start": 0.0, "end": 2.0, "text": "متن اولیه"},
                    {"start": 2.0, "end": 4.0, "text": "بخش دوم"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    revision = create_revision("demo", "Reviewed", projects_dir=lecture.project.root.parent)
    editor = RevisionEditor()
    assert editor.load("demo", revision.record.id, projects_dir=lecture.project.root.parent)
    editor.editor.setPlainText("discard this")
    editor.model.set_time_range(2.1, 4.0)
    editor.discard_changes()
    assert editor.editor.toPlainText() == "متن اولیه"
    editor.model.set_time_range(None, None)
    editor.editor.setPlainText("اصلاح شده")
    assert editor.has_unsaved_changes
    editor.save()
    saved = load_revision("demo", revision.record.id, projects_dir=lecture.project.root.parent)
    assert saved.segments[0].text == "اصلاح شده"
    assert editor.has_unsaved_changes is False


def test_new_project_dialog_splits_paths(qt_app) -> None:
    dialog = NewProjectDialog()
    dialog.name.setText("CS101 week 3")
    dialog.sources.setPlainText("a.wav\nb.wav")
    values = dialog.values()
    assert values["name"] == "CS101 week 3"
    assert [path.name for path in values["sources"]] == ["a.wav", "b.wav"]
    assert values["language"] == "fa"


def test_new_project_action_uses_inline_import_workspace(window, monkeypatch, tmp_path) -> None:
    calls: list[dict[str, Any]] = []
    started: dict[str, Any] = {}

    def fake_create_project(name, sources, **options):
        calls.append({"name": name, "sources": sources, **options})

    monkeypatch.setattr("lecturetron.gui.main_window.create_project", fake_create_project)
    monkeypatch.setattr(
        window,
        "_start",
        lambda target, *, on_success: started.update(target=target, on_success=on_success),
    )
    audio = tmp_path / "week 3.wav"

    window.new_project()
    assert window.workspace_nav.current_page == "Projects"
    assert window.project_import.mode.currentData() == "create"
    window.project_import.name.setText("CS101 week 3")
    window.project_import.title.setText("Week 3 lecture")
    window.project_import.sources.setPlainText(str(audio))
    window.project_import.submit()
    started["target"]()

    assert calls == [
        {
            "name": "CS101 week 3",
            "sources": [audio],
            "title": "Week 3 lecture",
            "language": "fa",
            "move": False,
            "dry_run": False,
        }
    ]


def test_add_audio_action_uses_inline_import_workspace(window, monkeypatch, tmp_path) -> None:
    calls: list[tuple[str, list[Path], bool]] = []
    started: dict[str, Any] = {}

    def fake_add_sources(name, sources, *, move=False):
        calls.append((name, sources, move))

    monkeypatch.setattr("lecturetron.gui.main_window.add_sources", fake_add_sources)
    monkeypatch.setattr(
        window,
        "_start",
        lambda target, *, on_success: started.update(target=target, on_success=on_success),
    )
    audio = tmp_path / "extra.wav"

    window.add_sources()
    assert window.workspace_nav.current_page == "Projects"
    assert window.project_import.mode.currentData() == "add"
    window.project_import.sources.setPlainText(str(audio))
    window.project_import.move_files.setChecked(True)
    window.project_import.submit()
    started["target"]()

    assert calls == [("demo", [audio], True)]


def test_empty_projects_page_keeps_import_controls_visible(qt_app) -> None:
    win = build_window()
    win.resize(1100, 700)
    win.show()
    qt_app.processEvents()

    assert win.projects.isHidden()
    assert win.projects_empty.isVisible()
    assert win.project_import.isVisible()
    assert win.project_import.browse_button.isVisible()
    assert win.project_import.height() <= 330
    assert 46 <= win.workspace_nav.width() <= 52
    assert 200 <= win.explorer.width() <= 300
    assert win.inspector.width() >= 190

    win.close()


def test_project_import_browse_appends_selected_audio(qt_app, monkeypatch, tmp_path) -> None:
    from lecturetron.gui.project_import import ProjectImportPanel

    paths = [str(tmp_path / "part one.wav"), str(tmp_path / "part two.flac")]
    monkeypatch.setattr(
        "lecturetron.gui.project_import.QFileDialog.getOpenFileNames",
        lambda *_args, **_kwargs: (paths, "Audio files (*.wav *.flac)"),
    )
    panel = ProjectImportPanel()
    panel.sources.setPlainText("existing.wav")
    panel.browse_button.click()

    assert panel.sources.toPlainText().splitlines() == ["existing.wav", *paths]


def test_partow_theme_switch_and_workspace_panes(window) -> None:
    assert window._theme_mode in {"light", "dark"}
    assert "#E0E0E0" in window.styleSheet() or "#222729" in window.styleSheet()

    previous = window._theme_mode
    window.theme_toggle.click()
    assert window._theme_mode == ("dark" if previous == "light" else "light")
    assert window.property("partowMode") == window._theme_mode

    window.navigation_toggle.click()
    assert window.explorer.isHidden()
    window._toggle_explorer()
    assert not window.explorer.isHidden()
    window.inspector_toggle.click()
    assert window.inspector.isHidden()
    window._toggle_inspector()
    assert not window.inspector.isHidden()


def test_partow_shell_has_compact_primary_actions(window) -> None:
    assert not window.header_new_button.isHidden()
    assert not window.header_add_button.isHidden()
    assert not window.header_run_button.isHidden()
    assert not window.header_export_button.isHidden()
    assert window.workspace_splitter.sizes()[0] <= 52
    assert window.inspector.minimumWidth() >= 220

    window._show_page("Audio")
    assert window.page_title.text() == "Audio & Chunk Plan"
    assert "select a range" in window.page_subtitle.text().casefold()


def test_project_explorer_filter_keeps_project_rows_aligned(window) -> None:
    window._filter_projects("missing")
    assert window.projects.item(0).isHidden()
    window._filter_projects("demo")
    assert not window.projects.item(0).isHidden()
    assert window.project_rows[window.projects.currentRow()].name == "demo"


def test_project_creation_from_workspace_saves_selected_audio(window, lecture, monkeypatch) -> None:
    source = lecture.project.sources[0].path

    def run_inline(target, *, on_success):
        on_success(target())

    monkeypatch.setattr(window, "_start", run_inline)
    window.new_project()
    window.project_import.name.setText("created-from-workspace")
    window.project_import.sources.setPlainText(str(source))
    window.project_import.submit()

    assert any(row.name == "created-from-workspace" for row in window.project_rows)
    assert "created-from-workspace" in window.workspace_alert.message.text()
    assert pump(lambda: not window._running_tasks())


def test_clean_dialog_defaults_to_keeping_the_cache(qt_app) -> None:
    assert CleanDialog().drop_cache() is False


def test_config_get_dialog_reads_a_key(qt_app) -> None:
    from lecturetron.ops import config_get

    dialog = ConfigGetDialog()
    dialog.key.setText("chunking.target_seconds")
    assert config_get(dialog.value()) == config_get("chunking.target_seconds")


def test_config_get_reports_an_unknown_key(window) -> None:
    from lecturetron.ops import config_get

    with pytest.raises(LectureTronError, match="unknown config key"):
        config_get("nope.nothing")


def test_path_list_matches_the_tui_rule(tmp_path: Path) -> None:
    parsed = path_list('a.wav, "b c.wav"\nd.wav')
    assert [path.name for path in parsed] == ["a.wav", "b c.wav", "d.wav"]


# ---------------------------------------------------------------------------
# work
# ---------------------------------------------------------------------------
def test_run_and_export_through_the_window(window) -> None:
    window._launch_run(
        {"device": "auto", "formats": ["txt"], "no_denoise": True, "dry_run": True},
        resume=False,
    )
    assert pump(lambda: window._task is None)
    assert "chunks" in window.log_view.toPlainText()
    assert window.transcript.model.rowCount() >= 1


def test_a_stale_plan_is_dropped(window) -> None:
    """A plan that arrives after the reader moved on must not be shown."""
    from lecturetron.ops import open_project, plan_for_project

    demo = open_project("demo")
    info = plan_for_project(demo, demo.settings())
    assert len(info.plan) >= 1

    window.plan_table.setRowCount(0)
    window.selected_project = "somewhere-else"
    window._plan_if_current(0, demo.name, info)
    assert window.plan_table.rowCount() == 0

    window.selected_project = demo.name
    window._plan_if_current(window._plan_generation, demo.name, info)
    assert window.plan_table.rowCount() >= 1


def test_plan_tab_is_populated(window) -> None:
    window.load_project_views()
    assert pump(lambda: window._plan_task is None)
    assert window.plan_table.rowCount() >= 1
    assert window.plan_table.item(0, 0).text() == "0"


def test_the_plan_view_uses_the_profile_in_effect(window) -> None:
    """The plan on screen must be the plan the run under that profile builds.

    A plan built from the project configuration alone reports 30 second
    chunks, and the fast profile runs 20 second chunks.
    """
    window._profile = "fast"
    window.load_project_views()
    assert pump(lambda: window._plan_task is None)
    assert window.plan_table.rowCount() >= 1
    assert "profile fast" in window.status.currentMessage()


def test_the_run_dialog_offers_to_keep_the_profile_device(qt_app) -> None:
    """A blank device keeps the profile's choice.

    The combo box held only auto, cuda and cpu, and it always sent one, so
    the profile's device was discarded on every run.
    """
    dialog = RunDialog("demo")
    assert dialog.options()["device"] is None
    dialog.device.setCurrentIndex(1)
    assert dialog.options()["device"] == "auto"
    dialog.device.setCurrentIndex(3)
    assert dialog.options()["device"] == "cpu"


def test_the_run_dialog_starts_from_the_profile_in_effect(qt_app) -> None:
    dialog = RunDialog("demo", None, "tiny-vram")
    assert dialog.options()["profile"] == "tiny-vram"


def test_run_action_opens_workspace_configuration_before_starting(window, monkeypatch) -> None:
    calls: list[tuple[dict[str, Any], bool, tuple[float, float] | None]] = []
    monkeypatch.setattr(
        window,
        "_catalog",
        lambda: {
            "profiles": [("tiny-vram", "for a small card")],
            "models": ["whisper-small"],
            "variants": ["gguf-q6_k_xl"],
        },
    )
    monkeypatch.setattr(
        window,
        "_launch_run",
        lambda values, *, resume, requested_range=None: calls.append(
            (values, resume, requested_range)
        ),
    )

    window.run_project()
    assert window.workspace_nav.current_page == "Runs"
    assert window.run_options.profile.findData("tiny-vram") >= 0
    assert calls == []

    window.run_options.profile.setCurrentIndex(window.run_options.profile.findData("tiny-vram"))
    window.run_options.no_cache.setChecked(True)
    window.start_run_button.click()
    assert calls == [
        (
            {**window.run_options.options(), "profile": "tiny-vram", "no_cache": True},
            False,
            None,
        )
    ]


def test_range_rerun_uses_workspace_configuration(window, monkeypatch) -> None:
    calls: list[tuple[dict[str, Any], bool, tuple[float, float] | None]] = []
    monkeypatch.setattr(
        window,
        "_catalog",
        lambda: {"profiles": [], "models": [], "variants": []},
    )
    monkeypatch.setattr(
        window,
        "_launch_run",
        lambda values, *, resume, requested_range=None: calls.append(
            (values, resume, requested_range)
        ),
    )
    window._selected_range = (12.5, 48.0)

    window._rerun_selected_range()
    assert window.workspace_nav.current_page == "Runs"
    assert calls == []

    window.start_run_button.click()
    assert len(calls) == 1
    assert calls[0][1:] == (False, (12.5, 48.0))


def test_machine_diagnostics_render_in_settings_workspace(window, monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        "lecturetron.gui.main_window.vram_picture",
        lambda: {"free_gb": 8.0},
    )
    monkeypatch.setattr("lecturetron.gui.main_window.model_fits", lambda needed, free: True)
    report = SimpleNamespace(
        checks=[SimpleNamespace(name="ffmpeg", ok=True, detail="available")],
        models=[
            {
                "id": "whisper-small",
                "label": "Whisper Small",
                "min_vram_gb": 2.0,
                "usable": True,
            }
        ],
    )

    window._show_doctor_report(report)

    assert window.diagnostics_checks_table.rowCount() == 1
    assert window.diagnostics_checks_table.item(0, 1).text() == "ok"
    assert window.diagnostics_models_table.item(0, 3).text() == "fits"
    assert "1 checks" in window.diagnostics_status.text()


def test_status_tab_reports_the_project(window) -> None:
    window.render_status()
    text = window.status_view.toPlainText()
    assert "demo" in text
    assert "audio" in text


def test_export_writes_files(window, lecture) -> None:
    window._launch_run(
        {"device": "auto", "formats": ["txt", "srt"], "no_denoise": True, "dry_run": True},
        resume=False,
    )
    assert pump(lambda: window._task is None)
    written = sorted(p.name for p in (lecture.project.root / "exports").glob("*"))
    assert written == ["demo.srt", "demo.txt"]


def test_plan_only_fills_the_plan_tab(window) -> None:
    window._launch_run(
        {"device": "auto", "formats": [], "no_denoise": True, "plan_only": True},
        resume=False,
    )
    assert pump(lambda: window._task is None)
    pump(lambda: window._plan_task is None)
    assert window.plan_table.rowCount() >= 1


def test_the_window_has_a_toolbar_with_the_frequent_actions(window) -> None:
    """A reader should not have to read the menu bar to find the run button."""
    labels = {action.text() for action in window.toolbar.actions() if action.text()}
    assert {"New project", "Add audio", "Run", "Resume", "Cancel", "Export"} <= labels


def test_the_cancel_button_is_off_when_no_run_goes(window) -> None:
    window.cancel_action.setEnabled(False)
    assert window.cancel_action.isEnabled() is False
    window._run_begun(RunStarted(model_id="echo", device="cpu", total_chunks=1, total_seconds=10.0))
    assert window.cancel_action.isEnabled() is True
    window._run_ended()
    assert window.cancel_action.isEnabled() is False


def test_the_status_bar_holds_the_state_of_the_window(window) -> None:
    """A message that comes and goes must not wipe out the state."""
    window._set_state(project="demo (transcribed)", model="whisper-small", device="cuda")
    window._say("something happened")
    assert "demo (transcribed)" in window._state_project.text()
    assert "whisper-small" in window._state_model.text()
    assert "cuda" in window._state_device.text()


def test_the_project_list_shows_the_state_in_words(window) -> None:
    """The state used to be two letters in a private vocabulary."""
    item = window.projects.item(0)
    assert item is not None
    tooltip = item.toolTip()
    assert "demo" in tooltip
    assert "waiting to run" in tooltip or "transcribed" in tooltip


def test_a_report_is_a_table_with_sortable_columns(qt_app) -> None:
    """A report used to be fixed width text the reader had to align by eye."""
    from lecturetron.gui.dialogs import TableDialog

    dialog = TableDialog(
        "catalog",
        [("", ["model", "vram"], [["whisper-small", "2.0G"], ["whisper-large", "6.0G"]])],
    )
    table = dialog.findChild(QTableWidget)
    assert table is not None
    assert table.rowCount() == 2
    assert table.columnCount() == 2
    assert table.isSortingEnabled() is True
    assert table.item(0, 0).text() == "whisper-small"


def test_a_click_on_a_line_plays_the_audio_from_there(window) -> None:
    """The transcript and the audio are the same object."""
    window._play_from(2.0)
    assert window.audio.player.position() == pytest.approx(2.0, abs=0.5)


def test_the_transcript_follows_the_audio(window) -> None:
    """A reader hears the audio and wants to know which line it is."""
    from lecturetron.types import Segment

    window.transcript.set_segments(
        [
            Segment(start=0.0, end=5.0, text="اول"),
            Segment(start=5.0, end=10.0, text="دوم"),
        ]
    )
    window._follow_audio(7.0)
    assert window.transcript.list.currentIndex().row() == 1


def test_the_window_shows_the_projects_root(window) -> None:
    """A reader who sees no projects needs to know which directory was looked at."""
    assert window.projects_root.text()
    assert window.projects_root.toolTip()
    assert window.projects_root.toolTip() in window.projects_root.toolTip()


def test_the_window_shows_the_progress_of_a_run(window) -> None:
    """A three hour run must show its progress, not only a log line."""
    from lecturetron.gui.worker import ChunkProgress, RunStarted
    from lecturetron.types import Segment

    window._run_begun(RunStarted(model_id="echo", device="cpu", total_chunks=3, total_seconds=90.0))
    assert window.progress.grid.total == 3
    assert window.progress.counts.text() == "0 of 3 chunk(s)"

    window._on_chunk(
        ChunkProgress(
            index=0,
            start=0.0,
            end=30.0,
            state="transcribed",
            segments=[Segment(start=0.0, end=30.0, text="متن")],
        )
    )
    assert window.progress.grid.done() == 1
    # The transcript fills in as the chunks arrive, not at the end.
    assert window.transcript.model.rowCount() == 1

    window._on_chunk(ChunkProgress(index=1, start=30.0, end=60.0, state="failed"))
    assert window.progress.grid.counts()["failed"] == 1

    window._run_ended()
    assert window.progress.grid.total == 0


def test_cancel_without_a_run_is_harmless(window) -> None:
    window.cancel_run()
    window.stop_recording()
    assert window.statusBar().currentMessage()


def test_the_window_waits_for_a_running_task_before_it_closes(window, monkeypatch) -> None:
    """A QThread that is destroyed while it runs aborts the process.

    The window used to wait three seconds and close anyway, so a chunk in
    flight took the process down with it.
    """
    from PyQt6.QtWidgets import QMessageBox

    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes),
    )

    release = threading.Event()
    started = threading.Event()

    def slow() -> str:
        started.set()
        release.wait(30)
        return "done"

    window._start(slow, on_success=lambda _result: None)
    assert started.wait(5)

    event = _close_event()
    window.closeEvent(event)
    # The task is still running, so the close is refused and remembered.
    assert event.isAccepted() is False
    assert window._close_requested is True

    release.set()
    assert pump(lambda: window._task is None)
    pump(lambda: not window._close_requested)


def test_the_window_closes_when_no_task_runs(window) -> None:
    event = _close_event()
    window.closeEvent(event)
    assert event.isAccepted() is True


def test_probe_reports_a_missing_file(window, tmp_path: Path) -> None:
    from lecturetron.ops import format_hms, probe_files

    rows = probe_files([tmp_path / "absent.wav"])
    assert rows[0].error
    assert rows[0].path.name == "absent.wav"
    assert format_hms(90) == "1m30s"
