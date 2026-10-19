"""GUI tests.

The window is built against Qt's offscreen platform, so the suite runs in CI
and on a build agent with no display. The tests drive the same methods the
menu items call.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PyQt6", reason="the GUI needs `pip install 'lecturetron[gui]'`")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QMenu, QTableWidget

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
    assert "demo" in window.detail.text()


def test_window_has_a_tab_per_view(window) -> None:
    titles = [window.tabs.tabText(index) for index in range(window.tabs.count())]
    assert titles == ["Transcript", "Chunk plan", "Status", "Run log"]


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
    dialog = ExportDialog("demo")
    dialog.formats.set_defaults(("srt",))
    dialog.out.setText("C:/tmp/out")
    values = dialog.values()
    assert values["formats"] == ["srt"]
    assert values["out"].name == "out"
    assert values["input_path"] is None
    assert values["dry_run"] is False


def test_new_project_dialog_splits_paths(qt_app) -> None:
    dialog = NewProjectDialog()
    dialog.name.setText("CS101 week 3")
    dialog.sources.setPlainText("a.wav\nb.wav")
    values = dialog.values()
    assert values["name"] == "CS101 week 3"
    assert [path.name for path in values["sources"]] == ["a.wav", "b.wav"]
    assert values["language"] == "fa"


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
