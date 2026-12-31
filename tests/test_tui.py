"""TUI tests: the app builds, every CLI command has an entry point, forms work.

The suite drives the app through Textual's headless pilot, the way a person
drives it with keys, so a regression in a binding or a dialog shows up here
rather than at the terminal.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from lecturetron.tui.app import TranscriptView, parse_path_list

pytest.importorskip("textual")

from textual.widgets import Input, ListItem, Static

from lecturetron.tui import build_app
from lecturetron.tui.forms import (
    CommandPaletteScreen,
    ConfirmScreen,
    FormScreen,
    InfoScreen,
)

PilotBody = Callable[[Any], Awaitable[None]]


def drive(app: Any, body: PilotBody) -> None:
    """Run one scenario against a headless app."""

    async def main() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            await body(pilot)

    asyncio.run(main())


async def settle(pilot: Any, condition: Callable[[], bool], ticks: int = 200) -> bool:
    """Wait for a worker thread to reach a state, by pumping the event loop."""
    for _ in range(ticks):
        await pilot.pause()
        if condition():
            return True
    return condition()


@pytest.fixture
def lecture(tmp_path: Path):
    """A project holding one short synthetic lecture, in the isolated root."""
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


# ---------------------------------------------------------------------------
# textual-free helpers
# ---------------------------------------------------------------------------
def test_parse_path_list_splits_every_separator() -> None:
    parsed = parse_path_list('a.wav, "b c.wav";d.wav\ne.wav')
    assert [p.name for p in parsed] == ["a.wav", "b c.wav", "d.wav", "e.wav"]


def test_parse_path_list_ignores_blank_input() -> None:
    assert parse_path_list("   \n , ; ") == []


def test_transcript_view_marks_timestamps(fake_segments) -> None:
    rendered = TranscriptView.render(fake_segments(2))
    assert "00:00:00" in rendered
    assert rendered.count("سلام دنیا") == 2


def test_transcript_view_reports_an_empty_transcript() -> None:
    assert TranscriptView.render([]) == "[dim]no segments yet[/]"


def test_importing_the_package_does_not_pull_in_textual() -> None:
    """The rest of the CLI must start without the tui extra installed."""
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    code = "import sys, lecturetron.tui; print('textual.app' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )
    assert result.stdout.strip() == "False"


def test_build_app_returns_the_app_class() -> None:
    app = build_app(project_name="demo")
    assert type(app).__name__ == "LectureTronTextualApp"


# ---------------------------------------------------------------------------
# command coverage
# ---------------------------------------------------------------------------
def test_every_palette_entry_points_at_an_action() -> None:
    app = build_app()
    methods = {name for name in dir(type(app)) if name.startswith("action_")}
    for _label, _description, entry in app._commands():
        assert f"action_{entry.partition('(')[0]}" in methods, entry


def test_palette_covers_the_cli_surface() -> None:
    """Each CLI capability needs a palette entry of its own."""
    app = build_app()
    entries = {label for label, _description, _entry in app._commands()}
    expected = {
        "New project",
        "Add audio files",
        "Remove project",
        "Run project",
        "Resume project",
        "Cancel run",
        "Stop recording",
        "Show transcript range",
        "Export transcript",
        "Clean derived artefacts",
        "Probe audio files",
        "Record from microphone",
        "Convert Whisper checkpoint",
        "Doctor",
        "Model catalog",
        "Quantized variants",
        "Profiles",
        "Config: show",
        "Config: paths",
        "Config: get one value",
        "Config: set a value",
        "Config: write starter file",
        "Config: env overrides",
    }
    assert expected <= entries


def test_every_cli_command_reaches_the_palette(cli_commands) -> None:
    """No CLI command may go unrepresented, read from the Typer app.

    The map says which palette entry answers a given command. A new command
    without a map entry fails here, which is the point: parity is checked
    against the CLI rather than against a list somebody remembered to
    update.
    """
    coverage = {
        "doctor": "Doctor",
        "models": "Model catalog",
        "profiles": "Profiles",
        "list": "Refresh project list",
        "project list": "Refresh project list",
        "project new": "New project",
        "project add": "Add audio files",
        "project info": "Project info and status",
        "project remove": "Remove project",
        "run": "Run project",
        "resume": "Resume project",
        "status": "Project info and status",
        "export": "Export transcript",
        "show": "Show transcript range",
        "probe": "Probe audio files",
        "plan": "Chunk plan tab",
        "record": "Record from microphone",
        "clean": "Clean derived artefacts",
        "convert": "Convert Whisper checkpoint",
        "config show": "Config: show",
        "config path": "Config: paths",
        "config get": "Config: get one value",
        "config set": "Config: set a value",
        "config init": "Config: write starter file",
        "config env": "Config: env overrides",
    }
    app = build_app()
    labels = {label for label, _description, _entry in app._commands()}

    groups = {"project", "config"}
    missing = {
        path for path in cli_commands if path not in coverage and path.split()[-1] not in groups
    }
    assert not missing, f"no palette entry for {sorted(missing)}"
    for path in cli_commands:
        entry = coverage.get(path)
        if entry:
            assert entry in labels, f"{path} maps to a missing entry: {entry}"


# ---------------------------------------------------------------------------
# app behaviour
# ---------------------------------------------------------------------------
def test_app_lists_projects_and_shows_detail(lecture) -> None:
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        assert [row.name for row in app.project_rows] == ["demo"]
        assert "demo" in app.query_one("#detail").render().plain

    drive(app, body)


def test_the_sidebar_shows_which_directory_was_looked_at(lecture) -> None:
    """A reader who sees no projects needs to know where to look."""
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        root = app.query_one("#sidebar-root").render().plain
        assert root.strip()
        assert "projects" in root

    drive(app, body)


def test_tab_keys_switch_tabs(lecture) -> None:
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        for key, expected in (
            ("t", "transcript"),
            ("c", "plan"),
            ("s", "status"),
            ("l", "log"),
        ):
            await pilot.press(key)
            await pilot.pause()
            assert app.query_one("#tabs").active == expected

    drive(app, body)


def test_command_palette_filters_and_opens_the_export_form(lecture) -> None:
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        await pilot.press("o")
        await pilot.pause()
        assert isinstance(app.screen, CommandPaletteScreen)

        await pilot.press(*"export")
        await pilot.pause()
        assert isinstance(app.screen, CommandPaletteScreen)
        labels = [item.query_one(Static).render().plain for item in app.screen.query(ListItem)]
        assert labels and "Export" in labels[0]

        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, FormScreen)

        await pilot.press("escape")
        await pilot.pause()
        assert app.screen.__class__.__name__ == "Screen"

    drive(app, body)


def test_run_form_offers_the_whole_option_set(lecture) -> None:
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        app.action_prompt_run()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, FormScreen)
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
            assert len(screen.query(f"#field-{key}")) == 1, key

    drive(app, body)


def test_run_form_collects_values_and_refuses_bad_numbers(lecture) -> None:
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        app.action_prompt_run()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, FormScreen)

        screen.query_one("#field-profile", Input).value = "tiny-vram"
        screen.query_one("#field-chunk_seconds", Input).value = "20"
        screen.query_one("#field-beam_size", Input).value = "3"
        no_cache = screen.query_one("#field-no_cache")
        no_cache.value = True  # type: ignore[attr-defined]
        values = screen._collect()
        assert values is not None
        assert values["profile"] == "tiny-vram"
        assert values["chunk_seconds"] == 20.0
        assert values["beam_size"] == 3
        assert values["no_cache"] is True

        screen.query_one("#field-beam_size", Input).value = "wide"
        assert screen._collect() is None

    drive(app, body)


def test_run_then_export_from_the_surface(lecture) -> None:
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        app._run_submitted(
            {
                "profile": "",
                "model": "",
                "device": "auto",
                "language": "",
                "config": "",
                "quantization": "",
                "chunk_seconds": None,
                "beam_size": None,
                "temperature": None,
                "parallel": None,
                "formats": ["txt", "srt"],
                "no_denoise": True,
                "no_cache": False,
                "keep_chunks": False,
                "no_postprocess": False,
                "dry_run": True,
                "plan_only": False,
            }
        )
        assert await settle(pilot, lambda: not app._busy())
        assert any("chunk" in message for _kind, message in app.run_log.tail(30))

        app._export_submitted({"formats": ["txt", "srt"], "out": "", "input": "", "dry_run": False})
        assert await settle(
            pilot,
            lambda: any("exported" in message for _kind, message in app.run_log.tail(10)),
        )
        exports = app.query_one("#status-view")
        assert exports is not None

    drive(app, body)


def test_a_stale_plan_is_dropped(lecture) -> None:
    """A plan that arrives after the reader moved on must not be shown."""
    from lecturetron.ops import open_project, plan_for_project

    demo = open_project("demo")
    info = plan_for_project(demo, demo.settings())
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        app.query_one("#plan-table").clear()
        app.selected_project = "somewhere-else"
        app._render_plan_if_current("demo", 0, info)
        assert app.query_one("#plan-table").row_count == 0

        app.selected_project = demo.name
        app._render_plan_if_current(demo.name, app._plan_generation, info)
        assert app.query_one("#plan-table").row_count >= 1

    drive(app, body)


def test_a_second_plan_request_waits_for_the_first(lecture) -> None:
    """Clicking through projects must not queue a decode for each one.

    A plan prepares the audio, and a decode of a three-hour lecture takes
    minutes. The requests that arrive while a plan runs become one
    follow-up.
    """
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        calls: list[int] = []
        gate = threading.Event()

        def fake_worker(name: str, generation: int) -> None:
            calls.append(generation)
            gate.wait(30)
            app._post(app._plan_finished)

        app._plan_worker = fake_worker  # type: ignore[method-assign]
        app._start_plan()
        assert await settle(pilot, lambda: len(calls) == 1)

        app._start_plan()
        app._start_plan()
        await pilot.pause()
        assert len(calls) == 1, "the extra requests started a second plan"

        gate.set()
        assert await settle(pilot, lambda: len(calls) == 2)
        await pilot.pause()
        assert len(calls) == 2, "the extra requests became more than one follow-up"

    drive(app, body)


def test_the_plan_view_uses_the_profile_in_effect(lecture) -> None:
    """The plan on screen must be the plan the run under that profile builds.

    A plan built from the project configuration alone reports 30 second
    chunks, and the fast profile runs 20 second chunks. The reader would
    judge the chunk count against the wrong number.
    """
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        app._profile = "fast"
        app.load_project_views()
        assert await settle(pilot, lambda: app.query_one("#plan-table").row_count >= 1)
        status = str(app.query_one("#status", Static).content)
        assert "profile fast" in status
        assert "20s chunks" in status

    drive(app, body)


def test_the_run_form_offers_to_keep_the_profile_device(lecture) -> None:
    """A blank device keeps the profile's choice.

    The dropdown used to hold only auto, cuda and cpu, and it always sent
    one, so the profile's device was discarded on every run.
    """
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        app.action_prompt_run()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, FormScreen)
        choice = screen.query_one("#field-device")
        assert choice.value in (None, "")
        values = screen._collect()
        assert values is not None
        assert values["device"] in (None, "")

    drive(app, body)


def test_the_run_form_remembers_the_profile(lecture) -> None:
    """The profile the run uses becomes the profile the plan view shows."""
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        app.action_prompt_run()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, FormScreen)
        screen.query_one("#field-profile", Input).value = "fast"
        # This test verifies profile propagation, not model execution. Keep it
        # deterministic and independent of an installed/downloaded backend.
        screen.query_one("#field-plan_only").value = True  # type: ignore[attr-defined]
        values = screen._collect()
        assert values is not None
        app._run_submitted(values)
        assert await settle(pilot, lambda: not app._busy())
        assert app._profile == "fast"

    drive(app, body)


def test_plan_only_fills_the_plan_tab(lecture) -> None:
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        app._run_submitted(
            {
                "profile": "",
                "model": "",
                "device": "auto",
                "language": "",
                "config": "",
                "quantization": "",
                "chunk_seconds": None,
                "beam_size": None,
                "temperature": None,
                "parallel": None,
                "formats": [],
                "no_denoise": True,
                "no_cache": False,
                "keep_chunks": False,
                "no_postprocess": False,
                "dry_run": False,
                "plan_only": True,
            }
        )
        assert await settle(pilot, lambda: not app._busy())
        assert app.query_one("#plan-table").row_count >= 1

    drive(app, body)


def test_confirm_dialog_can_be_cancelled(lecture) -> None:
    app = build_app(project_name="demo")

    async def body(pilot: Any) -> None:
        app.action_prompt_remove_project()
        await pilot.pause()
        assert isinstance(app.screen, ConfirmScreen)
        app.screen.action_cancel()
        await pilot.pause()

    drive(app, body)
    assert lecture.project is not None
    assert (lecture.project.root / "project.json").is_file()


def test_info_dialog_closes_on_escape() -> None:
    app = build_app()

    async def body(pilot: Any) -> None:
        app.action_prompt_profiles()
        await pilot.pause()
        assert isinstance(app.screen, InfoScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen.__class__.__name__ == "Screen"

    drive(app, body)


def test_doctor_opens_a_report() -> None:
    app = build_app()

    async def body(pilot: Any) -> None:
        app.action_prompt_doctor()
        await settle(pilot, lambda: isinstance(app.screen, InfoScreen))
        assert isinstance(app.screen, InfoScreen)

    drive(app, body)


def test_probe_reports_a_missing_file(tmp_path: Path) -> None:
    app = build_app()

    async def body(pilot: Any) -> None:
        app._probe_submitted({"paths": str(tmp_path / "absent.wav")})
        await pilot.pause()
        assert isinstance(app.screen, InfoScreen)
        assert "absent.wav" in str(app.screen._body)

    drive(app, body)


def test_probe_reports_a_real_file(tmp_path: Path) -> None:
    soundfile = pytest.importorskip("soundfile")
    numpy = pytest.importorskip("numpy")

    audio = tmp_path / "clip.wav"
    soundfile.write(str(audio), numpy.zeros(16_000, dtype="float32"), 16_000)
    app = build_app()

    async def body(pilot: Any) -> None:
        app._probe_submitted({"paths": str(audio)})
        await pilot.pause()
        assert isinstance(app.screen, InfoScreen)
        assert "clip.wav" in str(app.screen._body)

    drive(app, body)


def test_new_project_needs_an_audio_file() -> None:
    app = build_app()

    async def body(pilot: Any) -> None:
        app._new_project_submitted({"name": "x", "title": "", "language": "fa", "sources": ""})
        await pilot.pause()
        assert any("audio file" in message for _kind, message in app.run_log.tail(5))

    drive(app, body)
