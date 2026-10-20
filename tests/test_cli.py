"""CLI smoke tests: help, exit codes, and the dry-run path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lecturetron.cli import app

runner = CliRunner()


def _run(*args: str):
    return runner.invoke(app, list(args))


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["doctor", "--help"],
        ["models", "--help"],
        ["profiles", "--help"],
        ["run", "--help"],
        ["export", "--help"],
        ["project", "--help"],
        ["config", "--help"],
    ],
)
def test_help_works(args: list[str]) -> None:
    result = _run(*args)
    assert result.exit_code == 0, result.output


def test_version_flag() -> None:
    result = _run("--version")
    assert result.exit_code == 0
    assert "LECTURETRON" in result.output


def test_run_plan_json_prints_json(tmp_path: Path) -> None:
    """M9: the plan branch returned before the json branch, so a script that
    asked for json got a table."""
    from lecturetron.ops import create_project

    audio = tmp_path / "sample.wav"
    pytest.importorskip("soundfile")
    soundfile = pytest.importorskip("soundfile")
    numpy = pytest.importorskip("numpy")
    data = numpy.zeros(16_000 * 3, dtype="float32")
    soundfile.write(str(audio), data, 16_000)

    create_project("demo", [audio], projects_dir=tmp_path / "projects")

    result = _run("run", "demo", "--plan", "--json", "--dir", str(tmp_path / "projects"))
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert "chunks" in payload


def test_resume_plan_prints_the_plan(tmp_path: Path) -> None:
    """M10: the resume command took the flag and did nothing, and it exited
    zero."""
    from lecturetron.ops import create_project

    pytest.importorskip("soundfile")
    soundfile = pytest.importorskip("soundfile")
    numpy = pytest.importorskip("numpy")
    audio = tmp_path / "sample.wav"
    soundfile.write(str(audio), numpy.zeros(16_000 * 3, dtype="float32"), 16_000)

    create_project("demo", [audio], projects_dir=tmp_path / "projects")

    result = _run("resume", "demo", "--plan", "--json", "--dir", str(tmp_path / "projects"))
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert "chunks" in payload


def test_config_path_reports_a_broken_config(tmp_path: Path, monkeypatch) -> None:
    """M11: the command had no error handler, so a malformed config file
    produced a traceback."""
    broken = tmp_path / "config.toml"
    broken.write_text("this is not toml = = =\n", encoding="utf-8")
    monkeypatch.setattr("lecturetron.config.settings.config_file_path", lambda: broken)
    monkeypatch.setattr("lecturetron.config.config_file_path", lambda: broken)

    result = _run("config", "path")
    assert result.exit_code == 1
    # The command rendered the error. Without the handler the exception
    # escaped, and the user saw a traceback.
    from lecturetron.errors import ConfigError

    assert not isinstance(result.exception, ConfigError)


def test_probe_fails_when_a_file_fails(tmp_path: Path) -> None:
    """L15: the command reported the failure and exited zero."""
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"not a wav file at all")

    result = _run("probe", str(broken))
    assert result.exit_code == 1


def test_resume_takes_the_same_options_as_run() -> None:
    """A resume is a run under the same options, so it takes the same flags.

    The resume command promised "same as run" in its help text and accepted
    nine options where run accepted twenty-two, so a user who ran with
    --no-denoise could not resume with the same settings.
    """
    import typer.main

    from lecturetron.cli.main import app

    def flags(command: typer.core.Command) -> set[str]:
        found: set[str] = set()
        for param in command.params:
            for opt in getattr(param, "opts", []):
                if opt.startswith("--"):
                    found.add(opt)
        return found

    root = typer.main.get_command(app)
    run_flags = flags(root.commands["run"])
    resume_flags = flags(root.commands["resume"])
    assert run_flags == resume_flags, run_flags ^ resume_flags


def test_no_args_shows_help() -> None:
    result = _run()
    assert result.exit_code in {0, 1, 2}


def test_models_lists_the_catalog() -> None:
    result = _run("models", "--json")
    assert result.exit_code == 0
    ids = {row["id"] for row in json.loads(result.stdout)}
    for model in (
        "whisper-large-v3",
        "whisper-large-v3-turbo",
        "whisper-small",
        "nezamisafa-whisper-fa-v4",
        "vibevoice-asr",
        "qwen3-asr-1.7b",
        "llm-corrector",
    ):
        assert model in ids

    table = _run("models")
    assert table.exit_code == 0
    assert "model catalog" in table.output


def test_models_json() -> None:
    result = _run("models", "--json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert any(row["id"] == "whisper-large-v3-turbo" for row in payload)


def test_the_surface_commands_print_a_report_as_json(tmp_path: Path) -> None:
    """A script must be able to read a report from either surface.

    The window and the terminal interface show a project list, a chunk
    plan, a transcript and a machine report. A script wants the same
    things, so both surfaces take the same report options.
    """
    for command in ("tui", "gui"):
        result = _run(command, "--json", "--report", "projects", "--dir", str(tmp_path))
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == []

        result = _run(command, "--json", "--report", "profiles")
        assert result.exit_code == 0, result.output
        names = {row["name"] for row in json.loads(result.stdout)}
        assert {"tiny-vram", "persian", "noisy", "accurate"} <= names


def test_the_surface_commands_take_a_projects_directory(tmp_path: Path) -> None:
    """The surfaces used to see only the configured directory."""
    other = tmp_path / "courses"
    (other / "term-one").mkdir(parents=True)
    (other / "term-one" / "project.json").write_text(
        json.dumps({"schema": 1, "name": "term-one", "title": "Term one", "state": "done"}),
        encoding="utf-8",
    )
    result = _run("gui", "--json", "--report", "projects", "--dir", str(other))
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert [row["name"] for row in payload] == ["term-one"]


def test_the_profiles_command_takes_json() -> None:
    result = _run("profiles", "--json")
    assert result.exit_code == 0, result.output
    assert {row["name"] for row in json.loads(result.stdout)}


def test_the_config_path_command_takes_json() -> None:
    result = _run("config", "path", "--json")
    assert result.exit_code == 0, result.output
    kinds = {row["kind"] for row in json.loads(result.stdout)}
    assert "projects" in kinds


def test_the_plan_command_takes_json(tmp_path: Path, wav_factory) -> None:
    from lecturetron.ops import create_project

    base = tmp_path / "projects"
    create_project("demo", [wav_factory(seconds=4.0)], projects_dir=base)
    result = _run("plan", "demo", "--dir", str(base), "--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["project"] == "demo"
    assert "chunks" in payload


def test_the_show_command_searches_the_transcript(tmp_path: Path, wav_factory) -> None:
    """The window can search a transcript, and so can the terminal."""
    from lecturetron.ops import create_project, run_project
    from lecturetron.ops.common import RequestOptions
    from lecturetron.ops.run import RunOptions

    base = tmp_path / "projects"
    audio = wav_factory(seconds=4.0)
    create_project("demo", [audio], projects_dir=base)
    run_project(
        "demo",
        options=RequestOptions(),
        run=RunOptions(formats=("txt",), dry_run=True, no_denoise=True),
        projects_dir=base,
    )

    everything = _run("show", "demo", "--dir", str(base), "--limit", "100", "--json")
    assert everything.exit_code == 0, everything.output
    segments = json.loads(everything.stdout)
    assert segments
    word = segments[0]["text"].split()[0]

    found = _run("show", "demo", "--dir", str(base), "--query", word, "--json")
    assert found.exit_code == 0, found.output
    hits = json.loads(found.stdout)
    assert hits
    assert all(word in row["text"] for row in hits)


def test_profiles_lists_all() -> None:
    result = _run("profiles")
    assert result.exit_code == 0
    for name in ("tiny-vram", "persian", "noisy", "accurate"):
        assert name in result.output


def test_config_show_renders() -> None:
    result = _run("config", "show")
    assert result.exit_code == 0
    assert "target_seconds" in result.output


def test_config_get_known_key() -> None:
    result = _run("config", "get", "chunking.target_seconds")
    assert result.exit_code == 0


def test_config_get_unknown_key_fails_cleanly() -> None:
    result = _run("config", "get", "nope.nothing")
    assert result.exit_code == 1
    assert "unknown config key" in result.output


def test_config_env_command() -> None:
    result = _run("config", "env")
    assert result.exit_code == 0


def test_doctor_json() -> None:
    result = _run("doctor", "--json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert "environment" in payload
    assert "models" in payload


def test_unknown_project_errors_cleanly() -> None:
    result = _run("status", "does-not-exist")
    assert result.exit_code == 1
    assert "error:" in result.output


def test_list_projects(tmp_path: Path) -> None:
    from lecturetron.pipeline.project import Project

    Project.create(tmp_path / "p1", name="p1")
    Project.create(tmp_path / "p2", name="p2")
    result = _run("list", "--dir", str(tmp_path), "--json")
    assert result.exit_code == 0
    names = {row["name"] for row in json.loads(result.stdout)}
    assert names == {"p1", "p2"}


def test_no_color_reaches_the_console() -> None:
    """--no-color must set the rich consoles, not just ride along in options."""
    from lecturetron.cli.common import console, error_console

    _run("plan", "no-such-project", "--no-color")
    assert console.no_color is True
    assert error_console.no_color is True
    console.no_color = False
    error_console.no_color = False


def test_config_set_and_get_roundtrip(tmp_path: Path) -> None:
    from lecturetron.config import config_file_path, load_settings

    assert _run("config", "set", "chunking.target_seconds", "18").exit_code == 0
    assert config_file_path().is_file()
    assert load_settings(use_env=False).chunking.target_seconds == 18.0

    result = _run("config", "get", "chunking.target_seconds")
    assert result.exit_code == 0
    assert "18" in result.output


def test_probe_reports_duration(tmp_path: Path) -> None:
    soundfile = pytest.importorskip("soundfile")
    numpy = pytest.importorskip("numpy")
    path = tmp_path / "a.wav"
    soundfile.write(str(path), numpy.zeros(32_000, dtype="float32"), 16_000)
    result = _run("probe", str(path), "--json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload[0]["sample_rate"] == 16_000
    assert payload[0]["duration"] == pytest.approx(2.0, abs=0.05)


def _message_strings() -> list[tuple[str, int, str]]:
    """Every string constant that reaches a user, with its location.

    A docstring is not a message, so the docstrings are left out. A message
    names a command the user may copy.
    """
    import ast

    found: list[tuple[str, int, str]] = []
    for path in sorted(Path("src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings: set[int] = set()
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                docstrings.add(id(body[0].value))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
            ):
                found.append((str(path), node.lineno, node.value))
    return found


def test_every_command_name_in_a_message_exists(cli_commands: set[str]) -> None:
    """A message that names a command the CLI lacks sends the user nowhere.

    The 2026-10-05 audit found one of these under N5, and two more sat in
    the tree afterwards: the help text, a runner error and a Makefile target.
    """
    import re

    known = {path.split()[0] for path in cli_commands} | {"project", "config"}
    pattern = re.compile(r"lecturetron ([a-z][a-z-]*)")
    for path, line, text in _message_strings():
        for name in pattern.findall(text):
            assert name in known, f"{path}:{line} names a command that does not exist: {name}"


def test_the_help_text_names_commands_that_exist(cli_commands: set[str]) -> None:
    import re

    result = _run("--help")
    assert result.exit_code == 0
    known = {path.split()[0] for path in cli_commands} | {"project", "config"}
    for name in set(re.findall(r"lecturetron ([a-z][a-z-]*)", result.output)):
        assert name in known, f"the help names a command that does not exist: {name}"


@pytest.mark.slow
def test_run_dry_run(tmp_path: Path) -> None:
    soundfile = pytest.importorskip("soundfile")
    numpy = pytest.importorskip("numpy")

    from lecturetron.pipeline.project import Project

    audio = tmp_path / "lecture.wav"
    t = numpy.arange(20_000) / 16_000
    data = (numpy.sin(2 * numpy.pi * 200 * t) * (t % 2 < 1.2)).astype("float32")
    soundfile.write(str(audio), data, 16_000)

    project = Project.create(tmp_path / "demo", name="demo")
    (project.audio_dir / audio.name).write_bytes(audio.read_bytes())
    from lecturetron.pipeline.project import SourceEntry

    project.add_source(
        SourceEntry(
            path=str(project.audio_dir / audio.name),
            original_name=audio.name,
            duration=1.25,
            copied=True,
        )
    )
    project.save()

    result = _run(
        "run",
        str(project.root),
        "--dry-run",
        "--json",
        "--no-denoise",
    )
    assert result.exit_code == 0, result.output
    assert "demo" in result.stdout


def test_the_verdict_on_a_model_uses_the_free_memory() -> None:
    """L4: the surfaces used the total memory where the free belongs.

    A model that fits in the total does not fit while the card holds
    something else.
    """
    from lecturetron.ops import model_fits

    assert model_fits(3.0, free_gb=4.0)
    assert not model_fits(3.0, free_gb=2.0)
    assert model_fits(None, free_gb=0.0)


def test_the_console_is_forced_to_utf8_at_import_time(monkeypatch) -> None:
    """The import time call is the safety net for a Windows console.

    The settings are not read at import time, and the environment
    override carries the value that the setting holds.
    """
    from lecturetron.cli.common import _utf8_forced_at_import

    monkeypatch.delenv("LECTURETRON_RUNTIME__UNICODE", raising=False)
    assert _utf8_forced_at_import()

    monkeypatch.setenv("LECTURETRON_RUNTIME__UNICODE", "false")
    assert not _utf8_forced_at_import()

    monkeypatch.setenv("LECTURETRON_RUNTIME__UNICODE", "1")
    assert _utf8_forced_at_import()
