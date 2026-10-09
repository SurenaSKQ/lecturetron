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
