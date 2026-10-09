"""Shared pytest fixtures."""

from __future__ import annotations

import math
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_config(tmp_path_factory, monkeypatch):
    """Keep every test out of the real user config and data directories."""
    import lecturetron.config as config_pkg
    from lecturetron.config import settings as settings_mod

    root = tmp_path_factory.mktemp("lecturetron-home")
    fake_config = root / "config.toml"
    monkeypatch.setattr(settings_mod, "config_file_path", lambda: fake_config)
    monkeypatch.setattr(config_pkg, "config_file_path", lambda: fake_config)
    monkeypatch.setenv("LECTURETRON_PATHS__DATA_DIR", str(root / "data"))
    monkeypatch.setenv("LECTURETRON_PATHS__CACHE_DIR", str(root / "cache"))
    monkeypatch.setenv("LECTURETRON_PATHS__CONFIG_DIR", str(root / "config"))
    yield root


@pytest.fixture
def wav_factory(tmp_path: Path):
    """Create small synthetic wav files without needing ffmpeg."""
    soundfile = pytest.importorskip("soundfile")
    numpy = pytest.importorskip("numpy")

    counter = {"n": 0}

    def make(
        seconds: float = 6.0,
        sample_rate: int = 16_000,
        freq: float = 220.0,
        noise: float = 0.02,
        channels: int = 1,
        silence: bool = False,
    ) -> Path:
        counter["n"] += 1
        path = tmp_path / f"sample{counter['n']}.wav"
        n = int(seconds * sample_rate)
        t = numpy.arange(n) / sample_rate
        if silence:
            data = numpy.zeros((n, channels), dtype="float32")
        else:
            envelope = numpy.where((t % 2.0) < 1.2, 1.0, 0.0).astype("float32")
            wave_ = numpy.sin(2 * math.pi * freq * t).astype("float32") * envelope
            rng = numpy.random.default_rng(0)
            data = (wave_[:, None] + noise * rng.normal(size=(n, channels))).astype("float32")
        soundfile.write(str(path), data, sample_rate)
        return path

    return make


@pytest.fixture
def project_factory(tmp_path: Path):
    """Create projects in an isolated directory."""
    from lecturetron.pipeline.project import Project

    root = tmp_path / "projects"

    def make(name: str = "demo", **kwargs):
        return Project.create(root / name, **kwargs)

    return make


@pytest.fixture
def settings(tmp_path: Path):
    from lecturetron.config import Settings

    cfg = Settings()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.cache_dir = tmp_path / "cache"
    cfg.paths.config_dir = tmp_path / "config"
    cfg.paths.projects_dirname = "projects"
    return cfg


@pytest.fixture
def fake_segments():
    from lecturetron.types import Segment, Word

    def build(count: int = 3, start: float = 0.0, step: float = 5.0, text: str = "سلام دنیا"):
        segments = []
        for i in range(count):
            begin = start + i * step
            end = begin + step * 0.8
            words = [
                Word(start=begin, end=begin + step * 0.4, word="سلام"),
                Word(start=begin + step * 0.4, end=end, word="دنیا"),
            ]
            segments.append(
                Segment(
                    id=f"s{i:03d}",
                    start=begin,
                    end=end,
                    text=text,
                    words=words,
                    language="fa",
                )
            )
        return segments

    return build


@pytest.fixture(scope="session")
def cli_commands() -> set[str]:
    """Every CLI command path, read from the Typer app itself.

    A surface test walks this set, so deleting a CLI command or adding one
    fails the parity test instead of drifting away unnoticed. The two
    launcher commands are left out: opening a surface is not something a
    surface does.
    """
    import typer.main

    from lecturetron.cli.main import app

    def walk(command, prefix: tuple[str, ...] = ()) -> set[str]:
        found: set[str] = set()
        for name, sub in getattr(command, "commands", {}).items():
            path = (*prefix, name)
            found.add(" ".join(path))
            found |= walk(sub, path)
        return found

    everything = walk(typer.main.get_command(app))
    return {path for path in everything if path not in {"tui", "gui"}}
