"""The reports the surfaces render, in a shape a script can read.

The window and the terminal interface show a project list, a chunk plan, a
transcript, a machine report and a catalog. A script wants the same things
from whichever surface it starts, so the payloads live in ops and the
surfaces and the terminal all read them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lecturetron.errors import LectureTronError
from lecturetron.ops import REPORTS, report_names, report_payload
from lecturetron.ops.common import projects_root_label


def test_every_report_has_a_name() -> None:
    assert set(report_names()) == set(REPORTS)
    assert "projects" in REPORTS
    assert "doctor" in REPORTS


def test_an_unknown_report_is_reported(tmp_path: Path) -> None:
    with pytest.raises(LectureTronError, match="unknown report"):
        report_payload("nonsense", projects_dir=tmp_path / "projects")


def test_the_projects_report_lists_the_projects(tmp_path: Path) -> None:
    base = tmp_path / "projects"
    base.mkdir()
    payload = report_payload("projects", projects_dir=base)
    assert payload == []


def test_the_auto_report_follows_the_project(tmp_path: Path) -> None:
    """No project means the list, and a project means its details."""
    base = tmp_path / "projects"
    base.mkdir()
    assert report_payload("auto", projects_dir=base) == []

    with pytest.raises(LectureTronError, match="needs a project"):
        report_payload("info", projects_dir=base)


def test_the_doctor_report_is_a_dict() -> None:
    payload = report_payload("doctor")
    assert isinstance(payload, dict)
    assert "checks" in payload
    assert "models" in payload
    # It must survive a round trip through JSON.
    assert json.loads(json.dumps(payload, default=str))["checks"]


def test_the_models_report_is_a_list_of_dicts() -> None:
    payload = report_payload("models")
    assert isinstance(payload, list)
    assert payload
    assert "id" in payload[0]


def test_the_variants_report_has_the_rows() -> None:
    payload = report_payload("variants")
    assert isinstance(payload, list)
    assert payload
    assert "model" in payload[0]
    assert "variant" in payload[0]


def test_the_profiles_report_names_every_profile() -> None:
    payload = report_payload("profiles")
    names = {row["name"] for row in payload}
    assert {"tiny-vram", "persian", "noisy", "accurate"} <= names
    assert all(row["description"] for row in payload)


def test_the_projects_root_label_is_short() -> None:
    """A sidebar is narrow, but the reader needs to know what was looked at."""
    from lecturetron.config.settings import Paths, Settings

    settings = Settings(paths=Paths(projects_dir=Path("/data/courses/term-one/projects")))
    label = projects_root_label(settings)
    assert "term-one" in label
    assert len(label) < len(str(settings.paths.projects_root))

    full = projects_root_label(settings, full=True)
    assert full == str(settings.paths.projects_root)
