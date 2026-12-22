"""Packaging markers for optional inference dependencies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib


def _project_metadata() -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    with (project_root / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]


def test_faster_whisper_extra_skips_onnx_on_windows_python_315() -> None:
    extras = _project_metadata()["optional-dependencies"]
    requirements = extras["faster-whisper"]

    assert "faster-whisper>=1.0.3; python_version < '3.15'" in requirements
    assert (
        "onnxruntime-gpu>=1.18; platform_system == 'Windows' and python_version < '3.15'"
        in requirements
    )
    assert (
        "onnxruntime>=1.18; platform_system != 'Windows' and python_version < '3.15'"
        in requirements
    )
