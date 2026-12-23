"""Export history and file actions for the workspace export center."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from lecturetron.ops.common import open_project
from lecturetron.ops.transcripts import ExportResult, export_transcript

__all__ = [
    "copy_export_path",
    "export_history",
    "export_range",
    "open_export_folder",
    "reveal_export",
]


def export_history(
    name: str, *, projects_dir: Path | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    project = open_project(name, projects_dir=projects_dir)
    records = list(reversed(project.export_records))
    if project.db_path.is_file():
        from lecturetron.pipeline.store import open_store

        with open_store(project.db_path) as store:
            records.extend(store.recent_exports(limit))
    return records[:limit]


def export_range(
    name: str,
    *,
    settings: Any,
    start: float = 0.0,
    end: float | None = None,
    revision_id: str | None = None,
    formats: list[str] | None = None,
    out: Path | None = None,
    projects_dir: Path | None = None,
    **kwargs: Any,
) -> ExportResult:
    return export_transcript(
        name,
        settings=settings,
        formats=formats,
        out=out,
        start=start,
        end=end,
        revision_id=revision_id,
        projects_dir=projects_dir,
        **kwargs,
    )


def open_export_folder(name: str, *, projects_dir: Path | None = None) -> Path:
    project = open_project(name, projects_dir=projects_dir)
    project.exports_dir.mkdir(parents=True, exist_ok=True)
    _open_path(project.exports_dir)
    return project.exports_dir


def reveal_export(path: str | Path) -> Path:
    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(target)
    _open_path(target.parent, target)
    return target


def copy_export_path(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve())


def _open_path(folder: Path, target: Path | None = None) -> None:
    if os.name == "nt":
        if target is not None:
            subprocess.Popen(["explorer", "/select,", str(target)])
        else:
            os.startfile(str(folder))  # type: ignore[attr-defined]
    elif shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(folder)])
