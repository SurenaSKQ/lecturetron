"""Textual TUI: browse projects, inspect the chunk plan, watch a run, read the transcript.

The terminal is the project's premise, so the TUI is a first-class surface.
Every command the CLI offers lives here too, through lecturetron.ops. This
module holds the parts that must work without textual installed, so the rest
of the CLI keeps importing it and the unit tests stay plain. The app class
itself lives in lecturetron.tui.main, which imports textual and which
build_app pulls in lazily.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from lecturetron import __app_name__, __version__
from lecturetron.logging_setup import get_logger

__all__ = [
    "DIALOG_CSS",
    "PROJECT_CSS",
    "LectureTronApp",
    "RunLog",
    "TranscriptView",
    "default_projects_dir",
    "describe_version",
    "parse_path_list",
]

log = get_logger(__name__)

PROJECT_CSS = """
Screen { background: $surface; }
#sidebar { width: 38; dock: left; border-right: solid $panel; }
#sidebar-title { text-style: bold; color: $accent; padding: 1 1 0 1; }
#sidebar-root { color: $text-muted; padding: 0 1 1 1; }
#project-list { height: 1fr; }
#detail { height: auto; max-height: 14; border-top: solid $panel; padding: 0 1; }
#tabs { height: 1fr; }
#status { dock: bottom; height: 1; color: $text-muted; padding: 0 1; }
.phase { color: $accent; }
.chunk { color: $text-muted; }
.cached { color: $warning; }
.error { color: $error; }
DataTable { height: 1fr; }
"""

DIALOG_CSS = """
ModalScreen { align: center middle; }
#dialog {
    width: 84;
    max-width: 95%;
    height: 80%;
    border: round $accent;
    background: $surface;
    padding: 1 2;
}
#dialog-title { text-style: bold; color: $accent; padding-bottom: 1; }
#dialog-body { height: 1fr; }
.form-intro { padding-bottom: 1; }
.form-row { height: auto; padding: 0 0 1 0; }
.form-row Label { padding: 0 1 0 0; }
.form-row Input { width: 1fr; }
.formats-title { padding-bottom: 0; }
#dialog-buttons { height: auto; align-horizontal: right; padding-top: 1; }
#dialog-buttons Button { margin: 0 1 0 0; }
#palette-list { height: 1fr; }
"""


def _textual() -> Any:
    try:
        import textual
    except ImportError:  # pragma: no cover
        msg = "the TUI needs `pip install 'lecturetron[tui]'`"
        raise ImportError(msg) from None
    return textual


def LectureTronApp(project_name: str | None = None) -> Any:
    """Build the Textual app, importing textual lazily so the extra stays optional."""
    from lecturetron.tui import build_app

    return build_app(project_name=project_name)


class TranscriptView:
    """Plain-text renderer shared by the TUI and the CLI.

    Free of textual imports so it can be unit tested.
    """

    @staticmethod
    def render(segments: list[Any], limit: int = 200, start: float = 0.0) -> str:
        lines: list[str] = []
        for segment in segments:
            if segment.end < start:
                continue
            stamp = time.strftime("%H:%M:%S", time.gmtime(segment.start))
            lines.append(f"[dim]{stamp}[/] {segment.text}")
            if len(lines) >= limit:
                break
        return "\n".join(lines) or "[dim]no segments yet[/]"


class RunLog:
    """Ring buffer of run events for the TUI."""

    def __init__(self, capacity: int = 500) -> None:
        self.capacity = capacity
        self.lines: list[tuple[str, str]] = []

    def add(self, kind: str, message: str) -> None:
        self.lines.append((kind, message))
        if len(self.lines) > self.capacity:
            self.lines = self.lines[-self.capacity :]

    def tail(self, count: int = 20) -> list[tuple[str, str]]:
        return self.lines[-count:]

    def __len__(self) -> int:
        return len(self.lines)


def describe_version() -> str:
    return f"{__app_name__} {__version__}"


def default_projects_dir() -> Path:
    from lecturetron.config import load_settings

    return load_settings().paths.projects_root


def parse_path_list(text: str) -> list[Path]:
    """Split a pasted path list on commas, semicolons or newlines.

    Quotes around a path are dropped, because terminals and file managers
    disagree about whether they belong there. An empty field yields no paths.
    """
    cleaned = text.replace("\r", "\n").replace(";", "\n").replace(",", "\n")
    paths: list[Path] = []
    for raw in cleaned.split("\n"):
        candidate = raw.strip().strip('"').strip("'").strip()
        if candidate:
            paths.append(Path(candidate).expanduser())
    return paths
