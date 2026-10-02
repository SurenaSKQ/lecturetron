"""Textual TUI skeleton.

Terminal-first is the project's premise, so the TUI is a first-class surface
rather than an afterthought: browse projects, inspect the chunk plan, watch a run
with live transcript streaming, and read the transcript with keyboard
navigation.

Requires the ``tui`` extra. The module imports nothing at import time so the rest
of the CLI keeps working without textual installed.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from lecturetron import __app_name__, __version__
from lecturetron.logging_setup import get_logger

__all__ = ["PROJECT_CSS", "LectureTronApp", "RunLog", "TranscriptView"]

log = get_logger(__name__)

PROJECT_CSS = """
Screen { background: $surface; }
#sidebar { width: 34; dock: left; border-right: solid $panel; }
#sidebar-title { text-style: bold; color: $accent; padding: 1 1 0 1; }
#status { dock: bottom; height: 1; color: $text-muted; padding: 0 1; }
ListItem { padding: 0 1; }
ListItem.--selected { background: $accent 30%; }
#transcript { padding: 0 1; }
#plan-table { height: 1fr; }
#detail { height: auto; max-height: 12; border-top: solid $panel; padding: 0 1; }
.phase { color: $accent; }
.chunk { color: $text-muted; }
.cached { color: $warning; }
.error { color: $error; }
"""


def _textual() -> Any:
    try:
        import textual
    except ImportError:  # pragma: no cover
        msg = "the TUI needs `pip install 'lecturetron[tui]'`"
        raise ImportError(msg) from None
    return textual


def LectureTronApp(project_name: str | None = None) -> Any:
    """Build the Textual app. Imported lazily so textual stays optional."""
    from lecturetron.tui import build_app

    return build_app(project_name=project_name)


class TranscriptView:
    """Plain-text renderer shared by the TUI and the CLI.

    Kept free of textual imports so it can be unit tested.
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

    return load_settings().paths.projects_dir
