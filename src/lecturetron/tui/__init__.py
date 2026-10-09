"""The Textual application.

Importing this package must stay cheap: it pulls in nothing beyond the
pipeline, so lecturetron tui, doctor and models all start without textual
installed. The app class lives in lecturetron.tui.main, and only build_app
imports it.
"""

from __future__ import annotations

from typing import Any

from lecturetron.logging_setup import get_logger

__all__ = ["build_app"]

log = get_logger(__name__)


def build_app(project_name: str | None = None) -> Any:
    """Import textual lazily and return the app instance."""
    try:
        from lecturetron.tui.main import LectureTronTextualApp
    except ImportError as exc:  # pragma: no cover - optional extra
        msg = "the TUI needs `pip install 'lecturetron[tui]'`"
        raise ImportError(msg) from exc

    return LectureTronTextualApp(project_name=project_name)
