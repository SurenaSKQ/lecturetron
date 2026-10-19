"""PyQt desktop GUI.

The package mirrors the TUI: nothing is imported from PyQt at module level,
so lecturetron without the gui extra never pays for it. Only build_window and
launch import PyQt, and build_window is the single place that assembles the
window from the parts in main_window, dialogs, views, audio and worker.

Every command routes through lecturetron.ops, the same layer the CLI and the
TUI use, so the GUI reaches feature parity with both without duplicating a
line of behaviour.
"""

from __future__ import annotations

from typing import Any

from lecturetron.logging_setup import get_logger

__all__ = ["build_window", "launch"]

log = get_logger(__name__)

_EXTRA_HINT = "the GUI needs `pip install 'lecturetron[gui]'` (PyQt6)"


def _require_pyqt() -> None:
    try:
        import PyQt6.QtWidgets  # noqa: F401
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(_EXTRA_HINT) from exc


def build_window(project_name: str | None = None) -> Any:
    """Build the main window, importing PyQt lazily."""
    _require_pyqt()
    from lecturetron.gui.main_window import LectureTronWindow

    return LectureTronWindow(project_name=project_name)


def launch(project_name: str | None = None) -> int:
    """Open the window and run the Qt event loop, returning its exit code."""
    _require_pyqt()
    import sys

    from PyQt6.QtWidgets import QApplication

    from lecturetron.gui.main_window import LectureTronWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = LectureTronWindow(project_name=project_name)
    window.resize(1180, 760)
    window.show()
    return int(app.exec())
