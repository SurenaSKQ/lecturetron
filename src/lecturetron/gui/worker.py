"""Background work for the GUI.

A transcription of a three-hour lecture takes hours, so every long call runs
on a QThread and reports through signals. Qt delivers a signal on the GUI
thread, which is the only thread allowed to touch a widget, so the worker
never holds a reference to the window: it emits plain values.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from lecturetron.errors import LectureTronError
from lecturetron.logging_setup import get_logger
from lecturetron.pipeline.runner import ProgressReporter

__all__ = ["BackgroundTask", "SignalReporter"]

log = get_logger(__name__)

Target = Callable[[], Any]


class BackgroundTask(QThread):
    """Run one ops call off the GUI thread and report its outcome.

    The target is a plain attribute so a caller that needs a reporter, which
    must reference the task that carries the signals, can fill it in after
    the task exists.
    """

    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)
    phase = pyqtSignal(str)
    chunk = pyqtSignal(str, str, float)

    def __init__(self, target: Target, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.target = target

    def run(self) -> None:
        try:
            result = self.target()
        except KeyboardInterrupt:
            self.failed.emit("interrupted: progress is saved, rerun to resume")
        except LectureTronError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            log.error("the background task failed", exc_info=True)
            self.failed.emit(str(exc))
        else:
            self.succeeded.emit(result)


class SignalReporter(ProgressReporter):
    """Pipeline progress as Qt signals."""

    def __init__(self, task: BackgroundTask) -> None:
        self._task = task

    def on_start(self, plan: Any, *, model_id: str, device: str) -> None:
        self._task.phase.emit(f"{plan.describe()} | {model_id} on {device}")

    def on_chunk(self, chunk: Any, result: Any) -> None:
        first = result.segments[0].text[:60] if result.segments else ""
        state = "cached" if result.cached else "transcribed"
        speed = float(result.realtime_factor or 0.0)
        self._task.chunk.emit(f"{chunk.core.start / 60:.1f}m", state, speed)
        if first:
            self._task.phase.emit(first)

    def on_phase(self, phase: str, message: str = "") -> None:
        text = f"{phase}: {message}" if message else phase
        self._task.phase.emit(text)

    def on_finish(self, summary: Any) -> None:
        self._task.phase.emit(summary.line())

    def on_error(self, exc: BaseException) -> None:
        self._task.phase.emit(f"error: {exc}")
