"""Background work for the GUI.

A transcription of a three-hour lecture takes hours, so every long call runs
on a QThread and reports through signals. Qt delivers a signal on the GUI
thread, which is the only thread allowed to touch a widget, so the worker
never holds a reference to the window: it emits plain values.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from lecturetron.errors import LectureTronError
from lecturetron.logging_setup import get_logger
from lecturetron.pipeline.runner import ProgressReporter
from lecturetron.types import Segment

__all__ = ["BackgroundTask", "ChunkProgress", "RunStarted", "SignalReporter"]

log = get_logger(__name__)

Target = Callable[[], Any]


@dataclass(slots=True)
class RunStarted:
    """What a run told the window when it began.

    The window needs the size of the job to draw a progress bar, and the
    model and the device to say what is running.
    """

    model_id: str
    device: str
    total_chunks: int
    total_seconds: float
    describe: str = ""


@dataclass(slots=True)
class ChunkProgress:
    """One chunk of a run, as the progress view needs it.

    The record carries the segments as well as the timings, so the
    transcript can fill in while the run is still going.
    """

    index: int
    start: float
    end: float
    state: str
    segments: list[Segment] = field(default_factory=list)
    elapsed_s: float = 0.0
    realtime_factor: float = 0.0
    error: str = ""


class BackgroundTask(QThread):
    """Run one ops call off the GUI thread and report its outcome.

    The target is a plain attribute so a caller that needs a reporter, which
    must reference the task that carries the signals, can fill it in after
    the task exists.
    """

    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)
    phase = pyqtSignal(str)
    chunk = pyqtSignal(object)
    chunkFailed = pyqtSignal(object)
    runStarted = pyqtSignal(object)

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
        self._task.runStarted.emit(
            RunStarted(
                model_id=model_id,
                device=device,
                total_chunks=len(plan),
                total_seconds=plan.covered_seconds,
                describe=plan.describe(),
            )
        )
        self._task.phase.emit(f"{plan.describe()} | {model_id} on {device}")

    def on_chunk(self, chunk: Any, result: Any) -> None:
        state = "cached" if result.cached else "transcribed"
        self._task.chunk.emit(
            ChunkProgress(
                index=int(chunk.index),
                start=float(chunk.core.start),
                end=float(chunk.core.end),
                state=state,
                segments=list(result.segments),
                elapsed_s=float(result.elapsed_s),
                realtime_factor=float(result.realtime_factor or 0.0),
            )
        )
        first = result.segments[0].text[:60] if result.segments else ""
        if first:
            self._task.phase.emit(first)

    def on_chunk_failed(self, chunk: Any, exc: BaseException | None = None) -> None:
        self._task.chunkFailed.emit(
            ChunkProgress(
                index=int(chunk.index),
                start=float(chunk.core.start),
                end=float(chunk.core.end),
                state="failed",
                error=str(exc) if exc is not None else "",
            )
        )

    def on_phase(self, phase: str, message: str = "") -> None:
        text = f"{phase}: {message}" if message else phase
        self._task.phase.emit(text)

    def on_finish(self, summary: Any) -> None:
        self._task.phase.emit(summary.line())

    def on_error(self, exc: BaseException) -> None:
        self._task.phase.emit(f"error: {exc}")
