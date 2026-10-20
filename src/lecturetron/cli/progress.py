"""Rich progress reporter for the CLI."""

from __future__ import annotations

import time
from typing import Any

from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from lecturetron.cli.common import console
from lecturetron.logging_setup import get_logger
from lecturetron.pipeline.runner import ProgressReporter, RunSummary
from lecturetron.pipeline.store import ChunkResult
from lecturetron.types import ChunkPlan, PlannedChunk

__all__ = ["RichReporter"]

log = get_logger(__name__)

PHASE_LABEL = {
    "prepare": "Preparing audio",
    "plan": "Detecting speech & planning chunks",
    "transcribe": "Transcribing",
    "postprocess": "Post-processing",
    "export": "Exporting",
}


class RichReporter(ProgressReporter):
    """Live two-panel display: progress bars plus a scrolling chunk log."""

    def __init__(self, *, enabled: bool = True, recent: int = 8) -> None:
        self.enabled = enabled
        self.recent = recent
        self._progress: Progress | None = None
        self._task: Any = None
        self._live: Any = None
        self._log: Table | None = None
        self._rows: list[tuple[Text, Text, Text]] = []
        self._started = time.perf_counter()
        self._audio_done = 0.0
        self._audio_total = 0.0

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> RichReporter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def on_start(self, plan: ChunkPlan, *, model_id: str, device: str) -> None:
        if not self.enabled:
            return
        from rich.live import Live

        self._audio_total = plan.total_audio_seconds
        self._progress = Progress(
            SpinnerColumn(style="cyan"),
            TextColumn("[bold]{task.description}[/]"),
            BarColumn(bar_width=28),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=True,
            auto_refresh=True,
        )
        self._task = self._progress.add_task(
            f"Transcribing with {model_id} on {device}", total=len(plan)
        )
        self._log = Table.grid(padding=(0, 1))
        self._live = Live(
            self._render(),
            console=console,
            refresh_per_second=8,
            transient=True,
            screen=False,
        )
        self._live.__enter__()

    # -- events ------------------------------------------------------------
    def on_phase(self, phase: str, message: str = "") -> None:
        if not self.enabled:
            return
        label = PHASE_LABEL.get(phase, phase)
        if message:
            log.info("%s: %s", label.lower(), message)
        if self._progress is not None and self._task is not None and phase in {"prepare", "plan"}:
            self._progress.update(self._task, description=label)

    def on_chunk(self, chunk: PlannedChunk, result: ChunkResult) -> None:
        if not self.enabled:
            return
        self._audio_done += result.audio_seconds
        rtf = result.realtime_factor
        speed = f"{rtf:.1f}x" if rtf else "-"
        if result.cached:
            status = Text("cached", style="dim")
        else:
            status = Text(speed, style="green" if (rtf or 0) > 1 else "yellow")

        first = result.segments[0].text[:58] if result.segments else ""
        self._rows.append(
            (
                Text(f"{chunk.core.start / 60:.1f}m", style="dim"),
                status,
                Text(first, style="white"),
            )
        )
        self._rows = self._rows[-self.recent :]
        if self._progress is not None and self._task is not None:
            self._progress.advance(self._task)
        if self._live is not None:
            self._live.update(self._render(), refresh=True)

    def on_chunk_failed(self, chunk: PlannedChunk, exc: BaseException | None = None) -> None:
        """A chunk that failed. The run carries on, and the reader sees it."""
        if not self.enabled:
            return
        self._audio_done += chunk.audio.duration
        self._rows.append(
            (
                Text(f"{chunk.core.start / 60:.1f}m", style="dim"),
                Text("failed", style="red"),
                Text(str(exc)[:58] if exc else "", style="dim"),
            )
        )
        self._rows = self._rows[-self.recent :]
        if self._progress is not None and self._task is not None:
            self._progress.advance(self._task)
        if self._live is not None:
            self._live.update(self._render(), refresh=True)

    def on_finish(self, summary: RunSummary) -> None:
        self.close()
        console.print(f"[bold green]done[/] {summary.line()}")
        for note in summary.notes:
            console.print(f"  [dim]{note}[/]")
        for path in summary.exports:
            console.print(f"  [cyan]->[/] {path}")

    def on_error(self, exc: BaseException) -> None:
        self.close()

    def close(self) -> None:
        live = getattr(self, "_live", None)
        if live is not None:
            live.__exit__(None, None, None)
            self._live = None
        self._progress = None
        self._task = None

    # -- rendering ---------------------------------------------------------
    def _render(self) -> Any:
        from rich.console import Group

        parts: list[Any] = []
        if self._progress is not None:
            parts.append(self._progress)
        if self._rows:
            table = Table.grid(padding=(0, 2))
            table.add_column(style="dim")
            table.add_column(width=8)
            table.add_column(overflow="ellipsis", no_wrap=True)
            for row in self._rows:
                table.add_row(*row)
            parts.append(table)
        return Group(*parts)
