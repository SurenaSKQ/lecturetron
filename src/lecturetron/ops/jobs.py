"""Run center read models and resumable job commands."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lecturetron.errors import LectureTronError
from lecturetron.ops.common import RequestOptions, open_project
from lecturetron.ops.run import RunOptions, RunOutcome, resume_project, run_project
from lecturetron.pipeline.store import open_store

__all__ = [
    "JobSnapshot",
    "active_run",
    "chunk_diagnostics",
    "job_status",
    "rerun_range",
    "retry_failed_chunks",
    "run_history",
]


@dataclass(slots=True)
class JobSnapshot:
    id: str | int
    state: str
    started_at: float | str | None = None
    finished_at: float | str | None = None
    model_id: str | None = None
    device: str | None = None
    chunks_total: int = 0
    chunks_done: int = 0
    chunks_cached: int = 0
    chunks_failed: int = 0
    audio_seconds: float = 0.0
    elapsed_s: float = 0.0
    realtime_factor: float | None = None
    notes: str = ""
    plan_fingerprint: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _manifest_runs(name: str, projects_dir: Path | None) -> list[JobSnapshot]:
    project = open_project(name, projects_dir=projects_dir)
    return [
        JobSnapshot(
            id=run.id,
            state=run.state.value,
            started_at=run.started_at,
            finished_at=run.finished_at,
            model_id=run.model_id,
            device=run.device,
            chunks_total=run.chunks_total,
            chunks_done=run.chunks_done,
            realtime_factor=run.realtime_factor,
            notes=run.notes,
        )
        for run in project.runs
    ]


def run_history(
    name: str, *, projects_dir: Path | None = None, limit: int = 50
) -> list[JobSnapshot]:
    """Return persisted runs, newest first, with SQLite diagnostics when present."""
    project = open_project(name, projects_dir=projects_dir)
    if project.db_path.is_file():
        with open_store(project.db_path) as store:
            rows = store.recent_runs(limit)
        return [
            JobSnapshot(
                id=row.id,
                state=row.state.value,
                started_at=row.started_at,
                finished_at=row.finished_at,
                model_id=row.model_id,
                device=row.device,
                chunks_total=row.chunks_total,
                chunks_done=row.chunks_done,
                chunks_cached=row.chunks_cached,
                chunks_failed=row.chunks_failed,
                audio_seconds=row.audio_seconds,
                elapsed_s=row.elapsed_s,
                realtime_factor=row.realtime_factor,
                notes=row.notes,
                plan_fingerprint=row.plan_fingerprint,
            )
            for row in rows
        ]
    return list(reversed(_manifest_runs(name, projects_dir)))[:limit]


def job_status(
    name: str, run_id: str | int | None = None, *, projects_dir: Path | None = None
) -> JobSnapshot | None:
    rows = run_history(name, projects_dir=projects_dir, limit=1000)
    if run_id is None:
        return rows[0] if rows else None
    return next((row for row in rows if str(row.id) == str(run_id)), None)


def chunk_diagnostics(
    name: str, run_id: str | int, *, projects_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Return persisted completed-chunk metrics for one run."""
    project = open_project(name, projects_dir=projects_dir)
    if not project.db_path.is_file():
        return []
    run = job_status(name, run_id, projects_dir=projects_dir)
    if run is None:
        return []
    try:
        stored_run_id = int(run.id)
    except (TypeError, ValueError):
        return []
    with open_store(project.db_path) as store:
        return [
            {
                "chunk_id": row.chunk_id,
                "start": row.start_s,
                "end": row.end_s,
                "state": row.state,
                "model_id": row.model_id,
                "device": row.device,
                "segments": row.segments,
                "words": row.words,
                "audio_seconds": row.audio_seconds,
                "elapsed_s": row.elapsed_s,
                "realtime_factor": row.realtime_factor,
                "attempts": row.attempts,
                "cached": row.cached,
                "error": row.error,
            }
            for row in store.run_chunk_diagnostics(stored_run_id)
        ]


def active_run(name: str, *, projects_dir: Path | None = None) -> JobSnapshot | None:
    return next(
        (
            row
            for row in run_history(name, projects_dir=projects_dir)
            if row.state in {"running", "paused", "interrupted"}
        ),
        None,
    )


def retry_failed_chunks(
    name: str,
    *,
    options: RequestOptions | None = None,
    run: RunOptions | None = None,
    projects_dir: Path | None = None,
    **kwargs: Any,
) -> RunOutcome:
    """Resume a run so cached chunks stay intact and failed work is retried."""
    return resume_project(
        name,
        options=options or RequestOptions(),
        run=run or RunOptions(),
        projects_dir=projects_dir,
        **kwargs,
    )


def rerun_range(
    name: str,
    start: float,
    end: float,
    *,
    options: RequestOptions | None = None,
    run: RunOptions | None = None,
    projects_dir: Path | None = None,
    **kwargs: Any,
) -> RunOutcome:
    """Re-transcribe chunks whose core audio intersects the requested range.

    Chunk boundaries remain the unit of work, so a chunk may extend outside
    the selected range. Cached results for all other chunks stay reusable.
    """
    if start < 0 or end <= start:
        msg = f"invalid retranscription range {start:.2f}–{end:.2f} seconds"
        raise LectureTronError(msg)
    outcome = run_project(
        name,
        options=options or RequestOptions(),
        run=run or RunOptions(),
        projects_dir=projects_dir,
        force_range=(start, end),
        **kwargs,
    )
    project = open_project(name, projects_dir=projects_dir)
    project.append_event({"type": "run.range_requested", "start": start, "end": end})
    return outcome
