"""Immutable read models for the project workspace overview."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lecturetron.ops.common import open_project
from lecturetron.ops.exports import export_history
from lecturetron.ops.jobs import active_run, run_history
from lecturetron.ops.revisions import list_revisions
from lecturetron.ops.transcripts import load_transcript

__all__ = ["ActivityItem", "ProjectOverview", "workspace_snapshot"]


@dataclass(frozen=True, slots=True)
class ActivityItem:
    at: str
    kind: str
    label: str
    details: str = ""


@dataclass(frozen=True, slots=True)
class ProjectOverview:
    name: str
    title: str
    state: str
    duration: float
    source_count: int
    prepared: bool
    transcript_available: bool
    active_run: dict[str, Any] | None
    latest_run: dict[str, Any] | None
    exports: tuple[dict[str, Any], ...] = ()
    revisions: tuple[dict[str, Any], ...] = ()
    doubtful_segments: int = 0
    low_probability_words: int = 0
    flagged_segments: int = 0
    unresolved_items: int = 0
    speech_ratio: float | None = None
    activity: tuple[ActivityItem, ...] = ()
    sources: tuple[dict[str, Any], ...] = ()
    runs: tuple[dict[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def workspace_snapshot(name: str, *, projects_dir: Path | None = None) -> ProjectOverview:
    project = open_project(name, projects_dir=projects_dir)
    source = (
        project.final_transcript()
        if project.final_transcript().is_file()
        else project.raw_transcript()
    )
    segments: list[Any] = []
    if source.is_file():
        _meta, segments = load_transcript(source)
    doubtful = sum(
        1
        for segment in segments
        if (segment.confidence is not None and segment.confidence < 0.5)
        or any(word.probability is not None and word.probability < 0.35 for word in segment.words)
    )
    low_probability_words = sum(
        1
        for segment in segments
        for word in segment.words
        if word.probability is not None and word.probability < 0.35
    )
    flagged = sum(bool(segment.flags) for segment in segments)
    revisions = list_revisions(name, projects_dir=projects_dir)
    unresolved = 0
    if revisions:
        latest_revision = revisions[-1]
        unresolved = len(set(latest_revision.notes) - set(latest_revision.resolved))
    run_rows = run_history(name, projects_dir=projects_dir)
    runs = tuple(row.as_dict() for row in run_rows)
    latest = runs[0] if runs else None
    active = active_run(name, projects_dir=projects_dir)
    exports = tuple(export_history(name, projects_dir=projects_dir))
    events = _activity_items(project.activity_events, run_rows, exports)
    return ProjectOverview(
        name=project.name,
        title=project.title,
        state=project.state.value,
        duration=project.total_duration,
        source_count=len(project.sources),
        prepared=project.prepared_audio.is_file(),
        transcript_available=source.is_file(),
        active_run=active.as_dict() if active else None,
        latest_run=latest,
        exports=exports,
        revisions=tuple(item.as_dict() for item in revisions),
        doubtful_segments=doubtful,
        low_probability_words=low_probability_words,
        flagged_segments=flagged,
        unresolved_items=unresolved,
        speech_ratio=_transcript_speech_ratio(segments, project.total_duration),
        activity=tuple(sorted(events, key=lambda item: _activity_sort_key(item.at), reverse=True)),
        sources=tuple(
            {
                "name": Path(item.path).name,
                "duration": item.duration,
                "size_bytes": item.size_bytes,
            }
            for item in project.sources
        ),
        runs=runs,
    )


def _activity_items(
    project_events: list[dict[str, Any]], runs: list[Any], exports: tuple[dict[str, Any], ...]
) -> list[ActivityItem]:
    """Combine manifest events with persisted run and export records."""
    labels = {
        "project.created": "Project created",
        "source.added": "Audio source added",
        "revision.created": "Transcript revision created",
        "revision.published": "Transcript revision published",
        "run.range_requested": "Range retranscription requested",
    }
    events = []
    for event in project_events:
        kind = str(event.get("type", "event"))
        # The export record below has richer format and path details.
        if kind == "export.created":
            continue
        details = " · ".join(
            f"{key}: {value}"
            for key, value in event.items()
            if key not in {"type", "at"} and value is not None
        )
        events.append(
            ActivityItem(
                _activity_time(event.get("at")),
                kind,
                labels.get(kind, kind.replace(".", " ")),
                details,
            )
        )
    for run in runs:
        run_data = run.as_dict()
        state = str(run_data.get("state", "unknown"))
        details = " · ".join(
            value
            for value in (
                run_data.get("model_id") or "model unavailable",
                run_data.get("device") or "device unavailable",
                f"{run_data.get('chunks_done', 0)}/{run_data.get('chunks_total', 0)} chunks",
                f"{run_data.get('elapsed_s', 0):.1f}s",
            )
        )
        events.append(
            ActivityItem(
                _activity_time(run_data.get("finished_at") or run_data.get("started_at")),
                "run",
                f"Run {run_data.get('id', '—')} · {state}",
                details,
            )
        )
    for record in exports:
        formats = record.get("formats") or []
        paths = record.get("paths") or record.get("files") or []
        if isinstance(paths, str):
            paths = [paths]
        details = " · ".join(
            value
            for value in (
                f"revision {record.get('revision_id') or 'engine output'}",
                ", ".join(str(item) for item in formats) or None,
                f"{len(paths)} file(s)",
            )
            if value
        )
        events.append(
            ActivityItem(
                _activity_time(record.get("created_at", record.get("at"))),
                "export",
                "Transcript export",
                details,
            )
        )
    return events


def _activity_time(value: Any) -> str:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc).isoformat(timespec="seconds")
    text = str(value or "")
    if not text:
        return ""
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat(timespec="seconds")


def _activity_sort_key(value: str) -> str:
    return value or "0000-00-00T00:00:00+00:00"


def _transcript_speech_ratio(segments: list[Any], duration: float) -> float | None:
    """Estimate speech occupancy from transcript timings without decoding audio."""
    if duration <= 0 or not segments:
        return None
    intervals = [
        (max(0.0, word.start), min(duration, word.end))
        for segment in segments
        for word in segment.words
        if word.end > word.start
    ]
    if not intervals:
        intervals = [
            (max(0.0, segment.start), min(duration, segment.end))
            for segment in segments
            if segment.end > segment.start
        ]
    intervals = sorted((start, end) for start, end in intervals if end > start)
    if not intervals:
        return 0.0
    covered = 0.0
    start, end = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            covered += end - start
            start, end = next_start, next_end
    covered += end - start
    return min(1.0, max(0.0, covered / duration))
