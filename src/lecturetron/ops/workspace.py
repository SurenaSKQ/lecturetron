"""Immutable read models for the project workspace overview."""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
    flagged_segments: int = 0
    unresolved_items: int = 0
    speech_ratio: float | None = None
    activity: tuple[ActivityItem, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def workspace_snapshot(name: str, *, projects_dir: Path | None = None) -> ProjectOverview:
    project = open_project(name, projects_dir=projects_dir)
    source = project.final_transcript() if project.final_transcript().is_file() else project.raw_transcript()
    segments: list[Any] = []
    if source.is_file():
        _meta, segments = load_transcript(source)
    doubtful = sum(1 for segment in segments if (segment.confidence is not None and segment.confidence < 0.5) or any((word.probability or 1.0) < 0.35 for word in segment.words))
    flagged = sum(bool(segment.flags) for segment in segments)
    revisions = list_revisions(name, projects_dir=projects_dir)
    unresolved = 0
    if revisions:
        latest_revision = revisions[-1]
        unresolved = len(set(latest_revision.notes) - set(latest_revision.resolved))
    runs = run_history(name, projects_dir=projects_dir)
    latest = runs[0].as_dict() if runs else None
    active = active_run(name, projects_dir=projects_dir)
    events = [ActivityItem(str(item.get("at", "")), str(item.get("type", "event")), str(item.get("type", "event"))) for item in project.activity_events]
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
        exports=tuple(export_history(name, projects_dir=projects_dir)),
        revisions=tuple(item.as_dict() for item in revisions),
        doubtful_segments=doubtful,
        flagged_segments=flagged,
        unresolved_items=unresolved,
        speech_ratio=None,
        activity=tuple(sorted(events, key=lambda item: item.at, reverse=True)),
    )
