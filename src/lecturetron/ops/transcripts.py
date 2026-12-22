"""Reading a finished transcript and re-exporting it."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from lecturetron.config.settings import Settings
from lecturetron.errors import LectureTronError
from lecturetron.logging_setup import get_logger
from lecturetron.ops.common import open_project
from lecturetron.pipeline.project import Project, utcnow
from lecturetron.types import Segment, stable_segment_id

log = get_logger(__name__)

__all__ = [
    "ExportResult",
    "TranscriptWindow",
    "export_transcript",
    "load_segments",
    "transcript_window",
]


@dataclass(slots=True)
class TranscriptWindow:
    """A bounded slice of a transcript, plus how much was left out."""

    project: str
    source: Path
    from_final: bool
    segments: list[Segment] = field(default_factory=list)
    total_matches: int = 0
    limit: int = 30

    @property
    def has_more(self) -> bool:
        return self.total_matches > len(self.segments)


@dataclass(slots=True)
class ExportResult:
    """Files an export wrote, or would write on a dry run."""

    project: str
    paths: list[Path] = field(default_factory=list)
    formats: list[str] = field(default_factory=list)
    segment_count: int = 0
    dry_run: bool = False
    revision_id: str = "engine"
    start: float = 0.0
    end: float | None = None


def load_segments(source: Path) -> list[Segment]:
    """Read a transcript json into segments, ignoring its metadata."""
    _payload, segments = load_transcript(source)
    return segments


def load_transcript(source: Path) -> tuple[dict[str, Any], list[Segment]]:
    """Read a transcript json once, returning its metadata and its segments.

    The metadata carries the model that produced the text, which every
    exporter writes into its front matter. A three-hour transcript runs to
    several megabytes, so the file is read once rather than twice.
    """
    try:
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"could not read transcript {source}: {exc}"
        raise LectureTronError(msg) from exc
    if not isinstance(payload, dict):
        msg = f"transcript at {source} is not a JSON object"
        raise LectureTronError(msg)
    segments = [
        segment.model_copy(update={"id": stable_segment_id(segment, index)})
        for index, segment in enumerate(
            Segment.model_validate(item) for item in payload.get("segments", [])
        )
    ]
    return payload, segments


def transcript_window(
    name: str,
    *,
    projects_dir: Path | None = None,
    start: float = 0.0,
    end: float | None = None,
    limit: int = 30,
    query: str = "",
) -> TranscriptWindow:
    """A page of the transcript, bounded by start and end in seconds.

    A query narrows the page to the segments whose text holds it. The
    search lives here rather than in a surface, so the terminal, the
    window and a script all find the same segments.
    """
    project = open_project(name, projects_dir=projects_dir)
    source = project.final_transcript()
    from_final = True
    if not source.is_file():
        source = project.raw_transcript()
        from_final = False
    if not source.is_file():
        msg = "no transcript yet"
        raise LectureTronError(msg)

    segments = load_segments(source)
    windowed = [
        segment
        for segment in segments
        if segment.end >= start and (end is None or segment.start <= end)
    ]
    needle = query.strip().casefold()
    if needle:
        windowed = [segment for segment in windowed if needle in segment.text.casefold()]
    return TranscriptWindow(
        project=project.name,
        source=source,
        from_final=from_final,
        segments=windowed[:limit],
        total_matches=len(windowed),
        limit=limit,
    )


def export_transcript(
    name: str,
    *,
    settings: Settings,
    formats: list[str] | None = None,
    out: Path | None = None,
    input_path: Path | None = None,
    dry_run: bool = False,
    projects_dir: Path | None = None,
    revision_id: str | None = None,
    start: float = 0.0,
    end: float | None = None,
) -> ExportResult:
    """Write txt / srt / vtt / md / json / csv / docx from a finished transcript."""
    from lecturetron.export import ExportContext, write_all

    project: Project = open_project(name, projects_dir=projects_dir)
    chosen_revision = revision_id or "engine"
    if revision_id:
        from lecturetron.ops.revisions import load_revision

        snapshot = load_revision(name, revision_id, projects_dir=projects_dir)
        payload = {"meta": {"revision": revision_id, "model": None}}
        segments = snapshot.segments
        source = project.revisions_dir / f"{revision_id}.json"
    else:
        source = Path(input_path) if input_path else project.final_transcript()
        if not source.is_file():
            source = project.raw_transcript()
    if not source.is_file():
        msg = f"no transcript at {source}; run the project first"
        raise LectureTronError(msg)

    if not revision_id:
        payload, segments = load_transcript(source)
    if start or end is not None:
        segments = [s for s in segments if s.end >= start and (end is None or s.start <= end)]
    if not segments:
        msg = "transcript contains no segments"
        raise LectureTronError(msg)

    chosen = (
        [f.strip() for f in formats if f.strip()]
        if formats
        else list(settings.export.default_formats)
    )
    if dry_run:
        return ExportResult(
            project=project.name,
            formats=chosen,
            segment_count=len(segments),
            dry_run=True,
            revision_id=chosen_revision,
            start=start,
            end=end,
        )

    ctx = ExportContext(
        project_name=project.name,
        title=project.title,
        language=project.language,
        model=(payload.get("meta") or {}).get("model"),
        created_at=utcnow(),
        duration=max(s.end for s in segments),
        captions=settings.export,
    )
    paths = write_all(segments, out or project.exports_dir, ctx, chosen)
    project._manifest.setdefault("exports", []).append(
        {
            "id": uuid4().hex[:12],
            "revision_id": chosen_revision,
            "created_at": utcnow(),
            "paths": [str(path) for path in paths],
            "formats": chosen,
            "start": start,
            "end": end,
            "segment_count": len(segments),
        }
    )
    project.append_event({"type": "export.created", "at": utcnow(), "revision_id": chosen_revision})
    return ExportResult(
        project=project.name,
        paths=list(paths),
        formats=chosen,
        segment_count=len(segments),
        revision_id=chosen_revision,
        start=start,
        end=end,
    )
