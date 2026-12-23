"""Versioned transcript editing commands shared by every UI surface."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast
from uuid import uuid4

from lecturetron.errors import LectureTronError
from lecturetron.ops.common import open_project
from lecturetron.ops.transcripts import load_transcript
from lecturetron.pipeline.project import Project, utcnow
from lecturetron.types import Segment, stable_segment_id

__all__ = [
    "RevisionRecord",
    "RevisionSnapshot",
    "add_review_note",
    "create_revision",
    "delete_segment",
    "diff_revisions",
    "edit_segment",
    "list_revisions",
    "load_revision",
    "mark_resolved",
    "merge_segments",
    "publish_revision",
    "restore_original",
    "revert_revision",
    "set_review_flag",
    "split_segment",
]


@dataclass(slots=True)
class RevisionRecord:
    id: str
    name: str
    parent_id: str | None
    source_revision: str
    created_at: str
    updated_at: str
    author: str = "user"
    status: str = "draft"
    stale_segments: list[str] = field(default_factory=list)
    notes: dict[str, list[str]] = field(default_factory=dict)
    flags: dict[str, list[str]] = field(default_factory=dict)
    resolved: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> RevisionRecord:
        parent = raw.get("parent_id")
        stale = raw.get("stale_segments")
        notes = raw.get("notes")
        flags = raw.get("flags")
        resolved = raw.get("resolved")
        return cls(
            id=str(raw.get("id", "")),
            name=str(raw.get("name", "")),
            parent_id=str(parent) if parent else None,
            source_revision=str(raw.get("source_revision", "engine")),
            created_at=str(raw.get("created_at", "")),
            updated_at=str(raw.get("updated_at", "")),
            author=str(raw.get("author", "user")),
            status=str(raw.get("status", "draft")),
            stale_segments=[str(item) for item in cast(list[object], stale or [])],
            notes={
                str(k): [str(item) for item in cast(list[object], value)]
                for k, value in cast(dict[object, object], notes or {}).items()
            },
            flags={
                str(k): [str(item) for item in cast(list[object], value)]
                for k, value in cast(dict[object, object], flags or {}).items()
            },
            resolved=[str(item) for item in cast(list[object], resolved or [])],
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "parent_id": self.parent_id,
            "source_revision": self.source_revision,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "author": self.author,
            "status": self.status,
            "stale_segments": list(self.stale_segments),
            "notes": self.notes,
            "flags": self.flags,
            "resolved": list(self.resolved),
        }


@dataclass(slots=True)
class RevisionSnapshot:
    record: RevisionRecord
    segments: list[Segment]

    @property
    def dirty(self) -> bool:
        return self.record.status == "draft"


def _engine_source(project: Project) -> Path:
    source = project.final_transcript()
    if not source.is_file():
        source = project.raw_transcript()
    if not source.is_file():
        raise LectureTronError("no transcript yet")
    return source


def _record(project: Project, revision_id: str) -> RevisionRecord:
    for raw in project.revision_records:
        if str(raw.get("id")) == revision_id:
            return RevisionRecord.from_dict(raw)
    raise LectureTronError(f"unknown transcript revision: {revision_id}")


def _path(project: Project, revision_id: str) -> Path:
    return project.revisions_dir / f"{revision_id}.json"


def _write_snapshot(project: Project, revision: RevisionRecord, segments: list[Segment]) -> None:
    project.revisions_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {"revision": revision.as_dict()},
        "segments": [segment.model_dump(mode="json", exclude_none=True) for segment in segments],
    }
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=project.revisions_dir,
            prefix=f".{revision.id}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, _path(project, revision.id))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _save_record(project: Project, revision: RevisionRecord) -> None:
    records = project._manifest.setdefault("revisions", [])
    for index, raw in enumerate(records):
        if raw.get("id") == revision.id:
            records[index] = revision.as_dict()
            break
    else:
        records.append(revision.as_dict())
    project.save()


def list_revisions(name: str, *, projects_dir: Path | None = None) -> list[RevisionRecord]:
    project = open_project(name, projects_dir=projects_dir)
    return [RevisionRecord.from_dict(raw) for raw in project.revision_records]


def load_revision(
    name: str,
    revision_id: str | None = None,
    *,
    projects_dir: Path | None = None,
) -> RevisionSnapshot:
    project = open_project(name, projects_dir=projects_dir)
    records = [RevisionRecord.from_dict(raw) for raw in project.revision_records]
    if revision_id is None:
        revision_id = records[-1].id if records else "engine"
    if revision_id == "engine":
        _meta, segments = load_transcript(_engine_source(project))
        record = RevisionRecord(
            "engine", "Engine output", None, "engine", "", "", "engine", "immutable"
        )
        return RevisionSnapshot(record, segments)
    found = next((item for item in records if item.id == revision_id), None)
    if found is None:
        raise LectureTronError(f"unknown transcript revision: {revision_id}")
    record = found
    source = _path(project, record.id)
    if not source.is_file():
        raise LectureTronError(f"revision data is missing: {record.id}")
    _meta, segments = load_transcript(source)
    return RevisionSnapshot(record, segments)


def create_revision(
    name: str,
    revision_name: str,
    *,
    source_revision: str | None = None,
    author: str = "user",
    projects_dir: Path | None = None,
) -> RevisionSnapshot:
    project = open_project(name, projects_dir=projects_dir)
    parent = source_revision or (
        project.revision_records[-1].get("id") if project.revision_records else "engine"
    )
    base = load_revision(name, str(parent), projects_dir=projects_dir)
    now = utcnow()
    record = RevisionRecord(
        uuid4().hex[:12],
        revision_name.strip() or "Untitled revision",
        base.record.id,
        base.record.id,
        now,
        now,
        author,
    )
    segments = [
        segment.model_copy(update={"id": stable_segment_id(segment, index)})
        for index, segment in enumerate(base.segments)
    ]
    _write_snapshot(project, record, segments)
    _save_record(project, record)
    project.append_event(
        {"type": "revision.created", "at": now, "revision_id": record.id, "name": record.name}
    )
    return RevisionSnapshot(record, segments)


def _open_edit(
    name: str, revision_id: str, projects_dir: Path | None
) -> tuple[Project, RevisionRecord, list[Segment]]:
    project = open_project(name, projects_dir=projects_dir)
    snapshot = load_revision(name, revision_id, projects_dir=projects_dir)
    if snapshot.record.id == "engine":
        raise LectureTronError("engine output is immutable; create a revision first")
    return project, snapshot.record, snapshot.segments


def _finish(
    project: Project, record: RevisionRecord, segments: list[Segment], event: str
) -> RevisionSnapshot:
    record.updated_at = utcnow()
    _write_snapshot(project, record, segments)
    _save_record(project, record)
    project.append_event(
        {"type": f"revision.{event}", "at": record.updated_at, "revision_id": record.id}
    )
    return RevisionSnapshot(record, segments)


def edit_segment(
    name: str, revision_id: str, segment_id: str, text: str, *, projects_dir: Path | None = None
) -> RevisionSnapshot:
    project, record, segments = _open_edit(name, revision_id, projects_dir)
    for index, segment in enumerate(segments):
        if segment.id == segment_id:
            if segment.text != text:
                segments[index] = segment.model_copy(update={"text": text})
                if segment.words and segment_id not in record.stale_segments:
                    record.stale_segments.append(segment_id)
            return _finish(project, record, segments, "edited")
    raise LectureTronError(f"unknown segment: {segment_id}")


def split_segment(
    name: str,
    revision_id: str,
    segment_id: str,
    *,
    at: float | None = None,
    text: tuple[str, str] | None = None,
    projects_dir: Path | None = None,
) -> RevisionSnapshot:
    project, record, segments = _open_edit(name, revision_id, projects_dir)
    for index, segment in enumerate(segments):
        if segment.id != segment_id:
            continue
        midpoint = at if at is not None else (segment.start + segment.end) / 2
        if not segment.start < midpoint < segment.end:
            raise LectureTronError("split point must fall inside the segment")
        left_text, right_text = text or (segment.text, segment.text)
        left = segment.model_copy(
            update={"id": uuid4().hex[:12], "end": midpoint, "text": left_text, "words": []}
        )
        right = segment.model_copy(
            update={"id": uuid4().hex[:12], "start": midpoint, "text": right_text, "words": []}
        )
        segments[index : index + 1] = [left, right]
        record.stale_segments.extend([left.id or "", right.id or ""])
        return _finish(project, record, segments, "split")
    raise LectureTronError(f"unknown segment: {segment_id}")


def merge_segments(
    name: str, revision_id: str, segment_ids: list[str], *, projects_dir: Path | None = None
) -> RevisionSnapshot:
    project, record, segments = _open_edit(name, revision_id, projects_dir)
    selected = [segment for segment in segments if segment.id in segment_ids]
    if len(selected) < 2:
        raise LectureTronError("merge needs at least two segments")
    selected.sort(key=lambda segment: segment.start)
    merged = selected[0].model_copy(
        update={
            "id": uuid4().hex[:12],
            "end": selected[-1].end,
            "text": " ".join(s.text for s in selected),
            "words": [],
        }
    )
    first = min(segments.index(item) for item in selected)
    segments[:] = [item for item in segments if item not in selected]
    segments.insert(first, merged)
    record.stale_segments.append(merged.id or "")
    return _finish(project, record, segments, "merged")


def delete_segment(
    name: str, revision_id: str, segment_id: str, *, projects_dir: Path | None = None
) -> RevisionSnapshot:
    project, record, segments = _open_edit(name, revision_id, projects_dir)
    kept = [segment for segment in segments if segment.id != segment_id]
    if len(kept) == len(segments):
        raise LectureTronError(f"unknown segment: {segment_id}")
    return _finish(project, record, kept, "deleted")


def restore_original(
    name: str, revision_id: str, segment_id: str, *, projects_dir: Path | None = None
) -> RevisionSnapshot:
    project, record, segments = _open_edit(name, revision_id, projects_dir)
    original = next(
        (
            item
            for item in load_revision(name, "engine", projects_dir=projects_dir).segments
            if item.id == segment_id
        ),
        None,
    )
    if original is None:
        raise LectureTronError(f"unknown engine segment: {segment_id}")
    for index, segment in enumerate(segments):
        if segment.id == segment_id:
            segments[index] = original
            record.stale_segments = [item for item in record.stale_segments if item != segment_id]
            return _finish(project, record, segments, "restored")
    raise LectureTronError(f"unknown segment: {segment_id}")


def set_review_flag(
    name: str,
    revision_id: str,
    segment_id: str,
    flag: str,
    enabled: bool = True,
    *,
    projects_dir: Path | None = None,
) -> RevisionSnapshot:
    project, record, segments = _open_edit(name, revision_id, projects_dir)
    flags = set(record.flags.setdefault(segment_id, []))
    if enabled:
        flags.add(flag)
    else:
        flags.discard(flag)
    record.flags[segment_id] = sorted(flags)
    return _finish(project, record, segments, "reviewed")


def add_review_note(
    name: str, revision_id: str, segment_id: str, note: str, *, projects_dir: Path | None = None
) -> RevisionSnapshot:
    project, record, segments = _open_edit(name, revision_id, projects_dir)
    record.notes.setdefault(segment_id, []).append(note)
    return _finish(project, record, segments, "noted")


def mark_resolved(
    name: str,
    revision_id: str,
    segment_id: str,
    resolved: bool = True,
    *,
    projects_dir: Path | None = None,
) -> RevisionSnapshot:
    project, record, segments = _open_edit(name, revision_id, projects_dir)
    done = set(record.resolved)
    if resolved:
        done.add(segment_id)
    else:
        done.discard(segment_id)
    record.resolved = sorted(done)
    return _finish(project, record, segments, "resolved")


def publish_revision(
    name: str, revision_id: str, *, projects_dir: Path | None = None
) -> RevisionSnapshot:
    project = open_project(name, projects_dir=projects_dir)
    snapshot = load_revision(name, revision_id, projects_dir=projects_dir)
    snapshot.record.status = "published"
    _save_record(project, snapshot.record)
    project.append_event({"type": "revision.published", "at": utcnow(), "revision_id": revision_id})
    return snapshot


def revert_revision(
    name: str, revision_id: str, *, projects_dir: Path | None = None
) -> RevisionSnapshot:
    project, record, _segments = _open_edit(name, revision_id, projects_dir)
    source = load_revision(name, record.parent_id or "engine", projects_dir=projects_dir)
    record.status = "reverted"
    return _finish(project, record, source.segments, "reverted")


def diff_revisions(
    name: str, left_id: str, right_id: str, *, projects_dir: Path | None = None
) -> list[dict[str, object]]:
    left = {
        segment.id: segment
        for segment in load_revision(name, left_id, projects_dir=projects_dir).segments
    }
    right = {
        segment.id: segment
        for segment in load_revision(name, right_id, projects_dir=projects_dir).segments
    }
    changes: list[dict[str, object]] = []
    for segment_id in sorted(set(left) | set(right), key=lambda item: item or ""):
        before, after = left.get(segment_id), right.get(segment_id)
        if before is None or after is None or before.model_dump() != after.model_dump():
            changes.append({"segment_id": segment_id, "before": before, "after": after})
    return changes
