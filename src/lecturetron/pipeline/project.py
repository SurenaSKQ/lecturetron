"""Project layout and manifest.

A project is a self-contained, resumable unit::

    <projects>/<slug>/
        project.json          manifest: inputs, settings fingerprint, state
        lecturetron.toml      optional per-project config overrides
        audio/
            source.ext        original file (moved or referenced)
            prepared.wav      16 kHz mono, denoised, what the model hears
        chunks/               per-chunk audio (optional, kept for debugging)
        transcripts/
            raw.json          merged segments straight from the model
            final.json        after post-processing / LLM correction
        exports/
            <name>.txt|.srt|.vtt|.md|.json
        logs/
            run.log
        state.sqlite3         chunk results + run journal
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import tempfile
import threading
import unicodedata
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from lecturetron.config.settings import Settings, load_settings
from lecturetron.errors import ConfigError, ProjectNotFoundError
from lecturetron.logging_setup import get_logger
from lecturetron.types import JobState, MediaInfo, digest_of

__all__ = ["MANIFEST_NAME", "Project", "prepare_lock", "slugify"]

log = get_logger(__name__)

MANIFEST_NAME = "project.json"
_SLUG_STRIP = re.compile(r"[^a-z0-9\u0600-\u06ff]+")
_ASCII_FALLBACK = re.compile(r"[^a-z0-9]+")


_PREPARE_LOCKS: dict[str, threading.Lock] = {}
_PREPARE_LOCKS_GUARD = threading.Lock()


def prepare_lock(root: str | Path) -> threading.Lock:
    """The lock that guards a project's prepared audio and its manifest.

    The plan view prepares the audio on the spot, and a run prepares it
    again. Two threads doing that at once write the same two files, so they
    take the same lock.
    """
    key = str(Path(root).resolve())
    with _PREPARE_LOCKS_GUARD:
        lock = _PREPARE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PREPARE_LOCKS[key] = lock
        return lock


def slugify(text: str, *, max_length: int = 60) -> str:
    """Filesystem-safe slug that keeps Persian letters intact."""
    normalized = unicodedata.normalize("NFC", text).strip().lower()
    slug = _SLUG_STRIP.sub("-", normalized).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    if len(slug) > max_length:
        slug = slug[:max_length].rstrip("-")
    if not slug:
        ascii_slug = _ASCII_FALLBACK.sub("-", normalized).strip("-")
        slug = ascii_slug or "project"
    return slug


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(slots=True)
class SourceEntry:
    """One input file attached to a project."""

    path: str
    original_name: str = ""
    added_at: str = field(default_factory=utcnow)
    duration: float = 0.0
    size_bytes: int = 0
    digest: str = ""
    copied: bool = False

    @property
    def resolved(self) -> Path:
        return Path(self.path)

    @property
    def hours(self) -> float:
        return self.duration / 3600.0


@dataclass(slots=True)
class RunRecord:
    id: str
    started_at: str
    finished_at: str | None = None
    model_id: str | None = None
    device: str | None = None
    state: JobState = JobState.PENDING
    chunks_total: int = 0
    chunks_done: int = 0
    plan_fingerprint: str = ""
    audio_digest: str = ""
    settings_fingerprint: str = ""
    realtime_factor: float | None = None
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "model_id": self.model_id,
            "device": self.device,
            "state": self.state.value,
            "chunks_total": self.chunks_total,
            "chunks_done": self.chunks_done,
            "plan_fingerprint": self.plan_fingerprint,
            "audio_digest": self.audio_digest,
            "settings_fingerprint": self.settings_fingerprint,
            "realtime_factor": self.realtime_factor,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunRecord:
        return cls(
            id=data.get("id", ""),
            started_at=data.get("started_at", ""),
            finished_at=data.get("finished_at"),
            model_id=data.get("model_id"),
            device=data.get("device"),
            state=JobState(data.get("state", "pending")),
            chunks_total=int(data.get("chunks_total", 0)),
            chunks_done=int(data.get("chunks_done", 0)),
            plan_fingerprint=data.get("plan_fingerprint", ""),
            audio_digest=data.get("audio_digest", ""),
            settings_fingerprint=data.get("settings_fingerprint", ""),
            realtime_factor=data.get("realtime_factor"),
            notes=data.get("notes", ""),
        )


class Project:
    """Filesystem facade for one lecture (or lecture series)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser()
        self.manifest_path = self.root / MANIFEST_NAME
        self._manifest: dict[str, Any] = {}

    # -- construction ------------------------------------------------------
    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        name: str | None = None,
        title: str | None = None,
        language: str = "fa",
        sources: list[SourceEntry] | None = None,
    ) -> Project:
        project = cls(root)
        project.root.mkdir(parents=True, exist_ok=True)
        for sub in ("audio", "chunks", "transcripts", "transcripts/revisions", "exports", "logs"):
            (project.root / sub).mkdir(parents=True, exist_ok=True)

        project._manifest = {
            "schema": 2,
            "name": name or slugify(project.root.name),
            "title": title or name or project.root.name,
            "language": language,
            "created_at": utcnow(),
            "updated_at": utcnow(),
            "sources": [dataclasses.asdict(s) for s in (sources or [])],
            "state": JobState.PENDING.value,
            "runs": [],
            "revisions": [],
            "exports": [],
            "events": [],
            "notes": "",
        }
        project.save()
        log.info("created project %s at %s", project.name, project.root)
        return project

    @classmethod
    def open(cls, root: str | Path) -> Project:
        project = cls(root)
        if not project.manifest_path.is_file():
            msg = f"no LECTURETRON project at {project.root} (missing {MANIFEST_NAME})"
            raise ProjectNotFoundError(msg)
        project.load()
        return project

    @classmethod
    def discover(cls, root: str | Path) -> list[Path]:
        base = Path(root).expanduser()
        if not base.is_dir():
            return []
        if (base / MANIFEST_NAME).is_file():
            return [base]
        return sorted(p.parent for p in base.glob(f"*/{MANIFEST_NAME}"))

    # -- manifest ----------------------------------------------------------
    def load(self) -> Project:
        try:
            self._manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self._migrate_manifest()
        except (OSError, json.JSONDecodeError) as exc:
            msg = f"could not read {self.manifest_path}: {exc}"
            raise ConfigError(msg) from exc
        return self

    def _migrate_manifest(self) -> None:
        """Upgrade an old manifest in memory and persist it atomically."""
        schema = int(self._manifest.get("schema", 1))
        changed = False
        if schema < 2:
            self._manifest.setdefault("revisions", [])
            self._manifest.setdefault("exports", [])
            self._manifest.setdefault("events", [])
            self._manifest["schema"] = 2
            changed = True
        if changed:
            self.save()

    def save(self) -> None:
        self._manifest["updated_at"] = utcnow()
        self.root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._manifest, ensure_ascii=False, indent=2) + "\n"
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.root,
                prefix=f".{MANIFEST_NAME}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.manifest_path)
        except OSError as exc:
            msg = f"could not write {self.manifest_path}: {exc}"
            raise ConfigError(msg) from exc
        finally:
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)

    # -- properties --------------------------------------------------------
    @property
    def name(self) -> str:
        return str(self._manifest.get("name") or self.root.name)

    @property
    def schema_version(self) -> int:
        return int(self._manifest.get("schema", 1))

    @property
    def title(self) -> str:
        return str(self._manifest.get("title") or self.name)

    @property
    def language(self) -> str:
        return str(self._manifest.get("language") or "fa")

    @property
    def state(self) -> JobState:
        return JobState(self._manifest.get("state", "pending"))

    @state.setter
    def state(self, value: JobState) -> None:
        self._manifest["state"] = value.value

    @property
    def sources(self) -> list[SourceEntry]:
        out: list[SourceEntry] = []
        for raw in self._manifest.get("sources", []):
            if isinstance(raw, SourceEntry):
                out.append(raw)
            elif isinstance(raw, dict):
                out.append(SourceEntry(**raw))
        return out

    @sources.setter
    def sources(self, entries: list[SourceEntry]) -> None:
        self._manifest["sources"] = [dataclasses.asdict(e) for e in entries]

    def add_source(self, entry: SourceEntry | Iterable[SourceEntry]) -> None:
        """Attach one source, or several at once."""
        if isinstance(entry, SourceEntry):
            self.sources = [*self.sources, entry]
            return
        incoming = list(entry)
        self.sources = [*self.sources, *incoming]

    @property
    def total_duration(self) -> float:
        return sum(s.duration for s in self.sources)

    @property
    def total_hours(self) -> float:
        return self.total_duration / 3600.0

    def media_infos(self) -> list[MediaInfo]:
        from lecturetron.audio.io import probe

        out: list[MediaInfo] = []
        for source in self.sources:
            if not source.resolved.is_file():
                continue
            try:
                out.append(probe(source.resolved))
            except Exception as exc:
                log.warning("could not probe %s: %s", source.resolved, exc)
        return out

    # -- paths -------------------------------------------------------------
    @property
    def audio_dir(self) -> Path:
        return self.root / "audio"

    @property
    def chunks_dir(self) -> Path:
        return self.root / "chunks"

    @property
    def transcripts_dir(self) -> Path:
        return self.root / "transcripts"

    @property
    def revisions_dir(self) -> Path:
        return self.transcripts_dir / "revisions"

    @property
    def exports_dir(self) -> Path:
        return self.root / "exports"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def db_path(self) -> Path:
        return self.root / "state.sqlite3"

    @property
    def prepared_audio(self) -> Path:
        return self.audio_dir / "prepared.wav"

    @property
    def prepare_fingerprint(self) -> str:
        """Settings digest prepared.wav was built under, or an empty string if unknown."""
        return str(self._manifest.get("prepare_fingerprint") or "")

    @prepare_fingerprint.setter
    def prepare_fingerprint(self, value: str) -> None:
        self._manifest["prepare_fingerprint"] = value

    def chunk_wav(self, chunk_id: str) -> Path:
        return self.chunks_dir / f"{chunk_id}.wav"

    def raw_transcript(self) -> Path:
        return self.transcripts_dir / "raw.json"

    def final_transcript(self) -> Path:
        return self.transcripts_dir / "final.json"

    @property
    def revision_records(self) -> list[dict[str, Any]]:
        return [
            dict(item) for item in self._manifest.get("revisions", []) if isinstance(item, dict)
        ]

    @property
    def export_records(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._manifest.get("exports", []) if isinstance(item, dict)]

    @property
    def activity_events(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._manifest.get("events", []) if isinstance(item, dict)]

    def append_event(self, event: dict[str, Any]) -> None:
        self._manifest.setdefault("events", []).append(dict(event))
        self.save()

    # -- settings ----------------------------------------------------------
    def settings(self, **overrides: Any) -> Settings:
        """Settings for this project: user config + project overrides + CLI overrides."""
        base = load_settings(project_dir=self.root)
        return base.with_overrides(**overrides) if overrides else base

    def fingerprint(self, settings: Settings) -> str:
        """Digest that invalidates cached chunks when audio, settings or model change."""
        return digest_of(
            self.audio_digest(),
            settings.fingerprint(),
            settings.model.model_id,
            settings.model.backend,
        )

    def sources_digest(self) -> str:
        """Stable digest of the inputs.

        Derived from name, size and mtime of each source file. Identical inputs
        give an identical digest, and touching or replacing one file invalidates
        exactly the chunks that depended on it. The digest stays out of the
        manifest: a stored value would drift from the filesystem.
        """
        parts: list[tuple[str, int, int]] = []
        for source in self.sources:
            path = source.resolved
            if path.is_file():
                stat = path.stat()
                parts.append((source.original_name or path.name, stat.st_size, int(stat.st_mtime)))
            else:
                parts.append(
                    (source.original_name or source.path, source.size_bytes, int(source.duration))
                )
        return digest_of(parts)

    def audio_digest(self) -> str:
        """Digest of the effective input audio, independent of preparation."""
        return self.sources_digest()

    # -- run journal -------------------------------------------------------
    @property
    def runs(self) -> list[RunRecord]:
        return [RunRecord.from_dict(r) for r in self._manifest.get("runs", [])]

    def start_run(
        self,
        *,
        model_id: str | None,
        device: str | None,
        plan_fingerprint: str,
        settings_fingerprint: str,
    ) -> RunRecord:
        record = RunRecord(
            id=uuid4().hex[:12],
            started_at=utcnow(),
            model_id=model_id,
            device=device,
            state=JobState.RUNNING,
            plan_fingerprint=plan_fingerprint,
            audio_digest=self.audio_digest(),
            settings_fingerprint=settings_fingerprint,
        )
        self._manifest.setdefault("runs", []).append(record.as_dict())
        self.state = JobState.RUNNING
        self.save()
        return record

    def finish_run(self, record: RunRecord, *, state: JobState, **fields: Any) -> None:
        record.state = state
        record.finished_at = utcnow()
        for key, value in fields.items():
            if hasattr(record, key):
                setattr(record, key, value)
        runs = self._manifest.setdefault("runs", [])
        for index, entry in enumerate(runs):
            if entry.get("id") == record.id:
                runs[index] = record.as_dict()
                break
        else:
            # A record from an older manifest carries no id, so the last
            # entry is the one it means.
            if runs:
                runs[-1] = record.as_dict()
        self.state = state
        self.save()

    def set_run_state(self, record: RunRecord, state: JobState) -> None:
        """Persist a live run transition while keeping it open for resume."""
        record.state = state
        for index, entry in enumerate(self._manifest.setdefault("runs", [])):
            if entry.get("id") == record.id:
                self._manifest["runs"][index] = record.as_dict()
                break
        self.state = state
        self.save()

    # -- misc --------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "path": str(self.root),
            "language": self.language,
            "state": self.state.value,
            "sources": [
                {
                    "name": s.original_name or s.resolved.name,
                    "path": s.path,
                    "hours": round(s.hours, 3),
                    "size_mb": round(s.size_bytes / (1024 * 1024), 1),
                }
                for s in self.sources
            ],
            "total_hours": round(self.total_hours, 3),
            "created_at": self._manifest.get("created_at"),
            "updated_at": self._manifest.get("updated_at"),
            "runs": len(self._manifest.get("runs", [])),
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"Project(name={self.name!r}, root={str(self.root)!r})"
