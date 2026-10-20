"""Project lifecycle: create, list, inspect, extend, clean and remove."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lecturetron.audio.io import probe
from lecturetron.config.settings import Settings, load_settings
from lecturetron.errors import LectureTronError
from lecturetron.logging_setup import get_logger
from lecturetron.ops.common import (
    RequestOptions,
    format_hms,
    open_project,
    projects_root,
    resolve_project,
    settings_for,
)
from lecturetron.pipeline.project import Project, SourceEntry, slugify
from lecturetron.types import MediaInfo

log = get_logger(__name__)

__all__ = [
    "AddSourcesResult",
    "CleanResult",
    "CreateProjectResult",
    "ProjectDetails",
    "ProjectRow",
    "add_sources",
    "clean_project",
    "create_project",
    "list_projects",
    "project_info",
    "remove_project",
]


@dataclass(slots=True)
class ProjectRow:
    """One line of the project list.

    The row carries the manifest summary verbatim, so every surface can
    render the same JSON the CLI prints and a table on top of the same data.
    """

    summary: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    @property
    def name(self) -> str:
        return str(self.summary.get("name", ""))

    @property
    def title(self) -> str:
        return str(self.summary.get("title", self.name))

    @property
    def state(self) -> str:
        return "broken" if self.error else str(self.summary.get("state", "pending"))

    @property
    def language(self) -> str:
        return str(self.summary.get("language", "-"))

    @property
    def total_seconds(self) -> float:
        return float(self.summary.get("total_hours", 0.0)) * 3600.0

    @property
    def source_count(self) -> int:
        return len(self.summary.get("sources", []))

    @property
    def updated_at(self) -> str:
        return str(self.summary.get("updated_at", "-"))

    @property
    def path(self) -> str:
        return str(self.summary.get("path", ""))

    @property
    def total_hms(self) -> str:
        return format_hms(self.total_seconds)


@dataclass(slots=True)
class ProjectDetails:
    """Everything the info and status views show about one project."""

    name: str
    title: str
    path: str
    language: str
    state: str
    created_at: str
    updated_at: str
    total_seconds: float
    sources: list[dict[str, Any]] = field(default_factory=list)
    runs: list[dict[str, Any]] = field(default_factory=list)
    run_count: int = 0
    state_db: dict[str, Any] | None = None
    exports: list[dict[str, Any]] = field(default_factory=list)
    has_transcript: bool = False

    @property
    def total_hms(self) -> str:
        return format_hms(self.total_seconds)

    def as_json(self) -> dict[str, Any]:
        """The machine readable shape, matching the CLI project info output."""
        return {
            "name": self.name,
            "title": self.title,
            "path": self.path,
            "language": self.language,
            "state": self.state,
            "sources": self.sources,
            "total_hours": round(self.total_seconds / 3600.0, 3),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "runs": self.run_count,
            "state_db": self.state_db,
            "runs_detail": self.runs,
        }


@dataclass(slots=True)
class CreateProjectResult:
    """Outcome of project new, including the probe of each attached file."""

    project: Project | None
    name: str
    root: Path | None
    files: list[tuple[str, MediaInfo]] = field(default_factory=list)
    total_seconds: float = 0.0
    dry_run: bool = False

    @property
    def total_hms(self) -> str:
        return format_hms(self.total_seconds)


@dataclass(slots=True)
class AddSourcesResult:
    """Outcome of attaching more audio to an existing project."""

    project: str
    files: list[tuple[str, MediaInfo]] = field(default_factory=list)
    total_seconds: float = 0.0

    @property
    def total_hms(self) -> str:
        return format_hms(self.total_seconds)


@dataclass(slots=True)
class CleanResult:
    """Derived artefacts that a clean removed, or would remove on a dry run."""

    project: str
    removed: list[Path] = field(default_factory=list)
    dropped_cache: bool = False
    dry_run: bool = False


def _base_dir(projects_dir: Path | None, options: RequestOptions) -> Path:
    if projects_dir is not None:
        return Path(projects_dir)
    return projects_root(settings_for(options))


def list_projects(
    *,
    projects_dir: Path | None = None,
    options: RequestOptions | None = None,
) -> list[ProjectRow]:
    """Every project under the base directory, sorted by name."""
    base = _base_dir(projects_dir, options or RequestOptions())
    rows: list[ProjectRow] = []
    for root in Project.discover(base):
        try:
            project = Project.open(root)
        except Exception as exc:
            rows.append(
                ProjectRow(
                    summary={
                        "name": root.name,
                        "title": root.name,
                        "path": str(root),
                        "language": "-",
                        "state": "broken",
                        "sources": [],
                        "total_hours": 0.0,
                        "created_at": None,
                        "updated_at": None,
                        "runs": 0,
                    },
                    error=str(exc),
                )
            )
            continue
        rows.append(ProjectRow(summary=project.summary()))
    return rows


def project_info(
    name: str,
    *,
    projects_dir: Path | None = None,
) -> ProjectDetails:
    """Manifest, run journal, cache statistics and exports for one project."""
    from lecturetron.pipeline.store import open_store

    project = open_project(name, projects_dir=projects_dir)
    summary = project.summary()
    details = ProjectDetails(
        name=str(summary["name"]),
        title=str(summary["title"]),
        path=str(summary["path"]),
        language=str(summary["language"]),
        state=str(summary["state"]),
        created_at=str(summary["created_at"]),
        updated_at=str(summary["updated_at"]),
        total_seconds=project.total_duration,
        sources=list(summary["sources"]),
        run_count=len(project.runs),
    )
    if project.db_path.is_file():
        with open_store(project.db_path) as store:
            details.state_db = store.stats()
            details.runs = [
                {
                    "id": run.id,
                    "started_at": run.started_at,
                    "state": run.state.value,
                    "model": run.model_id,
                    "device": run.device,
                    "chunks": f"{run.chunks_done}/{run.chunks_total}",
                    "cached": run.chunks_cached,
                    "rtf": run.realtime_factor,
                }
                for run in store.recent_runs(8)
            ]
    if project.exports_dir.is_dir():
        for path in sorted(project.exports_dir.glob("*")):
            details.exports.append({"name": path.name, "size_bytes": path.stat().st_size})
    details.has_transcript = (
        project.final_transcript().is_file() or project.raw_transcript().is_file()
    )
    return details


def create_project(
    name: str,
    sources: list[Path],
    *,
    title: str | None = None,
    language: str = "fa",
    projects_dir: Path | None = None,
    move: bool = False,
    dry_run: bool = False,
    options: RequestOptions | None = None,
) -> CreateProjectResult:
    """Create a project and attach one or more audio files.

    Every source is probed before anything is written, so a typo fails
    before a project directory appears. A dry run probes and stops there.
    """
    base = _base_dir(projects_dir, options or RequestOptions())
    slug = slugify(name)
    root = base / slug

    if (root / "project.json").exists():
        msg = f"project already exists at {root}"
        raise LectureTronError(msg)
    if not sources:
        msg = "at least one audio file is required"
        raise LectureTronError(msg)

    entries: list[tuple[str, MediaInfo, SourceEntry]] = []
    total = 0.0
    for src in sources:
        path = Path(src)
        if not path.is_file():
            msg = f"file not found: {path}"
            raise LectureTronError(msg)
        try:
            info = probe(path)
        except Exception as exc:
            msg = f"could not probe {path.name}: {exc}"
            raise LectureTronError(msg) from exc
        total += info.duration
        entries.append(
            (
                path.name,
                info,
                SourceEntry(
                    path=str(path.resolve()),
                    original_name=path.name,
                    duration=info.duration,
                    size_bytes=info.size_bytes,
                ),
            )
        )

    if dry_run:
        return CreateProjectResult(
            project=None,
            name=slug,
            root=root,
            files=[(name, info) for name, info, _entry in entries],
            total_seconds=total,
            dry_run=True,
        )

    root.mkdir(parents=True, exist_ok=True)
    project = Project.create(root, name=slug, title=title or name, language=language)

    final: list[SourceEntry] = []
    for (_name, _info, entry), src in zip(entries, sources, strict=True):
        destination = project.audio_dir / Path(src).name
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if move:
                shutil.move(str(src), str(destination))
            else:
                shutil.copy2(src, destination)
        except OSError as exc:
            msg = f"could not attach {Path(src).name}: {exc}"
            raise LectureTronError(msg) from exc
        entry.path = str(destination)
        entry.copied = True
        final.append(entry)

    project.add_source(final)
    project.save()
    log.info("created project %s at %s", project.name, project.root)
    return CreateProjectResult(
        project=project,
        name=project.name,
        root=project.root,
        files=[(name, info) for name, info, _entry in entries],
        total_seconds=total,
    )


def add_sources(
    name: str,
    sources: list[Path],
    *,
    projects_dir: Path | None = None,
    move: bool = False,
    settings: Settings | None = None,
) -> AddSourcesResult:
    """Attach more audio to an existing project, the multi-part lecture case.

    The audio.keep_wav setting says whether the project keeps a copy of the
    file or points at the file where it lies. A copy travels with the project
    and the project is the thing that survives.
    """
    project = open_project(name, projects_dir=projects_dir)
    if settings is None:
        settings = load_settings()
    keep_wav = settings.audio.keep_wav
    attached: list[tuple[str, MediaInfo]] = []
    total = 0.0
    for src in sources:
        path = Path(src)
        if not path.is_file():
            msg = f"file not found: {path}"
            raise LectureTronError(msg)
        try:
            info = probe(path)
        except Exception as exc:
            msg = f"could not probe {path.name}: {exc}"
            raise LectureTronError(msg) from exc

        if not keep_wav and not move:
            # The project points at the file where it lies. The path is
            # resolved, because the manifest is read from another directory
            # the next time.
            destination = path.resolve()
            copied = False
        else:
            destination = _free_name(project.audio_dir / path.name)
            try:
                if move:
                    shutil.move(str(path), str(destination))
                else:
                    shutil.copy2(path, destination)
            except OSError as exc:
                msg = f"could not attach {path.name}: {exc}"
                raise LectureTronError(msg) from exc
            copied = True

        project.add_source(
            SourceEntry(
                path=str(destination),
                original_name=path.name,
                duration=info.duration,
                size_bytes=info.size_bytes,
                copied=copied,
            )
        )
        attached.append((path.name, info))
        total += info.duration
    project.save()
    return AddSourcesResult(project=project.name, files=attached, total_seconds=total)


def _free_name(destination: Path) -> Path:
    """A destination that no other source of the project holds.

    Two parts of a lecture can carry the same name, and the copy used to
    overwrite the first one.
    """
    if not destination.exists():
        return destination
    stem = destination.stem
    suffix = destination.suffix
    for index in range(1, 1000):
        candidate = destination.with_name(f"{stem}-{index}{suffix}")
        if not candidate.exists():
            return candidate
    return destination


def remove_project(name: str, *, projects_dir: Path | None = None) -> Path:
    """Delete a project directory. The surface asks for confirmation first."""
    root = resolve_project(name, projects_dir=projects_dir)
    try:
        shutil.rmtree(root)
    except OSError as exc:
        msg = f"could not remove {root}: {exc}"
        raise LectureTronError(msg) from exc
    log.info("removed project at %s", root)
    return root


def clean_project(
    name: str,
    *,
    projects_dir: Path | None = None,
    cache: bool = False,
    dry_run: bool = False,
) -> CleanResult:
    """Remove prepared audio and chunk wavs, optionally the chunk cache.

    Transcripts survive, so a clean costs recompute and never loses text.
    A dry run lists the targets and deletes nothing, which lets a surface
    show the user what disappears before it asks for confirmation.
    """
    project = open_project(name, projects_dir=projects_dir)
    targets: list[Path] = [
        project.audio_dir / "prepared.wav",
        *project.chunks_dir.glob("*.wav"),
    ]
    if cache:
        targets.append(project.db_path)
        for sidecar in project.db_path.parent.glob(project.db_path.name + "-*"):
            targets.append(sidecar)
    targets = [path for path in targets if path.exists()]
    if dry_run:
        return CleanResult(project=project.name, removed=targets, dropped_cache=cache, dry_run=True)
    for path in targets:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    return CleanResult(project=project.name, removed=targets, dropped_cache=cache)
