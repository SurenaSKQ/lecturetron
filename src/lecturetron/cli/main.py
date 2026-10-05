"""LECTURETRON command line interface."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.panel import Panel
from rich.syntax import Syntax

from lecturetron import __app_name__, __version__
from lecturetron.cli.common import (
    CommonOptions,
    ConfigOpt,
    DeviceOpt,
    FormatsOpt,
    LanguageOpt,
    ModelOpt,
    NoColorOpt,
    ProfileOpt,
    QuietOpt,
    VerboseOpt,
    console,
    error_console,
    fail,
    handle_errors,
    json_out,
    make_table,
    resolve_project,
    resolve_settings,
    settings_from,
)
from lecturetron.pipeline.project import Project, SourceEntry, utcnow

app = typer.Typer(
    name="lecturetron",
    help=(
        "Terminal-first transcription for long lectures.\n\n"
        "Typical flow:\n"
        "  lecturetron new 'CS101 - week 1' recording.m4a\n"
        "  lecturetron run cs101-week-1 --profile tiny-vram\n"
        "  lecturetron export cs101-week-1 --formats srt md"
    ),
    add_completion=True,
    no_args_is_help=True,
    rich_markup_mode="rich",
)
project_app = typer.Typer(help="Inspect projects.", no_args_is_help=True)
config_app = typer.Typer(help="Read and write configuration.", no_args_is_help=True)
app.add_typer(project_app, name="project")
app.add_typer(config_app, name="config")

VersionOpt = Annotated[
    bool,
    typer.Option("--version", "-V", help="Show version and exit.", is_eager=True),
]


@app.callback(invoke_without_command=True)
def main_callback(
    version: VersionOpt = False,
) -> None:
    """Root callback: handle ``--version``."""
    if version:
        console.print(f"{__app_name__} {__version__}")
        raise typer.Exit()


# ---------------------------------------------------------------------------
# doctor / models / profiles
# ---------------------------------------------------------------------------
@app.command("doctor")
@handle_errors
def doctor_cmd(
    as_json: Annotated[bool, typer.Option("--json", help="Machine readable output.")] = False,
    config: ConfigOpt = None,
    profile: ProfileOpt = None,
    model: ModelOpt = None,
    device: DeviceOpt = None,
    language: LanguageOpt = None,
    no_color: NoColorOpt = False,
    verbose: VerboseOpt = 0,
    quiet: QuietOpt = False,
) -> None:
    """Check the machine: GPU, ffmpeg, python deps, model fit."""
    from lecturetron.backends.registry import ensure_loaded
    from lecturetron.device import describe_environment
    from lecturetron.types.model import CATALOG

    settings = settings_from(config, profile, model, device, language, no_color, verbose, quiet)
    ensure_loaded()

    env = describe_environment()
    report: dict[str, Any] = {"environment": env, "settings": _settings_digest(settings)}

    checks: list[tuple[str, bool, str]] = []
    raw_gpus = env["gpus"]
    gpus: list[dict[str, Any]] = list(raw_gpus) if isinstance(raw_gpus, list) else []
    checks.append(("python >= 3.10", sys.version_info >= (3, 10), str(env["python"])))
    checks.append(("ffmpeg on PATH", bool(env["ffmpeg"]), str(env["ffmpeg"] or "missing")))
    checks.append(("numpy", env["numpy"] is not None, str(env["numpy"] or "missing")))
    checks.append(("soundfile", env["soundfile"] is not None, str(env["soundfile"] or "missing")))
    checks.append(("CUDA available", bool(env["cuda_available"]), str(env["torch_cuda"] or "-")))

    if settings.model.runtime == "http":
        base_url = settings.model.base_url
        reachable = _probe_http(base_url)
        served = _served_model_hint(settings)
        detail = f"{base_url}"
        if served:
            detail += f" serving {served}"
        detail += " (reachable)" if reachable else " (not reachable)"
        checks.append(("ASR server", reachable, detail))
    for gpu in gpus:
        checks.append(
            (
                f"GPU {gpu['index']} {gpu['name']}",
                True,
                f"{gpu['total_mib'] / 1024:.1f} GiB, driver {gpu['driver']}",
            )
        )
    report["checks"] = [{"check": name, "ok": ok, "detail": detail} for name, ok, detail in checks]
    report["models"] = [
        {
            "id": spec.id,
            "usable": spec.usable,
            "min_vram_gb": spec.requirements.min_vram_gb,
            "repo": spec.repo,
            "docs": spec.docs,
        }
        for spec in CATALOG
    ]

    if as_json:
        json_out(report)
        return

    table = make_table(
        f"{__app_name__} {__version__} - doctor", [("check", ""), ("", ""), ("detail", "dim")]
    )
    for name, ok, detail in checks:
        mark = "[green]ok[/]" if ok else "[yellow]missing[/]"
        table.add_row(name, mark, detail)
    console.print(table)

    ready = [s for s in CATALOG if s.usable]
    if ready:
        free = float(gpus[0]["total_mib"]) / 1024 if gpus else 0.0
        console.print(f"\n[bold]Available models for this machine[/] (~{free:.1f} GiB VRAM)")
        for spec in ready:
            fits = not spec.requirements.min_vram_gb or spec.requirements.min_vram_gb <= free
            mark = "[green]fits[/]" if fits else "[yellow]tight[/]"
            console.print(f"  {mark} {spec.id:<26} {spec.label}")
    else:
        console.print(
            Panel(
                "No model in the catalog has a checkpoint id configured yet.\n"
                "Fill in `repo` for each entry in src/lecturetron/types/model.py -\n"
                "see docs/research/ for the questions to answer first.",
                title="models not configured",
                border_style="yellow",
            )
        )
    console.print(f"\n[dim]config: {settings.paths.config_dir}[/]")


@app.command("models")
@handle_errors
def models_cmd(
    as_json: bool = typer.Option(False, "--json", help="Machine readable output."),
    refresh: bool = typer.Option(False, "--refresh", help="Check HuggingFace for updates."),
    quant: bool = typer.Option(
        False, "--quant", help="Show quantized variants and their approximate sizes."
    ),
) -> None:
    """List every engine in the catalog with VRAM needs and Persian support."""
    from lecturetron.backends.registry import describe_registry

    rows = describe_registry()
    if quant:
        _print_variants(rows)
        return
    if as_json:
        json_out(rows)
        return

    table = make_table(
        "model catalog",
        [
            ("id", "bold cyan"),
            ("family", "dim"),
            ("kind", "dim"),
            ("persian", ""),
            ("min vram", "dim"),
            ("state", ""),
        ],
    )
    for row in rows:
        if row["implemented"] and row["usable"]:
            state = "[green]ready[/]"
        elif row["implemented"]:
            state = "[yellow]no repo id[/]"
        elif row["usable"]:
            state = "[red]not implemented[/]"
        else:
            state = "[dim]skeleton[/]"
        persian = {
            "native": "[green]native[/]",
            "strong": "[green]strong[/]",
            "partial": "partial",
            "weak": "[yellow]weak[/]",
            "unknown": "[dim]unknown[/]",
        }.get(str(row["persian"]), str(row["persian"]))
        vram = f"{row['min_vram_gb']:.1f}G" if row["min_vram_gb"] else "-"
        table.add_row(
            str(row["id"]),
            str(row["family"]),
            str(row["kind"]),
            persian,
            vram,
            state,
        )
    console.print(table)
    console.print("[dim]min vram assumes the quantised settings from lecturetron profiles[/]")

    if refresh:
        console.print(
            "\n[dim]Hub refresh requires the `llm-local` extra; see docs/research/llm.md[/]"
        )


@app.command("profiles")
@handle_errors
def profiles_cmd() -> None:
    """Show the built-in settings profiles."""
    from lecturetron.config import PROFILES, profile_names

    table = make_table("profiles", [("name", "bold cyan"), ("description", "")])
    for name in profile_names():
        table.add_row(name, PROFILES[name].describe())
    console.print(table)
    console.print("[dim]use with: lecturetron run <project> --profile tiny-vram[/]")


# ---------------------------------------------------------------------------
# projects
# ---------------------------------------------------------------------------
@project_app.command("new")
@handle_errors
def project_new(
    name: str = typer.Argument(..., help="Project name (slug-safe)."),
    sources: list[Path] = typer.Argument(None, help="Audio files to attach."),
    title: str | None = typer.Option(None, "--title", help="Human readable title."),
    language: str = typer.Option("fa", "--language", "-l", help="Spoken language."),
    projects_dir: Path | None = typer.Option(None, "--dir", help="Projects root."),
    move: bool = typer.Option(False, "--move", help="Move sources instead of copying."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only probe the inputs."),
) -> None:
    """Create a project and attach one or more audio files."""
    from lecturetron.audio.io import probe
    from lecturetron.pipeline.project import slugify

    settings = settings_from()
    base = projects_dir or settings.paths.projects_dir
    root = base / slugify(name)

    if (root / "project.json").exists():
        fail(f"project already exists at {root}")
    if not sources:
        fail("at least one audio file is required")

    entries: list[SourceEntry] = []
    total = 0.0
    for src in sources:
        if not src.is_file():
            fail(f"file not found: {src}")
        try:
            info = probe(src)
        except Exception as exc:
            fail(f"could not probe {src.name}: {exc}")
            return
        total += info.duration
        entries.append(
            SourceEntry(
                path=str(src.resolve()),
                original_name=src.name,
                duration=info.duration,
                size_bytes=info.size_bytes,
            )
        )
        console.print(
            f"  {src.name}: {_hms(info.duration)}, {info.channels}ch @ {info.sample_rate} Hz, {info.codec}"
        )

    if dry_run:
        console.print(f"[green]ok[/] {len(entries)} file(s), {_hms(total)} total")
        return

    root.mkdir(parents=True, exist_ok=True)
    project = Project.create(root, name=slugify(name), title=title or name, language=language)

    final: list[SourceEntry] = []
    for entry, src in zip(entries, sources, strict=True):
        destination = project.audio_dir / src.name
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if move:
                shutil.move(str(src), str(destination))
            else:
                shutil.copy2(src, destination)
        except OSError as exc:
            fail(f"could not attach {src.name}: {exc}")
        entry.path = str(destination)
        entry.copied = True
        final.append(entry)

    project.add_source(final)
    project.save()
    console.print(f"\n[green]created[/] {project.name} at {project.root}")
    console.print(f"  {_hms(total)} of audio, {len(final)} file(s)")
    console.print(f"[dim]next: lecturetron run {project.name} --profile tiny-vram[/]")


@project_app.command("add")
@handle_errors
def project_add(
    name: str = typer.Argument(..., help="Project name or path."),
    sources: list[Path] = typer.Argument(..., help="Additional audio files."),
    projects_dir: Path | None = typer.Option(None, "--dir"),
    move: bool = typer.Option(False, "--move"),
) -> None:
    """Attach more audio to an existing project (e.g. part 2 of a lecture)."""
    import shutil

    from lecturetron.audio.io import probe

    project = _open(name, projects_dir)
    for src in sources:
        if not src.is_file():
            fail(f"file not found: {src}")
        info = probe(src)
        destination = project.audio_dir / src.name
        if move:
            shutil.move(str(src), destination)
        else:
            shutil.copy2(src, destination)
        project.add_source(
            SourceEntry(
                path=str(destination),
                original_name=src.name,
                duration=info.duration,
                size_bytes=info.size_bytes,
                copied=True,
            )
        )
        console.print(f"  + {src.name} ({_hms(info.duration)})")
    project.save()
    console.print(f"[green]project now holds {_hms(project.total_duration)}[/]")


@project_app.command("list")
@app.command("list")
@handle_errors
def project_list(
    projects_dir: Path | None = typer.Option(None, "--dir"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """List every known project."""
    settings = settings_from()
    base = projects_dir or settings.paths.projects_dir
    roots = Project.discover(base)
    if not roots:
        console.print(f"[dim]no projects in {base}[/]")
        return

    rows = []
    table = make_table(
        "projects",
        [("name", "bold cyan"), ("state", ""), ("audio", ""), ("updated", "dim"), ("path", "dim")],
    )
    for root in roots:
        try:
            project = Project.open(root)
        except Exception as exc:
            table.add_row(root.name, "[red]broken[/]", "-", "-", str(exc))
            continue
        summary = project.summary()
        rows.append(summary)
        table.add_row(
            str(summary["name"]),
            _state_badge(str(summary["state"])),
            _hms(project.total_duration),
            str(summary["updated_at"]),
            str(summary["path"]),
        )
    if as_json:
        json_out(rows)
        return
    console.print(table)


@project_app.command("info")
@handle_errors
def project_info(
    name: str = typer.Argument(...),
    projects_dir: Path | None = typer.Option(None, "--dir"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show a project manifest, runs and cached state."""
    from lecturetron.pipeline.store import open_store

    project = _open(name, projects_dir)
    summary = project.summary()
    if project.db_path.is_file():
        with open_store(project.db_path) as store:
            summary["state_db"] = store.stats()
            summary["runs_detail"] = [
                {
                    "started_at": r.started_at,
                    "state": r.state.value,
                    "model": r.model_id,
                    "device": r.device,
                    "chunks": f"{r.chunks_done}/{r.chunks_total}",
                    "cached": r.chunks_cached,
                    "rtf": r.realtime_factor,
                }
                for r in store.recent_runs(5)
            ]

    if as_json:
        json_out(summary)
        return

    console.print(Panel(str(project.root), title=summary["title"], border_style="cyan"))
    table = make_table("project", [("field", "dim"), ("value", "")])
    table.add_row("state", _state_badge(str(summary["state"])))
    table.add_row("language", str(summary["language"]))
    table.add_row("audio", f"{_hms(project.total_duration)} in {len(project.sources)} file(s)")
    table.add_row("created", str(summary["created_at"]))
    table.add_row("updated", str(summary["updated_at"]))
    console.print(table)

    if summary.get("state_db"):
        db = summary["state_db"]
        cache = make_table("cache", [("field", "dim"), ("value", "")])
        cache.add_row("chunks", str(db["chunks"]))
        cache.add_row("segments", str(db["segments"]))
        cache.add_row("db size", f"{db['size_bytes'] / 1024:.1f} KiB")
        if db["realtime_factor"]:
            cache.add_row("avg realtime", f"{db['realtime_factor']}x")
        console.print(cache)

    exports = sorted(project.exports_dir.glob("*")) if project.exports_dir.is_dir() else []
    if exports:
        table2 = make_table("exports", [("file", ""), ("size", "dim")])
        for path in exports:
            table2.add_row(path.name, f"{path.stat().st_size / 1024:.1f} KiB")
        console.print(table2)


@project_app.command("remove")
@handle_errors
def project_remove(
    name: str = typer.Argument(...),
    projects_dir: Path | None = typer.Option(None, "--dir"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Delete a project directory."""
    import shutil

    project = _open(name, projects_dir)
    if not yes:
        console.print(f"[red]this deletes {project.root} and everything in it[/]")
        typer.confirm("continue?", abort=True)
    shutil.rmtree(project.root)
    console.print(f"[green]removed[/] {project.root}")


# ---------------------------------------------------------------------------
# run / resume
# ---------------------------------------------------------------------------
@app.command("run")
@handle_errors
def run_cmd(
    project: Annotated[str, typer.Argument(help="Project name or path.")],
    config: ConfigOpt = None,
    profile: ProfileOpt = None,
    model: ModelOpt = None,
    device: DeviceOpt = None,
    language: LanguageOpt = None,
    no_color: NoColorOpt = False,
    verbose: VerboseOpt = 0,
    quiet: QuietOpt = False,
    formats: FormatsOpt = None,
    quantization: Annotated[
        str | None,
        typer.Option(
            "--quantization",
            "-q",
            help="Variant id, e.g. gguf-q6_k_xl. `none` keeps the base checkpoint.",
        ),
    ] = None,
    chunk_seconds: Annotated[
        float | None, typer.Option("--chunk-seconds", help="Target chunk length in seconds.")
    ] = None,
    beam_size: Annotated[int | None, typer.Option("--beam-size")] = None,
    temperature: Annotated[float | None, typer.Option("--temperature")] = None,
    no_denoise: Annotated[bool, typer.Option("--no-denoise")] = False,
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
    keep_chunks: Annotated[
        bool, typer.Option("--keep-chunks", help="Write per-chunk wavs for debugging.")
    ] = False,
    parallel: Annotated[
        int | None, typer.Option("--parallel", help="Parallel chunk workers (CPU only).")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate the plan without loading any model.")
    ] = False,
    plan_only: Annotated[bool, typer.Option("--plan", help="Only print the chunk plan.")] = False,
    no_postprocess: Annotated[bool, typer.Option("--raw", help="Skip post-processing.")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Transcribe a project. Resumes automatically after an interruption."""
    from lecturetron.cli.progress import RichReporter
    from lecturetron.pipeline.runner import PipelineRunner

    overrides: dict[str, Any] = {}
    chunk_overrides: dict[str, Any] = {}
    model_overrides: dict[str, Any] = {}

    if beam_size:
        model_overrides["beam_size"] = beam_size
    if temperature is not None:
        model_overrides["temperature"] = temperature
    if parallel:
        chunk_overrides["parallel_chunks"] = parallel
    if no_denoise:
        overrides["denoise"] = {"enabled": False, "method": "none"}
    if no_postprocess:
        overrides["postprocess"] = {"enabled": False}
    if keep_chunks:
        overrides["runtime"] = {"keep_chunks": True}
    if no_cache:
        overrides["runtime"] = {"use_cache": False}

    if quantization:
        model_overrides["quantization"] = quantization

    common = CommonOptions(config, profile, model, device, language, no_color, verbose, quiet)

    root = resolve_project(project, projects_dir=_dir_option())
    settings = resolve_settings(common, project_dir=root, overrides=overrides)
    if chunk_seconds:
        settings = settings.with_overrides(chunking=_chunk_overrides(settings, chunk_seconds))
    if chunk_overrides:
        settings = settings.with_overrides(chunking=chunk_overrides)
    if model_overrides:
        settings = settings.with_overrides(model=model_overrides)

    proj = Project.open(root)

    if plan_only:
        _print_plan(proj, settings)
        return

    if dry_run:
        model_overrides.setdefault("model_id", "echo")
        settings = settings.with_overrides(model=model_overrides)
        console.print("[yellow]dry run[/] using the deterministic echo backend, no model is loaded")

    reporter = RichReporter(enabled=settings.runtime.progress and not quiet)
    runner = PipelineRunner(proj, settings, reporter=reporter)
    chosen = [f.strip() for f in formats.split(",")] if formats else None

    if as_json:
        reporter.enabled = False
        summary = runner.run(formats=chosen)
        json_out(summary.line())
        return

    summary = runner.run(formats=chosen)
    if summary.state.value != "done":
        fail(f"run finished with state {summary.state.value}")


@app.command("resume")
@handle_errors
def resume_cmd(
    project: Annotated[str, typer.Argument(help="Project name or path.")],
    config: ConfigOpt = None,
    profile: ProfileOpt = None,
    model: ModelOpt = None,
    device: DeviceOpt = None,
    language: LanguageOpt = None,
    no_color: NoColorOpt = False,
    verbose: VerboseOpt = 0,
    quiet: QuietOpt = False,
) -> None:
    """Continue an interrupted run (same as `run`, cached chunks are reused)."""
    console.print("[cyan]resuming[/] (cached chunks are reused)")
    run_cmd(
        project=project,
        config=config,
        profile=profile,
        model=model,
        device=device,
        language=language,
        no_color=no_color,
        verbose=verbose,
        quiet=quiet,
        formats=None,
        quantization=None,
        chunk_seconds=None,
        beam_size=None,
        temperature=None,
        no_denoise=False,
        no_cache=False,
        keep_chunks=False,
        parallel=None,
        dry_run=False,
        plan_only=False,
        no_postprocess=False,
        as_json=False,
    )


@app.command("status")
@handle_errors
def status_cmd(
    project: str = typer.Argument(...),
    projects_dir: Path | None = typer.Option(None, "--dir"),
) -> None:
    """Show what has been done for a project and what is left."""
    from lecturetron.pipeline.store import open_store

    proj = _open(project, projects_dir)
    console.print(
        Panel(proj.state.value, title=proj.name, border_style=_state_colour(proj.state.value))
    )
    if not proj.db_path.is_file():
        console.print("[dim]no runs recorded yet[/]")
        return

    with open_store(proj.db_path) as store:
        stats = store.stats()
        table = make_table("progress", [("field", "dim"), ("value", "")])
        table.add_row("chunks cached", str(stats["chunks"]))
        table.add_row("segments", str(stats["segments"]))
        table.add_row("audio processed", _hms(stats["audio_seconds"]))
        if stats["realtime_factor"]:
            table.add_row("avg realtime", f"{stats['realtime_factor']}x")
        console.print(table)

        runs = store.recent_runs(8)
        run_table = make_table(
            "recent runs",
            [("id", "dim"), ("state", ""), ("model", ""), ("chunks", ""), ("rtf", "dim")],
        )
        for run in runs:
            run_table.add_row(
                str(run.id),
                _state_badge(run.state.value),
                str(run.model_id or "-"),
                f"{run.chunks_done}/{run.chunks_total} ({run.chunks_cached} cached)",
                f"{run.realtime_factor}x" if run.realtime_factor else "-",
            )
        console.print(run_table)


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------
@app.command("export")
@handle_errors
def export_cmd(
    project: Annotated[str, typer.Argument(help="Project name or path.")],
    config: ConfigOpt = None,
    profile: ProfileOpt = None,
    model: ModelOpt = None,
    device: DeviceOpt = None,
    language: LanguageOpt = None,
    no_color: NoColorOpt = False,
    verbose: VerboseOpt = 0,
    quiet: QuietOpt = False,
    formats: FormatsOpt = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Output directory (default: project/exports).")
    ] = None,
    input: Annotated[
        Path | None,
        typer.Option("--input", help="Use this transcript json instead of the project final."),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """Write txt / srt / vtt / md / json / csv / docx from a finished transcript."""
    from lecturetron.export import ExportContext, write_all
    from lecturetron.types import Segment

    root = resolve_project(project, projects_dir=_dir_option())
    settings = settings_from(config, profile, model, device, language, no_color, verbose, quiet)
    proj = Project.open(root)

    source = Path(input) if input else proj.final_transcript()
    if not source.is_file():
        fail(f"no transcript at {source}; run `lecturetron run {proj.name}` first")

    payload = json.loads(source.read_text(encoding="utf-8"))
    segments = [Segment.model_validate(item) for item in payload.get("segments", [])]
    if not segments:
        fail("transcript contains no segments")

    chosen = [f.strip() for f in formats.split(",")] if formats else settings.export.default_formats
    ctx = ExportContext(
        project_name=proj.name,
        title=proj.title,
        language=proj.language,
        model=payload.get("meta", {}).get("model"),
        created_at=utcnow(),
        duration=max(s.end for s in segments),
    )
    if dry_run:
        console.print(f"[green]ok[/] {len(segments)} segments, formats: {', '.join(chosen)}")
        return

    paths = write_all(segments, out or proj.exports_dir, ctx, chosen)
    for path in paths:
        console.print(f"  [cyan]->[/] {path}")


@app.command("show")
@handle_errors
def show_cmd(
    project: str = typer.Argument(...),
    projects_dir: Path | None = typer.Option(None, "--dir"),
    start: float = typer.Option(0.0, "--start", help="From this timestamp (seconds)."),
    end: float = typer.Option(None, "--end", help="Until this timestamp (seconds)."),
    limit: int = typer.Option(30, "--limit", "-n"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Print the transcript in the terminal, optionally time-ranged."""
    from lecturetron.types import Segment

    proj = _open(project, projects_dir)
    source = proj.final_transcript()
    if not source.is_file():
        source = proj.raw_transcript()
    if not source.is_file():
        fail("no transcript yet")

    payload = json.loads(source.read_text(encoding="utf-8"))
    segments = [Segment.model_validate(item) for item in payload.get("segments", [])]
    windowed = [s for s in segments if s.end >= start and (end is None or s.start <= end)]
    if as_json:
        json_out([s.model_dump(mode="json", exclude_none=True) for s in windowed])
        return

    table = make_table(f"{proj.name} - transcript", [("time", "dim"), ("text", "")])
    for segment in windowed[:limit]:
        stamp = f"{_hms(segment.start)}"
        table.add_row(stamp, segment.text)
    console.print(table)
    if len(windowed) > limit:
        console.print(f"[dim]... {len(windowed) - limit} more segments[/]")


# ---------------------------------------------------------------------------
# audio utilities
# ---------------------------------------------------------------------------
@app.command("probe")
@handle_errors
def probe_cmd(
    files: list[Path] = typer.Argument(..., help="Audio files to inspect."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show duration, rate, channels and codec without decoding."""
    from lecturetron.audio.io import probe

    rows = []
    table = make_table(
        "audio",
        [
            ("file", "bold"),
            ("duration", ""),
            ("rate", "dim"),
            ("ch", "dim"),
            ("codec", "dim"),
            ("size", "dim"),
        ],
    )
    for path in files:
        try:
            info = probe(path)
        except Exception as exc:
            error_console.print(f"[red]{path}: {exc}[/]")
            continue
        rows.append(
            {
                "file": str(path),
                "duration": info.duration,
                "sample_rate": info.sample_rate,
                "channels": info.channels,
                "codec": info.codec,
                "size_bytes": info.size_bytes,
                "hours": info.hours,
            }
        )
        table.add_row(
            path.name,
            _hms(info.duration),
            str(info.sample_rate),
            str(info.channels),
            info.codec,
            f"{info.size_bytes / 1024 / 1024:.1f} MiB",
        )
    if as_json:
        json_out(rows)
        return
    console.print(table)


@app.command("plan")
@handle_errors
def plan_cmd(
    project: Annotated[str, typer.Argument(help="Project name or path.")],
    config: ConfigOpt = None,
    profile: ProfileOpt = None,
    model: ModelOpt = None,
    device: DeviceOpt = None,
    language: LanguageOpt = None,
    no_color: NoColorOpt = False,
    verbose: VerboseOpt = 0,
    quiet: QuietOpt = False,
    chunk_seconds: Annotated[
        float | None, typer.Option("--chunk-seconds", help="Override the target chunk length.")
    ] = None,
    max_chunks: Annotated[int, typer.Option("--max-chunks", help="How many rows to print.")] = 20,
) -> None:
    """Show the chunk plan without loading a model."""
    root = resolve_project(project, projects_dir=_dir_option())
    settings = settings_from(config, profile, model, device, language, no_color, verbose, quiet)
    if chunk_seconds:
        settings = settings.with_overrides(chunking=_chunk_overrides(settings, chunk_seconds))
    proj = Project.open(root)
    _print_plan(proj, settings, max_chunks=max_chunks)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
@config_app.command("show")
@handle_errors
def config_show(as_json: bool = typer.Option(False, "--json")) -> None:
    """Print the effective configuration."""
    from lecturetron.config import config_file_path

    settings = settings_from()
    if as_json:
        json_out(settings.model_dump(mode="json"))
        return
    console.print(Syntax(settings.model_dump_json(indent=2), "json", background_color="default"))
    console.print(f"[dim]user config: {config_file_path()} (may not exist)[/]")


@config_app.command("path")
def config_path_cmd() -> None:
    """Print the config file locations."""
    from lecturetron.config import config_file_path

    settings = settings_from()
    table = make_table("paths", [("kind", "dim"), ("path", "")])
    table.add_row("config", str(config_file_path()))
    table.add_row("data", str(settings.paths.data_dir))
    table.add_row("projects", str(settings.paths.projects_dir))
    table.add_row("models", str(settings.paths.models_dir))
    table.add_row("cache", str(settings.paths.cache_dir))
    console.print(table)


@config_app.command("init")
@handle_errors
def config_init(force: bool = typer.Option(False, "--force")) -> None:
    """Write a commented starter config file."""

    from lecturetron.config import config_file_path

    path = config_file_path()
    if path.exists() and not force:
        fail(f"{path} already exists (use --force to overwrite)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_STARTER_CONFIG, encoding="utf-8")
    console.print(f"[green]wrote[/] {path}")


@config_app.command("get")
@handle_errors
def config_get(
    key: str = typer.Argument(..., help="Dotted key, e.g. chunking.target_seconds"),
) -> None:
    """Print one configuration value."""
    settings = settings_from()
    data = settings.model_dump(mode="json")
    node: Any = data
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            fail(f"unknown config key: {key}")
        node = node[part]
    console.print_json(json.dumps(node, ensure_ascii=False, default=str))


@config_app.command("set")
@handle_errors
def config_set(
    key: str = typer.Argument(..., help="Dotted key, e.g. chunking.target_seconds"),
    value: str = typer.Argument(...),
) -> None:
    """Persist a configuration value to the user config file."""
    from lecturetron.config import config_file_path
    from lecturetron.config.settings import dump_toml

    path = config_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if path.is_file():
        import tomllib

        data = tomllib.loads(path.read_text(encoding="utf-8"))

    parts = key.split(".")
    node = data
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            fail(f"cannot set {key}: {part} is not a table")
    node[parts[-1]] = _parse_value(value)

    path.write_text(dump_toml(data), encoding="utf-8")
    console.print(f"[green]set[/] {key} = {node[parts[-1]]!r} in {path}")


@config_app.command("env")
def config_env_cmd(as_json: bool = typer.Option(False, "--json")) -> None:
    """List LECTURETRON_* environment overrides currently in effect."""
    import os

    from lecturetron.config.settings import ENV_PREFIX

    found = {k: v for k, v in os.environ.items() if k.startswith(ENV_PREFIX)}
    if as_json:
        json_out(found)
        return
    if not found:
        console.print(f"[dim]no {ENV_PREFIX}* variables set[/]")
        console.print(f"[dim]example: {ENV_PREFIX}MODEL__DEVICE=cuda[/]")
        return
    table = make_table("env overrides", [("variable", "bold"), ("value", "")])
    for key, value in sorted(found.items()):
        table.add_row(key, value)
    console.print(table)


# ---------------------------------------------------------------------------
# live / tui
# ---------------------------------------------------------------------------
@app.command("record")
@handle_errors
def record_cmd(
    output: Path = typer.Argument(..., help="Where to write the recording."),
    device: int = typer.Option(None, "--device", help="Input device index."),
    sample_rate: int = typer.Option(16_000, "--sample-rate"),
    channels: int = typer.Option(1, "--channels"),
    duration: float = typer.Option(None, "--duration", help="Stop after N seconds."),
) -> None:
    """Record from a microphone into a wav that `lecturetron project add` accepts."""
    import time

    try:
        import sounddevice as sd
    except ImportError:
        fail("recording needs `pip install 'lecturetron[live]'`")
        return

    from lecturetron.audio.io import write_wav

    frames: list[Any] = []
    limit = int(duration * sample_rate) if duration else 0
    started = time.perf_counter()

    def callback(indata: Any, frames_count: int, _time: Any, status: Any) -> None:
        frames.append(indata.copy())
        if not limit:
            done = len(frames) * frames_count / sample_rate
            sys.stdout.write(f"\r  recording {done:.0f}s - press Enter to stop")
            sys.stdout.flush()

    console.print("[cyan]recording[/] (Ctrl+C to stop)")
    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=channels,
            device=device,
            callback=callback,
        ):
            while not limit:
                typer.prompt("", default="", show_default=False, prompt_suffix="")
                break
            if limit:
                import time as _time

                deadline = started + (limit / sample_rate)
                while _time.perf_counter() < deadline:
                    _time.sleep(0.25)
    except KeyboardInterrupt:
        pass

    elapsed = time.perf_counter() - started
    import numpy as np

    audio = np.concatenate(frames, axis=0) if frames else np.zeros((1, channels), dtype="float32")
    path = write_wav(output, audio, sample_rate, subtype="PCM_16")
    console.print(f"[green]recorded[/] {elapsed:.0f}s -> {path}")


@app.command("tui")
@handle_errors
def tui_cmd(project: str = typer.Argument(None, help="Project to open in the TUI.")) -> None:
    """Open the terminal UI for browsing and running projects."""
    try:
        from lecturetron.tui.app import LectureTronApp
    except ImportError:
        fail("the TUI needs `pip install 'lecturetron[tui]'` (textual)")
        return
    LectureTronApp(project_name=project).run()


@app.command("clean")
@handle_errors
def clean_cmd(
    project: str = typer.Argument(...),
    projects_dir: Path | None = typer.Option(None, "--dir"),
    cache: bool = typer.Option(False, "--cache", help="Also drop cached chunk results."),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Remove derived artefacts (prepared audio, chunk wavs) but keep transcripts."""
    import shutil

    proj = _open(project, projects_dir)
    targets = [proj.audio_dir / "prepared.wav", *proj.chunks_dir.glob("*.wav")]
    if cache:
        targets.append(proj.db_path)
        for sidecar in proj.db_path.parent.glob(proj.db_path.name + "-*"):
            targets.append(sidecar)

    if not targets:
        console.print("[dim]nothing to clean[/]")
        return
    for path in targets:
        console.print(f"  remove {path.relative_to(proj.root)}")
    if not yes:
        typer.confirm("proceed?", abort=True)
    for path in targets:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    console.print("[green]cleaned[/]")


@app.command("convert")
@handle_errors
def convert_cmd(
    repo: Annotated[str, typer.Argument(help="HF repo id of the Whisper checkpoint.")],
    out: Annotated[Path, typer.Argument(help="Output directory for the converted model.")],
    quantization: Annotated[str, typer.Option("--quantization", "-q")] = "int8",
    compute_type: Annotated[str, typer.Option("--compute-type")] = "int8_float16",
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite an existing conversion.")
    ] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """Convert a Whisper finetune into CTranslate2 format so faster-whisper can load it.

    faster-whisper reads `model.bin`, which only a converted build has. A plain
    `transformers` checkpoint ships `model.safetensors` and will not load
    directly - this command bridges that gap. CPU only; no GPU needed.
    """
    from lecturetron.backends.whisper import convert_to_ctranslate2

    table = make_table("conversion", [("field", "dim"), ("value", "")])
    table.add_row("source", repo)
    table.add_row("output", str(out))
    table.add_row("quantization", quantization)
    table.add_row("compute_type", compute_type)
    table.add_row("size", "~0.5 GB int8" if quantization == "int8" else "varies")
    console.print(table)

    if dry_run:
        console.print("\n[dim]dry run - nothing written[/]")
        return

    try:
        path = convert_to_ctranslate2(
            repo, out, quantization=quantization, compute_type=compute_type, force=force
        )
    except Exception as exc:
        fail(f"conversion failed: {exc}")
        return

    console.print(f"\n[green]converted[/] {path}")
    console.print("[dim]point LECTURETRON at it:[/]")
    console.print("  lecturetron config set model.model_id whisper-small")
    console.print(f"  # then set the spec repo in lecturetron/types/model.py to: {path}")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _backend_window_seconds(settings: Any) -> float | None:
    """The selected backend's per-call audio ceiling, without loading weights.

    Backends declare their window as class-level metadata, so this is a lookup
    rather than an instantiation. `plan` needs it because a plan built against a
    30 s window is invalid for a 60 min engine, and vice versa.
    """
    from lecturetron.backends.registry import create_backend

    try:
        return create_backend(settings).window_seconds
    except Exception:
        return None


def _probe_http(base_url: str) -> bool:
    """Can we actually reach the ASR server the user configured?"""
    try:
        import httpx

        with httpx.Client(timeout=2.0) as client:
            client.get(f"{base_url.rstrip('/')}/models")
        return True
    except Exception:
        return False


def _served_model_hint(settings: Any) -> str:
    """What an HTTP run would ask the server to load."""
    from lecturetron.backends.registry import resolve_variant

    try:
        spec, variant = resolve_variant(
            settings.model.model_id, quantization=settings.model.quantization
        )
    except Exception:
        return ""
    return variant.repo if variant is not None else (spec.repo or "")


def _print_variants(rows: list[dict[str, Any]]) -> None:
    """`lecturetron models --quant`: every declared variant, smallest first."""
    from lecturetron.types.model import CATALOG

    table = make_table(
        "quantized variants",
        [
            ("model", "bold cyan"),
            ("variant", "cyan"),
            ("format", "dim"),
            ("runtime", "dim"),
            ("bits", "dim"),
            ("~GB", "dim"),
            ("repo", "dim"),
        ],
    )
    for spec in CATALOG:
        if not spec.quantizations:
            table.add_row(
                spec.id, "[dim](base checkpoint)", spec.stack, "-", "-", "-", spec.repo or "-"
            )
            continue
        for variant in sorted(spec.quantizations, key=lambda q: q.approx_weights_gb):
            mark = "[green]*[/]" if variant.verified else " "
            table.add_row(
                spec.id,
                f"{mark}{variant.id}",
                variant.format,
                variant.runtime,
                f"{variant.bits:g}" if variant.bits else "-",
                f"{variant.approx_weights_gb:.2f}" if variant.approx_weights_gb else "?",
                variant.repo,
            )
    console.print(table)
    console.print(
        "\n[dim]* = repo verified from upstream docs or the Hub API. "
        "Sizes are estimates; run scripts/bench.py to measure.[/]"
    )
    console.print("[dim]use with: lecturetron run <project> --model qwen3-asr-1.7b@gguf-q6_k_xl[/]")
    console.print(
        "[dim]most GGUF runtimes are consumed over HTTP: set model.runtime=http and"
        " model.base_url, then any GGUF variant above works against a local server."
        " See docs/research/gguf-ecosystem.md.[/]"
    )


def _dir_option() -> Path | None:
    return None


def _chunk_overrides(settings: Any, chunk_seconds: float) -> dict[str, Any]:
    """``--chunk-seconds`` sets a coherent target/max/min triple."""
    current = settings.chunking
    max_seconds = max(30.0, chunk_seconds * 1.5)
    return {
        "target_seconds": chunk_seconds,
        "max_seconds": max_seconds,
        "min_seconds": min(current.min_seconds, max(1.0, chunk_seconds * 0.5)),
    }


def _open(name: str, projects_dir: Path | None) -> Project:
    return Project.open(resolve_project(name, projects_dir=projects_dir))


def _print_plan(proj: Any, settings: Any, max_chunks: int = 20) -> None:
    from lecturetron.audio.io import to_mono_16k
    from lecturetron.audio.plan import ChunkPlanner
    from lecturetron.audio.vad import detect_speech

    target = proj.prepared_audio
    if not target.is_file():
        if len(proj.sources) == 1:
            target = to_mono_16k(
                proj.sources[0].resolved,
                target=target,
                ffmpeg_binary=settings.audio.ffmpeg_binary,
            )
            # Record what the file was built under, otherwise the next `run`
            # treats it as stale and decodes the source a second time.
            proj.prepare_fingerprint = settings.prepare_fingerprint()
            proj.save()
        else:
            console.print("[yellow]multi-file project: run `lecturetron run` to prepare audio[/]")
            return

    from lecturetron.audio.io import AudioStore

    store = AudioStore(target, sample_rate=settings.audio.target_sample_rate)
    vad = detect_speech(
        store.path,
        sample_rate=store.sample_rate,
        cfg=settings.chunking.vad,
        total_duration=store.duration,
    )
    # A plan printed with a different window than `run` would use is worse than
    # no plan at all, so ask the selected backend for its ceiling without
    # loading any weights.
    window = _backend_window_seconds(settings)
    plan = ChunkPlanner(
        cfg=settings.chunking,
        source_digest=proj.audio_digest(),
        window_seconds=window,
    ).plan(vad, store.duration)

    console.print(Panel(plan.describe(), title="chunk plan", border_style="cyan"))
    table = make_table(
        "chunks",
        [("#", "dim"), ("core", "dim"), ("audio", "dim"), ("pad L/R", "dim"), ("kind", "dim")],
    )
    for chunk in plan.chunks[:max_chunks]:
        table.add_row(
            str(chunk.index),
            f"{chunk.core.start:.1f}-{chunk.core.end:.1f}",
            f"{chunk.audio.start:.1f}-{chunk.audio.end:.1f}",
            f"{chunk.overlap_before:.1f}/{chunk.overlap_after:.1f}",
            chunk.kind.value,
        )
    console.print(table)
    if len(plan) > max_chunks:
        console.print(f"[dim]... {len(plan) - max_chunks} more[/]")
    console.print(f"[dim]fingerprint: {plan.fingerprint}[/]")


def _state_badge(state: str) -> str:
    colours = {
        "done": "green",
        "running": "cyan",
        "failed": "red",
        "interrupted": "yellow",
        "pending": "dim",
        "paused": "yellow",
    }
    colour = colours.get(state, "white")
    return f"[{colour}]{state}[/{colour}]"


def _state_colour(state: str) -> str:
    return {
        "done": "green",
        "running": "cyan",
        "failed": "red",
        "interrupted": "yellow",
    }.get(state, "blue")


def _hms(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _parse_value(value: str) -> Any:
    import json as _json

    try:
        return _json.loads(value)
    except json.JSONDecodeError:
        return value


def _settings_digest(settings: Any) -> dict[str, Any]:
    return {
        "data_dir": str(settings.paths.data_dir),
        "projects_dir": str(settings.paths.projects_dir),
        "model": settings.model.model_id or settings.model.backend,
        "device": settings.model.device,
        "language": settings.model.language,
        "chunk_seconds": settings.chunking.target_seconds,
        "denoise": settings.denoise.method if settings.denoise.active else "off",
    }


_STARTER_CONFIG = """\
# LECTURETRON user configuration
# Docs: docs/configuration.md

[paths]
# projects_dir = "~/Documents/lectures"
# models_dir = "~/Documents/lecturetron-models"

[audio]
target_sample_rate = 16000
channels = 1

[denoise]
enabled = true
method = "spectral_gate"        # none | spectral_gate | noisereduce | afftdn
loudness = "rms"
target_dbfs = -20.0
max_gain_db = 18.0

[chunking]
target_seconds = 30.0          # goal length of one chunk
max_seconds = 45.0             # hard cap (also the model's window)
context_before = 2.0           # extra audio before the core
context_after = 2.0            # extra audio after the core
parallel_chunks = 1            # >1 only makes sense on CPU

[chunking.vad]
backend = "energy"             # energy | silero | none
min_silence_ms = 300
speech_pad_ms = 200

[model]
model_id = "whisper-large-v3-turbo"
device = "auto"                # auto | cuda | cpu
quantization = "auto"
language = "fa"
task = "transcribe"
beam_size = 5
word_timestamps = true

[postprocess]
persian_normalize = true
persian_digits = true
fix_half_space = true

[llm]
# enabled = true
# role = "corrector"           # none | corrector | multimodal
# base_url = "http://127.0.0.1:8080/v1"
# model = "qwen2.5-7b-instruct"

[runtime]
log_level = "INFO"
resume = true
use_cache = true
"""

__all__ = ["app"]
