"""LECTURETRON command line interface.

Every command parses flags, hands the work to lecturetron.ops and renders the
result with rich. The TUI and the PyQt GUI call the same ops functions, so a
command that works here works there.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.panel import Panel
from rich.syntax import Syntax

from lecturetron import __app_name__, __version__
from lecturetron.cli.common import (
    ConfigOpt,
    DeviceOpt,
    FormatsOpt,
    LanguageOpt,
    ModelOpt,
    NoColorOpt,
    ProfileOpt,
    ProjectsDirOpt,
    QuietOpt,
    VerboseOpt,
    apply_console_settings,
    console,
    error_console,
    fail,
    handle_errors,
    json_out,
    make_table,
)
from lecturetron.config.settings import Settings, projects_dir_override
from lecturetron.errors import LectureTronError
from lecturetron.ops import (
    RequestOptions,
    RunControl,
    RunOptions,
    add_sources,
    clean_project,
    config_env_vars,
    config_get,
    config_init,
    config_paths,
    config_set,
    config_view,
    convert_model,
    create_project,
    doctor_report,
    export_transcript,
    format_hms,
    hub_check,
    list_projects,
    model_fits,
    models_rows,
    plan_for,
    probe_files,
    profiles_rows,
    project_info,
    record_audio,
    remove_project,
    resolve_project,
    resume_project,
    run_project,
    settings_for,
    settings_for_run,
    transcript_window,
    variant_rows,
    vram_picture,
)

app = typer.Typer(
    name="lecturetron",
    help=(
        "Terminal-first transcription for long lectures.\n\n"
        "Typical flow:\n"
        "  lecturetron project new 'CS101 - week 1' recording.m4a\n"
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


def _options(
    config: Path | None,
    profile: str | None,
    model: str | None,
    device: str | None,
    language: str | None,
    no_color: bool,
    verbose: int,
    quiet: bool,
) -> RequestOptions:
    if no_color:
        console.no_color = True
        error_console.no_color = True
    return RequestOptions(
        config=config,
        profile=profile,
        model=model,
        device=device,
        language=language,
        no_color=no_color,
        verbose=verbose,
        quiet=quiet,
    )


def _settings(options: RequestOptions) -> Settings:
    """Settings for a command that takes no project, honouring a piped stdout."""
    settings = settings_for(options, log_to_console=console.is_terminal)
    apply_console_settings(settings)
    return settings


@app.callback(invoke_without_command=True)
def main_callback(
    version: VersionOpt = False,
) -> None:
    """Root callback: handle --version."""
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
    options = _options(config, profile, model, device, language, no_color, verbose, quiet)
    report = doctor_report(options)

    if as_json:
        json_out(report.as_json())
        return

    table = make_table(
        f"{__app_name__} {__version__} - doctor", [("check", ""), ("", ""), ("detail", "dim")]
    )
    for check in report.checks:
        mark = "[green]ok[/]" if check.ok else "[yellow]missing[/]"
        table.add_row(check.name, mark, check.detail)
    console.print(table)

    vram = vram_picture()
    free = vram["free_gb"]

    ready = [entry for entry in report.models if entry["usable"]]
    if ready:
        console.print(
            f"\n[bold]Available models for this machine[/] "
            f"(~{vram['total_gb']:.1f} GiB VRAM, {free:.1f} GiB free)"
        )
        for entry in ready:
            needed = entry["min_vram_gb"]
            fits = model_fits(needed, free)
            mark = "[green]fits[/]" if fits else "[yellow]tight[/]"
            console.print(f"  {mark} {entry['id']:<26} {entry['label']}")
    else:
        console.print(
            Panel(
                "No catalog entry has a checkpoint id configured.\n"
                "Set `repo` for each entry in src/lecturetron/types/model.py,\n"
                "then see docs/research/ for the questions behind each engine.",
                title="models not configured",
                border_style="yellow",
            )
        )
    console.print(f"\n[dim]config: {report.config_dir}[/]")


def _print_hub_check() -> None:
    """Ask the Hub what changed and print the answer."""
    try:
        changes = hub_check()
    except ImportError:
        console.print(
            "\n[dim]Hub refresh requires the `llm-local` extra; see docs/research/llm.txt[/]"
        )
        return
    console.print("\n[bold]Hub check[/]")
    for line in changes:
        console.print(f"  {line}")


@app.command("models")
@handle_errors
def models_cmd(
    as_json: bool = typer.Option(False, "--json", help="Machine readable output."),
    refresh: bool = typer.Option(False, "--refresh", help="Check HuggingFace for updates."),
    quant: bool = typer.Option(
        False, "--quant", help="Show quantized variants and their approximate sizes."
    ),
) -> None:
    """List catalog engines with VRAM needs and Persian support."""
    if quant:
        _print_variants(variant_rows())
        return
    rows = models_rows()
    if as_json:
        json_out(rows)
        if refresh:
            # The check goes beside the payload, not into it. A script reads
            # the payload and the check is for the reader.
            _print_hub_check()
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
        _print_hub_check()


@app.command("profiles")
@handle_errors
def profiles_cmd(as_json: bool = typer.Option(False, "--json")) -> None:
    """Show the built-in settings profiles."""
    if as_json:
        _print_report("profiles", None, None)
        return
    table = make_table("profiles", [("name", "bold cyan"), ("description", "")])
    for name, description in profiles_rows():
        table.add_row(name, description)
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
    projects_dir: ProjectsDirOpt = None,
    move: bool = typer.Option(False, "--move", help="Move sources instead of copying."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only probe the inputs."),
) -> None:
    """Create a project and attach one or more audio files."""
    result = create_project(
        name,
        list(sources or []),
        title=title,
        language=language,
        projects_dir=projects_dir,
        move=move,
        dry_run=dry_run,
    )
    for file_name, info in result.files:
        console.print(
            f"  {file_name}: {format_hms(info.duration)}, "
            f"{info.channels}ch @ {info.sample_rate} Hz, {info.codec}"
        )

    if result.dry_run:
        console.print(f"[green]ok[/] {len(result.files)} file(s), {result.total_hms} total")
        return

    console.print(f"\n[green]created[/] {result.name} at {result.root}")
    console.print(f"  {result.total_hms} of audio, {len(result.files)} file(s)")
    console.print(f"[dim]next: lecturetron run {result.name} --profile tiny-vram[/]")


@project_app.command("add")
@handle_errors
def project_add(
    name: str = typer.Argument(..., help="Project name or path."),
    sources: list[Path] = typer.Argument(..., help="Additional audio files."),
    projects_dir: ProjectsDirOpt = None,
    move: bool = typer.Option(False, "--move"),
) -> None:
    """Attach more audio to an existing project (e.g. part 2 of a lecture)."""
    result = add_sources(name, list(sources), projects_dir=projects_dir, move=move)
    for file_name, info in result.files:
        console.print(f"  + {file_name} ({format_hms(info.duration)})")
    console.print(f"[green]project now holds {result.total_hms}[/]")


@project_app.command("list")
@app.command("list")
@handle_errors
def project_list(
    projects_dir: ProjectsDirOpt = None,
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """List known projects."""
    rows = list_projects(projects_dir=projects_dir)
    if not rows:
        from lecturetron.config import load_settings

        base = projects_dir or load_settings().paths.projects_root
        console.print(f"[dim]no projects in {base}[/]")
        return

    if as_json:
        json_out([row.summary for row in rows])
        return

    table = make_table(
        "projects",
        [("name", "bold cyan"), ("state", ""), ("audio", ""), ("updated", "dim"), ("path", "dim")],
    )
    for row in rows:
        table.add_row(
            row.name,
            _state_badge(row.state),
            row.total_hms,
            row.updated_at,
            row.error or row.path,
        )
    console.print(table)


@project_app.command("info")
@handle_errors
def project_info_cmd(
    name: str = typer.Argument(...),
    projects_dir: ProjectsDirOpt = None,
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Show a project manifest, runs and cached state."""
    details = project_info(name, projects_dir=projects_dir)
    if as_json:
        json_out(details.as_json())
        return

    console.print(Panel(details.path, title=details.title, border_style="cyan"))
    table = make_table("project", [("field", "dim"), ("value", "")])
    table.add_row("state", _state_badge(details.state))
    table.add_row("language", details.language)
    table.add_row("audio", f"{details.total_hms} in {len(details.sources)} file(s)")
    table.add_row("created", details.created_at)
    table.add_row("updated", details.updated_at)
    console.print(table)

    if details.state_db:
        db = details.state_db
        cache = make_table("cache", [("field", "dim"), ("value", "")])
        cache.add_row("chunks", str(db["chunks"]))
        cache.add_row("segments", str(db["segments"]))
        cache.add_row("db size", f"{db['size_bytes'] / 1024:.1f} KiB")
        if db["realtime_factor"]:
            cache.add_row("avg realtime", f"{db['realtime_factor']}x")
        console.print(cache)

    if details.exports:
        table2 = make_table("exports", [("file", ""), ("size", "dim")])
        for entry in details.exports:
            table2.add_row(str(entry["name"]), f"{entry['size_bytes'] / 1024:.1f} KiB")
        console.print(table2)


@project_app.command("remove")
@handle_errors
def project_remove(
    name: str = typer.Argument(...),
    projects_dir: ProjectsDirOpt = None,
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Delete a project directory."""
    root = resolve_project(name, projects_dir=projects_dir)
    if not yes:
        console.print(f"[red]this deletes {root} and everything in it[/]")
        typer.confirm("continue?", abort=True)
    remove_project(name, projects_dir=projects_dir)
    console.print(f"[green]removed[/] {root}")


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
    projects_dir: ProjectsDirOpt = None,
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
    options = _options(config, profile, model, device, language, no_color, verbose, quiet)
    run = RunOptions(
        formats=tuple(f.strip() for f in formats.split(",")) if formats else None,
        quantization=quantization,
        chunk_seconds=chunk_seconds,
        beam_size=beam_size,
        temperature=temperature,
        no_denoise=no_denoise,
        no_cache=no_cache,
        keep_chunks=keep_chunks,
        parallel=parallel,
        dry_run=dry_run,
        plan_only=plan_only,
        no_postprocess=no_postprocess,
    )

    from lecturetron.cli.progress import RichReporter

    _root, settings = settings_for_run(
        project,
        options=options,
        run=run,
        projects_dir=projects_dir,
        log_to_console=console.is_terminal,
    )
    apply_console_settings(settings)

    if run.plan_only:
        plan_info = plan_for(
            project,
            options=options,
            run=run,
            projects_dir=projects_dir,
            settings=settings,
            log_to_console=console.is_terminal,
        )
        if as_json:
            json_out(plan_info.as_json())
            return
        _print_plan(plan_info)
        return

    if run.dry_run:
        console.print("[yellow]dry run[/] using the deterministic echo backend, no model is loaded")

    reporter = RichReporter(enabled=settings.runtime.progress and not quiet)
    if as_json:
        reporter.enabled = False

    outcome = run_project(
        project,
        options=options,
        run=run,
        projects_dir=projects_dir,
        reporter=reporter,
        control=RunControl(),
        settings=settings,
    )
    if as_json and outcome.summary is not None:
        json_out(outcome.summary.line())
        return
    if outcome.summary is not None and outcome.summary.state.value != "done":
        fail(f"run finished with state {outcome.summary.state.value}")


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
    projects_dir: ProjectsDirOpt = None,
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
    """Continue an interrupted run: same as run, with cached chunks reused."""
    from lecturetron.cli.progress import RichReporter

    options = _options(config, profile, model, device, language, no_color, verbose, quiet)
    run = RunOptions(
        formats=tuple(f.strip() for f in formats.split(",")) if formats else None,
        quantization=quantization,
        chunk_seconds=chunk_seconds,
        beam_size=beam_size,
        temperature=temperature,
        no_denoise=no_denoise,
        no_cache=no_cache,
        keep_chunks=keep_chunks,
        parallel=parallel,
        dry_run=dry_run,
        plan_only=plan_only,
        no_postprocess=no_postprocess,
    )
    if not as_json:
        # The message would sit in front of the json output, and a script
        # that reads the output could not parse it.
        console.print("[cyan]resuming[/] (cached chunks are reused)")
    _root, settings = settings_for_run(
        project,
        options=options,
        run=run,
        projects_dir=projects_dir,
        log_to_console=console.is_terminal,
    )
    apply_console_settings(settings)
    if run.plan_only:
        plan_info = plan_for(
            project,
            options=options,
            run=run,
            projects_dir=projects_dir,
            settings=settings,
            log_to_console=console.is_terminal,
        )
        if as_json:
            json_out(plan_info.as_json())
            return
        _print_plan(plan_info)
        return
    reporter = RichReporter(enabled=settings.runtime.progress and not quiet)
    if as_json:
        reporter.enabled = False
    outcome = resume_project(
        project,
        options=options,
        run=run,
        projects_dir=projects_dir,
        reporter=reporter,
        control=RunControl(),
        settings=settings,
        log_to_console=console.is_terminal,
    )
    if as_json and outcome.summary is not None:
        json_out(outcome.summary.line())
        return
    if outcome.summary is not None and outcome.summary.state.value != "done":
        fail(f"run finished with state {outcome.summary.state.value}")


@app.command("status")
@handle_errors
def status_cmd(
    project: str = typer.Argument(...),
    projects_dir: ProjectsDirOpt = None,
) -> None:
    """Show completed and remaining work for a project."""
    details = project_info(project, projects_dir=projects_dir)
    console.print(
        Panel(details.state, title=details.name, border_style=_state_colour(details.state))
    )
    if not details.state_db:
        console.print("[dim]no runs recorded yet[/]")
        return

    stats = details.state_db
    table = make_table("progress", [("field", "dim"), ("value", "")])
    table.add_row("chunks cached", str(stats["chunks"]))
    table.add_row("segments", str(stats["segments"]))
    table.add_row("audio processed", format_hms(stats["audio_seconds"]))
    if stats["realtime_factor"]:
        table.add_row("avg realtime", f"{stats['realtime_factor']}x")
    console.print(table)

    run_table = make_table(
        "recent runs",
        [("id", "dim"), ("state", ""), ("model", ""), ("chunks", ""), ("rtf", "dim")],
    )
    for run in details.runs:
        run_table.add_row(
            str(run.get("id", "-")),
            _state_badge(str(run["state"])),
            str(run.get("model") or "-"),
            str(run.get("chunks") or "-"),
            f"{run['rtf']}x" if run.get("rtf") else "-",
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
    projects_dir: ProjectsDirOpt = None,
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
    options = _options(config, profile, model, device, language, no_color, verbose, quiet)
    settings = _settings(options)
    result = export_transcript(
        project,
        settings=settings,
        formats=[f.strip() for f in formats.split(",")] if formats else None,
        out=out,
        input_path=input,
        dry_run=dry_run,
        projects_dir=projects_dir,
    )
    if dry_run:
        console.print(
            f"[green]ok[/] {result.segment_count} segments, formats: {', '.join(result.formats)}"
        )
        return
    for path in result.paths:
        console.print(f"  [cyan]->[/] {path}")


@app.command("show")
@handle_errors
def show_cmd(
    project: str = typer.Argument(...),
    projects_dir: ProjectsDirOpt = None,
    start: float = typer.Option(0.0, "--start", help="From this timestamp (seconds)."),
    end: float = typer.Option(None, "--end", help="Until this timestamp (seconds)."),
    query: str = typer.Option("", "--query", "-q", help="Only the segments holding this text."),
    limit: int = typer.Option(30, "--limit", "-n"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Print the transcript in the terminal; --start and --end bound the range."""
    window = transcript_window(
        project,
        projects_dir=projects_dir,
        start=start,
        end=end,
        limit=limit,
        query=query,
    )
    if as_json:
        json_out([s.model_dump(mode="json", exclude_none=True) for s in window.segments])
        return

    table = make_table(f"{window.project} - transcript", [("time", "dim"), ("text", "")])
    for segment in window.segments:
        table.add_row(format_hms(segment.start), segment.text)
    console.print(table)
    if window.has_more:
        console.print(f"[dim]... {window.total_matches - len(window.segments)} more segments[/]")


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
    rows = probe_files(list(files))
    payload = []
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
    failures = 0
    for row in rows:
        if row.error:
            failures += 1
            error_console.print(f"[red]{row.path}: {row.error}[/]")
            continue
        info = row.info
        assert info is not None
        payload.append(
            {
                "file": str(row.path),
                "duration": info.duration,
                "sample_rate": info.sample_rate,
                "channels": info.channels,
                "codec": info.codec,
                "size_bytes": info.size_bytes,
                "hours": info.hours,
            }
        )
        table.add_row(
            row.path.name,
            format_hms(info.duration),
            str(info.sample_rate),
            str(info.channels),
            info.codec,
            f"{info.size_bytes / 1024 / 1024:.1f} MiB",
        )
    if as_json:
        json_out(payload)
        if failures:
            # The file that failed is missing from the payload, and a script
            # that read it could not tell the difference between a short file
            # and a missing one.
            raise typer.Exit(code=1)
        return
    console.print(table)
    if failures:
        raise typer.Exit(code=1)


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
    projects_dir: ProjectsDirOpt = None,
    chunk_seconds: Annotated[
        float | None, typer.Option("--chunk-seconds", help="Override the target chunk length.")
    ] = None,
    max_chunks: Annotated[int, typer.Option("--max-chunks", help="How many rows to print.")] = 20,
    as_json: bool = typer.Option(False, "--json", help="Machine readable output."),
) -> None:
    """Show the chunk plan without loading a model."""
    options = _options(config, profile, model, device, language, no_color, verbose, quiet)
    info = plan_for(
        project,
        options=options,
        run=RunOptions(chunk_seconds=chunk_seconds),
        projects_dir=projects_dir,
        log_to_console=console.is_terminal,
    )
    if as_json:
        json_out(info.as_json())
        return
    _print_plan(info, max_chunks=max_chunks)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
@config_app.command("show")
@handle_errors
def config_show(as_json: bool = typer.Option(False, "--json")) -> None:
    """Print the effective configuration."""
    view = config_view()
    if as_json:
        json_out(view.as_json())
        return
    console.print(Syntax(view.as_json_text(), "json", background_color="default"))
    console.print(f"[dim]user config: {view.path} (may not exist)[/]")


@config_app.command("path")
@handle_errors
def config_path_cmd(as_json: bool = typer.Option(False, "--json")) -> None:
    """Print the config file locations."""
    if as_json:
        json_out([{"kind": kind, "path": str(path)} for kind, path in config_paths()])
        return
    table = make_table("paths", [("kind", "dim"), ("path", "")])
    for kind, path in config_paths():
        table.add_row(kind, path)
    console.print(table)


@config_app.command("init")
@handle_errors
def config_init_cmd(force: bool = typer.Option(False, "--force")) -> None:
    """Write a commented starter config file."""
    path = config_init(force=force)
    console.print(f"[green]wrote[/] {path}")


@config_app.command("get")
@handle_errors
def config_get_cmd(
    key: str = typer.Argument(..., help="Dotted key, e.g. chunking.target_seconds"),
) -> None:
    """Print one configuration value."""
    console.print_json(json.dumps(config_get(key), ensure_ascii=False, default=str))


@config_app.command("set")
@handle_errors
def config_set_cmd(
    key: str = typer.Argument(..., help="Dotted key, e.g. chunking.target_seconds"),
    value: str = typer.Argument(...),
) -> None:
    """Persist a configuration value to the user config file."""
    path, parsed = config_set(key, value)
    console.print(f"[green]set[/] {key} = {parsed!r} in {path}")


@config_app.command("env")
@handle_errors
def config_env_cmd(as_json: bool = typer.Option(False, "--json")) -> None:
    """List LECTURETRON_* environment overrides currently in effect."""
    from lecturetron.config.settings import ENV_PREFIX

    found = config_env_vars()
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
    """Record from a microphone into a wav that the project add command accepts."""
    console.print("[cyan]recording[/] (Ctrl+C to stop)")
    if duration is not None:
        result = record_audio(
            output,
            device=device,
            sample_rate=sample_rate,
            channels=channels,
            duration=duration,
            on_progress=_progress_line,
        )
    else:
        result = _record_until_enter(output, device, sample_rate, channels)
    console.print(f"[green]recorded[/] {result.elapsed_s:.0f}s -> {result.path}")


def _progress_line(elapsed: float) -> None:
    sys.stdout.write(f"\r  recording {elapsed:.0f}s: press Enter to stop")
    sys.stdout.flush()


def _record_until_enter(
    output: Path,
    device: int | None,
    sample_rate: int,
    channels: int,
) -> Any:
    """Record on a worker thread while the main thread waits for Enter."""
    import threading

    stop = threading.Event()
    holder: dict[str, Any] = {}

    def work() -> None:
        holder["result"] = record_audio(
            output,
            device=device,
            sample_rate=sample_rate,
            channels=channels,
            on_progress=_progress_line,
            stop_event=stop,
        )

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        typer.prompt("", default="", show_default=False, prompt_suffix="")
    finally:
        stop.set()
        thread.join(timeout=15)
    sys.stdout.write("\n")
    sys.stdout.flush()
    if "result" not in holder:
        # The worker did not finish in time. The command used to raise a
        # KeyError, and the daemon thread kept writing the wav.
        msg = "the recording did not finish in time; the file may be incomplete"
        raise LectureTronError(msg)
    return holder["result"]


@app.command("tui")
@handle_errors
def tui_cmd(
    project: str = typer.Argument(None, help="Project to open in the TUI."),
    projects_dir: ProjectsDirOpt = None,
    as_json: bool = typer.Option(False, "--json", help="Print a report and exit."),
    report: str = typer.Option("auto", "--report", help="Which report to print."),
) -> None:
    """Open the terminal UI to browse projects and start runs."""
    with projects_dir_override(projects_dir):
        if as_json:
            _print_report(report, project, projects_dir)
            return
        try:
            from lecturetron.tui.app import LectureTronApp
        except ImportError:
            fail("the TUI needs `pip install 'lecturetron[tui]'` (textual)")
            return
        LectureTronApp(project_name=project).run()


@app.command("gui")
@handle_errors
def gui_cmd(
    project: str = typer.Argument(None, help="Project to open in the GUI."),
    projects_dir: ProjectsDirOpt = None,
    as_json: bool = typer.Option(False, "--json", help="Print a report and exit."),
    report: str = typer.Option("auto", "--report", help="Which report to print."),
) -> None:
    """Open the desktop GUI to browse projects and start runs."""
    with projects_dir_override(projects_dir):
        if as_json:
            _print_report(report, project, projects_dir)
            return
        from lecturetron.gui import launch

        try:
            launch(project_name=project)
        except ImportError as exc:
            fail(str(exc))


def _print_report(report: str, project: str | None, projects_dir: Path | None) -> None:
    """Print one of the reports a surface renders, as JSON."""
    from lecturetron.ops import report_payload

    json_out(report_payload(report, project=project, projects_dir=projects_dir))


@app.command("clean")
@handle_errors
def clean_cmd(
    project: str = typer.Argument(...),
    projects_dir: ProjectsDirOpt = None,
    cache: bool = typer.Option(False, "--cache", help="Also drop cached chunk results."),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Remove derived artefacts (prepared audio, chunk wavs) but keep transcripts."""
    result = clean_project(project, projects_dir=projects_dir, cache=cache, dry_run=True)
    if not result.removed:
        console.print("[dim]nothing to clean[/]")
        return
    for path in result.removed:
        console.print(f"  remove {path.name}")
    if not yes:
        typer.confirm("proceed?", abort=True)
    clean_project(project, projects_dir=projects_dir, cache=cache)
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

    faster-whisper reads model.bin, which only a converted build has. A plain
    transformers checkpoint ships model.safetensors and will not load directly,
    so this command bridges that gap. CPU only; no GPU needed.
    """
    table = make_table("conversion", [("field", "dim"), ("value", "")])
    table.add_row("source", repo)
    table.add_row("output", str(out))
    table.add_row("quantization", quantization)
    table.add_row("compute_type", compute_type)
    table.add_row("size", "~0.5 GB int8" if quantization == "int8" else "varies")
    console.print(table)

    if dry_run:
        console.print("\n[dim]dry run: nothing written[/]")
        return

    result = convert_model(
        repo,
        out,
        quantization=quantization,
        compute_type=compute_type,
        force=force,
    )
    console.print(f"\n[green]converted[/] {result.path}")
    console.print("[dim]point LECTURETRON at it:[/]")
    console.print("  lecturetron config set model.model_id whisper-small")
    console.print(f"  # then set the spec repo in lecturetron/types/model.py to: {result.path}")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _print_plan(info: Any, max_chunks: int = 20) -> None:
    """Render a PlanInfo as a panel plus a chunk table."""
    if info.needs_run_first:
        console.print("[yellow]multi-file project: run `lecturetron run` to prepare audio[/]")
        return
    plan = info.plan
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


def _print_variants(rows: list[Any]) -> None:
    """lecturetron models --quant: declared variants, smallest first."""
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
    for row in rows:
        if row.base_checkpoint:
            table.add_row(
                row.model, "[dim](base checkpoint)[/]", row.format, "-", "-", "-", row.repo
            )
            continue
        mark = "[green]*[/]" if row.verified else " "
        table.add_row(
            row.model,
            f"{mark}{row.variant}",
            row.format,
            row.runtime,
            row.bits,
            row.approx_gb,
            row.repo,
        )
    console.print(table)
    console.print(
        "\n[dim]* = repo checked against upstream docs or the Hub API. "
        "Sizes are estimates; run scripts/bench.py to measure.[/]"
    )
    console.print("[dim]use with: lecturetron run <project> --model qwen3-asr-1.7b@gguf-q6_k_xl[/]")
    console.print(
        "[dim]most GGUF runtimes load over HTTP: set model.runtime=http and"
        " model.base_url, then any GGUF variant above works against a local server."
        " See docs/research/gguf-ecosystem.txt.[/]"
    )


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


__all__ = ["app"]
