"""Shared CLI helpers: console, context wiring, error rendering."""

from __future__ import annotations

import contextlib
import functools
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypeVar

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from lecturetron.config import Settings, apply_profile, load_settings
from lecturetron.errors import LectureTronError
from lecturetron.logging_setup import get_logger, setup_logging
from lecturetron.pipeline.project import Project

__all__ = [
    "CommonOptions",
    "ConfigOpt",
    "DeviceOpt",
    "FormatsOpt",
    "LanguageOpt",
    "ModelOpt",
    "NoColorOpt",
    "ProfileOpt",
    "ProjectsDirOpt",
    "QuietOpt",
    "VerboseOpt",
    "console",
    "error_console",
    "fail",
    "handle_errors",
    "json_out",
    "make_table",
    "resolve_project",
    "resolve_settings",
    "settings_from",
]

log = get_logger(__name__)


def ensure_utf8_console() -> None:
    """Force UTF-8 on stdout/stderr.

    Persian output is a core feature, and the default Windows console code page
    (cp1252 / cp437) cannot represent it. Reconfiguring the Python streams is
    enough for rich and for tracebacks.
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if encoding in {"utf8", "utf8mb4"}:
            continue
        with contextlib.suppress(ValueError, OSError):  # pragma: no cover
            reconfigure(encoding="utf-8", errors="replace")


ensure_utf8_console()

console = Console()
error_console = Console(stderr=True)

T = TypeVar("T")

STYLE_OK = "bold green"
STYLE_WARN = "bold yellow"
STYLE_ERR = "bold red"


class CommonOptions:
    """Bundle of the options every command shares."""

    def __init__(
        self,
        config: Path | None = None,
        profile: str | None = None,
        model: str | None = None,
        device: str | None = None,
        language: str | None = None,
        no_color: bool = False,
        verbose: int = 0,
        quiet: bool = False,
    ) -> None:
        self.config = config
        self.profile = profile
        self.model = model
        self.device = device
        self.language = language
        self.no_color = no_color
        self.verbose = verbose
        self.quiet = quiet


# Shared option declarations, used with ``Annotated`` so each command can pick
# the ones it needs without repeating the flags and help text.
ConfigOpt = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Path to a config TOML file."),
]
ProfileOpt = Annotated[
    str | None,
    typer.Option("--profile", "-p", help="Settings profile (see: lecturetron profiles)."),
]
ModelOpt = Annotated[
    str | None,
    typer.Option("--model", "-m", help="Model id from the catalog (see: lecturetron models)."),
]
DeviceOpt = Annotated[
    str | None,
    typer.Option("--device", "-d", help="Compute device: auto, cuda, cpu."),
]
LanguageOpt = Annotated[
    str | None,
    typer.Option("--language", "-l", help="Spoken language code, e.g. fa or en."),
]
NoColorOpt = Annotated[bool, typer.Option("--no-color", help="Disable coloured output.")]
VerboseOpt = Annotated[
    int, typer.Option("-v", "--verbose", count=True, help="Increase log verbosity.")
]
QuietOpt = Annotated[bool, typer.Option("-q", "--quiet", help="Only errors.")]
FormatsOpt = Annotated[
    str | None,
    typer.Option("--formats", help="Comma separated: txt,srt,vtt,md,json,csv,docx."),
]
ProjectsDirOpt = Annotated[
    Path | None,
    typer.Option("--dir", help="Projects root directory."),
]


def settings_from(
    config: Path | None = None,
    profile: str | None = None,
    model: str | None = None,
    device: str | None = None,
    language: str | None = None,
    no_color: bool = False,
    verbose: int = 0,
    quiet: bool = False,
) -> Settings:
    """Build :class:`Settings` straight from the shared CLI options."""
    common = CommonOptions(config, profile, model, device, language, no_color, verbose, quiet)
    return resolve_settings(common)


def resolve_settings(
    common: CommonOptions,
    *,
    project_dir: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    """Build settings from CLI flags, profile, config files and env."""
    if common.no_color:
        console.no_color = True
        error_console.no_color = True

    level = (
        "DEBUG"
        if common.verbose > 1
        else "INFO"
        if common.verbose
        else "WARNING"
        if common.quiet
        else "INFO"
    )
    setup_logging(level, quiet=common.quiet or not console.is_terminal)

    settings = load_settings(
        config_path=common.config,
        project_dir=project_dir,
        overrides=overrides or {},
    )

    if common.profile:
        settings = apply_profile(settings, common.profile)

    model_overrides: dict[str, Any] = {}
    if common.model:
        model_overrides["model_id"] = common.model
    if common.device:
        model_overrides["device"] = common.device
    if common.language:
        model_overrides["language"] = common.language
    if model_overrides:
        settings = settings.with_overrides(model=model_overrides)

    if common.quiet:
        settings.runtime.progress = False

    settings.paths.ensure()
    return settings


def resolve_project(
    name_or_path: str | None,
    *,
    projects_dir: Path | None = None,
) -> Path:
    """Turn a project name into a path, accepting a direct path too."""
    if name_or_path is None:
        msg = "a project name or path is required"
        raise LectureTronError(msg)

    candidate = Path(name_or_path).expanduser()
    if (candidate / "project.json").is_file():
        return candidate

    base = projects_dir or _default_projects_dir()
    direct = base / name_or_path
    if (direct / "project.json").is_file():
        return direct

    msg = f"no project named {name_or_path!r} in {base}. List them with `lecturetron list`."
    raise LectureTronError(msg)


def _default_projects_dir() -> Path:
    return load_settings().paths.projects_dir


def handle_errors(func: Callable[..., T]) -> Callable[..., T]:
    """Render LECTURETRON errors as clean messages instead of tracebacks."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        try:
            return func(*args, **kwargs)
        except LectureTronError as exc:
            _print_error(str(exc))
            raise typer.Exit(code=1) from None
        except KeyboardInterrupt:
            error_console.print("\n[yellow]interrupted[/] - progress is saved, rerun to resume")
            raise typer.Exit(code=130) from None

    return wrapper


def _print_error(message: str) -> None:
    """Print an error without letting rich eat square brackets.

    Error text carries install hints like `lecturetron[audio]`, which rich would
    parse as a markup tag and silently drop. Printing a Text object keeps the
    message verbatim while still colouring the `error:` prefix.
    """
    error_console.print(Text("error: ", style=STYLE_ERR) + Text(message))


def fail(message: str, code: int = 1) -> None:
    _print_error(message)
    raise typer.Exit(code=code)


def json_out(payload: Any) -> None:
    console.print_json(json.dumps(payload, ensure_ascii=False, default=str))


def make_table(title: str, columns: list[tuple[str, str]]) -> Table:
    table = Table(title=title, title_justify="left", header_style="bold")
    for name, style in columns:
        table.add_column(name, style=style or None, overflow="fold")
    return table


def open_project(name_or_path: str | None, *, projects_dir: Path | None = None) -> Project:
    return Project.open(resolve_project(name_or_path, projects_dir=projects_dir))
