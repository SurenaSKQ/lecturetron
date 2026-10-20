"""Input records and helpers shared by the command implementations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lecturetron.config import Settings, load_settings
from lecturetron.errors import LectureTronError
from lecturetron.logging_setup import setup_logging
from lecturetron.pipeline.project import Project

__all__ = [
    "RequestOptions",
    "configure_logging",
    "format_hms",
    "open_project",
    "projects_root",
    "projects_root_label",
    "resolve_project",
    "settings_for",
    "user_config_path",
]


@dataclass(slots=True)
class RequestOptions:
    """The flags every command accepts, whatever the surface that collects them."""

    config: Path | None = None
    profile: str | None = None
    model: str | None = None
    device: str | None = None
    language: str | None = None
    no_color: bool = False
    verbose: int = 0
    quiet: bool = False


def configure_logging(
    options: RequestOptions,
    *,
    log_to_console: bool = True,
    settings: Settings | None = None,
) -> None:
    """Map the verbosity flags onto the logging setup.

    A surface with its own log view passes log_to_console=False, because a
    rich handler writing to stdout behind a full-screen interface corrupts
    the display. A CLI whose stdout is a pipe does the same, since the log
    lines would end up in whatever captured them.

    The level and the log file of the configuration are the floor. The
    verbosity flags raise the level, and the file is where the log goes
    when the configuration names one.
    """
    configured_level = settings.runtime.log_level if settings is not None else "INFO"
    configured_file = settings.runtime.log_file if settings is not None else None

    level = configured_level
    if options.quiet:
        level = "WARNING"
    elif options.verbose > 1:
        level = "DEBUG"
    elif options.verbose:
        # The configuration may ask for more than the flag does, and the flag
        # does not lower it.
        level = _more_verbose(configured_level, "INFO")
    setup_logging(
        level,
        log_file=configured_file,
        quiet=options.quiet or not log_to_console,
    )


#: The logging levels, from the most verbose to the least.
_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}


def _more_verbose(left: str, right: str) -> str:
    """The more verbose of two levels."""
    if _LEVELS.get(left, 20) <= _LEVELS.get(right, 20):
        return left
    return right


def settings_for(
    options: RequestOptions,
    *,
    project_dir: Path | None = None,
    overrides: dict[str, Any] | None = None,
    log_to_console: bool = True,
) -> Settings:
    """Build Settings from user config, project config, env and the request."""
    settings = load_settings(
        config_path=options.config,
        project_dir=project_dir,
        overrides=overrides or {},
    )
    if options.profile:
        from lecturetron.config import apply_profile

        settings = apply_profile(settings, options.profile)

    # The logging is set up once the settings and the profile are known, so
    # the level and the log file of the configuration take effect.
    configure_logging(options, log_to_console=log_to_console, settings=settings)

    model_overrides: dict[str, Any] = {}
    if options.model:
        model_overrides["model_id"] = options.model
    if options.device:
        model_overrides["device"] = options.device
    if options.language:
        model_overrides["language"] = options.language
    if model_overrides:
        settings = settings.with_overrides(model=model_overrides)

    if options.quiet:
        settings.runtime.progress = False

    settings.paths.ensure()
    return settings


def projects_root(settings: Settings) -> Path:
    """The directory that holds every project."""
    return settings.paths.projects_root


def projects_root_label(settings: Settings | None = None, *, full: bool = False) -> str:
    """The projects directory, shortened so it fits in a sidebar.

    A reader who opens a surface and sees no projects needs to know which
    directory was looked at, and the full path is too long for a narrow
    pane. The full path is what a tooltip shows.
    """
    root = projects_root(settings if settings is not None else load_settings())
    if full:
        return str(root)
    parts = root.parts
    if len(parts) > 2:
        return f".../{parts[-2]}/{parts[-1]}"
    return str(root)


def resolve_project(name_or_path: str | None, *, projects_dir: Path | None = None) -> Path:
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

    msg = f"no project named {name_or_path!r} in {base}. List the projects from this surface."
    raise LectureTronError(msg)


def open_project(name_or_path: str | None, *, projects_dir: Path | None = None) -> Project:
    """Resolve then load a project."""
    return Project.open(resolve_project(name_or_path, projects_dir=projects_dir))


def format_hms(seconds: float) -> str:
    """Render a duration as 1h02m03s, 2m03s or 3s."""
    seconds = max(0.0, float(seconds))
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def user_config_path() -> Path:
    """The user config file, which may not exist yet."""
    from lecturetron.config import config_file_path

    return config_file_path()


def _default_projects_dir() -> Path:
    return load_settings().paths.projects_root
