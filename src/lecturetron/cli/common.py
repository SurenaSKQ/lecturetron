"""Shared CLI helpers: console, option declarations, error rendering."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, TypeVar

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from lecturetron.config.settings import Settings
from lecturetron.errors import LectureTronError

__all__ = [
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
    "apply_console_settings",
    "console",
    "error_console",
    "fail",
    "handle_errors",
    "json_out",
    "make_table",
]


console = Console()
error_console = Console(stderr=True)


def ensure_utf8_console(enabled: bool = True) -> None:
    """Force UTF-8 on stdout/stderr.

    Persian output is a core feature, and the default Windows console code page
    (cp1252 / cp437) cannot represent it. Reconfiguring the Python streams is
    enough for rich and for tracebacks.

    The runtime.unicode setting turns the forcing off, for a console that
    already speaks UTF-8 and would rather keep its own code page.
    """
    if not enabled:
        return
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


def apply_console_settings(settings: Settings) -> None:
    """Apply the console settings of the configuration.

    The no_color flag covers the terminal only, and a user who asked for no
    colour in the config file got colour anyway. The unicode setting says the
    console already speaks UTF-8 and would rather keep its own code page.
    """
    if settings.runtime.no_color:
        console.no_color = True
        error_console.no_color = True
    ensure_utf8_console(settings.runtime.unicode)


def _utf8_forced_at_import() -> bool:
    """Whether the import time call forces UTF-8 on the console.

    The setting lives in the config file, and the file is not read at import
    time. The environment override carries the same value and is read here.
    """
    value = os.environ.get("LECTURETRON_RUNTIME__UNICODE", "").strip().lower()
    return value not in {"0", "false", "no", "off"}


# The safety net. A Persian transcript on a console that cannot represent it
# raises, and the settings are not known yet.
ensure_utf8_console(_utf8_forced_at_import())


T = TypeVar("T")

STYLE_OK = "bold green"
STYLE_WARN = "bold yellow"
STYLE_ERR = "bold red"

# Shared option declarations, used with Annotated so each command picks the
# ones it needs instead of repeating the flags and help text. lecturetron.ops
# turns the collected values into settings; the declarations stay here because
# they describe a terminal, not a command.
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


def handle_errors(func: Callable[..., T]) -> Callable[..., T]:
    """Render LECTURETRON errors as clean messages instead of tracebacks."""

    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> T:
        try:
            return func(*args, **kwargs)
        except LectureTronError as exc:
            _print_error(str(exc))
            raise typer.Exit(code=1) from None
        except KeyboardInterrupt:
            error_console.print("\n[yellow]interrupted[/]: progress is saved, rerun to resume")
            raise typer.Exit(code=130) from None

    return wrapper


def _print_error(message: str) -> None:
    """Print an error without letting rich eat square brackets.

    Error text carries install hints like lecturetron[audio], which rich would
    parse as a markup tag and silently drop. Printing a Text object keeps the
    message verbatim while still colouring the error: prefix.
    """
    # The console may still be on the code page of the platform, and the
    # message can carry Persian. The forcing is the last line of defence.
    ensure_utf8_console()
    error_console.print(Text("error: ", style=STYLE_ERR) + Text(message))


def fail(message: str, code: int = 1) -> None:
    _print_error(message)
    raise typer.Exit(code=code)


def json_out(payload: object) -> None:
    console.print_json(json.dumps(payload, ensure_ascii=False, default=str))


def make_table(title: str, columns: list[tuple[str, str]]) -> Table:
    table = Table(title=title, title_justify="left", header_style="bold")
    for name, style in columns:
        table.add_column(name, style=style or None, overflow="fold")
    return table
