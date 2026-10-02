"""Logging setup: rich console handler + optional rotating file log."""

from __future__ import annotations

import logging
import logging.handlers
import os
from pathlib import Path

__all__ = ["get_logger", "setup_logging"]

_CONSOLE_FMT = "%(message)s"
_FILE_FMT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_ROOT_NAME = "lecturetron"
_configured = False


def _rich_handler(level: int) -> logging.Handler:
    try:
        from rich.console import Console
        from rich.logging import RichHandler
    except ImportError:  # pragma: no cover - rich is a hard dependency
        handler: logging.Handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_CONSOLE_FMT))
        handler.setLevel(level)
        return handler

    handler = RichHandler(
        console=Console(stderr=True, soft_wrap=True),
        show_time=level <= logging.DEBUG,
        show_path=level <= logging.DEBUG,
        rich_tracebacks=True,
        markup=False,
        omit_repeated_times=False,
    )
    handler.setFormatter(logging.Formatter(_CONSOLE_FMT))
    handler.setLevel(level)
    return handler


def setup_logging(
    level: str | int = "INFO",
    log_file: str | os.PathLike[str] | None = None,
    quiet: bool = False,
) -> logging.Logger:
    """Configure the ``lecturetron`` logger tree. Safe to call repeatedly."""
    global _configured

    logger = logging.getLogger(_ROOT_NAME)
    resolved = _resolve_level(level)
    logger.setLevel(resolved)

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    if not quiet:
        logger.addHandler(_rich_handler(resolved))

    if log_file is not None:
        path = Path(log_file).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            path,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(logging.Formatter(_FILE_FMT))
        file_handler.setLevel(resolved)
        logger.addHandler(file_handler)

    logger.propagate = False
    _configured = True
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced child logger, configuring the tree on first use."""
    if not _configured:
        setup_logging(os.environ.get("LECTURETRON_LOG", "INFO"))
    short = name.removeprefix(f"{_ROOT_NAME}.")
    if name == _ROOT_NAME:
        return logging.getLogger(_ROOT_NAME)
    return logging.getLogger(f"{_ROOT_NAME}.{short}")


def _resolve_level(level: str | int) -> int:
    if isinstance(level, int):
        return level
    return getattr(logging, level.upper(), logging.INFO)
