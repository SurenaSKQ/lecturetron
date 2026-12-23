"""Reading and writing configuration, shared by every surface."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from lecturetron.config import Settings, load_settings
from lecturetron.config.settings import (
    ENV_PREFIX,
    dump_toml,
    sys_version_at_least_311,
)
from lecturetron.errors import ConfigError
from lecturetron.logging_setup import get_logger

log = get_logger(__name__)

__all__ = [
    "STARTER_CONFIG",
    "ConfigView",
    "config_env_vars",
    "config_get",
    "config_init",
    "config_paths",
    "config_set",
    "config_view",
    "project_config_overrides",
    "project_config_reset",
    "project_config_set",
    "project_config_set_many",
]


STARTER_CONFIG = """\
# LECTURETRON user configuration
# Docs: docs/configuration.txt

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


@dataclass(slots=True)
class ConfigView:
    """The effective configuration plus where it came from."""

    settings: Settings
    path: Path
    exists: bool

    def as_json(self) -> dict[str, Any]:
        return self.settings.model_dump(mode="json")

    def as_json_text(self) -> str:
        """The settings as indented JSON, which is what config show prints."""
        return self.settings.model_dump_json(indent=2)


def config_view() -> ConfigView:
    """The effective settings and the user config file that shapes them."""
    from lecturetron.config import config_file_path

    path = config_file_path()
    return ConfigView(settings=load_settings(), path=path, exists=path.is_file())


def config_paths() -> list[tuple[str, str]]:
    """The directories LECTURETRON reads and writes, as (kind, path) pairs."""
    from lecturetron.config import config_file_path

    settings = load_settings()
    return [
        ("config", str(config_file_path())),
        ("data", str(settings.paths.data_dir)),
        ("projects", str(settings.paths.projects_root)),
        ("models", str(settings.paths.models_dir)),
        ("cache", str(settings.paths.cache_dir)),
    ]


def config_init(*, force: bool = False) -> Path:
    """Write a commented starter config file."""
    from lecturetron.config import config_file_path

    path = config_file_path()
    if path.exists() and not force:
        msg = f"{path} already exists (use force to overwrite)"
        raise ConfigError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(STARTER_CONFIG, encoding="utf-8")
    return path


def config_get(key: str) -> Any:
    """Read one dotted configuration value, e.g. chunking.target_seconds."""
    settings = load_settings()
    data = settings.model_dump(mode="json")
    node: Any = data
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            msg = f"unknown config key: {key}"
            raise ConfigError(msg)
        node = node[part]
    return node


def config_set(key: str, value: str) -> tuple[Path, Any]:
    """Persist one dotted configuration value to the user config file.

    The key has to name a field of the settings tree and the value has to fit
    it. A misspelled key or an out of range value used to reach the file, and
    every later command then failed to load the settings.
    """
    from lecturetron.config import config_file_path

    parsed = _parse_value(value)
    if parsed is None:
        msg = f"cannot set {key}: TOML has no null"
        raise ConfigError(msg)

    path = config_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if path.is_file():
        data = _read_toml(path)

    parts = key.split(".")
    node = data
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            msg = f"cannot set {key}: {part} is not a table"
            raise ConfigError(msg)
    node[parts[-1]] = parsed

    _validate_settings(data, key)

    path.write_text(dump_toml(data), encoding="utf-8")
    return path, parsed


def project_config_overrides(name: str, *, projects_dir: Path | None = None) -> dict[str, Any]:
    """Read the project-only overrides without applying global defaults."""
    from lecturetron.ops.common import open_project

    path = open_project(name, projects_dir=projects_dir).root / "lecturetron.toml"
    return _read_toml(path) if path.is_file() else {}


def project_config_set(
    name: str, key: str, value: str, *, projects_dir: Path | None = None
) -> tuple[Path, Any]:
    """Atomically set one validated override in a project's lecturetron.toml."""
    path, parsed = project_config_set_many(name, {key: value}, projects_dir=projects_dir)
    return path, parsed[key]


def project_config_set_many(
    name: str, values: dict[str, str], *, projects_dir: Path | None = None
) -> tuple[Path, dict[str, Any]]:
    """Validate and atomically write several project overrides together."""
    from lecturetron.ops.common import open_project

    parsed = {key: _parse_value(value) for key, value in values.items()}
    for key, value in parsed.items():
        if value is None:
            raise ConfigError(f"cannot set {key}: TOML has no null")
    project = open_project(name, projects_dir=projects_dir)
    path = project.root / "lecturetron.toml"
    data = _read_toml(path) if path.is_file() else {}
    for key, value in parsed.items():
        _set_dotted_value(data, key, value)
    _validate_settings(data, ", ".join(parsed))
    _atomic_write_toml(path, data)
    return path, parsed


def project_config_reset(
    name: str, key: str, *, projects_dir: Path | None = None
) -> tuple[Path, bool]:
    """Remove one project override so the next configuration layer applies."""
    from lecturetron.ops.common import open_project

    project = open_project(name, projects_dir=projects_dir)
    path = project.root / "lecturetron.toml"
    data = _read_toml(path) if path.is_file() else {}
    parts = key.split(".")
    if not parts or any(not part for part in parts):
        raise ConfigError(f"invalid setting key: {key}")
    stack: list[tuple[dict[str, Any], str]] = []
    node = data
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            return path, False
        stack.append((node, part))
        node = child
    removed = node.pop(parts[-1], None) is not None
    if removed:
        for parent, part in reversed(stack):
            child = parent.get(part)
            if isinstance(child, dict) and not child:
                del parent[part]
            else:
                break
        _validate_settings(data, key)
        _atomic_write_toml(path, data)
    return path, removed


def _set_dotted_value(data: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    if not parts or any(not part for part in parts):
        raise ConfigError(f"invalid setting key: {key}")
    node = data
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"cannot set {key}: {part} is not a table")
        node = child
    node[parts[-1]] = value


def _atomic_write_toml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(dump_toml(data))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise ConfigError(f"could not write {path}: {exc}") from exc
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def config_env_vars() -> dict[str, str]:
    """The LECTURETRON_* environment overrides currently in effect."""
    return {k: v for k, v in os.environ.items() if k.startswith(ENV_PREFIX)}


def _read_toml(path: Path) -> dict[str, Any]:
    if sys_version_at_least_311():
        import tomllib
    else:  # pragma: no cover - python 3.10
        import tomli as tomllib  # type: ignore[no-redef]
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        msg = f"could not parse config file {path}: {exc}"
        raise ConfigError(msg) from exc


def _validate_settings(data: dict[str, Any], key: str) -> None:
    """Check the tree against the settings before it reaches the file.

    A key that names no field, or a value that does not fit the field, makes
    every later command fail to load the settings. The check happens here so
    the file never holds a tree the tool cannot read.
    """
    from lecturetron.config.settings import Settings

    try:
        Settings.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors()
        if not errors:
            msg = f"cannot set {key}: the value does not fit"
            raise ConfigError(msg) from exc
        first = errors[0]
        # The error names the key that does not fit, and the key that was
        # being set may not be it. A file that already held a bad key
        # blocked every later write, and the message named the wrong key.
        where = ".".join(str(part) for part in first.get("loc", ())) or key
        if first["type"] == "extra_forbidden":
            msg = f"unknown config key: {where}"
        else:
            msg = f"cannot set {where}: {first['msg']}"
        raise ConfigError(msg) from exc


def _parse_value(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value
