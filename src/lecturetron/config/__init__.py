"""Configuration package: settings tree, named profiles, helpers."""

from __future__ import annotations

from lecturetron.config.profiles import (
    PROFILES,
    Profile,
    apply_profile,
    profile_names,
)
from lecturetron.config.settings import (
    ENV_PREFIX,
    AudioConfig,
    ChunkingConfig,
    DenoiseConfig,
    ExportConfig,
    LLMConfig,
    ModelConfig,
    Paths,
    PostprocessConfig,
    RuntimeConfig,
    Settings,
    VADConfig,
    config_file_path,
    load_settings,
    use_projects_dir,
    user_config_dir_path,
)

__all__ = [
    "ENV_PREFIX",
    "PROFILES",
    "AudioConfig",
    "ChunkingConfig",
    "DenoiseConfig",
    "ExportConfig",
    "LLMConfig",
    "ModelConfig",
    "Paths",
    "PostprocessConfig",
    "Profile",
    "RuntimeConfig",
    "Settings",
    "VADConfig",
    "apply_profile",
    "config_file_path",
    "load_settings",
    "profile_names",
    "use_projects_dir",
    "user_config_dir_path",
]
