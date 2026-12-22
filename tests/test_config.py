"""Config loading, profiles, and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lecturetron.config import (
    PROFILES,
    ChunkingConfig,
    Settings,
    apply_profile,
    config_file_path,
    load_settings,
    profile_names,
)
from lecturetron.config.settings import AudioConfig, ModelConfig, projects_dir_override
from lecturetron.errors import ConfigError


def test_defaults_are_sane() -> None:
    cfg = Settings()
    assert cfg.audio.target_sample_rate == 16_000
    assert cfg.model.language == "fa"
    assert cfg.model.device == "auto"
    assert cfg.chunking.target_seconds <= cfg.chunking.max_seconds
    assert cfg.chunking.min_seconds <= cfg.chunking.target_seconds
    assert "txt" in cfg.export.default_formats


def test_chunking_rejects_inverted_bounds() -> None:
    with pytest.raises(ConfigError):
        ChunkingConfig(target_seconds=10.0, max_seconds=5.0).validate_span()


def test_settings_validation_runs_on_load() -> None:
    cfg = Settings(chunking=ChunkingConfig(target_seconds=30.0, max_seconds=35.0, min_seconds=45.0))
    with pytest.raises(ConfigError):
        cfg.validate_config()


def test_load_settings_reports_invalid_values(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[chunking]\ntarget_seconds = 900\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(config_path=config, use_env=False)


def test_load_settings_reads_toml(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        "\n".join(
            [
                "[model]",
                'model_id = "whisper-small"',
                'device = "cpu"',
                "",
                "[chunking]",
                "target_seconds = 12.0",
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_settings(config_path=config, use_env=False)
    assert cfg.model.model_id == "whisper-small"
    assert cfg.model.device == "cpu"
    assert cfg.chunking.target_seconds == 12.0


def test_the_toml_fallback_keeps_nested_tables(tmp_path: Path) -> None:
    """dump_toml's fallback must write every level as its own table.

    Python 3.11 and newer do not install tomli-w, so this writer runs on a
    normal machine. A nested section that collapses into a quoted string no
    longer loads, which is how chunking.vad broke a config set on 3.12.
    """
    from lecturetron.config.settings import _read_toml, _simple_toml

    data = {
        "chunking": {
            "target_seconds": 18.0,
            "vad": {"backend": "energy", "speech_pad_ms": 200},
        },
        "runtime": {"resume": True},
    }
    path = tmp_path / "config.toml"
    path.write_text(_simple_toml(data), encoding="utf-8")
    assert "[chunking.vad]" in path.read_text(encoding="utf-8")
    assert 'vad = "' not in path.read_text(encoding="utf-8")
    assert _read_toml(path) == data


def test_project_config_overrides_user_config(tmp_path: Path) -> None:
    user = tmp_path / "config.toml"
    user.write_text("[model]\nbeam_size = 3\n", encoding="utf-8")
    project = tmp_path / "proj"
    project.mkdir()
    (project / "lecturetron.toml").write_text("[model]\nbeam_size = 7\n", encoding="utf-8")

    cfg = load_settings(config_path=user, project_dir=project, use_env=False)
    assert cfg.model.beam_size == 7


def test_env_overrides_use_double_underscore(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LECTURETRON_MODEL__DEVICE", "cuda")
    monkeypatch.setenv("LECTURETRON_CHUNKING__PARALLEL_CHUNKS", "4")
    cfg = load_settings(use_env=True)
    assert cfg.model.device == "cuda"
    assert cfg.chunking.parallel_chunks == 4


def test_env_booleans_and_floats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LECTURETRON_RUNTIME__USE_CACHE", "false")
    monkeypatch.setenv("LECTURETRON_DENOISE__MAX_GAIN_DB", "12.5")
    cfg = load_settings(use_env=True)
    assert cfg.runtime.use_cache is False
    assert cfg.denoise.max_gain_db == pytest.approx(12.5)


def test_unknown_section_in_config_is_reported(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[nope]\nx = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(config_path=config, use_env=False)


@pytest.mark.parametrize("name", profile_names())
def test_every_profile_applies_and_validates(name: str) -> None:
    cfg = apply_profile(Settings(), name)
    assert isinstance(cfg, Settings)
    assert cfg.chunking.min_seconds <= cfg.chunking.target_seconds <= cfg.chunking.max_seconds


def test_profiles_are_described() -> None:
    for name, profile in PROFILES.items():
        assert profile.describe(), f"{name} has no description"


def test_unknown_profile_raises() -> None:
    with pytest.raises(ConfigError):
        apply_profile(Settings(), "does-not-exist")


def test_tiny_vram_profile_is_gpu_friendly() -> None:
    cfg = apply_profile(Settings(), "tiny-vram")
    assert cfg.model.device == "cuda"
    assert cfg.model.batch_size == 1
    assert cfg.chunking.parallel_chunks == 1


def test_gguf_profile_selects_the_http_runtime() -> None:
    cfg = apply_profile(Settings(), "gguf")

    assert cfg.model.quantization == "gguf-q6_k_xl"
    assert cfg.model.runtime == "http"


def test_with_overrides_returns_a_copy() -> None:
    base = Settings()
    updated = base.with_overrides(model={"beam_size": 9})
    assert base.model.beam_size == 5
    assert updated.model.beam_size == 9


def test_fingerprint_changes_with_meaningful_settings() -> None:
    base = Settings()
    assert base.fingerprint() == base.fingerprint()
    changed = base.with_overrides(model={"beam_size": 9})
    assert changed.fingerprint() != base.fingerprint()


def test_asr_fingerprint_ignores_postprocess_and_planning_settings() -> None:
    base = Settings()
    changed = base.with_overrides(
        llm={"enabled": True},
        postprocess={"persian_digits": False, "filler_words": ["یه", "اِ"]},
        chunking={"target_seconds": 21.0, "parallel_chunks": 4},
    )

    assert changed.fingerprint() == base.fingerprint()


def test_config_file_path_is_absolute() -> None:
    assert config_file_path().is_absolute()


def test_the_projects_directory_can_be_pointed_anywhere(tmp_path: Path) -> None:
    """A reader may keep one set of lectures per course.

    The projects directory was derived from the data directory, so there
    was no way to keep a second set of projects without moving the whole
    data directory with it.
    """
    settings = Settings()
    assert settings.paths.projects_root == settings.paths.data_dir / "projects"

    moved = settings.with_overrides(paths={"projects_dir": tmp_path / "courses"})
    assert moved.paths.projects_root == tmp_path / "courses"


def test_the_environment_points_the_process_at_another_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one override that reaches every command."""
    monkeypatch.setenv("LECTURETRON_PATHS__PROJECTS_DIR", str(tmp_path / "courses"))
    settings = load_settings()
    assert settings.paths.projects_root == tmp_path / "courses"


def test_the_config_file_names_the_projects_directory(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    from lecturetron.config.settings import dump_toml

    config.write_text(
        dump_toml({"paths": {"projects_dir": tmp_path / "courses"}}), encoding="utf-8"
    )
    settings = load_settings(config_path=config)
    assert settings.paths.projects_root == tmp_path / "courses"


def test_the_config_directory_setting_moves_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The directory that holds the config file must be the one that holds it.

    The setting moved a directory that nothing read the config from, so
    the file stayed where the platform put it and the setting was a lie.
    """
    monkeypatch.setenv("LECTURETRON_PATHS__CONFIG_DIR", str(tmp_path / "cfg"))
    assert config_file_path() == tmp_path / "cfg" / "config.toml"


def test_the_projects_directory_override_is_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command that points the process somewhere must put it back.

    The variable is process wide, so a command that left it behind would
    change what the next command sees.
    """
    monkeypatch.delenv("LECTURETRON_PATHS__PROJECTS_DIR", raising=False)
    with projects_dir_override(tmp_path / "courses"):
        assert load_settings().paths.projects_root == tmp_path / "courses"
    assert load_settings().paths.projects_root != tmp_path / "courses"

    # A variable that was already set is put back, not cleared.
    monkeypatch.setenv("LECTURETRON_PATHS__PROJECTS_DIR", str(tmp_path / "before"))
    with projects_dir_override(tmp_path / "courses"):
        assert load_settings().paths.projects_root == tmp_path / "courses"
    assert load_settings().paths.projects_root == tmp_path / "before"


def test_json_exportable(tmp_path: Path) -> None:
    payload = json.loads(Settings().model_dump_json())
    assert payload["audio"]["target_sample_rate"] == 16_000
    assert AudioConfig().channels == 1
    assert ModelConfig().task == "transcribe"
