"""Configuration objects.

Resolution order (later wins):

1. dataclass defaults
2. user config file: <platformdirs user_config>/lecturetron/config.toml
3. project config file: <project>/lecturetron.toml
4. LECTURETRON_* environment variables
5. explicit CLI flags
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from platformdirs import user_cache_dir, user_config_dir, user_data_dir
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lecturetron.errors import ConfigError
from lecturetron.types import digest_of

__all__ = [
    "AudioConfig",
    "ChunkingConfig",
    "DenoiseConfig",
    "ExportConfig",
    "LLMConfig",
    "ModelConfig",
    "Paths",
    "PostprocessConfig",
    "RuntimeConfig",
    "Settings",
    "config_file_path",
    "deep_merge",
    "dump_toml",
    "load_settings",
    "user_config_dir_path",
]

ENV_PREFIX = "LECTURETRON_"

#: The environment variable that points the process at another projects directory.
PROJECTS_DIR_ENV = "LECTURETRON_PATHS__PROJECTS_DIR"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
class Paths(_Base):
    """The directories LECTURETRON reads and writes."""

    data_dir: Path = Field(default_factory=lambda: Path(user_data_dir("lecturetron")))
    cache_dir: Path = Field(default_factory=lambda: Path(user_cache_dir("lecturetron")))
    config_dir: Path = Field(default_factory=lambda: Path(user_config_dir("lecturetron")))
    projects_dir: Path | None = None
    """An absolute path to the projects directory.

    Blank keeps the projects under the data directory, which is where they
    live by default. Setting it points every surface at another root, so
    a reader can keep one set of lectures per course.
    """
    projects_dirname: str = "projects"
    models_dirname: str = "models"
    tmp_dirname: str = "tmp"

    @property
    def projects_root(self) -> Path:
        """The directory that holds every project."""
        if self.projects_dir is not None:
            return self.projects_dir
        return self.data_dir / self.projects_dirname

    @property
    def models_dir(self) -> Path:
        """HF snapshots are pinned here so weights survive cache cleanup."""
        return self.data_dir / self.models_dirname

    @property
    def tmp_dir(self) -> Path:
        return self.cache_dir / self.tmp_dirname

    def ensure(self) -> None:
        for path in (self.data_dir, self.cache_dir, self.config_dir, self.projects_root):
            path.mkdir(parents=True, exist_ok=True)


def user_config_dir_path() -> Path:
    return Path(user_config_dir("lecturetron"))


def config_file_path() -> Path:
    """The configuration file, which may not exist yet.

    The directory comes from the environment when it is set, and from the
    platform otherwise, because the file has to be found before the
    settings that name it exist.
    """
    override = os.environ.get("LECTURETRON_PATHS__CONFIG_DIR")
    base = Path(override).expanduser() if override else user_config_dir_path()
    return base / "config.toml"


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------
class AudioConfig(_Base):
    """Decode / resample policy. Whisper-family models want 16 kHz mono float32."""

    target_sample_rate: int = Field(default=16_000, ge=8_000, le=48_000)
    channels: Literal[1, 2] = 1
    max_input_channels: int = Field(default=2, ge=1, le=8)
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"
    keep_wav: bool = True
    wav_subtype: Literal["PCM_16", "PCM_24", "FLOAT"] = "PCM_16"
    peak_guard: float = Field(
        default=0.98, gt=0, le=1.0, description="clip guard after gain staging"
    )


class DenoiseConfig(_Base):
    """Recording-noise handling. Each stage has its own switch."""

    enabled: bool = True
    method: Literal["none", "spectral_gate", "noisereduce", "afftdn"] = "spectral_gate"
    highpass_hz: float = Field(default=65.0, ge=0.0)
    lowpass_hz: float | None = Field(default=None, gt=0.0)
    preemphasis: float = Field(default=0.97, ge=0.0, le=1.0)
    spectral_floor: float = Field(default=0.06, ge=0.0, le=1.0)
    noise_percentile: float = Field(default=15.0, gt=0.0, lt=100.0)
    noise_sample_seconds: float = Field(default=1.5, gt=0.0, le=30.0)
    loudness: Literal["none", "peak", "rms", "ebu"] = "rms"
    target_dbfs: float = Field(default=-20.0, ge=-60.0, le=0.0)
    max_gain_db: float = Field(default=18.0, ge=0.0, le=60.0)
    noise_reduction_strength: float = Field(default=0.8, ge=0.0, le=1.0)
    denoise_only_speech: bool = True

    @property
    def active(self) -> bool:
        return self.enabled and self.method != "none"


# ---------------------------------------------------------------------------
# chunking
# ---------------------------------------------------------------------------
class VADConfig(_Base):
    """Voice-activity detection used to find speech regions and pick cut points."""

    backend: Literal["energy", "silero", "none"] = "energy"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    min_speech_ms: int = Field(default=250, ge=0)
    min_silence_ms: int = Field(default=300, ge=0)
    speech_pad_ms: int = Field(default=200, ge=0)
    max_speech_s: float = Field(default=29.0, gt=0.0)
    window_ms: int = Field(default=30, ge=10)
    energy_floor_db: float = Field(default=-45.0, ge=-120.0, le=0.0)
    energy_rel_db: float = Field(default=8.0, ge=0.0, le=60.0)
    max_silence_ratio: float = Field(default=0.92, ge=0.0, le=1.0)


class ChunkingConfig(_Base):
    """Chunk planning policy for inputs longer than one window.

    target_seconds is the goal length of a chunk. The planner moves each
    boundary towards silence so cuts land between words, then pads every chunk
    with context_before and context_after seconds of audio for acoustic
    warm-up.
    """

    target_seconds: float = Field(default=30.0, gt=1.0, le=1800.0)
    min_seconds: float = Field(default=8.0, gt=0.0)
    max_seconds: float = Field(default=45.0, gt=0.0)
    context_before: float = Field(default=2.0, ge=0.0, le=30.0)
    context_after: float = Field(default=2.0, ge=0.0, le=30.0)
    max_gap_seconds: float = Field(
        default=6.0, gt=0.0, description="max silence a single chunk may span"
    )
    align_to_silence: bool = True
    keep_silence_chunks: bool = False
    overlap_dedup_tokens: int = Field(
        default=24, ge=0, description="max tokens matched when removing chunk overlap"
    )
    parallel_chunks: int = Field(
        default=1, ge=1, le=16, description="concurrent workers (CPU/offload mode)"
    )
    vad: VADConfig = Field(default_factory=VADConfig)

    def validate_span(self) -> None:
        if self.min_seconds > self.target_seconds:
            msg = "min_seconds must be <= target_seconds"
            raise ConfigError(msg)
        if self.max_seconds < self.target_seconds:
            msg = "max_seconds must be >= target_seconds"
            raise ConfigError(msg)


# ---------------------------------------------------------------------------
# model / inference
# ---------------------------------------------------------------------------
class ModelConfig(_Base):
    """The inference engine and how hard to push it."""

    backend: str = "auto"
    model_id: str | None = None
    #: None uses the base repo; auto picks the smallest variant that has a
    #: backend; otherwise a QuantSpec id such as gguf-q6_k_xl.
    quantization: str | None = "auto"
    #: Terms injected into the decoder as a prompt / hotword list. Every engine
    #: calls this by another name: Whisper initial_prompt, VibeVoice prompt=,
    #: the LLM corrector glossary.
    hotwords: tuple[str, ...] = ()
    glossary_path: Path | None = None
    #: How to reach the weights. auto loads in-process through the model's own
    #: stack (transformers, CTranslate2, qwen-asr). http speaks to an
    #: OpenAI-compatible server instead. Most GGUF runtimes are consumed that
    #: way, so a dozen checkpoints share one transport.
    runtime: Literal["auto", "http"] = "auto"
    base_url: str = "http://127.0.0.1:8080/v1"
    #: Longest audio one request may carry. The HTTP backend windows the plan on
    #: this, so a whisper.cpp server that holds an 8 GB card can take a whole
    #: lecture while a 4 GB card can cap the window lower.
    max_audio_seconds: float = Field(default=3600.0, gt=0.0)
    api_key_env: str = "LECTURETRON_ASR_API_KEY"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    batch_size: int = Field(default=1, ge=1, le=64)
    beam_size: int = Field(default=5, ge=1, le=20)
    best_of: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    fallback_temperatures: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    condition_on_previous_text: bool = False
    word_timestamps: bool = True
    vad_filter: bool = True
    language: str | None = "fa"
    task: Literal["transcribe", "translate"] = "transcribe"
    offload_folder: Path | None = None
    max_vram_gb: float | None = Field(
        default=None, description="requested VRAM ceiling; CTranslate2 Whisper ignores it"
    )
    compile_model: bool = False
    retries: int = Field(default=2, ge=0, le=10)
    retry_backoff_s: float = Field(default=5.0, ge=0.0)
    #: Decode budget for generative ASR, in output tokens per second of audio.
    #: Qwen3 needs this: max_new_tokens=256 truncates anything longer than
    #: roughly half a minute, so the budget has to scale with the chunk instead
    #: of staying at 256.
    tokens_per_second: float = Field(default=8.0, gt=0.0, le=200.0)
    min_new_tokens: int = Field(default=16, ge=0, le=4096)
    #: Acoustic-tokenizer window for models that chunk internally (VibeVoice:
    #: must be a multiple of 3200). None keeps the model default.
    tokenizer_chunk_size: int | None = None

    def hotword_list(self) -> tuple[str, ...]:
        """Glossary file entries merged with explicit hotwords."""
        terms: list[str] = list(self.hotwords)
        if self.glossary_path:
            try:
                for line in Path(self.glossary_path).read_text(encoding="utf-8").splitlines():
                    term = line.strip()
                    if term and not term.startswith("#") and term not in terms:
                        terms.append(term)
            except OSError:
                pass
        return tuple(terms)

    def decode_budget(self, audio_seconds: float) -> int:
        """max_new_tokens for a chunk of the given length."""
        import math

        return max(self.min_new_tokens, math.ceil(audio_seconds * self.tokens_per_second))


class LLMConfig(_Base):
    """Optional post-processing and correction pass.

    Two roles: corrector (text only) and multimodal (audio + transcript, used by
    the omni/LLM backends). The HTTP client speaks the OpenAI protocol, so it
    works against llama.cpp's server, vLLM, Ollama's compat endpoint, LM Studio
    and the hosted APIs.
    """

    enabled: bool = False
    role: Literal["none", "corrector", "multimodal"] = "none"
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str | None = None
    api_key_env: str = "LECTURETRON_LLM_API_KEY"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_context_chars: int = Field(default=24_000, ge=500)
    chunk_overlap_sentences: int = Field(default=1, ge=0, le=10)
    request_timeout_s: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    preserve_word_timestamps: bool = True
    glossary_path: Path | None = None

    @property
    def active(self) -> bool:
        return self.enabled and self.role != "none"


# ---------------------------------------------------------------------------
# post-processing
# ---------------------------------------------------------------------------
class PostprocessConfig(_Base):
    """Text cleanup. Defaults are tuned for Persian lecture audio."""

    enabled: bool = True
    persian_normalize: bool = True
    persian_digits: bool = True
    fix_half_space: bool = True
    strip_tatweel: bool = True
    normalize_arabic_letters: bool = True
    remove_fillers: bool = True
    filler_words: tuple[str, ...] = ("یه", "اِ", "امم", "،嗯", "اکه", "اگه")
    collapse_repeats: bool = True
    max_word_repeat: int = Field(default=3, ge=2)
    drop_bracket_noise: bool = True
    drop_music_tags: bool = True
    music_tag_patterns: tuple[str, ...] = (
        r"^\s*[\(\[]\s*(music|موسیقی|آهنگ|instrumental|applause|تشویق)\s*[\)\]]\s*$",
    )
    drop_hallucinations: bool = True
    hallucination_patterns: tuple[str, ...] = (
        r"^\s*[\[\(](?:music|موسیقی|آهنگ|درگوشی|silence|سکوت)[\]\)]\s*$",
        r"^[\s\.\!\?\,\u060c\u061b\u061f\:\;\-–—…]+$",
        r"^\s*(?:music|applause|instrumental|background noise)\s*$",
    )
    min_segment_chars: int = Field(default=1, ge=0)
    sentence_split: bool = True
    sentence_max_chars: int = Field(default=180, ge=20)


class ExportConfig(_Base):
    default_formats: tuple[str, ...] = ("txt", "srt", "vtt", "md", "json")
    write_both_ends: bool = False
    max_chars_per_line: int = Field(default=42, ge=10, le=200)
    max_lines_per_caption: int = Field(default=2, ge=1, le=8)
    min_caption_duration_s: float = Field(default=0.8, gt=0.0)
    gap_s: float = Field(default=0.0, ge=0.0)
    filename_template: str = "{project}"

    def formats(self) -> tuple[str, ...]:
        return self.default_formats


class RuntimeConfig(_Base):
    #: The cap on the chunk jobs that run at once. The chunking setting asks
    #: for that many, and this one caps it.
    jobs: int = Field(default=4, ge=1, le=16, description="how many chunk jobs run at once")
    log_level: str = "INFO"
    log_file: Path | None = None
    keep_chunks: bool = False
    resume: bool = True
    use_cache: bool = True
    checkpoint_every: int = Field(default=1, ge=1, description="chunks per DB commit")
    progress: bool = True
    no_color: bool = False
    unicode: bool = True


# ---------------------------------------------------------------------------
# root
# ---------------------------------------------------------------------------
class Settings(_Base):
    """The full configuration tree."""

    paths: Paths = Field(default_factory=Paths)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    denoise: DenoiseConfig = Field(default_factory=DenoiseConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    def validate_config(self) -> Settings:
        self.chunking.validate_span()
        if self.model.max_vram_gb is not None and self.model.max_vram_gb <= 0:
            msg = "model.max_vram_gb must be positive"
            raise ConfigError(msg)
        return self

    # -- convenience -------------------------------------------------------
    def with_overrides(self, **sections: Any) -> Settings:
        """Return a copy with the named sections merged over the current ones.

        Replacing a section dropped every field the caller did not name. A
        second model flag then discarded the first, and the run fell back to
        the default model on the default device. The merge reaches the nested
        tables, so a chunking override keeps the vad settings of the user.
        """
        data = self.model_dump()
        for key, value in sections.items():
            if value is None:
                continue
            patch = value if isinstance(value, dict) else value.model_dump()
            data[key] = deep_merge(data.get(key) or {}, patch)
        return Settings.model_validate(data).validate_config()

    def fingerprint(self) -> dict[str, Any]:
        """Settings that affect ASR output, excluding planning and later stages."""
        return {
            "audio": self.audio.model_dump(mode="json"),
            "denoise": self.denoise.model_dump(mode="json"),
            "model": self.model.model_dump(mode="json", exclude={"device", "dtype", "batch_size"}),
        }

    def prepare_fingerprint(self) -> str:
        """Digest of the settings that shape prepared.wav.

        Narrower than fingerprint() on purpose. The chunk cache covers
        transcript work, while reusing a prepared-audio file is a separate
        decision: reuse is only safe while the decode settings are unchanged,
        so changing denoise.active or the target sample rate has to invalidate
        the file itself and not merely the chunks derived from it.
        """
        return digest_of(
            self.audio.model_dump(mode="json"),
            self.denoise.model_dump(mode="json"),
        )


def load_settings(
    config_path: str | os.PathLike[str] | None = None,
    project_dir: str | os.PathLike[str] | None = None,
    overrides: dict[str, Any] | None = None,
    use_env: bool = True,
) -> Settings:
    """Build Settings from files, env vars and explicit overrides.

    config_path points at the user config file. project_dir, a project root,
    picks up its lecturetron.toml on top of that.
    """
    data: dict[str, Any] = {}

    if config_path is not None:
        explicit = Path(config_path).expanduser()
        if explicit.is_file():
            data = deep_merge(data, _read_toml(explicit))
    else:
        default_file = config_file_path()
        if default_file.is_file():
            data = deep_merge(data, _read_toml(default_file))

    if project_dir is not None:
        project_file = Path(project_dir).expanduser() / "lecturetron.toml"
        if project_file.is_file():
            data = deep_merge(data, _read_toml(project_file))

    if use_env:
        data = deep_merge(data, _env_overrides())
    if overrides:
        data = deep_merge(data, _drop_none(overrides))

    try:
        settings = Settings.model_validate(data)
    except ValidationError as exc:
        msg = f"invalid configuration:\n{exc}"
        raise ConfigError(msg) from exc
    return settings.validate_config()


def use_projects_dir(path: str | os.PathLike[str]) -> None:
    """Point this process at another projects directory.

    The directories live in the settings tree and the settings read the
    environment, so this is the one override that reaches every command:
    the ones that take a directory of their own, and the ones that fall
    back to the configured one.
    """
    os.environ[PROJECTS_DIR_ENV] = str(Path(path).expanduser())


@contextmanager
def projects_dir_override(path: str | os.PathLike[str] | None) -> Iterator[None]:
    """Point this process at another projects directory for a while.

    The variable is put back afterwards, so a command that points the
    process somewhere and then returns does not change what the next
    command sees.
    """
    previous = os.environ.get(PROJECTS_DIR_ENV)
    if path is not None:
        os.environ[PROJECTS_DIR_ENV] = str(Path(path).expanduser())
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(PROJECTS_DIR_ENV, None)
        else:
            os.environ[PROJECTS_DIR_ENV] = previous


def dump_toml(data: dict[str, Any]) -> str:
    """Serialize a config tree to TOML.

    Uses tomli_w when installed, otherwise falls back to a small writer that
    covers the shapes this project produces (nested tables of scalars and
    lists). The fallback emits every level of nesting as its own table, so a
    section such as chunking.vad survives a rewrite instead of collapsing into
    a quoted string that no longer loads.
    """
    data = _toml_safe(data)
    try:
        import tomli_w

        return tomli_w.dumps(data)
    except ImportError:
        return _simple_toml(data)


def _toml_safe(value: Any) -> Any:
    """Convert Path values before handing data to tomli-w on Windows."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _toml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_toml_safe(item) for item in value)
    return value


def _simple_toml(data: dict[str, Any], prefix: str = "") -> str:
    lines: list[str] = []
    tables: list[tuple[str, dict[str, Any]]] = []
    for key, value in data.items():
        if isinstance(value, dict):
            tables.append((key, value))
            continue
        lines.append(f"{key} = {_toml_value(value)}")
    for key, value in tables:
        name = f"{prefix}{key}"
        if lines:
            lines.append("")
        lines.append(f"[{name}]")
        body = _simple_toml(value, prefix=f"{name}.")
        lines.extend(body.rstrip("\n").split("\n"))
    return "\n".join(lines) + "\n"


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        if path.suffix == ".json":
            import json

            return json.loads(path.read_text(encoding="utf-8"))
        if sys_version_at_least_311():
            import tomllib
        else:  # pragma: no cover - python 3.10
            import tomli as tomllib  # type: ignore[no-redef]
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        msg = f"could not parse config file {path}: {exc}"
        raise ConfigError(msg) from exc


def sys_version_at_least_311() -> bool:
    import sys

    return sys.version_info >= (3, 11)


_ENV_SECTIONS = {
    "paths",
    "audio",
    "denoise",
    "chunking",
    "model",
    "llm",
    "postprocess",
    "export",
    "runtime",
}


def _env_overrides() -> dict[str, Any]:
    """Translate LECTURETRON_MODEL__DEVICE=cuda style vars."""
    out: dict[str, Any] = {}
    for raw_key, raw_value in os.environ.items():
        if not raw_key.startswith(ENV_PREFIX) or "__" not in raw_key:
            continue
        body = raw_key[len(ENV_PREFIX) :]
        section, _, field = body.partition("__")
        section = section.lower()
        field = field.lower()
        if section not in _ENV_SECTIONS or not field:
            continue
        out.setdefault(section, {})[field] = _coerce_env(raw_value)
    return out


def _coerce_env(value: str) -> Any:
    lowered = value.strip().lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"none", "null", ""}:
        return None
    if value.replace(".", "", 1).replace("-", "", 1).isdigit():
        return int(value) if value.lstrip("-").isdigit() else float(value)
    return value


def deep_merge(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Merge one settings table into another, table by table.

    The layers of the configuration stack on top of each other: the defaults,
    then the user file, then the project file, then the environment, then the
    flags. A layer that names one field of a table must not clear the rest of
    it.
    """
    out = dict(base)
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _drop_none(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if v is not None}
