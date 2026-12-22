"""Named settings profiles.

A profile is a partial Settings tree that --profile <name> overlays on top of
the user config. The profiles shipped here encode the trade-offs this project
runs on: 4 GB VRAM, noisy lecture recordings, Persian output, multi-hour inputs.
"""

from __future__ import annotations

from typing import Any

from lecturetron.config.settings import Settings, deep_merge
from lecturetron.errors import ConfigError

__all__ = ["PROFILES", "Profile", "apply_profile", "profile_names"]


class Profile(dict):
    """A plain dict of section -> field overrides, plus a description.

    Subclassing dict is deliberate: profiles are consumed like mappings and
    can be merged with Settings.model_dump.
    """

    def __init__(self, data: dict[str, Any] | None = None, *, description: str = "") -> None:
        super().__init__(data or {})
        self.description = description

    def describe(self) -> str:
        return self.description


PROFILES: dict[str, Profile] = {
    "balanced": Profile(
        {
            "chunking": {"target_seconds": 30.0, "max_seconds": 45.0, "parallel_chunks": 1},
            "model": {"beam_size": 5, "device": "auto", "language": "fa"},
        },
        description="Settings for one mid-range GPU.",
    ),
    "fast": Profile(
        {
            "chunking": {"target_seconds": 20.0, "max_seconds": 30.0},
            "model": {"beam_size": 1, "best_of": 1, "word_timestamps": False},
            "postprocess": {"enabled": True},
        },
        description="Greedy decoding and short chunks. Drafts come out fast.",
    ),
    "accurate": Profile(
        {
            "chunking": {
                "target_seconds": 45.0,
                "max_seconds": 60.0,
                "context_before": 3.0,
                "context_after": 3.0,
            },
            "model": {"beam_size": 8, "best_of": 8, "temperature": 0.0},
        },
        description="Wider beams and longer context. Highest fidelity, slowest runs.",
    ),
    "tiny-vram": Profile(
        {
            "chunking": {"target_seconds": 25.0, "max_seconds": 30.0, "parallel_chunks": 1},
            "model": {
                "device": "cuda",
                "batch_size": 1,
                "beam_size": 1,
                "best_of": 1,
                "quantization": "int8_float16",
                "dtype": "float16",
            },
        },
        description="4 GB cards: int8/fp16, single worker, no batching.",
    ),
    "cpu-only": Profile(
        {
            "chunking": {"target_seconds": 20.0, "parallel_chunks": 4},
            "model": {
                "device": "cpu",
                "quantization": "int8",
                "beam_size": 1,
                "best_of": 1,
            },
        },
        description="No GPU present. Small quantized model, several workers.",
    ),
    "noisy": Profile(
        {
            "denoise": {
                "enabled": True,
                "method": "spectral_gate",
                "noise_sample_seconds": 2.5,
                "loudness": "rms",
                "max_gain_db": 22.0,
            },
            "chunking": {"vad": {"backend": "silero", "threshold": 0.4}},
            "model": {
                "vad_filter": True,
                "fallback_temperatures": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            },
        },
        description="Denoise hard, permissive temperature ladder, tighter VAD.",
    ),
    "persian": Profile(
        {
            "model": {"language": "fa", "task": "transcribe"},
            "postprocess": {
                "persian_normalize": True,
                "persian_digits": True,
                "fix_half_space": True,
                "strip_tatweel": True,
                "normalize_arabic_letters": True,
            },
        },
        description="Persian-first normalization: half-space, digits, letter forms.",
    ),
    "verbatim": Profile(
        {
            "postprocess": {
                "remove_fillers": False,
                "collapse_repeats": False,
                "drop_hallucinations": False,
                "sentence_split": False,
            },
        },
        description="Keep everything the model said. For legal / verbatim work.",
    ),
    "gguf": Profile(
        {
            "model": {
                "model_id": "qwen3-asr-1.7b",
                "quantization": "gguf-q6_k_xl",
                "runtime": "http",
                "device": "cuda",
                "dtype": "float16",
                "beam_size": 1,
                "batch_size": 1,
                "word_timestamps": False,
            },
            "chunking": {"target_seconds": 30.0, "max_seconds": 30.0, "parallel_chunks": 1},
        },
        description="Qwen3-ASR-1.7B as GGUF Q6_K_XL: ~1.4 GB instead of 3.4 GB. Text-only.",
    ),
    "qwen-fa-text": Profile(
        {
            "model": {
                "model_id": "qwen3-asr-0.6b",
                "quantization": "none",
                "language": "fa",
                "word_timestamps": False,
            },
            "chunking": {"target_seconds": 45.0, "max_seconds": 60.0},
        },
        description=(
            "Persian text-only. Qwen3's forced aligner does not cover fa, so "
            "subtitles are not available on this path - export txt/md/json."
        ),
    ),
    "long-form": Profile(
        {
            "model": {"model_id": "vibevoice-asr", "quantization": "nf4", "device": "cpu"},
            "chunking": {"target_seconds": 1800.0, "max_seconds": 3600.0, "parallel_chunks": 1},
            "runtime": {"use_cache": True},
        },
        description=(
            "One pass for a whole lecture on a 60-minute-capable model. "
            "Needs a large GPU for usable speed; chunk seams never appear."
        ),
    ),
}


def profile_names() -> tuple[str, ...]:
    return tuple(sorted(PROFILES))


def apply_profile(settings: Settings, name: str) -> Settings:
    """Overlay a profile onto settings.

    The overlay reaches the nested tables. The noisy profile carries a
    chunking.vad table, and replacing the whole table dropped the settings of
    the user along with it.
    """
    key = name.strip().lower()
    if key not in PROFILES:
        msg = f"unknown profile {name!r}; available: {', '.join(profile_names())}"
        raise ConfigError(msg)

    profile = PROFILES[key]
    data: dict[str, Any] = settings.model_dump()
    for section, values in profile.items():
        data[section] = deep_merge(data.get(section) or {}, values)
    return Settings.model_validate(data).validate_config()
