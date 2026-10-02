"""Model catalog.

Every candidate engine is described by a :class:`ModelSpec` so the CLI can list
what is available, check VRAM requirements, and decide whether it fits *before*
anything is loaded.

``repo`` is the only field that needs external documentation. Entries with
``repo=None`` are registered but disabled: the CLI shows them with a hint and
refuses to run them, so nothing silently guesses a wrong checkpoint id. Fill the
field in (plus ``stack``) once the upstream docs are in hand - see
``docs/research/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from lecturetron.types import ModelRequirements

__all__ = [
    "CATALOG",
    "ModelKind",
    "ModelSpec",
    "PersianSupport",
    "get_spec",
    "list_specs",
    "specs_for_stack",
]

ModelKind = Literal["asr", "multimodal", "llm", "streaming-asr"]
PersianSupport = Literal["native", "strong", "partial", "weak", "unknown"]
Stack = Literal["faster-whisper", "transformers", "ct2", "onnx", "http", "custom"]


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Static description of a transcription engine."""

    id: str
    label: str
    family: str
    kind: ModelKind
    stack: Stack
    repo: str | None = None
    repo_verified: bool = False
    params: str | None = None
    license: str | None = None
    languages: tuple[str, ...] = ()
    persian: PersianSupport = "unknown"
    persian_notes: str = ""
    word_timestamps: bool = False
    streaming: bool = False
    needs_audio: bool = True
    notes: str = ""
    load_kwargs: dict[str, object] = field(default_factory=dict)
    requirements: ModelRequirements = field(default_factory=ModelRequirements)
    docs: str | None = None

    @property
    def usable(self) -> bool:
        """A spec is usable once we know which checkpoint to load."""
        return self.repo is not None

    def display(self) -> str:
        tag = self.repo or "repo: TBD"
        return f"{self.id:<28} {self.family:<14} {self.kind:<12} {self.persian:<8} {tag}"


CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="whisper-large-v3",
        label="Whisper large-v3",
        family="whisper",
        kind="asr",
        stack="faster-whisper",
        repo="openai/whisper-large-v3",
        repo_verified=True,
        params="1.55B",
        license="MIT",
        languages=("multilingual", "fa"),
        persian="strong",
        persian_notes="Multilingual decoder; decent Persian, needs post-processing.",
        word_timestamps=True,
        notes=(
            "Accuracy reference point. ~10 GB fp16 weights, ~4.5 GB int8; "
            "fits 4 GB VRAM only in int8 with a short window."
        ),
        requirements=ModelRequirements(
            min_vram_gb=3.2,
            recommended_vram_gb=6.0,
            ctx_size=30.0,
            max_audio_seconds=30.0,
            quantization="int8",
            notes=("int8 on 4 GB cards; beam_size=1 recommended",),
        ),
        docs="docs/research/whisper.md",
    ),
    ModelSpec(
        id="whisper-large-v3-turbo",
        label="Whisper large-v3 turbo",
        family="whisper",
        kind="asr",
        stack="faster-whisper",
        repo="openai/whisper-large-v3-turbo",
        repo_verified=True,
        params="809M",
        license="MIT",
        languages=("multilingual", "fa"),
        persian="strong",
        persian_notes="Same decoder family as large-v3, 4-layer encoder.",
        word_timestamps=True,
        notes="Best speed/quality trade-off. Default for 4 GB GPUs.",
        requirements=ModelRequirements(
            min_vram_gb=1.8,
            recommended_vram_gb=4.0,
            ctx_size=30.0,
            max_audio_seconds=30.0,
            quantization="int8_float16",
        ),
        docs="docs/research/whisper.md",
    ),
    ModelSpec(
        id="whisper-small",
        label="Whisper small",
        family="whisper",
        kind="asr",
        stack="faster-whisper",
        repo="openai/whisper-small",
        repo_verified=True,
        params="244M",
        license="MIT",
        languages=("multilingual", "fa"),
        persian="partial",
        word_timestamps=True,
        notes="CPU-friendly smoke test and fallback when VRAM is tiny.",
        requirements=ModelRequirements(
            min_vram_gb=0.6,
            recommended_vram_gb=1.5,
            ctx_size=30.0,
            max_audio_seconds=30.0,
        ),
        docs="docs/research/whisper.md",
    ),
    ModelSpec(
        id="nezamisafa-whisper-fa-v4",
        label="Nezamisafa Whisper Persian v4",
        family="nezamisafa",
        kind="asr",
        stack="faster-whisper",
        repo=None,
        repo_verified=False,
        params=None,
        license=None,
        languages=("fa",),
        persian="native",
        persian_notes="Persian-only finetune; should win on fa lecture audio.",
        word_timestamps=True,
        notes=(
            "Runs through the same WhisperFamily backend as upstream Whisper. "
            "Set `repo` once the exact HF id is confirmed."
        ),
        requirements=ModelRequirements(
            min_vram_gb=1.8,
            recommended_vram_gb=4.0,
            ctx_size=30.0,
            max_audio_seconds=30.0,
            quantization="int8_float16",
        ),
        docs="docs/research/nezamisafa.md",
    ),
    ModelSpec(
        id="vibevoice-asr",
        label="VibeVoice ASR",
        family="vibevoice",
        kind="asr",
        stack="transformers",
        repo=None,
        repo_verified=False,
        params=None,
        license=None,
        languages=(),
        persian="unknown",
        notes=(
            "Candidate streaming/long-form ASR. Confirm class name, sampling "
            "rate and whether it emits word timestamps."
        ),
        requirements=ModelRequirements(
            min_vram_gb=4.0,
            recommended_vram_gb=8.0,
            notes=("likely needs streaming inference; see docs/research/vibevoice.md",),
        ),
        docs="docs/research/vibevoice.md",
    ),
    ModelSpec(
        id="parakeet-ultra",
        label="Moondream parakeet-ultra",
        family="parakeet",
        kind="asr",
        stack="transformers",
        repo=None,
        repo_verified=False,
        params=None,
        license=None,
        languages=(),
        persian="unknown",
        notes="NeMo Parakeet family, exposed under the Moondream umbrella.",
        requirements=ModelRequirements(
            min_vram_gb=2.0,
            recommended_vram_gb=6.0,
            notes=("check punctuation/capitalisation support and fa coverage",),
        ),
        docs="docs/research/parakeet.md",
    ),
    ModelSpec(
        id="audio8-infinite",
        label="Edge0 Audio8-ASR-Infinite",
        family="audio8",
        kind="streaming-asr",
        stack="transformers",
        repo=None,
        repo_verified=False,
        params=None,
        license=None,
        languages=(),
        persian="unknown",
        streaming=True,
        notes=(
            "Long-form/streaming model. Ideal target for hour-long lectures "
            "if its window is unbounded; confirm chunking semantics."
        ),
        requirements=ModelRequirements(
            min_vram_gb=3.0,
            recommended_vram_gb=8.0,
            notes=("streaming API; implement backends/audio8.py against real docs",),
        ),
        docs="docs/research/audio8.md",
    ),
    ModelSpec(
        id="qwen3-asr-1.7b",
        label="Qwen3-ASR-1.7B",
        family="qwen",
        kind="multimodal",
        stack="transformers",
        repo=None,
        repo_verified=False,
        params="1.7B",
        license=None,
        languages=(),
        persian="unknown",
        word_timestamps=True,
        notes=(
            "Qwen multimodal ASR: can also be used as an omni corrector that "
            "reads the audio directly."
        ),
        requirements=ModelRequirements(
            min_vram_gb=4.0,
            recommended_vram_gb=8.0,
            quantization="int8",
            notes=("bf16 weights are ~3.5 GB before KV cache",),
        ),
        docs="docs/research/qwen3-asr.md",
    ),
    ModelSpec(
        id="llm-corrector",
        label="OpenAI-compatible LLM corrector",
        family="llm",
        kind="llm",
        stack="http",
        repo=None,
        repo_verified=False,
        params=None,
        license=None,
        languages=("multilingual",),
        persian="strong",
        persian_notes="Prompt-driven Persian cleanup; send a glossary of terms.",
        word_timestamps=False,
        needs_audio=False,
        notes=(
            "Not a standalone ASR. Post-processes text (or audio+text) through "
            "any OpenAI-compatible endpoint: llama.cpp, vLLM, Ollama, LM Studio."
        ),
        requirements=ModelRequirements(min_vram_gb=0.0, min_ram_gb=4.0),
        docs="docs/research/llm.md",
    ),
)


def list_specs(*, kind: str | None = None, usable_only: bool = False) -> tuple[ModelSpec, ...]:
    out = CATALOG
    if kind:
        out = tuple(s for s in out if s.kind == kind)
    if usable_only:
        out = tuple(s for s in out if s.usable)
    return out


def get_spec(model_id: str) -> ModelSpec:
    for spec in CATALOG:
        if spec.id == model_id:
            return spec
    known = ", ".join(s.id for s in CATALOG)
    msg = f"unknown model {model_id!r}; known ids: {known}"
    raise KeyError(msg)


def specs_for_stack(stack: Stack) -> tuple[ModelSpec, ...]:
    return tuple(s for s in CATALOG if s.stack == stack)
