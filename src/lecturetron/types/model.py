"""Model catalog.

A model is not just a name: it is **(checkpoint, runtime, quantization)**. This
module therefore describes two things.

:class:`ModelSpec`
    The logical model — family, language coverage, how long a single audio
    window may be, whether it does diarization, which runtimes exist.

:class:`QuantSpec`
    One concrete way of loading it — a repo, a file format, a runtime, an
    approximate weights footprint, and whether that claim has been *verified*.

``--model`` accepts ``id`` or ``id@quant`` (for example
``qwen3-asr-1.7b@gguf-q6_k_xl``). The registry resolves it before anything is
downloaded, so a wrong or nonexistent variant fails immediately and loudly
rather than after a 1.4 GB transfer.

Provenance rule: ``repo_verified`` / ``verified`` are only ``True`` when a human
read the upstream card or the Hub API. Every ``approx_weights_gb`` is an
*estimate to be measured* — ``scripts/bench.py`` records real peak VRAM so these
stop being guesses. See ``docs/adr/0003-no-guessed-model-ids.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from lecturetron.types.core import ModelRequirements

__all__ = [
    "CATALOG",
    "ModelKind",
    "ModelSpec",
    "PersianSupport",
    "QuantSpec",
    "Runtime",
    "get_spec",
    "list_specs",
    "resolve_variant",
    "specs_for_stack",
]

ModelKind = Literal["asr", "multimodal", "llm", "streaming-asr"]
PersianSupport = Literal["native", "strong", "partial", "weak", "unknown", "unsupported"]
Stack = Literal[
    "faster-whisper", "transformers", "qwen-asr", "ct2", "gguf", "onnx", "http", "custom"
]
Runtime = Literal[
    "ctranslate2",
    "transformers",
    "qwen-asr",
    "llama.cpp",
    "transcribe.cpp",
    "ggml",
    "sherpa-onnx",
    "http",
]
FileFormat = Literal["safetensors", "ct2", "gguf", "onnx"]


@dataclass(frozen=True, slots=True)
class QuantSpec:
    """One concrete, loadable variant of a model."""

    id: str
    format: FileFormat
    runtime: Runtime
    repo: str
    bits: float | None = None
    approx_weights_gb: float = 0.0
    verified: bool = False
    filenames: tuple[str, ...] = ()
    notes: str = ""

    @property
    def key(self) -> str:
        return self.id

    def display(self) -> str:
        bits = f" {self.bits:g}-bit" if self.bits else ""
        size = f"~{self.approx_weights_gb:.1f} GB" if self.approx_weights_gb else "size unknown"
        return f"{self.id:<16} {self.format:<11} {self.runtime:<15}{bits:<8} {size}"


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
    #: The original checkpoint this was derived from, when ``repo`` is a
    #: converted build. Provenance only - never passed to a runtime constructor.
    upstream_repo: str | None = None
    upstream_license: str | None = None
    params: str | None = None
    license: str | None = None
    languages: tuple[str, ...] = ()
    persian: PersianSupport = "unknown"
    persian_notes: str = ""
    word_timestamps: bool = False
    diarization: bool = False
    hotwords: bool = False
    streaming: bool = False
    #: True when the model can be handed a whole lecture in one call.
    long_form: bool = False
    #: Sample rate the model actually wants. 24 kHz for VibeVoice, 16 kHz for most.
    native_sample_rate: int = 16_000
    needs_audio: bool = True
    notes: str = ""
    load_kwargs: dict[str, object] = field(default_factory=dict)
    quantizations: tuple[QuantSpec, ...] = ()
    requirements: ModelRequirements = field(default_factory=ModelRequirements)
    docs: str | None = None

    @property
    def usable(self) -> bool:
        """True once we know which checkpoint to load."""
        return self.repo is not None or bool(self.quantizations)

    def variant(self, quant: str | None) -> QuantSpec | None:
        """Resolve ``quant`` against this model. ``None``/``default`` = the base repo."""
        if not quant or quant in {"auto", "none", "default"}:
            return None
        for candidate in self.quantizations:
            if candidate.id == quant:
                return candidate
        known = ", ".join(q.id for q in self.quantizations) or "(none)"
        raise KeyError(f"{self.id} has no variant {quant!r}; known variants: {known}")

    def display(self) -> str:
        target = self.repo or (self.quantizations[0].repo if self.quantizations else "repo: TBD")
        return f"{self.id:<26} {self.family:<12} {self.persian:<8} {target}"


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------
# The OpenAI weights are apache-2.0 per the HF model card YAML. The CTranslate2
# builds we actually load are Systran's, published under MIT. Both are recorded
# so the NOTICE can state which applies to what.
_WHISPER_UPSTREAM_LICENSE = "apache-2.0"
_WHISPER_CT2_LICENSE = "mit"

CATALOG: tuple[ModelSpec, ...] = (
    # -- Whisper family ------------------------------------------------------
    ModelSpec(
        id="whisper-large-v3",
        label="Whisper large-v3",
        family="whisper",
        kind="asr",
        stack="faster-whisper",
        repo="Systran/faster-whisper-large-v3",
        repo_verified=True,
        params="1.55B",
        license=_WHISPER_CT2_LICENSE,
        languages=("multilingual", "fa"),
        persian="strong",
        persian_notes="Multilingual decoder; decent Persian, needs post-processing.",
        word_timestamps=True,
        hotwords=True,
        notes=(
            "Accuracy reference point. The card recommends chunk_length_s=30 and "
            "documents hallucination/repetition failure modes."
        ),
        requirements=ModelRequirements(
            min_vram_gb=1.8,
            recommended_vram_gb=6.0,
            ctx_size=30.0,
            max_audio_seconds=30.0,
            quantization="int8",
            notes=("int8 on a 4 GB card; beam_size=1 recommended",),
        ),
        upstream_repo="openai/whisper-large-v3",
        upstream_license=_WHISPER_UPSTREAM_LICENSE,
        docs="docs/research/whisper.md",
    ),
    ModelSpec(
        id="whisper-large-v3-turbo",
        label="Whisper large-v3 turbo",
        family="whisper",
        kind="asr",
        stack="faster-whisper",
        repo="Systran/faster-whisper-turbo",
        repo_verified=True,
        params="809M",
        license=_WHISPER_CT2_LICENSE,
        languages=("multilingual", "fa"),
        persian="strong",
        persian_notes="Same decoder family as large-v3, 4-layer encoder.",
        word_timestamps=True,
        hotwords=True,
        notes="Best speed/quality trade-off. Default for 4 GB cards.",
        requirements=ModelRequirements(
            min_vram_gb=1.0,
            recommended_vram_gb=4.0,
            ctx_size=30.0,
            max_audio_seconds=30.0,
            quantization="int8_float16",
        ),
        upstream_repo="openai/whisper-large-v3-turbo",
        upstream_license=_WHISPER_UPSTREAM_LICENSE,
        docs="docs/research/whisper.md",
    ),
    ModelSpec(
        id="whisper-small",
        label="Whisper small",
        family="whisper",
        kind="asr",
        stack="faster-whisper",
        repo="Systran/faster-whisper-small",
        repo_verified=True,
        params="244M",
        license=_WHISPER_CT2_LICENSE,
        languages=("multilingual", "fa"),
        persian="partial",
        word_timestamps=True,
        hotwords=True,
        notes="CPU-friendly smoke test and fallback when VRAM is tiny.",
        requirements=ModelRequirements(
            min_vram_gb=0.6,
            recommended_vram_gb=1.5,
            ctx_size=30.0,
            max_audio_seconds=30.0,
        ),
        upstream_repo="openai/whisper-small",
        upstream_license=_WHISPER_UPSTREAM_LICENSE,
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
        persian_notes="Persian-only finetune; expected to win on fa lecture audio.",
        word_timestamps=True,
        hotwords=True,
        notes=(
            "Runs through the same WhisperFamily backend as upstream Whisper. "
            "Needs the exact repo id before it can load."
        ),
        requirements=ModelRequirements(
            min_vram_gb=1.0,
            recommended_vram_gb=4.0,
            ctx_size=30.0,
            max_audio_seconds=30.0,
            quantization="int8_float16",
        ),
        docs="docs/research/nezamisafa.md",
    ),
    # -- VibeVoice ----------------------------------------------------------
    ModelSpec(
        id="vibevoice-asr",
        label="VibeVoice-ASR (7B)",
        family="vibevoice",
        kind="asr",
        stack="transformers",
        repo="microsoft/VibeVoice-ASR-HF",
        repo_verified=True,
        params="7B",
        license="mit",
        languages=("multilingual", "fa", "en"),
        persian="strong",
        persian_notes="`fa` is in the advertised 50+ language list.",
        # Utterance-level Start/End only; there are no per-word timings.
        word_timestamps=False,
        diarization=True,
        hotwords=True,
        long_form=True,
        native_sample_rate=24_000,
        notes=(
            "60 minutes in one pass within 64K tokens; output parses to "
            "{Start, End, Speaker, Content}, i.e. already our Segment shape. "
            "Needs transformers>=5.3.0. 7B does not fit 4 GB unquantised."
        ),
        quantizations=(
            QuantSpec(
                id="nf4",
                format="safetensors",
                runtime="transformers",
                repo="Dubedo/VibeVoice-ASR-HF-NF4",
                bits=4,
                approx_weights_gb=3.6,
                notes="bitsandbytes NF4 of the HF port; tight on 4 GB, use offload.",
            ),
            QuantSpec(
                id="int8",
                format="safetensors",
                runtime="transformers",
                repo="Dubedo/VibeVoice-ASR-HF-INT8",
                bits=8,
                approx_weights_gb=7.2,
                notes="bitsandbytes INT8; needs 8 GB+.",
            ),
            QuantSpec(
                id="bitnet",
                format="gguf",
                runtime="ggml",
                repo="microsoft/VibeVoice-ASR-BitNet",
                verified=True,
                notes="Official BitNet build, published for CPU inference. Runtime API unverified.",
            ),
            QuantSpec(
                id="gguf-7b",
                format="gguf",
                runtime="ggml",
                repo="cstr/vibevoice-asr-GGUF",
                approx_weights_gb=4.5,
                notes=(
                    "ggml conversion of the 7B ASR model. Tags list fa, "
                    "timestamps, hotwords, diarization and long-form."
                ),
            ),
            QuantSpec(
                id="gguf-streaming-1.5b",
                format="gguf",
                runtime="ggml",
                repo="cstr/vibevoice-asr-streaming-1.5b-GGUF",
                approx_weights_gb=1.2,
                notes=(
                    "1.5B streaming conversion - small enough for a 4 GB card, "
                    "which makes this the most promising VibeVoice-class option here."
                ),
            ),
        ),
        requirements=ModelRequirements(
            min_vram_gb=4.0,
            recommended_vram_gb=16.0,
            min_ram_gb=16.0,
            max_audio_seconds=3600.0,
            notes=(
                "generate(tokenizer_chunk_size=...) must be a multiple of 3200 "
                "(hop length); default 1440000 = 60 s @ 24 kHz. Shrink on small cards.",
            ),
        ),
        docs="docs/research/vibevoice.md",
    ),
    # -- Qwen3 --------------------------------------------------------------
    ModelSpec(
        id="qwen3-asr-1.7b",
        label="Qwen3-ASR-1.7B",
        family="qwen",
        kind="multimodal",
        stack="qwen-asr",
        repo="Qwen/Qwen3-ASR-1.7B",
        repo_verified=True,
        params="1.7B",
        license="apache-2.0",
        languages=("multilingual", "fa"),
        persian="strong",
        persian_notes=(
            "`fa` is an explicitly supported language, but the forced aligner "
            "(the only timestamp source) does not cover Persian."
        ),
        word_timestamps=True,
        long_form=True,
        native_sample_rate=16_000,
        notes=(
            "Package `qwen-asr`. Timestamps require the separate "
            "Qwen3-ForcedAligner-0.6B, which covers 11 languages and not fa. "
            "max_new_tokens must scale with audio length."
        ),
        quantizations=(
            QuantSpec(
                id="gguf-q6_k_xl",
                format="gguf",
                runtime="llama.cpp",
                repo="ggml-org/Qwen3-ASR-1.7B-GGUF",
                bits=6.5,
                approx_weights_gb=1.4,
                notes="ggml-org conversion. ~2.4x smaller than the 3.4 GB safetensors file.",
            ),
            QuantSpec(
                id="gguf-q5_k_m",
                format="gguf",
                runtime="llama.cpp",
                repo="FlippyDora/qwen3-asr-1.7b-GGUF",
                bits=5.5,
                approx_weights_gb=1.2,
            ),
        ),
        requirements=ModelRequirements(
            min_vram_gb=3.4,
            recommended_vram_gb=8.0,
            min_ram_gb=6.0,
            max_audio_seconds=1200.0,
            notes=("bf16 weights ~3.4 GB before KV cache; use a GGUF variant on 4 GB",),
        ),
        docs="docs/research/qwen3-asr.md",
    ),
    ModelSpec(
        id="qwen3-asr-0.6b",
        label="Qwen3-ASR-0.6B",
        family="qwen",
        kind="multimodal",
        stack="qwen-asr",
        repo="Qwen/Qwen3-ASR-0.6B",
        repo_verified=True,
        params="0.6B",
        license="apache-2.0",
        languages=("multilingual", "fa"),
        persian="strong",
        persian_notes="Same language coverage as 1.7B, including Persian.",
        word_timestamps=True,
        long_form=True,
        native_sample_rate=16_000,
        notes="The variant that fits a 4 GB card unquantised (~1.2 GB bf16).",
        quantizations=(
            QuantSpec(
                id="gguf-q4_k_m",
                format="gguf",
                runtime="transcribe.cpp",
                repo="OpenVoiceOS/qwen3-asr-0.6b-q4-k-m",
                bits=4.5,
                approx_weights_gb=0.5,
                notes="`fa` in tags; transcribe.cpp runtime.",
            ),
            QuantSpec(
                id="gguf-q8",
                format="gguf",
                runtime="transcribe.cpp",
                repo="handy-computer/Qwen3-ASR-0.6B-gguf",
                bits=8,
                approx_weights_gb=0.8,
                notes="Most downloaded Qwen3-ASR GGUF; `fa` in tags.",
            ),
            QuantSpec(
                id="onnx-int8",
                format="onnx",
                runtime="sherpa-onnx",
                repo="csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
                bits=8,
                approx_weights_gb=0.7,
                notes="sherpa-onnx export.",
            ),
        ),
        requirements=ModelRequirements(
            min_vram_gb=1.4,
            recommended_vram_gb=4.0,
            min_ram_gb=3.0,
            max_audio_seconds=1200.0,
        ),
        docs="docs/research/qwen3-asr.md",
    ),
    # -- candidates awaiting verification ------------------------------------
    ModelSpec(
        id="qwen3-asr-1.7b-persian",
        label="Qwen3-ASR-1.7B-Persian (community finetune)",
        family="qwen",
        kind="asr",
        stack="qwen-asr",
        repo="Neurai/Qwen3-ASR-1.7B-Persian",
        repo_verified=False,
        params="1.7B",
        license="apache-2.0",
        languages=("fa",),
        persian="native",
        persian_notes="A Persian-specific finetune of Qwen3-ASR-1.7B.",
        long_form=True,
        notes=(
            "Community finetune, low adoption. Registered so it can be A/B tested "
            "against the Persian Whisper finetune; verify quality and training "
            "data before trusting it."
        ),
        requirements=ModelRequirements(
            min_vram_gb=3.4,
            recommended_vram_gb=8.0,
            max_audio_seconds=1200.0,
        ),
        docs="docs/research/qwen3-asr.md",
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
        license="cc-by-4.0",
        languages=("bg hr cs da nl en et fi el hu it lv lt mt pl pt ro sk sl sv es uk",),
        persian="unsupported",
        persian_notes=(
            "Multilingual, but the published language list has no fa. "
            "Disqualified for this project: see docs/research/parakeet.md."
        ),
        notes=(
            "Has GGUF conversions (transcribe.cpp, parakeet.cpp, ggml) and native "
            "punctuation, which is attractive - just not for Persian."
        ),
        quantizations=(
            QuantSpec(
                id="gguf",
                format="gguf",
                runtime="transcribe.cpp",
                repo="Nairod785/parakeet-ultra-gguf",
                notes="transcribe.cpp conversion of moondream/parakeet-ultra.",
            ),
        ),
        requirements=ModelRequirements(
            min_vram_gb=2.0,
            recommended_vram_gb=6.0,
            notes=("check punctuation support and fa coverage",),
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
        long_form=True,
        notes=(
            "Long-form/streaming candidate. Nothing confirmed yet: "
            "docs/research/audio8.md is still open."
        ),
        requirements=ModelRequirements(
            min_vram_gb=3.0,
            recommended_vram_gb=8.0,
            notes=("streaming API; implement backends/audio8.py against real docs",),
        ),
        docs="docs/research/audio8.md",
    ),
    ModelSpec(
        id="echo",
        label="Deterministic fake ASR (dry runs and tests)",
        family="echo",
        kind="asr",
        stack="custom",
        repo="builtin://echo",
        repo_verified=True,
        languages=("multilingual",),
        persian="unknown",
        word_timestamps=True,
        long_form=True,
        needs_audio=False,
        notes=(
            "Not a model. Produces deterministic pseudo-words from a hash of the "
            "audio so `lecturetron run --dry-run` and the test suite exercise the "
            "whole pipeline without weights."
        ),
        requirements=ModelRequirements(max_audio_seconds=3600.0),
    ),
    ModelSpec(
        id="http-asr",
        label="OpenAI-compatible ASR server (serves any GGUF runtime)",
        family="http",
        kind="asr",
        stack="http",
        repo=None,
        repo_verified=False,
        languages=(),
        persian="unknown",
        long_form=True,
        notes=(
            "Transport, not a model. With `model.runtime = http` any checkpoint "
            "whose QuantSpec names an HTTP-served runtime (llama.cpp, ggml, "
            "transcribe.cpp, audio.cpp, sherpa-onnx) is reached through "
            "POST /v1/audio/transcriptions. Timestamps depend on the server."
        ),
        requirements=ModelRequirements(
            min_vram_gb=0.0,
            min_ram_gb=0.5,
            max_audio_seconds=3600.0,
        ),
        docs="docs/research/gguf-ecosystem.md",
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


# ---------------------------------------------------------------------------
# queries
# ---------------------------------------------------------------------------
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


def resolve_variant(model_ref: str) -> tuple[ModelSpec, QuantSpec | None]:
    """Resolve ``id`` or ``id@quant`` to a model and an optional variant.

    ``quant="auto"`` picks the smallest-footprint variant whose runtime has a
    backend, which is what a 4 GB card wants. ``quant=None`` keeps the base repo.
    """
    model_id, _, quant = model_ref.partition("@")
    spec = get_spec(model_id)
    if not quant or quant == "auto":
        return spec, None
    return spec, spec.variant(quant)
