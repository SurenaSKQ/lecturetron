"""Model catalog.

A model names three things: a checkpoint, a runtime and a quantization. This
module describes two levels of that.

ModelSpec
    The logical model: family, language coverage, how long a single audio
    window may be, whether it does diarization, which runtimes exist.

QuantSpec
    One concrete way of loading it: a repo, a file format, a runtime, an
    approximate weights footprint, and whether that footprint claim has been
    verified.

--model accepts id or id@quant (for example qwen3-asr-1.7b@gguf-q6_k_xl). The
registry resolves it before anything is downloaded, so a wrong or nonexistent
variant fails before the 1.4 GB transfer starts.

Provenance rule: repo_verified and verified are only True when a human read the
upstream card or the Hub API. Every approx_weights_gb value is an estimate to be
measured. scripts/bench.py records real peak VRAM so these stop being guesses.
See docs/adr/0003-no-guessed-model-ids.txt.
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
    "parse_model_ref",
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
    #: A decode budget for the variant. None leaves the budget to the
    #: settings, which scale it with the length of the audio.
    max_new_tokens: int | None = None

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
    #: The original checkpoint this was derived from, when repo is a converted
    #: build. Provenance only, never passed to a runtime constructor.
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
    #: Sample rate the model wants. 24 kHz for VibeVoice, 16 kHz for most.
    native_sample_rate: int = 16_000
    needs_audio: bool = True
    notes: str = ""
    #: The kwargs of the loader. The field takes no part in the hash, because
    #: a dict cannot be hashed, and the frozen dataclass would raise.
    load_kwargs: dict[str, object] = field(default_factory=dict, hash=False)
    quantizations: tuple[QuantSpec, ...] = ()
    requirements: ModelRequirements = field(default_factory=ModelRequirements)
    docs: str | None = None

    @property
    def usable(self) -> bool:
        """True once we know which checkpoint to load."""
        return self.repo is not None or bool(self.quantizations)

    def variant(self, quant: str | None) -> QuantSpec | None:
        """Resolve quant against this model. None and default mean the base repo."""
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
# builds this code loads are Systran's, published under MIT. Both licences are
# recorded so the NOTICE can state which applies to what.
_WHISPER_UPSTREAM_LICENSE = "apache-2.0"
_WHISPER_CT2_LICENSE = "mit"


def _omniasr_spec(model_id: str, label: str, params: str) -> ModelSpec:
    """Build one official OmniASR v2 family entry."""
    return ModelSpec(
        id=model_id,
        label=label,
        family="omniasr",
        kind="asr",
        stack="transformers",
        repo=f"hf-audio/{model_id}",
        repo_verified=True,
        params=params,
        license="apache-2.0",
        languages=("multilingual", "fa"),
        persian="strong",
        persian_notes=(
            "The family advertises multilingual recognition; Persian uses the same "
            "16 kHz path."
        ),
        word_timestamps=False,
        long_form=False,
        native_sample_rate=16_000,
        notes=(
            "Official OmniASR v2 checkpoint. The Transformers integration currently "
            "returns text without word timestamps."
        ),
        requirements=ModelRequirements(
            max_audio_seconds=1200.0,
            notes=("Use the Transformers extra; measure VRAM for the selected parameter size.",),
        ),
        docs="docs/research/omniasr.txt",
    )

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
        docs="docs/research/whisper.txt",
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
        docs="docs/research/whisper.txt",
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
        docs="docs/research/whisper.txt",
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
        docs="docs/research/nezamisafa.txt",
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
        docs="docs/research/vibevoice.txt",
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
        docs="docs/research/qwen3-asr.txt",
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
        docs="docs/research/qwen3-asr.txt",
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
        docs="docs/research/qwen3-asr.txt",
    ),
    # -- OmniASR v2 ---------------------------------------------------------
    _omniasr_spec("omniasr-ctc-300m-v2", "OmniASR CTC 300M v2", "300M"),
    _omniasr_spec("omniasr-ctc-1b-v2", "OmniASR CTC 1B v2", "1B"),
    _omniasr_spec("omniasr-ctc-3b-v2", "OmniASR CTC 3B v2", "3B"),
    _omniasr_spec("omniasr-ctc-7b-v2", "OmniASR CTC 7B v2", "7B"),
    _omniasr_spec("omniasr-llm-300m-v2", "OmniASR LLM 300M v2", "300M"),
    _omniasr_spec("omniasr-llm-1b-v2", "OmniASR LLM 1B v2", "1B"),
    _omniasr_spec("omniasr-llm-3b-v2", "OmniASR LLM 3B v2", "3B"),
    _omniasr_spec("omniasr-llm-7b-v2", "OmniASR LLM 7B v2", "7B"),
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
        docs="docs/research/gguf-ecosystem.txt",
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
        docs="docs/research/llm.txt",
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


def parse_model_ref(model_ref: str) -> tuple[str, str]:
    """Split id@quant into the model id and the variant id.

    The resolution of the pair lives in lecturetron.backends.registry, which
    is where the catalog and the registry meet. A second function of the
    same name here disagreed with it about what "auto" means.
    """
    model_id, _, quant = model_ref.partition("@")
    return model_id, quant
