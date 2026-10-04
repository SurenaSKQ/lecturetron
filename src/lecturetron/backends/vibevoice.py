"""VibeVoice-ASR backend.

Implemented from the upstream material in
``docs/research/models_and_usage_guides/VibeVoice-ASR/README.md`` plus the two
documents it links (``github.com/microsoft/VibeVoice/blob/main/docs/vibevoice-asr.md``
and the Hugging Face card for ``microsoft/VibeVoice-ASR-HF``).

Why this engine is interesting
------------------------------
It is the only candidate that removes two of our hard problems at once:

* **60 minutes in a single pass** within a 64K token budget, so a lecture needs
  no chunk seams, no context padding and no overlap de-duplication.
  ``capabilities.long_form`` makes the planner emit one chunk.
* **Who / When / What.** Its output parses to
  ``{"Start", "End", "Speaker", "Content"}``, which is already our
  :class:`~lecturetron.types.Segment` shape. Speaker labels come from the model,
  so there is no diarization dependency.

The cost is size: 7B does not fit a 4 GB card unquantised. Use a variant
(``--model vibevoice-asr@nf4``) or CPU with offload.

Unverified on this machine
--------------------------
The class name, call signature and output format come from the model card and
were transcribed carefully, but no 7B checkpoint was downloaded here, so the first
real run may need small adjustments. Every assumption is marked ``verified:
False`` or ``unverified`` below, and the two places most likely to need a fix
(:meth:`_decode` and ``_audio_input``) are isolated for that reason.
"""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path
from typing import Any

from lecturetron.backends.base import (
    ASRBackend,
    BackendCapabilities,
    TranscribeRequest,
    TranscribeResult,
    normalize_segments,
)
from lecturetron.backends.registry import register
from lecturetron.device import ensure_cuda_runtime_on_path, system_ram_gb
from lecturetron.errors import BackendError, OutOfMemoryError
from lecturetron.logging_setup import get_logger
from lecturetron.types import Segment, Word

__all__ = ["VibeVoiceBackend", "is_available", "parse_transcription"]

log = get_logger(__name__)

MODEL_ID = "microsoft/VibeVoice-ASR-HF"

#: The card: audio is chunked into 60 s segments at 24 kHz and the convolution
#: states are cached between them. 1440000 samples = 60 s @ 24 kHz.
DEFAULT_TOKENIZER_CHUNK = 1_440_000

#: "the `tokenizer_chunk_size` argument ... should be a multiple of the hop
#: length (3200 for the original acoustic tokenizer)". The card's own
#: small-memory example uses 64000, i.e. 2 s.
HOP_LENGTH = 3_200
TOKENIZER_CHUNK_FLOOR = 64_000

#: Keys the card documents for the parsed output.
_KEYS = {
    "start": ("Start", "start", "start_time"),
    "end": ("End", "end", "end_time"),
    "speaker": ("Speaker", "speaker", "speaker_id"),
    "content": ("Content", "content", "text"),
}


def is_available() -> bool:
    """Ready to run once transformers is new enough and a repo is configured."""
    try:
        from lecturetron.types.model import get_spec

        return bool(get_spec("vibevoice-asr").usable)
    except KeyError:  # pragma: no cover
        return False


def parse_transcription(rows: Any) -> list[Segment]:
    """Map the parsed output onto segments.

    The card is explicit that ``return_format="parsed"`` *tries* to produce a
    list of dicts and that "if they fail, the generated output is returned as-is".
    So a bare string is a real possibility, not a theoretical one, and this
    handles it rather than exploding.
    """
    if rows is None:
        return []
    if isinstance(rows, str):
        text = rows.strip()
        if not text:
            return []
        return [Segment(start=0.0, end=0.0, text=text, flags=["no-timestamps"])]
    if isinstance(rows, dict):
        rows = [rows]

    out: list[Segment] = []
    for index, row in enumerate(rows):
        if isinstance(row, str):
            if row.strip():
                out.append(Segment(start=0.0, end=0.0, text=row.strip(), flags=["no-timestamps"]))
            continue

        start = _first(row, _KEYS["start"])
        end = _first(row, _KEYS["end"])
        speaker = _first(row, _KEYS["speaker"])
        content = _first(row, _KEYS["content"])
        text = str(content).strip() if content is not None else ""
        if not text:
            continue

        # Missing timings are normal for a failed parse; keep the row rather than
        # dropping text, but leave the timestamps at zero so nothing downstream
        # invents them.
        out.append(
            Segment(
                start=max(0.0, _number(start) or 0.0),
                end=max(0.0, _number(end) or 0.0),
                text=text,
                speaker=f"spk{speaker}" if speaker is not None else None,
                model=MODEL_ID,
                flags=[] if start is not None and end is not None else ["no-timestamps"],
                id=f"v{index:05d}",
            )
        )
    return out


def _first(row: Any, names: tuple[str, ...]) -> Any:
    if isinstance(row, dict):
        for name in names:
            if name in row:
                return row[name]
        return None
    for name in names:
        if hasattr(row, name):
            return getattr(row, name)
    return None


def _number(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


@register
class VibeVoiceBackend(ASRBackend):
    """60-minute single-pass ASR with speaker labels."""

    family = "vibevoice"
    model_id = "vibevoice-asr"
    capabilities = BackendCapabilities(
        # Utterance-level Start/End only. There are no per-word timings, so
        # word_timestamps is False and the subtitle exporter estimates word
        # boundaries within each utterance.
        word_timestamps=False,
        diarization=True,
        hotwords=True,
        streaming=False,
        batch=True,
        temperature_ladder=False,
        task_translate=False,
        prompt=True,
        long_form=True,
        max_audio_seconds=3600.0,
        native_sample_rate=24_000,
        languages=("multilingual", "fa"),
        persian="strong",
        notes="60 min single pass; Who/When/What. 7B needs a quantized variant.",
    )

    #: The card only documents a path/URL for `audio`. Writing the block to a
    #: temporary wav is the predictable option; switch to True if the processor
    #: is ever confirmed to accept a raw array.
    audio_input_as_file: bool = True

    #: bfloat16 is what the card uses and what a 60K-context model wants; fp16
    #: is not obviously safe over that context length.
    preferred_dtype: str = "bfloat16"

    def __init__(self, settings: Any, device: Any = None) -> None:
        super().__init__(settings, device)
        self._temp_files: list[Path] = []

    # -- lifecycle ---------------------------------------------------------
    def _load(self) -> Any:
        try:
            import transformers
            from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration
        except ImportError as exc:
            msg = (
                "the VibeVoice backend needs transformers>=5.3.0 "
                "(pip install 'lecturetron[transformers]')"
            )
            raise BackendError(msg) from exc

        version = getattr(transformers, "__version__", "0")
        if not _version_at_least(version, (5, 3, 0)):
            msg = (
                f"VibeVoice-ASR requires transformers>=5.3.0 for "
                f"VibeVoiceAsrForConditionalGeneration, found {version}"
            )
            raise BackendError(msg)

        repo = self._target_repo()
        cache = str(self.settings.paths.models_dir)
        dtype = self._torch_dtype()
        ensure_cuda_runtime_on_path()

        log.info(
            "vibevoice: repo=%s dtype=%s device=%s quant=%s",
            repo,
            dtype,
            self.device.kind,
            self.variant.id if self.variant else "none",
        )

        processor = AutoProcessor.from_pretrained(repo, cache_dir=cache)
        load_kwargs: dict[str, Any] = {
            "cache_dir": cache,
            "dtype": dtype,
            **self._quant_kwargs(),
        }
        if self.device.is_cuda:
            load_kwargs["device_map"] = f"cuda:{self.device.index}"
        elif self.model_config.offload_folder:
            offload = Path(self.model_config.offload_folder)
            offload.mkdir(parents=True, exist_ok=True)
            load_kwargs["device_map"] = "auto"
            load_kwargs["offload_folder"] = str(offload)
            load_kwargs["max_memory"] = {0: f"{int(self._cpu_budget_gb())}GiB"}

        try:
            model = VibeVoiceAsrForConditionalGeneration.from_pretrained(repo, **load_kwargs)
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise OutOfMemoryError(str(exc)) from exc
            raise

        model.eval()
        return {"processor": processor, "model": model, "repo": repo}

    def _target_repo(self) -> str:
        variant = self.variant
        if variant is not None:
            return variant.repo
        return self.spec.repo or MODEL_ID

    def _quant_kwargs(self) -> dict[str, Any]:
        """bitsandbytes config for the nf4 / int8 variants."""
        variant = self.variant
        if variant is None or variant.bits is None or variant.bits > 8:
            return {}
        try:
            from transformers import BitsAndBytesConfig
        except ImportError:
            log.warning(
                "transformers cannot build a quantisation config; loading %s unquantised",
                variant.id,
            )
            return {}
        if variant.bits <= 4:
            return {"quantization_config": BitsAndBytesConfig(load_in_4bit=True)}
        return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True)}

    def _cpu_budget_gb(self) -> float:
        """How much RAM CPU offload may use, leaving headroom for the OS."""
        free = self.device.free_vram_gb or 0.0
        return max(2.0, system_ram_gb() - free - 2.0)

    def _torch_dtype(self) -> Any:
        import torch

        if self.device.kind == "cpu":
            return torch.float32
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }.get(self.preferred_dtype, torch.bfloat16)

    # -- inference ---------------------------------------------------------
    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
        bundle = self._handle
        if bundle is None:  # pragma: no cover - guarded by load()
            msg = "backend used before load()"
            raise BackendError(msg)

        processor = bundle["processor"]
        model = bundle["model"]

        prompt = self._hotword_prompt(request)
        audio = self._audio_input(request, processor)

        generate_kwargs: dict[str, Any] = {}
        chunk_size = self._tokenizer_chunk_size()
        if chunk_size:
            generate_kwargs["tokenizer_chunk_size"] = chunk_size
        if request.max_new_tokens:
            generate_kwargs["max_new_tokens"] = request.max_new_tokens

        try:
            with torch_no_grad():
                inputs = processor.apply_transcription_request(audio=audio, prompt=prompt).to(
                    model.device, model.dtype
                )
                output_ids = model.generate(**inputs, **generate_kwargs)
                # generate() returns prompt + completion; without this slice the
                # "transcript" begins with the instruction text.
                generated = output_ids[:, inputs["input_ids"].shape[1] :]
                rows = processor.decode(generated, return_format="parsed")[0]
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise OutOfMemoryError(str(exc)) from exc
            raise

        segments = parse_transcription(rows)
        timed = [s for s in segments if "no-timestamps" not in s.flags]
        if segments and not timed:
            log.warning(
                "VibeVoice returned text without timestamps; the transcript will be "
                "text-only. If the model supports Who/When/What, this usually means the "
                "parse failed - check the raw output with `--log-level debug`."
            )

        return TranscribeResult(
            segments=normalize_segments(segments, model_id=self.model_id),
            language=request.language,
            duration=request.duration,
            meta={
                "repo": bundle["repo"],
                "prompt_chars": len(prompt or ""),
                "tokenizer_chunk_size": chunk_size,
                "speakers": sorted({s.speaker for s in segments if s.speaker}),
            },
        )

    def _hotword_prompt(self, request: TranscribeRequest) -> str | None:
        """The card's ``prompt=`` is the hotword / context channel.

        Example from the model card: ``prompt="About VibeVoice"`` changes
        "Revevoices" into "VibeVoice". Ours is the project glossary.
        """
        terms = [t.strip() for t in request.hotwords if t and t.strip()]
        return ", ".join(terms) if terms else None

    def _tokenizer_chunk_size(self) -> int | None:
        """Acoustic-tokenizer window. Must be a multiple of the hop length."""
        configured = self.model_config.tokenizer_chunk_size
        if not configured:
            return None
        if configured % HOP_LENGTH:
            rounded = max(TOKENIZER_CHUNK_FLOOR, (configured // HOP_LENGTH) * HOP_LENGTH)
            log.warning(
                "tokenizer_chunk_size=%s is not a multiple of the %s hop length; using %s",
                configured,
                HOP_LENGTH,
                rounded,
            )
            return rounded
        return configured

    def _audio_input(self, request: TranscribeRequest, processor: Any) -> Any:
        """Hand the processor something it is documented to accept.

        The card only shows a URL and a path for ``audio``, so the safe default
        is a temporary wav at the model's 24 kHz. Unverified: whether the
        processor also takes a raw ``(np.ndarray, sr)``.
        """
        if not self.audio_input_as_file:
            return request.audio

        import soundfile as sf

        handle = tempfile.NamedTemporaryFile(  # noqa: SIM115 - closed via the context
            prefix="lecturetron-vibevoice-", suffix=".wav", delete=False
        )
        path = Path(handle.name)
        handle.close()
        sf.write(str(path), request.audio, request.sample_rate, subtype="PCM_16")
        self._temp_files.append(path)
        _ = processor
        return str(path)

    def _free(self) -> None:
        for path in self._temp_files:
            with contextlib.suppress(OSError):
                path.unlink()
        self._temp_files = []
        self._handle = None

    # -- presentation ------------------------------------------------------
    def info(self) -> dict[str, Any]:
        base = super().info()
        base["implemented"] = is_available()
        base["diarization"] = True
        base["needs_temp_wav"] = self.audio_input_as_file
        return base


def torch_no_grad() -> Any:
    """``torch.no_grad()`` without importing torch at module scope."""
    import torch

    return torch.no_grad()


def _version_at_least(version: str, minimum: tuple[int, ...]) -> bool:
    parts: list[int] = []
    for chunk in version.split("."):
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts[: len(minimum)]) >= minimum


def estimated_words(segment: Segment) -> list[Word]:
    """Word timings for a segment that has none, distributed by character count.

    VibeVoice emits utterance-level ``Start``/``End`` only. A 40-character
    utterance rendered as one caption is unreadable, so the exporter needs
    *some* internal boundaries. Weighting by character count is an estimate, not
    a measurement, and the caller marks the result as such.
    """
    text = segment.text.strip()
    if not text or segment.end <= segment.start:
        return []
    tokens = text.split()
    if len(tokens) < 2:
        return []

    weights = [max(1, len(token)) for token in tokens]
    total = float(sum(weights))
    span = segment.end - segment.start
    words: list[Word] = []
    cursor = segment.start
    for token, weight in zip(tokens, weights, strict=True):
        duration = span * weight / total
        words.append(Word(start=cursor, end=cursor + duration, word=token))
        cursor += duration
    return words
