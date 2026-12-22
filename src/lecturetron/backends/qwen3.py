"""Qwen3-ASR backend (1.7B / 0.6B and community finetunes).

Implemented from the official model card at
docs/research/models_and_usage_guides/Qwen3-ASR-1.7B/README.txt:

    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=32,
        max_new_tokens=256,
    )
    results = model.transcribe(audio=..., language=None, return_time_stamps=True)

Two facts from the card shape this file:

- max_new_tokens must scale with audio length. A constant truncates a 30 s
  chunk mid-sentence, so the runner derives it from the chunk duration via
  ModelConfig.decode_budget.
- Timestamps come from a separate model, Qwen/Qwen3-ForcedAligner-0.6B, which
  covers 11 languages and not Persian. Asking for timestamps on a Persian
  lecture returns nothing usable and raises no error, so _transcribe refuses and
  explains. Persian runs are text-only.
"""

from __future__ import annotations

from typing import Any

from lecturetron.backends.base import (
    ASRBackend,
    BackendCapabilities,
    TranscribeRequest,
    TranscribeResult,
    normalize_segments,
)
from lecturetron.backends.registry import register
from lecturetron.errors import BackendError, OutOfMemoryError
from lecturetron.logging_setup import get_logger
from lecturetron.types import Segment, Word

__all__ = ["ALIGNER_LANGUAGES", "QwenASRBackend", "aligner_supports"]

log = get_logger(__name__)

#: From the model card's released-models table. Note the absence of fa.
ALIGNER_LANGUAGES = frozenset(
    {
        "zh",
        "en",
        "yue",
        "fr",
        "de",
        "it",
        "ja",
        "ko",
        "pt",
        "ru",
        "es",
    }
)

FORCED_ALIGNER_REPO = "Qwen/Qwen3-ForcedAligner-0.6B"
#: The aligner is documented up to 5 minutes of speech per call.
ALIGNER_MAX_SECONDS = 300.0


def aligner_supports(language: str | None) -> bool:
    """Report whether the forced aligner can time this language. Persian: no."""
    if not language:
        return False
    return language.split("-")[0].lower() in ALIGNER_LANGUAGES


@register
class QwenASRBackend(ASRBackend):
    family = "qwen"
    model_id = "qwen3-asr-1.7b"
    capabilities = BackendCapabilities(
        word_timestamps=True,
        hotwords=False,
        streaming=False,
        batch=True,
        temperature_ladder=True,
        task_translate=False,
        prompt=False,
        long_form=True,
        max_audio_seconds=1200.0,
        native_sample_rate=16_000,
        languages=("multilingual", "fa"),
        persian="strong",
        notes="Timestamps require a second model that does not cover Persian.",
    )

    #: whether to load the forced aligner for word timestamps
    aligner_enabled: bool = True

    def _load(self) -> Any:
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError as exc:
            msg = "the Qwen3 backend needs `pip install qwen-asr` (official package)"
            raise BackendError(msg) from exc

        spec = self.spec
        repo = self._target_repo()

        # The variant carries the number of bits of the weights. The dtype
        # rule below reads it, so the assignment comes first.
        variant = self.variant
        if variant is not None:
            self._variant_bits = variant.bits
            self._variant_max_new_tokens = variant.max_new_tokens

        dtype = self._torch_dtype()
        cache = str(self.settings.paths.models_dir)

        log.info("qwen3-asr: repo=%s dtype=%s device=%s", repo, dtype, self.device.kind)

        kwargs: dict[str, Any] = {
            "dtype": dtype,
            "max_inference_batch_size": self.model_config.batch_size,
            "max_new_tokens": self._budget(30.0),
        }
        if self.device.is_cuda:
            kwargs["device_map"] = f"cuda:{self.device.index}"
        kwargs.update(spec.load_kwargs)

        if self._wants_aligner(spec, self._language()):
            kwargs["forced_aligner"] = FORCED_ALIGNER_REPO
            kwargs["forced_aligner_kwargs"] = {
                "dtype": dtype,
                "device_map": f"cuda:{self.device.index}" if self.device.is_cuda else "cpu",
            }
        else:
            self._warn_no_aligner(spec, self._language())

        try:
            model = Qwen3ASRModel.from_pretrained(repo, cache_dir=cache, **kwargs)
        except Exception as exc:
            if torch.cuda.is_available() and "out of memory" in str(exc).lower():
                raise OutOfMemoryError(str(exc)) from exc
            raise

        self._aligner_loaded = bool(self._wants_aligner(spec, self._language()))
        return model

    def _target_repo(self) -> str:
        variant = self.variant
        if variant is not None:
            return variant.repo
        repo = self.spec.repo
        if not repo:
            msg = f"{self.model_id} has no repo configured"
            raise BackendError(msg)
        return repo

    def _wants_aligner(self, spec: Any, language: str | None) -> bool:
        if not self.aligner_enabled:
            return False
        if not spec.word_timestamps:
            return False
        if not language:
            # The language is not known yet, and the request may name one the
            # aligner covers. The decision used to be made here from the
            # configured language alone, so a run that detected the language
            # lost the timestamps.
            return True
        return aligner_supports(language)

    def _warn_no_aligner(self, spec: Any, language: str | None) -> None:
        if not self.aligner_enabled or not spec.word_timestamps:
            return
        if language and not aligner_supports(language):
            log.warning(
                "timestamps disabled: %s cannot time language %r (the forced aligner "
                "covers %s). Output will be text-only.",
                self.model_id,
                language,
                ", ".join(sorted(ALIGNER_LANGUAGES)),
            )

    def _language(self) -> str | None:
        return self.model_config.language

    def _budget(self, seconds: float) -> int:
        if self._variant_max_new_tokens:
            return self._variant_max_new_tokens
        return self.model_config.decode_budget(seconds)

    _variant_max_new_tokens: int | None = None

    def _dtype_name(self) -> str:
        """The name of the dtype the model loads in.

        The rule about the bits of the variant lives here, so it reads
        without torch.
        """
        if not self.device.is_cuda:
            # The CPU runs float32. A half precision model on the CPU costs
            # more time than it saves, and the device carries the configured
            # dtype whatever the engine can do with it.
            return "float32"
        name = self.device.dtype
        if name in {"float16", "bfloat16"}:
            return name
        if self._variant_bits and self._variant_bits <= 8:
            return "float16"
        return "bfloat16"

    def _torch_dtype(self) -> Any:
        import torch

        return getattr(torch, self._dtype_name())

    _variant_bits: float | None = None

    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
        model = self._handle
        if model is None:  # pragma: no cover - guarded by load()
            msg = "backend used before load()"
            raise BackendError(msg)

        language = self._map_language(request.language or self._language())
        want_stamps = self._wants_timestamps(request)

        try:
            results = model.transcribe(
                audio=request.audio,
                language=language,
                return_time_stamps=want_stamps,
                max_new_tokens=request.max_new_tokens or self._budget(request.duration),
            )
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise OutOfMemoryError(str(exc)) from exc
            raise

        first = results[0] if results else None
        if first is None:
            return TranscribeResult(segments=[], language=language)

        segments = self._to_segments(first, want_stamps)
        return TranscribeResult(
            segments=normalize_segments(segments, model_id=self.model_id, language=first.language),
            language=first.language,
            duration=request.duration,
            meta={
                "runtime": "qwen-asr",
                "repo": self._target_repo(),
                "timestamps": "forced-aligner" if want_stamps else "none",
                "aligner_languages": tuple(sorted(ALIGNER_LANGUAGES)),
            },
        )

    # -- output mapping ----------------------------------------------------
    def _to_segments(self, result: Any, with_stamps: bool) -> list[Segment]:
        """Turn one result object into segments.

        The card documents .text plus optional .time_stamps. Without the aligner
        there is no timing, so the whole chunk becomes a single timestamp-free
        segment and the exporter must not pretend otherwise.
        """
        text = (getattr(result, "text", "") or "").strip()
        if not text:
            return []

        stamps = self._normalize_stamps(result) if with_stamps else []
        if not stamps:
            return [
                Segment(
                    start=0.0,
                    end=0.0,
                    text=text,
                    model=self.model_id,
                    flags=["no-timestamps"],
                )
            ]

        segments: list[Segment] = []
        for span, words in stamps:
            segments.append(
                Segment(
                    start=float(span[0]),
                    end=float(span[1]),
                    text=" ".join(w.word for w in words).strip() or text,
                    words=list(words),
                    model=self.model_id,
                )
            )
        return segments

    def _normalize_stamps(self, result: Any) -> list[tuple[tuple[float, float], list[Word]]]:
        """Coerce the aligner's output into (start, end, words) groups.

        The exact object shape is not documented in the card beyond
        results[0].time_stamps[0], so this handles dicts, tuples and objects,
        and returns an empty list for anything unrecognised rather than
        inventing timings.
        """
        raw = getattr(result, "time_stamps", None)
        if not raw:
            return []

        out: list[tuple[tuple[float, float], list[Word]]] = []
        for item in raw:
            start = _number(_get(item, "start", "start_time", "Start"))
            end = _number(_get(item, "end", "end_time", "End"))
            token = _get(item, "text", "word", "token", "Content")
            if start is None or end is None or not token:
                continue
            if out and abs(out[-1][0][1] - start) < 1e-6:
                out[-1][1].append(Word(start=start, end=end, word=str(token)))
            else:
                out.append(((start, end), [Word(start=start, end=end, word=str(token))]))
        return out

    def _wants_timestamps(self, request: TranscribeRequest) -> bool:
        """Whether the model is asked for word timestamps.

        The aligner covers a set of language codes, and the request holds the
        code the user wrote. The name the card takes is not a code, and the
        aligner covered none of the languages it was asked for.
        """
        return (
            request.word_timestamps and self._aligner_loaded and aligner_supports(request.language)
        )

    @staticmethod
    def _map_language(code: str | None) -> str | None:
        """The card takes language names ("English") or None to auto-detect."""
        if not code:
            return None
        names = {
            "fa": "Persian",
            "en": "English",
            "ar": "Arabic",
            "zh": "Chinese",
            "fr": "French",
            "de": "German",
            "ru": "Russian",
            "tr": "Turkish",
            "ur": "Urdu",
            "hi": "Hindi",
        }
        return names.get(code.split("-")[0].lower(), code)

    def info(self) -> dict[str, Any]:
        base = super().info()
        base["aligner"] = FORCED_ALIGNER_REPO if self._loaded else None
        base["aligner_languages"] = tuple(sorted(ALIGNER_LANGUAGES))
        return base


def _get(obj: Any, *names: str) -> Any:
    if isinstance(obj, dict):
        for name in names:
            if name in obj:
                return obj[name]
        return None
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return None


def _number(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


@register
class QwenASR06B(QwenASRBackend):
    model_id = "qwen3-asr-0.6b"


@register
class QwenASR17BPersian(QwenASRBackend):
    model_id = "qwen3-asr-1.7b-persian"
    aligner_enabled = False
