"""Whisper backends via faster-whisper (CTranslate2).

Covers upstream large-v3, large-v3-turbo and small. The Nezamisafa Persian
finetune reuses this class (see lecturetron.backends.nezamisafa).

VRAM notes for the 4 GB target
------------------------------
large-v3 fp16 is ~4.5 GB of weights alone, so on a 4 GB card the only
practical mode is int8 with beam_size=1 and a short chunk window.
large-v3-turbo in int8_float16 fits with room to spare and is the default.

TODO(docs): confirm the CTranslate2 conversion path for any custom repo and
whether faster-whisper accepts a local directory of model.bin.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import exp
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
from lecturetron.device import ensure_cuda_runtime_on_path
from lecturetron.errors import BackendError, OutOfMemoryError
from lecturetron.logging_setup import get_logger
from lecturetron.types import Segment, Word, get_spec

__all__ = ["WhisperBackend", "convert_to_ctranslate2"]

log = get_logger(__name__)

_QUANTIZATIONS = {
    "none": "none",
    "auto": "auto",
    "int8": "int8",
    "int8_float16": "int8_float16",
    "int8_float32": "int8_float32",
    "float16": "float16",
    "float32": "float32",
}


def convert_to_ctranslate2(
    repo: str,
    out_dir: str | Path,
    *,
    quantization: str = "int8",
    compute_type: str = "int8_float16",
    copy_files: Sequence[str] = ("preprocessor_config.json",),
    revision: str | None = None,
    force: bool = False,
) -> Path:
    """Convert a Hugging Face Whisper checkpoint into CTranslate2 format.

    This is the step a Whisper finetune needs. faster-whisper loads CTranslate2
    builds, which are identified by a model.bin; a plain transformers checkpoint
    ships model.safetensors and will not load. Verified on faster-whisper 1.2.1:
    WhisperModel("owner/model") is treated as a repository id verbatim, and only
    model.bin is read for weights.

    Conversion is CPU-only and needs transformers, not a GPU.
    """
    target = Path(out_dir).expanduser()
    if (target / "model.bin").is_file() and not force:
        log.info("already converted: %s", target)
        return target

    try:
        from ctranslate2.converters import TransformersConverter
    except ImportError as exc:
        msg = "conversion needs `pip install ctranslate2 transformers`"
        raise BackendError(msg) from exc

    try:
        import torch  # noqa: F401
    except ImportError as exc:
        # TransformersConverter loads the checkpoint through transformers, which
        # requires torch. CPU-only torch is enough; the conversion itself is
        # CPU-only and takes a couple of minutes for a 1.5 B model.
        msg = (
            "converting a Whisper checkpoint needs torch, because the converter "
            "loads it through transformers first. Install the CPU build:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
            "or `pip install 'lecturetron[ctranslate2]'`."
        )
        raise BackendError(msg) from exc

    # Deliberately not mkdir-ing: TransformersConverter refuses a directory that
    # already exists, so creating it here would fail its own check.
    if target.is_dir() and any(target.iterdir()) and not force:
        msg = f"output directory {target} is not empty; use --force to overwrite"
        raise BackendError(msg)

    log.info(
        "converting %s -> %s (quantization=%s, compute_type=%s)",
        repo,
        target,
        quantization,
        compute_type,
    )
    converter = TransformersConverter(repo, copy_files=list(copy_files), revision=revision)
    converter.convert(output_dir=str(target), quantization=quantization, force=force)
    if not (target / "model.bin").is_file():
        msg = f"conversion produced no model.bin in {target}"
        raise BackendError(msg)
    log.info("converted: %s", target)
    return target


class WhisperBackend(ASRBackend):
    """CTranslate2 Whisper inference."""

    family = "whisper"
    capabilities = BackendCapabilities(
        word_timestamps=True,
        hotwords=True,
        batch=True,
        temperature_ladder=True,
        task_translate=True,
        prompt=True,
        max_audio_seconds=30.0,
        native_sample_rate=16_000,
        languages=("multilingual", "fa", "en"),
        persian="strong",
        notes="faster-whisper / CTranslate2. hotwords= is native in 1.2.1+.",
    )

    def _load(self) -> Any:
        if self.model_config.offload_folder is not None:
            msg = (
                "CTranslate2 Whisper cannot offload weights to model.offload_folder; "
                "use int8 quantization or a CPU device instead"
            )
            raise BackendError(msg)
        if self.model_config.max_vram_gb is not None:
            msg = (
                "CTranslate2 Whisper cannot enforce model.max_vram_gb; "
                "use int8 quantization and shorter chunks to reduce VRAM use"
            )
            raise BackendError(msg)
        # The catalog check comes before the import. A missing checkpoint id is
        # a configuration error, and a configuration error outranks a missing
        # dependency: the user has to install a package before the message can
        # make sense.
        spec = get_spec(self.model_id)
        repo = self._target_repo()
        if not repo:
            msg = (
                f"{self.model_id} has no checkpoint id configured. "
                f"Set `repo` in lecturetron/types/model.py (see {spec.docs}). "
                "A Whisper finetune must be a CTranslate2 build: convert it with "
                "`lecturetron convert <repo> <dir>`."
            )
            raise BackendError(msg)

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            msg = "the Whisper backend needs `pip install 'lecturetron[faster-whisper]'`"
            raise BackendError(msg) from exc

        ensure_cuda_runtime_on_path()

        # faster-whisper loads a local directory as-is when it holds model.bin.
        if Path(repo).is_dir():
            log.info("whisper: loading converted model from %s", repo)

        compute_type = self._compute_type()

        kwargs: dict[str, Any] = {
            "device": self.device.kind,
            "compute_type": compute_type,
            "download_root": str(self.settings.paths.models_dir),
            "cpu_threads": 0,
            "num_workers": max(1, self.settings.chunking.parallel_chunks),
        }
        if self.device.is_cuda:
            # verified against faster-whisper 1.2.1: device_index belongs to the
            # constructor. transcribe() has no cuda_device_index and passing one
            # raises TypeError at inference time, not at load time.
            kwargs["device_index"] = self.device.index
        kwargs.update(self._extra_load_kwargs(spec))

        log.info(
            "whisper: repo=%s compute_type=%s device=%s",
            repo,
            compute_type,
            self.device.kind,
        )
        try:
            model = WhisperModel(repo, **kwargs)
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise OutOfMemoryError(str(exc)) from exc
            raise

        try:
            model.detect_language()
        except Exception:  # pragma: no cover - single-language builds
            log.debug("language auto-detection unavailable for %s", repo)
        return model

    def _compute_type(self) -> str:
        """CTranslate2 compute type derived from model.quantization.

        Two vocabularies meet here. Catalog variant ids (gguf-q6_k_xl) are
        irrelevant to Whisper; CTranslate2 compute types (int8_float16) are
        exactly what it wants. Only names CTranslate2 supports pass through.
        Everything else falls back to a device-appropriate default rather than
        raising at inference time, and the catalog's none needs that fallback
        as well: it means no quantisation, while a compute type still decides
        how the weights run.
        """
        requested = (self.model_config.quantization or "auto").strip()
        supported = self._supported_compute_types()

        if requested in supported:
            return requested

        default = "int8_float16" if self.device.is_cuda else "int8"
        if requested not in {"auto", "none", "default", ""}:
            log.warning(
                "%s: quantization %r is not a CTranslate2 compute type (%s); using %s",
                self.model_id,
                requested,
                ", ".join(sorted(supported)),
                default,
            )
        return default

    def _supported_compute_types(self) -> set[str]:
        """What this CTranslate2 build can run."""
        try:
            import ctranslate2

            device = "cuda" if self.device.is_cuda else "cpu"
            return set(ctranslate2.get_supported_compute_types(device))
        except Exception:
            return {
                "int8",
                "int8_float16",
                "int8_float32",
                "float16",
                "float32",
                "bfloat16",
                "int8_bfloat16",
            }

    def _target_repo(self) -> str:
        """Variant repo if one was selected, else the catalog repo."""
        variant = self.variant
        if variant is not None:
            return variant.repo
        return self.spec.repo or ""

    def _extra_load_kwargs(self, spec: Any) -> dict[str, Any]:
        return dict(spec.load_kwargs)

    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
        self.validate_request(request)
        model = self._handle
        if model is None:  # pragma: no cover - guarded by load()
            msg = "backend used before load()"
            raise BackendError(msg)

        import numpy as np

        audio = np.ascontiguousarray(np.asarray(request.audio, dtype="float32").reshape(-1))

        kwargs: dict[str, Any] = {
            "language": request.language or None,
            "task": request.task,
            "beam_size": request.beam_size,
            "temperature": request.temperature,
            "word_timestamps": request.word_timestamps and self.capabilities.word_timestamps,
            "vad_filter": self.model_config.vad_filter,
            "condition_on_previous_text": self.model_config.condition_on_previous_text,
        }
        if request.prompt:
            # initial_prompt is the style hint; hotwords is the term list. Both
            # exist in faster-whisper 1.2.1 and they do different jobs.
            kwargs["initial_prompt"] = request.prompt
        if request.hotwords and self.capabilities.hotwords:
            kwargs["hotwords"] = ", ".join(request.hotwords)
        try:
            segments_iter, info = model.transcribe(
                audio,
                **kwargs,
                **self._extra_transcribe_kwargs(),
            )
            segments = [self._to_segment(raw, language=info.language) for raw in segments_iter]
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise OutOfMemoryError(str(exc)) from exc
            raise

        return TranscribeResult(
            segments=normalize_segments(segments, model_id=self.model_id, language=info.language),
            language=getattr(info, "language", None),
            duration=getattr(info, "duration", request.duration),
            meta={"compute_type": self._compute_type(), "library": "faster-whisper"},
        )

    def _extra_transcribe_kwargs(self) -> dict[str, Any]:
        return {}

    def _to_segment(self, raw: Any, *, language: str | None = None) -> Segment:
        avg_logprob = _opt_float(getattr(raw, "avg_logprob", None))
        return Segment(
            start=float(getattr(raw, "start", 0.0) or 0.0),
            end=float(getattr(raw, "end", 0.0) or 0.0),
            text=(getattr(raw, "text", "") or "").strip(),
            words=self._to_words(raw),
            language=language,
            # avg_logprob is a log probability and goes negative; exp() turns
            # it into a 0..1 per-token probability proxy. Storing the raw value in
            # confidence used to trip the pydantic bound.
            confidence=_logprob_to_prob(avg_logprob),
            avg_logprob=avg_logprob,
            no_speech_prob=_opt_float(getattr(raw, "no_speech_prob", None)),
        )

    @staticmethod
    def _to_words(raw: Any) -> list[Word]:
        words: list[Word] = []
        for word in getattr(raw, "words", None) or []:
            text = (getattr(word, "word", "") or "").strip()
            if not text:
                continue
            words.append(
                Word(
                    start=float(getattr(word, "start", 0.0) or 0.0),
                    end=float(getattr(word, "end", 0.0) or 0.0),
                    word=text,
                    probability=_prob(_opt_float(getattr(word, "probability", None))),
                )
            )
        return words

    def _free(self) -> None:
        self._handle = None

    def _active_compute_type(self) -> str:
        """What CTranslate2 loaded."""
        return str(getattr(self._handle, "model_type", "unknown"))

    def info(self) -> dict[str, Any]:
        base = super().info()
        base["compute_type"] = self._active_compute_type()
        return base


def _opt_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _prob(value: float | None) -> float | None:
    """Clamp an already-probabilistic float into [0, 1].

    Word.probability from faster-whisper is a real probability, but backends do
    hand back values just outside the range.
    """
    if value is None:
        return None
    return min(1.0, max(0.0, value))


def _logprob_to_prob(value: float | None) -> float | None:
    """Turn a log probability into a bounded probability.

    Whisper reports avg_logprob, which is a natural log and therefore negative.
    Storing it straight into Segment.confidence (bounded to [0, 1]) used to
    raise a pydantic ValidationError on every single segment.
    """
    if value is None:
        return None
    return min(1.0, max(0.0, exp(value)))


@register
class WhisperLargeV3(WhisperBackend):
    model_id = "whisper-large-v3"


@register
class WhisperTurbo(WhisperBackend):
    model_id = "whisper-large-v3-turbo"

    def _extra_transcribe_kwargs(self) -> dict[str, Any]:
        # turbo is distilled, so beam 1 costs little accuracy
        if self.model_config.beam_size <= 1:
            return {"best_of": self.model_config.best_of}
        return {}


@register
class WhisperSmall(WhisperBackend):
    model_id = "whisper-small"
