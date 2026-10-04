"""Whisper backends via ``faster-whisper`` (CTranslate2).

Covers upstream ``large-v3``, ``large-v3-turbo`` and ``small``. The Nezamisafa
Persian finetune reuses this class (see :mod:`lecturetron.backends.nezamisafa`).

VRAM notes for the 4 GB target
------------------------------
``large-v3`` fp16 is ~4.5 GB of weights alone, so on a 4 GB card the only
practical mode is ``int8`` with ``beam_size=1`` and a short chunk window.
``large-v3-turbo`` in ``int8_float16`` fits comfortably and is the default.

TODO(docs): confirm the CTranslate2 conversion path for any custom repo and
whether ``faster-whisper`` accepts a local directory of ``model.bin``.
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
from lecturetron.types import Segment, Word, get_spec

__all__ = ["WhisperBackend"]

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


class WhisperBackend(ASRBackend):
    """CTranslate2 Whisper inference."""

    family = "whisper"
    capabilities = BackendCapabilities(
        word_timestamps=True,
        batch=True,
        temperature_ladder=True,
        task_translate=True,
        prompt=True,
        max_audio_seconds=30.0,
        languages=("multilingual", "fa", "en"),
        persian="strong",
    )

    def _load(self) -> Any:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            msg = "the Whisper backend needs `pip install 'lecturetron[faster-whisper]'`"
            raise BackendError(msg) from exc

        spec = get_spec(self.model_id)
        repo = spec.repo or ""
        if not repo:
            msg = (
                f"{self.model_id} has no checkpoint id configured. "
                f"Set `repo` in lecturetron/types/model.py (see {spec.docs})."
            )
            raise BackendError(msg)

        compute_type = self._compute_type()

        kwargs: dict[str, Any] = {
            "device": self.device.kind,
            "compute_type": compute_type,
            "download_root": str(self.settings.paths.models_dir),
            "cpu_threads": 0,
            "num_workers": max(1, self.settings.chunking.parallel_chunks),
        }
        if self.device.is_cuda:
            kwargs["device_index"] = self.device.index
        if self.model_config.offload_folder:
            kwargs["offload_directory"] = str(self.model_config.offload_folder)
            kwargs["offload_speed_ratio"] = 1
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
        """CTranslate2 compute type from ``model.quantization``.

        Two vocabularies meet here: catalog variant ids (``gguf-q6_k_xl``,
        irrelevant to Whisper) and CTranslate2 compute types (``int8_float16``,
        exactly what Whisper needs). A known compute type wins; anything else
        falls back to a device-appropriate default, so setting a GGUF variant on
        a Whisper model degrades quietly instead of crashing.
        """
        requested = (self.model_config.quantization or "auto").strip()
        if requested in _QUANTIZATIONS:
            chosen = _QUANTIZATIONS[requested]
            if chosen != "auto":
                return chosen
        elif requested not in {"auto", "none", "default", ""}:
            log.warning(
                "%s: quantization %r is not a CTranslate2 compute type; using the device default",
                self.model_id,
                requested,
            )
        return "int8_float16" if self.device.is_cuda else "int8"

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
            kwargs["initial_prompt"] = request.prompt
        if self.device.is_cuda:
            # keeps the KV cache small enough for 4 GB cards
            kwargs["cuda_device_index"] = self.device.index
        if self.model_config.max_vram_gb:
            kwargs["max_vram"] = self.model_config.max_vram_gb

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
                    probability=_opt_float(getattr(word, "probability", None)),
                )
            )

        return Segment(
            start=float(getattr(raw, "start", 0.0) or 0.0),
            end=float(getattr(raw, "end", 0.0) or 0.0),
            text=(getattr(raw, "text", "") or "").strip(),
            words=words,
            language=language,
            confidence=_opt_float(getattr(raw, "avg_logprob", None)),
            avg_logprob=_opt_float(getattr(raw, "avg_logprob", None)),
            no_speech_prob=_opt_float(getattr(raw, "no_speech_prob", None)),
        )

    def _free(self) -> None:
        self._handle = None

    def _active_compute_type(self) -> str:
        """What CTranslate2 actually loaded."""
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


@register
class WhisperLargeV3(WhisperBackend):
    model_id = "whisper-large-v3"


@register
class WhisperTurbo(WhisperBackend):
    model_id = "whisper-large-v3-turbo"

    def _extra_transcribe_kwargs(self) -> dict[str, Any]:
        # turbo is distilled: beam 1 keeps it fast without hurting accuracy much
        if self.model_config.beam_size <= 1:
            return {"best_of": self.model_config.best_of}
        return {}


@register
class WhisperSmall(WhisperBackend):
    model_id = "whisper-small"
