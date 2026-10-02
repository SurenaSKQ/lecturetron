"""Qwen3-ASR-1.7B backend.

Status: **skeleton**. This is the *multimodal* branch of the catalog: an ASR
that is also an instruction-following chat model. Two consequences for LECTURETRON:

* it can transcribe like any other backend, and
* it can be used as the ``multimodal`` post-processor - given the audio *and*
  the draft transcript it can fix terminology that a text-only LLM cannot hear
  (e.g. a professor saying a Persian loanword in a specific pronunciation).

A 1.7B model in bf16 is ~3.5 GB of weights before KV cache, so on the 4 GB card
this needs int8/4-bit quantisation or CPU offload.

TODO(docs) - see ``docs/research/qwen3-asr.md``:
  1. repo id and exact class (``Qwen3ASRForConditionalGeneration``?)
  2. the processor's expected input (raw audio array + sample rate, or a
     pre-computed audio embedding)
  3. the chat template / generation call for transcription mode
  4. timestamp format in the output (token strings like ``<|0.00|>``? a JSON
     blob? plain text with no timing?)
  5. whether it supports long-form input natively, or if we still chunk
  6. supported languages, and specifically Persian
"""

from __future__ import annotations

from typing import Any

from lecturetron.backends.base import (
    ASRBackend,
    BackendCapabilities,
    TranscribeRequest,
    TranscribeResult,
)
from lecturetron.backends.registry import register
from lecturetron.errors import BackendError, OutOfMemoryError
from lecturetron.logging_setup import get_logger
from lecturetron.types.model import get_spec

__all__ = ["QwenASRBackend", "is_available"]

log = get_logger(__name__)

_TARGET_SAMPLE_RATE = 16_000


def is_available() -> bool:
    try:
        return bool(get_spec("qwen3-asr-1.7b").usable)
    except KeyError:  # pragma: no cover
        return False


@register
class QwenASRBackend(ASRBackend):
    family = "qwen"
    model_id = "qwen3-asr-1.7b"
    capabilities = BackendCapabilities(
        word_timestamps=True,
        streaming=False,
        batch=True,
        temperature_ladder=True,
        task_translate=True,
        prompt=True,
        max_audio_seconds=None,
        languages=(),
        persian="unknown",
        notes="Skeleton - awaiting upstream docs. Also usable as a multimodal corrector.",
    )

    def _load(self) -> Any:
        spec = get_spec(self.model_id)
        if not spec.repo:
            msg = (
                "qwen3-asr-1.7b is not wired up yet. Fill in `repo` for "
                "'qwen3-asr-1.7b' in lecturetron/types/model.py, then implement "
                f"_load/_transcribe in {__file__} (see {spec.docs})."
            )
            raise BackendError(msg)

        try:  # pragma: no cover
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as exc:
            msg = "the qwen3-asr backend needs torch + transformers"
            raise BackendError(msg) from exc

        from lecturetron.backends.vibevoice import _torch_dtype

        cache = str(self.settings.paths.models_dir)
        quantization = _load_bitsandbytes(spec, self.model_config.quantization)
        kwargs: dict[str, Any] = {"cache_dir": cache, **spec.load_kwargs}
        if quantization is not None:
            kwargs["quantization_config"] = quantization

        processor = AutoProcessor.from_pretrained(spec.repo, cache_dir=cache)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            spec.repo,
            torch_dtype=_torch_dtype(self.device.dtype),
            **kwargs,
        )
        if self.device.is_cuda:
            model = model.to(self.device.index)
        model.eval()
        _ = torch
        return {"processor": processor, "model": model}

    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:  # pragma: no cover
        bundle = self._handle
        if bundle is None:
            msg = "qwen3-asr backend used before load()"
            raise BackendError(msg)

        import torch

        from lecturetron.backends.vibevoice import resample_for

        audio = resample_for(request.audio, request.sample_rate, _TARGET_SAMPLE_RATE)
        messages = [{"role": "user", "content": [{"type": "audio", "audio": audio}]}]
        try:
            inputs = bundle["processor"].apply_chat_template(
                messages, return_tensors="pt", add_generation_prompt=True
            )
        except Exception:
            inputs = bundle["processor"](
                audio=audio, sampling_rate=_TARGET_SAMPLE_RATE, return_tensors="pt"
            )
        if self.device.is_cuda:
            inputs = inputs.to(self.device.index)
        try:
            with torch.no_grad():
                generated = bundle["model"].generate(**inputs, max_new_tokens=2048)
        except torch.cuda.OutOfMemoryError as exc:
            raise OutOfMemoryError(str(exc)) from exc

        text = bundle["processor"].batch_decode(generated, skip_special_tokens=True)[0]
        return TranscribeResult(
            segments=[],
            language=request.language,
            meta={"raw_text": text, "needs_timestamps": True},
        )

    def info(self) -> dict[str, Any]:
        base = super().info()
        base["implemented"] = is_available()
        return base


def _load_bitsandbytes(spec: Any, quantization: str) -> Any:  # pragma: no cover - optional
    if quantization in {"none", "auto"}:
        return None
    try:
        import torch
        from transformers import BitsAndBytesConfig

        if "int8" in quantization:
            return BitsAndBytesConfig(load_in_8bit=True)
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    except Exception as exc:
        log.warning("bitsandbytes unavailable (%s); loading unquantised", exc)
        _ = spec
        return None
