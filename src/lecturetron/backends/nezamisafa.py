"""Nezamisafa Whisper Persian finetune.

A Whisper-architecture finetune, so the whole WhisperBackend machinery applies
(CTranslate2 conversion, int8 quantisation, word timestamps, temperature
ladder). The differences are:

- language is pinned to Persian and task is locked to transcribe,
- initial_prompt defaults to a Persian lecture-style prompt, which steers the
  decoder towards formal academic Persian instead of transliterated speech,
- post-processing runs harder (see the persian profile).

TODO(docs): set the exact repo id in lecturetron.types.model
(nezamisafa-whisper-fa-v4) and confirm whether the author ships a CTranslate2
build or whether scripts/convert_model.py must produce one.
"""

from __future__ import annotations

from typing import Any

from lecturetron.backends.base import BackendCapabilities, TranscribeRequest, TranscribeResult
from lecturetron.backends.registry import register
from lecturetron.backends.whisper import WhisperBackend
from lecturetron.logging_setup import get_logger

__all__ = ["PERSIAN_PROMPT", "NezamisafaPersianBackend"]

log = get_logger(__name__)

PERSIAN_PROMPT = (
    "این یک متن پیاده‌نویسی از یک سخنرانی دانشگاهی به زبان فارسی است. "
    "متن باید روان، رسمی و با نیم‌فاصله‌های درست فارسی نوشته شود."
)


class NezamisafaPersianBackend(WhisperBackend):
    family = "nezamisafa"
    capabilities = BackendCapabilities(
        word_timestamps=True,
        batch=True,
        temperature_ladder=True,
        task_translate=False,
        prompt=True,
        # The engine takes the glossary, the same way the Whisper backend
        # does. The capability said otherwise, and the hotwords never
        # reached the decoder.
        hotwords=True,
        max_audio_seconds=30.0,
        languages=("fa",),
        persian="native",
        notes="Persian-only finetune.",
    )

    def _extra_transcribe_kwargs(self) -> dict[str, Any]:
        return {"without_timestamps": False}

    def _extra_load_kwargs(self, spec: Any) -> dict[str, Any]:
        # finetunes are often published as a full precision HF checkpoint that
        # has to be converted first; see docs/research/nezamisafa.txt
        return dict(spec.load_kwargs)

    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
        pinned = TranscribeRequest(
            audio=request.audio,
            sample_rate=request.sample_rate,
            language="fa",
            task="transcribe",
            prompt=request.prompt or PERSIAN_PROMPT,
            # The glossary is the largest accuracy lever a Persian lecture
            # has, and the request dropped it. The capabilities of this
            # backend also said the engine takes no hotwords, so the
            # glossary never reached the decoder.
            hotwords=request.hotwords,
            previous_text=None,
            word_timestamps=request.word_timestamps,
            beam_size=request.beam_size,
            temperature=request.temperature,
            fallback_temperatures=request.fallback_temperatures,
            max_new_tokens=request.max_new_tokens,
            tokenizer_chunk_size=request.tokenizer_chunk_size,
            extra=request.extra,
        )
        result = super()._transcribe(pinned)
        result.meta["persian_finetune"] = True
        return result


@register
class NezamisafaV4(NezamisafaPersianBackend):
    model_id = "nezamisafa-whisper-fa-v4"
