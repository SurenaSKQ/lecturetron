"""Moondream ``parakeet-ultra`` backend.

Status: **skeleton**. NeMo Parakeet models are RNN-T / hybrid encoders loaded
through ``transformers`` (or ``nemo_toolkit`` for the originals). They are fast
and accurate on clean speech, and they carry built-in punctuation and
capitalisation - attractive for lecture audio - but Persian coverage has to be
confirmed.

TODO(docs) - see ``docs/research/parakeet.md``:
  1. repo id and whether it is a NeMo export or an HF ``transformers`` port
  2. sample rate (Parakeet lineage is typically 16 kHz) and feature extractor id
  3. language identification support: if the model is English-only, Persian
     output must come from a different backend and this one should be rejected
     for ``--language fa``
  4. whether punctuation/capitalisation is emitted by the model
  5. whether timestamps are per-token, per-word or unavailable
  6. batch size guidance for a 4 GB card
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

__all__ = ["ParakeetBackend", "is_available"]

log = get_logger(__name__)

_TARGET_SAMPLE_RATE = 16_000


def is_available() -> bool:
    try:
        return bool(get_spec("parakeet-ultra").usable)
    except KeyError:  # pragma: no cover
        return False


@register
class ParakeetBackend(ASRBackend):
    family = "parakeet"
    model_id = "parakeet-ultra"
    capabilities = BackendCapabilities(
        word_timestamps=False,
        streaming=False,
        batch=True,
        temperature_ladder=False,
        task_translate=False,
        prompt=False,
        max_audio_seconds=None,
        languages=(),
        persian="unknown",
        notes="Skeleton - awaiting upstream docs.",
    )

    def _load(self) -> Any:
        spec = get_spec(self.model_id)
        if not spec.repo:
            msg = (
                "parakeet-ultra is not wired up yet. Fill in `repo` for "
                "'parakeet-ultra' in lecturetron/types/model.py, then implement "
                f"_load/_transcribe in {__file__} (see {spec.docs})."
            )
            raise BackendError(msg)

        try:  # pragma: no cover
            import torch
            from transformers import AutoModelForCTC, AutoProcessor
        except ImportError as exc:
            msg = "the parakeet backend needs torch + transformers"
            raise BackendError(msg) from exc

        cache = str(self.settings.paths.models_dir)
        processor = AutoProcessor.from_pretrained(spec.repo, cache_dir=cache)
        model = AutoModelForCTC.from_pretrained(spec.repo, cache_dir=cache, **spec.load_kwargs)
        if self.device.is_cuda:
            model = model.to(self.device.index)
        model.eval()
        _ = torch
        return {"processor": processor, "model": model}

    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:  # pragma: no cover
        bundle = self._handle
        if bundle is None:
            msg = "parakeet backend used before load()"
            raise BackendError(msg)

        import numpy as np
        import torch

        from lecturetron.backends.vibevoice import resample_for

        audio = resample_for(request.audio, request.sample_rate, _TARGET_SAMPLE_RATE)
        features = bundle["processor"](
            np.asarray(audio, dtype="float32"),
            sampling_rate=_TARGET_SAMPLE_RATE,
            return_tensors="pt",
        )
        input_values = features.input_values
        if self.device.is_cuda:
            input_values = input_values.to(self.device.index)
        try:
            with torch.no_grad():
                logits = bundle["model"](input_values).logits
        except torch.cuda.OutOfMemoryError as exc:
            raise OutOfMemoryError(str(exc)) from exc

        ids = torch.argmax(logits, dim=-1)
        text = bundle["processor"].batch_decode(ids)[0]
        return TranscribeResult(
            segments=[], language=request.language, meta={"raw_text": text, "needs_alignment": True}
        )

    def info(self) -> dict[str, Any]:
        base = super().info()
        base["implemented"] = is_available()
        return base
