"""Microsoft VibeVoice ASR backend.

Status: **skeleton**. The scaffolding is complete (device resolution, OOM
recovery, segment normalisation, temperature ladder) but ``_load`` /
``_transcribe`` raise with a pointer to the docs that must be filled in.

TODO(docs) - see ``docs/research/vibevoice.md``:
  1. exact HF repo id and license
  2. the transformers class (``AutoModelForCausalLM``? ``VibeVoiceForSpeechRecognition``?)
  3. expected input sample rate and channel layout (VibeVoice lineage is 24 kHz)
  4. whether it emits word/speaker timestamps or only text
  5. max audio per forward pass, and whether it supports true streaming

Until then :func:`is_available` returns ``False`` so the CLI refuses to pick it
by accident, and the rest of the catalog keeps working.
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
from lecturetron.errors import BackendError
from lecturetron.logging_setup import get_logger
from lecturetron.types.model import get_spec

__all__ = ["VibeVoiceBackend", "is_available"]

log = get_logger(__name__)

_TARGET_SAMPLE_RATE = 24_000


def is_available() -> bool:
    """Ready-to-run only once the repo id and call signature are documented."""
    try:
        return bool(get_spec("vibevoice-asr").usable)
    except KeyError:  # pragma: no cover
        return False


@register
class VibeVoiceBackend(ASRBackend):
    family = "vibevoice"
    model_id = "vibevoice-asr"
    capabilities = BackendCapabilities(
        word_timestamps=True,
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
        notes="60 min single pass; output is Who/When/What.",
    )

    def _load(self) -> Any:
        spec = get_spec(self.model_id)
        if not spec.repo:
            msg = (
                "VibeVoice ASR is not wired up yet. "
                "Fill in `repo` and `load_kwargs` for 'vibevoice-asr' in "
                "lecturetron/types/model.py, then implement _load/_transcribe "
                f"in {__file__} (see {spec.docs})."
            )
            raise BackendError(msg)

        try:  # pragma: no cover - not reachable until the spec is filled
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            msg = "the VibeVoice backend needs torch + transformers"
            raise BackendError(msg) from exc

        dtype = _torch_dtype(self.device.dtype)
        processor = AutoProcessor.from_pretrained(
            spec.repo, cache_dir=str(self.settings.paths.models_dir)
        )
        model = AutoModel.from_pretrained(
            spec.repo,
            torch_dtype=dtype,
            cache_dir=str(self.settings.paths.models_dir),
            **spec.load_kwargs,
        )
        if self.device.is_cuda:
            model = model.to(self.device.index)
        model.eval()
        _ = torch
        return {"processor": processor, "model": model, "sample_rate": _TARGET_SAMPLE_RATE}

    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:  # pragma: no cover
        bundle = self._handle
        if bundle is None:
            msg = "VibeVoice backend used before load()"
            raise BackendError(msg)

        import torch

        inputs = bundle["processor"](
            audio=resample_for(request.audio, request.sample_rate, _TARGET_SAMPLE_RATE),
            sampling_rate=_TARGET_SAMPLE_RATE,
            return_tensors="pt",
        )
        inputs = {
            k: v.to(self.device.index) if self.device.is_cuda else v for k, v in inputs.items()
        }
        with torch.no_grad():
            generated = bundle["model"].generate(**inputs, max_new_tokens=1024)
        text = bundle["processor"].batch_decode(generated, skip_special_tokens=True)[0]
        return TranscribeResult(segments=[], language="fa", meta={"raw_text": text})

    def info(self) -> dict[str, Any]:
        base = super().info()
        base["implemented"] = is_available()
        return base


def resample_for(audio: Any, src_rate: int, dst_rate: int) -> Any:
    """Resample a numpy block for a model that expects a specific rate."""
    from lecturetron.audio.io import _resample

    if src_rate == dst_rate:
        return audio
    return _resample(audio.reshape(-1, 1), src_rate, dst_rate).reshape(-1)


def _torch_dtype(name: str) -> Any:
    import torch

    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(name, torch.float32)
