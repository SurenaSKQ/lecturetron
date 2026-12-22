"""OmniASR backends for the CTC and LLM checkpoints.

The model family is loaded through Transformers.  Imports stay inside the
loader so the doctor command and model catalogue work without torch or
transformers installed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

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
from lecturetron.types import Segment

__all__ = [
    "OMNIASR_MODEL_IDS",
    "OmniASRBackend",
    "is_available",
    "parse_transcription",
]

log = get_logger(__name__)

OMNIASR_MODEL_IDS = (
    "omniasr-ctc-300m-v2",
    "omniasr-ctc-1b-v2",
    "omniasr-ctc-3b-v2",
    "omniasr-ctc-7b-v2",
    "omniasr-llm-300m-v2",
    "omniasr-llm-1b-v2",
    "omniasr-llm-3b-v2",
    "omniasr-llm-7b-v2",
)


def is_available() -> bool:
    """Return whether the catalog contains every OmniASR checkpoint."""
    try:
        from lecturetron.types.model import get_spec

        return all(get_spec(model_id).usable for model_id in OMNIASR_MODEL_IDS)
    except KeyError:
        return False


def parse_transcription(texts: Any, *, model_id: str) -> list[Segment]:
    """Map decoded OmniASR text onto the timestamp-free segment contract."""
    if texts is None:
        return []
    if isinstance(texts, str):
        texts = [texts]
    if isinstance(texts, dict):
        texts = [texts]

    out: list[Segment] = []
    for index, value in enumerate(texts):
        if isinstance(value, dict):
            value = value.get("text", value.get("transcription", ""))
        text = str(value or "").strip()
        if not text:
            continue
        out.append(
            Segment(
                id=f"omni{index:05d}",
                start=0.0,
                end=0.0,
                text=text,
                model=model_id,
                flags=["no-timestamps"],
            )
        )
    return out


class OmniASRBackend(ASRBackend):
    """Shared loader for all official OmniASR CTC and LLM checkpoints."""

    family = "omniasr"
    model_id = "omniasr-llm-7b-v2"
    capabilities = BackendCapabilities(
        word_timestamps=False,
        diarization=False,
        hotwords=False,
        streaming=False,
        batch=True,
        temperature_ladder=False,
        task_translate=False,
        prompt=False,
        long_form=False,
        max_audio_seconds=1200.0,
        native_sample_rate=16_000,
        languages=("multilingual", "fa"),
        persian="strong",
        notes=(
            "Multilingual 16 kHz ASR; current Transformers integration returns "
            "text without timings."
        ),
    )

    @property
    def _is_llm(self) -> bool:
        return "-llm-" in self.model_id

    def _load(self) -> Any:
        try:
            import torch
            from transformers import AutoProcessor
        except ImportError as exc:
            raise BackendError(
                "the OmniASR backend needs the OmniASR extra; install lecturetron[omniasr]"
            ) from exc

        try:
            if self._is_llm:
                from transformers import AutoModelForMultimodalLM

                model_cls: Any = AutoModelForMultimodalLM
            else:
                from transformers import AutoModelForCTC

                model_cls = AutoModelForCTC
        except ImportError as exc:
            kind = "LLM" if self._is_llm else "CTC"
            raise BackendError(
                f"the installed transformers version does not provide OmniASR {kind} support"
            ) from exc

        repo = self._target_repo()
        ensure_cuda_runtime_on_path()
        dtype = self._torch_dtype(torch)
        cache = str(self.settings.paths.models_dir)
        load_kwargs: dict[str, Any] = {
            "cache_dir": cache,
            "dtype": dtype,
            "low_cpu_mem_usage": True,
        }
        if self.device.is_cuda:
            load_kwargs["device_map"] = f"cuda:{self.device.index}"

        log.info("omniasr: repo=%s dtype=%s device=%s", repo, dtype, self.device.kind)
        try:
            processor = AutoProcessor.from_pretrained(repo, cache_dir=cache)
            model = model_cls.from_pretrained(repo, **load_kwargs)
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise OutOfMemoryError(str(exc)) from exc
            raise
        model.eval()
        return {"processor": processor, "model": model, "repo": repo}

    def _target_repo(self) -> str:
        if self.variant is not None:
            return self.variant.repo
        repo = self.spec.repo
        if not repo:
            raise BackendError(f"{self.model_id} has no repo configured")
        return repo

    def _torch_dtype(self, torch: Any) -> Any:
        if self.device.kind == "cpu":
            return torch.float32
        if self.device.dtype == "float32":
            return torch.float32
        if self.device.dtype == "float16":
            return torch.float16
        return torch.bfloat16

    def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
        bundle = self._handle
        if bundle is None:  # pragma: no cover - guarded by load()
            raise BackendError("backend used before load()")

        processor = bundle["processor"]
        model = bundle["model"]
        try:
            if self._is_llm:
                texts = self._transcribe_llm(processor, model, request)
            else:
                texts = self._transcribe_ctc(processor, model, request)
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise OutOfMemoryError(str(exc)) from exc
            raise

        segments = parse_transcription(texts, model_id=self.model_id)
        return TranscribeResult(
            segments=normalize_segments(
                segments, model_id=self.model_id, language=request.language
            ),
            language=request.language,
            duration=request.duration,
            meta={"runtime": "transformers", "repo": bundle["repo"], "timestamps": "none"},
        )

    def _transcribe_ctc(self, processor: Any, model: Any, request: TranscribeRequest) -> list[str]:
        import torch

        inputs = processor(
            audio=request.audio,
            sampling_rate=request.sample_rate,
            return_tensors="pt",
        )
        inputs = _move_inputs(inputs, model)
        with torch.no_grad():
            generated_ids = model.generate(**inputs)
        return _decode(processor, generated_ids)

    def _transcribe_llm(self, processor: Any, model: Any, request: TranscribeRequest) -> list[str]:
        import torch

        kwargs: dict[str, Any] = {
            "audio": request.audio,
            "sampling_rate": request.sample_rate,
            "return_tensors": "pt",
        }
        if request.language:
            kwargs["language"] = request.language
        try:
            inputs = processor.apply_transcription_request(**kwargs)
        except TypeError:
            kwargs.pop("language", None)
            inputs = processor.apply_transcription_request(**kwargs)
        inputs = _move_inputs(inputs, model)
        generate_kwargs: dict[str, Any] = {}
        if request.max_new_tokens:
            generate_kwargs["max_new_tokens"] = request.max_new_tokens
        with torch.no_grad():
            output_ids = model.generate(**inputs, **generate_kwargs)
        input_ids = inputs.get("input_ids") if isinstance(inputs, Mapping) else None
        if input_ids is not None and getattr(output_ids, "ndim", 1) == 2:
            output_ids = output_ids[:, input_ids.shape[1] :]
        return _decode(processor, output_ids)


def _decode(processor: Any, token_ids: Any) -> list[str]:
    """Decode one or more generated sequences through the processor API."""
    if hasattr(processor, "batch_decode"):
        decoded = processor.batch_decode(token_ids, skip_special_tokens=True)
        return [decoded] if isinstance(decoded, str) else list(decoded)
    if getattr(token_ids, "ndim", 1) > 1:
        token_ids = token_ids[0]
    return [str(processor.decode(token_ids, skip_special_tokens=True))]


def _move_inputs(inputs: Any, model: Any) -> Any:
    """Move a processor batch to the model device without importing torch."""
    target = getattr(model, "device", None)
    if target is None:
        return inputs
    if hasattr(inputs, "to"):
        dtype = getattr(model, "dtype", None)
        if dtype is not None:
            try:
                return inputs.to(target, dtype=dtype)
            except TypeError:
                pass
        return inputs.to(target)
    if isinstance(inputs, Mapping):
        return {
            key: value.to(target) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
    return inputs


def _make_backend(model_id: str) -> type[OmniASRBackend]:
    name = f"{model_id.replace('-', '_').title()}Backend"
    backend = type(name, (OmniASRBackend,), {"model_id": model_id})
    return cast(type[OmniASRBackend], register(backend))


for _model_id in OMNIASR_MODEL_IDS:
    _make_backend(_model_id)
