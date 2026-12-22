"""OmniASR catalogue, routing and output-contract tests."""

from __future__ import annotations

import sys
import types

from lecturetron.backends.omniasr import (
    OMNIASR_MODEL_IDS,
    OmniASRBackend,
    _decode,
    _move_inputs,
    parse_transcription,
)
from lecturetron.backends.registry import REGISTRY, create_backend, ensure_loaded
from lecturetron.types.model import get_spec


def test_every_official_v2_checkpoint_has_a_catalog_entry_and_backend() -> None:
    ensure_loaded()
    assert len(OMNIASR_MODEL_IDS) == 8
    for model_id in OMNIASR_MODEL_IDS:
        spec = get_spec(model_id)
        assert spec.repo == f"hf-audio/{model_id}"
        assert spec.native_sample_rate == 16_000
        assert spec.family == "omniasr"
        assert model_id in REGISTRY


def test_omniasr_backend_is_lazy_and_resolves_the_checkpoint(settings) -> None:
    settings.model.model_id = "omniasr-llm-7b-v2"
    settings.model.quantization = "none"
    backend = create_backend(settings)
    assert isinstance(backend, OmniASRBackend)
    assert backend.is_loaded is False
    assert backend.sample_rate == 16_000
    assert backend._target_repo() == "hf-audio/omniasr-llm-7b-v2"


def test_ctc_and_llm_family_members_share_the_backend_contract(settings) -> None:
    for model_id in ("omniasr-ctc-300m-v2", "omniasr-llm-300m-v2"):
        settings.model.model_id = model_id
        settings.model.quantization = "none"
        backend = create_backend(settings)
        assert isinstance(backend, OmniASRBackend)
        assert backend.capabilities.word_timestamps is False
        assert backend.capabilities.persian == "strong"


def test_decoded_text_is_marked_untimed() -> None:
    segments = parse_transcription(
        ["  سلام دنیا  ", "", {"text": "hello"}], model_id="omniasr-llm-7b-v2"
    )
    assert [segment.text for segment in segments] == ["سلام دنیا", "hello"]
    assert all(segment.flags == ["no-timestamps"] for segment in segments)
    assert all(segment.start == 0.0 and segment.end == 0.0 for segment in segments)


def test_processor_batches_move_with_model_dtype() -> None:
    class Batch:
        def __init__(self) -> None:
            self.calls = []

        def to(self, device, **kwargs):
            self.calls.append((device, kwargs))
            return self

    batch = Batch()
    model = types.SimpleNamespace(device="cuda:0", dtype="bfloat16")
    assert _move_inputs(batch, model) is batch
    assert batch.calls == [("cuda:0", {"dtype": "bfloat16"})]


def test_decode_prefers_batch_decode_and_handles_a_single_string() -> None:
    class Processor:
        def batch_decode(self, token_ids, *, skip_special_tokens):
            assert token_ids == [1, 2]
            assert skip_special_tokens is True
            return "سلام"

    assert _decode(Processor(), [1, 2]) == ["سلام"]


def test_ctc_path_uses_generate_and_the_documented_processor_kwargs(monkeypatch) -> None:
    calls = {}

    class Torch:
        class _NoGrad:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        @staticmethod
        def no_grad():
            return Torch._NoGrad()

    class Processor:
        def __call__(self, **kwargs):
            calls["processor"] = kwargs
            return {"input_features": [1]}

        def batch_decode(self, token_ids, *, skip_special_tokens):
            calls["decode"] = (token_ids, skip_special_tokens)
            return ["hello"]

    class Model:
        device = "cpu"
        dtype = "float32"

        def generate(self, **kwargs):
            calls["generate"] = kwargs
            return [7]

    monkeypatch.setitem(sys.modules, "torch", Torch)
    backend = OmniASRBackend.__new__(OmniASRBackend)
    request = types.SimpleNamespace(audio="wave", sample_rate=16_000)
    result = backend._transcribe_ctc(Processor(), Model(), request)
    assert result == ["hello"]
    assert calls["processor"] == {
        "audio": "wave",
        "sampling_rate": 16_000,
        "return_tensors": "pt",
    }
    assert calls["generate"] == {"input_features": [1]}
