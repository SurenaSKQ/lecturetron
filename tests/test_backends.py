"""Registry, catalog, and backend lifecycle behaviour."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest

from lecturetron.backends.base import (
    ASRBackend,
    BackendCapabilities,
    TranscribeRequest,
    TranscribeResult,
    envelope_untimed_segments,
    normalize_segments,
)
from lecturetron.backends.registry import (
    REGISTRY,
    create_backend,
    describe_registry,
    ensure_loaded,
    resolve_model_id,
)
from lecturetron.errors import BackendError, ModelLoadError, OutOfMemoryError, UnsupportedModelError
from lecturetron.types import CATALOG, Segment, Word


def test_registry_populates_on_import() -> None:
    ensure_loaded()
    assert "echo" in REGISTRY
    assert "whisper-large-v3-turbo" in REGISTRY
    assert "nezamisafa-whisper-fa-v4" in REGISTRY


def test_every_catalog_entry_has_a_backend() -> None:
    ensure_loaded()
    asr_specs = [spec for spec in CATALOG if spec.kind != "llm"]
    missing = [spec.id for spec in asr_specs if spec.id not in REGISTRY]
    assert missing == [], f"catalog entries without a backend class: {missing}"


def test_default_model_is_turbo_for_small_vram() -> None:
    assert resolve_model_id() == "whisper-large-v3-turbo"


def test_resolve_by_backend_family() -> None:
    assert resolve_model_id(None, backend="whisper") in {
        "whisper-large-v3",
        "whisper-large-v3-turbo",
        "whisper-small",
    }


def test_resolve_unknown_model_raises() -> None:
    with pytest.raises(UnsupportedModelError):
        resolve_model_id("does-not-exist")


def test_describe_registry_has_expected_columns() -> None:
    rows = describe_registry()
    assert rows
    for row in rows:
        assert {"id", "repo", "implemented", "persian", "stack"} <= set(row)


def test_unimplemented_backend_refuses_to_build(settings) -> None:
    """A catalog entry with no checkpoint id must fail without touching weights.

    nezamisafa is the only remaining entry with repo=None. We refuse rather than
    guess, and the error must name the research doc that answers it.
    """
    settings.model.backend = "nezamisafa"
    settings.model.model_id = "nezamisafa-whisper-fa-v4"
    with pytest.raises((BackendError, ModelLoadError)) as exc:
        create_backend(settings).load()
    message = str(exc.value)
    assert "no checkpoint id" in message
    assert "docs/research/nezamisafa.txt" in message
    # The configuration error outranks a missing dependency, so the message
    # does not send the user to install a package first.
    assert "faster-whisper" not in message


def test_vibevoice_backend_constructs_without_loading(settings) -> None:
    """Constructing the backend must not touch the network.

    VibeVoice is a 7B model; a test that instantiates and loads it would start a
    multi-gigabyte download. Construction and capability negotiation are safe.
    """
    settings.model.model_id = "vibevoice-asr"
    settings.model.quantization = "none"
    backend = create_backend(settings)
    assert backend.model_id == "vibevoice-asr"
    assert backend.is_loaded is False
    assert backend.capabilities.native_sample_rate == 24_000
    assert backend.window_seconds == 3600.0


def test_echo_backend_transcribes_deterministically(settings, fake_segments) -> None:
    pytest.importorskip("numpy")
    numpy = pytest.importorskip("numpy")
    backend = create_backend(settings, model_id="echo")
    backend.load()
    audio = numpy.zeros(16_000, dtype="float32")
    request = TranscribeRequest(audio=audio, sample_rate=16_000, language="fa")
    first = backend.transcribe(request)
    second = backend.transcribe(request)
    assert first.segments == second.segments
    assert first.language == "fa"
    assert first.model_id == "echo"
    assert first.meta["attempts"] == 1
    assert all(isinstance(s, Segment) for s in first.segments)
    backend.unload()


def test_untimed_segments_receive_the_request_envelope() -> None:
    segment = Segment(start=0.0, end=0.0, text="text")

    [enveloped] = envelope_untimed_segments([segment], 4.25)

    assert (enveloped.start, enveloped.end) == (0.0, 4.25)
    assert enveloped.flags == ["no-timestamps"]


def test_backend_boundary_envelopes_untimed_output(settings) -> None:
    numpy = pytest.importorskip("numpy")

    class UntimedBackend(ASRBackend):
        model_id = "echo"

        def _load(self) -> object:
            return object()

        def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
            return TranscribeResult(
                segments=[Segment(start=0.0, end=0.0, text="text")],
                duration=request.duration,
            )

    backend = UntimedBackend(settings)
    result = backend.transcribe(
        TranscribeRequest(audio=numpy.zeros(4_000, dtype="float32"), sample_rate=1_000)
    )

    assert [(segment.start, segment.end) for segment in result.segments] == [(0.0, 4.0)]
    assert result.segments[0].flags == ["no-timestamps"]


def test_backend_reports_successful_retry_count(settings) -> None:
    numpy = pytest.importorskip("numpy")

    class RetryBackend(ASRBackend):
        model_id = "echo"

        def __init__(self, settings) -> None:
            super().__init__(settings)
            self.calls = 0

        def _load(self) -> object:
            return object()

        def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary failure")
            return TranscribeResult(
                segments=[Segment(start=0.0, end=request.duration, text="recovered")],
                duration=request.duration,
            )

    settings.model.retries = 1
    settings.model.retry_backoff_s = 0.0
    backend = RetryBackend(settings)
    result = backend.transcribe(
        TranscribeRequest(audio=numpy.zeros(4_000, dtype="float32"), sample_rate=1_000)
    )

    assert backend.calls == 2
    assert result.meta["attempts"] == 2


def test_backend_capabilities_declared() -> None:
    ensure_loaded()
    caps = REGISTRY["whisper-large-v3-turbo"].capabilities
    assert isinstance(caps, BackendCapabilities)
    assert caps.word_timestamps is True
    assert caps.max_audio_seconds == 30.0


def test_request_window_limit_is_enforced(settings) -> None:
    pytest.importorskip("numpy")
    numpy = pytest.importorskip("numpy")
    backend = create_backend(settings, model_id="whisper-large-v3-turbo")
    too_long = TranscribeRequest(
        audio=numpy.zeros(16_000 * 60, dtype="float32"), sample_rate=16_000
    )
    with pytest.raises(BackendError):
        backend.validate_request(too_long)

    fine = TranscribeRequest(audio=numpy.zeros(16_000 * 20, dtype="float32"), sample_rate=16_000)
    backend.validate_request(fine)


@pytest.mark.parametrize(
    ("option", "value"),
    [("max_vram_gb", 2.0), ("offload_folder", Path("unused-offload"))],
)
def test_whisper_rejects_unsupported_memory_settings_early(settings, option, value) -> None:
    """Neither option is supported by CTranslate2; do not retry every chunk."""
    settings.model.model_id = "whisper-small"
    settings.model.device = "cpu"
    setattr(settings.model, option, value)
    with pytest.raises(ModelLoadError, match=option) as exc:
        create_backend(settings).load()
    assert "int8" in str(exc.value)


def test_normalize_segments_drops_empties_and_clamps() -> None:
    out = normalize_segments(
        [
            Segment(start=0.0, end=2.0, text="  متن  "),
            Segment(start=1.0, end=1.0, text="   "),
            Segment(start=3.0, end=2.0, text="دوم"),
        ],
        model_id="m",
        language="fa",
    )
    assert [s.text for s in out] == ["متن", "دوم"]
    assert out[0].start == 0.0
    assert out[1].end == out[1].start
    assert out[0].model == "m"
    assert all(s.language == "fa" for s in out)


def test_scaled_request_reduces_beam_size() -> None:
    request = TranscribeRequest(
        audio=_zeros(), sample_rate=16_000, beam_size=5, previous_text="قبلی"
    )
    scaled = request.scaled(0.5)
    assert scaled.beam_size == 2
    assert scaled.previous_text is None
    assert request.previous_text == "قبلی"


def test_scaled_request_reduces_the_window() -> None:
    """H2: the retry shrank nothing but the beam, and the log said the window
    got smaller."""
    request = TranscribeRequest(
        audio=_zeros(), sample_rate=16_000, beam_size=5, tokenizer_chunk_size=1_440_000
    )
    scaled = request.scaled(0.5)
    assert scaled.tokenizer_chunk_size == 720_000
    assert request.tokenizer_chunk_size == 1_440_000


def test_scaled_request_keeps_the_audio() -> None:
    """H2: the window shrinks, and the audio does not, or the retry would
    transcribe less than the chunk holds."""
    request = TranscribeRequest(audio=_zeros(), sample_rate=16_000, tokenizer_chunk_size=1_000_000)
    assert request.scaled(0.5).audio is request.audio


def test_the_first_retry_lowers_the_beam_size() -> None:
    """H1: the first retry read the gain at index zero, which is 1.0, so it
    repeated the original request."""
    from lecturetron.config import Settings

    class _Oom(ASRBackend):
        family = "oom"
        model_id = "oom"

        def _load(self) -> object:
            return {}

        def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
            if request.beam_size >= 3:
                raise OutOfMemoryError("out of memory")
            return TranscribeResult(segments=[])

    backend = _Oom(Settings())
    backend.load()
    result = backend.transcribe(TranscribeRequest(audio=_zeros(), sample_rate=16_000, beam_size=5))
    assert result.segments == []


def test_the_oom_recovery_releases_the_weights_first() -> None:
    """H3: the base free did nothing, so the old weights were still held when
    the replacement allocated."""
    from lecturetron.config import Settings

    class _Order(ASRBackend):
        family = "order"
        model_id = "order"
        seen: ClassVar[list[object]] = []

        def _load(self) -> object:
            type(self).seen.append(self._handle)
            return {}

        def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
            return TranscribeResult(segments=[])

    backend = _Order(Settings())
    backend.load()
    _Order.seen.clear()

    backend._recover_from_oom()

    # The old handle was gone before the replacement loaded.
    assert _Order.seen == [None]
    assert backend.is_loaded is True


def test_the_configured_dtype_reaches_the_device() -> None:
    """H4: the dtype of the configuration was never read."""
    from lecturetron.config import Settings

    class _Plain(ASRBackend):
        family = "plain"
        model_id = "plain"

        def _load(self) -> object:
            return {}

        def _transcribe(self, request: TranscribeRequest) -> TranscribeResult:
            return TranscribeResult(segments=[])

    cfg = Settings()
    cfg.model.device = "cpu"
    cfg.model.dtype = "bfloat16"
    backend = _Plain(cfg)
    assert backend.device.dtype == "bfloat16"


def test_the_retry_shrinks_the_window_and_never_raises_it() -> None:
    """H2: the retry lowered the window, and the floor raised it again.

    A window of 32000 became 64000 on the retry, and the engine took a
    bigger window than the run asked for.
    """
    from lecturetron.backends.base import MIN_TOKENIZER_CHUNK, TranscribeRequest

    request = TranscribeRequest(
        audio=__import__("numpy").zeros(16000, dtype="float32"),
        sample_rate=16000,
        beam_size=4,
        tokenizer_chunk_size=MIN_TOKENIZER_CHUNK * 2,
    )
    smaller = request.scaled(0.5)
    assert smaller.tokenizer_chunk_size == MIN_TOKENIZER_CHUNK

    import dataclasses

    low = dataclasses.replace(request, tokenizer_chunk_size=32000)
    assert low.scaled(0.5).tokenizer_chunk_size == 32000


def test_the_qwen3_dtype_follows_the_variant_bits() -> None:
    """M17: the variant carried the number of bits and the rule read it.

    The rule ran before the assignment, so a quantised variant loaded in
    bfloat16 on a card that could not afford it.
    """
    from lecturetron.backends.qwen3 import QwenASRBackend
    from lecturetron.types.core import DeviceSpec

    backend = QwenASRBackend.__new__(QwenASRBackend)
    backend._variant_bits = 4.5
    backend._variant_max_new_tokens = None
    backend.device = DeviceSpec(kind="cuda", name="test", index=0, dtype="auto")
    assert backend._dtype_name() == "float16"
    backend._variant_bits = None
    assert backend._dtype_name() == "bfloat16"


def test_the_qwen3_aligner_asks_for_the_timestamps_of_a_supported_language() -> None:
    """M16: the aligner covers a set of language codes.

    The card takes a language name, and the name reached the check that
    holds the codes, so no language matched and the timestamps were lost.
    """
    import numpy as np

    from lecturetron.backends.base import TranscribeRequest
    from lecturetron.backends.qwen3 import QwenASRBackend

    backend = QwenASRBackend.__new__(QwenASRBackend)
    backend._aligner_loaded = True

    english = TranscribeRequest(
        audio=np.zeros(16000, dtype="float32"),
        sample_rate=16000,
        language="en",
        word_timestamps=True,
    )
    assert backend._wants_timestamps(english)

    persian = TranscribeRequest(
        audio=np.zeros(16000, dtype="float32"),
        sample_rate=16000,
        language="fa",
        word_timestamps=True,
    )
    assert not backend._wants_timestamps(persian)


def test_the_default_model_is_not_a_stub_or_a_transport(monkeypatch) -> None:
    """L6: the echo stub and the http transport sort ahead of the models.

    A registration that failed made a run produce pseudo-words or reach
    for a server that is not there.
    """
    import lecturetron.backends.registry as registry

    monkeypatch.delitem(registry.REGISTRY, "whisper-large-v3-turbo", raising=False)
    assert registry.default_model_id() not in {"echo", "http-asr"}


def test_transcribe_result_from_words() -> None:
    result = TranscribeResult.from_words(
        [Word(start=0.0, end=0.5, word="یک"), Word(start=0.5, end=1.0, word="دو")],
        language="fa",
    )
    assert len(result.segments) == 1
    assert result.language == "fa"


def test_backend_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        ASRBackend()  # type: ignore[abstract]


def _zeros():
    import numpy

    return numpy.zeros(100, dtype="float32")
