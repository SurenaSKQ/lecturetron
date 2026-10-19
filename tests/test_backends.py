"""Registry, catalog, and backend lifecycle behaviour."""

from __future__ import annotations

from pathlib import Path

import pytest

from lecturetron.backends.base import (
    ASRBackend,
    BackendCapabilities,
    TranscribeRequest,
    TranscribeResult,
    normalize_segments,
)
from lecturetron.backends.registry import (
    REGISTRY,
    create_backend,
    describe_registry,
    ensure_loaded,
    resolve_model_id,
)
from lecturetron.errors import BackendError, ModelLoadError, UnsupportedModelError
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
    assert all(isinstance(s, Segment) for s in first.segments)
    backend.unload()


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
