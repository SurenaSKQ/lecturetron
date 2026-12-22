"""Quantization catalog and per-backend windowing."""

from __future__ import annotations

import pytest

from lecturetron.audio.plan import ChunkPlanner
from lecturetron.audio.vad import SpeechRegion, VADResult
from lecturetron.backends.registry import (
    create_backend,
    resolve_model_id,
    resolve_variant,
)
from lecturetron.config import ChunkingConfig, Settings
from lecturetron.errors import UnsupportedModelError
from lecturetron.types import CATALOG, ChunkKind, TimeSpan, get_spec


def _vad(regions: list[tuple[float, float]], total: float) -> VADResult:
    return VADResult(
        regions=[SpeechRegion(a, b) for a, b in regions],
        total_duration=total,
        backend="test",
        silence_ratio=0.0,
    )


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------
def test_whisper_licenses_are_split_between_build_and_weights() -> None:
    """The build we ship is Systran's (MIT); the OpenAI weights are Apache-2.0."""
    for spec_id in ("whisper-large-v3", "whisper-large-v3-turbo", "whisper-small"):
        spec = get_spec(spec_id)
        assert spec.license == "mit"
        assert spec.upstream_license == "apache-2.0"


def test_every_asr_entry_is_loadable_or_explicitly_unverified() -> None:
    for spec in CATALOG:
        if spec.usable:
            assert spec.repo or spec.quantizations, spec.id
        else:
            assert spec.repo is None, f"{spec.id} has no repo but claims to be usable"


def test_vibevoice_is_long_form_at_24k_with_diarization() -> None:
    spec = get_spec("vibevoice-asr")
    assert spec.repo == "microsoft/VibeVoice-ASR-HF"
    assert spec.repo_verified is True
    assert spec.long_form is True
    assert spec.native_sample_rate == 24_000
    assert spec.diarization is True
    assert spec.hotwords is True
    assert spec.requirements.max_audio_seconds == 3600.0
    assert spec.license == "mit"


def test_qwen3_declares_persian_and_the_aligner_gap() -> None:
    spec = get_spec("qwen3-asr-1.7b")
    assert "fa" in spec.languages
    assert spec.persian == "strong"
    assert spec.long_form is True
    assert "aligner" in spec.notes.lower()


def test_qwen_aligner_language_set_excludes_persian() -> None:
    from lecturetron.backends.qwen3 import ALIGNER_LANGUAGES, aligner_supports

    assert "fa" not in ALIGNER_LANGUAGES
    assert aligner_supports("fa") is False
    assert aligner_supports("en") is True
    assert aligner_supports(None) is False


def test_vibevoice_bitnet_variant_is_verified() -> None:
    spec = get_spec("vibevoice-asr")
    bitnet = spec.variant("bitnet")
    assert bitnet.repo == "microsoft/VibeVoice-ASR-BitNet"
    assert bitnet.format == "gguf"
    assert bitnet.verified is True


def test_gguf_variant_is_much_smaller_than_the_checkpoint() -> None:
    spec = get_spec("qwen3-asr-1.7b")
    q6 = spec.variant("gguf-q6_k_xl")
    assert q6.format == "gguf"
    assert q6.approx_weights_gb < 2.0
    # the card quotes ~3.4 GB of safetensors
    assert q6.approx_weights_gb < 3.4 / 2


# ---------------------------------------------------------------------------
# id@variant resolution
# ---------------------------------------------------------------------------
def test_resolve_model_id_accepts_at_variant() -> None:
    assert resolve_model_id("qwen3-asr-1.7b@gguf-q6_k_xl") == "qwen3-asr-1.7b"


def test_resolve_model_id_rejects_unknown_variant() -> None:
    with pytest.raises(UnsupportedModelError):
        resolve_model_id("qwen3-asr-1.7b@does-not-exist")


def test_resolve_variant_auto_picks_the_smallest_native_variant() -> None:
    spec, variant = resolve_variant("vibevoice-asr", quantization="auto")
    assert variant is spec.variant("nf4")


def test_resolve_variant_auto_keeps_qwen_base_for_external_runtimes() -> None:
    spec, variant = resolve_variant("qwen3-asr-1.7b", quantization="auto")
    assert variant is None
    assert spec.repo == "Qwen/Qwen3-ASR-1.7B"


def test_resolve_variant_http_auto_picks_the_smallest_served_variant() -> None:
    spec, variant = resolve_variant(
        "qwen3-asr-1.7b", quantization="auto", runtime="http"
    )

    assert variant is spec.variant("gguf-q5_k_m")


def test_resolve_variant_none_keeps_the_base_checkpoint() -> None:
    spec, variant = resolve_variant("whisper-large-v3-turbo", quantization="none")
    assert variant is None
    assert spec.repo == "Systran/faster-whisper-turbo"


def test_unknown_quantization_is_rejected() -> None:
    with pytest.raises(UnsupportedModelError):
        resolve_variant("qwen3-asr-0.6b", quantization="int3_magic")


def test_backend_carries_the_resolved_variant(settings) -> None:
    settings.model.model_id = "qwen3-asr-1.7b"
    settings.model.quantization = "gguf-q6_k_xl"
    settings.model.runtime = "http"
    backend = create_backend(settings)
    assert backend.variant is not None
    assert backend.variant.id == "gguf-q6_k_xl"
    assert backend.info()["variant"] == "gguf-q6_k_xl"


def test_native_backend_rejects_an_explicit_external_runtime_variant(settings) -> None:
    settings.model.model_id = "qwen3-asr-1.7b"
    settings.model.quantization = "gguf-q6_k_xl"
    with pytest.raises(UnsupportedModelError, match="model.runtime='http'"):
        create_backend(settings)


# ---------------------------------------------------------------------------
# per-backend windowing
# ---------------------------------------------------------------------------
def test_window_is_capped_by_the_backend() -> None:
    """The cap is on the core, so it must leave room for context padding.

    A 30 s engine that also receives 2 s of padding on each side can only be
    sent a 26 s core. Capping the core at 30 s produced 34 s of audio and the
    backend rejected every chunk.
    """
    cfg = ChunkingConfig(
        target_seconds=30.0, max_seconds=600.0, context_before=2.0, context_after=2.0
    )
    planner = ChunkPlanner(cfg=cfg, window_seconds=30.0)
    assert planner.effective_max == 26.0


def test_padded_audio_never_exceeds_the_backend_window() -> None:
    """The invariant that matters: what we send must fit."""
    from lecturetron.audio.plan import ChunkPlanner
    from lecturetron.audio.vad import SpeechRegion, VADResult

    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=600.0)
    regions = [SpeechRegion(i * 4.0, i * 4.0 + 3.5) for i in range(40)]  # ~160 s
    vad = VADResult(regions=regions, total_duration=160.0, silence_ratio=0.1)
    plan = ChunkPlanner(cfg=cfg, window_seconds=30.0).plan(vad, 160.0)
    assert plan.chunks
    for chunk in plan.chunks:
        assert chunk.audio.duration <= 30.0 + 1e-6, (
            f"chunk {chunk.id} would send {chunk.audio.duration:.1f}s to a 30s window"
        )


def test_window_does_not_raise_the_configured_max() -> None:
    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=45.0)
    planner = ChunkPlanner(cfg=cfg, window_seconds=3600.0)
    assert planner.effective_max == 45.0


def test_long_form_backend_gets_one_chunk() -> None:
    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=45.0)
    planner = ChunkPlanner(cfg=cfg, window_seconds=3600.0, single_pass=True)
    plan = planner.plan(_vad([(i * 20.0, i * 20.0 + 18.0) for i in range(30)], 600.0), 600.0)
    assert len(plan) == 1
    chunk = plan.chunks[0]
    assert chunk.kind is ChunkKind.ONLY
    assert chunk.core == TimeSpan(0.0, 600.0)
    assert chunk.audio == chunk.core
    assert chunk.overlap_before == 0.0
    assert chunk.overlap_after == 0.0


def test_single_pass_respects_the_window_ceiling() -> None:
    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=600.0)
    planner = ChunkPlanner(cfg=cfg, window_seconds=300.0, single_pass=True)
    plan = planner.plan(_vad([(0.0, 600.0)], 600.0), 600.0)
    assert len(plan) > 1
    assert all(c.core.duration <= 300.0 + 1e-6 for c in plan.chunks)


def test_single_pass_can_be_disabled() -> None:
    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=45.0)
    planner = ChunkPlanner(cfg=cfg, window_seconds=3600.0, single_pass=True)
    plan = planner.plan(_vad([(0.0, 120.0)], 120.0), 120.0, allow_single_pass=False)
    assert len(plan) > 1


def test_single_pass_fingerprint_is_deterministic() -> None:
    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=45.0)
    a = ChunkPlanner(cfg=cfg, window_seconds=3600.0).plan(_vad([(0.0, 100.0)], 100.0), 100.0)
    b = ChunkPlanner(cfg=cfg, window_seconds=3600.0).plan(_vad([(0.0, 100.0)], 100.0), 100.0)
    assert a.fingerprint == b.fingerprint


# ---------------------------------------------------------------------------
# decode budget and hotwords
# ---------------------------------------------------------------------------
def test_decode_budget_scales_with_audio_length() -> None:
    cfg = Settings().model
    assert cfg.decode_budget(30.0) == 240
    assert cfg.decode_budget(600.0) == 4800


def test_decode_budget_has_a_floor() -> None:
    cfg = Settings().model
    assert cfg.decode_budget(0.1) == cfg.min_new_tokens


def test_hotwords_come_from_config_and_glossary(tmp_path) -> None:
    glossary = tmp_path / "terms.txt"
    glossary.write_text(
        "# comment\nهمبستگی\nCTransform2\n\nهمبستگی\n",
        encoding="utf-8",
    )
    settings = Settings()
    settings.model.hotwords = ("استاد",)
    settings.model.glossary_path = glossary

    terms = settings.model.hotword_list()
    assert "استاد" in terms
    assert "همبستگی" in terms
    assert "CTransform2" in terms
    assert terms.count("همبستگی") == 1
    assert not any(t.startswith("#") for t in terms)


def test_hotword_list_tolerates_a_missing_glossary(tmp_path) -> None:
    settings = Settings()
    settings.model.glossary_path = tmp_path / "nope.txt"
    settings.model.hotwords = ("یک",)
    assert settings.model.hotword_list() == ("یک",)


def test_prompt_includes_hotwords() -> None:
    from lecturetron.transcribe.request import prompt_for_language

    prompt = prompt_for_language("fa", hotwords=("همبستگی", "پیکربندی"))
    assert prompt is not None
    assert "همبستگی" in prompt
    assert "پیکربندی" in prompt
    assert "سخنرانی" in prompt


def test_prompt_without_hotwords_is_just_the_style_hint() -> None:
    from lecturetron.transcribe.request import prompt_for_language

    assert "سخنرانی" in (prompt_for_language("fa") or "")
    assert prompt_for_language(None) is None


# ---------------------------------------------------------------------------
# sample rate negotiation
# ---------------------------------------------------------------------------
def test_backend_reports_its_native_sample_rate(settings) -> None:
    settings.model.model_id = "vibevoice-asr"
    settings.model.quantization = "none"
    backend = create_backend(settings)
    assert backend.sample_rate == 24_000
    assert backend.window_seconds == 3600.0
    assert backend.accepts_whole_lecture is True


def test_whisper_window_is_thirty_seconds(settings) -> None:
    settings.model.model_id = "whisper-large-v3-turbo"
    settings.model.quantization = "none"
    backend = create_backend(settings)
    assert backend.sample_rate == 16_000
    assert backend.window_seconds == 30.0
    assert backend.accepts_whole_lecture is False


def test_audio_store_resamples_for_the_backend(wav_factory) -> None:
    pytest.importorskip("numpy")
    from lecturetron.audio.io import AudioStore

    path = wav_factory(seconds=2.0, sample_rate=16_000)
    store = AudioStore(path)
    native = store.slice(TimeSpan(0.0, 1.0))
    upsampled = store.slice(TimeSpan(0.0, 1.0), sample_rate=24_000)
    assert native.size == 16_000
    assert upsampled.size == 24_000
