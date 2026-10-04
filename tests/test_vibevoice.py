"""VibeVoice backend: output parsing, capability gating, and the long-form path.

No 7B checkpoint is downloaded here, so the transcription call itself is
untested. Everything that can be verified without weights *is* verified: the
parsing of the documented Who/When/What shape, the fallbacks when the card's
"parsed" mode fails, capability negotiation, tokenizer-chunk arithmetic, and the
single-chunk plan a 60-minute window enables.
"""

from __future__ import annotations

import itertools

import pytest

from lecturetron.audio.plan import ChunkPlanner
from lecturetron.audio.vad import SpeechRegion, VADResult
from lecturetron.backends.vibevoice import (
    DEFAULT_TOKENIZER_CHUNK,
    HOP_LENGTH,
    TOKENIZER_CHUNK_FLOOR,
    VibeVoiceBackend,
    estimated_words,
    parse_transcription,
)
from lecturetron.config import ChunkingConfig
from lecturetron.types import CATALOG, Segment, TimeSpan, get_spec

# The exact structure printed in the model card.
CARD_OUTPUT = [
    {"Start": 0, "End": 15.43, "Speaker": 0, "Content": "Hello everyone and welcome."},
    {"Start": 15.43, "End": 21.05, "Speaker": 1, "Content": "Thanks so much for having me."},
    {"Start": 21.05, "End": 31.66, "Speaker": 0, "Content": "Okay, so let's get right into it."},
]


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------
def test_catalog_entry_matches_the_model_card() -> None:
    spec = get_spec("vibevoice-asr")
    assert spec.repo == "microsoft/VibeVoice-ASR-HF"
    assert spec.license == "mit"
    assert spec.native_sample_rate == 24_000
    assert spec.long_form is True
    assert spec.diarization is True
    assert spec.hotwords is True
    assert "fa" in spec.languages
    assert spec.requirements.max_audio_seconds == 3600.0


def test_word_timestamps_are_not_claimed() -> None:
    """The card gives utterance Start/End only. Claiming words would be a lie."""
    spec = get_spec("vibevoice-asr")
    assert spec.word_timestamps is False


def test_bitnet_variant_is_official() -> None:
    variant = get_spec("vibevoice-asr").variant("bitnet")
    assert variant.repo == "microsoft/VibeVoice-ASR-BitNet"
    assert variant.verified is True


def test_capabilities_agree_with_the_catalog(settings) -> None:
    settings.model.model_id = "vibevoice-asr"
    settings.model.quantization = "none"
    backend = VibeVoiceBackend(settings)
    caps = backend.capabilities
    assert caps.native_sample_rate == 24_000
    assert caps.max_audio_seconds == 3600.0
    assert caps.long_form is True
    assert caps.diarization is True
    assert caps.hotwords is True
    assert caps.word_timestamps is False
    assert backend.accepts_whole_lecture is True


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------
def test_parses_the_card_output_shape() -> None:
    segments = parse_transcription(CARD_OUTPUT)
    assert len(segments) == 3
    first = segments[0]
    assert first.start == pytest.approx(0.0)
    assert first.end == pytest.approx(15.43)
    assert first.text == "Hello everyone and welcome."
    assert first.speaker == "spk0"
    assert segments[1].speaker == "spk1"
    assert "no-timestamps" not in first.flags


def test_lowercase_keys_are_also_accepted() -> None:
    segments = parse_transcription([{"start": 1.0, "end": 2.0, "speaker": 2, "text": "hi"}])
    assert segments[0].text == "hi"
    assert segments[0].speaker == "spk2"


def test_falls_back_when_the_parse_returns_a_string() -> None:
    """The card says a failed parse returns the generated output as-is."""
    segments = parse_transcription("just some raw text")
    assert len(segments) == 1
    assert segments[0].text == "just some raw text"
    assert segments[0].speaker is None
    assert "no-timestamps" in segments[0].flags


def test_falls_back_on_a_list_of_strings() -> None:
    segments = parse_transcription(["one", "two"])
    assert [s.text for s in segments] == ["one", "two"]
    assert all("no-timestamps" in s.flags for s in segments)


def test_rows_missing_timing_are_flagged_not_dropped() -> None:
    segments = parse_transcription([{"Content": "no times here"}])
    assert len(segments) == 1
    assert segments[0].text == "no times here"
    assert "no-timestamps" in segments[0].flags


def test_empty_content_is_skipped() -> None:
    segments = parse_transcription(
        [{"Start": 0, "End": 1, "Content": "  "}, {"Start": 1, "End": 2, "Content": "real"}]
    )
    assert [s.text for s in segments] == ["real"]


def test_none_and_empty_inputs() -> None:
    assert parse_transcription(None) == []
    assert parse_transcription([]) == []
    assert parse_transcription("") == []


def test_speakers_are_collected_in_order() -> None:
    segments = parse_transcription(CARD_OUTPUT)
    assert [s.speaker for s in segments] == ["spk0", "spk1", "spk0"]


# ---------------------------------------------------------------------------
# tokenizer chunk arithmetic
# ---------------------------------------------------------------------------
def test_default_tokenizer_chunk_is_sixty_seconds_at_24k() -> None:
    assert DEFAULT_TOKENIZER_CHUNK == 60 * 24_000


def test_tokenizer_chunk_none_keeps_the_model_default(settings) -> None:
    settings.model.model_id = "vibevoice-asr"
    settings.model.tokenizer_chunk_size = None
    backend = VibeVoiceBackend(settings)
    assert backend._tokenizer_chunk_size() is None


def test_tokenizer_chunk_must_be_a_multiple_of_the_hop(settings) -> None:
    settings.model.model_id = "vibevoice-asr"
    settings.model.tokenizer_chunk_size = 64_001
    backend = VibeVoiceBackend(settings)
    value = backend._tokenizer_chunk_size()
    assert value is not None
    assert value % HOP_LENGTH == 0
    assert value >= TOKENIZER_CHUNK_FLOOR


def test_tokenizer_chunk_accepts_a_valid_multiple(settings) -> None:
    settings.model.model_id = "vibevoice-asr"
    settings.model.tokenizer_chunk_size = 64_000
    backend = VibeVoiceBackend(settings)
    assert backend._tokenizer_chunk_size() == 64_000


# ---------------------------------------------------------------------------
# hotwords
# ---------------------------------------------------------------------------
def test_hotwords_become_the_prompt(settings) -> None:
    from lecturetron.backends.base import TranscribeRequest

    settings.model.model_id = "vibevoice-asr"
    backend = VibeVoiceBackend(settings)
    request = TranscribeRequest(audio=_zeros(), hotwords=("VibeVoice", "مبانی", "  "))
    prompt = backend._hotword_prompt(request)
    assert prompt == "VibeVoice, مبانی"


def test_no_hotwords_means_no_prompt(settings) -> None:
    from lecturetron.backends.base import TranscribeRequest

    settings.model.model_id = "vibevoice-asr"
    backend = VibeVoiceBackend(settings)
    request = TranscribeRequest(audio=_zeros())
    assert backend._hotword_prompt(request) is None


def test_the_catalog_keeps_every_vibevoice_entry_usable() -> None:
    entries = [s for s in CATALOG if s.family == "vibevoice"]
    assert entries
    assert all(s.usable for s in entries)


# ---------------------------------------------------------------------------
# long-form planning
# ---------------------------------------------------------------------------
def _vad(total: float) -> VADResult:
    return VADResult(
        regions=[SpeechRegion(0.0, total)],
        total_duration=total,
        backend="test",
        silence_ratio=0.0,
    )


def test_a_one_hour_lecture_is_a_single_chunk() -> None:
    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=45.0)
    planner = ChunkPlanner(cfg=cfg, window_seconds=3600.0, single_pass=True)
    plan = planner.plan(_vad(3540.0), 3540.0)
    assert len(plan) == 1
    chunk = plan.chunks[0]
    assert chunk.core == TimeSpan(0.0, 3540.0)
    assert chunk.overlap_before == 0.0
    assert chunk.overlap_after == 0.0


def test_over_an_hour_falls_back_to_chunking() -> None:
    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=45.0)
    planner = ChunkPlanner(cfg=cfg, window_seconds=3600.0, single_pass=True)
    plan = planner.plan(_vad(5400.0), 5400.0)
    assert len(plan) > 1
    assert all(c.core.duration <= 45.0 + 1e-6 for c in plan.chunks)


def test_single_pass_needs_no_merge_overlap() -> None:
    """One chunk means no seam, so the merger has nothing to de-duplicate."""
    from lecturetron.transcribe.merge import merge_chunk_results

    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=45.0)
    planner = ChunkPlanner(cfg=cfg, window_seconds=3600.0, single_pass=True)
    plan = planner.plan(_vad(120.0), 120.0)
    segments = parse_transcription(CARD_OUTPUT)
    merged, report = merge_chunk_results({plan.chunks[0].id: segments}, plan)
    assert report.dropped_duplicates == 0
    assert len(merged) == 3


# ---------------------------------------------------------------------------
# subtitle estimation for engines without word timings
# ---------------------------------------------------------------------------
def test_estimated_words_are_monotonic_and_in_bounds() -> None:
    segment = Segment(
        start=10.0,
        end=14.0,
        text="این یک متن آزمایشی نسبتاً طولانی است",
    )
    words = estimated_words(segment)
    assert len(words) == 7
    assert words[0].start == pytest.approx(10.0)
    assert words[-1].end == pytest.approx(14.0, abs=1e-6)
    for a, b in itertools.pairwise(words):
        assert b.start >= a.end - 1e-9


def test_estimated_words_preserve_the_text() -> None:
    segment = Segment(start=0.0, end=6.0, text="سلام دنیای زیبا")
    assert " ".join(w.word for w in estimated_words(segment)) == segment.text


def test_estimated_words_weight_by_length() -> None:
    segment = Segment(start=0.0, end=4.0, text="a bbbbbb")
    words = estimated_words(segment)
    assert words[0].duration < words[1].duration


def test_a_single_word_gets_no_estimate() -> None:
    assert estimated_words(Segment(start=0.0, end=1.0, text="سلام")) == []


def test_cues_from_an_untimed_engine_are_marked_estimated() -> None:
    from lecturetron.config import ExportConfig
    from lecturetron.export import build_cues

    segments = [
        Segment(
            start=0.0,
            end=6.0,
            text="این یک جمله نسبتاً بلند است که باید به چند زیرنویس تقسیم شود",
        )
    ]
    cues = build_cues(segments, ExportConfig())
    assert cues
    assert all(cue.estimated for cue in cues)
    assert all(len(cue.text) <= 84 for cue in cues)


def test_cues_from_a_word_timed_engine_are_not_estimated() -> None:
    from lecturetron.config import ExportConfig
    from lecturetron.export import build_cues
    from lecturetron.types import Word

    segments = [
        Segment(
            start=0.0,
            end=2.0,
            text="one two three four five six seven eight",
            words=[
                Word(start=0.2 * i, end=0.2 * i + 0.2, word=w)
                for i, w in enumerate(
                    ["one", "two", "three", "four", "five", "six", "seven", "eight"]
                )
            ],
        )
    ]
    cues = build_cues(segments, ExportConfig())
    assert cues
    assert not any(cue.estimated for cue in cues)


def _zeros():
    import numpy

    return numpy.zeros(1024, dtype="float32")
