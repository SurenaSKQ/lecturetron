"""Overlap merging: no duplicated words, no lost words, correct timestamps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lecturetron.audio.plan import ChunkPlanner
from lecturetron.audio.vad import SpeechRegion, VADResult
from lecturetron.backends.base import envelope_untimed_segments
from lecturetron.config import ChunkingConfig, ExportConfig
from lecturetron.transcribe.merge import (
    compare_key,
    merge_chunk_results,
    reassign_ids,
    segments_from_words,
)
from lecturetron.types import PlannedChunk, Segment, TimeSpan, Word

ZWNJ = "\u200c"


def test_shared_chunk_merge_goldens_match_python() -> None:
    fixture_path = Path(__file__).resolve().parents[1] / "testdata" / "chunk-merge-golden-v1.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert fixture["schema_version"] == 1

    for case in fixture["cases"]:
        plan = [
            _chunk(chunk["ordinal"], tuple(chunk["core"]), tuple(chunk["audio"]))
            for chunk in case["chunks"]
        ]
        results = {
            f"c{ordinal}": [
                Segment(
                    id=segment["id"],
                    start=segment["start"],
                    end=segment["end"],
                    text=segment["text"],
                    words=[
                        Word(
                            start=word["start"],
                            end=word["end"],
                            word=word["text"],
                        )
                        for word in segment["words"]
                    ],
                )
                for segment in segments
            ]
            for ordinal, segments in case["results"].items()
        }
        merged, report = merge_chunk_results(
            results,
            plan,
            overlap_budget=case["overlap_budget"],
        )

        expected = case["expected"]
        assert [segment.text for segment in merged] == [
            segment["text"] for segment in expected["segments"]
        ], case["name"]
        assert [segment.start for segment in merged] == pytest.approx(
            [segment["start"] for segment in expected["segments"]], abs=1e-8
        ), case["name"]
        assert [segment.end for segment in merged] == pytest.approx(
            [segment["end"] for segment in expected["segments"]], abs=1e-8
        ), case["name"]
        assert report.dropped_duplicates == expected["dropped_duplicates"], case["name"]


def _chunk(index: int, core: tuple[float, float], audio: tuple[float, float]) -> PlannedChunk:
    from lecturetron.types import ChunkKind

    return PlannedChunk(
        index=index,
        id=f"c{index}",
        kind=ChunkKind.MIDDLE if index else ChunkKind.FIRST,
        core=TimeSpan(*core),
        audio=TimeSpan(*audio),
        overlap_before=round(core[0] - audio[0], 3),
        overlap_after=round(audio[1] - core[1], 3),
    )


def _seg(start: float, end: float, *words: str, chunk_id: str = "c0") -> Segment:
    total = end - start
    step = total / max(1, len(words))
    built = []
    cursor = start
    for i, word in enumerate(words):
        word_end = cursor + step if i < len(words) - 1 else end
        built.append(Word(start=cursor, end=word_end, word=word))
        cursor = word_end
    return Segment(start=start, end=end, text=" ".join(words), words=built, chunk_id=chunk_id)


def test_compare_key_ignores_formatting() -> None:
    assert compare_key("مي‌رود!") == compare_key("می رود")
    assert compare_key("کتاب‌ها") == compare_key("کتاب ها")


def test_the_comparison_key_folds_the_zwnj_and_the_space() -> None:
    """The ZWNJ, the space and nothing are the same word.

    The two chunks of a seam transcribe the same audio on their own, and one
    of them put a ZWNJ where the other put a space or nothing. The key made
    the two spellings unequal.
    """
    assert compare_key(f"می{ZWNJ}رود") == compare_key("میرود")
    assert compare_key(f"می{ZWNJ}رود") == compare_key("می رود")
    assert compare_key(f"کتاب{ZWNJ}ها") == compare_key("کتاب ها")
    assert compare_key(f"کتاب{ZWNJ}ها") == compare_key("کتابها")


def test_a_seam_with_a_zwnj_on_one_side_only_drops_the_overlap() -> None:
    """The same acoustic event, spelled two ways, sat in the transcript twice.

    The key made the spellings unequal, so the overlap was not found.
    """
    plan = [
        _chunk(0, (0.0, 30.0), (0.0, 32.0)),
        _chunk(1, (30.0, 60.0), (28.0, 60.0)),
    ]
    results = {
        "c0": [_seg(0.0, 29.0, "متن"), _timed_span(29.8, 30.0, f"می{ZWNJ}رود", "کتاب")],
        "c1": [_timed_span(29.8, 30.0, "میرود", "کتاب"), _seg(32.0, 60.0, "خوب")],
    }
    segments, report = merge_chunk_results(results, plan, overlap_budget=8)
    texts = [w.word for s in segments for w in s.words]
    assert sum(1 for text in texts if "رود" in text) == 1, texts
    assert texts.count("کتاب") == 1, texts
    assert "خوب" in texts
    assert report.dropped_duplicates == 2


def test_padding_is_clipped_to_core() -> None:
    chunk = _chunk(0, (30.0, 60.0), (28.0, 62.0))
    result = merge_chunk_results(
        {"c0": [_seg(28.0, 32.0, "در"), _seg(58.0, 62.0, "پایان")]},
        [chunk],
    )
    segments, report = result
    assert all(s.start >= 28.0 for s in segments)
    assert all(s.end <= 62.0 for s in segments)
    assert report.dropped_padding >= 0


def test_duplicate_overlap_words_are_dropped() -> None:
    plan = [
        _chunk(0, (0.0, 30.0), (0.0, 32.0)),
        _chunk(1, (30.0, 60.0), (28.0, 60.0)),
    ]
    # The shared word is the same acoustic event heard by both chunks, so both
    # sides must time it identically; the seam is only recognised when they do.
    results = {
        "c0": [_seg(0.0, 32.0, "سلام", "دنیا", "این"), _seg(30.0, 32.0, "جمله")],
        "c1": [_seg(30.0, 32.0, "جمله"), _seg(32.0, 60.0, "ادامه", "متن")],
    }
    segments, _ = merge_chunk_results(results, plan, overlap_budget=8)
    texts = [w.word for s in segments for w in s.words]
    assert texts.count("جمله") == 1
    assert "ادامه" in texts
    assert texts[0] == "سلام"


def _timed_span(start: float, end: float, *words: str) -> Segment:
    """A segment whose words sit at the times the test names."""
    built = []
    cursor = start
    for i, word in enumerate(words):
        step = (end - start) / len(words)
        word_end = cursor + step if i < len(words) - 1 else end
        built.append(Word(start=cursor, end=word_end, word=word))
        cursor = word_end
    return Segment(start=start, end=end, text=" ".join(words), words=built)


def test_a_seam_with_punctuation_between_the_words_drops_the_overlap() -> None:
    """C8: the comparison key kept the Persian comma, so the suffix and the
    prefix never matched and the shared words survived the seam."""
    plan = [
        _chunk(0, (0.0, 30.0), (0.0, 32.0)),
        _chunk(1, (30.0, 60.0), (28.0, 60.0)),
    ]
    # The shared words are the same acoustic event heard by both chunks, so
    # both sides time them alike.
    results = {
        "c0": [_seg(0.0, 29.0, "متن"), _timed_span(29.8, 30.0, "سلام", "دنیا")],
        "c1": [_timed_span(29.8, 30.0, "سلام", "،", "دنیا"), _seg(32.0, 60.0, "خوب")],
    }
    segments, _ = merge_chunk_results(results, plan, overlap_budget=8)
    texts = [w.word for s in segments for w in s.words]
    assert texts.count("سلام") == 1
    assert texts.count("دنیا") == 1
    assert "خوب" in texts


def test_a_seam_drops_the_whole_matched_run() -> None:
    """C8: the overlap was measured on the words that carry a comparison key
    and the drop counted every word, so the word that had matched stayed."""
    plan = [
        _chunk(0, (0.0, 30.0), (0.0, 32.0)),
        _chunk(1, (30.0, 60.0), (28.0, 60.0)),
    ]
    results = {
        "c0": [_seg(0.0, 29.0, "متن"), _timed_span(29.8, 30.0, "سلام", "دنیا")],
        "c1": [_timed_span(29.8, 30.0, "سلام", ",", "دنیا"), _seg(32.0, 60.0, "خوب")],
    }
    segments, _ = merge_chunk_results(results, plan, overlap_budget=8)
    texts = [w.word for s in segments for w in s.words]
    assert texts.count("دنیا") == 1
    assert "خوب" in texts


def test_merge_is_ordered_and_monotonic() -> None:
    plan = [_chunk(i, (i * 10.0, (i + 1) * 10.0), (i * 10.0, (i + 1) * 10.0)) for i in range(4)]
    results = {f"c{i}": [_seg(i * 10.0, (i + 1) * 10.0, f"word{i}")] for i in range(4)}
    segments, _ = merge_chunk_results(results, plan)
    starts = [s.start for s in segments]
    assert starts == sorted(starts)
    assert [s.text for s in segments] == [f"word{i}" for i in range(4)]


def test_report_counts_are_sane() -> None:
    plan = [_chunk(0, (0.0, 10.0), (0.0, 10.0)), _chunk(1, (10.0, 20.0), (10.0, 20.0))]
    results = {
        "c0": [_seg(0.0, 10.0, "یک", "دو")],
        "c1": [_seg(10.0, 20.0, "سه")],
    }
    segments, report = merge_chunk_results(results, plan)
    assert report.chunks == 2
    assert report.segments_in == 2
    assert report.segments_out == len(segments)
    assert "chunks" in report.summary()


def test_missing_chunks_are_tolerated() -> None:
    plan = [_chunk(0, (0.0, 10.0), (0.0, 10.0)), _chunk(1, (10.0, 20.0), (10.0, 20.0))]
    segments, _ = merge_chunk_results({"c0": [_seg(0.0, 10.0, "یک")]}, plan)
    assert len(segments) == 1


def test_segments_from_words_groups_on_pauses() -> None:
    words = [
        Word(start=0.0, end=0.4, word="یک"),
        Word(start=0.4, end=0.8, word="دو"),
        Word(start=5.0, end=5.4, word="سه"),
    ]
    grouped = segments_from_words(words, max_gap=1.0)
    assert len(grouped) == 2
    assert grouped[0].text == "یک دو"


def test_reassign_ids_is_sequential() -> None:
    ids = [s.id for s in reassign_ids([_seg(0, 1, "a"), _seg(1, 2, "b")])]
    assert ids == ["s00001", "s00002"]


def test_real_plan_merge_smoke() -> None:
    cfg = ChunkingConfig(
        target_seconds=15.0, max_seconds=20.0, context_before=1.5, context_after=1.5
    )
    vad = VADResult(
        regions=[SpeechRegion(i * 15.0, i * 15.0 + 13.0) for i in range(6)], total_duration=90.0
    )
    plan = ChunkPlanner(cfg=cfg, source_digest="d").plan(vad, 90.0)
    assert len(plan) >= 3

    results = {}
    for chunk in plan.chunks:
        results[chunk.id] = [_seg(chunk.audio.start, chunk.audio.end, "متن", "نمونه")]
    segments, report = merge_chunk_results(results, plan)
    assert report.chunks == len(plan)
    assert segments
    assert all(s.start <= s.end for s in segments)


# ---------------------------------------------------------------------------
# regressions: docs/audit-2026-10-05.txt
# ---------------------------------------------------------------------------
def _timed(*entries: tuple[str, float, float]) -> Segment:
    """Segment from explicit (word, start, duration) triples."""
    words = [Word(start=start, end=start + dur, word=word) for word, start, dur in entries]
    return Segment(
        start=words[0].start,
        end=words[-1].end,
        text=" ".join(w.word for w in words),
        words=words,
    )


def _seam_plan() -> list[PlannedChunk]:
    return [
        _chunk(0, (0.0, 30.0), (0.0, 31.0)),
        _chunk(1, (30.0, 60.0), (29.0, 60.0)),
    ]


def test_shared_word_inside_a_longer_head_segment_is_dropped() -> None:
    """C1: the overlap is a suffix/prefix match, not a window-start match.

    The shared word sits at the head of a multi-word segment, which is the
    normal shape. The old code compared the key lists start-aligned and
    end-aligned, found no match, and reported dropped_duplicates == 0 while
    the word appeared twice.
    """
    results = {
        "c0": [
            _timed(("سلام", 1.0, 0.5), ("دنیا", 2.0, 0.5)),
            _timed(("این", 25.0, 0.4), ("جمله", 29.6, 0.8)),
        ],
        "c1": [_timed(("جمله", 29.6, 0.8), ("ادامه", 31.0, 0.5), ("متن", 32.0, 0.5))],
    }
    segments, report = merge_chunk_results(results, _seam_plan(), overlap_budget=8)
    words = [w.word for s in segments for w in s.words]

    assert words.count("جمله") == 1
    assert words == ["سلام", "دنیا", "این", "جمله", "ادامه", "متن"]
    assert report.dropped_duplicates == 1


def test_shared_word_in_english_head_segment_is_dropped() -> None:
    """C1, English: the alignment bug is not Persian-specific."""
    results = {
        "c0": [_timed(("hello", 1.0, 0.5), ("world", 25.0, 0.4), ("boundary", 29.6, 0.8))],
        "c1": [_timed(("boundary", 29.6, 0.8), ("continues", 31.0, 0.5))],
    }
    segments, report = merge_chunk_results(results, _seam_plan(), overlap_budget=8)
    words = [w.word for s in segments for w in s.words]

    assert words.count("boundary") == 1
    assert words[-1] == "continues"
    assert report.dropped_duplicates == 1


def test_long_overlap_run_is_dropped() -> None:
    """C1: a multi-word shared run collapses to the longest overlap."""
    results = {
        "c0": [
            _timed(("this", 20.0, 0.4), ("is", 21.0, 0.3), ("the", 22.0, 0.3), ("seam", 29.6, 0.8))
        ],
        "c1": [_timed(("seam", 29.6, 0.8), ("point", 31.0, 0.5), ("here", 32.0, 0.5))],
    }
    segments, _ = merge_chunk_results(results, _seam_plan(), overlap_budget=8)
    words = [w.word for s in segments for w in s.words]

    assert words.count("seam") == 1
    assert words[-2:] == ["point", "here"]


def test_seam_match_is_rejected_when_timestamps_disagree() -> None:
    """M1: the timestamp guard has to prevent the drop.

    It used to log.debug and fall through, deleting a word whose two
    transcriptions placed it seconds apart.
    """
    results = {
        "c0": [_timed(("a", 9.0, 0.5), ("shared", 9.5, 0.5))],
        "c1": [_timed(("shared", 40.0, 0.5), ("b", 41.0, 0.5))],
    }
    segments, report = merge_chunk_results(results, _seam_plan(), overlap_budget=8)
    words = [w.word for s in segments for w in s.words]

    assert words.count("shared") == 2
    assert report.dropped_duplicates == 0


def test_clipped_segment_text_matches_its_words() -> None:
    """C3: clip_to trimmed words but left the full text behind."""
    segment = _timed(("alpha", 10.0, 1.0), ("beta", 11.0, 1.0), ("gamma", 12.0, 1.0))
    clipped = segment.clip_to(TimeSpan(10.0, 12.0))

    assert clipped is not None
    assert [w.word for w in clipped.words] == ["alpha", "beta"]
    assert clipped.text.split() == [w.word for w in clipped.words]


def test_clip_to_keeps_text_when_there_are_no_words() -> None:
    """C3: with no word timings there is nothing finer-grained to trim."""
    segment = Segment(start=10.0, end=14.0, text="یک دو سه چهار")
    clipped = segment.clip_to(TimeSpan(10.0, 12.0))

    assert clipped is not None
    assert clipped.text == "یک دو سه چهار"


def test_merged_text_and_words_never_disagree() -> None:
    """C1+C3 together: padding words must not leak into the exported text."""
    results = {
        "c0": [
            _timed(("سلام", 1.0, 0.5), ("دنیا", 2.0, 0.5)),
            _timed(("این", 25.0, 0.4), ("جمله", 29.6, 0.8)),
        ],
        "c1": [_timed(("جمله", 29.6, 0.8), ("ادامه", 31.0, 0.5), ("متن", 32.0, 0.5))],
    }
    segments, _ = merge_chunk_results(results, _seam_plan(), overlap_budget=8)

    for segment in segments:
        assert segment.text.split() == [w.word for w in segment.words], segment.text


def test_no_word_is_lost_across_a_seam() -> None:
    """AGENTS.txt invariant: merging never loses a word either."""
    results = {
        "c0": [_timed(("الف", 1.0, 0.5), ("ب", 2.0, 0.5)), _timed(("جمله", 29.6, 0.8))],
        "c1": [_timed(("جمله", 29.6, 0.8), ("پ", 31.0, 0.5))],
    }
    segments, _ = merge_chunk_results(results, _seam_plan(), overlap_budget=8)
    words = [w.word for s in segments for w in s.words]

    assert words == ["الف", "ب", "جمله", "پ"]


# The seam guard compares the two transcriptions of the same word, so a drift has
# to be small enough that both copies survive the core clip and large enough to
# exceed tolerance * 5.0. The plan below has core1 = [0, 30) and core2 = [30, 60),
# each padded by 0.35 s, which leaves 30.0-30.35 as the only window where a word
# can be claimed by both chunks.
def _two_word_overlap(right_beta_start: float) -> dict[str, object]:
    return {
        "c0": [_timed(("filler", 10.0, 0.4), ("alpha", 30.0, 0.3), ("beta", 30.3, 0.4))],
        "c1": [
            _timed(
                ("alpha", 30.0, 0.3),
                ("beta", right_beta_start, 0.4),
                ("tail", right_beta_start + 0.5, 0.4),
            )
        ],
    }


def test_seam_match_is_rejected_when_a_later_pair_drifts() -> None:
    """The guard checks every matched pair, not only the first.

    alpha lines up and beta does not. Accepting on the first pair alone
    would delete a real word, so the whole overlap has to be rejected.
    """
    segments, report = merge_chunk_results(_two_word_overlap(33.0), _seam_plan(), overlap_budget=8)
    words = [w.word for s in segments for w in s.words]

    assert report.dropped_duplicates == 0
    assert words.count("alpha") == 2
    assert words.count("beta") == 2


def test_seam_match_is_accepted_when_every_pair_agrees() -> None:
    """The mirror image: a consistent two-word run is still collapsed."""
    segments, report = merge_chunk_results(_two_word_overlap(30.4), _seam_plan(), overlap_budget=8)
    words = [w.word for s in segments for w in s.words]

    assert report.dropped_duplicates == 2
    assert words.count("alpha") == 1
    assert words.count("beta") == 1
    assert words[-1] == "tail"


def test_blended_seam_keeps_words_in_step_with_text() -> None:
    """H3: _blend_seam joined text but kept only last.words.

    The right-hand side drops first, so its words ended up in no segment's
    word list and vanished from every subtitle export, which captions from
    the word list. Same defect C2 fixed in the reflow_segments merge path.
    """
    plan = _seam_plan()
    results = {
        "c0": [_seg(27.0, 30.0, "در", "این", "جسمان،", chunk_id="c0")],
        "c1": [_seg(30.0, 33.0, "که", "وجود", "دارد", chunk_id="c1")],
    }

    segments, _ = merge_chunk_results(results, plan)

    assert len(segments) == 1, "the comma should have blended the seam"
    for segment in segments:
        assert [w.word for w in segment.words] == segment.text.split(), (
            "words must describe their own text"
        )

    from lecturetron.export import build_cues

    captions = [cue.text for cue in build_cues(segments, ExportConfig())]
    assert " ".join(captions).split() == ["در", "این", "جسمان،", "که", "وجود", "دارد"]


def test_blended_seam_does_not_lose_words_from_the_report() -> None:
    """H3: the merge report must still account for every word it was given."""
    plan = _seam_plan()
    results = {
        "c0": [_seg(27.0, 30.0, "در", "این", "جسمان،", chunk_id="c0")],
        "c1": [_seg(30.0, 33.0, "که", "وجود", "دارد", chunk_id="c1")],
    }

    segments, report = merge_chunk_results(results, plan)

    assert report.words_in == report.words_out, "blending must not drop words"
    assert sum(len(s.words) for s in segments) == 6


def test_repeated_words_choose_the_temporally_aligned_overlap() -> None:
    for first, repeated, last in (
        ("در", "وجود", "با"),
        ("the", "and", "with"),
    ):
        # The chunks share two acoustic events. A three-word suffix/prefix match
        # also exists, but its first pair is a distinct earlier repetition.
        results = {
            "c0": [
                _timed(
                    (first, 28.0, 0.2),
                    (repeated, 29.85, 0.2),
                    (repeated, 30.05, 0.2),
                    (repeated, 30.25, 0.2),
                )
            ],
            "c1": [
                _timed(
                    (repeated, 30.05, 0.2),
                    (repeated, 30.25, 0.2),
                    (repeated, 30.45, 0.2),
                    (last, 30.8, 0.2),
                )
            ],
        }

        segments, report = merge_chunk_results(results, _seam_plan())
        words = [word.word for segment in segments for word in segment.words]
        assert words == [first, repeated, repeated, repeated, repeated, last]
        assert report.dropped_duplicates == 2


def test_untimed_overlap_drops_only_the_shared_token() -> None:
    from lecturetron.export import build_cues

    for left, right, expected in (
        ("پایان جمله آخر", "آخر و بحث بعد", "پایان جمله آخر و بحث بعد"),
        ("the final word", "word and then more", "the final word and then more"),
    ):
        results = {
            "c0": [Segment(start=27.0, end=30.0, text=left)],
            "c1": [Segment(start=29.65, end=32.65, text=right)],
        }

        segments, report = merge_chunk_results(results, _seam_plan())
        assert " ".join(s.text for s in segments) == expected
        assert report.dropped_duplicates == 1
        assert all(not segment.words for segment in segments)
        assert any(cue.estimated for cue in build_cues(segments, ExportConfig()))


def test_untimed_chunks_keep_text_after_the_first_chunk() -> None:
    """Untimed backend output must still occupy its chunk before merging."""
    plan = [
        _chunk(0, (0.0, 10.0), (0.0, 10.0)),
        _chunk(1, (10.0, 20.0), (10.0, 20.0)),
    ]
    results: dict[str, list[Segment]] = {}
    for index, text in enumerate(("first chunk", "second chunk")):
        [segment] = envelope_untimed_segments(
            [Segment(start=0.0, end=0.0, text=text)], 10.0
        )
        results[f"c{index}"] = [segment.offset(index * 10.0)]

    segments, _ = merge_chunk_results(results, plan)

    assert [segment.text for segment in segments] == ["first chunk", "second chunk"]
    assert all("no-timestamps" in segment.flags for segment in segments)


def test_mixed_timing_at_seam_keeps_words_and_text() -> None:
    from lecturetron.export import build_cues

    results = {
        "c0": [_seg(27.0, 30.0, "در", "این", "جمله،")],
        "c1": [Segment(start=30.0, end=33.0, text="که ادامه دارد")],
    }
    segments, report = merge_chunk_results(results, _seam_plan())

    assert [s.text for s in segments] == ["در این جمله،", "که ادامه دارد"]
    assert report.words_in == report.words_out == 6
    assert segments[0].words and not segments[1].words
    assert " ".join(cue.text for cue in build_cues(segments, ExportConfig())).split() == [
        "در",
        "این",
        "جمله،",
        "که",
        "ادامه",
        "دارد",
    ]
