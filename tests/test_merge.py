"""Overlap merging: no duplicated words, no lost words, correct timestamps."""

from __future__ import annotations

from lecturetron.audio.plan import ChunkPlanner
from lecturetron.audio.vad import SpeechRegion, VADResult
from lecturetron.config import ChunkingConfig
from lecturetron.transcribe.merge import (
    compare_key,
    merge_chunk_results,
    reassign_ids,
    segments_from_words,
)
from lecturetron.types import PlannedChunk, Segment, TimeSpan, Word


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
    results = {
        "c0": [_seg(0.0, 32.0, "سلام", "دنیا", "این"), _seg(30.0, 32.0, "جمله")],
        "c1": [_seg(28.0, 32.0, "جمله"), _seg(32.0, 60.0, "ادامه", "متن")],
    }
    segments, _ = merge_chunk_results(results, plan, overlap_budget=8)
    texts = [w.word for s in segments for w in s.words]
    assert texts.count("جمله") == 1
    assert "ادامه" in texts
    assert texts[0] == "سلام"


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
