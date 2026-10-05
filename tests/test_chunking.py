"""Chunk planning must produce contiguous, ordered, non-overlapping cores."""

from __future__ import annotations

import pytest

from lecturetron.audio.plan import ChunkPlanner
from lecturetron.audio.vad import SpeechRegion, VADResult, detect_speech
from lecturetron.config import ChunkingConfig
from lecturetron.errors import ChunkPlanError
from lecturetron.types import TimeSpan


def _vad(regions: list[tuple[float, float]], total: float) -> VADResult:
    return VADResult(
        regions=[SpeechRegion(a, b) for a, b in regions],
        total_duration=total,
        backend="test",
        silence_ratio=0.0,
    )


def test_single_chunk_for_short_audio() -> None:
    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=45.0)
    plan = ChunkPlanner(cfg=cfg).plan(_vad([(0.0, 8.0)], 8.0), 8.0)
    assert len(plan) == 1
    chunk = plan.chunks[0]
    assert chunk.kind.value == "only"
    assert chunk.core == TimeSpan(0.0, 8.0)


def test_long_audio_is_split_into_ordered_cores() -> None:
    cfg = ChunkingConfig(
        target_seconds=30.0, max_seconds=45.0, context_before=2.0, context_after=2.0
    )
    vad = _vad([(i * 30.0, i * 30.0 + 25.0) for i in range(12)], 360.0)
    plan = ChunkPlanner(cfg=cfg).plan(vad, 360.0)

    assert len(plan) >= 8
    for previous, current in zip(plan.chunks, plan.chunks[1:], strict=False):
        assert previous.core.end <= current.core.start + 1e-6
        assert previous.index < current.index


def test_chunks_respect_max_seconds() -> None:
    cfg = ChunkingConfig(target_seconds=20.0, max_seconds=25.0)
    vad = _vad([(0.0, 400.0)], 400.0)
    plan = ChunkPlanner(cfg=cfg).plan(vad, 400.0)
    assert all(c.core.duration <= 25.0 + 1e-6 for c in plan.chunks)
    limit = 25.0 + cfg.context_before + cfg.context_after + 1e-6
    assert all(c.audio.duration <= limit for c in plan.chunks)


def test_context_padding_overlaps_neighbours() -> None:
    cfg = ChunkingConfig(
        target_seconds=20.0, max_seconds=30.0, context_before=3.0, context_after=3.0
    )
    vad = _vad([(i * 20.0, i * 20.0 + 18.0) for i in range(6)], 120.0)
    plan = ChunkPlanner(cfg=cfg).plan(vad, 120.0)

    middle = plan.chunks[1]
    assert middle.overlap_before > 0
    assert middle.overlap_after > 0
    assert middle.audio.start < middle.core.start
    assert middle.audio.end > middle.core.end
    assert middle.overlap_before <= 3.0 + 1e-6


def test_first_and_last_chunks_have_no_outer_padding() -> None:
    cfg = ChunkingConfig(
        target_seconds=20.0, max_seconds=30.0, context_before=3.0, context_after=3.0
    )
    vad = _vad([(i * 20.0, i * 20.0 + 18.0) for i in range(6)], 120.0)
    plan = ChunkPlanner(cfg=cfg).plan(vad, 120.0)
    assert plan.chunks[0].overlap_before == 0.0
    assert plan.chunks[-1].overlap_after == 0.0


def test_first_and_last_chunk_kinds() -> None:
    cfg = ChunkingConfig(target_seconds=10.0, max_seconds=15.0)
    vad = _vad([(i * 10.0, i * 10.0 + 8.0) for i in range(5)], 50.0)
    plan = ChunkPlanner(cfg=cfg).plan(vad, 50.0)
    kinds = [c.kind.value for c in plan.chunks]
    assert kinds[0] == "first"
    assert kinds[-1] == "last"
    assert set(kinds[1:-1]) <= {"middle"}


def test_plan_fingerprint_is_deterministic() -> None:
    cfg = ChunkingConfig(target_seconds=25.0)
    vad = _vad([(i * 12.0, i * 12.0 + 10.0) for i in range(8)], 96.0)
    a = ChunkPlanner(cfg=cfg, source_digest="abc").plan(vad, 96.0)
    b = ChunkPlanner(cfg=cfg, source_digest="abc").plan(vad, 96.0)
    c = ChunkPlanner(cfg=cfg, source_digest="xyz").plan(vad, 96.0)
    assert a.fingerprint == b.fingerprint
    assert a.fingerprint != c.fingerprint
    assert [x.id for x in a.chunks] == [x.id for x in b.chunks]


def test_empty_audio_raises() -> None:
    cfg = ChunkingConfig()
    try:
        ChunkPlanner(cfg=cfg).plan(VADResult(), 0.0)
    except ChunkPlanError:
        return
    raise AssertionError("expected ChunkPlanError")


def test_no_speech_falls_back_to_uniform_grid() -> None:
    cfg = ChunkingConfig(target_seconds=15.0, max_seconds=20.0)
    plan = ChunkPlanner(cfg=cfg).plan(VADResult(total_duration=45.0, backend="energy"), 45.0)
    assert len(plan) >= 3
    assert plan.covered_seconds >= 45.0
    assert plan.chunks[-1].core.end == pytest.approx(45.0)


def test_vad_bridges_short_syllable_bursts() -> None:
    """A syllable-rate signal is speech, even though no single burst is long."""
    import numpy as np

    from lecturetron.audio.vad import detect_speech

    sample_rate = 16_000
    samples = np.zeros(sample_rate * 4, dtype="float32")
    for start in range(0, samples.size, sample_rate // 10):
        end = min(samples.size, start + sample_rate // 20)
        samples[start:end] = 0.4
    result = detect_speech(samples, sample_rate=sample_rate, total_duration=4.0)
    assert result.regions, "short bursts should be bridged into speech regions"
    assert result.silence_ratio < 1.0


def test_vad_reports_silence_for_a_silent_file(wav_factory) -> None:
    path = wav_factory(seconds=4.0, silence=True)
    result = detect_speech(path, cfg=None, total_duration=4.0)
    assert result.silence_ratio > 0.99


def test_vad_detects_speech_in_synthetic_audio(wav_factory) -> None:
    path = wav_factory(seconds=6.0, silence=False)
    result = detect_speech(path, cfg=None, total_duration=6.0)
    assert result.backend == "energy"
    assert 0 < len(result.regions) <= 6


# ---------------------------------------------------------------------------
# regressions: docs/audit-2026-10-05.md
# ---------------------------------------------------------------------------
def test_speech_ratio_is_zero_when_the_vad_found_nothing() -> None:
    """M3: the no-speech case reported 1.0 - 100% speech over a silent grid."""
    plan = ChunkPlanner(cfg=ChunkingConfig(), source_digest="d").plan(_vad([], 600.0), 600.0)
    assert plan.speech_ratio == 0.0


def test_speech_ratio_matches_detected_speech() -> None:
    plan = ChunkPlanner(cfg=ChunkingConfig(), source_digest="d").plan(
        _vad([(0.0, 50.0), (100.0, 150.0)], 600.0), 600.0
    )
    assert plan.speech_ratio == pytest.approx(100.0 / 600.0, abs=0.01)


def test_per_chunk_speech_ratio_is_populated() -> None:
    """M3: PlannedChunk.speech_ratio was hard-coded to 0.0 and never set."""
    plan = ChunkPlanner(cfg=ChunkingConfig(), source_digest="d").plan(
        _vad([(0.0, 50.0), (100.0, 150.0)], 600.0), 600.0
    )
    ratios = [c.speech_ratio for c in plan]
    assert all(0.0 < r <= 1.0 for r in ratios), ratios
    assert max(ratios) > plan.speech_ratio


def test_single_pass_plan_reports_real_coverage() -> None:
    """M3: the single-pass plan claimed speech_ratio 1.0 unconditionally."""
    planner = ChunkPlanner(
        cfg=ChunkingConfig(), source_digest="d", window_seconds=3600.0, single_pass=True
    )
    plan = planner.plan(_vad([(0.0, 50.0)], 600.0), 600.0)
    assert len(plan) == 1
    assert plan.speech_ratio == pytest.approx(50.0 / 600.0, abs=0.01)
    assert plan.chunks[0].speech_ratio == pytest.approx(50.0 / 600.0, abs=0.01)
