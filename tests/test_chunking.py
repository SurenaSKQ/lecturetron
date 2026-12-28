"""Chunk planning must produce contiguous, ordered, non-overlapping cores."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lecturetron.audio.plan import ChunkPlanner
from lecturetron.audio.vad import SpeechRegion, VADResult, detect_speech, energy_profile
from lecturetron.config import ChunkingConfig, VADConfig
from lecturetron.errors import AudioError, ChunkPlanError
from lecturetron.types import TimeSpan


def _vad(regions: list[tuple[float, float]], total: float) -> VADResult:
    return VADResult(
        regions=[SpeechRegion(a, b) for a, b in regions],
        total_duration=total,
        backend="test",
        silence_ratio=0.0,
    )


def test_shared_python_chunk_plan_goldens_match_python() -> None:
    fixture_path = Path(__file__).resolve().parents[1] / "testdata" / "chunk-plan-golden-v1.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert fixture["schema_version"] == 1

    for case in fixture["cases"]:
        values = case["config"]
        cfg = ChunkingConfig(
            target_seconds=values["target_seconds"],
            min_seconds=values["min_seconds"],
            max_seconds=values["max_seconds"],
            context_before=values["context_before_seconds"],
            context_after=values["context_after_seconds"],
            max_gap_seconds=values["max_gap_seconds"],
            align_to_silence=values["align_to_silence"],
            keep_silence_chunks=values["keep_silence_chunks"],
            vad={"speech_pad_ms": values["vad_speech_pad_ms"]},
        )
        duration = case["duration_seconds"]
        plan = ChunkPlanner(cfg=cfg, window_seconds=case["window_seconds"], single_pass=False).plan(
            _vad([tuple(region) for region in case["regions"]], duration), duration
        )

        assert len(plan.chunks) == len(case["expected"]), case["name"]
        for chunk, expected in zip(plan.chunks, case["expected"], strict=True):
            actual = [
                chunk.core.start,
                chunk.core.end,
                chunk.audio.start,
                chunk.audio.end,
            ]
            assert actual == pytest.approx(expected, abs=1e-8), case["name"]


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


def test_a_short_core_is_folded_into_its_neighbour() -> None:
    """min_seconds is a lower bound for a core, not a setting that does nothing.

    A two second speech region produced a two second chunk, which costs a
    full decode for two seconds of text.
    """
    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=45.0, min_seconds=8.0)
    vad = _vad([(0.0, 2.0), (10.0, 40.0)], 40.0)
    plan = ChunkPlanner(cfg=cfg).plan(vad, 40.0)
    assert len(plan) == 1
    assert plan.chunks[0].core.duration >= 8.0


def test_the_lower_bound_never_passes_the_window() -> None:
    """A merge that would pass the window is refused."""
    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=45.0, min_seconds=20.0)
    vad = _vad([(0.0, 2.0), (50.0, 90.0)], 90.0)
    plan = ChunkPlanner(cfg=cfg).plan(vad, 90.0)
    assert len(plan) == 2
    assert all(c.core.duration <= 45.0 + 1e-6 for c in plan.chunks)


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


def test_execution_and_merging_knobs_do_not_invalidate_the_plan() -> None:
    vad = _vad([], 120.0)
    cfg = ChunkingConfig()
    baseline = ChunkPlanner(cfg=cfg, window_seconds=30.0).plan(vad, 120.0)
    adjusted = cfg.model_copy(deep=True)
    adjusted.parallel_chunks = 4
    adjusted.overlap_dedup_tokens = 8
    same_audio = ChunkPlanner(cfg=adjusted, window_seconds=30.0).plan(vad, 120.0)

    assert baseline.fingerprint == same_audio.fingerprint
    assert [c.id for c in baseline] == [c.id for c in same_audio]

    adjusted.target_seconds = 20.0
    replanned = ChunkPlanner(cfg=adjusted, window_seconds=30.0).plan(vad, 120.0)
    assert replanned.fingerprint != baseline.fingerprint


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


def test_the_silence_chunks_do_not_overlap_the_speech() -> None:
    """L10: the silence chunk started at zero.

    The flush that closed the speech core cleared the end, so the silence
    began where the recording began, and the cores overlapped.
    """
    from lecturetron.audio.plan import ChunkPlanner
    from lecturetron.audio.vad import SpeechRegion, VADResult

    cfg = ChunkingConfig(target_seconds=30.0, max_seconds=30.0, keep_silence_chunks=True)
    regions = [SpeechRegion(0.0, 10.0), SpeechRegion(40.0, 55.0), SpeechRegion(80.0, 95.0)]
    plan = ChunkPlanner(cfg=cfg).plan(
        VADResult(regions=regions, total_duration=95.0, backend="energy"), 95.0
    )

    cores = [(chunk.core.start, chunk.core.end) for chunk in plan]
    for index in range(1, len(cores)):
        assert cores[index][0] >= cores[index - 1][1], cores
    assert (10.0, 40.0) in cores, cores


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


def test_vad_reads_a_file_in_blocks_rather_than_whole(wav_factory, monkeypatch) -> None:
    """M10: loading a three-hour file whole cost 1.4 GB.

    The VAD only needs the frames, so the file is read a block at a time and
    the result matches the in-memory path.
    """
    import lecturetron.audio.io as io_mod
    from lecturetron.audio.vad import detect_speech

    seconds = 150.0
    path = wav_factory(seconds=seconds, silence=False)
    samples = io_mod.load_audio(path, sample_rate=16_000, mono=True)
    expected = detect_speech(samples, sample_rate=16_000, total_duration=seconds)

    calls: list[float | None] = []
    original = io_mod.load_audio

    def spy(*args: object, **kwargs: object):
        calls.append(kwargs.get("duration"))
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(io_mod, "load_audio", spy)
    result = detect_speech(path, cfg=None, total_duration=seconds)

    assert result.backend == "energy"
    assert [r.start for r in result.regions] == [r.start for r in expected.regions]
    assert [r.end for r in result.regions] == [r.end for r in expected.regions]
    # Every read was a slice, and no slice covered the whole file.
    assert calls, "the VAD read nothing"
    assert all(call is not None for call in calls)
    assert max(call for call in calls if call is not None) < seconds


# ---------------------------------------------------------------------------
# regressions: docs/audit-2026-10-05.txt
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
    """M3: PlannedChunk.speech_ratio was hard-coded to 0.0, so the planner never set it."""
    plan = ChunkPlanner(cfg=ChunkingConfig(), source_digest="d").plan(
        _vad([(0.0, 50.0), (100.0, 150.0)], 600.0), 600.0
    )
    ratios = [c.speech_ratio for c in plan]
    assert all(0.0 < r <= 1.0 for r in ratios), ratios
    assert max(ratios) > plan.speech_ratio


def test_single_pass_plan_reports_real_coverage() -> None:
    """M3: the single-pass plan returned speech_ratio 1.0 whatever the VAD found."""
    planner = ChunkPlanner(
        cfg=ChunkingConfig(), source_digest="d", window_seconds=3600.0, single_pass=True
    )
    plan = planner.plan(_vad([(0.0, 50.0)], 600.0), 600.0)
    assert len(plan) == 1
    assert plan.speech_ratio == pytest.approx(50.0 / 600.0, abs=0.01)
    assert plan.chunks[0].speech_ratio == pytest.approx(50.0 / 600.0, abs=0.01)


def test_silent_fallback_has_disjoint_bounded_cores() -> None:
    """Padding the uniform grid must not split full-length cores or overlap them."""
    planner = ChunkPlanner(cfg=ChunkingConfig(), window_seconds=30.0)
    plan = planner.plan(_vad([], 600.0), 600.0)

    assert len(plan) == 24
    assert plan.covered_seconds == pytest.approx(600.0)
    assert all(chunk.core.duration <= planner.effective_max for chunk in plan)
    assert all(chunk.audio.duration <= planner.backend_window + 1e-6 for chunk in plan)
    for left, right in zip(plan.chunks, plan.chunks[1:], strict=False):
        assert left.core.end == pytest.approx(right.core.start)
        assert left.audio.end > right.audio.start


def test_speech_padding_never_exceeds_backend_window() -> None:
    """A full core cannot grow into silence beyond the model's audio limit."""
    planner = ChunkPlanner(cfg=ChunkingConfig(), window_seconds=30.0)
    plan = planner.plan(_vad([(2.0, 28.0), (32.0, 58.0)], 60.0), 60.0)

    assert len(plan) == 2
    assert all(chunk.core.duration <= planner.effective_max for chunk in plan)
    assert all(chunk.audio.duration <= planner.backend_window for chunk in plan)


def test_speech_padding_uses_gaps_without_overlapping_cores() -> None:
    cfg = ChunkingConfig(target_seconds=12.0, max_seconds=30.0)
    plan = ChunkPlanner(cfg=cfg, single_pass=False).plan(
        _vad([(0.0, 12.0), (14.0, 26.0)], 26.0), 26.0
    )

    left, right = plan.chunks
    assert left.core.end == pytest.approx(12.2)
    assert right.core.start == pytest.approx(13.8)
    assert left.core.end < right.core.start
    assert left.audio.end > right.audio.start


def test_silero_backend_decodes_16k_audio_and_uses_vad_options(monkeypatch) -> None:
    """faster-whisper accepts samples and VadOptions, not a path or model kwarg."""
    import numpy as np

    faster_vad = pytest.importorskip("faster_whisper.vad")
    import lecturetron.audio.io as audio_io
    import lecturetron.audio.vad as audio_vad

    class AlwaysSpeech:
        def __call__(self, samples: np.ndarray) -> np.ndarray:
            return np.ones(samples.size // 512, dtype="float32")

    decoded: list[int] = []

    def load_audio(path: str, *, sample_rate: int, mono: bool) -> np.ndarray:
        assert path == "unused.wav" and mono
        decoded.append(sample_rate)
        return np.ones(32_000, dtype="float32")

    monkeypatch.setattr(faster_vad, "get_vad_model", lambda: AlwaysSpeech())
    monkeypatch.setattr(audio_io, "load_audio", load_audio)
    monkeypatch.setattr(audio_vad, "_SILERO_API", None)
    monkeypatch.setattr(audio_vad, "_SILERO_FAILED", False)
    result = detect_speech(
        "unused.wav",
        sample_rate=48_000,
        cfg=VADConfig(backend="silero", min_speech_ms=250),
        total_duration=2.0,
    )

    assert decoded == [16_000]
    assert result.backend == "silero"
    assert result.regions == [SpeechRegion(0.0, 2.0)]


@pytest.mark.parametrize("length", [0, 1, 100, 479, 480])
def test_energy_vad_handles_subframe_audio(length: int) -> None:
    import numpy as np

    samples = np.zeros(length, dtype="float32")
    profile, frame = energy_profile(samples, sample_rate=16_000)
    assert frame == 480
    if length < frame:
        assert profile.size == 0
    result = detect_speech(samples, sample_rate=16_000)
    assert result.regions == []
    assert result.silence_ratio == 1.0


def test_energy_vad_reports_invalid_sample_rate_cleanly() -> None:
    import numpy as np

    with pytest.raises(AudioError, match="sample_rate"):
        energy_profile(np.zeros(1, dtype="float32"), sample_rate=0)
    with pytest.raises(AudioError, match="sample_rate"):
        detect_speech(np.zeros(1, dtype="float32"), sample_rate=0)
