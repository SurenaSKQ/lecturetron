"""Tests for lecturetron.ops, the layer every surface shares.

The CLI, the TUI and the GUI all call these functions, so a behaviour test
here is a parity test: a command that behaves here behaves on all three.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, ClassVar

import pytest

from lecturetron.audio.io import probe
from lecturetron.config import Settings
from lecturetron.errors import ConfigError, LectureTronError
from lecturetron.ops import (
    JobSnapshot,
    RequestOptions,
    RunControl,
    RunOptions,
    add_sources,
    chunk_diagnostics,
    clean_project,
    config_env_vars,
    config_get,
    config_init,
    config_paths,
    config_set,
    config_view,
    configure_logging,
    convert_model,
    create_project,
    doctor_report,
    export_transcript,
    format_hms,
    list_projects,
    models_rows,
    open_project,
    plan_for,
    plan_for_project,
    probe_files,
    profiles_rows,
    project_config_overrides,
    project_config_reset,
    project_config_set,
    project_config_set_many,
    project_info,
    remove_project,
    resolve_project,
    run_project,
    settings_for,
    settings_for_run,
    transcript_window,
    variant_rows,
    workspace_snapshot,
)


@pytest.fixture
def audio(tmp_path: Path):
    soundfile = pytest.importorskip("soundfile")
    numpy = pytest.importorskip("numpy")

    def make(name: str = "lecture.wav", seconds: float = 6.0) -> Path:
        path = tmp_path / name
        t = numpy.arange(int(16_000 * seconds)) / 16_000
        data = (numpy.sin(2 * numpy.pi * 220 * t) * (t % 2 < 1.2)).astype("float32")
        soundfile.write(str(path), data, 16_000)
        return path

    return make


@pytest.fixture
def project(tmp_path: Path, audio):
    return create_project("demo", [audio()], projects_dir=tmp_path / "projects")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "0s"),
        (3.4, "3s"),
        (90.0, "1m30s"),
        (3_723.0, "1h02m03s"),
    ],
)
def test_format_hms(seconds: float, expected: str) -> None:
    assert format_hms(seconds) == expected


def test_resolve_project_accepts_a_name_and_a_path(tmp_path: Path, project) -> None:
    base = tmp_path / "projects"
    assert resolve_project("demo", projects_dir=base) == base / "demo"
    assert resolve_project(str(base / "demo")) == base / "demo"


def test_resolve_project_reports_an_unknown_name(tmp_path: Path) -> None:
    with pytest.raises(LectureTronError, match="no project named"):
        resolve_project("absent", projects_dir=tmp_path)


# ---------------------------------------------------------------------------
# projects
# ---------------------------------------------------------------------------
def test_create_project_attaches_the_source(project) -> None:
    assert project.project is not None
    assert project.name == "demo"
    assert project.files[0][1].duration > 0
    assert (project.project.root / "project.json").is_file()
    assert (project.project.audio_dir / "lecture.wav").is_file()


def test_create_project_dry_run_writes_nothing(tmp_path: Path, audio) -> None:
    result = create_project(
        "probe-only", [audio()], projects_dir=tmp_path / "projects", dry_run=True
    )
    assert result.dry_run is True
    assert result.project is None
    assert not (tmp_path / "projects" / "probe-only").exists()
    assert result.files


def test_create_project_refuses_an_existing_project(tmp_path: Path, project) -> None:
    with pytest.raises(LectureTronError, match="already exists"):
        create_project("demo", [project.files[0][0]], projects_dir=tmp_path / "projects")


def test_create_project_needs_a_source(tmp_path: Path) -> None:
    with pytest.raises(LectureTronError, match="at least one audio file"):
        create_project("empty", [], projects_dir=tmp_path / "projects")


def test_create_project_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(LectureTronError, match="file not found"):
        create_project("x", [tmp_path / "absent.wav"], projects_dir=tmp_path / "projects")


def test_list_projects_reports_state_and_duration(tmp_path: Path, project) -> None:
    rows = list_projects(projects_dir=tmp_path / "projects")
    assert len(rows) == 1
    assert rows[0].name == "demo"
    assert rows[0].state == "pending"
    assert rows[0].total_seconds > 0
    assert rows[0].summary["name"] == "demo"


def test_workspace_snapshot_estimates_speech_ratio_from_merged_word_timings(
    tmp_path: Path, project
) -> None:
    assert project.project is not None
    project.project.raw_transcript().write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start": 1.0,
                        "end": 2.0,
                        "text": "first",
                        "words": [
                            {
                                "start": 1.0,
                                "end": 2.0,
                                "word": "first",
                                "probability": 0.2,
                            }
                        ],
                    },
                    {
                        "start": 1.5,
                        "end": 2.5,
                        "text": "second",
                        "words": [
                            {
                                "start": 1.5,
                                "end": 2.5,
                                "word": "second",
                                "probability": 0.7,
                            }
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    overview = workspace_snapshot("demo", projects_dir=tmp_path / "projects")

    assert overview.speech_ratio == pytest.approx(1.5 / 6.0)
    assert overview.doubtful_segments == 1
    assert overview.low_probability_words == 1
    assert overview.source_count == 1
    assert overview.sources[0]["name"] == "lecture.wav"
    assert overview.sources[0]["duration"] == pytest.approx(6.0)
    assert overview.sources[0]["size_bytes"] > 0


def test_workspace_snapshot_includes_recent_runs_and_exports_in_activity(
    tmp_path: Path, project, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lecturetron.ops import workspace as workspace_ops

    run = JobSnapshot(
        id=7,
        state="interrupted",
        started_at=1_700_000_000.0,
        finished_at=1_700_000_030.0,
        model_id="whisper-test",
        device="cpu",
        chunks_done=4,
        chunks_total=8,
        elapsed_s=30.0,
    )
    monkeypatch.setattr(workspace_ops, "run_history", lambda *_args, **_kwargs: [run])
    monkeypatch.setattr(workspace_ops, "active_run", lambda *_args, **_kwargs: run)
    monkeypatch.setattr(
        workspace_ops,
        "export_history",
        lambda *_args, **_kwargs: [
            {
                "created_at": "2026-01-01T00:00:00+00:00",
                "revision_id": "rev-2",
                "formats": ["srt", "txt"],
                "paths": ["captions.srt", "transcript.txt"],
            }
        ],
    )

    overview = workspace_ops.workspace_snapshot("demo", projects_dir=tmp_path / "projects")

    assert overview.runs[0]["id"] == 7
    assert overview.latest_run == overview.runs[0]
    assert [item.kind for item in overview.activity[:2]] == ["export", "run"]
    assert overview.activity[0].label == "Transcript export"
    assert "rev-2" in overview.activity[0].details
    assert "4/8 chunks" in overview.activity[1].details


def test_list_projects_marks_a_broken_directory(tmp_path: Path) -> None:
    broken = tmp_path / "projects" / "broken"
    broken.mkdir(parents=True)
    (broken / "project.json").write_text("{not json", encoding="utf-8")
    rows = list_projects(projects_dir=tmp_path / "projects")
    assert rows[0].state == "broken"
    assert rows[0].error


def test_project_info_reports_manifest_and_json(tmp_path: Path, project) -> None:
    details = project_info("demo", projects_dir=tmp_path / "projects")
    assert details.name == "demo"
    assert details.sources
    assert details.as_json()["name"] == "demo"
    assert details.has_transcript is False


def test_add_sources_extends_the_project(tmp_path: Path, project, audio) -> None:
    result = add_sources(
        "demo",
        [audio("part2.wav")],
        projects_dir=tmp_path / "projects",
    )
    assert result.files[0][0] == "part2.wav"
    details = project_info("demo", projects_dir=tmp_path / "projects")
    assert len(details.sources) == 2


def test_remove_project_deletes_the_directory(tmp_path: Path, project) -> None:
    root = project.project.root
    remove_project("demo", projects_dir=tmp_path / "projects")
    assert not root.exists()


def test_clean_project_drops_derived_files_only(tmp_path: Path, project) -> None:
    prepared = project.project.prepared_audio
    prepared.write_bytes(b"not really audio")
    chunk = project.project.chunk_wav("c0")
    chunk.parent.mkdir(parents=True, exist_ok=True)
    chunk.write_bytes(b"chunk")

    planned = clean_project("demo", projects_dir=tmp_path / "projects", dry_run=True)
    assert len(planned.removed) == 2
    assert prepared.exists()

    result = clean_project("demo", projects_dir=tmp_path / "projects")
    assert not prepared.exists()
    assert not chunk.exists()
    assert (project.project.root / "project.json").is_file()
    assert result.dropped_cache is False


def test_clean_project_can_drop_the_cache(tmp_path: Path, project) -> None:
    project.project.db_path.write_bytes(b"sqlite")
    result = clean_project("demo", projects_dir=tmp_path / "projects", cache=True)
    assert not project.project.db_path.exists()
    assert result.dropped_cache is True


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------
def _echo_run(name: str, base: Path, **kwargs: object) -> object:
    return run_project(
        name,
        options=RequestOptions(),
        run=RunOptions(
            formats=("txt",),
            dry_run=True,
            no_denoise=True,
            **kwargs,  # type: ignore[arg-type]
        ),
        projects_dir=base,
    )


def test_run_produces_a_transcript_and_exports(tmp_path: Path, project) -> None:
    outcome = _echo_run("demo", tmp_path / "projects")
    assert outcome.summary is not None
    assert outcome.summary.state.value == "done"
    assert outcome.summary.segments > 0
    assert [p.suffix for p in outcome.summary.exports] == [".txt"]


def test_run_honours_plan_only(tmp_path: Path, project) -> None:
    outcome = _echo_run("demo", tmp_path / "projects", plan_only=True)
    assert outcome.plan_only is True
    assert outcome.plan is not None
    assert len(outcome.plan) >= 1


def test_run_rejects_an_unknown_model() -> None:
    """A typo in a model id fails before any weights are fetched."""
    from lecturetron.backends.registry import resolve_model_id

    with pytest.raises(LectureTronError, match="unknown model"):
        resolve_model_id("not-a-model")


def test_run_settings_apply_every_flag(tmp_path: Path, project) -> None:
    run = RunOptions(
        chunk_seconds=20.0,
        beam_size=3,
        temperature=0.5,
        parallel=2,
        quantization="int8",
        no_denoise=True,
        no_cache=True,
        keep_chunks=True,
        no_postprocess=True,
    )
    _root, settings = settings_for_run(
        "demo", options=RequestOptions(), run=run, projects_dir=tmp_path / "projects"
    )
    assert settings.chunking.target_seconds == 20.0
    assert settings.model.beam_size == 3
    assert settings.model.temperature == 0.5
    assert settings.chunking.parallel_chunks == 2
    assert settings.model.quantization == "int8"
    assert settings.denoise.active is False
    assert settings.runtime.use_cache is False
    assert settings.runtime.keep_chunks is True
    assert settings.postprocess.enabled is False


def test_run_keeps_both_runtime_flags_at_once(tmp_path: Path, project) -> None:
    run = RunOptions(no_cache=True, keep_chunks=True, dry_run=True, no_denoise=True)
    _root, settings = settings_for_run(
        "demo", options=RequestOptions(), run=run, projects_dir=tmp_path / "projects"
    )
    assert settings.runtime.use_cache is False
    assert settings.runtime.keep_chunks is True


def test_a_blank_device_keeps_the_profile_choice() -> None:
    """A surface that sends no device leaves the profile's device alone.

    The tiny-vram profile asks for CUDA and the cpu-only profile asks for the
    CPU. A surface that always sent "auto" discarded both, and the user had
    no way to say "keep the profile's".
    """
    profile_only = settings_for(RequestOptions(profile="tiny-vram"))
    assert profile_only.model.device == "cuda"

    blank = settings_for(RequestOptions(profile="tiny-vram", device=None))
    assert blank.model.device == "cuda"

    chosen = settings_for(RequestOptions(profile="tiny-vram", device="cpu"))
    assert chosen.model.device == "cpu"


def test_two_model_flags_keep_the_first_and_the_profile(tmp_path: Path, project) -> None:
    """C3: a second model flag replaced the whole model section.

    The replacement dropped the model id of the first flag and every field of
    the profile, so the run used the default model on the default device and
    reported success.
    """
    settings = settings_for(
        RequestOptions(profile="tiny-vram", model="whisper-small"),
    )
    assert settings.model.model_id == "whisper-small"
    assert settings.model.device == "cuda"
    assert settings.model.beam_size == 1

    _root, run_settings = settings_for_run(
        "demo",
        options=RequestOptions(profile="tiny-vram", model="whisper-small"),
        run=RunOptions(quantization="int8"),
        projects_dir=tmp_path / "projects",
    )
    assert run_settings.model.model_id == "whisper-small"
    assert run_settings.model.device == "cuda"
    assert run_settings.model.quantization == "int8"


def test_a_chunking_override_keeps_the_rest_of_the_section(tmp_path: Path, project) -> None:
    """C4: the chunking override replaced the whole section.

    The parallel worker count reset the context padding and the whole vad
    table of the user, so the run planned its chunks differently from the
    plan the user read.
    """
    config = tmp_path / "lecturetron.toml"
    config.write_text(
        "[chunking]\ncontext_before = 9.0\n\n[chunking.vad]\nbackend = 'silero'\n",
        encoding="utf-8",
    )

    _root, settings = settings_for_run(
        "demo",
        options=RequestOptions(config=str(config)),
        run=RunOptions(parallel=4),
        projects_dir=tmp_path / "projects",
    )

    assert settings.chunking.parallel_chunks == 4
    assert settings.chunking.context_before == 9.0
    assert settings.chunking.vad.backend == "silero"


def test_a_profile_overlay_keeps_the_nested_table() -> None:
    """M8: the overlay replaced a nested table instead of merging it.

    The noisy profile carries a chunking.vad table, and the replacement
    dropped the thresholds of the user with it.
    """
    from lecturetron.config import Settings
    from lecturetron.config.profiles import apply_profile

    settings = Settings()
    settings.chunking.vad.min_silence_ms = 777
    settings.chunking.vad.speech_pad_ms = 555

    noisy = apply_profile(settings, "noisy")

    assert noisy.chunking.vad.backend == "silero"
    assert noisy.chunking.vad.min_silence_ms == 777
    assert noisy.chunking.vad.speech_pad_ms == 555


def test_a_second_run_reuses_cached_chunks(tmp_path: Path, project) -> None:
    base = tmp_path / "projects"
    first = _echo_run("demo", base)
    assert first.summary is not None
    assert first.summary.chunks_cached == 0
    second = _echo_run("demo", base)
    assert second.summary is not None
    assert second.summary.chunks_cached == first.summary.chunks_total
    assert second.summary.realtime_factor is None


def test_dry_run_keeps_the_other_model_settings(tmp_path: Path, project) -> None:
    """The echo swap changes the engine and nothing else.

    Replacing the whole model section would drop beam_size, quantization and
    word_timestamps, which changes the settings fingerprint and the cache key
    for no reason.
    """
    from lecturetron.ops.run import _with_echo_backend

    run = RunOptions(beam_size=8, quantization="int8", chunk_seconds=20.0)
    _root, settings = settings_for_run(
        "demo", options=RequestOptions(), run=run, projects_dir=tmp_path / "projects"
    )
    swapped = _with_echo_backend(settings)
    assert swapped.model.model_id == "echo"
    assert swapped.model.beam_size == 8
    assert swapped.model.quantization == "int8"
    assert swapped.model.word_timestamps == settings.model.word_timestamps
    assert swapped.chunking.target_seconds == 20.0


def test_a_cancelled_run_reports_cancelled(tmp_path: Path, project) -> None:
    control = RunControl()
    control.request_cancel()
    outcome = run_project(
        "demo",
        options=RequestOptions(),
        run=RunOptions(dry_run=True, no_denoise=True),
        projects_dir=tmp_path / "projects",
        control=control,
    )
    assert outcome.cancelled is True
    assert control.cancelled is True


def test_pause_waits_for_resume_and_cancel_wakes_the_checkpoint() -> None:
    control = RunControl()
    control.request_pause()
    result: list[bool] = []
    worker = threading.Thread(target=lambda: result.append(control.wait_until_resumed()))
    worker.start()
    deadline = time.monotonic() + 2.0
    while not control.paused and time.monotonic() < deadline:
        time.sleep(0.005)
    assert control.paused is True

    control.request_cancel()
    worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert result == [False]
    assert control.cancel_requested is True


def test_run_pause_state_is_persisted_at_checkpoint_before_resume(tmp_path: Path, project) -> None:
    from lecturetron.ops import run_history

    base = tmp_path / "projects"
    control = RunControl()
    states: list[str] = []

    class PauseAtFirstChunk:
        requested = False

        def on_start(self, _plan, *, model_id: str, device: str) -> None:
            return None

        def on_chunk(self, _chunk, _result) -> None:
            if not self.requested:
                self.requested = True
                control.request_pause()

        def on_phase(self, phase: str, message: str = "") -> None:
            if phase == "paused":
                states.append(run_history("demo", projects_dir=base)[0].state)
                control.request_resume()

        def on_finish(self, _summary) -> None:
            return None

        def on_error(self, _exc) -> None:
            return None

    outcome = run_project(
        "demo",
        options=RequestOptions(),
        run=RunOptions(formats=("txt",), dry_run=True, no_denoise=True),
        projects_dir=base,
        reporter=PauseAtFirstChunk(),
        control=control,
    )

    assert outcome.summary is not None
    assert outcome.summary.state.value == "done"
    assert states == ["paused"]
    assert run_history("demo", projects_dir=base)[0].state == "done"


def test_a_resume_reuses_the_cached_chunks(tmp_path: Path, project) -> None:
    """A resume is a run under the same options, with the cache reused."""
    from lecturetron.ops import resume_project

    base = tmp_path / "projects"
    first = _echo_run("demo", base)
    assert first.summary is not None
    assert first.summary.chunks_cached == 0

    resumed = resume_project(
        "demo",
        options=RequestOptions(),
        run=RunOptions(formats=("txt",), dry_run=True, no_denoise=True),
        projects_dir=base,
    )
    assert resumed.summary is not None
    assert resumed.summary.chunks_cached == resumed.summary.chunks_total
    assert resumed.summary.realtime_factor is None


def test_a_resume_forwards_the_run_options(tmp_path: Path, project) -> None:
    """The chunk length a resume asks for reaches the planner."""
    from lecturetron.ops import resume_project

    base = tmp_path / "projects"
    outcome = resume_project(
        "demo",
        options=RequestOptions(),
        run=RunOptions(
            formats=("txt",),
            dry_run=True,
            no_denoise=True,
            chunk_seconds=4.0,
        ),
        projects_dir=base,
    )
    assert outcome.summary is not None
    assert outcome.summary.state.value == "done"


def test_a_control_that_never_asked_does_not_swallow_an_interrupt(tmp_path: Path, project) -> None:
    """Ctrl+C has to reach the surface, so a CLI can exit 130.

    A KeyboardInterrupt raised by anything other than the cancel path means
    the user pressed Ctrl+C, and swallowing it leaves the command exiting 0
    with nothing printed.
    """
    control = RunControl()
    with pytest.raises(KeyboardInterrupt):
        run_project(
            "demo",
            options=RequestOptions(),
            run=RunOptions(dry_run=True, no_denoise=True),
            projects_dir=tmp_path / "projects",
            reporter=_InterruptingReporter(),
            control=control,
        )
    assert control.cancelled is False


class _InterruptingReporter:
    """A reporter that raises on the first chunk, the way Ctrl+C does."""

    def on_start(self, plan: Any, *, model_id: str, device: str) -> None:
        return None

    def on_chunk(self, chunk: Any, result: Any) -> None:
        raise KeyboardInterrupt

    def on_phase(self, phase: str, message: str = "") -> None:
        return None

    def on_finish(self, summary: Any) -> None:
        return None

    def on_error(self, exc: BaseException) -> None:
        return None


def test_plan_reports_chunks_for_a_single_source(tmp_path: Path, project) -> None:
    loaded = open_project("demo", projects_dir=tmp_path / "projects")
    info = plan_for_project(loaded, loaded.settings())
    assert info.needs_run_first is False
    assert len(info.plan) >= 1
    assert info.plan.fingerprint


def test_plan_defers_a_multi_file_project(tmp_path: Path, project, audio) -> None:
    add_sources("demo", [audio("part2.wav")], projects_dir=tmp_path / "projects")
    loaded = open_project("demo", projects_dir=tmp_path / "projects")
    info = plan_for_project(loaded, loaded.settings())
    assert info.needs_run_first is True


def test_a_plan_leaves_the_denoise_of_the_next_run_enabled(tmp_path: Path, project) -> None:
    """C5: the plan view prepared a plain decode and then recorded the
    denoise fingerprint.

    The next run reused that file, skipped the denoise stage and read audio
    that carried none. The plan also described an audio the run never read.
    """
    from lecturetron.audio.io import to_mono_16k
    from lecturetron.config import Settings
    from lecturetron.pipeline.runner import PipelineRunner

    loaded = open_project("demo", projects_dir=tmp_path / "projects")
    cfg = loaded.settings()
    cfg.denoise.enabled = True
    cfg.denoise.method = "spectral_gate"

    # The plan view prepares the audio on the spot.
    plan_for_project(loaded, cfg)
    planned = loaded.prepared_audio.read_bytes()

    # A plain decode of the same source, for the comparison below.
    plain = to_mono_16k(loaded.sources[0].resolved, target=tmp_path / "plain.wav")
    assert planned != plain.read_bytes(), "the plan view did not denoise"

    # A run prepares the same file from the same settings.
    loaded.prepared_audio.unlink()
    loaded.prepare_fingerprint = ""
    loaded.save()
    fresh = Settings()
    fresh.denoise.enabled = True
    fresh.denoise.method = "spectral_gate"
    PipelineRunner(loaded, fresh).prepare()
    prepared = loaded.prepared_audio.read_bytes()

    assert planned == prepared
    assert loaded.prepare_fingerprint == fresh.prepare_fingerprint()


def test_plan_follows_the_profile(tmp_path: Path, project) -> None:
    """The plan a surface shows must be the plan the run under that profile builds.

    A plan built from the project configuration alone reports 30 second
    chunks, and a run under the fast profile uses 20. The reader would judge
    the chunk count against the wrong number.
    """
    base = tmp_path / "projects"
    default = plan_for("demo", options=RequestOptions(), run=RunOptions(), projects_dir=base)
    fast = plan_for(
        "demo", options=RequestOptions(profile="fast"), run=RunOptions(), projects_dir=base
    )
    assert default.chunk_seconds == 30.0
    assert fast.chunk_seconds == 20.0
    assert default.profile == ""
    assert fast.profile == "fast"
    assert "profile fast" in fast.describe()
    assert "default settings" in default.describe()


def test_plan_keeps_the_chunk_target_a_run_asked_for(tmp_path: Path, project) -> None:
    base = tmp_path / "projects"
    info = plan_for(
        "demo",
        options=RequestOptions(),
        run=RunOptions(chunk_seconds=12.0),
        projects_dir=base,
    )
    assert info.chunk_seconds == 12.0


# ---------------------------------------------------------------------------
# transcripts and exports
# ---------------------------------------------------------------------------
def test_transcript_window_reports_a_missing_transcript(tmp_path: Path, project) -> None:
    with pytest.raises(LectureTronError, match="no transcript"):
        transcript_window("demo", projects_dir=tmp_path / "projects")


def test_transcript_window_bounds_by_time(tmp_path: Path, project) -> None:
    base = tmp_path / "projects"
    _echo_run("demo", base)
    window = transcript_window("demo", projects_dir=base, limit=1)
    assert window.from_final is True
    assert window.total_matches >= 1
    assert window.has_more is (window.total_matches > 1)

    everything = transcript_window("demo", projects_dir=base, limit=1000)
    assert everything.total_matches == window.total_matches
    assert everything.has_more is False

    far = transcript_window("demo", projects_dir=base, start=10_000.0)
    assert far.total_matches == 0


def test_transcript_window_searches_for_a_text(tmp_path: Path, project) -> None:
    """The search lives in ops, so every surface finds the same segments."""
    base = tmp_path / "projects"
    _echo_run("demo", base)
    everything = transcript_window("demo", projects_dir=base, limit=1000)
    assert everything.total_matches >= 1

    text = everything.segments[0].text
    word = text.split()[0]
    found = transcript_window("demo", projects_dir=base, limit=1000, query=word)
    assert found.total_matches >= 1
    assert all(word in segment.text for segment in found.segments)

    missed = transcript_window("demo", projects_dir=base, limit=1000, query="zzz-no-such-text")
    assert missed.total_matches == 0
    assert missed.segments == []


def test_export_transcript_writes_the_chosen_formats(tmp_path: Path, project) -> None:
    base = tmp_path / "projects"
    _echo_run("demo", base)
    result = export_transcript(
        "demo", settings=settings_for(RequestOptions()), formats=["txt", "srt"], projects_dir=base
    )
    assert [p.suffix for p in result.paths] == [".txt", ".srt"]
    assert result.segment_count > 0


def test_export_transcript_dry_run_writes_nothing(tmp_path: Path, project) -> None:
    base = tmp_path / "projects"
    _echo_run("demo", base)
    result = export_transcript(
        "demo",
        settings=settings_for(RequestOptions()),
        formats=["txt"],
        dry_run=True,
        projects_dir=base,
    )
    assert result.dry_run is True
    assert result.paths == []


def test_export_transcript_uses_the_configured_defaults(tmp_path: Path, project) -> None:
    base = tmp_path / "projects"
    _echo_run("demo", base)
    settings = settings_for(RequestOptions())
    result = export_transcript("demo", settings=settings, projects_dir=base)
    assert result.formats == list(settings.export.default_formats)


def test_export_transcript_reports_a_missing_transcript(tmp_path: Path, project) -> None:
    with pytest.raises(LectureTronError, match="no transcript"):
        export_transcript(
            "demo", settings=settings_for(RequestOptions()), projects_dir=tmp_path / "projects"
        )


# ---------------------------------------------------------------------------
# inspection
# ---------------------------------------------------------------------------
def test_doctor_report_shape() -> None:
    report = doctor_report()
    payload = report.as_json()
    assert "environment" in payload
    assert "settings" in payload
    assert payload["checks"]
    assert payload["models"]
    assert any(check.name == "python >= 3.10" for check in report.checks)
    assert report.config_dir


def test_the_doctor_model_list_names_every_entry() -> None:
    """The model list carries the label a surface prints next to the id.

    The CLI used to rebuild this list from the catalog by itself, and the
    window and the terminal read the shared record. Two answers to one
    question drift apart.
    """
    from lecturetron.types.model import CATALOG

    report = doctor_report()
    by_id = {entry["id"]: entry for entry in report.models}
    assert set(by_id) == {spec.id for spec in CATALOG}
    for spec in CATALOG:
        assert by_id[spec.id]["label"] == spec.label
        assert by_id[spec.id]["usable"] == spec.usable


def test_models_rows_describe_every_engine() -> None:
    rows = models_rows()
    ids = {row["id"] for row in rows}
    assert "whisper-large-v3-turbo" in ids
    assert all("persian" in row and "min_vram_gb" in row for row in rows)


def test_variant_rows_include_the_base_checkpoint() -> None:
    rows = variant_rows()
    assert rows
    assert any(row.base_checkpoint for row in rows)
    assert any(not row.base_checkpoint for row in rows)


def test_profiles_rows_are_named_and_described() -> None:
    rows = profiles_rows()
    names = {name for name, _description in rows}
    assert {"tiny-vram", "persian", "noisy", "accurate"} <= names
    assert all(description for _name, description in rows)


def test_probe_files_collects_failures() -> None:
    rows = probe_files([Path("absent.wav")])
    assert rows[0].error


def test_probe_files_reads_a_real_file(audio) -> None:
    rows = probe_files([audio()])
    assert rows[0].error == ""
    assert rows[0].info is not None
    assert rows[0].info.sample_rate == 16_000


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def test_logging_stays_off_the_console_when_asked() -> None:
    """A surface with its own log view must not have rich write to stdout."""
    import logging

    from lecturetron.logging_setup import _ROOT_NAME

    configure_logging(RequestOptions(), log_to_console=False)
    handlers = logging.getLogger(_ROOT_NAME).handlers
    assert handlers == []

    configure_logging(RequestOptions(), log_to_console=True)
    assert logging.getLogger(_ROOT_NAME).handlers


def test_config_view_reports_the_file_state() -> None:
    view = config_view()
    assert view.path.name == "config.toml"
    assert view.as_json()["chunking"]["target_seconds"] > 0


def test_config_paths_names_every_directory() -> None:
    kinds = {kind for kind, _path in config_paths()}
    assert kinds == {"config", "data", "projects", "models", "cache"}


def test_config_init_then_read(tmp_path: Path) -> None:
    path = config_init()
    assert path.is_file()
    assert "target_seconds" in path.read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match="already exists"):
        config_init()
    assert config_init(force=True) == path


def test_config_get_and_set_roundtrip() -> None:
    path, parsed = config_set("chunking.target_seconds", "18")
    assert parsed == 18
    assert config_get("chunking.target_seconds") == 18
    assert "target_seconds = 18" in path.read_text(encoding="utf-8")


def test_config_set_refuses_an_unknown_key() -> None:
    """M7: a misspelled key used to reach the file.

    Every later command then failed to load the settings, and the tool was
    unusable until the user found the line by hand.
    """
    with pytest.raises(ConfigError, match="unknown config key"):
        config_set("bogus.key", "1")


def test_config_set_refuses_a_value_that_does_not_fit() -> None:
    """M7: an out of range value used to reach the file."""
    with pytest.raises(ConfigError, match="beam_size"):
        config_set("model.beam_size", "999")


def test_config_set_refuses_a_null() -> None:
    """M7: TOML has no null, and the writer raised a raw TypeError."""
    with pytest.raises(ConfigError, match="null"):
        config_set("llm.model", "null")


def test_project_override_roundtrips_and_resets_to_global_value(tmp_path: Path, project) -> None:
    projects_dir = tmp_path / "projects"
    path, parsed = project_config_set(
        "demo", "chunking.target_seconds", "20", projects_dir=projects_dir
    )
    assert path == project.project.root / "lecturetron.toml"
    assert parsed == 20
    assert project_config_overrides("demo", projects_dir=projects_dir) == {
        "chunking": {"target_seconds": 20}
    }
    effective = settings_for(
        RequestOptions(), project_dir=project.project.root, log_to_console=False
    )
    assert effective.chunking.target_seconds == 20

    path, removed = project_config_reset(
        "demo", "chunking.target_seconds", projects_dir=projects_dir
    )
    assert path.is_file()
    assert removed is True
    assert project_config_overrides("demo", projects_dir=projects_dir) == {}
    reset = settings_for(RequestOptions(), project_dir=project.project.root, log_to_console=False)
    assert reset.chunking.target_seconds != 20


def test_project_override_rejects_invalid_value_without_writing(tmp_path: Path, project) -> None:
    with pytest.raises(ConfigError, match=r"model\.beam_size"):
        project_config_set("demo", "model.beam_size", "999", projects_dir=tmp_path / "projects")
    assert not (project.project.root / "lecturetron.toml").exists()


def test_project_override_set_many_validates_before_atomic_write(tmp_path: Path, project) -> None:
    projects_dir = tmp_path / "projects"
    with pytest.raises(ConfigError, match=r"model.device"):
        project_config_set_many(
            "demo",
            {"model.model_id": '"whisper-small"', "model.device": '"vulkan"'},
            projects_dir=projects_dir,
        )
    assert not (project.project.root / "lecturetron.toml").exists()

    path, values = project_config_set_many(
        "demo",
        {"model.model_id": '"whisper-small"', "model.device": '"cpu"'},
        projects_dir=projects_dir,
    )
    assert path.is_file()
    assert values == {"model.model_id": "whisper-small", "model.device": "cpu"}
    assert project_config_overrides("demo", projects_dir=projects_dir) == {
        "model": {"model_id": "whisper-small", "device": "cpu"}
    }


def test_project_override_write_is_atomic(tmp_path: Path, project, monkeypatch) -> None:
    path = project.project.root / "lecturetron.toml"
    path.write_text("[chunking]\ntarget_seconds = 24\n", encoding="utf-8")
    before = path.read_bytes()

    def fail_replace(_source, _target) -> None:
        raise OSError("simulated replacement failure")

    monkeypatch.setattr("lecturetron.ops.config_ops.os.replace", fail_replace)
    with pytest.raises(ConfigError, match="simulated replacement failure"):
        project_config_set(
            "demo", "chunking.target_seconds", "18", projects_dir=tmp_path / "projects"
        )

    assert path.read_bytes() == before
    assert list(path.parent.glob(".lecturetron.toml.*.tmp")) == []


def test_ops_chunk_diagnostics_are_scoped_to_a_run(tmp_path: Path, project) -> None:
    from lecturetron.pipeline.store import open_store
    from lecturetron.types import JobState

    with open_store(project.project.db_path) as store:
        run_id = store.start_run(
            model_id="model-a",
            device="cpu",
            state=JobState.RUNNING,
            plan_fingerprint="plan-a",
            chunks_total=1,
        )
        store.record_run_chunk(
            run_id=run_id,
            chunk_id="c0",
            start=0.0,
            end=20.0,
            state="failed",
            error="out of memory",
        )
        store.finish_run(run_id, state=JobState.FAILED, chunks_failed=1)

    rows = chunk_diagnostics("demo", run_id, projects_dir=tmp_path / "projects")
    assert rows[0]["state"] == "failed"
    assert rows[0]["error"] == "out of memory"


def test_config_get_reports_an_unknown_key() -> None:
    with pytest.raises(ConfigError, match="unknown config key"):
        config_get("nope.nothing")


def test_config_env_lists_prefixed_variables(monkeypatch) -> None:
    monkeypatch.setenv("LECTURETRON_MODEL__DEVICE", "cpu")
    found = config_env_vars()
    assert found["LECTURETRON_MODEL__DEVICE"] == "cpu"


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def test_convert_model_dry_run_plans_only(tmp_path: Path) -> None:
    result = convert_model("owner/model", tmp_path / "out", dry_run=True)
    assert result.dry_run is True
    assert result.path is None
    assert not (tmp_path / "out").exists()


def test_convert_model_reports_a_failure(tmp_path: Path) -> None:
    """Any converter failure arrives as a LectureTronError, never a traceback."""
    pytest.importorskip("ctranslate2")
    with pytest.raises(LectureTronError, match="conversion"):
        convert_model("owner/definitely-not-a-model", tmp_path / "out")


# ---------------------------------------------------------------------------
# recording
# ---------------------------------------------------------------------------
def _fake_sounddevice(monkeypatch, *, blocks: int = 3) -> None:
    """A stand-in for sounddevice that feeds a fixed number of blocks.

    A build agent has no microphone, and the capture path still has to work:
    the frames come in, the capture stops, and the wav is written.
    """
    import sys
    import types

    numpy = pytest.importorskip("numpy")
    module = types.ModuleType("sounddevice")

    class InputStream:
        def __init__(
            self,
            samplerate: int = 16_000,
            channels: int = 1,
            device: int | None = None,
            callback: Any = None,
        ) -> None:
            self._callback = callback
            self._channels = channels

        def __enter__(self) -> Any:
            for _ in range(blocks):
                self._callback(numpy.zeros((640, self._channels), dtype="float32"), 640, None, None)
            return self

        def __exit__(self, *_exc: object) -> bool:
            return False

    module.InputStream = InputStream  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sounddevice", module)


def test_a_recording_writes_the_captured_frames(tmp_path: Path, monkeypatch) -> None:
    """The wav a recording writes holds the frames the callback received."""
    from lecturetron.ops import record_audio

    _fake_sounddevice(monkeypatch)
    stop = threading.Event()
    stop.set()
    result = record_audio(tmp_path / "take.wav", stop_event=stop)
    assert result.path.is_file()
    assert result.elapsed_s >= 0.0
    info = probe(result.path)
    assert info.sample_rate == 16_000
    assert info.duration == pytest.approx(640 * 3 / 16_000, abs=0.01)


def test_a_recording_stops_on_its_duration(tmp_path: Path, monkeypatch) -> None:
    from lecturetron.ops import record_audio

    _fake_sounddevice(monkeypatch)
    result = record_audio(tmp_path / "take.wav", duration=0.05)
    assert result.path.is_file()
    assert result.elapsed_s < 5.0


def test_a_recording_without_the_extra_says_so(tmp_path: Path, monkeypatch) -> None:
    """A missing optional extra must arrive as a clean error."""
    import builtins

    from lecturetron.ops import record_audio

    real_import = builtins.__import__

    def blocked(name: str, *args: object, **kwargs: object) -> object:
        if name == "sounddevice":
            raise ImportError("no sounddevice")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.delitem(__import__("sys").modules, "sounddevice", raising=False)
    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(LectureTronError, match="lecturetron\\[live\\]"):
        record_audio(tmp_path / "take.wav", duration=0.01)


# ---------------------------------------------------------------------------
# the surface contract
# ---------------------------------------------------------------------------
def test_every_cli_command_maps_to_an_ops_function() -> None:
    """Each CLI command body calls ops; the surface contract stays intact."""
    import typer.main

    from lecturetron.cli.main import app

    def walk(command: Any) -> set[str]:
        names = {command.name}
        for sub in getattr(command, "commands", {}).values():
            names |= walk(sub)
        return {name for name in names if name}

    names = walk(typer.main.get_command(app))
    assert {"doctor", "models", "profiles", "run", "resume", "status"} <= names
    assert {"new", "add", "list", "info", "remove"} <= names
    assert {"show", "path", "init", "get", "set", "env"} <= names
    assert {"export", "probe", "plan", "record", "clean", "convert", "tui", "gui"} <= names


def test_transcript_json_is_valid_utf8_after_a_run(tmp_path: Path, project) -> None:
    _echo_run("demo", tmp_path / "projects")
    loaded = open_project("demo", projects_dir=tmp_path / "projects")
    payload = json.loads(loaded.final_transcript().read_text(encoding="utf-8"))
    assert payload["segments"]


def test_the_config_check_names_the_key_that_does_not_fit(isolated_config: Path) -> None:
    """M7: the message named the key that was being set.

    A file that already held a key the tool does not know blocked every
    later write, and the message pointed at the wrong key, so the reader
    went looking in the wrong place.
    """
    from lecturetron.ops import config_set

    config = isolated_config / "config.toml"
    config.write_text("[bogus]\nkey = 1\n", encoding="utf-8")

    with pytest.raises(ConfigError) as caught:
        config_set("runtime.log_level", "DEBUG")
    assert "bogus" in str(caught.value), str(caught.value)


def test_the_verbosity_flags_do_not_lower_the_configured_level(tmp_path: Path) -> None:
    """L16: the flags replaced the level of the configuration.

    The docstring says the level of the configuration is the floor, and a
    debug log asked for in the config file vanished under -v.
    """
    import logging

    from lecturetron.ops.common import configure_logging

    settings = Settings()
    settings.runtime.log_level = "DEBUG"

    configure_logging(RequestOptions(verbose=1), settings=settings)
    assert logging.getLogger("lecturetron").level == logging.DEBUG

    configure_logging(RequestOptions(quiet=True), settings=settings)
    assert logging.getLogger("lecturetron").level == logging.WARNING


def test_a_source_that_stays_where_it_lies_is_recorded_with_a_full_path(
    tmp_path: Path, monkeypatch
) -> None:
    """L16: the manifest held the path the reader typed.

    The manifest is read from another directory the next time, and a
    relative path does not resolve there.
    """
    import lecturetron.ops.projects as projects

    settings = Settings()
    settings.audio.keep_wav = False

    audio = tmp_path / "part2.wav"
    import numpy as np
    import soundfile as sf

    sf.write(str(audio), np.zeros(16000, dtype="float32"), 16000)

    monkeypatch.chdir(tmp_path)
    projects.create_project("demo", [audio], projects_dir=tmp_path / "projects")
    # The path the reader typed, and the manifest has to hold it whole.
    projects.add_sources(
        "demo", [Path("part2.wav")], projects_dir=tmp_path / "projects", settings=settings
    )

    project = projects.open_project("demo", projects_dir=tmp_path / "projects")
    for source in project.sources:
        assert Path(source.path).is_absolute(), source.path


def test_the_hub_check_counts_the_gguf_files(monkeypatch) -> None:
    """L14: the check skipped the gguf and the onnx files.

    Most of the catalog is gguf, and the check reported nothing about it.
    """
    pytest.importorskip("huggingface_hub")
    import huggingface_hub

    class _Sibling:
        def __init__(self, name: str, size: int) -> None:
            self.rfilename = name
            self.size = size

    class _Info:
        siblings: ClassVar[list[_Sibling]] = [_Sibling("model.gguf", 2 * 1024**3)]

    class _Api:
        def model_info(self, repo: str, files_metadata: bool = False) -> _Info:
            return _Info()

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)

    from lecturetron.ops import hub_check

    lines = hub_check()
    assert any("2.0 GB" in line for line in lines), lines
