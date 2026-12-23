"""Store + runner: resumability, caching, and an end-to-end dry run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lecturetron.backends.base import (
    ASRBackend,
    BackendCapabilities,
    TranscribeResult,
    normalize_segments,
)
from lecturetron.errors import LectureTronError
from lecturetron.pipeline.project import Project, SourceEntry, slugify
from lecturetron.pipeline.runner import PipelineRunner, ProgressReporter
from lecturetron.pipeline.store import ChunkStore, open_store
from lecturetron.types import JobState, Segment, Word


# ---------------------------------------------------------------------------
# project
# ---------------------------------------------------------------------------
def test_slugify_handles_persian() -> None:
    assert slugify("جلسه اول") == "جلسه-اول"
    assert slugify("CS 101 -- Week 1") == "cs-101-week-1"
    assert slugify("!!!") == "project"


def test_project_roundtrip(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "demo", name="demo", title="Lecture 1")
    project.add_source(
        SourceEntry(path=str(tmp_path / "a.wav"), original_name="a.wav", duration=60.0)
    )
    project.save()

    reopened = Project.open(tmp_path / "demo")
    assert reopened.name == "demo"
    assert reopened.title == "Lecture 1"
    assert reopened.total_duration == 60.0
    assert len(reopened.sources) == 1


def test_project_save_preserves_manifest_if_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lecturetron.errors import ConfigError

    project = Project.create(tmp_path / "demo", title="جلسه اول")
    original = project.manifest_path.read_bytes()
    project.state = JobState.DONE

    def fail_replace(source: object, target: object) -> None:
        assert Path(source).read_text(encoding="utf-8").endswith("\n")
        assert Path(target).read_bytes() == original
        raise OSError("simulated interruption before replacement")

    monkeypatch.setattr("lecturetron.pipeline.project.os.replace", fail_replace)
    with pytest.raises(ConfigError, match="simulated interruption"):
        project.save()

    reopened = Project.open(project.root)
    assert reopened.title == "جلسه اول"
    assert reopened.state is JobState.PENDING
    assert list(project.root.glob(".project.json.*.tmp")) == []


def test_project_missing_manifest(tmp_path: Path) -> None:
    from lecturetron.errors import ProjectNotFoundError

    with pytest.raises(ProjectNotFoundError):
        Project.open(tmp_path / "nope")


def test_project_discover(tmp_path: Path) -> None:
    Project.create(tmp_path / "a", name="a")
    Project.create(tmp_path / "b", name="b")
    found = Project.discover(tmp_path)
    assert [p.name for p in found] == ["a", "b"]


def test_project_paths_are_consistent(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "demo")
    for path in (
        project.audio_dir,
        project.chunks_dir,
        project.transcripts_dir,
        project.exports_dir,
    ):
        assert path.is_dir()
    assert project.prepared_audio.suffix == ".wav"
    assert project.db_path.name == "state.sqlite3"
    assert project.raw_transcript().name == "raw.json"


def test_run_journal_roundtrip(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "demo")
    record = project.start_run(
        model_id="echo", device="cpu", plan_fingerprint="p", settings_fingerprint="s"
    )
    project.finish_run(record, state=JobState.DONE, chunks_total=3, chunks_done=3)
    assert project.state is JobState.DONE
    assert project.runs[-1].chunks_done == 3


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------
def _key(**overrides: str) -> str:
    payload = {
        "audio_digest": "a",
        "chunk_id": "c0",
        "plan_fingerprint": "p",
        "settings_fingerprint": "s",
        "model_id": "m",
    }
    payload.update(overrides)
    return ChunkStore.chunk_key(**payload)  # type: ignore[arg-type]


def test_store_roundtrip(tmp_path: Path) -> None:
    with open_store(tmp_path / "state.sqlite3") as store:
        key = _key()
        store.put_chunk(
            key=key,
            chunk_id="c0",
            plan_fingerprint="p",
            audio_digest="a",
            start=0.0,
            end=30.0,
            result=_result(),
        )
        fetched = store.get_chunk(key)
        assert fetched is not None
        assert fetched.cached is True
        assert fetched.segments[0].text == "سلام دنیا"
        assert store.get_chunk("missing") is None


def test_store_key_is_sensitive_to_every_input() -> None:
    base = _key()
    for field in (
        "audio_digest",
        "chunk_id",
        "plan_fingerprint",
        "settings_fingerprint",
        "model_id",
    ):
        assert _key(**{field: "different"}) != base


def test_store_collects_by_plan(tmp_path: Path) -> None:
    from lecturetron.types import ChunkKind, ChunkPlan, PlannedChunk, TimeSpan

    chunks = tuple(
        PlannedChunk(
            index=i,
            id=f"c{i}",
            kind=ChunkKind.MIDDLE,
            core=TimeSpan(i * 10, i * 10 + 10),
            audio=TimeSpan(i * 10, i * 10 + 10),
        )
        for i in range(3)
    )
    keys = {}
    with open_store(tmp_path / "state.sqlite3") as store:
        for chunk in chunks:
            key = _key(chunk_id=chunk.id)
            keys[chunk.id] = key
            store.put_chunk(
                key=key,
                chunk_id=chunk.id,
                plan_fingerprint="p",
                audio_digest="a",
                start=chunk.core.start,
                end=chunk.core.end,
                result=_result(),
            )
        assert store.cached_ids("p", "m") == {"c0", "c1", "c2"}
        collected = store.collect(ChunkPlan(chunks=chunks), keys)
        assert set(collected) == {"c0", "c1", "c2"}


def test_store_run_journal(tmp_path: Path) -> None:
    with open_store(tmp_path / "state.sqlite3") as store:
        store.put_chunk(
            key=_key(),
            chunk_id="c0",
            plan_fingerprint="p",
            audio_digest="a",
            start=0.0,
            end=30.0,
            result=_result(),
        )
        other_model = _result()
        other_model.model_id = "other"
        other_model.device = "cuda"
        store.put_chunk(
            key=_key(chunk_id="c1", model_id="other"),
            chunk_id="c1",
            plan_fingerprint="p",
            audio_digest="a",
            start=30.0,
            end=60.0,
            result=other_model,
        )
        run_id = store.start_run(
            model_id="m", device="cpu", state=JobState.RUNNING, plan_fingerprint="p", chunks_total=2
        )
        cached = _result()
        cached.cached = True
        store.record_run_chunk(
            run_id=run_id,
            chunk_id="c0",
            start=0.0,
            end=30.0,
            state="cached",
            result=cached,
        )
        store.record_run_chunk(
            run_id=run_id,
            chunk_id="c1",
            start=30.0,
            end=60.0,
            state="failed",
            error="decoder unavailable",
        )
        store.finish_run(run_id, state=JobState.DONE, chunks_done=2, chunks_cached=1)
        runs = store.recent_runs()
        assert runs[0].state is JobState.DONE
        assert runs[0].chunks_cached == 1
        assert runs[0].plan_fingerprint == "p"
        diagnostics = store.chunk_diagnostics(runs[0].plan_fingerprint or "")
        assert diagnostics[0].chunk_id == "c0"
        assert diagnostics[0].segments == 1
        assert diagnostics[0].attempts == 1
        assert len(store.chunk_diagnostics("p", model_id="m", device="cpu")) == 1
        assert len(store.chunk_diagnostics("p")) == 2
        run_chunks = store.run_chunk_diagnostics(run_id)
        assert [item.state for item in run_chunks] == ["cached", "failed"]
        assert run_chunks[0].cached is True
        assert run_chunks[1].error == "decoder unavailable"
        assert store.stats()["runs"] == 1


def test_store_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite3"
    with open_store(path) as store:
        store.put_chunk(
            key=_key(),
            chunk_id="c0",
            plan_fingerprint="p",
            audio_digest="a",
            start=0.0,
            end=1.0,
            result=_result(),
        )
    with open_store(path) as store:
        assert store.get_chunk(_key()) is not None


def test_a_corrupt_state_file_reports_the_file_to_delete(tmp_path: Path) -> None:
    """M15: a corrupt state file must not reach the user as a traceback.

    The chunks in it are recomputable, so the message names the file.
    """
    path = tmp_path / "state.sqlite3"
    path.write_bytes(b"this is not a database" * 64)
    with pytest.raises(LectureTronError) as exc:
        open_store(path)
    message = str(exc.value)
    assert "state.sqlite3" in message
    assert "Delete it and run again" in message


@pytest.mark.parametrize("text", ["hello world", "سلام دنیا"])
def test_old_chunk_payload_is_recomputed_instead_of_crashing(tmp_path: Path, text: str) -> None:
    import zlib

    with open_store(tmp_path / "state.sqlite3") as store:
        store.put_chunk(
            key=_key(),
            chunk_id="c0",
            plan_fingerprint="p",
            audio_digest="a",
            start=0.0,
            end=1.0,
            result=_result(),
        )
        old_payload = zlib.compress(
            json.dumps([{"start": 0.0, "end": 1.0, "text": text, "old_field": 1}]).encode()
        )
        store._conn.execute(
            "UPDATE chunks SET payload = ? WHERE chunk_key = ?", (old_payload, _key())
        )
        assert store.get_chunk(_key()) is None

        refreshed = _result()
        refreshed.segments = [Segment(start=0.0, end=1.0, text=text)]
        store.put_chunk(
            key=_key(),
            chunk_id="c0",
            plan_fingerprint="p",
            audio_digest="a",
            start=0.0,
            end=1.0,
            result=refreshed,
        )
        assert store.get_chunk(_key()).segments[0].text == text


def _result():
    from lecturetron.pipeline.store import ChunkResult

    return ChunkResult(
        chunk_id="c0",
        segments=[Segment(start=0.0, end=2.0, text="سلام دنیا")],
        model_id="m",
        device="cpu",
        audio_seconds=30.0,
        elapsed_s=3.0,
        realtime_factor=10.0,
    )


def test_an_unexpected_failure_marks_the_run_failed(
    tmp_path: Path, wav_factory, settings, monkeypatch
) -> None:
    """M3: a failure that was not one of ours left the project pending.

    Pending is not a terminal state, so the status command reported a run
    that never finished.
    """
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=6.0)
    project = Project.create(tmp_path / "demo", name="demo")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(
            path=str(project.audio_dir / audio.name),
            original_name=audio.name,
            duration=6.0,
            size_bytes=audio.stat().st_size,
            copied=True,
        )
    )
    project.save()

    settings.denoise.enabled = False
    settings.denoise.method = "none"
    settings.model.model_id = "echo"

    def boom(*args: object, **kwargs: object) -> None:
        raise ValueError("something else went wrong")

    monkeypatch.setattr("lecturetron.postprocess.PostProcessor.run", boom)

    runner = PipelineRunner(project, settings)
    with pytest.raises(ValueError):
        runner.run()

    assert project.state is JobState.FAILED
    assert project.runs[-1].state is JobState.FAILED


def test_an_interrupted_transaction_is_rolled_back(tmp_path: Path) -> None:
    """M4: the rollback caught Exception, and an interrupt left the
    transaction open.

    The runner committed it afterwards.
    """
    store = open_store(tmp_path / "state.sqlite3")
    try:
        with pytest.raises(KeyboardInterrupt), store.transaction() as conn:
            conn.execute(
                "INSERT INTO chunks (chunk_key, chunk_id, start_s, end_s, payload, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                ("k", "c", 0.0, 1.0, b"{}", 0.0),
            )
            raise KeyboardInterrupt
        assert store._conn.in_transaction is False
    finally:
        store.close()


def test_a_run_record_is_found_by_its_own_id(tmp_path: Path) -> None:
    """M5: finish_run wrote to the last entry of the list.

    Two runs that overlapped overwrote each other's entry, and the older run
    that finished late reset the state of the project.
    """
    project = Project.create(tmp_path / "demo", name="demo")
    first = project.start_run(
        model_id="m", device="cpu", plan_fingerprint="p1", settings_fingerprint="s1"
    )
    second = project.start_run(
        model_id="m", device="cpu", plan_fingerprint="p2", settings_fingerprint="s2"
    )

    project.finish_run(first, state=JobState.DONE, chunks_done=1)
    project.finish_run(second, state=JobState.FAILED)

    runs = project.runs
    assert len(runs) == 2
    assert runs[0].state is JobState.DONE
    assert runs[1].state is JobState.FAILED


@pytest.mark.slow
def test_parallel_chunks_run_completes(tmp_path: Path, wav_factory, settings, monkeypatch) -> None:
    """C1: a parallel run used to fail every chunk and cache nothing.

    The cpu-only profile ships parallel_chunks=4, so this covers the documented
    CPU workflow.
    """
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    from lecturetron.backends.echo import EchoBackend

    # echo takes a whole lecture in one pass, which would plan a single chunk
    # and never reach the transcribe pool.
    monkeypatch.setattr(EchoBackend, "accepts_whole_lecture", property(lambda self: False))
    monkeypatch.setattr(EchoBackend, "window_seconds", property(lambda self: 6.0))

    audio = wav_factory(seconds=20.0)
    project = Project.create(tmp_path / "demo", name="demo", language="fa")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(
            path=str(project.audio_dir / audio.name),
            original_name=audio.name,
            duration=20.0,
            size_bytes=audio.stat().st_size,
            copied=True,
        )
    )
    project.save()

    settings.denoise.enabled = False
    settings.denoise.method = "none"
    settings.model.model_id = "echo"
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0
    settings.chunking.parallel_chunks = 4

    summary = PipelineRunner(project, settings).run(formats=["json"])

    assert summary.state is JobState.DONE
    assert summary.chunks_failed == 0
    assert summary.chunks_total >= 2
    assert summary.chunks_done == summary.chunks_total


def test_parallel_workers_only_transcribe_and_pipeline_thread_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Workers finish the ASR work; the runner writes both results to its SQLite connection."""
    import threading

    from lecturetron.config import Settings
    from lecturetron.pipeline.store import ChunkResult
    from lecturetron.types import ChunkKind, ChunkPlan, PlannedChunk, TimeSpan

    project = Project.create(tmp_path / "demo", name="demo", language="fa")
    runner = PipelineRunner(project, Settings())
    chunks = tuple(
        PlannedChunk(
            id=f"c{i}",
            index=i,
            kind=ChunkKind.FIRST if i == 0 else ChunkKind.LAST,
            core=TimeSpan(30.0 * i, 30.0 * (i + 1)),
            audio=TimeSpan(max(0.0, 30.0 * i - 1.0), 30.0 * (i + 1) + 1.0),
        )
        for i in range(2)
    )
    runner._plan = ChunkPlan(chunks=chunks, fingerprint="p")
    runner._keys = {chunk.id: f"key-{chunk.id}" for chunk in chunks}
    worker_threads: list[int] = []
    writer_threads: list[int] = []
    caller = threading.get_ident()
    original_put = runner.store.put_chunk

    def transcribe_one(
        chunk: PlannedChunk, backend: object, store: object, build_request: object
    ) -> tuple[ChunkResult, None, int]:
        worker_threads.append(threading.get_ident())
        return (
            ChunkResult(
                chunk_id=chunk.id,
                segments=[Segment(start=chunk.core.start, end=chunk.core.end, text="سلام")],
                model_id="echo",
                device="cpu",
            ),
            None,
            1,
        )

    def put_chunk(**kwargs: object) -> None:
        writer_threads.append(threading.get_ident())
        original_put(**kwargs)

    monkeypatch.setattr(runner, "_transcribe_one", transcribe_one)
    monkeypatch.setattr(runner.store, "put_chunk", put_chunk)
    results: dict[str, ChunkResult] = {}
    try:
        runner._transcribe_parallel(chunks, results, None, None, workers=2)
        assert set(results) == {"c0", "c1"}
        assert all(runner.store.get_chunk(runner._keys[c.id]) for c in chunks)
    finally:
        runner.store.close()

    assert len(worker_threads) == 2
    assert all(thread != caller for thread in worker_threads)
    assert writer_threads == [caller, caller]


class RecordingReporter(ProgressReporter):
    def __init__(self) -> None:
        self.phases: list[str] = []
        self.chunks: list[str] = []
        self.failed: list[str] = []

    def on_start(self, plan, *, model_id: str, device: str) -> None:
        self.phases.append(f"start:{model_id}:{device}")

    def on_chunk(self, chunk, result) -> None:
        self.chunks.append(chunk.id)

    def on_chunk_failed(self, chunk, exc=None) -> None:
        self.failed.append(chunk.id)

    def on_phase(self, phase: str, message: str = "") -> None:
        self.phases.append(phase)


def test_every_surface_reporter_hears_about_a_failed_chunk() -> None:
    """M12: the terminal and the TUI had no hook for a failed chunk.

    A surface that draws the progress of a run cannot mark a chunk it was
    never told about, and the failure was invisible in both.
    """
    from lecturetron.cli.progress import RichReporter

    reporters = [RichReporter]
    try:
        from lecturetron.tui.main import _TuiReporter
    except ImportError:  # pragma: no cover - the tui extra is optional
        pass
    else:
        reporters.append(_TuiReporter)

    for reporter in reporters:
        assert "on_chunk_failed" in reporter.__dict__, reporter


@pytest.mark.slow
def test_pipeline_dry_run(tmp_path: Path, wav_factory, settings) -> None:
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=12.0)
    project = Project.create(tmp_path / "demo", name="demo", language="fa")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(
            path=str(project.audio_dir / audio.name),
            original_name=audio.name,
            duration=12.0,
            size_bytes=audio.stat().st_size,
            copied=True,
        )
    )
    project.save()

    settings.denoise.enabled = False
    settings.denoise.method = "none"
    settings.model.model_id = "echo"
    settings.chunking.target_seconds = 6.0
    settings.chunking.max_seconds = 8.0
    settings.chunking.min_seconds = 2.0
    settings.chunking.parallel_chunks = 1
    settings.postprocess.enabled = True

    reporter = RecordingReporter()
    runner = PipelineRunner(project, settings, reporter=reporter)
    summary = runner.run(formats=["txt", "json"])

    assert summary.state is JobState.DONE
    assert summary.chunks_total >= 1
    assert summary.chunks_done == summary.chunks_total
    assert summary.chunks_failed == 0
    assert reporter.chunks
    assert "prepare" in reporter.phases
    assert project.raw_transcript().is_file()
    assert project.final_transcript().is_file()
    assert len(summary.exports) == 2
    for path in summary.exports:
        assert path.is_file()

    final = json.loads(project.final_transcript().read_text(encoding="utf-8"))
    assert final["segments"]
    assert final["meta"]["model"] == "echo"


class _ArabicFormBackend(ASRBackend):
    """A backend that answers with Arabic letter forms and ASCII digits."""

    family = "fake"
    model_id = "fake"

    capabilities = BackendCapabilities(
        word_timestamps=True,
        long_form=True,
        languages=("fa",),
        persian="strong",
    )

    def _load(self) -> object:
        return {}

    def _transcribe(self, request: object) -> TranscribeResult:
        words = [
            Word(start=0.0, end=1.0, word="كتاب"),
            Word(start=1.0, end=2.0, word="مي‌رود"),
            Word(start=2.0, end=3.0, word="سال"),
            Word(start=3.0, end=4.0, word="2024"),
        ]
        segment = Segment(
            id="s1",
            start=0.0,
            end=4.0,
            text=" ".join(word.word for word in words),
            words=words,
        )
        return TranscribeResult(
            segments=normalize_segments([segment], model_id=self.model_id),
            language="fa",
        )


def test_a_run_exports_the_post_processed_text(tmp_path: Path, wav_factory, settings) -> None:
    """C1: the export used the raw merged segments, so the normaliser and the
    corrector reached no exported file."""
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=12.0)
    project = Project.create(tmp_path / "demo", name="demo", language="fa")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(
            path=str(project.audio_dir / audio.name),
            original_name=audio.name,
            duration=12.0,
            size_bytes=audio.stat().st_size,
            copied=True,
        )
    )
    project.save()

    settings.denoise.enabled = False
    settings.denoise.method = "none"
    settings.model.model_id = "fake"
    settings.chunking.target_seconds = 30.0
    settings.chunking.max_seconds = 40.0
    settings.chunking.min_seconds = 2.0
    settings.chunking.parallel_chunks = 1

    runner = PipelineRunner(project, settings, backend=_ArabicFormBackend(settings))
    summary = runner.run(formats=["srt", "txt"])

    assert summary.state is JobState.DONE
    written = {path.suffix: path for path in summary.exports}
    srt = written[".srt"].read_text(encoding="utf-8")
    assert "کتاب" in srt
    assert "۲۰۲۴" in srt
    assert "كتاب" not in srt
    assert "2024" not in srt

    final = json.loads(project.final_transcript().read_text(encoding="utf-8"))
    assert final["segments"][0]["text"] == "کتاب می‌رود سال ۲۰۲۴"


@pytest.mark.slow
def test_second_run_uses_the_cache(tmp_path: Path, wav_factory, settings) -> None:
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=10.0)
    project = Project.create(tmp_path / "demo", name="demo")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=10.0, copied=True)
    )
    project.save()

    settings.denoise.enabled = False
    settings.model.model_id = "echo"
    settings.chunking.target_seconds = 5.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0

    first = PipelineRunner(project, settings).run(formats=["txt"])
    assert first.chunks_cached == 0

    second = PipelineRunner(project, settings).run(formats=["txt"])
    assert second.chunks_cached == second.chunks_total
    assert second.chunks_failed == 0


@pytest.mark.slow
def test_range_rerun_bypasses_cache_only_for_overlapping_chunks(
    tmp_path: Path, wav_factory, settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lecturetron.backends.echo import EchoBackend

    monkeypatch.setattr(EchoBackend, "accepts_whole_lecture", property(lambda self: False))
    monkeypatch.setattr(EchoBackend, "window_seconds", property(lambda self: 6.0))

    audio = wav_factory(seconds=12.0)
    project = Project.create(tmp_path / "range-demo", name="range-demo")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=12.0, copied=True)
    )
    project.save()

    settings.model.model_id = "echo"
    settings.denoise.enabled = False
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0

    first = PipelineRunner(project, settings).run(formats=["json"])
    assert first.chunks_total >= 2
    with open_store(project.db_path) as store:
        first_run = store.recent_runs(1)[0]
        first_chunk = store.run_chunk_diagnostics(first_run.id)[0]

    ranged = PipelineRunner(project, settings).run(
        formats=["json"], force_range=(first_chunk.start_s, first_chunk.end_s)
    )
    assert ranged.chunks_failed == 0
    assert ranged.chunks_done == ranged.chunks_total
    assert ranged.chunks_cached == ranged.chunks_total - 1


@pytest.mark.slow
def test_downstream_changes_reuse_asr_chunks(
    tmp_path: Path, wav_factory, settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lecturetron.backends.echo import EchoBackend

    monkeypatch.setattr(EchoBackend, "accepts_whole_lecture", property(lambda self: False))
    monkeypatch.setattr(EchoBackend, "window_seconds", property(lambda self: 6.0))

    audio = wav_factory(seconds=12.0)
    project = Project.create(tmp_path / "demo", language="fa")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=12.0, copied=True)
    )
    project.save()

    settings.model.model_id = "echo"
    settings.denoise.enabled = False
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0
    settings.postprocess.enabled = False
    first = PipelineRunner(project, settings).run(formats=["json"])
    assert first.chunks_total >= 2
    assert first.chunks_cached == 0

    settings.postprocess.enabled = True
    settings.postprocess.persian_digits = False
    settings.llm.enabled = True
    settings.llm.role = "none"
    settings.chunking.parallel_chunks = 4
    settings.chunking.overlap_dedup_tokens = 8
    second = PipelineRunner(project, settings).run(formats=["json"])
    assert second.chunks_cached == second.chunks_total == first.chunks_total
    assert second.chunks_failed == 0

    settings.model.beam_size += 1
    third = PipelineRunner(project, settings).run(formats=["json"])
    assert third.chunks_cached == 0
    assert third.chunks_done == third.chunks_total


def shutil_copy(src: Path, dst: Path) -> None:
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


@pytest.mark.slow
def test_run_with_denoise_writes_prepared_audio(tmp_path: Path, wav_factory, settings) -> None:
    """The denoise path streams through _StreamingWavWriter; it must declare channels."""
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=6.0, noise=0.05)
    project = Project.create(tmp_path / "noisy", name="noisy")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=6.0, copied=True)
    )
    project.save()

    settings.denoise.enabled = True
    settings.denoise.method = "spectral_gate"
    settings.model.model_id = "echo"
    settings.model.quantization = "none"
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 5.0
    settings.chunking.min_seconds = 2.0

    summary = PipelineRunner(project, settings).run(formats=["json"])
    assert summary.state is JobState.DONE
    assert project.prepared_audio.is_file()

    import soundfile as sf

    info = sf.info(str(project.prepared_audio))
    assert info.channels == 1
    assert info.samplerate == 16_000
    assert info.duration == pytest.approx(6.0, abs=0.2)


@pytest.mark.slow
def test_long_form_backend_gets_a_single_chunk(tmp_path: Path, wav_factory, settings) -> None:
    """A long-form backend (echo declares a 3600 s window) must not be chunked."""
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=20.0)
    project = Project.create(tmp_path / "long", name="long")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=20.0, copied=True)
    )
    project.save()

    settings.denoise.enabled = False
    settings.denoise.method = "none"
    settings.model.model_id = "echo"  # catalog: long_form, 3600 s window
    settings.model.quantization = "none"
    settings.chunking.target_seconds = 10.0
    settings.chunking.max_seconds = 12.0
    settings.chunking.min_seconds = 4.0

    summary = PipelineRunner(project, settings).run(formats=["json"])
    assert summary.chunks_total == 1
    assert summary.chunks_done == 1


def test_a_run_where_every_chunk_failed_is_not_done(
    tmp_path, wav_factory, settings, monkeypatch
) -> None:
    """An empty transcript must not be recorded as success.

    Per-chunk failures are tolerated, so a partial result is legitimately done.
    A run where every chunk failed produced nothing at all, yet run() still
    reported done, so status and any scripting around it reported success.
    """
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    from lecturetron.backends.echo import EchoBackend
    from lecturetron.errors import BackendError

    def boom(self, request):
        msg = "synthetic backend failure"
        raise BackendError(msg)

    monkeypatch.setattr(EchoBackend, "_transcribe", boom, raising=True)

    audio = wav_factory(seconds=8.0)
    project = Project.create(tmp_path / "dead", name="dead", language="fa")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(
            path=str(project.audio_dir / audio.name),
            original_name=audio.name,
            duration=8.0,
            size_bytes=audio.stat().st_size,
            copied=True,
        )
    )
    project.save()

    settings.denoise.enabled = False
    settings.denoise.method = "none"
    settings.model.model_id = "echo"
    settings.model.retries = 0
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0

    runner = PipelineRunner(project, settings, reporter=RecordingReporter())
    summary = runner.run()

    assert summary.chunks_failed > 0
    assert summary.segments == 0
    assert summary.state is JobState.FAILED, "a transcript with no segments is not a success"
    with open_store(project.db_path) as persisted:
        run = persisted.recent_runs()[0]
        chunks = persisted.run_chunk_diagnostics(run.id)
    assert chunks
    assert all(chunk.state == "failed" for chunk in chunks)
    assert any("synthetic backend failure" in chunk.error for chunk in chunks)


def test_a_partial_run_is_still_done(tmp_path, wav_factory, settings, monkeypatch) -> None:
    """Losing one chunk must not throw away the other three hours of work."""
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    from lecturetron.backends.echo import EchoBackend
    from lecturetron.errors import BackendError

    calls = {"n": 0}
    real = EchoBackend._transcribe

    def flaky(self, request):
        calls["n"] += 1
        if calls["n"] == 1:
            msg = "synthetic first-chunk failure"
            raise BackendError(msg)
        return real(self, request)

    monkeypatch.setattr(EchoBackend, "_transcribe", flaky, raising=True)
    # echo accepts a whole lecture in one pass, which would leave a single chunk
    # and make "partial" impossible. Force chunked mode.
    monkeypatch.setattr(EchoBackend, "accepts_whole_lecture", False, raising=False)

    audio = wav_factory(seconds=20.0)
    project = Project.create(tmp_path / "partial", name="partial", language="fa")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(
            path=str(project.audio_dir / audio.name),
            original_name=audio.name,
            duration=20.0,
            size_bytes=audio.stat().st_size,
            copied=True,
        )
    )
    project.save()

    settings.denoise.enabled = False
    settings.denoise.method = "none"
    settings.model.model_id = "echo"
    settings.model.retries = 0
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0

    reporter = RecordingReporter()
    runner = PipelineRunner(project, settings, reporter=reporter)
    summary = runner.run()

    assert summary.chunks_failed == 1
    assert summary.segments > 0, "the surviving chunks should still produce text"
    assert summary.state is JobState.DONE
    # The failed chunk reaches the reporter, so a surface that draws the
    # progress of a run can mark it rather than leaving it pending.
    assert len(reporter.failed) == 1
    with open_store(project.db_path) as persisted:
        chunks = persisted.run_chunk_diagnostics(persisted.recent_runs()[0].id)
    assert sum(chunk.state == "failed" for chunk in chunks) == 1
    assert any(chunk.state == "done" for chunk in chunks)


# ---------------------------------------------------------------------------
# regressions: docs/audit-2026-10-05.txt
# ---------------------------------------------------------------------------
def test_realtime_factor_is_reported(tmp_path: Path, wav_factory, settings) -> None:
    """H3: transcribe() read _summary.elapsed_s, which run() fills in afterwards.

    The value was therefore always 0.0, the guard never fired, and every run
    reported "n/a realtime" with a NULL ratio in the run journal.
    """
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=6.0)
    project = Project.create(tmp_path / "rtf", name="rtf")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=6.0, copied=True)
    )
    project.save()

    settings.model.model_id = "echo"
    settings.model.quantization = "none"
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0

    summary = PipelineRunner(project, settings).run(formats=["json"])
    assert summary.realtime_factor is not None
    assert summary.realtime_factor > 0
    assert "n/a" not in summary.line()

    with ChunkStore(project.db_path) as store:
        runs = store.recent_runs(limit=1)
    assert runs and runs[0].realtime_factor is not None


def test_fully_cached_run_reports_no_realtime_factor(tmp_path: Path, wav_factory, settings) -> None:
    """H3: a run with nothing to transcribe has no throughput to report."""
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=6.0)
    project = Project.create(tmp_path / "cached", name="cached")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=6.0, copied=True)
    )
    project.save()

    settings.model.model_id = "echo"
    settings.model.quantization = "none"
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0

    first = PipelineRunner(project, settings).run(formats=["json"])
    assert first.realtime_factor is not None

    second = PipelineRunner(project, settings).run(formats=["json"])
    assert second.chunks_cached == second.chunks_total
    assert second.realtime_factor is None


def test_prepared_audio_is_reused_when_nothing_changed(
    tmp_path: Path, wav_factory, settings
) -> None:
    """M4: reuse must be recorded, not inferred from mtime alone."""
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=4.0)
    project = Project.create(tmp_path / "reuse", name="reuse")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=4.0, copied=True)
    )
    project.save()

    settings.model.model_id = "echo"
    settings.model.quantization = "none"
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0

    PipelineRunner(project, settings).run(formats=["json"])
    project.load()
    assert project.prepare_fingerprint == settings.prepare_fingerprint()

    # A second run must reuse the file rather than decode again.
    stamp = project.prepared_audio.stat().st_mtime
    PipelineRunner(project, settings).run(formats=["json"])
    assert project.prepared_audio.stat().st_mtime == stamp


def test_changing_prepare_settings_forces_re_preparation(
    tmp_path: Path, wav_factory, settings
) -> None:
    """M4: the chunk cache does not cover the decode, so the file must."""
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    audio = wav_factory(seconds=4.0)
    project = Project.create(tmp_path / "restereo", name="restereo")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=4.0, copied=True)
    )
    project.save()

    settings.model.model_id = "echo"
    settings.model.quantization = "none"
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0

    PipelineRunner(project, settings).run(formats=["json"])
    first = settings.prepare_fingerprint()
    stamp = project.prepared_audio.stat().st_mtime

    # target_sample_rate changes the prepared audio, so the file is stale even
    # though the sources have not been touched.
    settings.audio.target_sample_rate = 8_000
    assert settings.prepare_fingerprint() != first
    PipelineRunner(project, settings).run(formats=["json"])

    assert project.prepared_audio.stat().st_mtime != stamp
    project.load()
    assert project.prepare_fingerprint == settings.prepare_fingerprint()

    import soundfile as sf

    assert sf.info(str(project.prepared_audio)).samplerate == 8_000


def test_prepare_fingerprint_tracks_denoise_settings() -> None:
    """M4: denoise changes what the model hears."""
    from lecturetron.config import Settings

    base = Settings()
    before = base.prepare_fingerprint()
    assert base.denoise.method == "spectral_gate", "default changed; pick another field"
    base.denoise.method = "none"
    assert base.prepare_fingerprint() != before


def test_a_truncated_prepared_file_is_prepared_again(tmp_path: Path, wav_factory, settings) -> None:
    """M1: a prepared file cut short by a killed write must not be reused.

    A truncated wav keeps a valid header, so the mtime check alone accepts
    it and the run reports a twenty second source as four.
    """
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")
    import soundfile as sf

    audio = wav_factory(seconds=20.0)
    project = Project.create(tmp_path / "cut", name="cut")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=20.0, copied=True)
    )
    project.save()

    settings.model.model_id = "echo"
    settings.model.quantization = "none"
    settings.chunking.target_seconds = 10.0
    settings.chunking.max_seconds = 12.0
    settings.chunking.min_seconds = 4.0

    PipelineRunner(project, settings).run(formats=["json"])
    prepared = project.prepared_audio
    assert prepared.is_file()
    assert sf.info(str(prepared)).duration == pytest.approx(20.0, abs=0.5)

    # Cut the file to a fifth of its length and leave the mtime alone, so
    # only the duration tells the two apart.
    frames = sf.info(str(prepared)).frames
    cut = frames // 5
    sf.write(str(prepared), sf.read(str(prepared))[0][:cut], 16_000, subtype="PCM_16")
    assert sf.info(str(prepared)).duration < 5.0

    PipelineRunner(project, settings).run(formats=["json"])
    assert sf.info(str(prepared)).duration == pytest.approx(20.0, abs=0.5)


def test_checkpoint_every_groups_the_commits(
    tmp_path: Path, wav_factory, settings, monkeypatch
) -> None:
    """The setting says chunks per DB commit, so it must do that.

    The default of 1 commits every chunk, which is the safe behaviour. A
    higher value holds the writes of a group until it closes, and the last
    group is committed before the run ends.
    """
    pytest.importorskip("soundfile")
    pytest.importorskip("numpy")

    from lecturetron.backends.echo import EchoBackend

    # echo takes a whole lecture in one pass, which would plan a single chunk
    # and never reach the cache.
    monkeypatch.setattr(EchoBackend, "accepts_whole_lecture", property(lambda self: False))
    monkeypatch.setattr(EchoBackend, "window_seconds", property(lambda self: 6.0))

    audio = wav_factory(seconds=20.0)
    project = Project.create(tmp_path / "group", name="group")
    shutil_copy(audio, project.audio_dir / audio.name)
    project.add_source(
        SourceEntry(path=str(project.audio_dir / audio.name), duration=20.0, copied=True)
    )
    project.save()

    settings.model.model_id = "echo"
    settings.model.quantization = "none"
    settings.chunking.target_seconds = 4.0
    settings.chunking.max_seconds = 6.0
    settings.chunking.min_seconds = 2.0
    settings.runtime.checkpoint_every = 3

    summary = PipelineRunner(project, settings).run(formats=["txt"])
    assert summary.chunks_done >= 2
    assert summary.chunks_cached == 0

    # Every chunk reached the store, so a second run finds them all.
    second = PipelineRunner(project, settings).run(formats=["txt"])
    assert second.chunks_cached == second.chunks_total
