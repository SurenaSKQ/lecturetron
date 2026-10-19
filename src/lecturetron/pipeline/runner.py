"""The pipeline runner.

    source -> prepare audio (resample, denoise) -> VAD -> chunk plan
           -> transcribe each chunk (cached, resumable)
           -> merge chunks (overlap de-duplication)
           -> post-process (Persian normalize, optional LLM)
           -> export

Every stage between prepare and transcribe_chunks checkpoints per chunk, so an
interrupted run resumes where it stopped.
Progress is reported through ProgressReporter, which the CLI renders with
rich and the TUI renders in its own widget.
"""

from __future__ import annotations

import abc
import contextlib
import json
import os
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lecturetron.audio.denoise import AudioProcessor
from lecturetron.audio.io import AudioStore, decode_to_wav, probe
from lecturetron.audio.plan import ChunkPlanner
from lecturetron.audio.vad import detect_speech
from lecturetron.config.settings import Settings
from lecturetron.errors import LectureTronError
from lecturetron.logging_setup import get_logger
from lecturetron.pipeline.project import Project, SourceEntry, prepare_lock, utcnow
from lecturetron.pipeline.store import ChunkResult, ChunkStore, open_store
from lecturetron.transcribe.merge import MergeReport, merge_chunk_results
from lecturetron.types import (
    ChunkPlan,
    JobState,
    PlannedChunk,
    Segment,
    TimeSpan,
    digest_of,
)

__all__ = ["PipelineRunner", "ProgressReporter", "RunSummary"]

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# progress
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class ProgressEvent:
    phase: str
    current: int = 0
    total: int = 0
    message: str = ""
    elapsed_s: float = 0.0
    realtime_factor: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ProgressReporter(abc.ABC):
    """Sink for pipeline progress. The CLI and TUI each implement one."""

    @abc.abstractmethod
    def on_start(self, plan: ChunkPlan, *, model_id: str, device: str) -> None: ...

    @abc.abstractmethod
    def on_chunk(self, chunk: PlannedChunk, result: ChunkResult) -> None: ...

    @abc.abstractmethod
    def on_phase(self, phase: str, message: str = "") -> None: ...

    def on_finish(self, summary: RunSummary) -> None:  # noqa: B027 - optional hook
        pass

    def on_error(self, exc: BaseException) -> None:  # noqa: B027 - optional hook
        pass

    def on_chunk_failed(  # noqa: B027 - optional hook
        self, chunk: PlannedChunk, exc: BaseException | None = None
    ) -> None:
        """One chunk could not be transcribed.

        A surface that draws the progress of a run needs to know which
        chunks failed, or the failed ones stay pending for ever.
        """
        pass

    # A null reporter keeps the runner free of None checks.
    @classmethod
    def null(cls) -> ProgressReporter:
        return _NullReporter()


class _NullReporter(ProgressReporter):
    def on_start(self, plan: ChunkPlan, *, model_id: str, device: str) -> None:
        return None

    def on_chunk(self, chunk: PlannedChunk, result: ChunkResult) -> None:
        return None

    def on_phase(self, phase: str, message: str = "") -> None:
        return None


# ---------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class RunSummary:
    project: str
    state: JobState = JobState.PENDING
    chunks_total: int = 0
    chunks_done: int = 0
    chunks_cached: int = 0
    chunks_failed: int = 0
    segments: int = 0
    words: int = 0
    audio_seconds: float = 0.0
    elapsed_s: float = 0.0
    realtime_factor: float | None = None
    model_id: str = ""
    device: str = ""
    merge: MergeReport | None = None
    exports: list[Path] = field(default_factory=list)
    outputs: dict[str, Path] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def line(self) -> str:
        rtf = f"{self.realtime_factor:.1f}x" if self.realtime_factor else "n/a"
        return (
            f"{self.project}: {self.chunks_done}/{self.chunks_total} chunks "
            f"({self.chunks_cached} cached, {self.chunks_failed} failed), "
            f"{self.segments} segments / {self.words} words, "
            f"{self.audio_seconds / 3600:.2f} h audio in {self.elapsed_s / 60:.1f} min "
            f"({rtf} realtime) on {self.device} [{self.model_id}]"
        )


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
class PipelineRunner:
    """Orchestrates one project end to end."""

    def __init__(
        self,
        project: Project,
        settings: Settings,
        *,
        reporter: ProgressReporter | None = None,
        backend: Any = None,
    ) -> None:
        self.project = project
        self.settings = settings
        self.reporter = reporter or ProgressReporter.null()
        self._backend = backend
        self.store = open_store(project.db_path)
        self._summary = RunSummary(project=project.name)
        self._plan: ChunkPlan | None = None
        self._keys: dict[str, str] = {}
        self._store: AudioStore | None = None
        self._run_id: int | None = None
        self._run_record: Any = None
        self._chunks_since_commit = 0

    # -- public API --------------------------------------------------------
    def run(
        self,
        *,
        formats: Sequence[str] | None = None,
        export: bool = True,
        transcribe: bool = True,
    ) -> RunSummary:
        started = time.perf_counter()
        try:
            prepared = self.prepare()
            plan = self.plan_chunks(prepared)
            if transcribe:
                segments, merge = self.transcribe(plan, prepared)
            else:
                segments, merge = [], MergeReport()
            self.write_transcripts(segments)
            if export and segments:
                self._summary.exports = self.export(segments, formats)
            self._summary.merge = merge
            self._summary.elapsed_s = time.perf_counter() - started
            self._summary.segments = len(segments)

            # Per-chunk failures are tolerated (losing 1% of a three-hour lecture
            # beats losing all of it), so done is not wrong here. A run where
            # every chunk failed produced an empty transcript, and recording
            # that as done makes status and any scripting around it report
            # success.
            if plan.chunks and self._summary.chunks_failed >= len(plan.chunks):
                self._summary.state = JobState.FAILED
                self._summary.notes.append(
                    f"all {len(plan.chunks)} chunk(s) failed; no transcript was produced"
                )
            else:
                self._summary.state = JobState.DONE
                if self._summary.chunks_failed:
                    self._summary.notes.append(
                        f"{self._summary.chunks_failed} chunk(s) failed and were skipped"
                    )
            self.project.state = self._summary.state
            self.project.save()
            self.reporter.on_finish(self._summary)
            return self._summary
        except KeyboardInterrupt:
            self._mark(JobState.INTERRUPTED, "interrupted by user")
            raise
        except LectureTronError as exc:
            self._mark(JobState.FAILED, str(exc))
            self.reporter.on_error(exc)
            raise
        finally:
            # A checkpoint group holds its writes until it closes, so the
            # results are made durable before the run journal is written.
            self.store.commit_group()
            if self._run_id is not None:
                self._finalize_run()
            self.store.close()

    # -- stages ------------------------------------------------------------
    def prepare(self) -> AudioStore:
        """Decode to 16 kHz mono, denoise, and return a readable store."""
        self.reporter.on_phase("prepare", "normalising audio")
        sources = self.project.sources
        if not sources:
            msg = "project has no audio sources; add one with `lecturetron project add`"
            raise LectureTronError(msg)

        target = self.project.prepared_audio
        duration = sum(s.duration for s in sources)
        fingerprint = self.settings.prepare_fingerprint()

        # The plan view prepares the audio on the spot, so a run and a plan
        # can reach the same file at the same time. The lock keeps one of
        # them waiting.
        with prepare_lock(self.project.root):
            reusable = (
                target.is_file()
                and self.project.prepare_fingerprint == fingerprint
                and self._prepared_is_current(sources, target)
            )
            if reusable:
                log.info("reusing prepared audio %s", target.name)
                self.reporter.on_phase("prepare", "reusing prepared audio")
                self._store = AudioStore(target, sample_rate=self.settings.audio.target_sample_rate)
            else:
                if target.is_file():
                    log.info(
                        "re-preparing %s: prepare settings changed or sources are newer",
                        target.name,
                    )
                if len(sources) == 1 and not self.settings.denoise.active:
                    decoded = decode_to_wav(
                        sources[0].resolved,
                        target,
                        sample_rate=self.settings.audio.target_sample_rate,
                        channels=self.settings.audio.channels,
                        ffmpeg_binary=self.settings.audio.ffmpeg_binary,
                    )
                    self._store = AudioStore(
                        decoded, sample_rate=self.settings.audio.target_sample_rate
                    )
                else:
                    self._store = self._prepare_with_denoise(sources, target, duration)
                self.project.prepare_fingerprint = fingerprint
                self.project.save()

        assert self._store is not None
        self._summary.audio_seconds = self._store.duration
        log.info(
            "prepared %.1f min of %s Hz mono audio",
            self._store.duration / 60.0,
            self._store.sample_rate,
        )
        return self._store

    def _prepare_with_denoise(
        self, sources: Sequence[SourceEntry], target: Path, total_duration: float
    ) -> AudioStore:

        rate = self.settings.audio.target_sample_rate
        processor = AudioProcessor(rate, self.settings.denoise)
        writer = _StreamingWavWriter(target, rate, subtype=self.settings.audio.wav_subtype)
        pending: list = []

        for index, source in enumerate(sources):
            if not source.resolved.is_file():
                log.warning("source missing, skipping: %s", source.resolved)
                continue
            scratch = target.with_name(f"{target.stem}.{index:03d}{source.resolved.stem}.tmp.wav")
            try:
                decoded = decode_to_wav(
                    source.resolved,
                    scratch,
                    sample_rate=rate,
                    channels=self.settings.audio.channels,
                    ffmpeg_binary=self.settings.audio.ffmpeg_binary,
                )
                store = AudioStore(decoded, sample_rate=rate, memory_threshold_s=1800.0)
                if not processor.is_primed:
                    processor.prime(store.slice(TimeSpan(0.0, min(2.0, store.duration))))
                for _, block in store.iter_blocks(60.0):
                    pending.append(processor.process(block))
                writer.write_many(pending)
            finally:
                # Without this unlink, a decode or denoise failure leaves multi-hundred-MB
                # scratch files behind and no code collects them.
                scratch.unlink(missing_ok=True)
            pending = []
        writer.close()

        if writer.frames == 0:
            msg = "prepared audio is empty; check the source files"
            raise LectureTronError(msg)

        self._store = AudioStore(target, sample_rate=rate)
        if abs(self._store.duration - total_duration) > 1.0:
            log.info(
                "denoise/join changed duration: %.1fs source -> %.1fs prepared",
                total_duration,
                self._store.duration,
            )
        return self._store

    def plan_chunks(self, store: AudioStore) -> ChunkPlan:
        """VAD + chunk planning. Cached in the manifest by plan fingerprint."""
        self.reporter.on_phase("plan", "detecting speech")
        vad = detect_speech(
            store.path,
            sample_rate=store.sample_rate,
            cfg=self.settings.chunking.vad,
            total_duration=store.duration,
        )
        self.reporter.on_phase(
            "plan",
            f"{len(vad.regions)} speech regions, {vad.silence_ratio * 100:.0f}% silence",
        )

        backend = self._get_backend()
        planner = ChunkPlanner(
            cfg=self.settings.chunking,
            source_digest=self.project.audio_digest(),
            window_seconds=backend.window_seconds,
            single_pass=backend.accepts_whole_lecture,
        )
        plan = planner.plan(vad, store.duration)
        self._plan = plan
        self.reporter.on_phase("plan", plan.describe())
        log.info("plan: %s (fingerprint %s)", plan.describe(), plan.fingerprint)

        record = self.project.start_run(
            model_id=self.settings.model.model_id or "auto",
            device="",
            plan_fingerprint=plan.fingerprint,
            settings_fingerprint=digest_of(self.settings.fingerprint()),
        )
        self._run_record = record
        self._run_id = self.store.start_run(
            model_id=self.settings.model.model_id or "auto",
            device="",
            state=JobState.RUNNING,
            plan_fingerprint=plan.fingerprint,
            chunks_total=len(plan),
        )
        return plan

    def transcribe(self, plan: ChunkPlan, store: AudioStore) -> tuple[list[Segment], MergeReport]:
        """Transcribe every chunk, using the cache where possible."""
        started = time.perf_counter()
        backend = self._get_backend()
        model_id = backend.model_id
        settings_fp = digest_of(self.settings.fingerprint())
        keys = {
            chunk.id: ChunkStore.chunk_key(
                audio_digest=self.project.audio_digest(),
                chunk_id=chunk.id,
                plan_fingerprint=plan.fingerprint,
                settings_fingerprint=settings_fp,
                model_id=model_id,
            )
            for chunk in plan
        }
        self._keys = keys

        self.reporter.on_start(plan, model_id=model_id, device=backend.device.kind)
        cached = self.store.collect(plan, keys) if self.settings.runtime.use_cache else {}
        if cached:
            log.info("reusing %s/%s cached chunks", len(cached), len(plan))
        self._summary.chunks_total = len(plan)
        self._summary.chunks_cached = len(cached)
        self._summary.model_id = model_id
        self._summary.device = backend.device.kind

        results: dict[str, ChunkResult] = dict(cached)
        pending = [c for c in plan if c.id not in results]

        if pending:
            workers = max(1, min(self.settings.chunking.parallel_chunks, len(pending)))
            if workers > 1 and backend.device.is_cuda:
                log.warning("parallel_chunks=%s with a CUDA device; using 1 worker", workers)
                workers = 1

            if workers == 1:
                self._transcribe_serial(pending, results, backend, store)
            else:
                self._transcribe_parallel(pending, results, backend, store, workers)
            # The chunk results are durable before the merge and the export,
            # which can take longer than the transcription did.
            self.store.commit_group()

        ordered: dict[str, list[Segment]] = {
            chunk.id: results[chunk.id].segments for chunk in plan if chunk.id in results
        }
        segments, report = merge_chunk_results(
            ordered,
            plan,
            overlap_budget=self.settings.chunking.overlap_dedup_tokens,
        )
        self._summary.chunks_done = len(ordered)
        self._summary.words = sum(len(s.words) for s in segments)
        # Measured against the transcribe stage's own clock. run() fills in
        # _summary.elapsed_s only after this method returns, so reading it here
        # always yielded 0.0 and the ratio never got reported. Only the audio
        # transcribed this pass counts, and a fully cached run has no throughput
        # to report, so the factor stays unset.
        fresh = [c.id for c in plan if c.id in results and c.id not in cached]
        audio_done = sum(results[cid].audio_seconds for cid in fresh)
        if fresh and audio_done > 0:
            elapsed = time.perf_counter() - started
            self._summary.realtime_factor = round(audio_done / max(1e-6, elapsed), 2)
        return segments, report

    def _transcribe_serial(
        self,
        pending: Sequence[PlannedChunk],
        results: dict[str, ChunkResult],
        backend: Any,
        store: AudioStore,
    ) -> None:
        from lecturetron.transcribe.request import build_request

        for chunk in pending:
            result = self._transcribe_one(chunk, backend, store, build_request)
            if result is None:
                self._summary.chunks_failed += 1
                self.reporter.on_chunk_failed(chunk)
                continue
            self._cache_chunk(chunk, result)
            results[chunk.id] = result
            self.reporter.on_chunk(chunk, result)

    def _transcribe_parallel(
        self,
        pending: Sequence[PlannedChunk],
        results: dict[str, ChunkResult],
        backend: Any,
        store: AudioStore,
        workers: int,
    ) -> None:
        from lecturetron.transcribe.request import build_request

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lt-chunk") as pool:
            futures = {
                pool.submit(self._transcribe_one, chunk, backend, store, build_request): chunk
                for chunk in pending
            }
            # The pool only transcribes. Reading each future back in submission
            # order puts every cache write on this thread, which keeps the store
            # single-threaded. See _cache_chunk.
            for future, chunk in futures.items():
                try:
                    result = future.result()
                except Exception as exc:
                    log.error("chunk %s failed: %s", chunk.id, exc)
                    self._summary.chunks_failed += 1
                    self.reporter.on_chunk_failed(chunk, exc)
                    continue
                if result is None:
                    self._summary.chunks_failed += 1
                    self.reporter.on_chunk_failed(chunk)
                    continue
                self._cache_chunk(chunk, result)
                results[chunk.id] = result
                self.reporter.on_chunk(chunk, result)

    def _cache_chunk(self, chunk: PlannedChunk, result: ChunkResult) -> None:
        """Persist one finished chunk. Only the pipeline's thread calls this.

        ChunkStore owns a single sqlite3 connection, and a connection is not safe
        for concurrent use even with check_same_thread=False: two threads calling
        execute() on the same Connection raise "bad parameter or other API
        misuse". Letting the transcribe pool write its own results then fails
        some chunks nondeterministically, and that failure only surfaces under
        real concurrency.

        runtime.checkpoint_every groups the commits. The default of 1 commits
        every chunk, so a crash costs the chunk in flight. A higher value
        trades the chunks of the open group for fewer commits.
        """
        if not self.settings.runtime.use_cache:
            return
        every = max(1, self.settings.runtime.checkpoint_every)
        if every > 1:
            self.store.begin_group()
        self.store.put_chunk(
            key=self._keys[chunk.id],
            chunk_id=chunk.id,
            plan_fingerprint=self._plan.fingerprint if self._plan else "",
            audio_digest=self.project.audio_digest(),
            start=chunk.core.start,
            end=chunk.core.end,
            result=result,
            project=self.project.name,
        )
        if every > 1:
            self._chunks_since_commit += 1
            if self._chunks_since_commit >= every:
                self._chunks_since_commit = 0
                self.store.commit_group()

    def _transcribe_one(
        self,
        chunk: PlannedChunk,
        backend: Any,
        store: AudioStore,
        build_request: Any,
    ) -> ChunkResult | None:
        from lecturetron.backends.base import OutOfMemoryError

        wanted_rate = int(getattr(backend, "sample_rate", store.sample_rate) or store.sample_rate)
        audio = store.slice(chunk.audio, sample_rate=wanted_rate)
        if audio.size == 0:
            log.warning("chunk %s is empty; skipping", chunk.id)
            return None

        if self.settings.runtime.keep_chunks:
            from lecturetron.audio.io import write_wav

            write_wav(self.project.chunk_wav(chunk.id), audio, store.sample_rate)

        request = build_request(
            self.settings,
            audio,
            wanted_rate,
            backend,
            duration=chunk.audio.duration,
        )
        started = time.perf_counter()
        try:
            result = backend.transcribe(request)
        except OutOfMemoryError as exc:
            log.error("chunk %s exhausted memory: %s", chunk.id, exc)
            return None
        except Exception as exc:
            log.error("chunk %s failed: %s", chunk.id, exc)
            self._summary.notes.append(f"{chunk.id}: {exc}")
            return None

        elapsed = time.perf_counter() - started
        out = ChunkResult(
            chunk_id=chunk.id,
            segments=[
                s.offset(chunk.audio.start).model_copy(update={"chunk_id": chunk.id})
                for s in result.segments
            ],
            model_id=result.model_id or backend.model_id,
            device=result.device,
            language=result.language,
            elapsed_s=elapsed,
            realtime_factor=result.realtime_factor,
            audio_seconds=chunk.audio.duration,
        )
        return out

    # -- outputs -----------------------------------------------------------
    def write_transcripts(self, segments: Sequence[Segment]) -> None:
        from lecturetron.postprocess import PostProcessor

        self.reporter.on_phase("postprocess", "normalising text")
        raw = self.project.raw_transcript()
        _dump(raw, segments)

        processor = PostProcessor(self.settings)
        audio_blocks = (
            self._audio_blocks(segments) if self.settings.llm.role == "multimodal" else None
        )
        result = processor.run(segments, audio_blocks=audio_blocks)
        final = self.project.final_transcript()
        _dump(
            final,
            result.segments,
            meta={
                "model": self._summary.model_id,
                "dropped": result.dropped,
                "llm_applied": result.llm_applied,
                "llm_alignment": result.llm_alignment,
                "postprocess": result.meta,
            },
        )
        self._summary.segments = len(result.segments)
        self._summary.words = sum(len(s.words) for s in result.segments)
        self._summary.notes.append(result.summary())
        self._summary.outputs = {"raw": raw, "final": final}
        self.reporter.on_phase("postprocess", result.summary())

    def _audio_blocks(self, segments: Sequence[Segment]) -> list[tuple[float, bytes]]:
        """Base64-ready WAV blobs for multimodal correction."""
        import io

        import numpy as np
        import soundfile as sf

        if self._store is None or not segments:
            return []
        blocks: list[tuple[float, bytes]] = []
        for segment in segments[:64]:
            audio = self._store.slice(TimeSpan(segment.start, segment.end))
            buffer = io.BytesIO()
            sf.write(buffer, np.clip(audio, -1.0, 1.0), self._store.sample_rate, format="WAV")
            blocks.append((segment.start, buffer.getvalue()))
        return blocks

    def export(self, segments: Sequence[Segment], formats: Sequence[str] | None) -> list[Path]:
        from lecturetron.export import ExportContext, write_all

        self.reporter.on_phase("export", "writing files")
        ctx = ExportContext(
            project_name=self.project.name,
            title=self.project.title,
            language=self.project.language,
            model=self._summary.model_id,
            created_at=utcnow(),
            duration=self._summary.audio_seconds,
        )
        chosen = list(formats or self.settings.export.default_formats)
        paths = write_all(segments, self.project.exports_dir, ctx, chosen)
        for path in paths:
            self.store.record_export(path, path.suffix.lstrip("."), len(segments))
        return paths

    # -- helpers -----------------------------------------------------------
    def _get_backend(self) -> Any:
        if self._backend is not None:
            return self._backend.load()
        from lecturetron.backends.registry import create_backend

        backend = create_backend(self.settings)
        log.info("resolved backend %s on %s", backend.model_id, backend.device.kind)
        self._backend = backend.load()
        return self._backend

    def _prepared_is_current(self, sources: Sequence[SourceEntry], target: Path) -> bool:
        """Whether the prepared audio still stands for the sources.

        A prepared file truncated by a killed write keeps a valid wav header,
        so the mtime alone accepts it and the run reports a twenty second
        source as four. The duration tells the two apart.
        """
        newest = 0.0
        for source in sources:
            if source.resolved.is_file():
                newest = max(newest, source.resolved.stat().st_mtime)
        if target.stat().st_mtime < newest:
            return False

        expected = sum(s.duration for s in sources)
        if expected <= 0.0:
            return True
        try:
            actual = probe(target).duration
        except LectureTronError:
            return False
        # A second of slack covers the rounding a resample leaves behind, and
        # a tenth of a percent covers a container whose duration metadata is
        # imprecise.
        return abs(actual - expected) <= max(1.0, expected * 0.001)

    def _mark(self, state: JobState, note: str = "") -> None:
        self._summary.state = state
        self._summary.notes.append(note)
        self.project.state = state
        self.project.save()
        if self._run_id is not None:
            self.store.finish_run(
                self._run_id,
                state=state,
                chunks_done=self._summary.chunks_done,
                chunks_cached=self._summary.chunks_cached,
                chunks_failed=self._summary.chunks_failed,
                audio_seconds=self._summary.audio_seconds,
                elapsed_s=self._summary.elapsed_s,
                realtime_factor=self._summary.realtime_factor,
                notes="; ".join(self._summary.notes[-5:]),
            )

    def _finalize_run(self) -> None:
        if self._run_id is None:
            return
        elapsed = self._summary.elapsed_s or time.perf_counter()
        self.store.finish_run(
            self._run_id,
            state=self._summary.state,
            chunks_done=self._summary.chunks_done,
            chunks_cached=self._summary.chunks_cached,
            chunks_failed=self._summary.chunks_failed,
            audio_seconds=self._summary.audio_seconds,
            elapsed_s=elapsed,
            realtime_factor=self._summary.realtime_factor,
            notes="; ".join(self._summary.notes[-5:]),
        )
        record = getattr(self, "_run_record", None)
        if record is not None:
            self.project.finish_run(
                record,
                state=self._summary.state,
                chunks_total=self._summary.chunks_total,
                chunks_done=self._summary.chunks_done,
                realtime_factor=self._summary.realtime_factor,
            )


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
class _StreamingWavWriter:
    """Append-only WAV writer, so multi-hour sources never sit in RAM.

    The frames land in a scratch file and the file is renamed into place
    when the writer closes, so a reader never sees a half-written wav.
    """

    def __init__(self, path: Path, sample_rate: int, subtype: str = "PCM_16") -> None:
        try:
            import soundfile as sf
        except ImportError as exc:  # pragma: no cover
            msg = "denoise path needs `pip install 'lecturetron[audio]'`"
            raise LectureTronError(msg) from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        self._sf = sf
        self._path = path
        self._scratch = path.with_name(f"{path.stem}.part{path.suffix}")
        self._handle = sf.SoundFile(
            str(self._scratch),
            mode="w",
            samplerate=sample_rate,
            channels=1,
            subtype=subtype,
        )
        self.frames = 0

    def write_many(self, blocks: Iterable[Any]) -> None:
        import numpy as np

        for block in blocks:
            arr = np.clip(np.asarray(block, dtype="float32").reshape(-1), -1.0, 1.0)
            if arr.size:
                self._handle.write(arr)
                self.frames += int(arr.size)

    def close(self) -> None:
        """Close the file and put it in place. Safe to call twice."""
        with contextlib.suppress(Exception):  # pragma: no cover
            self._handle.close()
        if self._scratch.is_file():
            os.replace(self._scratch, self._path)


def _dump(path: Path, segments: Sequence[Segment], meta: dict[str, Any] | None = None) -> Path:
    payload = {
        "meta": meta or {},
        "generated_at": utcnow(),
        "segments": [s.model_dump(mode="json", exclude_none=True) for s in segments],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info("wrote %s (%s segments)", path.name, len(segments))
    return path
