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
from typing import Any, Protocol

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
    stable_segment_id,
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


class CheckpointControl(Protocol):
    """The small pause/cancel contract the runner needs from a caller."""

    pause_requested: bool
    cancel_requested: bool

    def wait_until_resumed(self) -> bool: ...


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
        pause_control: CheckpointControl | None = None,
    ) -> None:
        self.project = project
        self.settings = settings
        self.reporter = reporter or ProgressReporter.null()
        self.pause_control = pause_control
        self._backend = backend
        self._owns_backend = False
        self.store = open_store(project.db_path)
        self._summary = RunSummary(project=project.name)
        self._plan: ChunkPlan | None = None
        self._keys: dict[str, str] = {}
        self._store: AudioStore | None = None
        self._run_id: int | None = None
        self._run_record: Any = None
        self._chunks_since_commit = 0
        self._started_at: float | None = None

    # -- public API --------------------------------------------------------
    def run(
        self,
        *,
        formats: Sequence[str] | None = None,
        export: bool = True,
        transcribe: bool = True,
        force_range: tuple[float, float] | None = None,
    ) -> RunSummary:
        started = time.perf_counter()
        self._started_at = started
        try:
            prepared = self.prepare()
            plan = self.plan_chunks(prepared)
            if transcribe:
                segments, merge = self.transcribe(plan, prepared, force_range=force_range)
            else:
                segments, merge = [], MergeReport()
            self._pause_at_checkpoint()
            processed = self.write_transcripts(segments)
            if export and processed:
                self._summary.exports = self.export(processed, formats)
            self._summary.merge = merge
            self._summary.elapsed_s = time.perf_counter() - started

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
        except Exception as exc:
            # A failure that is not one of ours still ends the run. The
            # project stayed pending before, and pending is not a terminal
            # state, so the status command reported a run that never
            # finished.
            self._mark(JobState.FAILED, f"{type(exc).__name__}: {exc}")
            self.reporter.on_error(exc)
            raise
        finally:
            # A checkpoint group holds its writes until it closes, so the
            # results are made durable before the run journal is written.
            self.store.commit_group()
            if self._run_id is not None:
                self._finalize_run()
            self.store.close()
            self._unload_backend()

    # -- stages ------------------------------------------------------------
    def prepare(self) -> AudioStore:
        """Decode to 16 kHz mono, denoise, and return a readable store."""
        self.reporter.on_phase("prepare", "normalising audio")
        sources = self.project.sources
        if not sources:
            msg = "project has no audio sources; add one with `lecturetron project add`"
            raise LectureTronError(msg)

        store = prepare_audio(self.project, self.settings)
        self._store = store
        self._summary.audio_seconds = store.duration
        log.info(
            "prepared %.1f min of %s Hz mono audio",
            store.duration / 60.0,
            store.sample_rate,
        )
        return store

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

    def transcribe(
        self,
        plan: ChunkPlan,
        store: AudioStore,
        *,
        force_range: tuple[float, float] | None = None,
    ) -> tuple[list[Segment], MergeReport]:
        """Transcribe chunks, optionally bypassing cache inside a time range."""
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
        all_cached = self.store.collect(plan, keys) if self.settings.runtime.use_cache else {}
        forced_ids: set[str] = set()
        if force_range is not None:
            start, end = force_range
            if start < 0 or end <= start:
                msg = f"invalid retranscription range {start:.2f}–{end:.2f} seconds"
                raise LectureTronError(msg)
            forced_ids = {
                chunk.id for chunk in plan if chunk.core.start < end and chunk.core.end > start
            }
            if not forced_ids:
                msg = f"no planned chunks overlap {start:.2f}–{end:.2f} seconds"
                raise LectureTronError(msg)
        cached = {
            chunk_id: result
            for chunk_id, result in all_cached.items()
            if chunk_id not in forced_ids
        }
        fallback_cached = {
            chunk_id: result for chunk_id, result in all_cached.items() if chunk_id in forced_ids
        }
        if cached:
            log.info("reusing %s/%s cached chunks", len(cached), len(plan))
        if forced_ids:
            log.info("retranscribing %s chunk(s) overlapping the selected range", len(forced_ids))
        self._summary.chunks_total = len(plan)
        self._summary.chunks_cached = len(cached)
        self._summary.model_id = model_id
        self._summary.device = backend.device.kind

        for chunk in plan:
            result = cached.get(chunk.id)
            if result is not None:
                self._record_run_chunk(chunk, "cached", result=result)

        results: dict[str, ChunkResult] = dict(cached)
        pending = [c for c in plan if c.id not in results]

        if pending:
            self._pause_at_checkpoint()
            self.reporter.on_phase("transcribe", f"{len(pending)} chunk(s) remain")
            # The jobs setting caps the workers. The chunking setting asks
            # for that many, and the cap wins.
            wanted = min(self.settings.chunking.parallel_chunks, self.settings.runtime.jobs)
            workers = max(1, min(wanted, len(pending)))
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

        # Keep the last durable result for a selected chunk if its fresh
        # attempt fails. The run still records the failure, while the lecture
        # transcript remains complete and usable.
        fallback_used = {chunk_id for chunk_id in fallback_cached if chunk_id not in results}
        results.update({chunk_id: fallback_cached[chunk_id] for chunk_id in fallback_used})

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
        fresh = [
            c.id
            for c in plan
            if c.id in results and c.id not in cached and c.id not in fallback_used
        ]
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
            result, error, attempts = self._transcribe_one(chunk, backend, store, build_request)
            if result is None:
                self._summary.chunks_failed += 1
                self._record_run_chunk(
                    chunk,
                    "failed",
                    error=error or "transcription failed",
                    attempts=attempts,
                )
                self.reporter.on_chunk_failed(chunk)
                self._pause_at_checkpoint()
                continue
            self._cache_chunk(chunk, result)
            self._record_run_chunk(chunk, "done", result=result)
            results[chunk.id] = result
            # The counter follows the work, so a run that is interrupted
            # reports the chunks it did. The run journal is what the status
            # command reads, and a journal that says nothing was done hides
            # the resumability the run has.
            self._summary.chunks_done = len(results)
            self.reporter.on_chunk(chunk, result)
            self._pause_at_checkpoint()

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
            # A bounded batch leaves a real checkpoint between groups. If all
            # pending chunks were submitted at once, a pause request could not
            # stop later chunks from starting.
            for offset in range(0, len(pending), workers):
                batch = pending[offset : offset + workers]
                futures = {
                    pool.submit(self._transcribe_one, chunk, backend, store, build_request): chunk
                    for chunk in batch
                }
                # The pool only transcribes. Cache writes stay on this thread.
                for future, chunk in futures.items():
                    try:
                        result, error, attempts = future.result()
                    except Exception as exc:
                        log.error("chunk %s failed: %s", chunk.id, exc)
                        self._summary.chunks_failed += 1
                        self._record_run_chunk(
                            chunk,
                            "failed",
                            error=str(exc),
                            attempts=max(1, int(getattr(exc, "attempts", 1) or 1)),
                        )
                        self.reporter.on_chunk_failed(chunk, exc)
                        continue
                    if result is None:
                        self._summary.chunks_failed += 1
                        self._record_run_chunk(
                            chunk,
                            "failed",
                            error=error or "transcription failed",
                            attempts=attempts,
                        )
                        self.reporter.on_chunk_failed(chunk)
                        continue
                    self._cache_chunk(chunk, result)
                    self._record_run_chunk(chunk, "done", result=result)
                    results[chunk.id] = result
                    self._summary.chunks_done = len(results)
                    self.reporter.on_chunk(chunk, result)
                self.store.commit_group()
                self._pause_at_checkpoint()

    def _pause_at_checkpoint(self) -> None:
        """Persist pause state after committed work, then wait for resume."""
        control = self.pause_control
        if control is None or not control.pause_requested:
            return
        self.store.commit_group()
        if self._run_id is not None:
            self.store.set_run_state(self._run_id, JobState.PAUSED)
        if self._run_record is not None:
            self.project.set_run_state(self._run_record, JobState.PAUSED)
        else:
            self.project.state = JobState.PAUSED
            self.project.save()
        self.reporter.on_phase("paused", "waiting at a committed chunk checkpoint")
        if not control.wait_until_resumed():
            raise KeyboardInterrupt
        if self._run_id is not None:
            self.store.set_run_state(self._run_id, JobState.RUNNING)
        if self._run_record is not None:
            self.project.set_run_state(self._run_record, JobState.RUNNING)
        else:
            self.project.state = JobState.RUNNING
            self.project.save()
        self.reporter.on_phase("resume", "continuing from the saved checkpoint")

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

    def _record_run_chunk(
        self,
        chunk: PlannedChunk,
        state: str,
        *,
        result: ChunkResult | None = None,
        error: str = "",
        attempts: int = 1,
    ) -> None:
        if self._run_id is None:
            return
        self.store.record_run_chunk(
            run_id=self._run_id,
            chunk_id=chunk.id,
            start=chunk.core.start,
            end=chunk.core.end,
            state=state,
            result=result,
            error=error,
            attempts=attempts,
        )

    def _transcribe_one(
        self,
        chunk: PlannedChunk,
        backend: Any,
        store: AudioStore,
        build_request: Any,
    ) -> tuple[ChunkResult | None, str | None, int]:
        from lecturetron.backends.base import OutOfMemoryError

        wanted_rate = int(getattr(backend, "sample_rate", store.sample_rate) or store.sample_rate)
        audio = store.slice(chunk.audio, sample_rate=wanted_rate)
        if audio.size == 0:
            log.warning("chunk %s is empty; skipping", chunk.id)
            return None, "audio slice was empty", 0

        if self.settings.runtime.keep_chunks:
            from lecturetron.audio.io import write_wav

            # The chunk sits at the rate of the backend, so the header has to
            # name that rate. A VibeVoice chunk written under a 16 kHz header
            # played at one and a half times the right speed.
            write_wav(self.project.chunk_wav(chunk.id), audio, wanted_rate)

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
            return None, str(exc), max(1, int(getattr(exc, "attempts", 1) or 1))
        except Exception as exc:
            log.error("chunk %s failed: %s", chunk.id, exc)
            self._summary.notes.append(f"{chunk.id}: {exc}")
            return None, str(exc), max(1, int(getattr(exc, "attempts", 1) or 1))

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
            attempts=max(1, int(result.meta.get("attempts", 1) or 1)),
        )
        return out, None, out.attempts

    # -- outputs -----------------------------------------------------------
    def write_transcripts(self, segments: Sequence[Segment]) -> list[Segment]:
        """Write the raw and the final transcript, and return the final one.

        The returned segments carry the Persian normalisation and the LLM
        correction. The exports are written from them, so a file a run
        produces holds the same text as the transcript the run finalises.
        """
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
        return result.segments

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
            captions=self.settings.export,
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
        self._owns_backend = True
        return self._backend

    def _unload_backend(self) -> None:
        """Release the weights and the scratch files of the backend.

        The VibeVoice backend writes a wav per chunk and collects them for
        removal, and the removal ran when the backend was unloaded. Nothing
        called it, so the files stayed in the temp directory for the life of
        the process.
        """
        backend = self._backend
        if backend is None or not self._owns_backend:
            return
        try:
            backend.unload()
        except Exception as exc:  # pragma: no cover - best effort
            log.warning("could not release the backend: %s", exc)

    def _prepared_is_current(self, sources: Sequence[SourceEntry], target: Path) -> bool:
        """Whether the prepared audio still stands for the sources."""
        return _prepared_is_current(sources, target)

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
        # The elapsed time of a failed run comes from the clock the run
        # started on. The process counter measured uptime, and the run
        # journal held a number that meant nothing.
        elapsed = self._summary.elapsed_s
        if not elapsed and self._started_at is not None:
            elapsed = time.perf_counter() - self._started_at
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
# preparation
# ---------------------------------------------------------------------------
def prepare_audio(project: Project, settings: Settings) -> AudioStore:
    """Decode and denoise the sources into the prepared file, and open it.

    A run and the plan view both need the prepared file, and the plan view
    used a plain decode and then recorded the denoise fingerprint. The next
    run reused that file, skipped the denoise stage and read audio that
    carried none. The preparation belongs to one place, so both callers get
    the same file and the fingerprint tells the truth.
    """
    sources = list(project.sources)
    if not sources:
        msg = "project has no audio sources; add one with `lecturetron project add`"
        raise LectureTronError(msg)

    target = project.prepared_audio
    duration = sum(s.duration for s in sources)
    fingerprint = settings.prepare_fingerprint()

    # The plan view prepares the audio on the spot, so a run and a plan
    # can reach the same file at the same time. The lock keeps one of
    # them waiting.
    with prepare_lock(project.root):
        reusable = (
            target.is_file()
            and project.prepare_fingerprint == fingerprint
            and _prepared_is_current(sources, target)
        )
        if reusable:
            log.info("reusing prepared audio %s", target.name)
            return AudioStore(target, sample_rate=settings.audio.target_sample_rate)

        if target.is_file():
            log.info(
                "re-preparing %s: prepare settings changed or sources are newer",
                target.name,
            )
        if len(sources) == 1 and not settings.denoise.active:
            decoded = decode_to_wav(
                sources[0].resolved,
                target,
                sample_rate=settings.audio.target_sample_rate,
                channels=settings.audio.channels,
                ffmpeg_binary=settings.audio.ffmpeg_binary,
            )
            store = AudioStore(decoded, sample_rate=settings.audio.target_sample_rate)
        else:
            store = _prepare_with_denoise(sources, target, duration, settings)
        project.prepare_fingerprint = fingerprint
        project.save()
        return store


def _prepare_with_denoise(
    sources: Sequence[SourceEntry], target: Path, total_duration: float, settings: Settings
) -> AudioStore:
    """Decode every source, denoise it, and join the result."""
    rate = settings.audio.target_sample_rate
    processor = AudioProcessor(rate, settings.denoise)
    writer = _StreamingWavWriter(target, rate, subtype=settings.audio.wav_subtype)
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
                channels=settings.audio.channels,
                ffmpeg_binary=settings.audio.ffmpeg_binary,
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

    store = AudioStore(target, sample_rate=rate)
    if abs(store.duration - total_duration) > 1.0:
        log.info(
            "denoise/join changed duration: %.1fs source -> %.1fs prepared",
            total_duration,
            store.duration,
        )
    return store


def _prepared_is_current(sources: Sequence[SourceEntry], target: Path) -> bool:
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
    materialized = [
        segment.model_copy(update={"id": stable_segment_id(segment, index)})
        for index, segment in enumerate(segments)
    ]
    payload = {
        "meta": meta or {},
        "generated_at": utcnow(),
        "segments": [s.model_dump(mode="json", exclude_none=True) for s in materialized],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info("wrote %s (%s segments)", path.name, len(materialized))
    return path
