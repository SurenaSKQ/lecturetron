"""Chunk planner - the piece that makes multi-hour input tractable.

Rules, in priority order:

1. Never cut through a detected speech region when a silence gap is nearby.
2. Grow each chunk towards ``target_seconds``; hard-cap at ``max_seconds`` (also
   the model's per-forward window).
3. Skip silence entirely when it is long enough to be worth its own skip, unless
   ``keep_silence_chunks`` is set.
4. Pad every chunk with ``context_before/after`` seconds of real audio so the
   model has acoustic warm-up. That padding *is* the overlap that
   :mod:`lecturetron.transcribe.merge` later de-duplicates.

The plan is deterministic: same audio digest + same config => same chunk ids, so
an interrupted run resumes exactly where it stopped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from lecturetron.audio.vad import SpeechRegion, VADResult, merge_regions
from lecturetron.config.settings import ChunkingConfig
from lecturetron.errors import ChunkPlanError
from lecturetron.logging_setup import get_logger
from lecturetron.types import ChunkKind, ChunkPlan, PlannedChunk, TimeSpan, digest_of

__all__ = ["ChunkPlanner", "plan_chunks"]

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ChunkPlanner:
    cfg: ChunkingConfig
    source_digest: str = ""

    def plan(self, vad: VADResult, total_duration: float) -> ChunkPlan:
        self.cfg.validate_span()
        if total_duration <= 0:
            msg = "cannot plan chunks for empty audio"
            raise ChunkPlanError(msg)

        regions = self._usable_regions(vad, total_duration)
        if not regions:
            log.warning("VAD found no speech; falling back to a uniform grid")
            regions = self._uniform_grid(total_duration)

        cores = self._build_cores(regions, total_duration)
        cores = self._enforce_max_length(cores)

        chunks = self._assemble(cores, total_duration)
        if not chunks:
            msg = "chunk planner produced an empty plan"
            raise ChunkPlanError(msg)

        speech_ratio = vad.coverage(0.0, total_duration) if vad.regions else 1.0
        fingerprint = digest_of(
            self.source_digest,
            self.cfg.model_dump(mode="json"),
            [(c.core.start, c.core.end) for c in chunks],
        )
        return ChunkPlan(
            chunks=tuple(chunks),
            source_digest=self.source_digest,
            fingerprint=fingerprint,
            speech_ratio=speech_ratio,
        )

    # -- steps -------------------------------------------------------------
    def _usable_regions(self, vad: VADResult, total_duration: float) -> list[SpeechRegion]:
        if not vad.regions:
            return []
        regions = merge_regions(
            vad.regions,
            min_gap=0.0,
            pad=0.0,
        )
        clipped: list[SpeechRegion] = []
        for region in regions:
            start = max(0.0, min(region.start, total_duration))
            end = max(start, min(region.end, total_duration))
            if end - start > 1e-3:
                clipped.append(SpeechRegion(start, end, region.confidence))
        if not self.cfg.keep_silence_chunks:
            clipped = [r for r in clipped if r.duration > 0.05]
        return clipped

    def _uniform_grid(self, total_duration: float) -> list[SpeechRegion]:
        step = self.cfg.target_seconds
        regions: list[SpeechRegion] = []
        pos = 0.0
        while pos < total_duration:
            regions.append(SpeechRegion(pos, min(pos + step, total_duration)))
            pos += step
        return regions

    def _build_cores(
        self, regions: Sequence[SpeechRegion], total_duration: float
    ) -> list[TimeSpan]:
        """Greedily pack speech regions into chunks close to ``target_seconds``."""
        target = self.cfg.target_seconds
        gap_budget = self.cfg.max_gap_seconds
        cores: list[TimeSpan] = []

        cur_start: float | None = None
        cur_end = 0.0

        def flush() -> None:
            nonlocal cur_start, cur_end
            if cur_start is not None and cur_end > cur_start:
                cores.append(TimeSpan(cur_start, cur_end))
            cur_start = None
            cur_end = 0.0

        for region in regions:
            if cur_start is not None:
                gap = region.start - cur_end
                grown = region.end - cur_start
                fits = grown <= self.cfg.max_seconds
                close_gap = self.cfg.align_to_silence and gap <= gap_budget
                if not (fits and close_gap):
                    flush()
            if cur_start is None:
                cur_start, cur_end = region.start, region.end
            else:
                cur_end = region.end

            if cur_end - cur_start >= target:
                flush()

        flush()

        # A trailing long silence should not be glued onto the last chunk.
        if cores and total_duration - cores[-1].end > self.cfg.max_gap_seconds:
            cores[-1] = TimeSpan(cores[-1].start, cores[-1].end)

        cores = self._pad_cores(cores, total_duration)
        return cores

    def _pad_cores(self, cores: list[TimeSpan], total_duration: float) -> list[TimeSpan]:
        """Give each core a little breathing room so words are not clipped."""
        pad = self.cfg.vad.speech_pad_ms / 1000.0
        if pad <= 0:
            return cores
        return [TimeSpan(max(0.0, c.start - pad), min(total_duration, c.end + pad)) for c in cores]

    def _enforce_max_length(self, cores: list[TimeSpan]) -> list[TimeSpan]:
        """Split any core longer than ``max_seconds`` into equal pieces."""
        max_len = self.cfg.max_seconds
        if max_len <= 0:
            return cores
        out: list[TimeSpan] = []
        for core in cores:
            if core.duration <= max_len + 1e-6:
                out.append(core)
                continue
            pieces = max(1, int(core.duration // max_len) + (1 if core.duration % max_len else 0))
            step = core.duration / pieces
            for i in range(pieces):
                out.append(TimeSpan(core.start + i * step, core.start + (i + 1) * step))
        return out

    def _assemble(self, cores: list[TimeSpan], total_duration: float) -> list[PlannedChunk]:
        before = self.cfg.context_before
        after = self.cfg.context_after
        count = len(cores)
        chunks: list[PlannedChunk] = []

        for index, core in enumerate(cores):
            kind = _kind_for(index, count)
            prev_core = cores[index - 1] if index > 0 else None
            next_core = cores[index + 1] if index < count - 1 else None

            # Deliberately reach *into* the neighbour's core (up to half of it):
            # this is the acoustic context that keeps the first and last words
            # from being clipped, and the overlap the merger de-duplicates.
            left_pad = min(before, prev_core.duration * 0.5) if prev_core else 0.0
            right_pad = min(after, next_core.duration * 0.5) if next_core else 0.0

            audio = TimeSpan(
                max(0.0, core.start - left_pad),
                min(total_duration, core.end + right_pad),
            )
            chunk_id = f"c{index:05d}-{digest_of(self.source_digest, core.start, core.end)}"
            chunks.append(
                PlannedChunk(
                    index=index,
                    id=chunk_id,
                    kind=kind,
                    core=core,
                    audio=audio,
                    overlap_before=round(core.start - audio.start, 4),
                    overlap_after=round(audio.end - core.end, 4),
                    speech_ratio=0.0,
                )
            )
        return chunks


def _kind_for(index: int, count: int) -> ChunkKind:
    if count == 1:
        return ChunkKind.ONLY
    if index == 0:
        return ChunkKind.FIRST
    if index == count - 1:
        return ChunkKind.LAST
    return ChunkKind.MIDDLE


def plan_chunks(
    vad: VADResult,
    cfg: ChunkingConfig,
    total_duration: float,
    source_digest: str = "",
) -> ChunkPlan:
    """Functional wrapper around :class:`ChunkPlanner`."""
    return ChunkPlanner(cfg=cfg, source_digest=source_digest).plan(vad, total_duration)
