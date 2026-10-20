"""Chunk planner - the piece that makes multi-hour input tractable.

Rules, in priority order:

1. Never cut through a detected speech region when a silence gap is nearby.
2. Grow each chunk towards target_seconds, hard-capped at max_seconds (also the
   model's per-forward window).
3. Skip silence entirely when it is long enough to be worth its own skip, unless
   keep_silence_chunks is set.
4. Pad every chunk with context_before/context_after seconds of real audio so the
   model has acoustic warm-up. That padding is the overlap that
   lecturetron.transcribe.merge later de-duplicates.

The plan is deterministic: same audio digest + same config => same chunk ids, so
an interrupted run resumes exactly where it stopped.
"""

from __future__ import annotations

import math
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
    """Turns speech regions into transcript work items for a specific backend.

    window_seconds is the backend's ceiling, taken from its capabilities. It
    overrides chunking.max_seconds because the two answer different questions:
    the config sets how long we want a chunk, the backend caps how long one may
    be.

    When the backend takes the whole recording in one call and single_pass is
    allowed, the plan becomes a single kind="only" chunk with no padding. That
    is the VibeVoice case: 60 minutes in one pass leaves no chunk seams, no
    overlap to de-duplicate, and one coherent speaker track.
    """

    cfg: ChunkingConfig
    source_digest: str = ""
    window_seconds: float | None = None
    single_pass: bool = True

    @property
    def _pad_allowance(self) -> float:
        """Worst-case context padding a chunk can pick up from its neighbours.

        A middle chunk may reach context_before to the left and context_after to
        the right. The window limit applies to the audio we send, so the core
        budget has to give this much back or the backend rejects the call.
        """
        return max(0.0, self.cfg.context_before) + max(0.0, self.cfg.context_after)

    @property
    def effective_max(self) -> float:
        """Longest core we choose to emit, constrained by config and window."""
        ceiling = self.cfg.max_seconds
        if self.window_seconds and self.window_seconds > 0:
            ceiling = min(ceiling, self.window_seconds - self._pad_allowance)
        return max(1.0, ceiling)

    @property
    def backend_window(self) -> float:
        """Longest audio the backend accepts in one call.

        Deliberately not min'd with cfg.max_seconds: a 60-minute-capable model
        still gets offered the whole lecture, which is the point of it.
        chunking.max_seconds bounds chunked mode, not single pass.
        """
        return float(self.window_seconds or self.cfg.max_seconds)

    def plan(
        self,
        vad: VADResult,
        total_duration: float,
        *,
        allow_single_pass: bool | None = None,
    ) -> ChunkPlan:
        self.cfg.validate_span()
        if total_duration <= 0:
            msg = "cannot plan chunks for empty audio"
            raise ChunkPlanError(msg)

        window = self.backend_window
        single_ok = self.single_pass if allow_single_pass is None else allow_single_pass

        if single_ok and total_duration <= window:
            return self._single_pass_plan(total_duration, window, vad.coverage(0.0, total_duration))

        regions = self._usable_regions(vad, total_duration)
        if not regions:
            log.warning("VAD found no speech; falling back to a uniform grid")
            regions = self._uniform_grid(total_duration, self.effective_max)

        cores = self._build_cores(regions, total_duration, self.effective_max)
        cores = self._enforce_max_length(cores, self.effective_max)
        cores = self._pad_cores(cores, total_duration)

        chunks = self._assemble(cores, total_duration, vad)
        if not chunks:
            msg = "chunk planner produced an empty plan"
            raise ChunkPlanError(msg)

        # A plan with no VAD regions is a uniform grid over whatever the VAD
        # rejected, so the honest ratio is 0.0. The old code reported 1.0 for
        # exactly the case where nothing was detected.
        speech_ratio = vad.coverage(0.0, total_duration)
        fingerprint = digest_of(
            self.source_digest,
            self.cfg.model_dump(mode="json", exclude={"overlap_dedup_tokens", "parallel_chunks"}),
            window,
            [(c.core.start, c.core.end) for c in chunks],
        )
        return ChunkPlan(
            chunks=tuple(chunks),
            source_digest=self.source_digest,
            fingerprint=fingerprint,
            speech_ratio=speech_ratio,
        )

    def _single_pass_plan(
        self, total_duration: float, window: float, speech_ratio: float = 0.0
    ) -> ChunkPlan:
        """One chunk covering everything: no padding, no seams."""
        span = TimeSpan(0.0, min(total_duration, window))
        chunk = PlannedChunk(
            index=0,
            id=f"c00000-{digest_of(self.source_digest, 'single', span.start, span.end)}",
            kind=ChunkKind.ONLY,
            core=span,
            audio=span,
            overlap_before=0.0,
            overlap_after=0.0,
            speech_ratio=speech_ratio,
        )
        log.info(
            "single-pass plan: one chunk of %.1f min (backend accepts %.1f min per call)",
            span.duration / 60.0,
            window / 60.0,
        )
        return ChunkPlan(
            chunks=(chunk,),
            source_digest=self.source_digest,
            fingerprint=digest_of(self.source_digest, "single-pass", span.start, span.end, window),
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
        # A region of fifty milliseconds or less is a click, not a word.
        clipped = [r for r in clipped if r.duration > 0.05]
        return clipped

    def _uniform_grid(self, total_duration: float, window: float) -> list[SpeechRegion]:
        step = min(self.cfg.target_seconds, window)
        regions: list[SpeechRegion] = []
        pos = 0.0
        while pos < total_duration:
            regions.append(SpeechRegion(pos, min(pos + step, total_duration)))
            pos += step
        return regions

    def _build_cores(
        self, regions: Sequence[SpeechRegion], total_duration: float, window: float
    ) -> list[TimeSpan]:
        """Greedily pack speech regions into chunks close to target_seconds."""
        target = min(self.cfg.target_seconds, window)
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
                fits = grown <= window
                close_gap = self.cfg.align_to_silence and gap <= gap_budget
                if not (fits and close_gap):
                    if self.cfg.keep_silence_chunks and gap > gap_budget:
                        # The silence gets a chunk of its own, so the model
                        # hears it and the transcript covers the whole
                        # recording. The flag used to keep the short regions
                        # instead, and the documentation promised this.
                        # The end of the speech comes first, because flush
                        # clears it.
                        end = cur_end
                        flush()
                        cores.append(TimeSpan(end, region.start))
                    else:
                        flush()
            if cur_start is None:
                cur_start, cur_end = region.start, region.end
            else:
                cur_end = region.end

            if cur_end - cur_start >= target:
                flush()

        flush()

        # Trailing silence needs no trim: a core is built from speech regions, so
        # the last one already ends where speech stopped. Only the uniform-grid
        # fallback reaches total_duration, and it has no region data to trim
        # against. An earlier version of this block rebuilt the span from its own
        # fields, which was an identity that silently did nothing.

        return self._apply_minimum_length(cores, window)

    def _apply_minimum_length(self, cores: list[TimeSpan], window: float) -> list[TimeSpan]:
        """Fold a core shorter than min_seconds into its neighbour.

        A short speech region produces a short core, and a two second chunk
        costs a full decode for two seconds of text. The floor keeps the
        chunks worth decoding. A merge that would pass the window is refused,
        because the window is the hard limit.
        """
        floor = self.cfg.min_seconds
        if floor <= 0 or len(cores) < 2:
            return cores

        out: list[TimeSpan] = []
        index = 0
        while index < len(cores):
            core = cores[index]
            if core.duration >= floor:
                out.append(core)
                index += 1
                continue
            if out:
                merged = TimeSpan(out[-1].start, core.end)
                if merged.duration <= window + 1e-6:
                    out[-1] = merged
                    index += 1
                    continue
            if index + 1 < len(cores):
                following = cores[index + 1]
                merged = TimeSpan(core.start, following.end)
                if merged.duration <= window + 1e-6:
                    out.append(merged)
                    index += 2
                    continue
            out.append(core)
            index += 1
        return out

    def _pad_cores(self, cores: list[TimeSpan], total_duration: float) -> list[TimeSpan]:
        """Pad into silence without overlapping another core or exceeding the window."""
        pad = self.cfg.vad.speech_pad_ms / 1000.0
        if pad <= 0 or not cores:
            return cores
        out: list[TimeSpan] = []
        for index, core in enumerate(cores):
            room = max(0.0, self.effective_max - core.duration)
            start = max(out[-1].end if out else 0.0, core.start - min(pad, room))
            room -= core.start - start
            end = min(
                cores[index + 1].start if index + 1 < len(cores) else total_duration,
                core.end + min(pad, room),
            )
            out.append(TimeSpan(start, end))
        return out

    def _enforce_max_length(self, cores: list[TimeSpan], window: float) -> list[TimeSpan]:
        """Split any core longer than the backend window into equal pieces."""
        max_len = window
        if max_len <= 0:
            return cores
        out: list[TimeSpan] = []
        for core in cores:
            if core.duration <= max_len + 1e-6:
                out.append(core)
                continue
            # The ceiling of the division, and not a floor. A duration a
            # hair over a multiple produced three pieces instead of two.
            pieces = max(1, math.ceil(core.duration / max_len - 1e-9))
            step = core.duration / pieces
            for i in range(pieces):
                out.append(TimeSpan(core.start + i * step, core.start + (i + 1) * step))
        return out

    def _assemble(
        self, cores: list[TimeSpan], total_duration: float, vad: VADResult
    ) -> list[PlannedChunk]:
        before = self.cfg.context_before
        after = self.cfg.context_after
        count = len(cores)
        chunks: list[PlannedChunk] = []

        for index, core in enumerate(cores):
            kind = _kind_for(index, count)
            prev_core = cores[index - 1] if index > 0 else None
            next_core = cores[index + 1] if index < count - 1 else None

            # Deliberately reach into the neighbour's core, up to half of it: this
            # is the acoustic context that keeps the first and last words from
            # being clipped, and the overlap the merger de-duplicates.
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
                    speech_ratio=vad.coverage(audio.start, audio.end),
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
    """Functional wrapper around ChunkPlanner."""
    return ChunkPlanner(cfg=cfg, source_digest=source_digest).plan(vad, total_duration)
