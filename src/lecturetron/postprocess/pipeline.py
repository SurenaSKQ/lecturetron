"""Post-processing pipeline: normalize -> filter -> reflow -> optional LLM."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from lecturetron.config.settings import LLMConfig, PostprocessConfig, Settings
from lecturetron.logging_setup import get_logger
from lecturetron.postprocess.llm import CorrectionResult
from lecturetron.postprocess.persian import PersianNormalizer, reflow_segments
from lecturetron.transcribe.merge import reassign_ids
from lecturetron.types import Segment

__all__ = ["PostProcessResult", "PostProcessor"]

log = get_logger(__name__)


@dataclass(slots=True)
class PostProcessResult:
    segments: list[Segment]
    dropped: int = 0
    llm_applied: bool = False
    llm_alignment: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        bits = [f"{len(self.segments)} segments"]
        if self.dropped:
            bits.append(f"{self.dropped} dropped")
        if self.llm_applied:
            bits.append(f"llm corrected (align {self.llm_alignment:.2f})")
        return ", ".join(bits)


class PostProcessor:
    """Runs every enabled stage in order and reports what changed."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.cfg: PostprocessConfig = settings.postprocess
        self.llm_cfg: LLMConfig = settings.llm
        self.normalizer = PersianNormalizer(self.cfg)
        self._client: Any = None

    def run(
        self,
        segments: Sequence[Segment],
        *,
        audio_blocks: Sequence[tuple[float, bytes]] | None = None,
    ) -> PostProcessResult:
        current = list(segments)
        before = len(current)

        if not self.cfg.enabled:
            return PostProcessResult(segments=reassign_ids(current))

        current = self.normalizer.process(current)
        dropped = before - len(current)

        if self.llm_cfg.active:
            current, applied, alignment = self._run_llm(current, audio_blocks)
        else:
            applied, alignment = False, 0.0

        if self.cfg.sentence_split:
            current = reflow_segments(current, max_chars=self.cfg.sentence_max_chars)

        current = reassign_ids(current)
        return PostProcessResult(
            segments=current,
            dropped=dropped,
            llm_applied=applied,
            llm_alignment=alignment,
            meta={"persian_ratio": self._persian_ratio(current)},
        )

    # -- internals ---------------------------------------------------------
    def _run_llm(
        self,
        segments: list[Segment],
        audio_blocks: Sequence[tuple[float, bytes]] | None,
    ) -> tuple[list[Segment], bool, float]:
        try:
            client = self._ensure_client()
        except Exception as exc:
            log.warning("LLM post-processing unavailable: %s", exc)
            return segments, False, 0.0

        from lecturetron.postprocess.llm import MultimodalCorrector, TextCorrector

        try:
            result: CorrectionResult
            if self.llm_cfg.role == "multimodal":
                if not audio_blocks:
                    log.warning("multimodal correction requested but no audio blocks were provided")
                    return segments, False, 0.0
                result = MultimodalCorrector(client, self.llm_cfg, self.cfg).run(
                    segments, list(audio_blocks)
                )
            else:
                result = TextCorrector(client, self.llm_cfg, self.cfg).run(segments)
        except Exception as exc:
            log.warning("LLM correction failed: %s; keeping the ASR draft", exc)
            return segments, False, 0.0

        return result.segments, result.applied, result.alignment

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        from lecturetron.postprocess.llm import OpenAICompatClient

        self._client = OpenAICompatClient(self.llm_cfg, timeout_s=self.llm_cfg.request_timeout_s)
        return self._client

    def _persian_ratio(self, segments: Sequence[Segment]) -> float:
        from lecturetron.postprocess.persian import persian_ratio

        text = " ".join(s.text for s in segments[:200])
        return round(persian_ratio(text), 3)
