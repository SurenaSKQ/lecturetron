"""Post-processing: Persian normalization, cleanup, optional LLM correction."""

from __future__ import annotations

from lecturetron.postprocess.llm import (
    CorrectionResult,
    LLMClient,
    MultimodalCorrector,
    OpenAICompatClient,
    TextCorrector,
    realign_segments,
)
from lecturetron.postprocess.persian import (
    PersianNormalizer,
    is_persian,
    normalize_digits,
    normalize_letters,
    persian_ratio,
    reflow_segments,
    split_sentences,
    strip_tatweel,
)
from lecturetron.postprocess.pipeline import PostProcessor, PostProcessResult

__all__ = [
    "CorrectionResult",
    "LLMClient",
    "MultimodalCorrector",
    "OpenAICompatClient",
    "PersianNormalizer",
    "PostProcessResult",
    "PostProcessor",
    "TextCorrector",
    "is_persian",
    "normalize_digits",
    "normalize_letters",
    "persian_ratio",
    "realign_segments",
    "reflow_segments",
    "split_sentences",
    "strip_tatweel",
]
