"""Transcription stage: request building and chunk merging."""

from __future__ import annotations

from lecturetron.transcribe.merge import (
    MergeReport,
    compare_key,
    merge_chunk_results,
    reassign_ids,
    segments_from_words,
)
from lecturetron.transcribe.request import build_request, prompt_for_language
from lecturetron.transcribe.timing import estimated_words

__all__ = [
    "MergeReport",
    "build_request",
    "compare_key",
    "estimated_words",
    "merge_chunk_results",
    "prompt_for_language",
    "reassign_ids",
    "segments_from_words",
]
