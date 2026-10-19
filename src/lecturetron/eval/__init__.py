"""Evaluation of a transcription against a hand-corrected reference.

The corpus lives outside the repository, because the audio and the reference
transcript of a real lecture do not belong in it. The manifest describes the
corpus, and this package reads it and scores a hypothesis against it.
"""

from __future__ import annotations

from lecturetron.eval.cer import CerScore, character_error_rate, normalize_for_scoring
from lecturetron.eval.dataset import EvalItem, EvalSet, load_eval_set, read_reference

__all__ = [
    "CerScore",
    "EvalItem",
    "EvalSet",
    "character_error_rate",
    "load_eval_set",
    "normalize_for_scoring",
    "read_reference",
]
