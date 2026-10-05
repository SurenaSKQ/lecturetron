"""Word-timing helpers shared by the merger and the exporters.

These live in ``transcribe`` rather than in a backend because they are pure
functions over a :class:`~lecturetron.types.Segment`. ``export`` needs the
segment-to-words direction, and reaching into ``backends`` for it inverted the
dependency arrows in ``docs/architecture.md``.
"""

from __future__ import annotations

from lecturetron.types import Segment, Word

__all__ = ["estimated_words"]


def estimated_words(segment: Segment) -> list[Word]:
    """Word timings for a segment that has none, distributed by character count.

    VibeVoice emits utterance-level ``Start``/``End`` only. A 40-character
    utterance rendered as one caption is unreadable, so the exporter needs
    *some* internal boundaries. Weighting by character count is an estimate, not
    a measurement, and the caller marks the result as such.
    """
    text = segment.text.strip()
    if not text or segment.end <= segment.start:
        return []
    tokens = text.split()
    if len(tokens) < 2:
        return []

    weights = [max(1, len(token)) for token in tokens]
    total = float(sum(weights))
    span = segment.end - segment.start
    words: list[Word] = []
    cursor = segment.start
    for token, weight in zip(tokens, weights, strict=True):
        duration = span * weight / total
        words.append(Word(start=cursor, end=cursor + duration, word=token))
        cursor += duration
    return words
