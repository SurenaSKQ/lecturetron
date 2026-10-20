"""Word-timing helpers shared by the merger and the exporters.

These live in transcribe rather than in a backend because they are pure
functions over a lecturetron.types.Segment. export needs the
segment-to-words direction, and reaching into backends for it inverted the
dependency arrows in docs/architecture.txt.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from lecturetron.types import Segment, Word

__all__ = ["estimated_words", "join_words", "words_to_text"]

#: Marks that take no space before them.
_NO_SPACE_BEFORE = frozenset("،؛؟!.,:;)]}»…%")
#: Marks that take no space after them.
_NO_SPACE_AFTER = frozenset("([{«")


def estimated_words(segment: Segment) -> list[Word]:
    """Word timings for a segment that has none, distributed by character count.

    VibeVoice emits utterance-level Start/End only. One caption for a
    40-character utterance is unreadable, so the exporter needs internal
    boundaries. Character-count weighting is an estimate rather than a
    measurement, and the caller marks the result as such.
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


def join_words(tokens: Iterable[str]) -> str:
    """Join word tokens into one line of text.

    A Persian comma takes no space before it, and the closing marks of every
    script behave the same way. Joining with plain spaces puts one there, so a
    caption reads "خوبم ، بله" where the prose reads "خوبم، بله", and the two
    spell the same line differently.
    """
    parts: list[str] = []
    for raw in tokens:
        token = raw.strip()
        if not token:
            continue
        if parts:
            previous = parts[-1]
            if token[0] in _NO_SPACE_BEFORE or previous[-1] in _NO_SPACE_AFTER:
                parts[-1] = previous + token
                continue
        parts.append(token)
    return " ".join(parts)


def words_to_text(words: Sequence[Word]) -> str:
    """The text a word list spells out.

    The exporters caption from the words and the text formats print the text,
    so one rule builds both and the two never disagree.
    """
    return join_words(word.word for word in words)
