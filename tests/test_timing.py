"""Estimated word timings for engines that report utterance boundaries only.

These moved out of ``tests/test_vibevoice.py`` when ``estimated_words`` moved from
``backends/vibevoice.py`` to ``transcribe/timing.py``: it is a pure function over a
``Segment`` with no backend-specific behaviour, and ``export`` was reaching into
``backends`` for it.
"""

from __future__ import annotations

import itertools

import pytest

from lecturetron.transcribe.timing import estimated_words
from lecturetron.types import Segment


def test_estimated_words_are_monotonic_and_in_bounds() -> None:
    segment = Segment(
        start=10.0,
        end=14.0,
        text="این یک متن آزمایشی نسبتاً طولانی است",
    )
    words = estimated_words(segment)
    assert len(words) == 7
    assert words[0].start == pytest.approx(10.0)
    assert words[-1].end == pytest.approx(14.0, abs=1e-6)
    for a, b in itertools.pairwise(words):
        assert b.start >= a.end - 1e-9


def test_estimated_words_preserve_the_text() -> None:
    segment = Segment(start=0.0, end=6.0, text="سلام دنیای زیبا")
    assert " ".join(w.word for w in estimated_words(segment)) == segment.text


def test_estimated_words_weight_by_length() -> None:
    segment = Segment(start=0.0, end=4.0, text="a bbbbbb")
    words = estimated_words(segment)
    assert words[0].duration < words[1].duration


def test_a_single_word_gets_no_estimate() -> None:
    assert estimated_words(Segment(start=0.0, end=1.0, text="سلام")) == []


def test_empty_or_degenerate_segments_get_no_estimate() -> None:
    assert estimated_words(Segment(start=0.0, end=0.0, text="a b")) == []
    assert estimated_words(Segment(start=1.0, end=0.0, text="a b")) == []
    assert estimated_words(Segment(start=0.0, end=1.0, text="   ")) == []
