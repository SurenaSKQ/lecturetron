"""The graphical views: the transcript and the chunk timeline.

The window draws these instead of printing the transcript and the plan,
so the tests here check that the data the pipeline computed reaches the
reader: the word probabilities, the confidences and the chunk spans.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PyQt6", reason="the GUI needs `pip install 'lecturetron[gui]'`")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from lecturetron.gui.views import (
    ChunkGrid,
    TranscriptModel,
    TranscriptView,
    segment_is_doubtful,
    segment_tooltip,
    word_spans,
)
from lecturetron.types import ChunkKind, ChunkPlan, PlannedChunk, Segment, TimeSpan, Word


@pytest.fixture(scope="session")
def qt_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _segment(
    text: str,
    *,
    start: float = 0.0,
    end: float = 5.0,
    words: list[Word] | None = None,
    confidence: float | None = None,
    speaker: str | None = None,
    flags: list[str] | None = None,
) -> Segment:
    return Segment(
        start=start,
        end=end,
        text=text,
        words=words or [],
        confidence=confidence,
        speaker=speaker,
        flags=flags or [],
    )


def _word(word: str, probability: float | None, start: float = 0.0, end: float = 1.0) -> Word:
    return Word(start=start, end=end, word=word, probability=probability)


# ---------------------------------------------------------------------------
# the word spans
# ---------------------------------------------------------------------------
def test_the_words_are_matched_into_the_text() -> None:
    """The words are bare tokens and the text is a finished sentence."""
    segment = _segment(
        "این یک جمله است",
        words=[
            _word("این", 0.9, 0.0, 0.4),
            _word("یک", 0.8, 0.4, 0.8),
            _word("جمله", 0.3, 0.8, 1.4),
            _word("است", 0.7, 1.4, 1.8),
        ],
    )
    spans = word_spans(segment)
    assert [(start, end) for start, end, _p in spans] == [(0, 3), (4, 6), (7, 11), (12, 15)]
    assert spans[2][2] == 0.3


def test_a_word_that_is_not_in_the_text_is_skipped() -> None:
    """A tint on the wrong word is worse than no tint."""
    segment = _segment("این یک جمله است", words=[_word("نیست", 0.1), _word("است", 0.9)])
    spans = word_spans(segment)
    assert len(spans) == 1
    assert spans[0][0] == 12


def test_a_word_without_a_probability_is_not_tinted() -> None:
    segment = _segment("سلام دنیا", words=[_word("سلام", None), _word("دنیا", 0.9)])
    assert len(word_spans(segment)) == 1


def test_a_segment_without_words_has_no_spans() -> None:
    assert word_spans(_segment("سلام")) == []


# ---------------------------------------------------------------------------
# the doubt
# ---------------------------------------------------------------------------
def test_a_low_confidence_segment_is_doubtful() -> None:
    assert segment_is_doubtful(_segment("سلام", confidence=0.2))
    assert not segment_is_doubtful(_segment("سلام", confidence=0.9))


def test_a_doubtful_word_makes_the_segment_doubtful() -> None:
    segment = _segment("سلام", words=[_word("سلام", 0.1)])
    assert segment_is_doubtful(segment)
    assert not segment_is_doubtful(_segment("سلام", words=[_word("سلام", 0.9)]))


def test_a_segment_without_any_confidence_is_not_doubtful() -> None:
    assert not segment_is_doubtful(_segment("سلام"))


def test_the_tooltip_carries_the_facts() -> None:
    segment = _segment(
        "سلام دنیا",
        start=61.0,
        end=65.0,
        words=[_word("سلام", 0.2), _word("دنیا", 0.9)],
        confidence=0.42,
        speaker="گوینده ۱",
        flags=["hallucination"],
    )
    tip = segment_tooltip(segment)
    assert "1m01s" in tip
    assert "confidence: 42%" in tip
    assert "speaker: گوینده ۱" in tip
    assert "1 doubtful" in tip
    assert "flags: hallucination" in tip


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------
def test_the_model_holds_the_segments(qt_app) -> None:
    model = TranscriptModel()
    model.set_segments([_segment("اول"), _segment("دوم")])
    assert model.rowCount() == 2
    index = model.index(1, 0)
    assert model.data(index, Qt.ItemDataRole.DisplayRole) == "دوم"
    assert model.data(index, TranscriptModel.SeekRole) == 0.0


def test_the_model_filters_on_the_query(qt_app) -> None:
    model = TranscriptModel()
    model.set_segments([_segment("سیب"), _segment("پرتقال"), _segment("سیب رنگی")])
    model.set_query("سیب")
    assert model.rowCount() == 2
    model.set_query("پرتقال")
    assert model.rowCount() == 1
    model.set_query("")
    assert model.rowCount() == 3


def test_the_model_reports_how_many_it_holds(qt_app) -> None:
    model = TranscriptModel()
    model.set_segments([_segment("سیب"), _segment("پرتقال")])
    assert model.total == 2
    model.set_query("سیب")
    assert model.total == 2
    assert model.rowCount() == 1


def test_an_out_of_range_row_has_no_segment(qt_app) -> None:
    model = TranscriptModel()
    model.set_segments([_segment("سیب")])
    assert model.segment_at(5) is None
    assert model.segment_at(0) is not None


# ---------------------------------------------------------------------------
# the transcript view
# ---------------------------------------------------------------------------
def test_the_view_shows_the_segments(qt_app) -> None:
    view = TranscriptView()
    view.set_segments([_segment("اول"), _segment("دوم")])
    assert view.model.rowCount() == 2
    assert view.count.text() == "2 segment(s)"


def test_the_view_reports_how_much_the_search_narrowed_it(qt_app) -> None:
    view = TranscriptView()
    view.set_segments([_segment("سیب"), _segment("پرتقال")])
    view.search.setText("سیب")
    assert view.model.rowCount() == 1
    assert view.count.text() == "1 of 2"


def test_the_view_reports_the_time_of_a_picked_segment(qt_app) -> None:
    view = TranscriptView()
    view.set_segments([_segment("اول", start=12.5), _segment("دوم", start=30.0)])
    seen: list[float] = []
    view.seekRequested.connect(seen.append)
    view._on_activated(view.model.index(1, 0))
    assert seen == [30.0]


def test_the_view_hands_over_the_selected_text(qt_app) -> None:
    view = TranscriptView()
    view.set_segments([_segment("اول"), _segment("دوم")])
    view.list.setCurrentIndex(view.model.index(0, 0))
    view.list.selectionModel().select(
        view.model.index(0, 0),
        view.list.selectionModel().SelectionFlag.Select,
    )
    assert view.selected_text() == "اول"
    assert view.selected_time() == 0.0


def test_the_view_with_nothing_selected_reports_no_time(qt_app) -> None:
    view = TranscriptView()
    view.set_segments([_segment("اول")])
    assert view.selected_time() is None
    assert view.selected_text() == ""


# ---------------------------------------------------------------------------
# the chunk grid
# ---------------------------------------------------------------------------
def _plan(chunks: list[PlannedChunk], speech_ratio: float = 0.8) -> ChunkPlan:
    return ChunkPlan(chunks=tuple(chunks), speech_ratio=speech_ratio, fingerprint="abc123")


def _chunk(index: int, start: float, end: float, speech_ratio: float = 0.8) -> PlannedChunk:
    return PlannedChunk(
        index=index,
        id=f"chunk-{index}",
        kind=ChunkKind.MIDDLE,
        core=TimeSpan(start, end),
        audio=TimeSpan(max(0.0, start - 1.0), end + 1.0),
        overlap_before=1.0,
        overlap_after=1.0,
        speech_ratio=speech_ratio,
    )


def test_the_grid_holds_the_plan(qt_app) -> None:
    grid = ChunkGrid()
    grid.set_plan(_plan([_chunk(0, 0.0, 30.0), _chunk(1, 30.0, 60.0)]), 60.0)
    assert grid.chunk_count == 2


def test_the_grid_finds_the_chunk_under_the_pointer(qt_app) -> None:
    grid = ChunkGrid()
    grid.set_plan(_plan([_chunk(0, 0.0, 30.0), _chunk(1, 30.0, 60.0)]), 60.0)
    grid.resize(600, 120)
    first_left, first_right = grid.chunk_span(0)
    second_left, second_right = grid.chunk_span(1)
    assert first_left < first_right <= second_left < second_right
    assert grid.chunk_at(first_left + 2.0) == 0
    assert grid.chunk_at(second_right - 2.0) == 1


def test_an_empty_grid_holds_no_chunk(qt_app) -> None:
    grid = ChunkGrid()
    grid.clear_plan()
    assert grid.chunk_count == 0
    assert grid.chunk_at(10.0) == -1
