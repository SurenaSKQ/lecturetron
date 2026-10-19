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
    CACHED,
    FAILED,
    PENDING,
    TRANSCRIBED,
    ChunkGrid,
    ChunkStateGrid,
    RunProgressPanel,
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


def test_the_model_finds_the_line_being_spoken(qt_app) -> None:
    """The reader hears the audio and wants to know which line it is."""
    model = TranscriptModel()
    model.set_segments(
        [
            _segment("اول", start=0.0, end=5.0),
            _segment("دوم", start=5.0, end=10.0),
            _segment("سوم", start=10.0, end=15.0),
        ]
    )
    assert model.row_at_time(0.0) == 0
    assert model.row_at_time(4.9) == 0
    assert model.row_at_time(5.0) == 1
    assert model.row_at_time(12.0) == 2
    assert model.row_at_time(99.0) == 2


def test_the_view_moves_to_the_line_being_spoken(qt_app) -> None:
    view = TranscriptView()
    view.set_segments(
        [
            _segment("اول", start=0.0, end=5.0),
            _segment("دوم", start=5.0, end=10.0),
        ]
    )
    view.set_current_time(7.0)
    assert view.list.currentIndex().row() == 1
    view.set_current_time(1.0)
    assert view.list.currentIndex().row() == 0


def test_the_view_keeps_the_lines_in_time_order(qt_app) -> None:
    """The chunks of a parallel run arrive out of order."""
    model = TranscriptModel()
    model.set_segments([_segment("دوم", start=5.0), _segment("اول", start=0.0)])
    assert model.row_at_time(1.0) == 0
    assert model.row_at_time(6.0) == 1


# ---------------------------------------------------------------------------
# the progress of a run
# ---------------------------------------------------------------------------
def test_the_state_grid_starts_with_every_chunk_pending(qt_app) -> None:
    grid = ChunkStateGrid()
    grid.set_total(12)
    assert grid.total == 12
    assert grid.counts()[PENDING] == 12
    assert grid.done() == 0


def test_the_state_grid_records_what_became_of_a_chunk(qt_app) -> None:
    grid = ChunkStateGrid()
    grid.set_total(4)
    grid.set_state(0, TRANSCRIBED)
    grid.set_state(1, CACHED)
    grid.set_state(2, FAILED)
    counts = grid.counts()
    assert counts[TRANSCRIBED] == 1
    assert counts[CACHED] == 1
    assert counts[FAILED] == 1
    assert counts[PENDING] == 1
    assert grid.done() == 3


def test_the_state_grid_ignores_a_chunk_that_is_not_there(qt_app) -> None:
    grid = ChunkStateGrid()
    grid.set_total(2)
    grid.set_state(9, TRANSCRIBED)
    assert grid.counts()[TRANSCRIBED] == 0


def test_the_state_grid_can_be_cleared(qt_app) -> None:
    grid = ChunkStateGrid()
    grid.set_total(3)
    grid.clear()
    assert grid.total == 0
    assert grid.done() == 0


def test_the_progress_panel_counts_the_chunks(qt_app) -> None:
    panel = RunProgressPanel()
    panel.begin(6)
    assert panel.grid.total == 6
    assert panel.bar.maximum() == 6
    panel.chunk_done(0, TRANSCRIBED)
    panel.chunk_done(1, CACHED)
    assert panel.bar.value() == 2
    assert panel.counts.text() == "2 of 6 chunk(s)"
    assert "1 transcribed" in panel.summary.text()
    assert "1 cached" in panel.summary.text()


def test_the_progress_panel_says_how_long_the_job_takes(qt_app) -> None:
    panel = RunProgressPanel()
    panel.begin(4)
    panel.set_elapsed(120.0, 360.0)
    assert "2m elapsed" in panel.elapsed.text()
    assert "6m left" in panel.remaining.text()
    panel.set_elapsed(120.0, None)
    assert panel.remaining.text() == ""


def test_a_run_that_has_just_started_says_the_seconds(qt_app) -> None:
    """ "0m elapsed" tells the reader nothing."""
    panel = RunProgressPanel()
    panel.begin(4)
    panel.set_elapsed(12.0, 240.0)
    assert "12s elapsed" in panel.elapsed.text()
    assert "4m left" in panel.remaining.text()


def test_the_progress_panel_asks_to_be_cancelled(qt_app) -> None:
    panel = RunProgressPanel()
    seen: list[bool] = []
    panel.cancelRequested.connect(lambda: seen.append(True))
    panel.cancel.click()
    assert seen == [True]


# ---------------------------------------------------------------------------
# the worker records
# ---------------------------------------------------------------------------
def test_the_reporter_describes_the_run(qt_app) -> None:
    """The window needs the size of the job to draw a progress bar."""
    from lecturetron.gui.worker import BackgroundTask, SignalReporter
    from lecturetron.types import ChunkPlan, PlannedChunk

    task = BackgroundTask(lambda: None)
    reporter = SignalReporter(task)
    started: list[object] = []
    task.runStarted.connect(started.append)

    chunk = PlannedChunk(
        index=0,
        id="chunk-0",
        kind=ChunkKind.ONLY,
        core=TimeSpan(0.0, 30.0),
        audio=TimeSpan(0.0, 30.0),
    )
    reporter.on_start(ChunkPlan(chunks=(chunk,)), model_id="whisper-small", device="cpu")
    assert len(started) == 1
    info = started[0]
    assert info.total_chunks == 1
    assert info.model_id == "whisper-small"
    assert info.device == "cpu"


def test_the_reporter_reports_a_failed_chunk(qt_app) -> None:
    """A failed chunk must reach the window, or it stays pending for ever."""
    from lecturetron.gui.worker import BackgroundTask, SignalReporter
    from lecturetron.types import PlannedChunk

    task = BackgroundTask(lambda: None)
    reporter = SignalReporter(task)
    failed: list[object] = []
    task.chunkFailed.connect(failed.append)

    chunk = PlannedChunk(
        index=3,
        id="chunk-3",
        kind=ChunkKind.MIDDLE,
        core=TimeSpan(90.0, 120.0),
        audio=TimeSpan(89.0, 121.0),
    )
    reporter.on_chunk_failed(chunk, RuntimeError("out of memory"))
    assert len(failed) == 1
    assert failed[0].index == 3
    assert failed[0].state == "failed"
    assert "out of memory" in failed[0].error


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
