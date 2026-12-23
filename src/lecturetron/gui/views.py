"""The views that make the window graphical.

The pipeline computes more than the window used to show. The word
probabilities, the confidences and the chunk spans are all on disk
already, in the transcript file and in the chunk plan, and these widgets
read them and draw them: a transcript whose doubtful words look
doubtful, and a plan that shows where the speech in a recording is.

Nothing here reaches into the pipeline. The views take the records the
ops layer hands over and draw them, so a third surface can draw them
too.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence

from PyQt6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QPointF,
    QRectF,
    QSize,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPalette,
    QPen,
    QTextCharFormat,
    QTextLayout,
    QTextOption,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from lecturetron.gui.theme import Theme, mix, state_colour, theme_for
from lecturetron.ops.common import format_hms
from lecturetron.postprocess.persian import persian_ratio
from lecturetron.types import ChunkPlan, PlannedChunk, Segment

__all__ = [
    "CACHED",
    "FAILED",
    "LOW_SEGMENT_CONFIDENCE",
    "LOW_WORD_PROBABILITY",
    "PENDING",
    "TRANSCRIBED",
    "ChunkGrid",
    "ChunkStateGrid",
    "ProjectDelegate",
    "RunProgressPanel",
    "TranscriptModel",
    "TranscriptView",
    "text_is_rtl",
    "word_spans",
]

#: A word below this probability is drawn in the warning colour.
LOW_WORD_PROBABILITY = 0.45

#: A word below this probability is drawn in the bad colour.
DOUBTFUL_WORD_PROBABILITY = 0.25

#: A segment below this confidence is marked in the margin.
LOW_SEGMENT_CONFIDENCE = 0.55

#: The width of the time column, in pixels.
TIME_COLUMN = 74

#: The width of the confidence meter, in pixels.
METER_WIDTH = 52

#: The height of a chunk band, in pixels.
BAND_HEIGHT = 22

#: The height of the strip that shows the padding around a chunk.
PAD_HEIGHT = 4


# ---------------------------------------------------------------------------
# the project list
# ---------------------------------------------------------------------------
class ProjectDelegate(QStyledItemDelegate):
    """A project row: a coloured state dot, the name and the length.

    The state used to be two letters in a private vocabulary, so a reader
    had to learn "ok" and "part" to know what the list was saying. A dot
    in the colour of the state says it at a glance, and the tooltip
    spells it out.
    """

    #: The project row behind a list item.
    RowRole = int(Qt.ItemDataRole.UserRole) + 1

    def paint(
        self,
        painter: QPainter | None,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        row = index.data(self.RowRole)
        if painter is None or row is None:
            super().paint(painter, option, index)
            return

        theme = theme_for(option.palette)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        rect = option.rect

        painter.save()
        painter.setClipRect(rect)
        painter.fillRect(
            rect,
            option.palette.color(QPalette.ColorRole.Highlight)
            if selected
            else option.palette.color(QPalette.ColorRole.Base),
        )

        dot_centre = QPointF(rect.left() + 12, rect.center().y())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(state_colour(row.state, theme))
        painter.drawEllipse(dot_centre, 4.0, 4.0)

        name_colour = (
            option.palette.color(QPalette.ColorRole.HighlightedText) if selected else theme.text
        )
        painter.setPen(name_colour)
        painter.drawText(
            QRectF(rect.left() + 24, rect.top(), rect.width() - 100, rect.height()),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            row.name,
        )

        painter.setPen(theme.dim)
        painter.drawText(
            QRectF(rect.right() - 72, rect.top(), 64, rect.height()),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            row.total_hms,
        )
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        """A row tall enough to read."""
        size = super().sizeHint(option, index)
        return QSize(size.width(), max(size.height(), 26))


# ---------------------------------------------------------------------------
# the transcript
# ---------------------------------------------------------------------------
def word_spans(segment: Segment) -> list[tuple[int, int, float]]:
    """The character ranges of the text that carry a word probability.

    The words are the bare tokens and the text is the finished sentence,
    so the words are matched into the text in order. A word that cannot
    be found is skipped rather than guessed at, because a tint on the
    wrong word is worse than no tint at all.
    """
    text = segment.text
    spans: list[tuple[int, int, float]] = []
    cursor = 0
    for word in segment.words:
        if word.probability is None:
            continue
        token = word.word.strip()
        if not token:
            continue
        found = text.find(token, cursor)
        if found < 0:
            continue
        spans.append((found, found + len(token), word.probability))
        cursor = found + len(token)
    return spans


def is_rtl(segment: Segment) -> bool:
    """Whether the segment is written from the right.

    The columns of the row follow the script, so a Persian line has its
    timestamp on the right and a Latin one on the left.
    """
    return text_is_rtl(segment.text)


def text_is_rtl(text: str) -> bool:
    """Whether a text run is primarily written right to left."""
    return persian_ratio(text) > 0.5


def segment_is_doubtful(segment: Segment) -> bool:
    """Whether the segment deserves a second look.

    A segment is doubtful when the engine was not sure of it, or when
    one of its words was not.
    """
    if segment.confidence is not None and segment.confidence < LOW_SEGMENT_CONFIDENCE:
        return True
    return any(
        word.probability is not None and word.probability < DOUBTFUL_WORD_PROBABILITY
        for word in segment.words
    )


def segment_tooltip(segment: Segment) -> str:
    """The facts about one segment, for the tooltip."""
    lines = [
        f"{format_hms(segment.start)} - {format_hms(segment.end)}  ({segment.duration:.1f}s)",
    ]
    if segment.speaker:
        lines.append(f"speaker: {segment.speaker}")
    if segment.confidence is not None:
        lines.append(f"confidence: {segment.confidence:.0%}")
    if segment.avg_logprob is not None:
        lines.append(f"average log probability: {segment.avg_logprob:.3f}")
    if segment.no_speech_prob is not None:
        lines.append(f"probability of no speech: {segment.no_speech_prob:.0%}")
    if segment.words:
        doubtful = sum(
            1
            for word in segment.words
            if word.probability is not None and word.probability < LOW_WORD_PROBABILITY
        )
        lines.append(f"words: {len(segment.words)} ({doubtful} doubtful)")
    if segment.chunk_id:
        lines.append(f"chunk: {segment.chunk_id}")
    if segment.model:
        lines.append(f"model: {segment.model}")
    if segment.flags:
        lines.append(f"flags: {', '.join(segment.flags)}")
    return "\n".join(lines)


class TranscriptModel(QAbstractListModel):
    """The segments of a transcript, as the rows of a list view.

    The search lives in the model rather than in the window, so the
    filter and the rows cannot drift apart.
    """

    #: The time of the segment, for a reader who picks it.
    SeekRole = int(Qt.ItemDataRole.UserRole) + 1

    #: The segment itself, for the delegate that draws it.
    SegmentRole = int(Qt.ItemDataRole.UserRole) + 2

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._segments: list[Segment] = []
        self._visible: list[int] = []
        self._query = ""

    def set_segments(self, segments: Sequence[Segment]) -> None:
        """Show a different transcript."""
        self.beginResetModel()
        self._segments = sorted(segments, key=lambda segment: segment.start)
        self._apply_filter()
        self.endResetModel()

    def append_segments(self, segments: Sequence[Segment]) -> None:
        """Add the segments of a chunk that has just been transcribed.

        The rows stay in time order, because the chunks of a parallel run
        arrive out of order and the reader wants the lecture, not the
        order the workers finished in.
        """
        if not segments:
            return
        self.beginResetModel()
        self._segments.extend(segments)
        self._segments.sort(key=lambda segment: segment.start)
        self._apply_filter()
        self.endResetModel()

    def row_at_time(self, seconds: float) -> int:
        """The row that is being spoken at a time, or -1."""
        starts = [segment.start for segment in self._segments]
        index = bisect.bisect_right(starts, seconds) - 1
        if index < 0:
            return -1
        visible = self._visible
        if index >= len(self._segments):
            return -1
        try:
            return visible.index(index)
        except ValueError:
            return -1

    def set_query(self, query: str) -> None:
        """Filter the rows by what the reader typed."""
        needle = query.strip().casefold()
        if needle == self._query:
            return
        self.beginResetModel()
        self._query = needle
        self._apply_filter()
        self.endResetModel()

    @property
    def query(self) -> str:
        """The search in effect."""
        return self._query

    @property
    def total(self) -> int:
        """How many segments the transcript holds."""
        return len(self._segments)

    def _apply_filter(self) -> None:
        needle = self._query
        if not needle:
            self._visible = list(range(len(self._segments)))
            return
        self._visible = [
            index
            for index, segment in enumerate(self._segments)
            if needle in segment.text.casefold()
        ]

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._visible)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> object:
        if not index.isValid():
            return None
        row = index.row()
        if not (0 <= row < len(self._visible)):
            return None
        segment = self._segments[self._visible[row]]
        if role == Qt.ItemDataRole.DisplayRole:
            return segment.text
        if role == self.SeekRole:
            return segment.start
        if role == self.SegmentRole:
            return segment
        if role == Qt.ItemDataRole.ToolTipRole:
            return segment_tooltip(segment)
        return None

    def segment_at(self, row: int) -> Segment | None:
        """The segment a row shows."""
        if not (0 <= row < len(self._visible)):
            return None
        return self._segments[self._visible[row]]


class TranscriptDelegate(QStyledItemDelegate):
    """Draws one transcript line: the time, the text and the confidence.

    The text is laid out by QTextLayout, so Persian is shaped and
    ordered the way a reader expects, and every word is tinted by the
    probability the model gave it. Only the doubtful words are tinted,
    because a wall of colour says nothing.
    """

    def paint(
        self,
        painter: QPainter | None,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        segment = index.data(TranscriptModel.SegmentRole)
        if painter is None or not isinstance(segment, Segment):
            super().paint(painter, option, index)
            return

        theme = theme_for(option.palette)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        rect = option.rect
        rtl = is_rtl(segment)

        painter.save()
        painter.setClipRect(rect)
        background = (
            option.palette.color(QPalette.ColorRole.Highlight)
            if selected
            else option.palette.color(QPalette.ColorRole.Base)
        )
        painter.fillRect(rect, background)

        if segment_is_doubtful(segment):
            painter.fillRect(
                QRectF(rect.left(), rect.top() + 1, 3, rect.height() - 2),
                theme.warn,
            )

        time_colour = (
            option.palette.color(QPalette.ColorRole.HighlightedText) if selected else theme.dim
        )
        text_colour = (
            option.palette.color(QPalette.ColorRole.HighlightedText) if selected else theme.text
        )

        # A Persian line reads from the right, so the time goes on the right
        # of the text and the meter on the left. The columns follow the
        # script, so the timestamp always sits next to the words it names.
        if rtl:
            time_rect = QRectF(rect.right() - TIME_COLUMN, rect.top(), TIME_COLUMN, rect.height())
            meter_rect = QRectF(rect.left() + 8, rect.top(), METER_WIDTH, rect.height())
            text_rect = QRectF(
                rect.left() + 16 + METER_WIDTH,
                rect.top() + 2,
                max(40.0, rect.width() - TIME_COLUMN - METER_WIDTH - 26),
                rect.height() - 4,
            )
        else:
            time_rect = QRectF(rect.left() + 10, rect.top(), TIME_COLUMN - 10, rect.height())
            meter_rect = QRectF(
                rect.right() - METER_WIDTH - 8, rect.top(), METER_WIDTH, rect.height()
            )
            text_rect = QRectF(
                rect.left() + 10 + TIME_COLUMN,
                rect.top() + 2,
                max(40.0, rect.width() - 20 - TIME_COLUMN - METER_WIDTH),
                rect.height() - 4,
            )

        painter.setFont(_time_font())
        painter.setPen(time_colour)
        painter.drawText(
            time_rect,
            int(
                (Qt.AlignmentFlag.AlignLeft if rtl else Qt.AlignmentFlag.AlignRight)
                | Qt.AlignmentFlag.AlignVCenter
            ),
            format_hms(segment.start),
        )

        _draw_text(painter, text_rect, segment, text_colour, theme)
        _draw_meter(painter, meter_rect, segment.confidence, theme)
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        """A row tall enough for a line of text and a little air."""
        size = super().sizeHint(option, index)
        return QSize(size.width(), max(size.height(), 38))


class TranscriptView(QWidget):
    """The transcript, as a searchable list of painted rows.

    The view holds no business logic. It takes the segments the ops
    layer hands over, draws them, and reports the time of a segment the
    reader picks, so a player can be attached to it.
    """

    #: The time of the segment the reader picked.
    seekRequested = pyqtSignal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = TranscriptModel(self)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("search the transcript")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._on_search)

        self.list = QListView(self)
        self.list.setModel(self.model)
        self.list.setItemDelegate(TranscriptDelegate(self.list))
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setUniformItemSizes(True)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.activated.connect(self._on_activated)

        self.count = QLabel("", self)

        search_row = QHBoxLayout()
        search_row.setContentsMargins(0, 0, 0, 0)
        search_row.addWidget(self.search, 1)
        search_row.addWidget(self.count)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        layout.addLayout(search_row)
        layout.addWidget(self.list, 1)

    # -- content -----------------------------------------------------------
    def set_segments(self, segments: Sequence[Segment]) -> None:
        """Show a transcript."""
        self.model.set_segments(segments)
        self._update_count()

    def append_segments(self, segments: Sequence[Segment]) -> None:
        """Add the segments of a chunk that has just been transcribed."""
        if not segments:
            return
        self.model.append_segments(segments)
        self._update_count()

    def set_query(self, query: str) -> None:
        """Search for something."""
        self.search.setText(query)

    def _on_search(self, text: str) -> None:
        """Narrow the rows and say how many are left."""
        self.model.set_query(text)
        self._update_count()

    def _update_count(self) -> None:
        shown = self.model.rowCount()
        total = self.model.total
        if not total:
            self.count.setText("")
        elif shown == total:
            self.count.setText(f"{total} segment(s)")
        else:
            self.count.setText(f"{shown} of {total}")

    # -- reading -----------------------------------------------------------
    def selected_time(self) -> float | None:
        """The time of the first selected segment."""
        indexes = self.list.selectedIndexes()
        if not indexes:
            return None
        value = indexes[0].data(TranscriptModel.SeekRole)
        return float(value) if value is not None else None

    def selected_text(self) -> str:
        """The text of the selected segments, for the clipboard."""
        return "\n".join(
            str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            for index in self.list.selectedIndexes()
        )

    def set_current_time(self, seconds: float) -> None:
        """Move to the line that is being spoken.

        The reader hears the audio and wants to know which line of the
        transcript it belongs to.
        """
        row = self.model.row_at_time(seconds)
        if row < 0:
            return
        index = self.model.index(row, 0)
        if not index.isValid():
            return
        self.list.setCurrentIndex(index)
        self.list.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtCenter)

    def _on_activated(self, index: QModelIndex) -> None:
        """Report the time of the segment the reader picked."""
        value = index.data(TranscriptModel.SeekRole)
        if value is not None:
            self.seekRequested.emit(float(value))


# ---------------------------------------------------------------------------
# the chunk plan
# ---------------------------------------------------------------------------
class ChunkGrid(QWidget):
    """The chunk plan as a timeline.

    One band per chunk along the length of the recording, tinted by how
    much of that chunk holds speech. The padding that is fed to the
    model but not kept in the transcript is drawn as the small strip
    above the core, so the overlap between the chunks is visible.
    """

    #: The index of the chunk the reader picked.
    chunkPicked = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._chunks: list[PlannedChunk] = []
        self._duration = 0.0
        self._speech_ratio = 0.0
        self._hover = -1
        self.setMinimumHeight(96)
        self.setMaximumHeight(140)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    # -- content -----------------------------------------------------------
    def set_plan(self, plan: ChunkPlan, duration: float) -> None:
        """Show a plan."""
        self._chunks = list(plan.chunks)
        self._duration = max(duration, plan.total_audio_seconds, 1e-6)
        self._speech_ratio = plan.speech_ratio
        self._hover = -1
        self.update()

    def clear_plan(self) -> None:
        """Show no plan."""
        self._chunks = []
        self._duration = 0.0
        self._speech_ratio = 0.0
        self._hover = -1
        self.update()

    @property
    def chunk_count(self) -> int:
        """How many chunks the plan holds."""
        return len(self._chunks)

    def chunk_span(self, index: int) -> tuple[float, float]:
        """The left and right pixel positions a chunk is drawn between."""
        if not (0 <= index < len(self._chunks)):
            return (0.0, 0.0)
        chunk = self._chunks[index]
        track = self._track_rect()
        left = track.left() + (chunk.core.start / self._duration) * track.width()
        right = track.left() + (chunk.core.end / self._duration) * track.width()
        return (left, right)

    # -- painting ----------------------------------------------------------
    def _geometry(self) -> dict[str, float]:
        """Where each row of the widget goes.

        The rows are stacked from the top: the padding strip, the bands,
        the axis with its minute marks, the minute labels and the
        legend. Each row gets its own line, so nothing sits on top of
        anything else.
        """
        rect = QRectF(self.rect()).adjusted(12, 8, -12, -8)
        band_top = rect.top() + PAD_HEIGHT
        band_bottom = band_top + BAND_HEIGHT
        axis = band_bottom + 6
        return {
            "left": rect.left(),
            "width": rect.width(),
            "band_top": band_top,
            "band_height": BAND_HEIGHT,
            "axis": axis,
            "labels": axis + 6,
            "legend": axis + 23,
        }

    def _track_rect(self) -> QRectF:
        """The band the chunks are drawn in."""
        rows = self._geometry()
        return QRectF(
            rows["left"],
            rows["band_top"],
            rows["width"],
            rows["band_height"],
        )

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        theme = theme_for(self.palette())
        track = self._track_rect()

        if not self._chunks:
            painter.setPen(theme.dim)
            painter.drawText(
                QRectF(self.rect()),
                int(Qt.AlignmentFlag.AlignCenter),
                "no chunk plan yet",
            )
            return

        self._draw_chunks(painter, track, theme)
        self._draw_axis(painter, track, theme)
        self._draw_legend(painter, track, theme)

    def _draw_axis(self, painter: QPainter, track: QRectF, theme: Theme) -> None:
        """The line the chunks sit on, with the minute marks."""
        rows = self._geometry()
        baseline = rows["axis"]
        painter.setPen(QPen(theme.rule, 1))
        painter.drawLine(QPointF(track.left(), baseline), QPointF(track.right(), baseline))

        step = _minute_step(self._duration)
        painter.setPen(theme.dim)
        for minute in range(0, int(self._duration // 60) + 1, step):
            x = track.left() + (minute * 60 / self._duration) * track.width()
            painter.drawLine(QPointF(x, baseline), QPointF(x, baseline + 4))
            # The first label would hang over the edge, so it is nudged in.
            left = min(max(track.left(), x - 30), track.right() - 60)
            painter.drawText(
                QRectF(left, rows["labels"], 60, 13),
                int(Qt.AlignmentFlag.AlignCenter),
                f"{minute}m",
            )

    def _draw_chunks(self, painter: QPainter, track: QRectF, theme: Theme) -> None:
        """One band per chunk, tinted by how much of it holds speech."""
        for index, chunk in enumerate(self._chunks):
            left, right = self.chunk_span(index)
            width = max(1.5, right - left)
            colour = mix(theme.track, theme.accent, chunk.speech_ratio)
            if index == self._hover:
                colour = colour.lighter(135)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(colour)
            painter.drawRoundedRect(QRectF(left, track.top(), width, track.height()), 2.0, 2.0)
            # The padding the model hears but the transcript does not keep.
            if chunk.overlap_before > 0.0:
                pad_left = left - (chunk.overlap_before / self._duration) * track.width()
                painter.setBrush(theme.rule)
                # The strip covers the padding, and the padding is the gap
                # between the edge of the padding and the chunk. The width of
                # the chunk covered the whole chunk.
                start = max(track.left(), pad_left)
                painter.drawRect(
                    QRectF(
                        start,
                        track.top() - PAD_HEIGHT,
                        max(0.0, left - start),
                        PAD_HEIGHT,
                    )
                )
            if chunk.overlap_after > 0.0:
                pad_right = right + (chunk.overlap_after / self._duration) * track.width()
                painter.setBrush(theme.rule)
                painter.drawRect(
                    QRectF(
                        right,
                        track.top() - PAD_HEIGHT,
                        max(0.0, min(pad_right, track.right()) - right),
                        PAD_HEIGHT,
                    )
                )

    def _draw_legend(self, painter: QPainter, track: QRectF, theme: Theme) -> None:
        """What the colours mean, and how much of the recording is speech."""
        rows = self._geometry()
        y = rows["legend"]
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.track)
        painter.drawRoundedRect(QRectF(track.left(), y, 12, 8), 2, 2)
        painter.setBrush(theme.accent)
        painter.drawRoundedRect(QRectF(track.left() + 14, y, 12, 8), 2, 2)
        painter.setPen(theme.dim)
        painter.drawText(
            QRectF(track.left() + 32, y - 3, 200, 14),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            "silence and speech",
        )
        # The percentage sits after the legend rather than at the far right,
        # where the last minute mark is.
        painter.drawText(
            QRectF(track.left() + 190, y - 3, 260, 14),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            f"{self._speech_ratio:.0%} of the recording is speech",
        )

    # -- reading -----------------------------------------------------------
    def chunk_at(self, x: float) -> int:
        """The chunk under a horizontal position, or -1."""
        if not self._chunks:
            return -1
        for index in range(len(self._chunks)):
            left, right = self.chunk_span(index)
            if left - 1.0 <= x <= right + 1.0:
                return index
        return -1

    def mouseMoveEvent(self, event: object) -> None:
        """Highlight the chunk under the pointer and describe it."""
        position = event.position()  # type: ignore[attr-defined]
        index = self.chunk_at(position.x())
        if index == self._hover:
            return
        self._hover = index
        self.setToolTip(self._chunk_tooltip(index) if index >= 0 else "")
        self.update()

    def leaveEvent(self, event: object) -> None:
        """Stop highlighting a chunk."""
        self._hover = -1
        self.setToolTip("")
        self.update()

    def mousePressEvent(self, event: object) -> None:
        """Report the chunk the reader picked."""
        position = event.position()  # type: ignore[attr-defined]
        index = self.chunk_at(position.x())
        if index >= 0:
            self.chunkPicked.emit(index)

    def _chunk_tooltip(self, index: int) -> str:
        """The numbers behind one band."""
        chunk = self._chunks[index]
        return (
            f"chunk {chunk.index} ({chunk.kind.value})\n"
            f"core: {format_hms(chunk.core.start)} - {format_hms(chunk.core.end)}\n"
            f"audio: {format_hms(chunk.audio.start)} - {format_hms(chunk.audio.end)}\n"
            f"padding: {chunk.overlap_before:.1f}s before, {chunk.overlap_after:.1f}s after\n"
            f"speech: {chunk.speech_ratio:.0%}"
        )


# ---------------------------------------------------------------------------
# the progress of a run
# ---------------------------------------------------------------------------
#: The state of a chunk that has not been reached yet.
PENDING = "pending"

#: The state of a chunk the engine transcribed.
TRANSCRIBED = "transcribed"

#: The state of a chunk that came out of the cache.
CACHED = "cached"

#: The state of a chunk that failed.
FAILED = "failed"

#: The smallest a chunk cell may be drawn, in pixels.
MIN_CELL = 7.0


class ChunkStateGrid(QWidget):
    """The chunks of a run, one cell each, coloured by what became of them.

    The cells share the width the widget has. A short job gets fat cells
    and a long one gets a fine strip, which is what a progress display
    wants: the shape of the job, at a glance.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._states: list[str] = []
        self.setMinimumHeight(20)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    # -- content -----------------------------------------------------------
    def set_total(self, count: int) -> None:
        """Show a job of that many chunks."""
        self._states = [PENDING] * max(0, count)
        self._fit_height()
        self.update()

    def set_state(self, index: int, state: str) -> None:
        """Record what became of one chunk."""
        if not (0 <= index < len(self._states)):
            return
        self._states[index] = state
        self.update()

    def clear(self) -> None:
        """Show no job."""
        self._states = []
        self._fit_height()
        self.update()

    @property
    def total(self) -> int:
        """How many chunks the job holds."""
        return len(self._states)

    def counts(self) -> dict[str, int]:
        """How many chunks are in each state."""
        counts = {PENDING: 0, TRANSCRIBED: 0, CACHED: 0, FAILED: 0}
        for state in self._states:
            counts[state] = counts.get(state, 0) + 1
        return counts

    def done(self) -> int:
        """How many chunks are finished, however they ended."""
        counts = self.counts()
        return counts[TRANSCRIBED] + counts[CACHED] + counts[FAILED]

    # -- painting ----------------------------------------------------------
    def _layout(self) -> tuple[float, int]:
        """The width of a cell and how many cells fit in a row.

        A short job gets fat cells and a long one a fine strip. When the
        cells can all fit in one row they do, rather than leaving the
        last one on a line of its own.
        """
        count = len(self._states)
        if not count:
            return (0.0, 0)
        gap = 1.0
        available = max(1.0, self.width() - 2.0)
        share = (available - gap * (count - 1)) / count
        if share >= MIN_CELL:
            return (max(1.0, share), count)
        per_row = max(1, int((available + gap) // (MIN_CELL + gap)))
        return (MIN_CELL, per_row)

    def _rows(self) -> int:
        """How many rows of cells the job needs."""
        count = len(self._states)
        if not count:
            return 0
        _cell, per_row = self._layout()
        return (count + per_row - 1) // per_row

    def _fit_height(self) -> None:
        """Give the widget the height the rows need."""
        rows = self._rows()
        height = int(rows * (MIN_CELL + 1)) if rows else 20
        self.setMinimumHeight(max(20, height))

    def resizeEvent(self, event: object) -> None:
        """Keep the height in step with the width."""
        self._fit_height()
        super().resizeEvent(event)  # type: ignore[arg-type]

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        theme = theme_for(self.palette())
        if not self._states:
            return
        cell, per_row = self._layout()
        gap = 1.0
        for index, state in enumerate(self._states):
            row = index // per_row
            column = index % per_row
            x = 1.0 + column * (cell + gap)
            y = row * (MIN_CELL + 1)
            if y + MIN_CELL > self.height():
                break
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_chunk_state_colour(state, theme))
            painter.drawRoundedRect(QRectF(x, y, cell, MIN_CELL), 1.5, 1.5)


class RunProgressPanel(QWidget):
    """The progress of a running job.

    The bar says how far the job has got, the numbers say how long it
    has taken and how long it will take, and the grid below shows what
    became of each chunk. The cancel button sits next to them rather
    than in a menu, because a run of three hours is exactly the moment
    a person wants to stop it.
    """

    #: The reader asked to stop the run.
    cancelRequested = pyqtSignal()
    pauseRequested = pyqtSignal()
    resumeRequested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1)
        self.bar.setValue(0)

        self.counts = QLabel("waiting")
        self.elapsed = QLabel("")
        self.remaining = QLabel("")
        self.summary = QLabel("")
        self.phase = QLabel("Waiting to start")
        self.phase.setAccessibleName("Current run phase")

        self.grid = ChunkStateGrid()

        self.pause = QPushButton("Pause after chunk")
        self.pause.setToolTip(
            "Finish active chunk work, save it, then pause before more chunks start."
        )
        self.pause.clicked.connect(self.pauseRequested.emit)
        self.resume = QPushButton("Resume")
        self.resume.setEnabled(False)
        self.resume.clicked.connect(self.resumeRequested.emit)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self.cancelRequested.emit)

        numbers = QHBoxLayout()
        numbers.setContentsMargins(0, 0, 0, 0)
        numbers.setSpacing(12)
        numbers.addWidget(self.counts)
        numbers.addWidget(self.elapsed)
        numbers.addWidget(self.remaining)
        numbers.addStretch(1)
        numbers.addWidget(self.pause)
        numbers.addWidget(self.resume)
        numbers.addWidget(self.cancel)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)
        top.addWidget(self.bar, 1)
        top.addLayout(numbers)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        layout.addLayout(top)
        layout.addWidget(self.phase)
        layout.addWidget(self.grid)
        layout.addWidget(self.summary)

    # -- content -----------------------------------------------------------
    def begin(self, total_chunks: int, total_seconds: float = 0.0) -> None:
        """Start showing a job."""
        self.bar.setRange(0, max(1, total_chunks))
        self.bar.setValue(0)
        self.grid.set_total(total_chunks)
        self.set_running("Transcribing chunks")
        self.cancel.setEnabled(True)
        self._refresh(total_seconds)

    def set_phase(self, phase: str) -> None:
        """Show the latest pipeline phase in readable language."""
        self.phase.setText(phase)

    def set_pause_pending(self) -> None:
        """Show that the current work must reach a chunk checkpoint first."""
        self.pause.setEnabled(False)
        self.resume.setEnabled(False)
        self.set_phase("Pause requested · finishing active chunk work before checkpoint")

    def set_paused(self) -> None:
        """Expose resume after the runner has persisted its paused state."""
        self.pause.setEnabled(False)
        self.resume.setEnabled(True)
        self.set_phase("Paused · completed chunks are saved and reusable")

    def set_running(self, phase: str = "Transcribing chunks") -> None:
        """Expose pause while the run can reach another chunk checkpoint."""
        self.pause.setEnabled(True)
        self.resume.setEnabled(False)
        self.set_phase(phase)

    def finish(self, state: str, detail: str = "") -> None:
        """Keep the final run result visible until another run starts."""
        labels = {
            "done": "Complete",
            "failed": "Failed",
            "cancelled": "Cancelled · completed chunks remain reusable",
            "interrupted": "Interrupted · resume to continue from saved chunks",
            "planned": "Plan complete",
        }
        self.pause.setEnabled(False)
        self.resume.setEnabled(False)
        self.cancel.setEnabled(False)
        label = labels.get(state, state.title())
        self.set_phase(f"{label}: {detail}" if detail else label)

    def chunk_done(self, index: int, state: str) -> None:
        """Record what became of one chunk."""
        self.grid.set_state(index, state)
        self.bar.setValue(min(self.bar.maximum(), self.grid.done()))
        self._refresh(0.0)

    def _refresh(self, total_seconds: float) -> None:
        """Say how many chunks are done and what they were."""
        counts = self.grid.counts()
        done = self.grid.done()
        total = self.grid.total
        self.counts.setText(f"{done} of {total} chunk(s)")
        parts = []
        if counts[TRANSCRIBED]:
            parts.append(f"{counts[TRANSCRIBED]} transcribed")
        if counts[CACHED]:
            parts.append(f"{counts[CACHED]} cached")
        if counts[FAILED]:
            parts.append(f"{counts[FAILED]} failed")
        self.summary.setText(", ".join(parts))

    def set_elapsed(self, seconds: float, remaining: float | None) -> None:
        """Say how long the job has taken and how long it will take."""
        self.elapsed.setText(f"{_duration_text(seconds)} elapsed")
        if remaining is None:
            self.remaining.setText("")
        else:
            self.remaining.setText(f"about {_duration_text(remaining)} left")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _time_font() -> QFont:
    """The fixed width font the timestamps are drawn in."""
    font = QFont("Monospace")
    font.setStyleHint(QFont.StyleHint.TypeWriter)
    return font


def _minute_step(duration: float) -> int:
    """How many minutes between two marks on the axis.

    The axis carries about eight marks, so a three-hour recording is
    marked every half hour and a ten minute one every minute.
    """
    minutes = max(1, int(duration // 60))
    step = 1
    while minutes // step > 8:
        step += 1
    return step


def _duration_text(seconds: float) -> str:
    """A duration, in seconds or in minutes.

    A run that has just started says how many seconds, because "0m
    elapsed" tells the reader nothing.
    """
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.0f}m"


def _draw_text(
    painter: QPainter,
    rect: QRectF,
    segment: Segment,
    colour: QColor,
    theme: Theme,
) -> None:
    """Draw the text of a segment, tinting the doubtful words."""
    text = segment.text
    if not text:
        return
    font = painter.font()
    layout = QTextLayout(text, font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    if persian_ratio(text) > 0.5:
        option.setTextDirection(Qt.LayoutDirection.RightToLeft)
        option.setAlignment(Qt.AlignmentFlag.AlignRight)
    else:
        option.setAlignment(Qt.AlignmentFlag.AlignLeft)
    layout.setTextOption(option)

    spans = word_spans(segment)
    if spans:
        formats = []
        for start, end, probability in spans:
            fmt = QTextCharFormat()
            fmt.setFont(font)
            fmt.setForeground(_word_colour(probability, theme, colour))
            rng = QTextLayout.FormatRange()
            rng.start = start
            rng.length = end - start
            rng.format = fmt
            formats.append(rng)
        layout.setFormats(formats)

    layout.beginLayout()
    lines = []
    while True:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(rect.width())
        lines.append(line)
    layout.endLayout()

    # Centre the block in the row, so a single line sits in the middle
    # of the row rather than against its top edge.
    total = sum(line.height() for line in lines)
    y = rect.top() + max(0.0, (rect.height() - total) / 2)
    for line in lines:
        line.setPosition(QPointF(rect.left(), y))
        y += line.height()

    painter.save()
    painter.setClipRect(rect)
    painter.setPen(colour)
    layout.draw(painter, QPointF(0, 0))
    painter.restore()


def _word_colour(probability: float, theme: Theme, base: QColor) -> QColor:
    """The colour of a word, given how sure the model was of it."""
    if probability < DOUBTFUL_WORD_PROBABILITY:
        return theme.bad
    if probability < LOW_WORD_PROBABILITY:
        return theme.warn
    return base


def _draw_meter(
    painter: QPainter,
    rect: QRectF,
    confidence: float | None,
    theme: Theme,
) -> None:
    """The confidence of a segment, as a small bar."""
    track = QRectF(rect.left(), rect.center().y() - 3, rect.width(), 6)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(theme.track)
    painter.drawRoundedRect(track, 3, 3)
    if confidence is None:
        return
    fill = QRectF(
        track.left(),
        track.top(),
        track.width() * max(0.0, min(1.0, confidence)),
        track.height(),
    )
    painter.setBrush(_confidence_colour(confidence, theme))
    painter.drawRoundedRect(fill, 3, 3)


def _confidence_colour(confidence: float, theme: Theme) -> QColor:
    """The colour of a confidence value."""
    if confidence >= 0.75:
        return theme.good
    if confidence >= LOW_SEGMENT_CONFIDENCE:
        return theme.warn
    return theme.bad


def _chunk_state_colour(state: str, theme: Theme) -> QColor:
    """The colour of a chunk in the progress grid.

    The chunks that are still to come are drawn in a muted grey, so the
    reader can see how much of the job is left rather than only how much
    of it is done.
    """
    if state == TRANSCRIBED:
        return theme.good
    if state == CACHED:
        return mix(theme.good, theme.track, 0.45)
    if state == FAILED:
        return theme.bad
    return mix(theme.track, theme.rule, 0.55)
