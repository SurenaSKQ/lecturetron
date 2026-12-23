"""Playing the audio of a project, and drawing it.

A reader can check a transcript by eye. They cannot check whether the
words were right without hearing them, so the audio is here: a waveform
of the recording, the playhead on it, and a click on a line of the
transcript that plays from that moment.

The playback goes through the platform's own media backend, which ships
with PyQt6, so the window needs no extra dependency for it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from lecturetron.gui.theme import Theme, mix, theme_for

__all__ = ["AudioPanel", "AudioPlayer", "WaveformView"]

#: The height of the waveform, in pixels.
WAVEFORM_HEIGHT = 92


class AudioPlayer(QObject):
    """The audio of a project, played through the platform.

    The wrapper turns the milliseconds of the media backend into seconds
    and gives the window one place to be told that the audio could not
    be played.
    """

    #: The time of the audio now, in seconds.
    positionChanged = pyqtSignal(float)
    #: The length of the audio, in seconds.
    durationChanged = pyqtSignal(float)
    #: The audio could not be played.
    failed = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer

        self._player = QMediaPlayer(self)
        self._output = QAudioOutput(self)
        self._player.setAudioOutput(self._output)
        self._player.positionChanged.connect(self._on_position)
        self._player.durationChanged.connect(self._on_duration)
        self._player.errorOccurred.connect(self._on_error)
        self._player.mediaStatusChanged.connect(self._on_status)
        self._duration = 0.0
        # A seek that arrives before the file is ready is kept and
        # applied when it is, so a reader who clicks a line of the
        # transcript at once still hears from that point.
        self._pending: float | None = None

    # -- content -----------------------------------------------------------
    def load(self, path: str | Path) -> None:
        """Play this file from the beginning."""
        self._pending = None
        self._player.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))

    def clear(self) -> None:
        """Play nothing."""
        self._pending = None
        self._player.setSource(QUrl())
        self._duration = 0.0
        self.durationChanged.emit(0.0)
        self.positionChanged.emit(0.0)

    # -- transport ---------------------------------------------------------
    def play(self) -> None:
        """Start or resume."""
        self._player.play()

    def pause(self) -> None:
        """Stop where we are."""
        self._player.pause()

    def is_playing(self) -> bool:
        """Whether the audio is running."""
        from PyQt6.QtMultimedia import QMediaPlayer

        return self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def seek(self, seconds: float) -> None:
        """Play from a time."""
        self._pending = max(0.0, seconds)
        self._player.setPosition(int(self._pending * 1000))
        self._apply_pending()

    def position(self) -> float:
        """The time of the audio now, in seconds."""
        return self._player.position() / 1000.0

    def duration(self) -> float:
        """The length of the audio, in seconds."""
        return self._duration

    def set_volume(self, value: float) -> None:
        """The volume, from zero to one."""
        self._output.setVolume(max(0.0, min(1.0, value)))

    def set_playback_rate(self, value: float) -> None:
        """Set playback speed while preserving the current position."""
        self._player.setPlaybackRate(max(0.5, min(2.0, value)))

    # -- the backend -------------------------------------------------------
    def _apply_pending(self) -> None:
        """Move to a seek that was asked for before the file was ready."""
        if self._pending is None:
            return
        from PyQt6.QtMultimedia import QMediaPlayer

        if self._player.mediaStatus() not in (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
        ):
            return
        self._player.setPosition(int(self._pending * 1000))
        self._pending = None

    def _on_status(self, status: object) -> None:
        """The file is ready, so a seek that waited for it can go through."""
        self._apply_pending()

    def _on_position(self, milliseconds: int) -> None:
        self.positionChanged.emit(milliseconds / 1000.0)

    def _on_duration(self, milliseconds: int) -> None:
        self._duration = max(0.0, milliseconds / 1000.0)
        self.durationChanged.emit(self._duration)

    def _on_error(self, error: object, message: str) -> None:
        if message:
            self.failed.emit(message)


class WaveformView(QWidget):
    """The recording, drawn as a waveform with the playhead on it.

    The bands behind the waveform are the chunks of the plan, tinted by
    how much of each chunk holds speech, so the reader sees where the
    model found speech and where it found only room tone.
    """

    #: The reader asked to play from a time.
    seekRequested = pyqtSignal(float)
    rangeSelected = pyqtSignal(float, float)
    rangeCleared = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._peaks: list[tuple[float, float]] = []
        self._duration = 0.0
        self._position = 0.0
        self._chunks: list[tuple[float, float, float]] = []
        self._drag_start: float | None = None
        self._selection: tuple[float, float] | None = None
        self.setMinimumHeight(WAVEFORM_HEIGHT)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip("")

    # -- content -----------------------------------------------------------
    def set_peaks(self, peaks: Sequence[tuple[float, float]], duration: float) -> None:
        """Show the envelope of the recording."""
        self._peaks = list(peaks)
        self._duration = max(0.0, duration)
        self.update()

    def set_duration(self, seconds: float) -> None:
        """Set the length of the recording.

        The media backend reports the length once it has read the file,
        which is more exact than the length of the sources.
        """
        self._duration = max(0.0, seconds)
        self.update()

    def set_position(self, seconds: float) -> None:
        """Move the playhead."""
        self._position = max(0.0, seconds)
        self.update()

    def set_chunks(self, chunks: Sequence[tuple[float, float, float]]) -> None:
        """Show the chunks of the plan behind the waveform.

        Each chunk is a (start, end, speech ratio) triple.
        """
        self._chunks = list(chunks)
        self.update()

    def clear(self) -> None:
        """Show no recording."""
        self._peaks = []
        self._duration = 0.0
        self._position = 0.0
        self._chunks = []
        self._drag_start = None
        self._selection = None
        self.update()

    @property
    def has_audio(self) -> bool:
        """Whether there is anything to draw."""
        return bool(self._peaks)

    # -- painting ----------------------------------------------------------
    def track_rect(self) -> QRectF:
        """The box the waveform is drawn in."""
        return QRectF(self.rect()).adjusted(2, 4, -2, -4)

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        theme = theme_for(self.palette())
        track = self.track_rect()

        painter.fillRect(self.rect(), theme.track)

        if not self._peaks:
            painter.setPen(theme.dim)
            painter.drawText(
                QRectF(self.rect()),
                int(Qt.AlignmentFlag.AlignCenter),
                "no audio to show",
            )
            return

        self._draw_chunks(painter, track, theme)
        self._draw_selection(painter, track, theme)
        self._draw_wave(painter, track, theme)
        self._draw_playhead(painter, track, theme)

    def _draw_chunks(self, painter: QPainter, track: QRectF, theme: Theme) -> None:
        """The chunks of the plan behind the waveform."""
        if not self._duration:
            return
        for start, end, ratio in self._chunks:
            left = track.left() + (start / self._duration) * track.width()
            right = track.left() + (end / self._duration) * track.width()
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(mix(theme.track, theme.accent, ratio * 0.28))
            painter.drawRect(QRectF(left, track.top(), max(1.0, right - left), track.height()))

    def _draw_wave(self, painter: QPainter, track: QRectF, theme: Theme) -> None:
        """The envelope itself, as one shape about the centre line."""
        count = len(self._peaks)
        if not count:
            return
        centre = track.center().y()
        half = track.height() / 2.0
        points: list[QPointF] = []
        for index, (_low, high) in enumerate(self._peaks):
            x = track.left() + (index / max(1, count - 1)) * track.width()
            points.append(QPointF(x, centre - high * half))
        # The lower edge runs the other way, so the two make one shape.
        for index in range(count - 1, -1, -1):
            low, _high = self._peaks[index]
            x = track.left() + (index / max(1, count - 1)) * track.width()
            points.append(QPointF(x, centre - low * half))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(mix(theme.accent, theme.text, 0.25))
        painter.drawPolygon(QPolygonF(points))

    def _draw_selection(self, painter: QPainter, track: QRectF, theme: Theme) -> None:
        if self._selection is None or not self._duration:
            return
        start, end = self._selection
        left = track.left() + start / self._duration * track.width()
        right = track.left() + end / self._duration * track.width()
        colour = QColor(theme.accent)
        colour.setAlpha(60)
        painter.fillRect(QRectF(left, track.top(), max(1.0, right - left), track.height()), colour)

    def _draw_playhead(self, painter: QPainter, track: QRectF, theme: Theme) -> None:
        """Where the audio is now."""
        if not self._duration:
            return
        x = track.left() + (self._position / self._duration) * track.width()
        painter.setPen(QPen(theme.bad, 1))
        painter.drawLine(QPointF(x, track.top()), QPointF(x, track.bottom()))

    # -- reading -----------------------------------------------------------
    def time_at(self, x: float) -> float:
        """The time a horizontal position stands for."""
        track = self.track_rect()
        if not self._duration or track.width() <= 0:
            return 0.0
        ratio = (x - track.left()) / track.width()
        return max(0.0, min(1.0, ratio)) * self._duration

    def mousePressEvent(self, event: object) -> None:
        """Begin a selection, or seek when the pointer does not move."""
        position = event.position()  # type: ignore[attr-defined]
        if event.button() == Qt.MouseButton.LeftButton:  # type: ignore[attr-defined]
            self._drag_start = self.time_at(position.x())
            self._selection = None
            self.update()

    def mouseMoveEvent(self, event: object) -> None:
        if self._drag_start is None:
            return
        position = event.position()  # type: ignore[attr-defined]
        current = self.time_at(position.x())
        if abs(current - self._drag_start) >= 0.25:
            low, high = sorted((self._drag_start, current))
            self._selection = (low, high)
            self.update()

    def mouseReleaseEvent(self, event: object) -> None:
        if self._drag_start is None:
            return
        position = event.position()  # type: ignore[attr-defined]
        end = self.time_at(position.x())
        start = self._drag_start
        self._drag_start = None
        if abs(end - start) >= 0.25:
            low, high = sorted((start, end))
            self._selection = (low, high)
            self.rangeSelected.emit(low, high)
            self.update()
        else:
            self._selection = None
            self.rangeCleared.emit()
            self.seekRequested.emit(end)
            self.set_position(end)


class AudioPanel(QWidget):
    """The audio of a project: the waveform and the transport."""

    #: The time of the audio now, in seconds.
    positionChanged = pyqtSignal(float)
    #: The reader asked to play from a time.
    seekRequested = pyqtSignal(float)
    rangeSelected = pyqtSignal(float, float)
    rangeCleared = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.waveform = WaveformView()
        self.waveform.seekRequested.connect(self.seekRequested.emit)
        self.waveform.rangeSelected.connect(self.rangeSelected.emit)
        self.waveform.rangeCleared.connect(self.rangeCleared.emit)

        self.player = AudioPlayer(self)
        self.player.positionChanged.connect(self.positionChanged.emit)
        self.player.positionChanged.connect(self.waveform.set_position)
        self.player.positionChanged.connect(self._check_playback_limit)
        self.player.durationChanged.connect(self._on_duration)
        self.player.failed.connect(self._on_failed)
        self._ab_ranges: dict[str, tuple[float, float] | None] = {
            "engine": None,
            "revision": None,
        }
        self._playback_limit: float | None = None

        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle)
        self.play_button.setEnabled(False)
        self.back_button = QPushButton("−5 s")
        self.back_button.clicked.connect(lambda: self.skip(-5.0))
        self.forward_button = QPushButton("+5 s")
        self.forward_button.clicked.connect(lambda: self.skip(5.0))
        self.speed = QComboBox(self)
        self.speed.setAccessibleName("Playback speed")
        for rate in (0.75, 1.0, 1.25, 1.5, 2.0):
            self.speed.addItem(f"{rate:g}×", rate)
        self.speed.setCurrentIndex(1)
        self.speed.currentIndexChanged.connect(
            lambda index: self.player.set_playback_rate(float(self.speed.itemData(index)))
        )
        self.engine_context_button = QPushButton("A · engine context")
        self.engine_context_button.setAccessibleName("Play engine transcript context")
        self.engine_context_button.setToolTip(
            "Play the source segment timing around this edited segment"
        )
        self.engine_context_button.clicked.connect(lambda: self.play_ab("engine"))
        self.revision_context_button = QPushButton("B · revision context")
        self.revision_context_button.setAccessibleName("Play edited transcript context")
        self.revision_context_button.setToolTip("Play the selected revision segment timing")
        self.revision_context_button.clicked.connect(lambda: self.play_ab("revision"))
        self.engine_context_button.setEnabled(False)
        self.revision_context_button.setEnabled(False)

        self.position = QLabel("0:00")
        self.duration = QLabel("0:00")
        self.hint = QLabel("no audio for this project")

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(10)
        controls.addWidget(self.play_button)
        controls.addWidget(self.back_button)
        controls.addWidget(self.forward_button)
        controls.addWidget(self.speed)
        controls.addWidget(self.engine_context_button)
        controls.addWidget(self.revision_context_button)
        controls.addWidget(self.position)
        controls.addWidget(self.duration)
        controls.addWidget(self.hint, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.waveform)
        layout.addLayout(controls)

    # -- content -----------------------------------------------------------
    def set_audio(self, path: str | Path | None, duration: float = 0.0) -> None:
        """Point the player at an audio file."""
        if path is None:
            self.player.clear()
            self.play_button.setEnabled(False)
            self.hint.setText("no audio for this project")
            self.waveform.clear()
            self.set_ab_ranges(None, None)
            return
        self.player.load(path)
        self.play_button.setEnabled(True)
        self.hint.setText(f"{duration / 60:.0f} minutes of audio")

    def set_peaks(self, peaks: Sequence[tuple[float, float]], duration: float) -> None:
        """Show the envelope of the recording."""
        self.waveform.set_peaks(peaks, duration)

    def set_chunks(self, chunks: Sequence[tuple[float, float, float]]) -> None:
        """Show the chunks of the plan behind the waveform."""
        self.waveform.set_chunks(chunks)

    def set_ab_ranges(
        self,
        engine: tuple[float, float] | None,
        revision: tuple[float, float] | None,
    ) -> None:
        """Set source and edited segment ranges for quick context playback."""
        self._ab_ranges = {"engine": engine, "revision": revision}
        self._playback_limit = None
        self.engine_context_button.setEnabled(engine is not None)
        self.revision_context_button.setEnabled(revision is not None)

    def play_ab(self, side: str) -> None:
        """Play one transcript version's segment context and stop at its end."""
        selected = self._ab_ranges.get(side)
        if selected is None:
            return
        start, end = selected
        if end <= start:
            return
        self._playback_limit = end
        self.seek(start)
        self.play()

    def _check_playback_limit(self, seconds: float) -> None:
        if self._playback_limit is not None and seconds >= self._playback_limit:
            self._playback_limit = None
            self.pause()

    def clear(self) -> None:
        """Show no audio."""
        self.player.clear()
        self.play_button.setEnabled(False)
        self.hint.setText("no audio for this project")
        self.waveform.clear()
        self.set_ab_ranges(None, None)

    # -- transport ---------------------------------------------------------
    def toggle(self) -> None:
        """Play or pause."""
        if self.player.is_playing():
            self.player.pause()
        else:
            self.player.play()
        self._refresh_button()

    def play(self) -> None:
        """Start or resume."""
        self.player.play()
        self._refresh_button()

    def pause(self) -> None:
        """Stop where we are."""
        self.player.pause()
        self._refresh_button()

    def seek(self, seconds: float) -> None:
        """Play from a time."""
        self.player.seek(seconds)
        self.waveform.set_position(seconds)

    def skip(self, seconds: float) -> None:
        """Move the playhead without changing playback state."""
        target = self.player.position() + seconds
        duration = self.player.duration()
        self.seek(max(0.0, min(duration, target)) if duration else max(0.0, target))

    def _refresh_button(self) -> None:
        """The button says what pressing it will do."""
        self.play_button.setText("Pause" if self.player.is_playing() else "Play")

    def _on_duration(self, seconds: float) -> None:
        self.duration.setText(_clock(seconds))
        self.waveform.set_duration(seconds)
        if seconds:
            self.hint.setText(f"{seconds / 60:.0f} minutes of audio")

    def _on_failed(self, message: str) -> None:
        """The audio could not be played."""
        self.hint.setText(message)
        self.play_button.setEnabled(False)


def _clock(seconds: float) -> str:
    """A duration as hours, minutes and seconds."""
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
