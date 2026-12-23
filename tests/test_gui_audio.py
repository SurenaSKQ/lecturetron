"""The audio of a project: the waveform, the transport and the seeking.

The window can read a transcript and check it by eye. It cannot check
whether the words were right without hearing them, so these tests cover
the path from a click to a sound.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PyQt6", reason="the GUI needs `pip install 'lecturetron[gui]'`")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from lecturetron.audio.io import waveform_peaks
from lecturetron.gui.audio import AudioPanel, WaveformView, _clock


@pytest.fixture(scope="session")
def qt_app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture
def tone(tmp_path: Path) -> Path:
    """A short recording with a loud part and a quiet part."""
    soundfile = pytest.importorskip("soundfile")
    numpy = pytest.importorskip("numpy")

    path = tmp_path / "tone.wav"
    t = numpy.arange(16_000 * 2) / 16_000
    data = numpy.where(t < 1.0, 0.8, 0.05).astype("float32")
    soundfile.write(str(path), data, 16_000)
    return path


# ---------------------------------------------------------------------------
# the peak envelope
# ---------------------------------------------------------------------------
def test_the_peaks_cover_the_whole_file(tone: Path) -> None:
    peaks = waveform_peaks(tone, buckets=100)
    assert len(peaks) == 100


def test_the_peaks_find_the_loud_part(tone: Path) -> None:
    """The first second is loud and the second is quiet."""
    peaks = waveform_peaks(tone, buckets=100)
    loudest = max(high for _low, high in peaks)
    assert loudest == pytest.approx(0.8, abs=0.05)
    # The loud part is in the first half of the file.
    early = max(high for _low, high in peaks[:50])
    late = max(high for _low, high in peaks[50:])
    assert early > late


def test_the_peaks_of_a_missing_file_are_an_error(tmp_path: Path) -> None:
    from lecturetron.errors import AudioError

    with pytest.raises(AudioError, match="no audio"):
        waveform_peaks(tmp_path / "absent.wav")


# ---------------------------------------------------------------------------
# the waveform
# ---------------------------------------------------------------------------
def test_the_waveform_finds_the_time_under_the_pointer(qt_app) -> None:
    """A click on the waveform must mean a time."""
    view = WaveformView()
    view.resize(400, 92)
    view.set_peaks([(0.0, 0.5)] * 100, 60.0)
    track = view.track_rect()
    assert view.time_at(track.left()) == pytest.approx(0.0)
    assert view.time_at(track.left() + track.width() / 2) == pytest.approx(30.0)
    assert view.time_at(track.right()) == pytest.approx(60.0)


def test_the_waveform_click_seeks(qt_app) -> None:
    view = WaveformView()
    view.resize(400, 92)
    view.set_peaks([(0.0, 0.5)] * 100, 60.0)
    view.show()
    seen: list[float] = []
    view.seekRequested.connect(seen.append)
    track = view.track_rect()
    QTest.mouseClick(
        view, Qt.MouseButton.LeftButton, pos=QPoint(int(track.left() + track.width() / 4), 40)
    )
    assert seen == [pytest.approx(15.0)]


def test_the_waveform_drag_selects_a_time_range(qt_app) -> None:
    view = WaveformView()
    view.resize(400, 92)
    view.set_peaks([(0.0, 0.5)] * 100, 60.0)
    view.show()
    seen: list[tuple[float, float]] = []
    view.rangeSelected.connect(lambda start, end: seen.append((start, end)))
    track = view.track_rect()
    QTest.mousePress(
        view, Qt.MouseButton.LeftButton, pos=QPoint(int(track.left() + track.width() / 4), 40)
    )
    QTest.mouseMove(view, QPoint(int(track.left() + track.width() * 3 / 4), 40))
    QTest.mouseRelease(
        view, Qt.MouseButton.LeftButton, pos=QPoint(int(track.left() + track.width() * 3 / 4), 40)
    )
    assert seen == [(pytest.approx(15.0), pytest.approx(45.0))]


def test_an_empty_waveform_has_no_audio(qt_app) -> None:
    view = WaveformView()
    assert view.has_audio is False
    view.set_peaks([(0.0, 0.5)] * 10, 1.0)
    assert view.has_audio is True
    view.clear()
    assert view.has_audio is False


def test_the_waveform_draws_without_raising(qt_app) -> None:
    """A widget that throws while painting passes every logic test."""
    from PyQt6.QtGui import QPixmap

    view = WaveformView()
    view.resize(400, 92)
    view.set_peaks([(-0.4, 0.6)] * 200, 30.0)
    view.set_chunks([(0.0, 10.0, 0.9), (10.0, 20.0, 0.2)])
    view.set_position(5.0)
    view.render(QPixmap(400, 92))


# ---------------------------------------------------------------------------
# the panel
# ---------------------------------------------------------------------------
def _wait_for_media(panel: AudioPanel, timeout_ms: int = 10_000) -> None:
    """Spin the loop until the media backend has read the file."""
    import time

    waited = 0
    while waited < timeout_ms:
        QApplication.processEvents()
        if panel.player.duration() > 0:
            break
        time.sleep(0.01)
        waited += 10
    QApplication.processEvents()


def test_the_panel_plays_from_a_time(qt_app, tone: Path) -> None:
    panel = AudioPanel()
    panel.set_audio(tone, 2.0)
    panel.set_peaks(waveform_peaks(tone, buckets=50), 2.0)
    seen: list[float] = []
    panel.seekRequested.connect(seen.append)
    panel.seek(1.5)
    assert seen == []  # the panel seeks, it does not ask
    _wait_for_media(panel)
    panel.seek(1.5)
    assert panel.player.position() == pytest.approx(1.5, abs=0.2)


def test_the_panel_reports_the_position(qt_app, tone: Path) -> None:
    panel = AudioPanel()
    panel.set_audio(tone, 2.0)
    _wait_for_media(panel)
    seen: list[float] = []
    panel.positionChanged.connect(seen.append)
    panel.seek(1.0)
    assert seen
    assert seen[-1] == pytest.approx(1.0, abs=0.2)


def test_ab_context_playback_seeks_and_stops_at_the_selected_revision_range(qt_app) -> None:
    panel = AudioPanel()
    sought: list[float] = []
    played: list[bool] = []
    paused: list[bool] = []
    panel.seek = sought.append
    panel.play = lambda: played.append(True)
    panel.pause = lambda: paused.append(True)
    panel.set_ab_ranges((1.0, 2.0), (1.25, 2.75))

    panel.play_ab("revision")
    assert sought == [1.25]
    assert played == [True]
    assert panel._playback_limit == 2.75
    panel._check_playback_limit(2.75)
    assert paused == [True]
    assert panel._playback_limit is None


def test_a_seek_before_the_file_is_ready_is_kept(qt_app, tone: Path) -> None:
    """A reader who clicks a line at once must still hear from that point."""
    panel = AudioPanel()
    panel.set_audio(tone, 2.0)
    panel.seek(1.25)
    _wait_for_media(panel)
    assert panel.player.position() == pytest.approx(1.25, abs=0.2)


def test_the_panel_with_no_audio_says_so(qt_app) -> None:
    panel = AudioPanel()
    panel.set_audio(None)
    assert panel.play_button.isEnabled() is False
    assert "no audio" in panel.hint.text()


def test_the_panel_offers_review_speeds(qt_app) -> None:
    panel = AudioPanel()
    index = panel.speed.findData(1.5)
    panel.speed.setCurrentIndex(index)
    assert panel.player._player.playbackRate() == pytest.approx(1.5)


def test_the_panel_clears(qt_app, tone: Path) -> None:
    panel = AudioPanel()
    panel.set_audio(tone, 2.0)
    panel.clear()
    assert panel.play_button.isEnabled() is False
    assert panel.waveform.has_audio is False


# ---------------------------------------------------------------------------
# the clock
# ---------------------------------------------------------------------------
def test_the_clock_reads() -> None:
    assert _clock(0) == "0:00"
    assert _clock(65) == "1:05"
    assert _clock(3725) == "1:02:05"
