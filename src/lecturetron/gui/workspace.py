"""Reusable navigation and framing components for the desktop workspace.

Feature widgets can use these controls without importing pipeline or storage
objects; callers provide immutable ops snapshots.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QEvent, QPointF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QKeyEvent, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

__all__ = [
    "CommandPalette",
    "InlineAlert",
    "InspectorPanel",
    "WorkspaceRail",
    "workspace_card",
]


NAVIGATION = ("Projects", "Overview", "Transcript", "Audio", "Runs", "Exports", "Settings")


class WorkspaceRail(QFrame):
    """Compact icon rail for the persistent workspace destinations."""

    pageChanged = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("workspace-rail")
        self.setAccessibleName("Workspace navigation")
        self.setMinimumWidth(46)
        self.setMaximumWidth(52)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._current_page = ""
        self._buttons: list[QToolButton] = []
        group = QButtonGroup(self)
        group.setExclusive(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 6, 4, 6)
        layout.setSpacing(3)
        for index, label in enumerate(NAVIGATION):
            button = QToolButton(self)
            button.setObjectName(f"workspace-nav-{label.casefold()}")
            button.setAccessibleName(label)
            button.setToolTip(label)
            button.setCheckable(True)
            button.setAutoRaise(True)
            button.setIconSize(button.iconSize().scaled(18, 18, Qt.AspectRatioMode.KeepAspectRatio))
            button.setFixedSize(36, 36)
            button.clicked.connect(lambda _checked=False, page=label: self.set_page(page))
            group.addButton(button, index)
            self._buttons.append(button)
            if label == "Settings":
                layout.addStretch(1)
            layout.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)
        self._theme_mode = "light"
        self.set_theme_mode(self._theme_mode)
        self.set_page(NAVIGATION[0])

    def set_theme_mode(self, mode: str) -> None:
        """Tint platform icon shapes with the active Partow semantic colors."""
        self._theme_mode = mode if mode in {"light", "dark"} else "light"
        from lecturetron.gui.theme import PARTOW_PALETTES

        colors = PARTOW_PALETTES[self._theme_mode]
        for index, button in enumerate(self._buttons):
            color = QColor(
                colors["blue"] if NAVIGATION[index] == self._current_page else colors["muted"]
            )
            button.setIcon(QIcon(_navigation_icon(index, color)))

    @property
    def current_page(self) -> str:
        return self._current_page

    @property
    def pages(self) -> tuple[str, ...]:
        return NAVIGATION

    def set_page(self, page: str) -> None:
        if page not in NAVIGATION:
            return
        index = NAVIGATION.index(page)
        if page == self._current_page:
            self._buttons[index].setChecked(True)
            return
        self._current_page = page
        self._buttons[index].setChecked(True)
        self.set_theme_mode(self._theme_mode)
        self.pageChanged.emit(page)


def _navigation_icon(index: int, color: QColor) -> QPixmap:
    """Draw small monochrome Partow line icons at a fixed 18px grid."""
    pixmap = QPixmap(QSize(18, 18))
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(color, 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    if index == 0:  # project folder
        path = QPainterPath(QPointF(2.5, 5.0))
        path.lineTo(8.0, 5.0)
        path.lineTo(10.0, 7.0)
        path.lineTo(15.5, 7.0)
        path.lineTo(15.5, 14.5)
        path.lineTo(2.5, 14.5)
        path.closeSubpath()
        painter.drawPath(path)
    elif index == 1:  # four-panel overview
        for left, top, width, height in ((2, 2, 6, 6), (10, 2, 6, 4), (10, 8, 6, 8), (2, 10, 6, 6)):
            painter.drawRect(left, top, width, height)
    elif index == 2:  # transcript lines
        for y, end in ((4, 15), (7, 13), (10, 15), (13, 11)):
            painter.drawLine(QPointF(3, y), QPointF(end, y))
    elif index == 3:  # audio waveform
        for x, top, bottom in ((3, 7, 11), (6, 4, 14), (9, 2, 16), (12, 5, 13), (15, 7, 11)):
            painter.drawLine(QPointF(x, top), QPointF(x, bottom))
    elif index == 4:  # run
        path = QPainterPath(QPointF(5, 3))
        path.lineTo(15, 9)
        path.lineTo(5, 15)
        path.closeSubpath()
        painter.drawPath(path)
    elif index == 5:  # export
        painter.drawLine(QPointF(9, 2), QPointF(9, 11))
        painter.drawLine(QPointF(6, 8), QPointF(9, 11))
        painter.drawLine(QPointF(12, 8), QPointF(9, 11))
        painter.drawLine(QPointF(3, 12), QPointF(3, 15))
        painter.drawLine(QPointF(3, 15), QPointF(15, 15))
        painter.drawLine(QPointF(15, 15), QPointF(15, 12))
    else:  # settings
        painter.drawEllipse(QPointF(9, 9), 3, 3)
        spokes: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (
            ((9, 1.5), (9, 4)),
            ((9, 14), (9, 16.5)),
            ((1.5, 9), (4, 9)),
            ((14, 9), (16.5, 9)),
            ((3.7, 3.7), (5.5, 5.5)),
            ((12.5, 12.5), (14.3, 14.3)),
            ((3.7, 14.3), (5.5, 12.5)),
            ((12.5, 5.5), (14.3, 3.7)),
        )
        for segment_start, segment_end in spokes:
            painter.drawLine(
                QPointF(segment_start[0], segment_start[1]),
                QPointF(segment_end[0], segment_end[1]),
            )
    painter.end()
    return pixmap


class InlineAlert(QFrame):
    """A persistent, accessible status banner for workspace feedback."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.severity = ""
        self.message = QLabel(self)
        self.message.setWordWrap(True)
        self.message.setAccessibleName("Workspace notification")
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.progress = QProgressBar(self)
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(72)
        self.dismiss = QToolButton(self)
        self.dismiss.setText("Dismiss")
        self.dismiss.setAccessibleName("Dismiss workspace notification")
        self.dismiss.clicked.connect(self.clear)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 8, 4)
        layout.addWidget(self.message, 1)
        layout.addWidget(self.progress)
        layout.addWidget(self.dismiss)
        self.setVisible(False)

    def show_message(self, message: str, severity: str = "info") -> None:
        """Show feedback until dismissed or replaced by another message."""
        self.severity = severity
        self.message.setText(message)
        self.message.setAccessibleDescription(f"{severity}: {message}")
        self.progress.setVisible(severity == "busy")
        self.dismiss.setVisible(severity != "busy")
        self.setProperty("severity", severity)
        self._apply_semantic_style()
        self.setVisible(bool(message))

    def clear(self) -> None:
        """Hide the current message and stop any visible activity indicator."""
        self.severity = ""
        self.message.clear()
        self.progress.setVisible(False)
        self.setVisible(False)

    def _apply_semantic_style(self) -> None:
        from lecturetron.gui.theme import mix, theme_for

        theme = theme_for(self.palette())
        color = {
            "error": theme.bad,
            "warning": theme.warn,
            "busy": theme.accent,
        }.get(self.severity, theme.accent)
        background = mix(theme.track, color, 0.16)
        self.setStyleSheet(
            "QFrame {"
            f"background-color: {background.name()}; "
            f"border: 1px solid {color.name()}; "
            "border-radius: 6px; }"
        )


def workspace_card(
    title: str, value: str = "", detail: str = "", parent: QWidget | None = None
) -> QFrame:
    """Create a compact semantic card used by overview and inspector pages."""
    card = QFrame(parent)
    card.setFrameShape(QFrame.Shape.StyledPanel)
    card.setProperty("role", "card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 12, 14, 12)
    heading = QLabel(title, card)
    heading.setProperty("role", "section-title")
    layout.addWidget(heading)
    if value:
        primary = QLabel(value, card)
        primary.setProperty("role", "metric")
        layout.addWidget(primary)
    if detail:
        secondary = QLabel(detail, card)
        secondary.setWordWrap(True)
        secondary.setProperty("role", "muted")
        layout.addWidget(secondary)
    return card


class InspectorPanel(QFrame):
    """Right-side context panel that renders the currently selected record."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = QLabel("Inspector", self)
        self.body = QPlainTextEdit(self)
        self.body.setReadOnly(True)
        self.body.setAccessibleName("Selected item details")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(self.title)
        layout.addWidget(self.body, 1)

    def set_record(self, title: str, record: Any) -> None:
        self.title.setText(title or "Inspector")
        if isinstance(record, dict):
            lines = [f"{key}: {value}" for key, value in record.items()]
            self.body.setPlainText("\n".join(lines))
        else:
            self.body.setPlainText(str(record) if record is not None else "")


class CommandPalette(QDialog):
    """Searchable, keyboard-first picker for workspace commands."""

    def __init__(self, commands: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Command palette")
        self.setAccessibleName("Command palette")
        self.setModal(True)
        self.setMinimumWidth(420)
        self.command: str | None = None
        self._commands = tuple(commands)

        self.search = QLineEdit(self)
        self.search.setAccessibleName("Search workspace commands")
        self.search.setPlaceholderText("Type a command or page name")
        self.search.installEventFilter(self)
        self.results = QListWidget(self)
        self.results.setAccessibleName("Matching workspace commands")
        self.results.itemActivated.connect(self._accept_item)
        self.search.textChanged.connect(self._filter_commands)
        self.search.returnPressed.connect(self._accept_current)
        layout = QVBoxLayout(self)
        layout.addWidget(self.search)
        layout.addWidget(self.results, 1)
        self._filter_commands("")
        self.resize(500, 340)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.search.setFocus()

    def eventFilter(self, watched: Any, event: QEvent | None) -> bool:
        if (
            watched is self.search
            and isinstance(event, QKeyEvent)
            and event.type() == QEvent.Type.KeyPress
            and event.key() == Qt.Key.Key_Down
            and self.results.count()
        ):
            self.results.setFocus()
            self.results.setCurrentRow(0)
            return True
        return super().eventFilter(watched, event)

    def _filter_commands(self, query: str) -> None:
        needle = query.casefold().strip()
        self.results.clear()
        for command in self._commands:
            if needle in command.casefold():
                self.results.addItem(command)
        if self.results.count():
            self.results.setCurrentRow(0)

    def _accept_current(self) -> None:
        item = self.results.currentItem()
        if item is not None:
            self._accept_item(item)

    def _accept_item(self, item: QListWidgetItem) -> None:
        self.command = item.text()
        self.accept()
