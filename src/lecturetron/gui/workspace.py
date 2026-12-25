"""Reusable navigation and framing components for the desktop workspace.

Feature widgets can use these controls without importing pipeline or storage
objects; callers provide immutable ops snapshots.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent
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
    QStyle,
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

    currentRowChanged = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("workspace-rail")
        self.setAccessibleName("Workspace navigation")
        self.setMinimumWidth(46)
        self.setMaximumWidth(52)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._current_row = -1
        self._buttons: list[QToolButton] = []
        self._items = [_NavigationItem(label) for label in NAVIGATION]
        group = QButtonGroup(self)
        group.setExclusive(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 6, 4, 6)
        layout.setSpacing(3)
        icons = (
            QStyle.StandardPixmap.SP_DirIcon,
            QStyle.StandardPixmap.SP_DesktopIcon,
            QStyle.StandardPixmap.SP_FileDialogDetailedView,
            QStyle.StandardPixmap.SP_MediaVolume,
            QStyle.StandardPixmap.SP_MediaPlay,
            QStyle.StandardPixmap.SP_DialogSaveButton,
            QStyle.StandardPixmap.SP_FileDialogContentsView,
        )
        style = self.style()
        for index, (label, icon_id) in enumerate(zip(NAVIGATION, icons, strict=True)):
            button = QToolButton(self)
            button.setObjectName(f"workspace-nav-{label.casefold()}")
            button.setAccessibleName(label)
            button.setToolTip(label)
            button.setCheckable(True)
            button.setAutoRaise(True)
            if style is not None:
                button.setIcon(style.standardIcon(icon_id))
            button.setIconSize(button.iconSize().scaled(18, 18, Qt.AspectRatioMode.KeepAspectRatio))
            button.setFixedSize(36, 36)
            button.clicked.connect(lambda _checked=False, row=index: self.setCurrentRow(row))
            group.addButton(button, index)
            self._buttons.append(button)
            if label == "Settings":
                layout.addStretch(1)
            layout.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)
        self.setCurrentRow(0)

    def currentRow(self) -> int:
        return self._current_row

    def count(self) -> int:
        return len(self._items)

    def item(self, row: int) -> _NavigationItem | None:
        return self._items[row] if 0 <= row < len(self._items) else None

    def currentItem(self) -> _NavigationItem | None:
        if self._current_row < 0:
            return None
        return self._items[self._current_row]

    def setCurrentRow(self, row: int) -> None:
        if row < 0 or row >= len(self._buttons):
            return
        if row == self._current_row:
            self._buttons[row].setChecked(True)
            return
        self._current_row = row
        self._buttons[row].setChecked(True)
        self.currentRowChanged.emit(row)


class _NavigationItem:
    """Text view of a rail destination for callers that need its label."""

    def __init__(self, label: str) -> None:
        self._label = label

    def text(self) -> str:
        return self._label

    def data(self, _role: int) -> str:
        return self._label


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
