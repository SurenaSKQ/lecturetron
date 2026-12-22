"""Reusable workspace shell for the desktop application.

The shell owns navigation, page framing, inspector selection and keyboard
commands. Feature widgets can be placed into its pages without importing
pipeline or storage objects; callers provide immutable ops snapshots.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

__all__ = ["InspectorPanel", "WorkspaceShell", "workspace_card"]


NAVIGATION = ("Projects", "Overview", "Transcript", "Audio", "Runs", "Exports", "Settings")


def workspace_card(title: str, value: str = "", detail: str = "", parent: QWidget | None = None) -> QFrame:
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


class WorkspaceShell(QWidget):
    """Persistent navigation and page frame used by the desktop workspace."""

    pageChanged = pyqtSignal(str)
    selectionChanged = pyqtSignal(object)
    commandRequested = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("workspace-shell")
        # Keep navigation on the left while transcript pages can opt into RTL.
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self._pages: dict[str, QWidget] = {}
        self._actions: dict[str, QAction] = {}
        self._build()
        self._install_shortcuts()

    def _build(self) -> None:
        self.header_title = QLabel("Project workspace", self)
        self.header_title.setProperty("role", "title")
        self.header_state = QLabel("", self)
        self.header_state.setProperty("role", "muted")
        self.header_actions = QHBoxLayout()
        self.header_actions.setContentsMargins(0, 0, 0, 0)

        header = QFrame(self)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(14, 10, 14, 10)
        header_layout.addWidget(self.header_title)
        header_layout.addWidget(self.header_state)
        header_layout.addStretch(1)
        header_layout.addLayout(self.header_actions)

        self.navigation = QListWidget(self)
        self.navigation.setAccessibleName("Workspace navigation")
        self.navigation.setMaximumWidth(210)
        for label in NAVIGATION:
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, label)
            self.navigation.addItem(item)
        self.navigation.currentRowChanged.connect(self._on_navigation)

        self.page_stack = QStackedWidget(self)
        self.page_stack.setAccessibleName("Workspace pages")
        for label in NAVIGATION:
            page = QScrollArea(self)
            page.setWidgetResizable(True)
            content = QWidget(page)
            content.setLayout(QVBoxLayout())
            content.layout().setContentsMargins(18, 18, 18, 18)  # type: ignore[union-attr]
            content.layout().addWidget(QLabel(f"{label} is ready"))  # type: ignore[union-attr]
            content.layout().addStretch(1)  # type: ignore[union-attr]
            page.setWidget(content)
            self._pages[label] = content
            self.page_stack.addWidget(page)

        self.inspector = InspectorPanel(self)
        self.inspector.setMinimumWidth(220)
        body = QSplitter(Qt.Orientation.Horizontal, self)
        body.addWidget(self.navigation)
        body.addWidget(self.page_stack)
        body.addWidget(self.inspector)
        body.setStretchFactor(1, 1)
        body.setStretchFactor(2, 0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(header)
        layout.addWidget(body, 1)
        self.navigation.setCurrentRow(1)

    def _install_shortcuts(self) -> None:
        commands = {
            "save": ("Ctrl+S", "save"),
            "undo": ("Ctrl+Z", "undo"),
            "redo": ("Ctrl+Shift+Z", "redo"),
            "run": ("Ctrl+R", "run"),
            "cancel": ("Ctrl+.", "cancel"),
            "export": ("Ctrl+E", "export"),
            "palette": ("Ctrl+K", "command_palette"),
        }
        for name, (sequence, command) in commands.items():
            action = QAction(self)
            action.setShortcut(QKeySequence(sequence))
            action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            action.triggered.connect(lambda _checked=False, command=command: self.commandRequested.emit(command))
            self.addAction(action)
            self._actions[name] = action

    def _on_navigation(self, row: int) -> None:
        if row < 0:
            return
        item = self.navigation.item(row)
        if item is None:
            return
        label = item.data(Qt.ItemDataRole.UserRole)
        self.page_stack.setCurrentIndex(row)
        self.pageChanged.emit(str(label))

    def page(self, name: str) -> QWidget:
        return self._pages[name]

    def set_project(self, title: str, state: str = "", summary: str = "") -> None:
        self.header_title.setText(title)
        self.header_state.setText(" · ".join(item for item in (state, summary) if item))

    def set_inspector(self, title: str, record: Any) -> None:
        self.inspector.set_record(title, record)
        self.selectionChanged.emit(record)

    def add_header_action(self, label: str, callback: Callable[[], None]) -> QToolButton:
        button = QToolButton(self)
        button.setText(label)
        button.setAccessibleName(label)
        button.clicked.connect(callback)
        self.header_actions.addWidget(button)
        return button

    def set_rtl(self, enabled: bool) -> None:
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft if enabled else Qt.LayoutDirection.LeftToRight)
