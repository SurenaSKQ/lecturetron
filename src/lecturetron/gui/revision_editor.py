"""Transcript correction widget backed by the revision ops service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import QAbstractListModel, QModelIndex, QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from lecturetron.ops.revisions import RevisionSnapshot, edit_segment, load_revision
from lecturetron.types import Segment

__all__ = ["RevisionEditor", "RevisionListModel"]


class RevisionListModel(QAbstractListModel):
    """Filterable segment model with stable IDs exposed to the editor."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._segments: list[Segment] = []
        self._visible: list[int] = []
        self._query = ""

    def set_segments(self, segments: list[Segment]) -> None:
        self.beginResetModel()
        self._segments = list(segments)
        self._apply_filter()
        self.endResetModel()

    def set_query(self, query: str) -> None:
        self.beginResetModel()
        self._query = query.casefold().strip()
        self._apply_filter()
        self.endResetModel()

    def _apply_filter(self) -> None:
        self._visible = [index for index, segment in enumerate(self._segments) if not self._query or self._query in segment.text.casefold()]

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._visible)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or not 0 <= index.row() < len(self._visible):
            return None
        segment = self._segments[self._visible[index.row()]]
        if role == Qt.ItemDataRole.DisplayRole:
            return f"{segment.start:,.1f}  {segment.text}"
        if role == Qt.ItemDataRole.UserRole:
            return segment
        return None

    def segment_at(self, row: int) -> Segment | None:
        if not 0 <= row < len(self._visible):
            return None
        return self._segments[self._visible[row]]


class RevisionEditor(QWidget):
    """Edit a named revision with dirty state and local undo/redo support."""

    saved = pyqtSignal(object)
    dirtyChanged = pyqtSignal(bool)
    seekRequested = pyqtSignal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project_name = ""
        self.revision_id = ""
        self.projects_dir: Path | None = None
        self.snapshot: RevisionSnapshot | None = None
        self._dirty = False
        self.model = RevisionListModel(self)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Filter transcript")
        self.search.setAccessibleName("Transcript filter")
        self.search.textChanged.connect(self.model.set_query)
        self.list = QListView(self)
        self.list.setModel(self.model)
        self.list.setAccessibleName("Transcript segments")
        self.list.clicked.connect(self._selected)
        self.editor = QPlainTextEdit(self)
        self.editor.setAccessibleName("Segment text editor")
        self.editor.textChanged.connect(self._mark_dirty)
        self.save_button = QPushButton("Save", self)
        self.save_button.clicked.connect(self.save)
        self.undo_button = QPushButton("Undo", self)
        self.undo_button.clicked.connect(self.editor.undo)
        self.redo_button = QPushButton("Redo", self)
        self.redo_button.clicked.connect(self.editor.redo)
        self.state = QLabel("", self)
        buttons = QHBoxLayout()
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.undo_button)
        buttons.addWidget(self.redo_button)
        buttons.addWidget(self.state)
        buttons.addStretch(1)
        left = QVBoxLayout()
        left.addWidget(self.search)
        left.addWidget(self.list, 1)
        left_widget = QWidget(self)
        left_widget.setLayout(left)
        right = QVBoxLayout()
        right.addWidget(self.editor, 1)
        right.addLayout(buttons)
        right_widget = QWidget(self)
        right_widget.setLayout(right)
        split = QSplitter(Qt.Orientation.Horizontal, self)
        split.addWidget(left_widget)
        split.addWidget(right_widget)
        layout = QVBoxLayout(self)
        layout.addWidget(split)

    def load(self, project_name: str, revision_id: str, *, projects_dir: Path | None = None) -> None:
        self.project_name = project_name
        self.revision_id = revision_id
        self.projects_dir = projects_dir
        self.snapshot = load_revision(project_name, revision_id, projects_dir=projects_dir)
        self.model.set_segments(self.snapshot.segments)
        self.editor.clear()
        self._dirty = False
        self._update_state()

    def _selected(self, index: QModelIndex) -> None:
        segment = self.model.segment_at(index.row())
        if segment is None:
            return
        self.editor.blockSignals(True)
        self.editor.setPlainText(segment.text)
        self.editor.blockSignals(False)
        self.seekRequested.emit(segment.start)
        self._dirty = False
        self._update_state()

    def _mark_dirty(self) -> None:
        if self.snapshot is not None:
            self._dirty = True
            self._update_state()

    def _update_state(self) -> None:
        self.state.setText("Unsaved changes" if self._dirty else "Saved")
        self.dirtyChanged.emit(self._dirty)

    def save(self) -> RevisionSnapshot | None:
        if self.snapshot is None:
            return None
        current = self.list.currentIndex()
        segment = self.model.segment_at(current.row()) if current.isValid() else None
        if segment is None:
            return self.snapshot
        self.snapshot = edit_segment(
            self.project_name,
            self.revision_id,
            segment.id or "",
            self.editor.toPlainText(),
            projects_dir=self.projects_dir,
        )
        self.model.set_segments(self.snapshot.segments)
        self._dirty = False
        self._update_state()
        self.saved.emit(self.snapshot)
        return self.snapshot
