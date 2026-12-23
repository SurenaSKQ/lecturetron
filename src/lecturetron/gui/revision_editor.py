"""Transcript correction widget backed by the revision ops service."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

from PyQt6.QtCore import (
    QAbstractListModel,
    QItemSelectionModel,
    QModelIndex,
    QObject,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from lecturetron.errors import LectureTronError
from lecturetron.gui.views import text_is_rtl
from lecturetron.ops.revisions import (
    RevisionSnapshot,
    add_review_note,
    delete_segment,
    edit_segment,
    load_revision,
    mark_resolved,
    merge_segments,
    publish_revision,
    restore_original,
    revert_revision,
    set_review_flag,
    split_segment,
)
from lecturetron.types import Segment

__all__ = ["RevisionEditor", "RevisionListModel"]


class RevisionListModel(QAbstractListModel):
    """Filterable segment model with stable IDs exposed to the editor."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._segments: list[Segment] = []
        self._visible: list[int] = []
        self._query = ""
        self._filter = "all"
        self._range_start: float | None = None
        self._range_end: float | None = None
        self._review_record: Any = None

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

    def set_filter(self, filter_name: str) -> None:
        self.beginResetModel()
        self._filter = filter_name
        self._apply_filter()
        self.endResetModel()

    def set_time_range(self, start: float | None, end: float | None) -> None:
        self.beginResetModel()
        self._range_start = start
        self._range_end = end
        self._apply_filter()
        self.endResetModel()

    def set_review_record(self, record: Any) -> None:
        self._review_record = record
        self.set_filter(self._filter)

    def _apply_filter(self) -> None:
        record = self._review_record
        self._visible = []
        if (
            self._range_start is not None
            and self._range_end is not None
            and self._range_start > self._range_end
        ):
            return
        for index, segment in enumerate(self._segments):
            if self._range_start is not None and segment.end < self._range_start:
                continue
            if self._range_end is not None and segment.start > self._range_end:
                continue
            if self._query and self._query not in segment.text.casefold():
                continue
            if self._filter == "doubtful" and not any(
                word.probability is not None and word.probability < 0.35 for word in segment.words
            ):
                continue
            if self._filter == "low-confidence" and not (
                segment.confidence is not None and segment.confidence < 0.5
            ):
                continue
            if self._filter == "flagged" and not (
                segment.flags or (record and record.flags.get(segment.id or ""))
            ):
                continue
            if self._filter == "unresolved" and not (
                record
                and (segment.id or "") in record.notes
                and (segment.id or "") not in record.resolved
            ):
                continue
            if (
                self._filter.startswith("speaker:")
                and segment.speaker != self._filter.partition(":")[2]
            ):
                continue
            self._visible.append(index)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._visible)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or not 0 <= index.row() < len(self._visible):
            return None
        segment = self._segments[self._visible[index.row()]]
        if role == Qt.ItemDataRole.DisplayRole:
            marker = (
                "  ⚑"
                if segment.flags
                or (self._review_record and self._review_record.flags.get(segment.id or ""))
                else ""
            )
            return f"{segment.start:,.1f}  {segment.text}{marker}"
        if role == Qt.ItemDataRole.UserRole:
            return segment
        if role == Qt.ItemDataRole.ToolTipRole:
            confidence = segment.confidence if segment.confidence is not None else "unknown"
            return f"{segment.start:.2f}–{segment.end:.2f}s · confidence {confidence}"
        if role == Qt.ItemDataRole.TextAlignmentRole:
            direction = next(
                (
                    unicodedata.bidirectional(char)
                    for char in segment.text
                    if unicodedata.bidirectional(char) in {"R", "AL", "L"}
                ),
                "L",
            )
            alignment = (
                Qt.AlignmentFlag.AlignRight
                if direction in {"R", "AL"}
                else Qt.AlignmentFlag.AlignLeft
            )
            return int(alignment | Qt.AlignmentFlag.AlignVCenter)
        return None

    def segment_at(self, row: int) -> Segment | None:
        if not 0 <= row < len(self._visible):
            return None
        return self._segments[self._visible[row]]

    def segment_by_id(self, segment_id: str | None) -> Segment | None:
        if segment_id is None:
            return None
        return next((segment for segment in self._segments if segment.id == segment_id), None)


class RevisionEditor(QWidget):
    """Edit a named revision with dirty state and local undo/redo support."""

    saved = pyqtSignal(object)
    saveFailed = pyqtSignal(str)
    dirtyChanged = pyqtSignal(bool)
    seekRequested = pyqtSignal(float)
    selectionChanged = pyqtSignal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project_name = ""
        self.revision_id = ""
        self.projects_dir: Path | None = None
        self.snapshot: RevisionSnapshot | None = None
        self._dirty = False
        self._editing_segment_id: str | None = None
        self._projects_dir: Path | None = None
        self.model = RevisionListModel(self)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Filter transcript")
        self.search.setAccessibleName("Transcript filter")
        self.search.textChanged.connect(self.model.set_query)
        self.filter = QComboBox(self)
        self.filter.addItem("All segments", "all")
        self.filter.addItem("Doubtful words", "doubtful")
        self.filter.addItem("Low confidence", "low-confidence")
        self.filter.addItem("Flagged", "flagged")
        self.filter.addItem("Unresolved notes", "unresolved")
        self.filter.currentIndexChanged.connect(
            lambda index: self.model.set_filter(str(self.filter.itemData(index)))
        )
        self.range_start_enabled = QCheckBox("From (s)", self)
        self.range_start = QDoubleSpinBox(self)
        self.range_start.setRange(0.0, 1_000_000.0)
        self.range_start.setDecimals(2)
        self.range_start.setEnabled(False)
        self.range_start.setAccessibleName("Review range start in seconds")
        self.range_start_enabled.toggled.connect(self.range_start.setEnabled)
        self.range_start_enabled.toggled.connect(self._apply_time_range)
        self.range_start.valueChanged.connect(self._apply_time_range)
        self.range_end_enabled = QCheckBox("To (s)", self)
        self.range_end = QDoubleSpinBox(self)
        self.range_end.setRange(0.0, 1_000_000.0)
        self.range_end.setDecimals(2)
        self.range_end.setEnabled(False)
        self.range_end.setAccessibleName("Review range end in seconds")
        self.range_end_enabled.toggled.connect(self.range_end.setEnabled)
        self.range_end_enabled.toggled.connect(self._apply_time_range)
        self.range_end.valueChanged.connect(self._apply_time_range)
        range_layout = QGridLayout()
        range_layout.setContentsMargins(0, 0, 0, 0)
        range_layout.addWidget(self.range_start_enabled, 0, 0)
        range_layout.addWidget(self.range_start, 0, 1)
        range_layout.addWidget(self.range_end_enabled, 0, 2)
        range_layout.addWidget(self.range_end, 0, 3)
        self.list = QListView(self)
        self.list.setModel(self.model)
        self.list.setAccessibleName("Transcript segments")
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._selection_model().currentChanged.connect(self._selection_changed)
        self.editor = QPlainTextEdit(self)
        self.editor.setAccessibleName("Segment text editor")
        self.editor.textChanged.connect(self._mark_dirty)
        self.editor.textChanged.connect(self._update_editor_direction)
        self.save_button = QPushButton("Save", self)
        self.save_button.clicked.connect(self.save)
        self.undo_button = QPushButton("Undo", self)
        self.undo_button.clicked.connect(self.editor.undo)
        self.redo_button = QPushButton("Redo", self)
        self.redo_button.clicked.connect(self.editor.redo)
        self.state = QLabel("", self)
        self.split_button = QPushButton("Split", self)
        self.split_button.clicked.connect(self.split_current)
        self.merge_button = QPushButton("Merge selected", self)
        self.merge_button.clicked.connect(self.merge_selected)
        self.delete_button = QPushButton("Delete", self)
        self.delete_button.clicked.connect(self.delete_current)
        self.restore_button = QPushButton("Restore original", self)
        self.restore_button.clicked.connect(self.restore_current)
        self.flag_button = QPushButton("Flag for review", self)
        self.flag_button.clicked.connect(self.flag_current)
        self.note_button = QPushButton("Add note", self)
        self.note_button.clicked.connect(self.note_current)
        self.resolve_button = QPushButton("Mark resolved", self)
        self.resolve_button.clicked.connect(self.resolve_current)
        self.publish_button = QPushButton("Publish", self)
        self.publish_button.clicked.connect(self.publish)
        self.revert_button = QPushButton("Revert", self)
        self.revert_button.clicked.connect(self.revert)
        self._autosave = QTimer(self)
        self._autosave.setSingleShot(True)
        self._autosave.setInterval(1200)
        self._autosave.timeout.connect(self.save)
        action_grid = QGridLayout()
        for index, button in enumerate(
            (
                self.save_button,
                self.undo_button,
                self.redo_button,
                self.split_button,
                self.merge_button,
                self.delete_button,
                self.restore_button,
                self.flag_button,
                self.note_button,
                self.resolve_button,
                self.publish_button,
                self.revert_button,
            )
        ):
            action_grid.addWidget(button, index // 6, index % 6)
        action_grid.addWidget(self.state, 2, 0, 1, 6)
        left = QVBoxLayout()
        left.addWidget(self.search)
        left.addWidget(self.filter)
        left.addLayout(range_layout)
        left.addWidget(self.list, 1)
        left_widget = QWidget(self)
        left_widget.setLayout(left)
        right = QVBoxLayout()
        right.addWidget(self.editor, 1)
        right.addLayout(action_grid)
        right_widget = QWidget(self)
        right_widget.setLayout(right)
        split = QSplitter(Qt.Orientation.Horizontal, self)
        split.addWidget(left_widget)
        split.addWidget(right_widget)
        layout = QVBoxLayout(self)
        layout.addWidget(split)

    def _apply_time_range(self, _value: object = None) -> None:
        start = self.range_start.value() if self.range_start_enabled.isChecked() else None
        end = self.range_end.value() if self.range_end_enabled.isChecked() else None
        self.model.set_time_range(start, end)

    def load(
        self, project_name: str, revision_id: str, *, projects_dir: Path | None = None
    ) -> bool:
        if self._dirty:
            answer = QMessageBox.question(
                self,
                "Unsaved transcript edit",
                "Save this segment before opening another revision?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                return False
            if answer == QMessageBox.StandardButton.Save:
                self.save()
                if self._dirty:
                    return False
            elif answer == QMessageBox.StandardButton.Discard:
                self.discard_changes()
        self.project_name = project_name
        self.revision_id = revision_id
        self.projects_dir = projects_dir
        self._projects_dir = projects_dir
        self.snapshot = load_revision(project_name, revision_id, projects_dir=projects_dir)
        self.editor.setReadOnly(self.snapshot.record.status == "published")
        self.model.set_segments(self.snapshot.segments)
        self.model.set_review_record(self.snapshot.record)
        self.filter.blockSignals(True)
        while self.filter.count() > 5:
            self.filter.removeItem(self.filter.count() - 1)
        speakers = sorted(
            {segment.speaker for segment in self.snapshot.segments if segment.speaker}
        )
        for speaker in speakers:
            self.filter.addItem(f"Speaker: {speaker}", f"speaker:{speaker}")
        self.filter.blockSignals(False)
        self.editor.clear()
        self._dirty = False
        self._editing_segment_id = None
        if self.model.rowCount():
            index = self.model.index(0, 0)
            self.list.setCurrentIndex(index)
            self._selected(index)
        self._update_state()
        return True

    @property
    def has_unsaved_changes(self) -> bool:
        return self._dirty

    def clear(self, message: str = "Create a revision to edit a copy of engine output") -> None:
        self.snapshot = None
        self.revision_id = ""
        self.editor.setReadOnly(True)
        self._projects_dir = None
        self._editing_segment_id = None
        self._autosave.stop()
        self.model.set_segments([])
        self.model.set_review_record(None)
        self.filter.blockSignals(True)
        self.filter.setCurrentIndex(0)
        while self.filter.count() > 5:
            self.filter.removeItem(self.filter.count() - 1)
        self.filter.blockSignals(False)
        self.editor.clear()
        self._dirty = False
        self.state.setText(message)
        self._update_state()

    def discard_changes(self) -> None:
        self._autosave.stop()
        selected = self.model.segment_by_id(self._editing_segment_id)
        self.editor.blockSignals(True)
        self.editor.setPlainText(selected.text if selected is not None else "")
        self.editor.blockSignals(False)
        self._update_editor_direction()
        self._dirty = False
        self._update_state()

    def _selected(self, index: QModelIndex) -> None:
        segment = self.model.segment_at(index.row())
        if segment is None:
            return
        if self._dirty and segment.id != self._editing_segment_id:
            answer = QMessageBox.question(
                self,
                "Unsaved transcript edit",
                "Save this segment before moving to another one?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if answer == QMessageBox.StandardButton.Save:
                self.save()
                if self._dirty:
                    previous = self._index_for_segment(self._editing_segment_id)
                    if previous.isValid():
                        self._selection_model().blockSignals(True)
                        self.list.setCurrentIndex(previous)
                        self._selection_model().blockSignals(False)
                    return
            elif answer == QMessageBox.StandardButton.Discard:
                self.discard_changes()
            elif answer == QMessageBox.StandardButton.Cancel:
                previous = self._index_for_segment(self._editing_segment_id)
                if previous.isValid():
                    self._selection_model().blockSignals(True)
                    self.list.setCurrentIndex(previous)
                    self._selection_model().blockSignals(False)
                return
        self.editor.blockSignals(True)
        self.editor.setPlainText(segment.text)
        self.editor.blockSignals(False)
        self._update_editor_direction()
        self._editing_segment_id = segment.id
        self.seekRequested.emit(segment.start)
        notes = self.snapshot.record.notes.get(segment.id or "", []) if self.snapshot else []
        flags = self.snapshot.record.flags.get(segment.id or "", []) if self.snapshot else []
        self.selectionChanged.emit(
            {
                "id": segment.id,
                "start": segment.start,
                "end": segment.end,
                "time": f"{segment.start:.2f}–{segment.end:.2f}s",
                "speaker": segment.speaker or "unknown",
                "confidence": segment.confidence,
                "flags": ", ".join(flags) or "none",
                "notes": "\n".join(notes) or "none",
            }
        )
        self._dirty = False
        self._update_state()

    def _selection_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if current.isValid():
            self._selected(current)

    def _index_for_segment(self, segment_id: str | None) -> QModelIndex:
        if not segment_id:
            return QModelIndex()
        for row in range(self.model.rowCount()):
            segment = self.model.segment_at(row)
            if segment is not None and segment.id == segment_id:
                return self.model.index(row, 0)
        return QModelIndex()

    def _mark_dirty(self) -> None:
        if self.snapshot is not None and self.snapshot.record.status != "published":
            self._dirty = True
            self._update_state()
            self._autosave.start()

    def _update_editor_direction(self) -> None:
        rtl = text_is_rtl(self.editor.toPlainText())
        self.editor.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft if rtl else Qt.LayoutDirection.LeftToRight
        )

    def _update_state(self) -> None:
        if self.snapshot is not None:
            label = "Unsaved changes · autosaving" if self._dirty else self.snapshot.record.status
            if self._editing_segment_id in self.snapshot.record.stale_segments:
                label += " · word timing/confidence stale"
            self.state.setText(label)
        self.save_button.setEnabled(self.snapshot is not None and self._dirty)
        writable = self.snapshot is not None and self.snapshot.record.status != "published"
        for button in (
            self.undo_button,
            self.redo_button,
            self.split_button,
            self.merge_button,
            self.delete_button,
            self.restore_button,
            self.flag_button,
            self.note_button,
            self.resolve_button,
            self.publish_button,
        ):
            button.setEnabled(writable)
        self.revert_button.setEnabled(self.snapshot is not None)
        self.dirtyChanged.emit(self._dirty)

    def save(self) -> RevisionSnapshot | None:
        if self.snapshot is None:
            return None
        if not self._dirty:
            self._autosave.stop()
            return self.snapshot
        if self._editing_segment_id is None:
            return self.snapshot
        self._autosave.stop()
        try:
            self.snapshot = edit_segment(
                self.project_name,
                self.revision_id,
                self._editing_segment_id,
                self.editor.toPlainText(),
                projects_dir=self.projects_dir,
            )
        except (LectureTronError, OSError) as exc:
            self.state.setText(f"Save failed: {exc}")
            self.saveFailed.emit(str(exc))
            return self.snapshot
        self.model.set_segments(self.snapshot.segments)
        self.model.set_review_record(self.snapshot.record)
        current = self._index_for_segment(self._editing_segment_id)
        if current.isValid():
            self._selection_model().blockSignals(True)
            self.list.setCurrentIndex(current)
            self._selection_model().blockSignals(False)
        self._dirty = False
        self._update_state()
        self.saved.emit(self.snapshot)
        return self.snapshot

    def _current_segment(self) -> Segment | None:
        index = self.list.currentIndex()
        return self.model.segment_at(index.row()) if index.isValid() else None

    def _selection_model(self) -> QItemSelectionModel:
        selection = self.list.selectionModel()
        assert selection is not None
        return selection

    def _run_command(self, command: Any) -> None:
        if self.snapshot is None:
            self.saveFailed.emit("Create a revision before editing transcript segments.")
            return
        if self._dirty:
            self.save()
            if self._dirty:
                return
        try:
            snapshot = command()
        except (LectureTronError, OSError, ValueError) as exc:
            self.saveFailed.emit(str(exc))
            return
        self.snapshot = snapshot
        self.editor.setReadOnly(snapshot.record.status == "published")
        self.model.set_segments(snapshot.segments)
        self.model.set_review_record(snapshot.record)
        self._dirty = False
        self._update_state()
        if self.model.rowCount():
            self.list.setCurrentIndex(self.model.index(0, 0))
        self.saved.emit(snapshot)

    def split_current(self) -> None:
        segment = self._current_segment()
        if segment is None:
            return
        if segment.end - segment.start <= 0.02:
            self.saveFailed.emit("This segment is too short to split safely.")
            return
        midpoint = (segment.start + segment.end) / 2
        at, accepted = QInputDialog.getDouble(
            self,
            "Split segment",
            "Split at (seconds):",
            midpoint,
            segment.start + 0.01,
            segment.end - 0.01,
            2,
        )
        if not accepted:
            return
        words = segment.text.split()
        pivot = max(1, min(len(words) - 1, len(words) // 2)) if len(words) > 1 else 1
        left_text, right_text = " ".join(words[:pivot]), " ".join(words[pivot:])
        self._run_command(
            lambda: split_segment(
                self.project_name,
                self.revision_id,
                segment.id or "",
                at=at,
                text=(left_text, right_text),
                projects_dir=self._projects_dir,
            )
        )

    def merge_selected(self) -> None:
        ids = [
            segment.id
            for index in self._selection_model().selectedRows()
            if (segment := self.model.segment_at(index.row())) is not None and segment.id
        ]
        self._run_command(
            lambda: merge_segments(
                self.project_name, self.revision_id, ids, projects_dir=self._projects_dir
            )
        )

    def delete_current(self) -> None:
        segment = self._current_segment()
        if segment is None:
            return
        answer = QMessageBox.question(
            self, "Delete segment", "Delete this segment from the revision?"
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._run_command(
            lambda: delete_segment(
                self.project_name,
                self.revision_id,
                segment.id or "",
                projects_dir=self._projects_dir,
            )
        )

    def restore_current(self) -> None:
        segment = self._current_segment()
        if segment is None:
            return
        self._run_command(
            lambda: restore_original(
                self.project_name,
                self.revision_id,
                segment.id or "",
                projects_dir=self._projects_dir,
            )
        )

    def flag_current(self) -> None:
        segment = self._current_segment()
        if segment is None or self.snapshot is None:
            return
        flags = self.snapshot.record.flags.get(segment.id or "", [])
        self._run_command(
            lambda: set_review_flag(
                self.project_name,
                self.revision_id,
                segment.id or "",
                "review",
                "review" not in flags,
                projects_dir=self._projects_dir,
            )
        )

    def note_current(self) -> None:
        segment = self._current_segment()
        if segment is None:
            return
        note, accepted = QInputDialog.getText(self, "Review note", "Note:")
        if not accepted or not note.strip():
            return
        self._run_command(
            lambda: add_review_note(
                self.project_name,
                self.revision_id,
                segment.id or "",
                note.strip(),
                projects_dir=self._projects_dir,
            )
        )

    def resolve_current(self) -> None:
        segment = self._current_segment()
        if segment is None or self.snapshot is None:
            return
        resolved = (segment.id or "") not in self.snapshot.record.resolved
        self._run_command(
            lambda: mark_resolved(
                self.project_name,
                self.revision_id,
                segment.id or "",
                resolved,
                projects_dir=self._projects_dir,
            )
        )

    def publish(self) -> None:
        if self._ensure_saved():
            self._run_command(
                lambda: publish_revision(
                    self.project_name, self.revision_id, projects_dir=self._projects_dir
                )
            )

    def revert(self) -> None:
        if self.snapshot is None:
            return
        answer = QMessageBox.question(
            self, "Revert revision", "Restore this revision from its parent revision?"
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._run_command(
                lambda: revert_revision(
                    self.project_name, self.revision_id, projects_dir=self._projects_dir
                )
            )

    def _ensure_saved(self) -> bool:
        if not self._dirty:
            return True
        self.save()
        return not self._dirty
