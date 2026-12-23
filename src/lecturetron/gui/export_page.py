"""Persistent export composer used by the project workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lecturetron.gui.dialogs import EXPORT_FORMATS


class ExportComposer(QWidget):
    """Collect export scope, preview it, then explicitly write the files."""

    previewRequested = pyqtSignal(object)
    writeRequested = pyqtSignal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pending_values: dict[str, Any] | None = None
        self._preview_values: dict[str, Any] | None = None

        self.revision = QComboBox(self)
        self.revision.setAccessibleName("Revision to export")
        self.formats: dict[str, QCheckBox] = {}
        formats_widget = QWidget(self)
        formats_layout = QGridLayout(formats_widget)
        formats_layout.setContentsMargins(0, 0, 0, 0)
        for index, name in enumerate(EXPORT_FORMATS):
            check = QCheckBox(name, formats_widget)
            check.toggled.connect(self._invalidate_preview)
            self.formats[name] = check
            formats_layout.addWidget(check, index // 4, index % 4)

        self.output = QLineEdit(self)
        self.output.setAccessibleName("Export output directory")
        self.output.setPlaceholderText("Use the project exports folder")
        self.browse = QPushButton("Browse…", self)
        self.browse.clicked.connect(self._choose_output)
        output_row = QWidget(self)
        output_layout = QHBoxLayout(output_row)
        output_layout.setContentsMargins(0, 0, 0, 0)
        output_layout.addWidget(self.output, 1)
        output_layout.addWidget(self.browse)

        self.use_range = QCheckBox("Export a time range", self)
        self.start = QDoubleSpinBox(self)
        self.start.setRange(0.0, 10_000_000.0)
        self.start.setDecimals(2)
        self.start.setSuffix(" s")
        self.start.setAccessibleName("Export range start in seconds")
        self.end = QDoubleSpinBox(self)
        self.end.setRange(0.0, 10_000_000.0)
        self.end.setDecimals(2)
        self.end.setSpecialValueText("End of transcript")
        self.end.setSuffix(" s")
        self.end.setAccessibleName("Export range end in seconds")
        self.start.setEnabled(False)
        self.end.setEnabled(False)
        self.use_range.toggled.connect(self.start.setEnabled)
        self.use_range.toggled.connect(self.end.setEnabled)
        self.use_range.toggled.connect(self._invalidate_preview)
        self.start.valueChanged.connect(self._invalidate_preview)
        self.end.valueChanged.connect(self._invalidate_preview)
        self.revision.currentIndexChanged.connect(self._invalidate_preview)
        self.output.textChanged.connect(self._invalidate_preview)

        self.caption_group = QGroupBox("Customize caption layout for this export", self)
        self.caption_group.setCheckable(True)
        self.caption_group.setChecked(False)
        self.caption_group.toggled.connect(self._invalidate_preview)
        self.write_both_ends = QCheckBox("Write both caption endpoints", self.caption_group)
        self.max_chars = QSpinBox(self.caption_group)
        self.max_chars.setRange(10, 200)
        self.max_lines = QSpinBox(self.caption_group)
        self.max_lines.setRange(1, 8)
        self.min_duration = QDoubleSpinBox(self.caption_group)
        self.min_duration.setRange(0.1, 60.0)
        self.min_duration.setDecimals(1)
        self.min_duration.setSuffix(" s")
        self.gap = QDoubleSpinBox(self.caption_group)
        self.gap.setRange(0.0, 30.0)
        self.gap.setDecimals(1)
        self.gap.setSuffix(" s")
        self.filename_template = QLineEdit(self.caption_group)
        caption_form = QFormLayout(self.caption_group)
        caption_form.addRow(self.write_both_ends)
        caption_form.addRow("Characters per line", self.max_chars)
        caption_form.addRow("Lines per caption", self.max_lines)
        caption_form.addRow("Minimum caption duration", self.min_duration)
        caption_form.addRow("Caption gap", self.gap)
        caption_form.addRow("Filename template", self.filename_template)
        for control in (
            self.write_both_ends,
            self.max_chars,
            self.max_lines,
            self.min_duration,
            self.gap,
            self.filename_template,
        ):
            signal = (
                control.valueChanged
                if isinstance(control, (QDoubleSpinBox, QSpinBox))
                else control.textChanged
                if isinstance(control, QLineEdit)
                else control.toggled
            )
            signal.connect(self._invalidate_preview)

        composer_group = QGroupBox("Create an export", self)
        form = QFormLayout(composer_group)
        form.addRow("Transcript revision", self.revision)
        form.addRow("Formats", formats_widget)
        form.addRow("Output folder", output_row)
        range_row = QWidget(composer_group)
        range_layout = QHBoxLayout(range_row)
        range_layout.setContentsMargins(0, 0, 0, 0)
        range_layout.addWidget(self.use_range)
        range_layout.addWidget(QLabel("From", range_row))
        range_layout.addWidget(self.start)
        range_layout.addWidget(QLabel("to", range_row))
        range_layout.addWidget(self.end)
        form.addRow("Time range", range_row)
        form.addRow(self.caption_group)

        self.preview = QPushButton("Preview export", self)
        self.preview.setDefault(True)
        self.preview.clicked.connect(self._request_preview)
        self.write = QPushButton("Write files", self)
        self.write.setEnabled(False)
        self.write.clicked.connect(self._request_write)
        self.status = QLabel("Choose a revision and format, then preview the export.", self)
        self.status.setWordWrap(True)
        self.status.setAccessibleName("Export preview and progress")

        actions = QHBoxLayout()
        actions.addWidget(self.status, 1)
        actions.addWidget(self.preview)
        actions.addWidget(self.write)
        layout = QVBoxLayout(self)
        layout.addWidget(composer_group)
        layout.addLayout(actions)

    def set_project_data(
        self,
        revisions: list[tuple[str, str]],
        default_formats: tuple[str, ...],
        output_folder: Path | None = None,
        export_defaults: dict[str, Any] | None = None,
    ) -> None:
        """Refresh revision and format choices when the selected project changes."""
        current_revision = self.revision.currentData()
        self.revision.blockSignals(True)
        self.revision.clear()
        self.revision.addItem("Engine output", "")
        for revision_id, name in revisions:
            self.revision.addItem(name, revision_id)
        index = self.revision.findData(current_revision)
        self.revision.setCurrentIndex(max(0, index))
        self.revision.blockSignals(False)
        for name, check in self.formats.items():
            check.blockSignals(True)
            check.setChecked(name in default_formats)
            check.blockSignals(False)
        if output_folder is not None:
            self.output.setPlaceholderText(str(output_folder))
        defaults = export_defaults or {}
        for control, value in (
            (self.write_both_ends, defaults.get("write_both_ends", False)),
            (self.max_chars, defaults.get("max_chars_per_line", 42)),
            (self.max_lines, defaults.get("max_lines_per_caption", 2)),
            (self.min_duration, defaults.get("min_caption_duration_s", 0.8)),
            (self.gap, defaults.get("gap_s", 0.0)),
            (self.filename_template, defaults.get("filename_template", "{project}")),
        ):
            control.blockSignals(True)
            if isinstance(control, QCheckBox):
                control.setChecked(bool(value))
            elif isinstance(control, (QDoubleSpinBox, QSpinBox)):
                control.setValue(value)
            else:
                control.setText(str(value))
            control.blockSignals(False)
        self._invalidate_preview()

    def set_range(self, start: float, end: float) -> None:
        """Prefill a range selected on the synchronized audio timeline."""
        self.use_range.setChecked(True)
        self.start.setValue(start)
        self.end.setValue(end)

    def set_from_record(self, record: dict[str, Any]) -> None:
        """Restore the settings from a previous export history row."""
        revision_id = record.get("revision_id") or ""
        revision_index = self.revision.findData(revision_id)
        self.revision.setCurrentIndex(max(0, revision_index))
        formats = record.get("formats") or []
        for name, check in self.formats.items():
            check.setChecked(name in formats)
        start = float(record.get("start") or 0.0)
        end_value = record.get("end")
        end = float(end_value) if end_value is not None else None
        self.use_range.setChecked(bool(start or end is not None))
        self.start.setValue(start)
        self.end.setValue(end or 0.0)
        paths = record.get("paths", record.get("files", []))
        if isinstance(paths, str):
            paths = [paths]
        if paths:
            self.output.setText(str(Path(paths[0]).parent))
        self.caption_group.setChecked(False)
        self._invalidate_preview()

    def values(self) -> dict[str, Any]:
        output = self.output.text().strip()
        values = {
            "formats": [name for name, check in self.formats.items() if check.isChecked()],
            "out": Path(output) if output else None,
            "input_path": None,
            "revision_id": str(self.revision.currentData() or "") or None,
            "start": self.start.value() if self.use_range.isChecked() else 0.0,
            "end": (self.end.value() or None) if self.use_range.isChecked() else None,
        }
        values["caption_settings"] = (
            {
                "write_both_ends": self.write_both_ends.isChecked(),
                "max_chars_per_line": self.max_chars.value(),
                "max_lines_per_caption": self.max_lines.value(),
                "min_caption_duration_s": self.min_duration.value(),
                "gap_s": self.gap.value(),
                "filename_template": self.filename_template.text(),
            }
            if self.caption_group.isChecked()
            else {}
        )
        return values

    def preview_started(self, values: dict[str, Any]) -> None:
        self._pending_values = values.copy()
        self._preview_values = None
        self.preview.setEnabled(False)
        self.write.setEnabled(False)
        self.status.setText("Checking transcript and export scope…")

    def preview_ready(self, result: Any, output_folder: Path) -> None:
        values = self._pending_values
        self._pending_values = None
        if values is None:
            return
        self._preview_values = values
        end_text = f"{result.end:.2f} s" if result.end is not None else "end of transcript"
        scope = (
            f"{result.start:.2f}–{end_text}"
            if result.start or result.end is not None
            else "full transcript"
        )
        self.status.setText(
            f"Ready to export {result.segment_count} segment(s) from {result.revision_id} "
            f"({scope}) as {', '.join(result.formats)} to {output_folder}. Review the scope, "
            "then choose Write files."
        )
        self.preview.setEnabled(True)
        self.write.setEnabled(True)

    def write_started(self) -> None:
        self.preview.setEnabled(False)
        self.write.setEnabled(False)
        self.status.setText("Writing export files…")

    def write_finished(self, paths: list[Path]) -> None:
        self._preview_values = None
        self.preview.setEnabled(True)
        self.write.setEnabled(False)
        self.status.setText("Created files: " + ", ".join(str(path) for path in paths))

    def operation_failed(self) -> None:
        self._pending_values = None
        self.preview.setEnabled(True)
        self.write.setEnabled(self._preview_values is not None)
        self.status.setText("The export could not be completed. Review the error banner and retry.")

    def _request_preview(self) -> None:
        values = self.values()
        if not values["formats"]:
            self.status.setText("Select at least one export format.")
            self.write.setEnabled(False)
            return
        if (
            self.use_range.isChecked()
            and values["end"] is not None
            and values["end"] <= values["start"]
        ):
            self.status.setText("The range end must be later than the range start.")
            self.write.setEnabled(False)
            return
        self.preview_started(values)
        self.previewRequested.emit(values)

    def _request_write(self) -> None:
        if self._preview_values is not None:
            self.write_started()
            self.writeRequested.emit(self._preview_values.copy())

    def _invalidate_preview(self, *_args: Any) -> None:
        self._preview_values = None
        self._pending_values = None
        if hasattr(self, "write"):
            self.write.setEnabled(False)
            self.preview.setEnabled(True)
            self.status.setText("Settings changed. Preview the export again before writing.")

    def _choose_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose export folder")
        if folder:
            self.output.setText(folder)
