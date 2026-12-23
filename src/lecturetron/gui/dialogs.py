"""Dialogs for the GUI.

Each dialog collects plain values and returns them, so the window that opened
it holds the logic and the dialog holds only the widgets. That mirrors the
TUI forms and keeps one implementation of every command in lecturetron.ops.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

__all__ = [
    "AddSourcesDialog",
    "CleanDialog",
    "ConfigGetDialog",
    "ConfigSetDialog",
    "ConfirmDialog",
    "ConvertDialog",
    "ExportDialog",
    "InfoDialog",
    "NewProjectDialog",
    "ProbeDialog",
    "RecordDialog",
    "RunDialog",
    "TableDialog",
    "TranscriptRangeDialog",
    "path_list",
]

EXPORT_FORMATS = ("txt", "srt", "vtt", "md", "json", "csv", "docx")


def path_list(text: str) -> list[Path]:
    """Split a pasted path list the way the TUI does."""
    from lecturetron.tui.app import parse_path_list

    return parse_path_list(text)


class _Base(QDialog):
    """A dialog with a title, a body and the standard button box."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._layout = QVBoxLayout(self)
        self.body = QFormLayout()
        self._layout.addLayout(self.body)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        self._layout.addWidget(buttons)

    def _accept(self) -> None:
        self.accept()


class RunDialog(_Base):
    """Every option lecturetron run accepts.

    The four settings a reader changes often sit at the top, and the rest
    are behind a closed group, because a form of twenty fields makes the
    four that matter look like the seven that do not.

    The profile, the model and the quantization are combo boxes filled
    from the catalog, so nobody has to know the exact spelling of a
    profile name or a model id.
    """

    def __init__(
        self,
        project: str,
        parent: QWidget | None = None,
        profile: str = "",
        *,
        profiles: list[tuple[str, str]] | None = None,
        models: list[str] | None = None,
        variants: list[str] | None = None,
        default_formats: tuple[str, ...] = ("txt", "srt", "vtt", "md", "json"),
    ) -> None:
        super().__init__(f"Run {project}", parent)
        self.resize(560, 640)

        self.profile = QComboBox()
        self.profile.addItem("the configured one", "")
        for name, description in profiles or []:
            self.profile.addItem(name, name)
            self.profile.setItemData(
                self.profile.count() - 1, description, Qt.ItemDataRole.ToolTipRole
            )
        self._select(self.profile, profile)

        self.model = QComboBox()
        self.model.addItem("the configured one", "")
        for name in models or []:
            self.model.addItem(name, name)
        self.model.setEditable(True)

        self.device = QComboBox()
        self.device.addItem("keep the profile's", "")
        self.device.addItem("auto", "auto")
        self.device.addItem("cuda", "cuda")
        self.device.addItem("cpu", "cpu")
        self.language = QLineEdit()
        self.language.setPlaceholderText("blank keeps the configured language")
        self.config = QLineEdit()
        self.config.setPlaceholderText("optional .toml path")
        self.quantization = QComboBox()
        self.quantization.addItem("the configured one", "")
        for name in variants or []:
            self.quantization.addItem(name, name)
        self.quantization.setEditable(True)

        self.body.addRow("profile", self.profile)
        self.body.addRow("model", self.model)
        self.body.addRow("device", self.device)
        self.body.addRow("language", self.language)

        self.formats = _FormatBox()
        self.formats.set_defaults(default_formats)

        self.chunk_seconds = QDoubleSpinBox()
        self.chunk_seconds.setRange(0.0, 1800.0)
        self.chunk_seconds.setDecimals(1)
        self.chunk_seconds.setSpecialValueText("default")
        self.beam_size = QSpinBox()
        self.beam_size.setRange(0, 20)
        self.beam_size.setSpecialValueText("default")
        self.temperature = QDoubleSpinBox()
        # The range starts below zero, so a temperature of zero is a value
        # the reader can pick and not the "default" the label names.
        self.temperature.setRange(-1.0, 2.0)
        self.temperature.setSingleStep(0.1)
        self.temperature.setSpecialValueText("default")
        self.parallel = QSpinBox()
        self.parallel.setRange(0, 16)
        self.parallel.setSpecialValueText("default")
        self.no_denoise = QCheckBox("no denoise")
        self.no_cache = QCheckBox("no chunk cache")
        self.keep_chunks = QCheckBox("keep per-chunk wavs")
        self.no_postprocess = QCheckBox("skip post-processing (raw)")
        self.dry_run = QCheckBox("dry run with the echo backend")
        self.plan_only = QCheckBox("plan only, load no model")

        # The settings nobody changes on every run live behind a control
        # that starts closed.
        self.advanced = QToolButton()
        self.advanced.setText("Advanced")
        self.advanced.setCheckable(True)
        self.advanced.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced.setAutoRaise(True)
        self.advanced.toggled.connect(self._show_advanced)

        advanced_panel = QWidget()
        advanced_form = QFormLayout(advanced_panel)
        advanced_form.addRow("quantization", self.quantization)
        advanced_form.addRow("config file", self.config)
        advanced_form.addRow("chunk seconds", self.chunk_seconds)
        advanced_form.addRow("beam size", self.beam_size)
        advanced_form.addRow("temperature", self.temperature)
        advanced_form.addRow("parallel workers", self.parallel)
        advanced_form.addRow("export formats", self.formats)
        for box in (
            self.no_denoise,
            self.no_cache,
            self.keep_chunks,
            self.no_postprocess,
            self.dry_run,
            self.plan_only,
        ):
            advanced_form.addRow(box)
        self.advanced_panel = advanced_panel

        self._layout.insertWidget(1, self.advanced)
        self._layout.insertWidget(2, advanced_panel)
        self._layout.insertStretch(3)
        self._show_advanced(False)

    def _show_advanced(self, open_: bool) -> None:
        """Show or hide the advanced settings."""
        self.advanced_panel.setVisible(open_)
        self.advanced.setArrowType(Qt.ArrowType.DownArrow if open_ else Qt.ArrowType.RightArrow)

    @staticmethod
    def _select(combo: QComboBox, value: str) -> None:
        """Put a stored value into a combo box.

        A value the catalog does not have is added to the list, so the
        reader sees what the window is going to use rather than an empty
        box that quietly means something else.
        """
        if not value:
            combo.setCurrentIndex(0)
            return
        index = combo.findData(value)
        if index < 0:
            combo.addItem(value, value)
            index = combo.count() - 1
        combo.setCurrentIndex(index)

    def options(self) -> dict[str, Any]:
        """The values the window hands to lecturetron.ops."""
        return {
            "config": Path(self.config.text()) if self.config.text().strip() else None,
            "profile": self._value(self.profile),
            "model": self._value(self.model),
            "device": self.device.currentData() or None,
            "language": self.language.text().strip() or None,
            "quantization": self._value(self.quantization),
            "chunk_seconds": self.chunk_seconds.value() or None,
            "beam_size": self.beam_size.value() or None,
            # Zero is a temperature, and greedy decoding is a setting the
            # reader can pick. The value below zero is the default.
            "temperature": (self.temperature.value() if self.temperature.value() >= 0.0 else None),
            "parallel": self.parallel.value() or None,
            "formats": self.formats.selected() or None,
            "no_denoise": self.no_denoise.isChecked(),
            "no_cache": self.no_cache.isChecked(),
            "keep_chunks": self.keep_chunks.isChecked(),
            "no_postprocess": self.no_postprocess.isChecked(),
            "dry_run": self.dry_run.isChecked(),
            "plan_only": self.plan_only.isChecked(),
        }

    @staticmethod
    def _value(combo: QComboBox) -> str | None:
        """The value of a combo box, or None when it keeps the default.

        The first entry of each box means "whatever the configuration
        says", so it hands back nothing. A value the reader typed into
        an editable box is taken as it stands.
        """
        if combo.currentIndex() == 0:
            return None
        data = combo.currentData()
        if data:
            return str(data)
        text = combo.currentText().strip()
        return text or None


class NewProjectDialog(_Base):
    """Create a project and attach audio."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("New project", parent)
        self.name = QLineEdit()
        self.title = QLineEdit()
        self.title.setPlaceholderText("blank uses the name")
        self.language = QComboBox()
        self.language.addItems(["fa", "en"])
        self.sources = QPlainTextEdit()
        self.sources.setPlaceholderText("one path per line, or separated by commas")
        self.sources.setFixedHeight(90)
        self.move_files = QCheckBox("move the files instead of copying")
        self.dry_run = QCheckBox("probe only, write nothing")

        self.body.addRow("name", self.name)
        self.body.addRow("title", self.title)
        self.body.addRow("language", self.language)
        self.body.addRow("audio files", self.sources)
        self._layout.insertWidget(self._layout.count() - 1, self.move_files)
        self._layout.insertWidget(self._layout.count() - 1, self.dry_run)

    def values(self) -> dict[str, Any]:
        return {
            "name": self.name.text().strip(),
            "title": self.title.text().strip() or None,
            "language": self.language.currentText(),
            "sources": path_list(self.sources.toPlainText()),
            "move": self.move_files.isChecked(),
            "dry_run": self.dry_run.isChecked(),
        }


class AddSourcesDialog(_Base):
    """Attach more audio to an existing project."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Add audio", parent)
        self.sources = QPlainTextEdit()
        self.sources.setPlaceholderText("one path per line, or separated by commas")
        self.sources.setFixedHeight(120)
        self.move_files = QCheckBox("move the files instead of copying")
        self.body.addRow("audio files", self.sources)
        self._layout.insertWidget(self._layout.count() - 1, self.move_files)

    def values(self) -> dict[str, Any]:
        return {
            "sources": path_list(self.sources.toPlainText()),
            "move": self.move_files.isChecked(),
        }


class ExportDialog(_Base):
    """Write the transcript in the chosen formats."""

    def __init__(
        self,
        project: str,
        parent: QWidget | None = None,
        *,
        default_formats: tuple[str, ...] = ("txt", "srt", "vtt", "md", "json"),
        revisions: list[tuple[str, str]] | None = None,
    ) -> None:
        super().__init__(f"Export {project}", parent)
        self.formats = _FormatBox()
        self.formats.set_defaults(default_formats)
        self.revision = QComboBox()
        self.revision.addItem("Engine output", "")
        for revision_id, name in revisions or []:
            self.revision.addItem(name, revision_id)
        self.out = QLineEdit()
        self.out.setPlaceholderText("blank writes into the project")
        self.input_path = QLineEdit()
        self.input_path.setPlaceholderText("blank uses the project final")
        self.use_range = QCheckBox("export selected time range")
        self.start = QDoubleSpinBox()
        self.start.setRange(0.0, 10_000_000.0)
        self.start.setSuffix(" s")
        self.end = QDoubleSpinBox()
        self.end.setRange(0.0, 10_000_000.0)
        self.end.setSpecialValueText("end of transcript")
        self.end.setSuffix(" s")
        self.start.setEnabled(False)
        self.end.setEnabled(False)
        self.use_range.toggled.connect(self.start.setEnabled)
        self.use_range.toggled.connect(self.end.setEnabled)
        self.dry_run = QCheckBox("dry run, write nothing")
        self.body.addRow("revision", self.revision)
        self.body.addRow("formats", self.formats)
        self.body.addRow("output directory", self.out)
        self.body.addRow("transcript json", self.input_path)
        self.body.addRow("range", self.use_range)
        self.body.addRow("start", self.start)
        self.body.addRow("end", self.end)
        self._layout.insertWidget(self._layout.count() - 1, self.dry_run)

    def values(self) -> dict[str, Any]:
        text = self.input_path.text().strip()
        return {
            "formats": self.formats.selected() or None,
            "out": Path(self.out.text().strip()) if self.out.text().strip() else None,
            "input_path": Path(text) if text else None,
            "revision_id": str(self.revision.currentData()) or None,
            "start": self.start.value() if self.use_range.isChecked() else 0.0,
            "end": (self.end.value() or None) if self.use_range.isChecked() else None,
            "dry_run": self.dry_run.isChecked(),
        }


class RecordDialog(_Base):
    """Capture a wav from a microphone."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Record", parent)
        self.output = QLineEdit("recording.wav")
        self.device = QSpinBox()
        self.device.setRange(-1, 64)
        self.device.setSpecialValueText("default")
        self.sample_rate = QSpinBox()
        self.sample_rate.setRange(8_000, 192_000)
        self.sample_rate.setValue(16_000)
        self.channels = QSpinBox()
        self.channels.setRange(1, 2)
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.0, 86_400.0)
        self.duration.setSpecialValueText("until stopped")
        self.body.addRow("output wav", self.output)
        self.body.addRow("input device", self.device)
        self.body.addRow("sample rate", self.sample_rate)
        self.body.addRow("channels", self.channels)
        self.body.addRow("seconds", self.duration)

    def values(self) -> dict[str, Any]:
        return {
            "output": Path(self.output.text().strip()),
            "device": self.device.value() if self.device.value() >= 0 else None,
            "sample_rate": self.sample_rate.value(),
            "channels": self.channels.value(),
            "duration": self.duration.value() or None,
        }


class ConvertDialog(_Base):
    """Convert a Whisper checkpoint into CTranslate2 format."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Convert model", parent)
        self.repo = QLineEdit()
        self.repo.setPlaceholderText("owner/model")
        self.out = QLineEdit()
        self.out.setPlaceholderText("where the build goes")
        self.quantization = QLineEdit("int8")
        self.compute_type = QLineEdit("int8_float16")
        self.force = QCheckBox("overwrite an existing conversion")
        self.dry_run = QCheckBox("dry run, convert nothing")
        self.body.addRow("HF repo id", self.repo)
        self.body.addRow("output directory", self.out)
        self.body.addRow("quantization", self.quantization)
        self.body.addRow("compute type", self.compute_type)
        self._layout.insertWidget(self._layout.count() - 1, self.force)
        self._layout.insertWidget(self._layout.count() - 1, self.dry_run)

    def values(self) -> dict[str, Any]:
        return {
            "repo": self.repo.text().strip(),
            "out": Path(self.out.text().strip()),
            "quantization": self.quantization.text().strip() or "int8",
            "compute_type": self.compute_type.text().strip() or "int8_float16",
            "force": self.force.isChecked(),
            "dry_run": self.dry_run.isChecked(),
        }


class ConfigSetDialog(_Base):
    """Persist one dotted configuration key."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Config set", parent)
        self.key = QLineEdit()
        self.key.setPlaceholderText("chunking.target_seconds")
        self.value = QLineEdit()
        self.value.setPlaceholderText("18, true, or any text")
        self.body.addRow("dotted key", self.key)
        self.body.addRow("value", self.value)

    def values(self) -> tuple[str, str]:
        return self.key.text().strip(), self.value.text().strip()


class ConfigGetDialog(_Base):
    """Read one dotted configuration key."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Config get", parent)
        self.key = QLineEdit()
        self.key.setPlaceholderText("chunking.target_seconds")
        self.body.addRow("dotted key", self.key)

    def value(self) -> str:
        return self.key.text().strip()


class CleanDialog(_Base):
    """Choose what a clean removes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Clean", parent)
        self.cache = QCheckBox("also drop the chunk cache")
        self.body.addRow("derived artefacts", QLabel("prepared audio and chunk wavs"))
        self._layout.insertWidget(self._layout.count() - 1, self.cache)

    def drop_cache(self) -> bool:
        return self.cache.isChecked()


class ConfirmDialog(QDialog):
    """A yes or no question about a destructive action."""

    def __init__(self, question: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Confirm")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(question))
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        confirm = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if confirm is not None:
            confirm.setText("Delete")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class InfoDialog(QDialog):
    """A read-only panel of text: doctor output, catalog, config, probe."""

    def __init__(self, title: str, body: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 620)
        layout = QVBoxLayout(self)
        view = QPlainTextEdit(body)
        view.setReadOnly(True)
        view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        view.setStyleSheet("font-family: monospace;")
        layout.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
        self.body = body


class TableDialog(QDialog):
    """A report as one or more tables with sortable columns.

    The doctor output, the model catalog, the quantized variants, the
    configuration paths and the environment overrides are all tabular.
    Printing them as fixed width text means the reader keeps the columns
    aligned by eye, and it means the columns cannot be sorted.
    """

    def __init__(
        self,
        title: str,
        sections: list[tuple[str, list[str], list[list[str]]]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(960, 600)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        for heading, columns, rows in sections:
            if heading:
                label = QLabel(heading)
                label.setStyleSheet("font-weight: bold;")
                layout.addWidget(label)
            table = QTableWidget(len(rows), len(columns))
            table.setHorizontalHeaderLabels(columns)
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            table.setAlternatingRowColors(True)
            header = table.verticalHeader()
            if header is not None:
                header.setVisible(False)
            for row_index, row in enumerate(rows):
                for column_index, value in enumerate(row):
                    table.setItem(row_index, column_index, QTableWidgetItem(str(value)))
            table.resizeColumnsToContents()
            # The columns can be sorted, which is what a table is for. The
            # sorting is turned on after the rows are in, or the table
            # would reorder itself under the filling.
            table.setSortingEnabled(True)
            layout.addWidget(table, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class _FormatBox(QWidget):
    """A row of checkboxes, one per export format."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.boxes: dict[str, QCheckBox] = {}
        for name in EXPORT_FORMATS:
            box = QCheckBox(name)
            layout.addWidget(box)
            self.boxes[name] = box

    def set_defaults(self, names: tuple[str, ...]) -> None:
        for name, box in self.boxes.items():
            box.setChecked(name in names)

    def selected(self) -> list[str]:
        return [name for name, box in self.boxes.items() if box.isChecked()]


class ProbeDialog(_Base):
    """Inspect audio files without decoding them."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Probe audio", parent)
        self.paths = QPlainTextEdit()
        self.paths.setPlaceholderText("one path per line, or separated by commas")
        self.paths.setFixedHeight(120)
        self.body.addRow("files", self.paths)

    def values(self) -> list[Path]:
        return path_list(self.paths.toPlainText())


class TranscriptRangeDialog(_Base):
    """Bound the transcript view by time."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Transcript range", parent)
        self.start = QDoubleSpinBox()
        self.start.setRange(0.0, 1_000_000.0)
        self.end = QDoubleSpinBox()
        self.end.setRange(0.0, 1_000_000.0)
        self.end.setSpecialValueText("to the end")
        self.limit = QSpinBox()
        self.limit.setRange(1, 100_000)
        self.limit.setValue(30)
        self.body.addRow("from seconds", self.start)
        self.body.addRow("to seconds", self.end)
        self.body.addRow("max segments", self.limit)

    def values(self) -> dict[str, Any]:
        end = self.end.value()
        return {
            "start": self.start.value(),
            "end": end if end else None,
            "limit": self.limit.value(),
        }
