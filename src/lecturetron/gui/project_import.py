"""Inline project and audio import controls for the Projects workspace."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QStandardItemModel
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class ProjectImportPanel(QWidget):
    """Create a project or attach audio without leaving the workspace."""

    submitted = pyqtSignal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("project-import-panel")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)

        heading = QLabel("Import audio")
        heading.setProperty("role", "section-title")
        layout.addWidget(heading)
        self.mode = QComboBox(self)
        self.mode.setAccessibleName("Audio import destination")
        self.mode.addItem("Create a new project", "create")
        self.mode.addItem("Add audio to selected project", "add")
        self.mode.currentIndexChanged.connect(self._render_mode)
        layout.addWidget(self.mode)

        self.create_fields = QWidget(self)
        create_form = QFormLayout(self.create_fields)
        create_form.setContentsMargins(0, 0, 0, 0)
        self.name = QLineEdit(self.create_fields)
        self.name.setPlaceholderText("for example: CS101 week 3")
        self.name.setAccessibleName("New project name")
        self.title = QLineEdit(self.create_fields)
        self.title.setPlaceholderText("Defaults to the project name")
        self.title.setAccessibleName("Project display title")
        self.language = QComboBox(self.create_fields)
        self.language.setAccessibleName("Project transcript language")
        self.language.addItem("Persian", "fa")
        self.language.addItem("English", "en")
        create_form.addRow("Project name", self.name)
        create_form.addRow("Display title", self.title)
        create_form.addRow("Language", self.language)
        layout.addWidget(self.create_fields)

        self.sources = QPlainTextEdit(self)
        self.sources.setAccessibleName("Audio files to import")
        self.sources.setPlaceholderText("Paste one path per line, or browse for audio files")
        self.sources.setFixedHeight(82)
        layout.addWidget(self.sources)

        actions = QHBoxLayout()
        self.browse_button = QPushButton("Browse files…", self)
        self.browse_button.clicked.connect(self._browse)
        actions.addWidget(self.browse_button)
        self.move_files = QCheckBox("Move files into the project", self)
        actions.addWidget(self.move_files)
        self.dry_run = QCheckBox("Preview only", self)
        actions.addWidget(self.dry_run)
        actions.addStretch(1)
        self.submit_button = QPushButton("Create project and import", self)
        self.submit_button.setAccessibleName("Create project or add selected audio")
        self.submit_button.clicked.connect(self.submit)
        actions.addWidget(self.submit_button)
        layout.addLayout(actions)
        self._render_mode()

    def set_mode(self, mode: str) -> None:
        index = self.mode.findData(mode)
        model = self.mode.model()
        item = model.item(index) if index >= 0 and isinstance(model, QStandardItemModel) else None
        if index >= 0 and (item is None or item.isEnabled()):
            self.mode.setCurrentIndex(index)

    def set_existing_project_available(self, available: bool) -> None:
        index = self.mode.findData("add")
        if index >= 0:
            model = self.mode.model()
            item = model.item(index) if isinstance(model, QStandardItemModel) else None
            if item is not None:
                item.setEnabled(available)
        if not available and self.mode.currentData() == "add":
            self.set_mode("create")

    def values(self) -> dict[str, Any]:
        return {
            "mode": self.mode.currentData(),
            "name": self.name.text().strip(),
            "title": self.title.text().strip() or None,
            "language": self.language.currentData(),
            "sources_text": self.sources.toPlainText(),
            "move": self.move_files.isChecked(),
            "dry_run": self.dry_run.isChecked(),
        }

    def submit(self) -> None:
        self.submitted.emit(self.values())

    def clear_sources(self) -> None:
        self.sources.clear()

    def _render_mode(self, _index: int = -1) -> None:
        creating = self.mode.currentData() == "create"
        self.create_fields.setVisible(creating)
        self.dry_run.setVisible(creating)
        self.submit_button.setText(
            "Create project and import" if creating else "Add audio to selected project"
        )

    def _browse(self) -> None:
        paths, _selected_filter = QFileDialog.getOpenFileNames(
            self,
            "Choose audio files",
            "",
            "Audio files (*.wav *.mp3 *.m4a *.flac *.ogg *.opus *.aac *.wma);;All files (*)",
        )
        if not paths:
            return
        existing = self.sources.toPlainText().rstrip()
        addition = "\n".join(paths)
        self.sources.setPlainText(f"{existing}\n{addition}" if existing else addition)
