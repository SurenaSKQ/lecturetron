"""Reusable run configuration controls for the project workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLineEdit,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lecturetron.gui.dialogs import _FormatBox


class RunOptionsForm(QWidget):
    """Run settings with common choices visible and less-used choices grouped."""

    def __init__(
        self,
        parent: QWidget | None = None,
        profile: str = "",
        *,
        profiles: list[tuple[str, str]] | None = None,
        models: list[str] | None = None,
        variants: list[str] | None = None,
        default_formats: tuple[str, ...] = ("txt", "srt", "vtt", "md", "json"),
    ) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        basic_form = QFormLayout()
        root.addLayout(basic_form)

        self.profile = QComboBox(self)
        self.profile.addItem("Use configured profile", "")
        for name, description in profiles or []:
            self.profile.addItem(name, name)
            self.profile.setItemData(
                self.profile.count() - 1, description, Qt.ItemDataRole.ToolTipRole
            )
        self._select(self.profile, profile)

        self.model = QComboBox(self)
        self.model.addItem("Use configured model", "")
        for name in models or []:
            self.model.addItem(name, name)
        self.model.setEditable(True)

        self.device = QComboBox(self)
        for label, value in (
            ("Keep configured device", ""),
            ("Auto", "auto"),
            ("CUDA", "cuda"),
            ("CPU", "cpu"),
        ):
            self.device.addItem(label, value)

        self.language = QComboBox(self)
        self.language.addItem("Use configured language", "")
        self.language.addItem("Persian", "fa")
        self.language.addItem("English", "en")
        self.language.setEditable(True)
        basic_form.addRow("Profile", self.profile)
        basic_form.addRow("Model", self.model)
        basic_form.addRow("Device", self.device)
        basic_form.addRow("Language", self.language)

        self.config = QLineEdit(self)
        self.config.setPlaceholderText("Optional .toml path")
        self.quantization = QComboBox(self)
        self.quantization.addItem("Use configured quantization", "")
        for name in variants or []:
            self.quantization.addItem(name, name)
        self.quantization.setEditable(True)
        self.formats = _FormatBox(self)
        self.formats.set_defaults(default_formats)
        self.chunk_seconds = QDoubleSpinBox(self)
        self.chunk_seconds.setRange(0.0, 1800.0)
        self.chunk_seconds.setDecimals(1)
        self.chunk_seconds.setSpecialValueText("Default")
        self.beam_size = QSpinBox(self)
        self.beam_size.setRange(0, 20)
        self.beam_size.setSpecialValueText("Default")
        self.temperature = QDoubleSpinBox(self)
        self.temperature.setRange(-1.0, 2.0)
        self.temperature.setSingleStep(0.1)
        self.temperature.setSpecialValueText("Default")
        self.parallel = QSpinBox(self)
        self.parallel.setRange(0, 16)
        self.parallel.setSpecialValueText("Default")
        self.no_denoise = QCheckBox("Skip audio denoising", self)
        self.no_cache = QCheckBox("Do not reuse cached chunks", self)
        self.keep_chunks = QCheckBox("Keep per-chunk audio files", self)
        self.no_postprocess = QCheckBox("Skip transcript post-processing", self)
        self.dry_run = QCheckBox("Dry run with the echo backend", self)
        self.plan_only = QCheckBox("Plan only; do not load a model", self)

        self.advanced = QToolButton(self)
        self.advanced.setText("Advanced run options")
        self.advanced.setAccessibleName("Show advanced run options")
        self.advanced.setCheckable(True)
        self.advanced.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced.setAutoRaise(True)
        self.advanced.toggled.connect(self._show_advanced)
        root.addWidget(self.advanced)

        self.advanced_panel = QWidget(self)
        advanced_form = QFormLayout(self.advanced_panel)
        advanced_form.addRow("Configuration file", self.config)
        advanced_form.addRow("Quantization", self.quantization)
        advanced_form.addRow("Chunk length", self.chunk_seconds)
        advanced_form.addRow("Beam size", self.beam_size)
        advanced_form.addRow("Temperature", self.temperature)
        advanced_form.addRow("Parallel workers", self.parallel)
        advanced_form.addRow("Export formats", self.formats)
        for box in (
            self.no_denoise,
            self.no_cache,
            self.keep_chunks,
            self.no_postprocess,
            self.dry_run,
            self.plan_only,
        ):
            advanced_form.addRow(box)
        root.addWidget(self.advanced_panel)
        root.addStretch(1)
        self._show_advanced(False)

    def set_catalog(
        self,
        *,
        profiles: list[tuple[str, str]],
        models: list[str],
        variants: list[str],
    ) -> None:
        """Refresh catalog choices while keeping the user's current selections."""
        current_profile = self._value(self.profile)
        current_model = self._value(self.model)
        current_quantization = self._value(self.quantization)
        self.profile.clear()
        self.profile.addItem("Use configured profile", "")
        for name, description in profiles:
            self.profile.addItem(name, name)
            self.profile.setItemData(
                self.profile.count() - 1, description, Qt.ItemDataRole.ToolTipRole
            )
        self._select(self.profile, current_profile or "")
        self.model.clear()
        self.model.addItem("Use configured model", "")
        for name in models:
            self.model.addItem(name, name)
        self.model.setEditable(True)
        self._select(self.model, current_model or "")
        self.quantization.clear()
        self.quantization.addItem("Use configured quantization", "")
        for name in variants:
            self.quantization.addItem(name, name)
        self.quantization.setEditable(True)
        self._select(self.quantization, current_quantization or "")

    def options(self) -> dict[str, Any]:
        """Return plain values accepted by the shared ``lecturetron.ops`` API."""
        language = self.language.currentData()
        if self.language.currentIndex() == 0:
            language = None
        elif not language:
            language = self.language.currentText().strip() or None
        return {
            "config": Path(self.config.text()) if self.config.text().strip() else None,
            "profile": self._value(self.profile),
            "model": self._value(self.model),
            "device": self.device.currentData() or None,
            "language": language,
            "quantization": self._value(self.quantization),
            "chunk_seconds": self.chunk_seconds.value() or None,
            "beam_size": self.beam_size.value() or None,
            "temperature": self.temperature.value() if self.temperature.value() >= 0.0 else None,
            "parallel": self.parallel.value() or None,
            "formats": self.formats.selected() or None,
            "no_denoise": self.no_denoise.isChecked(),
            "no_cache": self.no_cache.isChecked(),
            "keep_chunks": self.keep_chunks.isChecked(),
            "no_postprocess": self.no_postprocess.isChecked(),
            "dry_run": self.dry_run.isChecked(),
            "plan_only": self.plan_only.isChecked(),
        }

    def select_profile(self, profile: str) -> None:
        """Select a profile by catalog value, retaining unknown saved names."""
        self._select(self.profile, profile)

    def selected_profile(self) -> str | None:
        """Return the selected profile, or ``None`` for configured defaults."""
        return self._value(self.profile)

    def _show_advanced(self, open_: bool) -> None:
        self.advanced_panel.setVisible(open_)
        self.advanced.setArrowType(Qt.ArrowType.DownArrow if open_ else Qt.ArrowType.RightArrow)

    @staticmethod
    def _select(combo: QComboBox, value: str) -> None:
        if not value:
            combo.setCurrentIndex(0)
            return
        index = combo.findData(value)
        if index < 0:
            combo.addItem(value, value)
            index = combo.count() - 1
        combo.setCurrentIndex(index)

    @staticmethod
    def _value(combo: QComboBox) -> str | None:
        if combo.currentIndex() == 0:
            return None
        data = combo.currentData()
        if data:
            return str(data)
        text = combo.currentText().strip()
        return text or None
