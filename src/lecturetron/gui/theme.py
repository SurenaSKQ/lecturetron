"""The colours the window draws with.

One place, so the state colours, the confidence tints and the chunk
colours agree with each other, and so they follow the platform's light
and dark settings instead of being hardcoded per widget.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication, QWidget

__all__ = [
    "DESIGN_TOKENS",
    "PARTOW_PALETTES",
    "STATE_COLOURS",
    "STATE_LABELS",
    "Theme",
    "apply_partow_theme",
    "mix",
    "state_colour",
    "state_label",
    "theme_for",
]

# Shared geometry and semantic labels keep new workspace pages visually aligned.
DESIGN_TOKENS = {
    "space_1": 4,
    "space_2": 8,
    "space_3": 12,
    "space_4": 16,
    "radius": 0,
    "border_width": 1,
    "control_small": 24,
    "control": 28,
    "control_large": 36,
    "row": 30,
    "rail": 46,
    "explorer": 232,
    "inspector": 284,
    "confidence_good": "good",
    "confidence_warn": "warn",
    "confidence_bad": "bad",
}


# The Partow mockup defines these colors directly. Keep the palette in one
# place so QPalette and QSS controls receive the same values.
PARTOW_PALETTES = {
    "light": {
        "chrome": "#E0E0E0",
        "pane": "#EBEBEB",
        "paper": "#F3F3F0",
        "rail": "#D9DAD8",
        "hover": "#DDDFDC",
        "line": "#BBBFBB",
        "rule": "#D3D5D1",
        "control": "#777C78",
        "ink": "#242925",
        "muted": "#555D58",
        "blue": "#185887",
        "blue_hover": "#124B76",
        "blue_active": "#0D3859",
        "selection": "#DAE5EC",
        "teal": "#086861",
        "violet": "#674B87",
        "green": "#356247",
        "amber": "#87500C",
        "warn_bg": "#F4E7CC",
        "red": "#992F31",
        "error_bg": "#F1DEDE",
        "field": "#FFFFFF",
        "wave_silence": "#D3D5D1",
        "wave_speech": "#555D58",
    },
    "dark": {
        "chrome": "#222729",
        "pane": "#2A3032",
        "paper": "#191D1F",
        "rail": "#1F2426",
        "hover": "#353D40",
        "line": "#4B5356",
        "rule": "#343C3F",
        "control": "#838E91",
        "ink": "#E4E8E6",
        "muted": "#ABB5B4",
        "blue": "#91C9F0",
        "blue_hover": "#ADD9F6",
        "blue_active": "#77B7E5",
        "selection": "#293F50",
        "teal": "#86CEC0",
        "violet": "#C7B1E5",
        "green": "#9BCDAD",
        "amber": "#E9BC76",
        "warn_bg": "#3B3124",
        "red": "#F5A3A0",
        "error_bg": "#432C2D",
        "field": "#1F2426",
        "wave_silence": "#343C3F",
        "wave_speech": "#838E91",
    },
}


def apply_partow_theme(widget: QWidget, mode: str = "system") -> str:
    """Apply the selected Partow palette to a window and return its mode."""
    if mode == "system":
        mode = (
            "dark"
            if QApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128
            else "light"
        )
    selected = mode if mode in PARTOW_PALETTES else "light"
    colors = PARTOW_PALETTES[selected]
    palette = widget.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(colors["pane"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(colors["ink"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(colors["field"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(colors["paper"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(colors["ink"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(colors["chrome"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(colors["ink"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(colors["blue"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(colors["field"]))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(colors["muted"]))
    palette.setColor(QPalette.ColorRole.Mid, QColor(colors["muted"]))
    widget.setPalette(palette)
    widget.setProperty("partowMode", selected)
    widget.setStyleSheet(_partow_stylesheet(colors))
    return selected


def _partow_stylesheet(colors: dict[str, str]) -> str:
    """Build QSS from the selected design tokens."""
    return f"""
        QWidget {{
            color: {colors["ink"]};
            font-family: "Segoe UI";
            font-size: 13px;
            selection-background-color: {colors["selection"]};
            selection-color: {colors["ink"]};
        }}
        QMainWindow, QDialog {{ background: {colors["pane"]}; }}
        QWidget#central-workspace {{ background: {colors["pane"]}; }}
        QMenuBar, QToolBar {{
            background: {colors["chrome"]};
            border: 0;
            border-bottom: 1px solid {colors["line"]};
            spacing: 2px;
        }}
        QMenuBar::item {{ padding: 5px 9px; background: transparent; }}
        QMenuBar::item:selected, QMenu::item:selected {{ background: {colors["hover"]}; }}
        QMenu {{ background: {colors["paper"]}; border: 1px solid {colors["line"]}; }}
        QMenu::item {{ padding: 5px 22px; }}
        QToolBar {{ min-height: 34px; padding: 2px 7px; }}
        QToolBar QToolButton {{ min-height: 26px; padding: 2px 8px; }}
        QLabel#brand-name {{ font-size: 15px; font-weight: 600; }}
        QLabel#workspace-header {{ font-size: 16px; font-weight: 600; }}
        QLabel[role="title"] {{ font-size: 20px; font-weight: 600; }}
        QLabel[role="section-title"] {{ font-size: 14px; font-weight: 600; }}
        QLabel[role="metric"] {{ font-size: 22px; font-weight: 600; }}
        QLabel[role="muted"] {{ color: {colors["muted"]}; }}
        QLabel#workspace-context {{ color: {colors["muted"]}; font-size: 12px; }}
        QFrame#workspace-explorer {{ background: {colors["rail"]}; border-right: 1px solid {colors["line"]}; }}
        QFrame#workspace-rail {{ background: {colors["rail"]}; border-right: 1px solid {colors["line"]}; }}
        QFrame#workspace-inspector {{ background: {colors["rail"]}; border-left: 1px solid {colors["line"]}; }}
        QFrame#workspace-page {{ background: {colors["paper"]}; border: 1px solid {colors["line"]}; }}
        QStackedWidget#workspace-page {{ background: {colors["paper"]}; border: 1px solid {colors["line"]}; }}
        QWidget#page-projects, QWidget#page-overview, QWidget#page-transcript, QWidget#page-audio, QWidget#page-runs, QWidget#page-exports, QScrollArea#page-settings {{ background: {colors["paper"]}; }}
        QWidget#page-heading {{ background: {colors["paper"]}; border-bottom: 1px solid {colors["rule"]}; }}
        QFrame#project-import-panel {{ background: {colors["paper"]}; border: 1px solid {colors["line"]}; }}
        QLabel#page-title {{ font-size: 18px; font-weight: 600; }}
        QLabel#page-subtitle {{ color: {colors["muted"]}; font-size: 12px; }}
        QStackedWidget#workspace-page > QWidget {{ background: {colors["paper"]}; }}
        QFrame[role="card"] {{ background: {colors["paper"]}; border: 1px solid {colors["line"]}; }}
        QFrame#workspace-inspector QLabel {{ background: transparent; }}
        QSplitter::handle {{ background: {colors["line"]}; }}
        QSplitter::handle:horizontal {{ width: 1px; }}
        QListWidget, QTreeWidget, QTableWidget, QPlainTextEdit, QTextEdit {{
            background: {colors["field"]};
            alternate-background-color: {colors["paper"]};
            border: 1px solid {colors["line"]};
            gridline-color: {colors["rule"]};
            outline: 0;
        }}
        QListWidget::item, QTreeWidget::item {{ min-height: 26px; padding: 2px 5px; border-bottom: 1px solid {colors["rule"]}; }}
        QListWidget::item:selected, QTreeWidget::item:selected {{ background: {colors["selection"]}; color: {colors["ink"]}; border-left: 3px solid {colors["blue"]}; }}
        QHeaderView::section {{ background: {colors["chrome"]}; color: {colors["ink"]}; border: 0; border-right: 1px solid {colors["line"]}; border-bottom: 1px solid {colors["line"]}; padding: 5px 7px; font-weight: 600; }}
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
            background: {colors["field"]};
            border: 1px solid {colors["control"]};
            padding: 3px 6px;
            min-height: 22px;
        }}
        QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{ border: 2px solid {colors["blue"]}; }}
        QPushButton, QToolButton {{
            background: {colors["chrome"]};
            border: 1px solid {colors["control"]};
            padding: 4px 10px;
            min-height: 22px;
        }}
        QPushButton:hover, QToolButton:hover {{ background: {colors["hover"]}; }}
        QPushButton:pressed, QToolButton:pressed, QPushButton:checked, QToolButton:checked {{ background: {colors["selection"]}; border-color: {colors["blue"]}; }}
        QPushButton[primary="true"], QToolButton[primary="true"] {{ color: {colors["field"]}; background: {colors["blue"]}; border-color: {colors["blue"]}; font-weight: 600; }}
        QPushButton[primary="true"]:hover, QToolButton[primary="true"]:hover {{ background: {colors["blue_hover"]}; }}
        QPushButton:disabled, QToolButton:disabled {{ color: {colors["muted"]}; background: {colors["pane"]}; }}
        QCheckBox {{ spacing: 6px; }}
        QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {colors["control"]}; background: {colors["field"]}; }}
        QCheckBox::indicator:checked {{ background: {colors["blue"]}; border-color: {colors["blue"]}; }}
        QGroupBox {{ border: 1px solid {colors["line"]}; margin-top: 11px; padding: 9px 7px 7px 7px; font-weight: 600; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {colors["muted"]}; }}
        QTabWidget::pane {{ background: {colors["paper"]}; border: 1px solid {colors["line"]}; }}
        QTabBar::tab {{ background: {colors["chrome"]}; border: 1px solid {colors["line"]}; padding: 5px 10px; min-height: 22px; }}
        QTabBar::tab:selected {{ background: {colors["paper"]}; border-bottom-color: {colors["paper"]}; }}
        QStatusBar {{ background: {colors["chrome"]}; border-top: 1px solid {colors["line"]}; }}
        QScrollBar:vertical {{ background: {colors["pane"]}; width: 12px; margin: 0; }}
        QScrollBar::handle:vertical {{ background: {colors["control"]}; min-height: 24px; }}
        QScrollBar:horizontal {{ background: {colors["pane"]}; height: 12px; margin: 0; }}
        QScrollBar::handle:horizontal {{ background: {colors["control"]}; min-width: 24px; }}
        QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
        QProgressBar {{ border: 1px solid {colors["line"]}; background: {colors["field"]}; text-align: center; min-height: 14px; }}
        QProgressBar::chunk {{ background: {colors["teal"]}; }}
        QToolTip {{ background: {colors["paper"]}; color: {colors["ink"]}; border: 1px solid {colors["line"]}; padding: 3px 5px; }}
    """


@dataclass(frozen=True, slots=True)
class Theme:
    """The colours one view draws with."""

    text: QColor
    dim: QColor
    accent: QColor
    good: QColor
    warn: QColor
    bad: QColor
    track: QColor
    rule: QColor
    selection: QColor


def theme_for(palette: QPalette) -> Theme:
    """The theme that matches a palette.

    The verdicts keep their meaning in both schemes, and the darker
    shades are the ones used on a light background.
    """
    window = palette.color(QPalette.ColorRole.Window)
    dark = window.lightness() < 128
    colors = PARTOW_PALETTES["dark" if dark else "light"]
    return Theme(
        text=palette.color(QPalette.ColorRole.WindowText),
        dim=palette.color(QPalette.ColorRole.PlaceholderText),
        accent=palette.color(QPalette.ColorRole.Highlight),
        good=QColor(colors["green"]),
        warn=QColor(colors["amber"]),
        bad=QColor(colors["red"]),
        track=QColor(colors["paper"]),
        rule=QColor(colors["line"]),
        selection=palette.color(QPalette.ColorRole.Highlight),
    )


def mix(low: QColor, high: QColor, ratio: float) -> QColor:
    """The colour between two, at a ratio of zero to one."""
    ratio = max(0.0, min(1.0, ratio))
    return QColor(
        int(low.red() + (high.red() - low.red()) * ratio),
        int(low.green() + (high.green() - low.green()) * ratio),
        int(low.blue() + (high.blue() - low.blue()) * ratio),
    )


#: Which theme colour each project state wears.
STATE_COLOURS = {
    "done": "good",
    "running": "accent",
    "failed": "bad",
    "interrupted": "warn",
    "broken": "bad",
    "pending": "dim",
}

#: How each project state is spelled out, since a coloured dot says nothing
#: on its own.
STATE_LABELS = {
    "done": "transcribed",
    "running": "running",
    "failed": "failed",
    "interrupted": "interrupted",
    "broken": "broken",
    "pending": "waiting to run",
}


def state_colour(state: str, theme: Theme) -> QColor:
    """The colour of a project state."""
    return getattr(theme, STATE_COLOURS.get(state, "dim"))


def state_label(state: str) -> str:
    """How a project state is spelled out."""
    return STATE_LABELS.get(state, state)
