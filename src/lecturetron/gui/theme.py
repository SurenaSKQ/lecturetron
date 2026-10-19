"""The colours the window draws with.

One place, so the state colours, the confidence tints and the chunk
colours agree with each other, and so they follow the platform's light
and dark settings instead of being hardcoded per widget.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtGui import QColor, QPalette

__all__ = ["Theme", "theme_for"]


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
    return Theme(
        text=palette.color(QPalette.ColorRole.WindowText),
        dim=palette.color(QPalette.ColorRole.PlaceholderText),
        accent=palette.color(QPalette.ColorRole.Highlight),
        good=QColor("#81c784") if dark else QColor("#2e7d32"),
        warn=QColor("#ffb74d") if dark else QColor("#b26a00"),
        bad=QColor("#ef5350") if dark else QColor("#c62828"),
        track=palette.color(QPalette.ColorRole.AlternateBase),
        rule=palette.color(QPalette.ColorRole.Mid),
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
