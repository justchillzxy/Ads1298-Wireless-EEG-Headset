"""Restrained matte dark-graphite bench-instrument theme for PyQt5 + PyQtGraph."""

from typing import Dict

from PyQt5 import QtGui, QtWidgets
import pyqtgraph as pg

from config import (
    STATE_BLINK,
    STATE_FOCUS,
    STATE_LEFT,
    STATE_NEUTRAL_HOVER,
    STATE_REST,
    STATE_RIGHT,
)

PALETTE: Dict[str, str] = {
    "bg_window": "#10141B",
    "bg_panel": "#151A23",
    "bg_elevated": "#1C232F",
    "bg_plot": "#0B0E14",
    "bg_input": "#0E1219",
    "bg_control": "#1C232F",
    "bg_hover": "#252E3D",
    "window_bg": "#10141B",
    "panel_bg": "#151A23",
    "plot_bg": "#0B0E14",
    "control_bg": "#1C232F",
    "control_hover": "#252E3D",
    "border": "#242D3B",
    "border_strong": "#334155",
    "text": "#E2E8F0",
    "text_muted": "#8B98AD",
    "text_dim": "#73829A",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "ok": "#22C55E",
    "warn": "#EAB308",
    "fault": "#EF4444",
    "grid": "#1E2633",
}

# Desaturated clinical trace colors keyed strictly to Rev 1.3 CHANNEL_NAMES (O2..O1)
CHANNEL_COLORS: Dict[str, str] = {
    "O2": "#5DA9E9",  # posterior right
    "P4": "#4CC9B0",  # parietal right
    "C4": "#E0A96D",  # motor right
    "F4": "#E07A7A",  # frontal right
    "F3": "#C782E8",  # frontal left
    "C3": "#7BC96F",  # motor left
    "P3": "#64B6AC",  # parietal left
    "O1": "#8FAADC",  # posterior left
}

STATE_ACCENTS: Dict[str, str] = {
    STATE_REST: "#94A3B8",
    STATE_BLINK: "#F59E0B",
    STATE_FOCUS: "#3B82F6",
    STATE_LEFT: "#7BC96F",
    STATE_RIGHT: "#E0A96D",
    STATE_NEUTRAL_HOVER: "#EF4444",
    "E-STOP": "#EF4444",
}

BENCH_QSS = f"""
QMainWindow {{
    background-color: {PALETTE['bg_window']};
}}
QWidget {{
    color: {PALETTE['text']};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}}
QLabel, QSlider, QStackedWidget {{
    background: transparent;
}}
QFrame#panel, QFrame[role="panel"], QGroupBox {{
    background-color: {PALETTE['bg_panel']};
    border: 1px solid {PALETTE['border']};
    border-radius: 4px;
}}
QFrame[role="toolbar"] {{
    background-color: {PALETTE['bg_panel']};
    border: 1px solid {PALETTE['border']};
    border-radius: 4px;
}}
QGroupBox {{
    margin-top: 13px;
    padding: 7px 7px 6px 7px;
    font-weight: 600;
    color: {PALETTE['text_muted']};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 4px;
    background-color: {PALETTE['bg_window']};
    font-size: 10px;
    letter-spacing: 0.6px;
}}
QLabel[role="section"] {{
    color: {PALETTE['text_muted']};
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.7px;
    background: transparent;
}}
QLabel[role="mono"], QLabel[mono="true"] {{
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11px;
    background: transparent;
}}
QPushButton, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {PALETTE['bg_elevated']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['border_strong']};
    border-radius: 3px;
    padding: 3px 8px;
    min-height: 20px;
}}
QComboBox {{
    background-color: {PALETTE['bg_elevated']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['border_strong']};
    border-radius: 3px;
    padding: 3px 22px 3px 8px;
    min-height: 20px;
}}
QComboBox::drop-down {{
    border: none;
    width: 18px;
}}
QComboBox QAbstractItemView {{
    background-color: {PALETTE['bg_elevated']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['border_strong']};
    selection-background-color: {PALETTE['accent']};
    selection-color: #FFFFFF;
    outline: 0;
}}
QPushButton:hover, QComboBox:hover, QSpinBox:hover {{
    background-color: {PALETTE['bg_hover']};
    border-color: #475569;
}}
QPushButton:pressed {{
    background-color: {PALETTE['bg_window']};
}}
QPushButton:checked {{
    background-color: {PALETTE['accent']};
    border-color: {PALETTE['accent']};
    color: #FFFFFF;
    font-weight: 600;
}}
QPushButton[role="record"]:checked {{
    background-color: #991B1B;
    border-color: #F87171;
    color: #FFFFFF;
    font-weight: 600;
}}
QPushButton[role="freeze"]:checked {{
    background-color: #92400E;
    border-color: #F59E0B;
    color: #FEF3C7;
    font-weight: 600;
}}
QPushButton[role="engage"]:checked {{
    background-color: #166534;
    border-color: {PALETTE['ok']};
    color: #DCFCE7;
    font-weight: 600;
}}
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled {{
    color: {PALETTE['text_dim']};
    border-color: {PALETTE['border']};
}}
QPushButton[role="danger"] {{
    background-color: #B91C1C;
    border-color: #F87171;
    color: #FFFFFF;
    font-weight: 700;
}}
QPushButton[role="danger"]:hover {{
    background-color: #DC2626;
    border-color: #FCA5A5;
}}
QCheckBox {{
    spacing: 5px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 13px;
    height: 13px;
    border: 1px solid {PALETTE['border_strong']};
    border-radius: 2px;
    background-color: {PALETTE['bg_input']};
}}
QCheckBox::indicator:checked {{
    background-color: {PALETTE['accent']};
    border-color: {PALETTE['accent']};
}}
QToolTip {{
    background-color: {PALETTE['bg_elevated']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['border_strong']};
    padding: 4px 6px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 10px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {PALETTE['bg_elevated']};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {PALETTE['accent']};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {PALETTE['text']};
    border: 1px solid {PALETTE['border_strong']};
    width: 11px;
    height: 11px;
    margin: -4px 0;
    border-radius: 5px;
}}
QStatusBar {{
    background-color: {PALETTE['bg_panel']};
    color: {PALETTE['text_muted']};
    border-top: 1px solid {PALETTE['border']};
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11px;
}}
QSplitter::handle {{
    background-color: {PALETTE['bg_window']};
    width: 5px;
    height: 5px;
}}
QScrollArea#inspectorScroll, QWidget#inspectorContainer {{
    background-color: {PALETTE['bg_window']};
    border: none;
}}
QScrollBar:vertical {{
    background: {PALETTE['bg_window']};
    width: 7px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {PALETTE['border_strong']};
    min-height: 24px;
    border-radius: 3px;
}}
QScrollBar::handle:vertical:hover {{
    background: #475569;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
    height: 0px;
}}
"""

STYLESHEET = BENCH_QSS


def mono_font(size: int = 9, bold: bool = False) -> QtGui.QFont:
    weight = QtGui.QFont.Bold if bold else QtGui.QFont.Normal
    font = QtGui.QFont("Cascadia Mono", int(size), weight)
    font.setStyleHint(QtGui.QFont.Monospace)
    font.setFixedPitch(True)
    return font


def apply_bench_theme(app: QtWidgets.QApplication) -> None:
    already_applied = (
        bool(app.property("_bench_theme_applied"))
        and app.styleSheet() == BENCH_QSS
        and app.palette().color(QtGui.QPalette.Text).name().lower() == PALETTE["text"].lower()
    )
    if not already_applied:
        app.setStyle("Fusion")
        pal = QtGui.QPalette()
        pal.setColor(QtGui.QPalette.Window, QtGui.QColor(PALETTE["bg_window"]))
        pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor(PALETTE["text"]))
        pal.setColor(QtGui.QPalette.Base, QtGui.QColor(PALETTE["bg_plot"]))
        pal.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(PALETTE["bg_panel"]))
        pal.setColor(QtGui.QPalette.Text, QtGui.QColor(PALETTE["text"]))
        pal.setColor(QtGui.QPalette.ToolTipBase, QtGui.QColor(PALETTE["bg_elevated"]))
        pal.setColor(QtGui.QPalette.ToolTipText, QtGui.QColor(PALETTE["text"]))
        if hasattr(QtGui.QPalette, "PlaceholderText"):
            pal.setColor(QtGui.QPalette.PlaceholderText, QtGui.QColor(PALETTE["text_dim"]))
        pal.setColor(QtGui.QPalette.Button, QtGui.QColor(PALETTE["bg_elevated"]))
        pal.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(PALETTE["text"]))
        pal.setColor(QtGui.QPalette.Highlight, QtGui.QColor(PALETTE["accent"]))
        pal.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor("#FFFFFF"))
        app.setPalette(pal)
        app.setStyleSheet(BENCH_QSS)
        app.setProperty("_bench_theme_applied", True)

    pg.setConfigOption("background", PALETTE["bg_plot"])
    pg.setConfigOption("foreground", PALETTE["text_muted"])
    pg.setConfigOption("antialias", False)
    pg.setConfigOption("useOpenGL", False)


def make_trace_pen(channel_name: str, width: float = 1.2) -> QtGui.QPen:
    color = CHANNEL_COLORS.get(channel_name, PALETTE["text"])
    return pg.mkPen(color=color, width=width)
