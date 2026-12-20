"""Bench-instrument PyQt5 + PyQtGraph console for the Rev 1.3 8-channel ADS1298 headset.

Waveforms render at 50 Hz while high-frequency numeric text labels throttle to
~12.5 Hz (updating state transitions, lock banners, sliders, and E-Stop immediately).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from config import (
    BLINK_PEAK_THRESHOLD_UV,
    BLINK_THRESHOLD_MAX_UV,
    BLINK_THRESHOLD_MIN_UV,
    CHANNEL_NAMES,
    DRONE_DISARM_RC,
    EMG_BETA_RATIO_CEILING,
    EMG_RATIO_CEILING_MAX,
    EMG_RATIO_CEILING_MIN,
    FOCUS_INDEX_THRESHOLD,
    FOCUS_THRESHOLD_MAX,
    FOCUS_THRESHOLD_MIN,
    FRONTAL_CHANNELS,
    NUM_CHANNELS,
    STATE_NEUTRAL_HOVER,
    UI_PLOT_WINDOW_SECONDS,
    UI_REFRESH_FPS,
    UI_TIMEBASE_OPTIONS_SEC,
)
from core.acquisition import SOURCE_SIMULATOR, SOURCES
from core.engine import LOCK_DSP_ERROR, LOCK_FAULT, LOCK_RECOVERING, LOCK_STALE, CoreEngine, EngineSnapshot
from core.safety_gate import STATUS_FAULT, ChannelSafetyStatus
from ui.scalp_map import STATUS_COLORS, ScalpContactMapWidget
from ui.theme import CHANNEL_COLORS, PALETTE, STATE_ACCENTS, apply_bench_theme, make_trace_pen, mono_font
from ui.widgets import DroneTelemetryPanel, LevelBar, make_panel

SCALE_OPTIONS_UV: Tuple[Tuple[str, float], ...] = (
    ("+/-50 uV", 50.0),
    ("+/-100 uV", 100.0),
    ("+/-250 uV", 250.0),
    ("+/-500 uV", 500.0),
)


class _ChannelGutterRow(QtWidgets.QWidget):
    """Fixed-width 124 px channel gutter row: color bar, mute toggle, contact dot, AC RMS."""

    muteToggled = QtCore.pyqtSignal(int, bool)

    def __init__(self, idx: int, name: str, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.idx = idx
        self.name = name
        self.setFixedWidth(124)

        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(2, 1, 4, 1)
        row.setSpacing(4)

        bar = QtWidgets.QFrame()
        bar.setFixedSize(3, 16)
        bar.setStyleSheet(f"background-color: {CHANNEL_COLORS.get(name, PALETTE['accent'])}; border: none;")
        row.addWidget(bar)

        self.mute_btn = QtWidgets.QPushButton(f"{idx + 1}:{name}")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setFixedWidth(44)
        self.mute_btn.setStyleSheet(
            f"QPushButton {{ padding: 1px 3px; min-height: 16px; font-family: Consolas; font-size: 9px; }}"
            f"QPushButton:checked {{ background-color: {PALETTE['bg_input']}; color: {PALETTE['text_dim']}; "
            f"border-color: {PALETTE['border']}; }}"
        )
        self.mute_btn.toggled.connect(lambda checked: self.muteToggled.emit(self.idx, checked))
        row.addWidget(self.mute_btn)

        self._dot_col = ""
        self._rms_fg = PALETTE["text_muted"]
        self._rms_text = "  0.0uV"

        self.dot = QtWidgets.QLabel()
        self.dot.setFixedSize(7, 7)
        self._set_dot_color(PALETTE["ok"])
        row.addWidget(self.dot)

        self.rms_lbl = QtWidgets.QLabel(self._rms_text)
        self.rms_lbl.setFont(mono_font(8))
        self.rms_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.rms_lbl.setFixedWidth(52)
        self.rms_lbl.setStyleSheet(f"color: {self._rms_fg}; background: transparent;")
        row.addWidget(self.rms_lbl)

    def _set_dot_color(self, hex_col: str) -> None:
        if hex_col != self._dot_col:
            self._dot_col = hex_col
            self.dot.setStyleSheet(f"background-color: {hex_col}; border-radius: 3px; border: none;")

    def update_status(self, st: ChannelSafetyStatus) -> None:
        col = STATUS_COLORS.get(st.status if st.active else "OFF", PALETTE["ok"])
        self._set_dot_color(col)
        rms_text = f"{st.rms_uv:5.1f}uV"
        if rms_text != self._rms_text:
            self._rms_text = rms_text
            self.rms_lbl.setText(rms_text)
        fg = PALETTE["fault"] if st.status == STATUS_FAULT else PALETTE["text_muted"]
        if fg != self._rms_fg:
            self._rms_fg = fg
            self.rms_lbl.setStyleSheet(f"color: {fg}; background: transparent;")


class BCIDashboardWindow(QtWidgets.QMainWindow):
    def __init__(
        self,
        engine: CoreEngine,
        refresh_fps: int = UI_REFRESH_FPS,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        app = QtWidgets.QApplication.instance()
        if isinstance(app, QtWidgets.QApplication):
            apply_bench_theme(app)

        super().__init__(parent)
        self.engine = engine
        self.refresh_fps = max(20, min(60, int(refresh_fps)))
        self._tick = 0
        self._flash_on = False
        self._frozen = False
        self._closed = False
        self._last_rendered_state = ""
        self._last_banner_cache: Tuple[str, str, str, str] = ("", "", "", "")
        self._last_badge_cache: Tuple[str, str, str, str] = ("", "", "", "")
        self._last_mode_text = ""
        self._ui_error = ""
        self._bp_ceil = 250.0
        self._last_gutter_bottom = 24
        self._scale_uv = 100.0
        self._timebase_sec = float(UI_PLOT_WINDOW_SECONDS)
        self._muted: List[bool] = [False] * NUM_CHANNELS

        self.setWindowTitle("ADS1298 Rev 1.3 Bench Console")
        self.resize(1440, 890)
        self._build_ui()
        self._bind_shortcuts()
        self._apply_vertical_scale(self._scale_uv)
        self._apply_timebase(self._timebase_sec)
        self._sync_threshold_controls()

        self._timer = QtCore.QTimer(self)
        self._timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(max(16, round(1000 / self.refresh_fps)))

    def _lane_offset(self, idx: int) -> float:
        return float(NUM_CHANNELS - 1 - idx) * (self._scale_uv * 2.2)

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(8, 6, 8, 4)
        root.setSpacing(6)

        root.addWidget(self._build_top_toolbar())

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_scope_column())
        splitter.addWidget(self._build_inspector_column())
        splitter.setStretchFactor(0, 70)
        splitter.setStretchFactor(1, 30)
        splitter.setSizes([1000, 420])
        root.addWidget(splitter, stretch=1)

        status = QtWidgets.QStatusBar(self)
        status.setSizeGripEnabled(False)
        status.setFixedHeight(24)
        self.setStatusBar(status)
        self.status_label = QtWidgets.QLabel(
            "SPS:   0.0  |  RX: 0  |  DROP: 0  |  CRC: 0  |  DSP: 0.00 ms  |  SRC: SIMULATOR  |  CSV: idle"
        )
        self.status_label.setProperty("mono", True)
        status.addWidget(self.status_label, 1)

    def _build_top_toolbar(self) -> QtWidgets.QFrame:
        bar = QtWidgets.QFrame()
        bar.setProperty("role", "toolbar")
        bar.setFixedHeight(44)
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(10, 5, 10, 5)
        row.setSpacing(8)

        brand = QtWidgets.QLabel("ADS1298")
        brand.setFont(mono_font(11, bold=True))
        brand.setStyleSheet(f"color: {PALETTE['text']}; background: transparent;")
        row.addWidget(brand)

        self.sps_badge = QtWidgets.QLabel(f"{self.engine.sample_rate} SPS")
        self.sps_badge.setFont(mono_font(9, bold=True))
        self.sps_badge.setStyleSheet(
            f"background-color: {PALETTE['bg_input']}; color: {PALETTE['accent']}; "
            f"border: 1px solid {PALETTE['border_strong']}; border-radius: 3px; padding: 2px 6px;"
        )
        row.addWidget(self.sps_badge)

        row.addWidget(self._muted_label("Source"))
        init_snap = self.engine.get_snapshot()
        self.source_combo = QtWidgets.QComboBox()
        self.source_combo.addItems(list(SOURCES))
        self.source_combo.setCurrentText(init_snap.source)
        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        row.addWidget(self.source_combo)

        row.addWidget(self._muted_label("Target"))
        self.adapter_combo = QtWidgets.QComboBox()
        self.adapter_combo.addItems(self.engine.list_adapters())
        self.adapter_combo.setCurrentText(self.engine.active_adapter_name)
        self.adapter_combo.currentTextChanged.connect(self._on_adapter_changed)
        row.addWidget(self.adapter_combo)

        self.csv_btn = QtWidgets.QPushButton("Record CSV")
        self.csv_btn.setCheckable(True)
        self.csv_btn.setProperty("role", "record")
        self.csv_btn.setToolTip("Toggle session CSV recording (Shortcut: R)")
        self.csv_btn.toggled.connect(self._on_csv_toggled)
        row.addWidget(self.csv_btn)

        lsl_label = "LSL Out" if self.engine.lsl.available else "LSL (n/a)"
        self.lsl_chk = QtWidgets.QCheckBox(lsl_label)
        self.lsl_chk.setEnabled(self.engine.lsl.available)
        self.lsl_chk.setChecked(bool(self.engine.lsl.enabled))
        self.lsl_chk.toggled.connect(self._on_lsl_toggled)
        row.addWidget(self.lsl_chk)

        row.addStretch(1)

        self.lock_banner = QtWidgets.QLabel("SAFETY LOCK - AWAITING STREAM")
        self.lock_banner.setProperty("mono", True)
        self.lock_banner.setAlignment(QtCore.Qt.AlignCenter)
        self.lock_banner.setMinimumWidth(260)
        self.lock_banner.setFixedHeight(26)
        self.lock_banner.setFont(mono_font(9, bold=True))
        row.addWidget(self.lock_banner)

        self.clear_estop_btn = QtWidgets.QPushButton("Clear E-Stop")
        self.clear_estop_btn.setVisible(False)
        self.clear_estop_btn.setEnabled(False)
        self.clear_estop_btn.clicked.connect(self._on_clear_estop_clicked)
        row.addWidget(self.clear_estop_btn)

        self.estop_btn = QtWidgets.QPushButton("E-STOP")
        self.estop_btn.setProperty("role", "danger")
        self.estop_btn.setToolTip("Latch immediate zero-throttle / stop output (Shortcut: Esc)")
        self.estop_btn.clicked.connect(self._on_estop_clicked)
        row.addWidget(self.estop_btn)

        return bar

    def _build_scope_column(self) -> QtWidgets.QSplitter:
        vsplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        vsplit.setChildrenCollapsible(False)

        scope_panel = make_panel()
        s_layout = scope_panel.layout()
        s_layout.setSpacing(5)

        ctrl = QtWidgets.QHBoxLayout()
        ctrl.setSpacing(6)
        title = QtWidgets.QLabel("8-CH WAVEFORM SCOPE (REV 1.3 J1.1-J1.8)")
        title.setProperty("role", "section")
        ctrl.addWidget(title)
        ctrl.addStretch(1)

        self.raw_view_chk = QtWidgets.QPushButton("Filtered")
        self.raw_view_chk.setCheckable(True)
        self.raw_view_chk.toggled.connect(
            lambda raw_on: self.raw_view_chk.setText("Raw AC" if raw_on else "Filtered")
        )
        ctrl.addWidget(self.raw_view_chk)

        ctrl.addWidget(self._muted_label("Scale:"))
        self.scale_combo = QtWidgets.QComboBox()
        for text, val in SCALE_OPTIONS_UV:
            self.scale_combo.addItem(text, val)
        self.scale_combo.setCurrentIndex(1)
        self.scale_combo.currentIndexChanged.connect(self._on_scale_changed)
        ctrl.addWidget(self.scale_combo)

        ctrl.addWidget(self._muted_label("Sweep:"))
        self.timebase_combo = QtWidgets.QComboBox()
        default_tb_idx = 0
        for i, sec in enumerate(UI_TIMEBASE_OPTIONS_SEC):
            self.timebase_combo.addItem(f"{sec:.0f} s", float(sec))
            if abs(sec - self._timebase_sec) < 1e-6:
                default_tb_idx = i
        self.timebase_combo.setCurrentIndex(default_tb_idx)
        self.timebase_combo.currentIndexChanged.connect(self._on_timebase_changed)
        ctrl.addWidget(self.timebase_combo)

        self.freeze_btn = QtWidgets.QPushButton("Freeze")
        self.freeze_btn.setCheckable(True)
        self.freeze_btn.setProperty("role", "freeze")
        self.freeze_btn.setToolTip("Freeze waveform & PSD display (Shortcut: Space)")
        self.freeze_btn.toggled.connect(self._on_freeze_toggled)
        ctrl.addWidget(self.freeze_btn)
        s_layout.addLayout(ctrl)

        scope_row = QtWidgets.QHBoxLayout()
        scope_row.setSpacing(4)

        gutter_frame = QtWidgets.QWidget()
        gutter_frame.setFixedWidth(124)
        self._gutter_layout = QtWidgets.QVBoxLayout(gutter_frame)
        self._gutter_layout.setContentsMargins(0, 8, 0, 24)
        self._gutter_layout.setSpacing(0)
        self._gutter_rows: List[_ChannelGutterRow] = []
        for idx, name in enumerate(CHANNEL_NAMES):
            grow = _ChannelGutterRow(idx, name)
            grow.muteToggled.connect(self._on_channel_mute_toggled)
            self._gutter_layout.addWidget(grow, 1)
            self._gutter_rows.append(grow)
        scope_row.addWidget(gutter_frame)

        self.eeg_plot = pg.PlotWidget()
        self.eeg_plot.setMenuEnabled(False)
        self.eeg_plot.setMouseEnabled(x=False, y=False)
        self.eeg_plot.showGrid(x=True, y=False, alpha=0.22)
        self.eeg_plot.setLabel("bottom", "Time", units="s")
        self.eeg_plot.getAxis("left").setStyle(showValues=False)
        self.eeg_plot.getAxis("left").setWidth(8)
        self.eeg_plot.getAxis("left").setPen(pg.mkPen(PALETTE["border"]))
        self.eeg_plot.getAxis("bottom").setPen(pg.mkPen(PALETTE["border"]))
        self.eeg_plot.viewport().installEventFilter(self)

        zero_pen = pg.mkPen(PALETTE["grid"], width=1.0, style=QtCore.Qt.DashLine)
        self._zero_lines: List[pg.InfiniteLine] = []
        for idx in range(NUM_CHANNELS):
            zline = pg.InfiniteLine(pos=self._lane_offset(idx), angle=0, pen=zero_pen)
            self.eeg_plot.addItem(zline)
            self._zero_lines.append(zline)

        self._eeg_curves: List[pg.PlotDataItem] = []
        for name in CHANNEL_NAMES:
            curve = self.eeg_plot.plot([], [], pen=make_trace_pen(name, width=1.2))
            curve.setClipToView(True)
            curve.setDownsampling(auto=True, method="peak")
            self._eeg_curves.append(curve)

        scope_row.addWidget(self.eeg_plot, 1)
        s_layout.addLayout(scope_row, stretch=1)
        vsplit.addWidget(scope_panel)

        psd_panel = make_panel()
        p_layout = psd_panel.layout()
        p_layout.setSpacing(4)

        psd_hdr = QtWidgets.QHBoxLayout()
        psd_hdr.setSpacing(6)
        psd_title = QtWidgets.QLabel("LOG10 POWER SPECTRAL DENSITY (1-50 HZ)")
        psd_title.setProperty("role", "section")
        psd_hdr.addWidget(psd_title)
        psd_hdr.addStretch(1)
        psd_hdr.addWidget(self._muted_label("PSD Channel:"))
        self.fft_channel_combo = QtWidgets.QComboBox()
        self.fft_channel_combo.addItems(["Mean (8 ch)", *CHANNEL_NAMES])
        self.fft_channel_combo.currentIndexChanged.connect(self._on_fft_combo_changed)
        psd_hdr.addWidget(self.fft_channel_combo)
        p_layout.addLayout(psd_hdr)

        self.fft_plot = pg.PlotWidget()
        self.fft_plot.setMinimumHeight(120)
        self.fft_plot.setMenuEnabled(False)
        self.fft_plot.setMouseEnabled(x=False, y=True)
        self.fft_plot.showGrid(x=True, y=True, alpha=0.20)
        self.fft_plot.setLabel("bottom", "Frequency", units="Hz")
        self.fft_plot.setLabel("left", "dB uV^2/Hz")
        self.fft_plot.enableAutoRange(axis="y", enable=False)
        self.fft_plot.setXRange(1.0, 52.0, padding=0.01)
        self.fft_plot.setYRange(-35.0, 45.0, padding=0.02)
        self.fft_plot.getAxis("left").setPen(pg.mkPen(PALETTE["border"]))
        self.fft_plot.getAxis("bottom").setPen(pg.mkPen(PALETTE["border"]))

        for lo, hi, hex_col in (
            (1.0, 4.0, "#334155"),
            (4.0, 8.0, "#1E3A5F"),
            (8.0, 13.0, "#144336"),
            (13.0, 30.0, "#2B2D5C"),
            (30.0, 40.0, "#4A3519"),
        ):
            shade = QtGui.QColor(hex_col)
            shade.setAlpha(45)
            region = pg.LinearRegionItem(
                values=(lo, hi),
                movable=False,
                brush=pg.mkBrush(shade),
                pen=pg.mkPen(PALETTE["grid"], width=1.0, style=QtCore.Qt.DotLine),
            )
            region.setZValue(-10)
            self.fft_plot.addItem(region)

        self.fft_plot.addItem(
            pg.InfiniteLine(50.0, 90, pen=pg.mkPen(PALETTE["fault"], width=1.0, style=QtCore.Qt.DashLine))
        )
        self._fft_curve = self.fft_plot.plot([], [], pen=pg.mkPen(PALETTE["accent"], width=1.4))
        p_layout.addWidget(self.fft_plot, 1)

        vsplit.addWidget(psd_panel)
        vsplit.setStretchFactor(0, 74)
        vsplit.setStretchFactor(1, 26)
        vsplit.setSizes([560, 200])
        return vsplit

    def _build_inspector_column(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("inspectorScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(352)
        scroll.setMaximumWidth(442)

        panel = QtWidgets.QWidget()
        panel.setObjectName("inspectorContainer")
        col = QtWidgets.QVBoxLayout(panel)
        col.setContentsMargins(2, 0, 4, 0)
        col.setSpacing(5)

        map_box = QtWidgets.QGroupBox("10-20 ELECTRODE CONTACT")
        map_layout = QtWidgets.QVBoxLayout(map_box)
        map_layout.setContentsMargins(6, 5, 6, 3)
        self.scalp_map = ScalpContactMapWidget()
        self.scalp_map.channelClicked.connect(self._on_scalp_channel_clicked)
        map_layout.addWidget(self.scalp_map)
        col.addWidget(map_box)

        dec_box = QtWidgets.QGroupBox("DECODED INTENT & THRESHOLDS")
        dec_layout = QtWidgets.QVBoxLayout(dec_box)
        dec_layout.setContentsMargins(7, 6, 7, 5)
        dec_layout.setSpacing(4)

        badge_row = QtWidgets.QHBoxLayout()
        badge_row.setSpacing(6)
        self.state_badge = QtWidgets.QLabel(STATE_NEUTRAL_HOVER)
        self.state_badge.setAlignment(QtCore.Qt.AlignCenter)
        self.state_badge.setFixedHeight(26)
        self.state_badge.setFont(mono_font(11, bold=True))
        badge_row.addWidget(self.state_badge, 1)

        self.mode_badge = QtWidgets.QLabel("SAFETY_LOCK")
        self.mode_badge.setAlignment(QtCore.Qt.AlignCenter)
        self.mode_badge.setFixedSize(88, 26)
        self.mode_badge.setFont(mono_font(8, bold=True))
        self.mode_badge.setStyleSheet(
            f"background-color: {PALETTE['bg_input']}; color: {PALETTE['text_muted']}; "
            f"border: 1px solid {PALETTE['border']}; border-radius: 3px;"
        )
        badge_row.addWidget(self.mode_badge)
        dec_layout.addLayout(badge_row)

        mono = mono_font(9)
        init_thr = int(round(self.engine.classifier.blink_threshold_uv or BLINK_PEAK_THRESHOLD_UV))
        init_focus = float(self.engine.classifier.focus_threshold or FOCUS_INDEX_THRESHOLD)
        init_emg = float(self.engine.classifier.emg_ratio_ceiling or EMG_BETA_RATIO_CEILING)

        metrics_grid = QtWidgets.QGridLayout()
        metrics_grid.setHorizontalSpacing(6)
        metrics_grid.setVerticalSpacing(3)

        self.conf_bar = LevelBar(0.0, 100.0, fill_color=PALETTE["accent"])
        self.conf_val = QtWidgets.QLabel("0%")
        self.conf_val.setFont(mono)
        self.conf_val.setFixedWidth(58)
        self.conf_val.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        metrics_grid.addWidget(self._muted_label("Conf"), 0, 0)
        metrics_grid.addWidget(self.conf_bar, 0, 1)
        metrics_grid.addWidget(self.conf_val, 0, 2)

        self.blink_peak_bar = LevelBar(
            0.0, float(BLINK_THRESHOLD_MAX_UV) + 30.0, fill_color=PALETTE["accent"], marker_val=float(init_thr)
        )
        self.blink_peak_val = QtWidgets.QLabel("0 uV")
        self.blink_peak_val.setFont(mono)
        self.blink_peak_val.setFixedWidth(58)
        self.blink_peak_val.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        metrics_grid.addWidget(self._muted_label("F3/F4 Pk"), 1, 0)
        metrics_grid.addWidget(self.blink_peak_bar, 1, 1)
        metrics_grid.addWidget(self.blink_peak_val, 1, 2)

        self.blink_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.blink_slider.setRange(int(BLINK_THRESHOLD_MIN_UV), int(BLINK_THRESHOLD_MAX_UV))
        self.blink_slider.setValue(init_thr)
        self.blink_val = QtWidgets.QLabel(f"{init_thr} uV")
        self.blink_val.setFont(mono)
        self.blink_val.setFixedWidth(58)
        self.blink_val.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.blink_slider.valueChanged.connect(self._on_blink_threshold_changed)
        metrics_grid.addWidget(self._muted_label("Blink Thr"), 2, 0)
        metrics_grid.addWidget(self.blink_slider, 2, 1)
        metrics_grid.addWidget(self.blink_val, 2, 2)

        self.focus_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.focus_slider.setRange(int(round(FOCUS_THRESHOLD_MIN * 100)), int(round(FOCUS_THRESHOLD_MAX * 100)))
        self.focus_slider.setValue(int(round(init_focus * 100)))
        self.focus_thr_val = QtWidgets.QLabel(f"{init_focus:.2f}")
        self.focus_thr_val.setFont(mono)
        self.focus_thr_val.setFixedWidth(58)
        self.focus_thr_val.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.focus_slider.valueChanged.connect(self._on_focus_threshold_changed)
        metrics_grid.addWidget(self._muted_label("Focus Thr"), 3, 0)
        metrics_grid.addWidget(self.focus_slider, 3, 1)
        metrics_grid.addWidget(self.focus_thr_val, 3, 2)

        self.emg_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.emg_slider.setRange(int(round(EMG_RATIO_CEILING_MIN * 100)), int(round(EMG_RATIO_CEILING_MAX * 100)))
        self.emg_slider.setValue(int(round(init_emg * 100)))
        self.emg_thr_val = QtWidgets.QLabel(f"{init_emg:.2f}")
        self.emg_thr_val.setFont(mono)
        self.emg_thr_val.setFixedWidth(58)
        self.emg_thr_val.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.emg_slider.valueChanged.connect(self._on_emg_ceiling_changed)
        metrics_grid.addWidget(self._muted_label("EMG Ceil"), 4, 0)
        metrics_grid.addWidget(self.emg_slider, 4, 1)
        metrics_grid.addWidget(self.emg_thr_val, 4, 2)

        dec_layout.addLayout(metrics_grid)

        self.focus_val = QtWidgets.QLabel("0.00")
        self.focus_val.setFont(mono)
        self.lat_val = QtWidgets.QLabel("+0.00")
        self.lat_val.setFont(mono)
        self.emg_val = QtWidgets.QLabel("0.00")
        self.emg_val.setFont(mono)

        idx_row = QtWidgets.QHBoxLayout()
        idx_row.setSpacing(5)
        idx_row.addWidget(self._muted_label("Focus:"))
        idx_row.addWidget(self.focus_val)
        idx_row.addStretch(1)
        idx_row.addWidget(self._muted_label("C3/C4:"))
        idx_row.addWidget(self.lat_val)
        idx_row.addStretch(1)
        idx_row.addWidget(self._muted_label("EMG:"))
        idx_row.addWidget(self.emg_val)
        dec_layout.addLayout(idx_row)

        bp_grid = QtWidgets.QGridLayout()
        bp_grid.setHorizontalSpacing(6)
        bp_grid.setVerticalSpacing(2)
        self._band_bars: Dict[str, Tuple[LevelBar, QtWidgets.QLabel]] = {}
        for row_idx, (band_key, band_title) in enumerate(
            (
                ("delta", "Delta 1-4"),
                ("theta", "Theta 4-8"),
                ("alpha", "Alpha 8-13"),
                ("beta", "Beta 13-30"),
                ("emg_guard", "EMG 30-40"),
            )
        ):
            bar_color = PALETTE["warn"] if band_key == "emg_guard" else PALETTE["accent"]
            b_bar = LevelBar(0.0, 250.0, fill_color=bar_color)
            b_lbl = QtWidgets.QLabel("  0.0")
            b_lbl.setFont(mono_font(8))
            b_lbl.setFixedWidth(46)
            b_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            bp_grid.addWidget(self._muted_label(band_title), row_idx, 0)
            bp_grid.addWidget(b_bar, row_idx, 1)
            bp_grid.addWidget(b_lbl, row_idx, 2)
            self._band_bars[band_key] = (b_bar, b_lbl)
        dec_layout.addLayout(bp_grid)

        cal_row = QtWidgets.QHBoxLayout()
        cal_row.setSpacing(6)
        self.cal_rest_btn = QtWidgets.QPushButton("Calibrate Rest")
        self.cal_rest_btn.setToolTip("Capture current clean C3/C4 mu+beta power to zero resting impedance asymmetry")
        self.cal_rest_btn.clicked.connect(self._on_calibrate_rest_clicked)
        cal_row.addWidget(self.cal_rest_btn, 1)

        self.load_lda_btn = QtWidgets.QPushButton("Load LDA")
        self.load_lda_btn.setToolTip("Load a trained scikit-learn LDA .joblib model")
        self.load_lda_btn.clicked.connect(self._on_load_lda_clicked)
        cal_row.addWidget(self.load_lda_btn, 1)
        dec_layout.addLayout(cal_row)
        col.addWidget(dec_box)

        self.sim_strip = QtWidgets.QGroupBox("SIMULATOR BENCH INJECTOR")
        sim_grid = QtWidgets.QGridLayout(self.sim_strip)
        sim_grid.setContentsMargins(6, 5, 6, 5)
        sim_grid.setSpacing(4)
        for text, fn, r_i, c_i in (
            ("Blink", self.engine.inject_blink, 0, 0),
            ("Focus", self.engine.inject_focus, 0, 1),
            ("Left MI", self.engine.inject_left, 0, 2),
            ("Right MI", self.engine.inject_right, 0, 3),
        ):
            btn = QtWidgets.QPushButton(text)
            btn.clicked.connect(lambda _chk=False, slot=fn: slot())
            sim_grid.addWidget(btn, r_i, c_i)

        fault_ch = FRONTAL_CHANNELS[0]
        self.btn_fault = QtWidgets.QPushButton(f"50Hz ({fault_ch})")
        self.btn_fault.setCheckable(True)
        self.btn_fault.clicked.connect(self._on_fault_clicked)
        sim_grid.addWidget(self.btn_fault, 1, 0, 1, 2)

        self.btn_rail = QtWidgets.QPushButton(f"Rail ({fault_ch})")
        self.btn_rail.setCheckable(True)
        self.btn_rail.clicked.connect(self._on_rail_clicked)
        sim_grid.addWidget(self.btn_rail, 1, 2)

        btn_clear = QtWidgets.QPushButton("Clear")
        btn_clear.clicked.connect(self._on_clear_injections)
        sim_grid.addWidget(btn_clear, 1, 3)

        self.sim_strip.setVisible(self.engine.get_snapshot().source == SOURCE_SIMULATOR)
        col.addWidget(self.sim_strip)

        adp_box = QtWidgets.QGroupBox("ADAPTER TELEMETRY DECK")
        adp_layout = QtWidgets.QVBoxLayout(adp_box)
        adp_layout.setContentsMargins(7, 5, 7, 5)
        adp_layout.setSpacing(4)

        self.adapter_summary = QtWidgets.QLabel("Output: NONE")
        self.adapter_summary.setFont(mono)
        self.adapter_summary.setStyleSheet(f"color: {PALETTE['text_muted']}; background: transparent;")
        adp_layout.addWidget(self.adapter_summary)

        self.adapter_stack = QtWidgets.QStackedWidget()
        self._none_page = self._muted_label("Standby - select FLAPPY, DRONE, or MICROBOT target.")
        self.drone_panel = DroneTelemetryPanel()
        self.drone_panel.flightEngageToggled.connect(self._on_drone_flight_engage_toggled)
        self.drone_panel.hoverTrimChanged.connect(self._on_drone_hover_trim_changed)

        self._flappy_label = QtWidgets.QLabel("UDP: 127.0.0.1:5005\nJumps: 0  |  Last: -")
        self._flappy_label.setFont(mono)
        self._microbot_label = QtWidgets.QLabel("Tracked: 0  |  Cmd: (0, 0)\nTX: 0  |  Cam: idle")
        self._microbot_label.setFont(mono)

        self.adapter_stack.addWidget(self._none_page)
        self.adapter_stack.addWidget(self.drone_panel)
        self.adapter_stack.addWidget(self._flappy_label)
        self.adapter_stack.addWidget(self._microbot_label)
        self._sync_adapter_page(self.engine.active_adapter_name)
        adp_layout.addWidget(self.adapter_stack)
        col.addWidget(adp_box)

        col.addStretch(1)
        scroll.setWidget(panel)
        return scroll

    @staticmethod
    def _muted_label(text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setStyleSheet(f"color: {PALETTE['text_muted']}; background: transparent;")
        return lbl

    def _bind_shortcuts(self) -> None:
        sc_space = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space), self)
        sc_space.activated.connect(lambda: self.freeze_btn.setChecked(not self.freeze_btn.isChecked()))

        sc_rec = QtWidgets.QShortcut(QtGui.QKeySequence("R"), self)
        sc_rec.activated.connect(lambda: self.csv_btn.setChecked(not self.csv_btn.isChecked()))

        sc_esc = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Escape), self)
        sc_esc.activated.connect(self._on_estop_clicked)

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if (
            obj is self.eeg_plot.viewport()
            and event.type() == QtCore.QEvent.Wheel
            and isinstance(event, QtGui.QWheelEvent)
            and (event.modifiers() & QtCore.Qt.ControlModifier)
        ):
            delta = event.angleDelta().y()
            cur = self.scale_combo.currentIndex()
            nxt = max(0, cur - 1) if delta > 0 else min(self.scale_combo.count() - 1, cur + 1)
            if nxt != cur:
                self.scale_combo.setCurrentIndex(nxt)
            return True
        return super().eventFilter(obj, event)

    def _sync_adapter_page(self, adapter_name: str) -> None:
        key = adapter_name.upper()
        if key == "DRONE":
            self.adapter_stack.setCurrentWidget(self.drone_panel)
        elif key == "FLAPPY":
            self.adapter_stack.setCurrentWidget(self._flappy_label)
        elif key == "MICROBOT":
            self.adapter_stack.setCurrentWidget(self._microbot_label)
        else:
            self.adapter_stack.setCurrentWidget(self._none_page)

    def _apply_vertical_scale(self, scale_uv: float) -> None:
        self._scale_uv = float(scale_uv)
        top = self._lane_offset(0) + self._scale_uv * 1.15
        bottom = -self._scale_uv * 1.15
        self.eeg_plot.setYRange(bottom, top, padding=0.01)
        for idx, zline in enumerate(self._zero_lines):
            zline.setPos(self._lane_offset(idx))

    def _apply_timebase(self, seconds: float) -> None:
        self._timebase_sec = float(seconds)
        self.eeg_plot.setXRange(-self._timebase_sec, 0.0, padding=0.005)

    def _on_channel_mute_toggled(self, idx: int, muted: bool) -> None:
        if 0 <= idx < NUM_CHANNELS:
            self._muted[idx] = bool(muted)
            self._eeg_curves[idx].setVisible(not muted)

    def _on_timebase_changed(self, idx: int) -> None:
        val = self.timebase_combo.itemData(idx)
        if val is not None:
            self._apply_timebase(float(val))

    def _on_scale_changed(self, idx: int) -> None:
        val = self.scale_combo.itemData(idx)
        if val is not None:
            self._apply_vertical_scale(float(val))

    def _on_freeze_toggled(self, checked: bool) -> None:
        self._frozen = bool(checked)
        self.freeze_btn.setText("Run" if checked else "Freeze")
        self._update_status_bar(self.engine.get_snapshot())

    def _on_scalp_channel_clicked(self, ch_name: str) -> None:
        if not ch_name:
            self.fft_channel_combo.setCurrentIndex(0)
        elif ch_name in CHANNEL_NAMES:
            self.fft_channel_combo.setCurrentIndex(CHANNEL_NAMES.index(ch_name) + 1)

    def _on_fft_combo_changed(self, idx: int) -> None:
        if 1 <= idx <= len(CHANNEL_NAMES):
            name = CHANNEL_NAMES[idx - 1]
            self.scalp_map.set_selected_channel(name)
            self._fft_curve.setPen(make_trace_pen(name, width=1.4))
        else:
            self.scalp_map.set_selected_channel("")
            self._fft_curve.setPen(pg.mkPen(PALETTE["accent"], width=1.4))

    def _on_source_changed(self, source: str) -> None:
        try:
            self.engine.set_source(source)
            self._ui_error = ""
            self.sim_strip.setVisible(source == SOURCE_SIMULATOR)
        except Exception as exc:
            self._ui_error = f"Source switch failed: {exc}"
            cur = self.engine.get_snapshot().source
            self.source_combo.blockSignals(True)
            self.source_combo.setCurrentText(cur)
            self.source_combo.blockSignals(False)
            self.sim_strip.setVisible(cur == SOURCE_SIMULATOR)
        self._update_status_bar(self.engine.get_snapshot())

    def _on_adapter_changed(self, adapter: str) -> None:
        try:
            self.engine.set_adapter(adapter)
            self._ui_error = ""
            self._sync_adapter_page(adapter)
        except Exception as exc:
            self._ui_error = f"Adapter switch failed: {exc}"
            cur = self.engine.active_adapter_name
            self.adapter_combo.blockSignals(True)
            self.adapter_combo.setCurrentText(cur)
            self.adapter_combo.blockSignals(False)
            self._sync_adapter_page(cur)
        self._update_status_bar(self.engine.get_snapshot())

    def _on_blink_threshold_changed(self, value: int) -> None:
        applied = int(round(self.engine.set_blink_threshold_uv(float(value))))
        self.blink_val.setText(f"{applied} uV")
        self.blink_peak_bar.set_marker(float(applied))

    def _on_focus_threshold_changed(self, raw_int: int) -> None:
        applied = self.engine.set_focus_index_threshold(float(raw_int) / 100.0)
        self.focus_thr_val.setText(f"{applied:.2f}")

    def _on_emg_ceiling_changed(self, raw_int: int) -> None:
        applied = self.engine.set_emg_beta_ratio_ceiling(float(raw_int) / 100.0)
        self.emg_thr_val.setText(f"{applied:.2f}")

    def _on_drone_flight_engage_toggled(self, enabled: bool) -> None:
        adp = self.engine.get_active_adapter()
        set_fn = getattr(adp, "set_flight_enabled", None)
        if callable(set_fn):
            set_fn(bool(enabled))
        self._refresh(force_text=True)

    def _on_drone_hover_trim_changed(self, trim_us: int) -> None:
        adp = self.engine.get_active_adapter()
        set_fn = getattr(adp, "set_hover_trim_us", None)
        if callable(set_fn):
            set_fn(int(trim_us))

    def _sync_threshold_controls(self) -> None:
        snap = self.engine.get_snapshot()
        b_thr = int(round(snap.blink_threshold_uv))
        f_thr = int(round(snap.focus_threshold * 100.0))
        e_thr = int(round(snap.emg_ratio_ceiling * 100.0))

        self.blink_slider.blockSignals(True)
        self.blink_slider.setValue(b_thr)
        self.blink_slider.blockSignals(False)
        self.blink_val.setText(f"{b_thr} uV")
        self.blink_peak_bar.set_marker(float(b_thr))

        self.focus_slider.blockSignals(True)
        self.focus_slider.setValue(f_thr)
        self.focus_slider.blockSignals(False)
        self.focus_thr_val.setText(f"{snap.focus_threshold:.2f}")

        self.emg_slider.blockSignals(True)
        self.emg_slider.setValue(e_thr)
        self.emg_slider.blockSignals(False)
        self.emg_thr_val.setText(f"{snap.emg_ratio_ceiling:.2f}")

        if self.engine.classifier.has_rest_baseline:
            c3_b, c4_b = self.engine.classifier.rest_baseline
            self.cal_rest_btn.setText(f"Rest Cal ({c3_b:.0f}/{c4_b:.0f})")
        else:
            self.cal_rest_btn.setText("Calibrate Rest")

    def _on_calibrate_rest_clicked(self) -> None:
        try:
            c3_b, c4_b = self.engine.calibrate_rest_baseline()
            self._ui_error = ""
            self.cal_rest_btn.setText(f"Rest Cal ({c3_b:.0f}/{c4_b:.0f})")
        except Exception as exc:
            self._ui_error = f"Rest calibration failed: {exc}"
        self._refresh(force_text=True)

    def _on_load_lda_clicked(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load Trained LDA Model",
            "",
            "Joblib Models (*.joblib *.pkl);;All Files (*)",
        )
        if not path:
            return
        try:
            self.engine.load_classifier_model(path)
            self._ui_error = ""
            self._sync_threshold_controls()
        except Exception as exc:
            self._ui_error = f"LDA load failed: {exc}"
        self._refresh(force_text=True)

    def _on_lsl_toggled(self, checked: bool) -> None:
        try:
            actual = self.engine.set_lsl_enabled(bool(checked))
            self._ui_error = ""
            if self.lsl_chk.isChecked() != actual:
                self.lsl_chk.blockSignals(True)
                self.lsl_chk.setChecked(actual)
                self.lsl_chk.blockSignals(False)
        except Exception as exc:
            self._ui_error = f"LSL toggle failed: {exc}"
            actual = bool(self.engine.lsl.enabled)
            self.lsl_chk.blockSignals(True)
            self.lsl_chk.setChecked(actual)
            self.lsl_chk.blockSignals(False)
        self._update_status_bar(self.engine.get_snapshot())

    def _on_csv_toggled(self, checked: bool) -> None:
        if checked:
            try:
                self.engine.start_recording()
                self.csv_btn.setText("Stop CSV")
                warn = self.engine.recorder.storage_warning
                if warn:
                    self.csv_btn.setToolTip(warn)
            except OSError:
                self.csv_btn.blockSignals(True)
                self.csv_btn.setChecked(False)
                self.csv_btn.blockSignals(False)
                self.csv_btn.setText("Record CSV")
        else:
            self.engine.stop_recording()
            self.csv_btn.setText("Record CSV")
            self.csv_btn.setToolTip("Toggle session CSV recording (Shortcut: R)")
        self._update_status_bar(self.engine.get_snapshot())

    def _on_fault_clicked(self, checked: bool) -> None:
        if checked:
            self.btn_rail.blockSignals(True)
            self.btn_rail.setChecked(False)
            self.btn_rail.blockSignals(False)
        self.engine.inject_fault(enabled=checked, rail=False)

    def _on_rail_clicked(self, checked: bool) -> None:
        if checked:
            self.btn_fault.blockSignals(True)
            self.btn_fault.setChecked(False)
            self.btn_fault.blockSignals(False)
        self.engine.inject_fault(enabled=checked, rail=True)

    def _on_clear_injections(self) -> None:
        self.engine.clear_injections()
        for btn in (self.btn_fault, self.btn_rail):
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)

    def _on_estop_clicked(self) -> None:
        self.engine.trigger_emergency_stop()
        self._refresh(force_text=True)

    def _on_clear_estop_clicked(self) -> None:
        self.engine.clear_emergency_stop()
        self._refresh(force_text=True)

    def _update_lock_banner(self, snap: EngineSnapshot) -> None:
        report = snap.safety_report
        reason = snap.lock_reason
        estop_latched = bool(snap.adapter_status.get("estop_latched", False))

        if self.clear_estop_btn.isVisible() != estop_latched:
            self.clear_estop_btn.setVisible(estop_latched)
            self.clear_estop_btn.setEnabled(estop_latched)

        if estop_latched:
            msg = "SAFETY LOCK - E-STOP LATCHED"
            bg, border, fg = PALETTE["fault"], PALETTE["fault"], "#FFFFFF"
        elif not snap.safety_ok:
            if reason == LOCK_FAULT:
                if self._tick % 8 == 0:
                    self._flash_on = not self._flash_on
                bg = PALETTE["fault"] if self._flash_on else "#581D22"
                faults = ", ".join(report.fault_channels) or "channel"
                msg = f"SAFETY LOCK [{faults}] - NEUTRAL_HOVER"
                border, fg = PALETTE["fault"], "#FFFFFF"
            elif reason == LOCK_RECOVERING:
                msg = f"SAFETY LOCK - HOLD {snap.hold_remaining_s:.1f}s"
                bg, border, fg = "#3A2E1B", PALETTE["warn"], "#F5DFB8"
            elif reason == LOCK_STALE:
                msg = f"SAFETY LOCK - STREAM STALE ({snap.source})"
                bg, border, fg = "#581D22", PALETTE["fault"], "#FFFFFF"
            elif reason == LOCK_DSP_ERROR:
                msg = "SAFETY LOCK - DSP ERROR (NEUTRAL_HOVER)"
                bg, border, fg = PALETTE["fault"], PALETTE["fault"], "#FFFFFF"
            else:
                msg = f"SAFETY LOCK - AWAITING {snap.source}"
                bg, border, fg = PALETTE["bg_input"], PALETTE["border_strong"], PALETTE["text_muted"]
        elif report.warn_channels:
            msg = f"WARN [{', '.join(report.warn_channels)}] - ACTIVE"
            bg, border, fg = "#2D251A", PALETTE["warn"], PALETTE["warn"]
        else:
            msg = "SAFE - CONTACTS NOMINAL"
            bg, border, fg = PALETTE["bg_input"], PALETTE["border_strong"], PALETTE["ok"]

        banner_key = (msg, bg, border, fg)
        if banner_key != self._last_banner_cache:
            if msg != self._last_banner_cache[0]:
                self.lock_banner.setText(msg)
            if banner_key[1:] != self._last_banner_cache[1:]:
                self.lock_banner.setStyleSheet(
                    f"background-color: {bg}; color: {fg}; border: 1px solid {border}; border-radius: 3px;"
                )
            self._last_banner_cache = banner_key

    def _update_decoder_and_outputs(self, snap: EngineSnapshot, update_numbers: bool) -> None:
        estop_latched = bool(snap.adapter_status.get("estop_latched", False))
        shown_state = "E-STOP" if estop_latched else snap.active_state
        is_locked = not snap.safety_ok or snap.active_state == STATE_NEUTRAL_HOVER or estop_latched

        accent = STATE_ACCENTS.get(shown_state, PALETTE["text"])
        badge_bg = "#36191F" if (not snap.safety_ok or estop_latched) else PALETTE["bg_input"]
        badge_border = PALETTE["fault"] if (not snap.safety_ok or estop_latched) else accent
        badge_fg = "#FCA5A5" if (not snap.safety_ok or estop_latched) else accent
        badge_key = (shown_state, badge_bg, badge_fg, badge_border)
        if badge_key != self._last_badge_cache:
            if shown_state != self._last_badge_cache[0]:
                self.state_badge.setText(shown_state)
            if badge_key[1:] != self._last_badge_cache[1:]:
                self.state_badge.setStyleSheet(
                    f"background-color: {badge_bg}; color: {badge_fg}; border: 1px solid {badge_border}; border-radius: 3px;"
                )
            self._last_badge_cache = badge_key
        if snap.classifier_mode != self._last_mode_text:
            self.mode_badge.setText(snap.classifier_mode)
            self._last_mode_text = snap.classifier_mode

        conf_pct = snap.confidence * 100.0
        self.conf_bar.set_value(conf_pct, color=PALETTE["fault"] if not snap.safety_ok else PALETTE["accent"])
        pk = snap.blink_peak_uv
        pk_col = PALETTE["warn"] if pk >= snap.blink_threshold_uv else PALETTE["accent"]
        self.blink_peak_bar.set_value(pk, color=pk_col)

        if update_numbers or shown_state != self._last_rendered_state:
            self._last_rendered_state = shown_state
            self.conf_val.setText(f"{conf_pct:3.0f}%")
            self.blink_peak_val.setText(f"{pk:4.0f} uV")
            self.focus_val.setText(f"{snap.focus_index:4.2f}")
            self.lat_val.setText(f"{snap.lateralization_index:+4.2f}")
            self.emg_val.setText(f"{snap.emg_ratio:4.2f}")

        adp_live = self.engine.get_active_adapter()
        st = adp_live.get_status() if adp_live is not None else snap.adapter_status
        adp = snap.adapter_name
        self._sync_adapter_page(adp)
        if adp == "DRONE":
            rc = st.get("rc_us", DRONE_DISARM_RC)
            locked = bool(
                st.get("safety_locked", True)
                or st.get("watchdog_tripped", False)
                or st.get("estop_latched", False)
                or st.get("prearm_idle", True)
                or is_locked
            )
            tag = (
                "E-STOP"
                if st.get("estop_latched")
                else "IDLE 1000us"
                if not st.get("flight_enabled")
                else "LOCKED"
                if st.get("safety_locked")
                else "WATCHDOG"
                if st.get("watchdog_tripped")
                else "LIVE"
            )
            if update_numbers:
                self.adapter_summary.setText(f"DRONE MSP_RAW_RC: {tag}")
            self.drone_panel.update_rc(rc, locked=locked, status=st)
        elif adp == "FLAPPY" and st:
            if update_numbers:
                tag = "E-STOP" if st.get("estop_latched") else "READY"
                self.adapter_summary.setText(f"FLAPPY: {tag}")
                self._flappy_label.setText(
                    f"UDP: {st.get('udp_target', '-')}\n"
                    f"Jumps: {st.get('jump_count', 0)}  |  Last: {st.get('last_trigger', '-')}"
                )
        elif adp == "MICROBOT" and st:
            if update_numbers:
                tag = "E-STOP" if st.get("estop_latched") else "ACTIVE"
                self.adapter_summary.setText(f"MICROBOT: {tag}")
                cam = "ON" if st.get("camera_active") else "OFF"
                coord = st.get("coordinator_msg", "")
                coord_tag = f"  |  ESP: {coord}" if coord else ""
                self._microbot_label.setText(
                    f"Tracked: {st.get('tracked_bots', 0)}  |  "
                    f"Cmd: ({st.get('cmd_linear_mm_s', 0)}, {st.get('cmd_angular_mrad_s', 0)})\n"
                    f"TX: {st.get('commands_sent', 0)}  |  Cam: {cam}{coord_tag}"
                )
        else:
            self.adapter_summary.setText("Output: NONE")

    def _update_status_bar(self, snap: EngineSnapshot) -> None:
        if snap.recording_active:
            secs = int(snap.recording_seconds)
            rec_str = f"REC {secs // 60:02d}:{secs % 60:02d}"
            if snap.recorder_warning:
                rec_str += " [OneDrive]"
        else:
            rec_str = "idle"
        err_text = self._ui_error or snap.transport_error or snap.recorder_error
        err_tag = f"  |  ERR: {err_text}" if err_text else ""
        freeze_tag = " [FROZEN]" if self._frozen else ""
        self.status_label.setToolTip(snap.recorder_warning if (snap.recording_active and snap.recorder_warning) else "")
        self.status_label.setText(
            f"SPS: {snap.live_sps:5.1f}  |  RX: {snap.packets_received}  |  "
            f"DROP: {snap.packets_dropped}  |  CRC: {snap.checksum_errors}  |  "
            f"DSP: {snap.dsp_latency_ms:4.2f} ms  |  SRC: {snap.source}  |  CSV: {rec_str}{err_tag}{freeze_tag}"
        )

    def _refresh(self, force_text: bool = False) -> None:
        self._tick += 1
        update_numbers = force_text or (self._tick % 4 == 1)
        snap = self.engine.get_snapshot()

        if self.sim_strip.isVisible() != (snap.source == SOURCE_SIMULATOR):
            self.sim_strip.setVisible(snap.source == SOURCE_SIMULATOR)

        if self.csv_btn.isChecked() != snap.recording_active:
            self.csv_btn.blockSignals(True)
            self.csv_btn.setChecked(snap.recording_active)
            self.csv_btn.setText("Stop CSV" if snap.recording_active else "Record CSV")
            self.csv_btn.blockSignals(False)

        if self.lsl_chk.isChecked() != snap.lsl_enabled:
            self.lsl_chk.blockSignals(True)
            self.lsl_chk.setChecked(snap.lsl_enabled)
            self.lsl_chk.blockSignals(False)

        if not self.source_combo.hasFocus() and self.source_combo.currentText() != snap.source:
            self.source_combo.blockSignals(True)
            self.source_combo.setCurrentText(snap.source)
            self.source_combo.blockSignals(False)

        if not self.adapter_combo.hasFocus() and self.adapter_combo.currentText() != snap.adapter_name:
            self.adapter_combo.blockSignals(True)
            self.adapter_combo.setCurrentText(snap.adapter_name)
            self.adapter_combo.blockSignals(False)

        axis_h = int(round(self.eeg_plot.getAxis("bottom").height()))
        if axis_h > 0:
            gutter_bottom = max(18, axis_h)
            if gutter_bottom != self._last_gutter_bottom:
                self._gutter_layout.setContentsMargins(0, 8, 0, gutter_bottom)
                self._last_gutter_bottom = gutter_bottom

        self._update_lock_banner(snap)
        self.scalp_map.update_channels(snap.safety_report.channels)
        self._update_decoder_and_outputs(snap, update_numbers=update_numbers)

        if not self._frozen:
            n_req = int(round(self._timebase_sec * self.engine.sample_rate))
            raw, filt = self.engine.get_plot_windows(n_req)
            show_raw = self.raw_view_chk.isChecked()
            traces = raw if show_raw else filt
            n = traces.shape[0]
            if n >= 2:
                if show_raw:
                    traces = traces - np.mean(traces, axis=0, keepdims=True)
                t = np.linspace(-n / float(self.engine.sample_rate), 0.0, n)
                clip = self._scale_uv * 0.98
                for ch, curve in enumerate(self._eeg_curves):
                    if not self._muted[ch]:
                        curve.setData(t, np.clip(traces[:, ch], -clip, clip) + self._lane_offset(ch))

            if update_numbers and snap.safety_report.channels:
                for ch_st in snap.safety_report.channels:
                    if 0 <= ch_st.channel_idx < len(self._gutter_rows):
                        self._gutter_rows[ch_st.channel_idx].update_status(ch_st)

            if (self._tick % 2 == 1 or force_text) and snap.psd.shape[0] > 1:
                mask = (snap.freqs >= 1.0) & (snap.freqs <= 52.0)
                if np.any(mask):
                    sel = self.fft_channel_combo.currentIndex()
                    use_mean = sel <= 0 or (sel - 1) >= snap.psd.shape[1]
                    psd_lin = snap.psd[mask].mean(axis=1) if use_mean else snap.psd[mask, sel - 1]
                    psd_db = 10.0 * np.log10(np.maximum(psd_lin, 1e-6))
                    self._fft_curve.setData(snap.freqs[mask], psd_db)

                if snap.bandpowers:
                    sel = self.fft_channel_combo.currentIndex()
                    vals: Dict[str, float] = {}
                    for b_key in self._band_bars:
                        if b_key in snap.bandpowers:
                            arr = snap.bandpowers[b_key]
                            use_mean_bp = sel <= 0 or (sel - 1) >= arr.size
                            vals[b_key] = float(np.mean(arr)) if use_mean_bp else float(arr[sel - 1])
                    target_ceil = max([200.0] + [v for v in vals.values() if np.isfinite(v)])
                    if target_ceil >= self._bp_ceil:
                        self._bp_ceil = target_ceil
                    else:
                        self._bp_ceil = max(200.0, 0.90 * self._bp_ceil + 0.10 * target_ceil)
                    for b_key, (b_bar, b_lbl) in self._band_bars.items():
                        val = vals.get(b_key, 0.0)
                        b_bar.set_value(val, max_val=self._bp_ceil)
                        if update_numbers:
                            b_lbl.setText(f"{val:5.1f}")

        if update_numbers or self._frozen:
            self._update_status_bar(snap)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._closed:
            event.accept()
            return
        self._closed = True
        self._timer.stop()
        self.engine.stop()
        event.accept()
