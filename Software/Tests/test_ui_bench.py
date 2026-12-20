import math
import os
import signal
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from config import CHANNEL_NAMES, DRONE_DISARM_RC, STATE_FOCUS, STATE_NEUTRAL_HOVER, STATE_REST
from core.engine import LOCK_DSP_ERROR
from core.safety_gate import STATUS_GOOD
from main import build_engine, main as run_main
from ui.dashboard import BCIDashboardWindow
from ui.scalp_map import ELECTRODE_COORDS, STATUS_COLORS
from ui.theme import BENCH_QSS, CHANNEL_COLORS, PALETTE
from ui.widgets import LevelBar, RCChannelMeterWidget, ScalpContactMapWidget


def test_bench_dashboard_rev13_widgets_estop_engage_and_theme(monkeypatch, tmp_path) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    unhandled = []
    old_hook = sys.excepthook
    sys.excepthook = lambda tp, val, tb: unhandled.append((tp, val, tb))

    engine = build_engine(sample_rate=250, source="SIMULATOR", adapter="DRONE")
    win = None
    try:
        win = BCIDashboardWindow(engine, refresh_fps=50)
        win.show()
        assert app.styleSheet() == BENCH_QSS
        assert app.palette().color(QtGui.QPalette.Text).name().upper() == PALETTE["text"].upper()
        assert pg.getConfigOption("background") == PALETTE["bg_plot"]
        assert pg.getConfigOption("antialias") is False
        assert pg.getConfigOption("useOpenGL") is False
        assert STATUS_COLORS[STATUS_GOOD] == PALETTE["ok"]

        bar = LevelBar(min_val=0.0, max_val=100.0)
        bar.set_value(75.0)
        assert bar.value == 75.0
        bar.set_value(float("nan"), max_val=200.0)
        assert bar.value == 0.0 and bar.max_val == 200.0
        bar.set_marker(float("nan"))
        assert bar._marker_val is None
        bar.set_marker(float("inf"))
        assert bar._marker_val is None
        bar.set_marker(True)
        assert bar._marker_val is None
        bar.grab()

        # Windows Fusion QComboBox dropdown arrow must not be hidden by opaque background-color overrides.
        dropdown_css = BENCH_QSS.split("QComboBox::drop-down")[1].split("}")[0]
        assert "background-color" not in dropdown_css and "border: none" in dropdown_css

        assert set(ELECTRODE_COORDS.keys()) == set(CHANNEL_NAMES)
        assert set(CHANNEL_COLORS.keys()) == set(CHANNEL_NAMES)
        assert len(win._eeg_curves) == 8
        assert win._lane_offset(0) == 7 * (win._scale_uv * 2.2)

        actual_pens = [c.opts["pen"].color().name().upper() for c in win._eeg_curves]
        expected_pens = [CHANNEL_COLORS[ch].upper() for ch in CHANNEL_NAMES]
        assert actual_pens == expected_pens

        assert win.drone_panel.isVisible()
        assert win.findChild(QtWidgets.QScrollArea, "inspectorScroll") is not None
        assert isinstance(win.drone_panel.rc_meter, RCChannelMeterWidget)
        assert isinstance(win.scalp_map, ScalpContactMapWidget)
        assert "1000" in win.drone_panel.aux_label.text()
        assert win.drone_panel.engage_btn.isChecked() is False

        assert win.blink_slider.minimum() == 40 and win.blink_slider.maximum() == 150
        assert win.blink_slider.value() == 60
        win.blink_slider.setValue(95)
        assert engine.classifier.blink_threshold_uv == 95.0
        assert engine.dsp.blink_threshold_uv == 95.0
        assert win.blink_val.text().strip() == "95 uV"

        win.focus_slider.setValue(180)
        assert engine.classifier.focus_threshold == 1.80
        assert win.emg_slider.maximum() == 150
        win.emg_slider.setValue(70)
        assert engine.classifier.emg_ratio_ceiling == 0.70

        win.drone_panel.trim_spin.setValue(30)
        adp = engine.get_active_adapter()
        assert adp is not None and adp.get_status()["hover_trim_us"] == 30

        # Before Engage Flight is clicked, live STATE_REST ticks hold 1000 us pre-arm idle.
        for _ in range(30):
            engine.acquisition.buffer.append_batch(engine.acquisition.simulator.generate_frames(5))
            engine.process_once()
        win._refresh(force_text=True)
        assert tuple(adp.get_status()["rc_us"]) == DRONE_DISARM_RC
        assert win.drone_panel.engage_btn.isChecked() is False

        # Clicking Engage Flight latches flight_enabled=True across subsequent engine/UI refreshes.
        win.drone_panel.engage_btn.click()
        app.processEvents()
        assert adp.get_status()["flight_enabled"] is True
        assert win.drone_panel.engage_btn.isChecked() is True

        for _ in range(30):
            engine.acquisition.buffer.append_batch(engine.acquisition.simulator.generate_frames(5))
            engine.process_once()
        win._refresh(force_text=True)
        assert win.drone_panel.engage_btn.isChecked() is True
        assert adp.get_status()["flight_enabled"] is True

        # Pump past 1.0 s feature window and run normal odd/even _refresh() ticks (force_text=False):
        # all 5 bandpower numeric labels must update away from frozen "0.0".
        for _ in range(30):
            engine.acquisition.buffer.append_batch(engine.acquisition.simulator.generate_frames(5))
            engine.process_once()
        for _ in range(4):
            win._refresh()
        bp_texts = {k: lbl.text().strip() for k, (_, lbl) in win._band_bars.items()}
        assert all(float(txt) > 0.0 for txt in bp_texts.values()), f"frozen bandpower labels: {bp_texts}"

        # Calibrate Rest button captures resting C3/C4 baseline cleanly.
        win.cal_rest_btn.click()
        app.processEvents()
        assert engine.classifier.has_rest_baseline
        assert "Rest Cal" in win.cal_rest_btn.text()

        # Load LDA button loads .joblib model and synchronizes threshold sliders.
        import numpy as np
        from core.classifier import BCIClassifier

        trained = BCIClassifier(
            blink_threshold_uv=88.0,
            focus_threshold=2.10,
            emg_ratio_ceiling=0.85,
            smoothing_window=1,
        )
        rng = np.random.default_rng(7)
        X_demo = np.vstack([rng.normal(-2.0, 0.3, size=(12, 35)), rng.normal(2.0, 0.3, size=(12, 35))])
        trained.fit(X_demo, ([STATE_REST] * 12) + ([STATE_FOCUS] * 12))
        mdl_file = os.path.join(str(tmp_path), "ui_lda.joblib")
        trained.save_model(mdl_file)
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *_a, **_kw: (mdl_file, "Joblib"))
        win.load_lda_btn.click()
        app.processEvents()
        assert engine.classifier.use_ml is True
        assert win.blink_slider.value() == 88
        assert win.focus_slider.value() == 210
        assert win.emg_slider.value() == 85
        assert win.cal_rest_btn.text() == "Calibrate Rest"

        trained.set_rest_baseline(180.0, 95.0)
        trained.save_model(mdl_file)
        win.load_lda_btn.click()
        app.processEvents()
        assert win.cal_rest_btn.text() == "Rest Cal (180/95)"

        # LOCK_DSP_ERROR renders crimson DSP ERROR banner; LSL toggle failure rolls back checkbox cleanly.
        snap_dsp_err = engine._lockout(LOCK_DSP_ERROR, 0.0)
        win._update_lock_banner(snap_dsp_err)
        assert "DSP ERROR" in win.lock_banner.text()

        monkeypatch.setattr(engine, "set_lsl_enabled", lambda _en: (_ for _ in ()).throw(RuntimeError("pylsl boom")))
        win.lsl_chk.setEnabled(True)
        win.lsl_chk.setChecked(True)
        app.processEvents()
        assert win.lsl_chk.isChecked() is False
        assert "LSL toggle failed" in win.status_label.text()
        win._ui_error = ""

        # Recording into a OneDrive path surfaces [OneDrive] warning tag in status bar.
        onedrive_csv = os.path.join(str(tmp_path), "OneDrive", "bench_rec.csv")
        engine.start_recording(filepath=onedrive_csv)
        win._refresh(force_text=True)
        assert "[OneDrive]" in win.status_label.text()
        engine.stop_recording()

        for idx in range(win.scale_combo.count()):
            win.scale_combo.setCurrentIndex(idx)
            win._refresh(force_text=True)
            app.processEvents()

        for idx in range(win.timebase_combo.count()):
            win.timebase_combo.setCurrentIndex(idx)
            win._refresh(force_text=True)
            app.processEvents()

        win.scalp_map.channelClicked.emit("F3")
        assert win.fft_channel_combo.currentText() == "F3"
        assert win._fft_curve.opts["pen"].color().name().upper() == CHANNEL_COLORS["F3"].upper()

        win.freeze_btn.setChecked(True)
        win._refresh()
        assert "[FROZEN]" in win.status_label.text()
        win.freeze_btn.setChecked(False)

        pix = win.grab()
        assert not pix.isNull()
        assert isinstance(win.scalp_map._screen_nodes, dict)
        assert len(win.scalp_map._screen_nodes) == 8
        for p_ch, o_ch in (("P3", "O1"), ("P4", "O2")):
            px_p, py_p, _ = win.scalp_map._screen_nodes[p_ch]
            px_o, py_o, _ = win.scalp_map._screen_nodes[o_ch]
            assert math.hypot(px_p - px_o, py_p - py_o) > 2.0 * win.scalp_map.NODE_RADIUS

        engine.inject_fault(enabled=True)
        for _ in range(30):
            engine.acquisition.buffer.append_batch(engine.acquisition.simulator.generate_frames(5))
            engine.process_once()
        win._refresh(force_text=True)
        win.grab()
        app.processEvents()
        assert win.state_badge.text() == STATE_NEUTRAL_HOVER
        assert "SAFETY LOCK" in win.lock_banner.text()

        # Manual E-STOP latches 1000 us disarm, resets Engage Flight to unchecked, and enables Clear E-Stop.
        win.estop_btn.click()
        app.processEvents()
        snap_estop = engine.get_snapshot()
        assert snap_estop.adapter_status.get("estop_latched") is True
        assert snap_estop.adapter_status.get("flight_enabled") is False
        assert win.drone_panel.engage_btn.isChecked() is False
        assert tuple(snap_estop.adapter_status.get("rc_us", ())) == DRONE_DISARM_RC
        assert win.clear_estop_btn.isVisible() and win.clear_estop_btn.isEnabled()

        win.clear_estop_btn.click()
        app.processEvents()
        assert engine.get_snapshot().adapter_status.get("estop_latched") is False
        assert win.drone_panel.engage_btn.isChecked() is False
        assert not win.clear_estop_btn.isVisible()

        assert not unhandled, f"Unhandled Qt callback exceptions: {unhandled}"
    finally:
        sys.excepthook = old_hook
        if win is not None:
            win.close()
            win.close()  # verify idempotent closeEvent
        engine.stop()


def test_gui_auto_close_zero_and_sigint_handler_restoration() -> None:
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    sentinel_called = []

    def _prev_handler(*_args: object) -> None:
        sentinel_called.append(True)

    orig = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _prev_handler)
    try:
        assert run_main(["--auto-close-ms", "0"]) == 0
        assert signal.getsignal(signal.SIGINT) is _prev_handler

        QtCore.QTimer.singleShot(120, lambda: signal.raise_signal(signal.SIGINT))
        assert run_main(["--adapter", "DRONE"]) == 0
        assert signal.getsignal(signal.SIGINT) is _prev_handler
    finally:
        signal.signal(signal.SIGINT, orig)
