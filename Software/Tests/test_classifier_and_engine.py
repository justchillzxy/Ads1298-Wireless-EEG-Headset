import csv
import inspect
import math
import os
import socket
import threading
import time
from typing import Any, Dict, List

import numpy as np
import pytest

from adapters.base import OutputAdapter
import adapters.microbot_adapter as microbot_mod
from adapters.flappy_adapter import FlappyAdapter
from adapters.microbot_adapter import MicrobotAdapter, MicrobotPose, pack_espnow_command
from apps.flappy_bird import BIRD_X, GROUND_Y, PIPE_GAP, PIPE_SPEED, PIPE_WIDTH, FlappyBCIGame, main as flappy_main
from config import (
    BLINK_THRESHOLD_MIN_UV,
    DRONE_MSP_SERIAL_PORT,
    DRONE_MSP_UDP_HOST,
    DRONE_MSP_UDP_PORT,
    FRONTAL_CHANNELS,
    POST_BLINK_BLANK_TICKS,
    STATE_BLINK,
    STATE_FOCUS,
    STATE_LEFT,
    STATE_NEUTRAL_HOVER,
    STATE_REST,
    STATE_RIGHT,
)
from core import timing
import core.lsl_bridge as lsl_mod
from core.acquisition import AcquisitionManager, CircularEEGBuffer, SOURCE_SERIAL, SOURCE_SIMULATOR, SOURCE_UDP, SyntheticEEGSimulator
from core.classifier import BCIClassifier
from core.dsp import DSPProcessor
from core.engine import LOCK_DSP_ERROR, LOCK_FAULT, LOCK_RECOVERING, LOCK_STALE, CoreEngine
from core.lsl_bridge import LSLBridge
from core.recorder import CSVRecorder
import main as main_mod
from main import _resolve_drone_transport, build_arg_parser, build_engine, main as run_main
from tools.offline_portfolio_plots import generate_portfolio_plots, load_recorded_csv, main as plots_main


def _pump(engine: CoreEngine, seconds: float, batch: int = 5) -> None:
    samples = int(round(seconds * engine.sample_rate))
    for _ in range(0, samples, batch):
        engine.acquisition.buffer.append_batch(engine.acquisition.simulator.generate_frames(batch))
        engine.process_once()


def test_engine_simulator_injections_and_fault_recovery() -> None:
    engine = CoreEngine(sample_rate=250, safety_hold_sec=0.4)

    _pump(engine, 1.4)
    snap = engine.get_snapshot()
    assert snap.safety_ok and snap.active_state == STATE_REST

    engine.inject_blink(duration_s=0.24)
    _pump(engine, 0.20)
    snap = engine.get_snapshot()
    assert snap.safety_ok and snap.active_state == STATE_BLINK

    engine.clear_injections()
    _pump(engine, 1.2)
    assert engine.get_snapshot().active_state == STATE_REST

    engine.inject_focus(duration_s=2.5)
    _pump(engine, 1.2)
    snap = engine.get_snapshot()
    assert snap.safety_ok and snap.active_state == STATE_FOCUS

    engine.inject_left(duration_s=2.5)
    _pump(engine, 1.2)
    assert engine.get_snapshot().active_state == STATE_LEFT

    engine.inject_right(duration_s=2.5)
    _pump(engine, 1.2)
    assert engine.get_snapshot().active_state == STATE_RIGHT

    engine.inject_fault(True)
    _pump(engine, 0.55)
    snap = engine.get_snapshot()
    assert not snap.safety_ok
    assert snap.lock_reason == LOCK_FAULT
    assert FRONTAL_CHANNELS[0] in snap.safety_report.fault_channels
    assert snap.active_state == STATE_NEUTRAL_HOVER

    engine.clear_injections()
    _pump(engine, 0.60)
    snap_hold = engine.get_snapshot()
    assert snap_hold.safety_report.safety_ok
    assert not snap_hold.safety_ok
    assert snap_hold.lock_reason == LOCK_RECOVERING
    assert snap_hold.active_state == STATE_NEUTRAL_HOVER

    _pump(engine, 0.50)
    snap_ok = engine.get_snapshot()
    assert snap_ok.safety_ok and snap_ok.active_state == STATE_REST


def test_post_rail_iir_ringing_recovery_uses_aligned_buffer(monkeypatch) -> None:
    # Verify CircularEEGBuffer.repair_tail() preserves earlier samples outside the repaired tail (including wrap).
    ring = CircularEEGBuffer(capacity_samples=10, num_channels=2)
    ring.append_arrays(np.arange(24, dtype=np.float64).reshape(12, 2))  # wraps write pointer to 2; holds rows 2..11
    ring.repair_tail(np.full((4, 2), -99.0))
    latest_10, _, _ = ring.get_latest(10)
    expected_early = np.arange(4, 16, dtype=np.float64).reshape(6, 2)
    np.testing.assert_allclose(latest_10[:6], expected_early)
    np.testing.assert_allclose(latest_10[6:], np.full((4, 2), -99.0))

    engine = CoreEngine(sample_rate=250, safety_hold_sec=0.3)
    _pump(engine, 1.2)
    assert engine.get_snapshot().safety_ok

    engine.inject_fault(True, rail=True)
    _pump(engine, 0.60)
    assert not engine.get_snapshot().safety_ok

    engine.clear_injections()
    _pump(engine, 0.52)  # just before recovery tick

    # Verify _tick() reads safety window from _raw_aligned_buffer rather than acquisition.buffer.
    orig_get = engine.acquisition.buffer.get_latest

    def _forbid_raw_get_latest(*_a, **_kw):
        raise AssertionError("_tick() must read from _raw_aligned_buffer, not acquisition.buffer.get_latest")

    monkeypatch.setattr(engine.acquisition.buffer, "get_latest", _forbid_raw_get_latest)
    try:
        _pump(engine, 0.08)
    finally:
        monkeypatch.setattr(engine.acquisition.buffer, "get_latest", orig_get)

    _, filt = engine.get_plot_windows(250)
    assert np.all(np.isfinite(filt))
    assert float(np.abs(filt).max()) < 250.0

    _pump(engine, 0.40)
    snap = engine.get_snapshot()
    assert snap.safety_ok and snap.active_state == STATE_REST


def test_cli_overrides_validators_port_collisions_and_lazy_adapter_init() -> None:
    parser = build_arg_parser()

    main_src = inspect.getsource(main_mod)
    assert "\nfrom adapters" not in main_src
    micro_src = inspect.getsource(microbot_mod)
    assert "\nimport cv2" not in micro_src

    defaults = parser.parse_args([])
    assert defaults.drone_host is None and defaults.drone_port is None and defaults.drone_serial_port is None
    assert _resolve_drone_transport(defaults, parser) == "UDP"

    ser_only = parser.parse_args(["--drone-serial-port", "COM11"])
    assert _resolve_drone_transport(ser_only, parser) == "SERIAL"

    both = parser.parse_args(["--drone-serial-port", "COM11", "--drone-host", "192.168.4.1"])
    with pytest.raises(ValueError):
        _resolve_drone_transport(both)
    with pytest.raises(SystemExit):
        _resolve_drone_transport(both, parser)

    forced = parser.parse_args(["--drone-transport", "SERIAL", "--drone-host", "192.168.4.1"])
    assert _resolve_drone_transport(forced, parser) == "SERIAL"

    # Latent & case-insensitive COM collisions and --demo-script on non-simulator sources must fail fast.
    for bad_cli in (
        ["--headless-seconds", "0", "--source", "SERIAL", "--serial-port", "COM6", "--drone-serial-port", "com6"],
        ["--headless-seconds", "0", "--source", "SERIAL", "--serial-port", "COM4", "--drone-transport", "SERIAL"],
        ["--headless-seconds", "0", "--source", "SERIAL", "--serial-port", "com5", "--microbot-port", "COM5"],
        ["--headless-seconds", "0", "--source", "UDP", "--demo-script"],
    ):
        with pytest.raises(SystemExit):
            run_main(bad_cli)

    zero_args = parser.parse_args(["--auto-close-ms", "0", "--headless-seconds", "0", "--camera-index", "0"])
    assert zero_args.auto_close_ms == 0 and zero_args.headless_seconds == 0.0

    for bad_argv in (
        ["--baud", "0"],
        ["--baud", "-9600"],
        ["--drone-serial-baud", "0"],
        ["--microbot-baud", "0"],
        ["--udp-port", "0"],
        ["--udp-port", "70000"],
        ["--drone-port", "65536"],
        ["--camera-index", "-1"],
        ["--headless-seconds", "-0.1"],
        ["--headless-seconds", "nan"],
        ["--auto-close-ms", "-5"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_argv)

    args = parser.parse_args(
        [
            "--source", "SERIAL",
            "--serial-port", "COM9",
            "--baud", "460800",
            "--udp-host", "127.0.0.1",
            "--udp-port", "9999",
            "--drone-serial-port", "COM11",
            "--drone-serial-baud", "230400",
            "--camera-index", "2",
            "--microbot-port", "COM12",
            "--microbot-baud", "57600",
        ]
    )
    engine = build_engine(
        sample_rate=args.sample_rate,
        source=args.source,
        adapter="NONE",
        serial_port=args.serial_port,
        serial_baud=args.baud,
        udp_host=args.udp_host,
        udp_port=args.udp_port,
        drone_host=DRONE_MSP_UDP_HOST if args.drone_host is None else args.drone_host,
        drone_port=DRONE_MSP_UDP_PORT if args.drone_port is None else args.drone_port,
        drone_serial_port=DRONE_MSP_SERIAL_PORT if args.drone_serial_port is None else args.drone_serial_port,
        drone_serial_baud=args.drone_serial_baud,
        drone_transport=_resolve_drone_transport(args, parser),
        camera_index=args.camera_index,
        microbot_port=args.microbot_port,
        microbot_baud=args.microbot_baud,
    )
    assert engine.acquisition.source == "SERIAL"
    assert engine.acquisition.serial_port == "COM9"
    assert engine.acquisition.serial_baud == 460800
    assert engine.acquisition.udp_host == "127.0.0.1"
    assert engine.acquisition.udp_port == 9999

    assert len(dict.keys(engine._adapters)) == 0
    assert engine.list_adapters() == ["NONE", "DRONE", "FLAPPY", "MICROBOT"]

    flappy = engine._adapters["FLAPPY"]
    drone = engine._adapters["DRONE"]
    micro = engine._adapters["MICROBOT"]
    assert drone.serial_port == "COM11" and drone.serial_baud == 230400 and drone.transport == "SERIAL"
    assert micro.camera_index == 2 and micro.serial_port == "COM12" and micro.serial_baud == 57600

    assert flappy._sock is None and flappy._keyboard is None
    assert drone._sock is None and drone._serial is None and drone._thread is None
    assert micro._serial is None and micro._thread is None and micro._tracker is None

    assert run_main(["--headless-seconds", "0", "--adapter", "NONE"]) == 0


def test_engine_loop_survival_factory_retry_live_setters_and_lsl_stop(monkeypatch, tmp_path) -> None:
    class _SpyAdapter(OutputAdapter):
        name = "SPY"

        def __init__(self) -> None:
            self.updates = 0
            self.estops = 0

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def on_bci_update(self, state: str, safety_ok: bool, confidence: float, metrics: Dict[str, Any]) -> None:
            self.updates += 1

        def emergency_stop(self) -> None:
            self.estops += 1

        def get_status(self) -> Dict[str, Any]:
            return {"updates": self.updates, "estops": self.estops}

    engine = CoreEngine(sample_rate=250)

    # _LazyAdapterDict retains factory if first instantiation fails so retry succeeds.
    attempts = {"n": 0}

    def _flaky_factory() -> OutputAdapter:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient init error")
        return _SpyAdapter()

    engine.register_adapter_factory("SPY", _flaky_factory)
    with pytest.raises(RuntimeError):
        engine.set_adapter("SPY")
    assert "SPY" in engine.list_adapters()
    engine.set_adapter("SPY")
    spy = engine.get_active_adapter()
    assert isinstance(spy, _SpyAdapter)

    # Runtime threshold setters clamp bounds and update snapshot.
    assert engine.set_focus_index_threshold(9.0) == 4.0
    assert engine.set_emg_beta_ratio_ceiling(0.05) == 0.20
    assert engine.get_snapshot().focus_threshold == 4.0
    assert engine.get_snapshot().emg_ratio_ceiling == 0.20
    engine.set_focus_index_threshold(1.35)
    engine.set_emg_beta_ratio_ceiling(0.55)

    # Recorder open error surfaces in EngineSnapshot immediately.
    bad_dir_as_file = str(tmp_path)  # opening a directory as a CSV file raises OSError
    with pytest.raises(OSError):
        engine.start_recording(filepath=bad_dir_as_file)
    snap_err = engine.get_snapshot()
    assert snap_err.recorder_error != "" and snap_err.transport_error != ""
    engine.recorder.last_error = ""

    _pump(engine, 1.2)
    engine.acquisition.buffer.append_batch(engine.acquisition.simulator.generate_frames(7))
    raw_w, filt_w = engine.get_plot_windows(100)
    assert raw_w.shape == filt_w.shape == (100, 8)

    engine.process_once()
    engine.inject_blink(0.24)
    _pump(engine, 0.12)
    hold_before = engine.classifier._blink_hold
    engine.process_once()  # n_new == 0
    assert engine.classifier._blink_hold == hold_before

    spy.updates = 0
    spy.estops = 0
    engine.inject_fault(True)
    _pump(engine, 0.55)
    assert spy.updates > 0 and spy.estops == 0

    engine.trigger_emergency_stop()
    assert spy.estops == 1

    # LSL enabled before stop() must be disabled cleanly by engine.stop().
    engine.lsl.available = True
    engine.lsl.enabled = True
    engine.lsl._outlet = object()
    engine.stop()
    assert engine.lsl.enabled is False and engine.lsl._outlet is None

    # Timing ref rollback if acquisition.start() raises inside engine.start().
    refs_before = timing._refs
    orig_acq_start = engine.acquisition.start
    monkeypatch.setattr(engine.acquisition, "start", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        engine.start()
    assert timing._refs == refs_before
    monkeypatch.setattr(engine.acquisition, "start", orig_acq_start)

    calls = {"n": 0}
    orig_process_once = engine.process_once

    def _flaky_process_once():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient dsp glitch")
        return orig_process_once()

    monkeypatch.setattr(engine, "process_once", _flaky_process_once)
    engine.start()
    try:
        time.sleep(0.12)
        assert engine._thread is not None and engine._thread.is_alive()
        assert calls["n"] >= 2
    finally:
        monkeypatch.setattr(engine, "process_once", orig_process_once)
        engine.stop()
    assert LOCK_DSP_ERROR == "dsp error"


def test_engine_stale_stream_locks_neutral_hover() -> None:
    engine = CoreEngine(sample_rate=250, stale_timeout_sec=0.12)
    engine.inject_focus(duration_s=3.0)
    _pump(engine, 1.3)
    assert engine.get_snapshot().active_state == STATE_FOCUS

    time.sleep(0.16)
    snap = engine.process_once()
    assert not snap.safety_ok
    assert snap.lock_reason == LOCK_STALE
    assert snap.active_state == STATE_NEUTRAL_HOVER


def test_source_switch_under_live_threads() -> None:
    engine = CoreEngine(sample_rate=250)
    engine.start()
    try:
        time.sleep(0.25)
        engine.set_source(SOURCE_UDP)
        time.sleep(0.08)
        engine.set_source(SOURCE_SIMULATOR)
        time.sleep(1.15)
        snap = engine.get_snapshot()
        assert snap.source == SOURCE_SIMULATOR
        assert snap.packets_received > 150
    finally:
        engine.stop()


def test_classifier_blink_hold_confidence_clamping_and_lda_fit(tmp_path) -> None:
    clf_clamped = BCIClassifier(blink_threshold_uv=-25.0, lateralization_threshold=0.0)
    assert clf_clamped.blink_threshold_uv == BLINK_THRESHOLD_MIN_UV
    assert clf_clamped.lateralization_threshold == pytest.approx(0.05)
    for bad_lat in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            BCIClassifier(lateralization_threshold=bad_lat)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        BCIClassifier().fit(np.array([[1.0, float("nan")], [2.0, 3.0]]), ["REST", "FOCUS"])

    dsp = DSPProcessor(sample_rate=250)
    # Unilateral jaw-clench EMG burst (strong C3 asymmetry + broadband 13-40 Hz muscle noise) must block LEFT/RIGHT.
    rng_emg = np.random.default_rng(77)
    unilateral_jaw = np.tile((3.0 * np.sin(2 * np.pi * 10 * (np.arange(500) / 250.0)))[:, None], (1, 8))
    for ch_name in ("F3", "C3"):
        unilateral_jaw[:, ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"].index(ch_name)] = rng_emg.normal(
            0.0, 20.0, size=500
        )
    filt_unilat = dsp.process_chunk(unilateral_jaw)[-250:]
    feats_unilat = dsp.extract_features(filt_unilat)
    assert abs(feats_unilat.lateralization_index) > 0.32
    assert feats_unilat.emg_ratio >= BCIClassifier().emg_ratio_ceiling
    assert BCIClassifier(smoothing_window=1).predict(feats_unilat, safety_ok=True).state == STATE_REST
    dsp.reset_state()
    blink_win = np.zeros((250, 8))
    blink_win[-40:, 3] = 95.0
    blink_win[-40:, 4] = 95.0
    rest_win = np.tile((15.0 * np.sin(2 * np.pi * 10 * (np.arange(250) / 250.0)))[:, None], (1, 8))

    clf_hold = BCIClassifier(blink_hold_ticks=4)
    r1 = clf_hold.predict(dsp.extract_features(blink_win), safety_ok=True)
    r2 = clf_hold.predict(dsp.extract_features(rest_win), safety_ok=True)
    r3 = clf_hold.predict(dsp.extract_features(rest_win), safety_ok=True)
    assert r1.state == STATE_BLINK and r2.state == STATE_BLINK and r3.state == STATE_BLINK
    assert r2.confidence == pytest.approx(r1.confidence)
    assert r3.confidence == pytest.approx(r1.confidence)

    sim = SyntheticEEGSimulator(sample_rate=250, seed=99)
    rows, labels = [], []
    for label, trigger in (
        (STATE_REST, sim.clear_injections),
        (STATE_FOCUS, lambda: sim.inject_focus(10.0)),
        (STATE_LEFT, lambda: sim.inject_left(10.0)),
        (STATE_RIGHT, lambda: sim.inject_right(10.0)),
    ):
        trigger()
        dsp.process_chunk(np.vstack([f.channels_uv for f in sim.generate_frames(250)]))
        for _ in range(12):
            raw = np.vstack([f.channels_uv for f in sim.generate_frames(125)])
            rows.append(dsp.extract_features(dsp.process_chunk(raw)).feature_vector)
            labels.append(label)

    clf = BCIClassifier(smoothing_window=1)
    assert clf.fit(np.vstack(rows), labels) >= 0.95

    model_path = os.path.join(str(tmp_path), "lda_bci.joblib")
    clf.save_model(model_path)

    loaded = BCIClassifier(smoothing_window=1)
    loaded.load_model(model_path)
    assert loaded.use_ml and loaded.is_fitted

    sim.inject_focus(3.0)
    filt = dsp.process_chunk(np.vstack([f.channels_uv for f in sim.generate_frames(250)]))
    feats = dsp.extract_features(filt)

    pred = loaded.predict(feats, safety_ok=True)
    assert pred.state == STATE_FOCUS and pred.mode == "LDA"
    assert loaded.predict(feats_unilat, safety_ok=True).state == STATE_REST
    assert loaded.predict(feats, safety_ok=False).state == STATE_NEUTRAL_HOVER


def test_recorder_t0_capture_full_queue_stop_and_offline_plots(tmp_path) -> None:
    rec = CSVRecorder(output_dir=str(tmp_path), sample_rate=250, max_queue_batches=2)
    p1 = rec.start()
    ts = np.arange(5, dtype=np.uint64) * 4000
    pids = np.arange(5, dtype=np.uint16)
    zeros = np.zeros((5, 8))
    for _ in range(8):
        rec.record_chunk(ts, pids, zeros, zeros, STATE_REST, True)
    rec.stop()

    p2 = rec.start()
    rec.record_chunk(ts, pids, zeros, zeros, STATE_REST, True)
    rec.stop()
    assert p1 != p2 and os.path.isfile(p1) and os.path.isfile(p2)

    with open(p2, encoding="utf-8") as fh:
        wall_times = [float(r["wall_time_s"]) for r in csv.DictReader(fh)]
    assert len(wall_times) == 5
    assert all(wall_times[i] < wall_times[i + 1] for i in range(len(wall_times) - 1))

    csv_file = os.path.join(str(tmp_path), "session.csv")
    plots_dir = os.path.join(str(tmp_path), "charts")

    engine = CoreEngine(sample_rate=250)
    engine.start_recording(filepath=csv_file)
    _pump(engine, 0.20)
    engine.inject_blink()
    _pump(engine, 1.20)
    engine.stop()

    t_sec, raw, filt, names, _ = load_recorded_csv(csv_file)
    assert names == ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"]
    assert raw.shape == filt.shape and raw.shape[0] >= 340 and raw.shape[1] == 8
    assert int(round(t_sec[0] * 250)) == 0
    assert np.all(np.diff(t_sec) >= 0.0)

    charts = generate_portfolio_plots(csv_path=csv_file, output_dir=plots_dir, sample_rate=250)
    assert len(charts) == 3
    assert all(os.path.isfile(p) and os.path.getsize(p) > 5000 for p in charts)

    bad_csv = os.path.join(str(tmp_path), "bad_cols.csv")
    with open(bad_csv, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows([["timestamp_us", "foo"], ["0", "1"]])
    with pytest.raises(ValueError):
        load_recorded_csv(bad_csv)
    with pytest.raises(SystemExit):
        plots_main(["--csv", csv_file, "--fs", "0"])


def test_lsl_bridge_disable_clears_outlet_and_sets_metadata(monkeypatch) -> None:
    xml_labels: List[str] = []

    class _FakeNode:
        def append_child(self, _name: str):
            return self

        def append_child_value(self, key: str, val: str) -> None:
            if key == "label":
                xml_labels.append(val)

    class _FakeInfo:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def desc(self) -> _FakeNode:
            return _FakeNode()

    class _FakeOutlet:
        def __init__(self, _info: Any) -> None:
            self.pushed = 0

        def push_chunk(self, _rows: Any) -> None:
            self.pushed += 1

    monkeypatch.setattr(lsl_mod, "StreamInfo", _FakeInfo, raising=False)
    monkeypatch.setattr(lsl_mod, "StreamOutlet", _FakeOutlet, raising=False)
    bridge = LSLBridge(sample_rate=250)
    bridge.available = True

    assert bridge.set_enabled(True) is True
    assert bridge._outlet is not None
    assert xml_labels == ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"]
    bridge.push_chunk(np.zeros((5, 8)))
    assert bridge._outlet.pushed == 1

    assert bridge.set_enabled(False) is False
    assert bridge._outlet is None


def test_flappy_microbot_and_game_safety_contracts(monkeypatch) -> None:
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(0.2)

    flappy = FlappyAdapter(udp_host="127.0.0.1", udp_port=rx.getsockname()[1], cooldown_sec=0.05)
    assert flappy.trigger_states == {STATE_BLINK}
    timing.acquire()
    flappy.start()
    try:
        # Fault sets "blocked"; recovery clears "blocked" back to "-".
        flappy.on_bci_update(STATE_REST, safety_ok=False, confidence=0.9, metrics={})
        assert flappy.last_trigger_state == "blocked"
        flappy.on_bci_update(STATE_REST, safety_ok=True, confidence=0.9, metrics={})
        assert flappy.last_trigger_state == "-"

        # 1) Sustained STATE_BLINK across 8 ticks (even past cooldown_sec=0.05) fires strictly ONCE.
        for tick_idx in range(8):
            flappy.on_bci_update(STATE_BLINK, safety_ok=True, confidence=0.9, metrics={})
            if tick_idx < 7:
                time.sleep(0.015)
        pkt, _ = rx.recvfrom(128)
        assert pkt.startswith(b"JUMP:")
        assert flappy.jump_count == 1

        # 2) Returning to STATE_REST re-arms the rising edge; next STATE_BLINK past cooldown fires again.
        flappy.cooldown_sec = 0.10
        flappy.on_bci_update(STATE_REST, safety_ok=True, confidence=0.9, metrics={})
        time.sleep(0.11)
        flappy.on_bci_update(STATE_BLINK, safety_ok=True, confidence=0.9, metrics={})
        pkt2, _ = rx.recvfrom(128)
        assert pkt2 == b"JUMP:BLINK"
        assert flappy.jump_count == 2

        # Latched E-stop blocks blinks; clearing E-stop re-enables jumps.
        flappy.emergency_stop()
        time.sleep(0.12)
        flappy.on_bci_update(STATE_BLINK, safety_ok=True, confidence=0.9, metrics={})
        assert flappy.jump_count == 2
        flappy.clear_emergency_stop()
        flappy.on_bci_update(STATE_BLINK, safety_ok=True, confidence=0.9, metrics={})
        assert flappy.jump_count == 3
    finally:
        flappy.stop()
        timing.release()
        rx.close()

    # Microbot: 25 Hz steady-state TX pacing, RX drain before write, and stale _poses clear on camera exit.
    for bad_args in ((256, 0, 0), (-1, 0, 0), (1, float("nan"), 0), (True, 0, 0)):
        with pytest.raises(ValueError):
            pack_espnow_command(*bad_args)  # type: ignore[arg-type]

    serial_opens = []

    class _FakeSer:
        def __init__(self, *_a, **_kw) -> None:
            self.in_waiting = 8
            self.reads: List[int] = []
            self.writes: List[bytes] = []
            self.closed = False
            serial_opens.append(self)

        def read(self, n: int) -> bytes:
            self.reads.append(n)
            self.in_waiting = 0
            return b"DBG\r\n123"

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            return len(data)

        def close(self) -> None:
            self.closed = True

    class _FakeSerMod:
        Serial = _FakeSer

    monkeypatch.setattr(microbot_mod, "serial", _FakeSerMod)
    micro = MicrobotAdapter(enable_camera=False, watchdog_timeout_sec=0.50, tx_hz=25.0)
    micro.start()
    micro.start()
    assert len(serial_opens) == 1

    # Feed STATE_REST at 50 Hz for 0.30 s -> steady-state TX paces near 25 Hz (~7-9 pkts), NOT 50 Hz (~16 pkts).
    t_start = time.monotonic()
    while time.monotonic() - t_start < 0.30:
        micro.on_bci_update(STATE_REST, safety_ok=True, confidence=0.9, metrics={})
        time.sleep(0.02)
    sent_steady = micro.get_status()["commands_sent"]
    assert 4 <= sent_steady <= 11, f"expected ~7-8 pkts at 25 Hz over 0.30s, got {sent_steady}"
    assert serial_opens[0].reads and serial_opens[0].reads[0] == 8

    # Dedicated _tracker_lock must never block _lock (on_bci_update / emergency_stop / get_status).
    assert micro._tracker_lock is not micro._lock
    micro._tracker_lock.acquire()
    try:
        assert micro._lock.acquire(blocking=False)
        micro._lock.release()
        micro.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.9, metrics={})
        assert micro.get_status()["cmd_linear_mm_s"] == 120
    finally:
        micro._tracker_lock.release()

    # Populate _poses, then run _vision_loop() with unavailable camera -> finally clears _poses.
    arena = micro.tracker.generate_synthetic_arena(((3, 180, 210),))
    assert 3 in micro.process_frame(arena)
    real_cv2 = microbot_mod._get_cv2()

    class _ClosedCap:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    class _StubCV2:
        CAP_DSHOW = getattr(real_cv2, "CAP_DSHOW", 700)
        aruco = real_cv2.aruco

        @staticmethod
        def VideoCapture(*_a: Any, **_kw: Any) -> _ClosedCap:
            return _ClosedCap()

    monkeypatch.setattr(microbot_mod, "_get_cv2", lambda: _StubCV2)
    try:
        micro._vision_loop()
    finally:
        monkeypatch.setattr(microbot_mod, "_get_cv2", lambda: real_cv2)
    assert micro.get_status()["tracked_bots"] == 0

    # Even if vision_thread stays alive past join timeout, stop() still sends (0, 0) and closes _serial.
    class _StuckVisionThread:
        def join(self, timeout: float = 0.0) -> None:
            pass

        def is_alive(self) -> bool:
            return True

    micro._thread = _StuckVisionThread()  # type: ignore[assignment]
    writes_before_stop = len(serial_opens[0].writes)
    micro.stop()
    assert serial_opens[0].closed is True
    assert micro._serial is None
    assert len(serial_opens[0].writes) > writes_before_stop
    assert serial_opens[0].writes[-1] == pack_espnow_command(micro.bot_id, 0, 0)
    assert "did not stop cleanly" in micro.get_status()["last_error"]
    micro._thread = None

    # Failed vision thread startup in MicrobotAdapter.start() stops _tx_thread, closes _serial, and resets _running.
    orig_thread_cls = microbot_mod.threading.Thread
    spawn_count = {"n": 0}

    def _fail_second_thread(*args: Any, **kwargs: Any) -> Any:
        spawn_count["n"] += 1
        inst = orig_thread_cls(*args, **kwargs)
        if spawn_count["n"] == 2:
            def _boom() -> None:
                raise RuntimeError("vision thread spawn failed")
            inst.start = _boom  # type: ignore[method-assign]
        return inst

    micro_fail = MicrobotAdapter(enable_camera=True, tx_hz=25.0)
    monkeypatch.setattr(microbot_mod.threading, "Thread", _fail_second_thread)
    try:
        with pytest.raises(RuntimeError):
            micro_fail.start()
    finally:
        monkeypatch.setattr(microbot_mod.threading, "Thread", orig_thread_cls)
    assert micro_fail.get_status()["running"] is False
    assert micro_fail._serial is None and micro_fail._tx_thread is None and micro_fail._thread is None
    assert serial_opens[-1].closed is True

    # FlappyBCIGame: port & max-frames validation, collision-before-score, coalesced UDP datagrams, and 0.6 s grace.
    for bad_flag in (["--port", "0"], ["--port", "70000"], ["--max-frames", "-1"]):
        with pytest.raises(SystemExit):
            flappy_main(bad_flag)

    game = FlappyBCIGame(udp_host="127.0.0.1", udp_port=5005, crash_grace_sec=0.6)
    _, bottom_rect = game.pipe_rects(200.0, 300)
    assert bottom_rect.bottom == GROUND_Y

    # Pipe passing BIRD_X on the exact frame the bird collides with the top pipe must award 0 points.
    game.reset_round()
    game.frame = 1  # avoid spawning a second pipe on step()
    game.bird_y = 20.0
    game.bird_vy = 0.0
    # After x -= PIPE_SPEED (3.0), x + PIPE_WIDTH == BIRD_X - 1 (< BIRD_X), while bird_y=20 hits top pipe (0..212).
    game.pipes = [(float(BIRD_X - PIPE_WIDTH - 1 + PIPE_SPEED), 300, False)]
    game.step()
    assert game.game_over is True
    assert game.score == 0

    # Two buffered UDP JUMP datagrams drained in one poll_udp() increment udp_jumps once.
    game.reset_round()
    sock_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_rx.setblocking(False)
    sock_rx.bind(("127.0.0.1", 0))
    game._sock = sock_rx
    sock_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        target = sock_rx.getsockname()
        sock_tx.sendto(b"JUMP:BLINK", target)
        sock_tx.sendto(b"JUMP:BLINK", target)
        time.sleep(0.01)
        assert game.poll_udp() is True
        assert game.udp_jumps == 1
    finally:
        sock_tx.close()
        game.close_udp()


def test_subrail_bump_recovery_rest_baseline_blankout_and_lda_hardening(monkeypatch, tmp_path) -> None:
    import joblib

    # 1) Sub-rail electrode tap (100,000 uV < 190,000 uV rail_uv_threshold) must not ring 1 Hz IIR on recovery.
    engine = CoreEngine(sample_rate=250, safety_hold_sec=0.3)
    _pump(engine, 1.2)
    assert engine.get_snapshot().safety_ok

    sim = engine.acquisition.simulator
    buf = engine.acquisition.buffer
    for _ in range(15):  # 75 samples (0.30 s) of +100 mV sub-rail tap on F3
        frames = sim.generate_frames(5)
        for fr in frames:
            fr.channels_uv[4] = 100000.0
        buf.append_batch(frames)
        engine.process_once()
    snap_subrail = engine.get_snapshot()
    assert not snap_subrail.safety_ok and snap_subrail.lock_reason == LOCK_FAULT
    assert not any(ch.is_railed for ch in snap_subrail.safety_report.channels)

    _pump(engine, 0.56)  # safety window (0.50 s) is now clean, while pre-window slice still holds the 100 mV tap
    _, filt_recovered = engine.get_plot_windows(250)
    assert np.all(np.isfinite(filt_recovered))
    assert float(np.abs(filt_recovered).max()) < 180.0
    # Calibration must reject while LOCK_RECOVERING is active and while the newest 1.0 s window still holds fault tail.
    assert engine.get_snapshot().lock_reason == LOCK_RECOVERING
    with pytest.raises(RuntimeError):
        engine.calibrate_rest_baseline()

    # 2) C3/C4 rest-baseline calibration zeros out resting impedance asymmetry and blocks calibration on fault.
    dsp = DSPProcessor(sample_rate=250)
    t = np.arange(250) / 250.0
    asym_rest = np.tile((10.0 * np.sin(2 * np.pi * 10.0 * t))[:, None], (1, 8))
    c3_i = ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"].index("C3")
    c4_i = ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"].index("C4")
    asym_rest[:, c3_i] = 28.0 * np.sin(2 * np.pi * 11.0 * t)
    asym_rest[:, c4_i] = 12.0 * np.sin(2 * np.pi * 11.0 * t)
    feats_asym = dsp.extract_features(asym_rest)
    clf_base = BCIClassifier(smoothing_window=1, post_blink_blank_ticks=4)
    assert clf_base.predict(feats_asym, safety_ok=True).state == STATE_LEFT  # biased before calibration

    clf_base.set_rest_baseline(feats_asym.c3_mu_beta, feats_asym.c4_mu_beta)
    assert clf_base.predict(feats_asym, safety_ok=True).state == STATE_REST  # zeroed at rest

    # Genuine right-hand MI (ERD suppressing C3) triggers STATE_RIGHT cleanly after rest calibration.
    right_erd = asym_rest.copy()
    right_erd[:, c3_i] = 9.0 * np.sin(2 * np.pi * 11.0 * t)
    assert clf_base.predict(dsp.extract_features(right_erd), safety_ok=True).state == STATE_RIGHT

    _pump(engine, 0.50)
    c3_cal, c4_cal = engine.calibrate_rest_baseline()
    assert c3_cal > 0.0 and c4_cal > 0.0 and engine.classifier.has_rest_baseline
    engine.inject_fault(True)
    _pump(engine, 0.55)
    with pytest.raises(RuntimeError):
        engine.calibrate_rest_baseline()
    engine.clear_injections()
    _pump(engine, 0.56)  # 0.50 s safety window is clean, but 0.44 s of 50 Hz fault remains inside 1.0 s window!
    with pytest.raises(RuntimeError):
        engine.calibrate_rest_baseline()

    # 3) Post-blink blankout suppresses non-blink FOCUS/LEFT/RIGHT right after blink hold while allowing fresh BLINK.
    blink_win = np.zeros((250, 8))
    blink_win[-30:, 3] = 95.0
    blink_win[-30:, 4] = 95.0
    feats_blink = dsp.extract_features(blink_win)
    feats_right = dsp.extract_features(right_erd)

    clf_blank = BCIClassifier(smoothing_window=1, blink_hold_ticks=2, post_blink_blank_ticks=3)
    clf_blank.set_rest_baseline(feats_asym.c3_mu_beta, feats_asym.c4_mu_beta)
    assert clf_blank.predict(feats_blink).state == STATE_BLINK  # hold tick 1
    assert clf_blank.predict(feats_right).state == STATE_BLINK  # hold tick 2
    assert clf_blank.predict(feats_right).state == STATE_REST   # blank tick 1
    assert clf_blank.predict(feats_right).state == STATE_REST   # blank tick 2
    assert clf_blank.predict(feats_right).state == STATE_REST   # blank tick 3
    assert clf_blank.predict(feats_right).state == STATE_RIGHT  # blankout expired -> active MI allowed

    # Fresh blink during post-blink blankout still fires immediately.
    assert clf_blank.predict(feats_blink).state == STATE_BLINK
    assert clf_blank.predict(feats_right).state == STATE_BLINK
    assert clf_blank.predict(feats_right).state == STATE_REST   # inside blankout
    assert clf_blank.predict(feats_blink).state == STATE_BLINK  # fresh double-blink overrides blankout

    # 4) Chronological block CV avoids overlapping-window noise memorization; LDA confidence gate & atomic load_model.
    rng = np.random.default_rng(1234)
    white = rng.normal(0.0, 1.0, size=(254, 35))
    kernel = np.ones(15, dtype=np.float64) / np.sqrt(15.0)
    overlap_noise = np.column_stack([np.convolve(white[:, c], kernel, mode="valid") for c in range(35)])  # (240, 35)
    y_noise = (([STATE_REST] * 15) + ([STATE_FOCUS] * 15) + ([STATE_LEFT] * 15) + ([STATE_RIGHT] * 15)) * 4
    clf_cv = BCIClassifier(smoothing_window=1, lda_min_confidence=0.70)
    cv_acc = clf_cv.fit(overlap_noise, y_noise)
    in_sample_acc = float(clf_cv.pipeline.score(overlap_noise, y_noise))
    assert 0.0 <= cv_acc < 0.55
    assert cv_acc < in_sample_acc

    # Ambiguous near-boundary FOCUS sample (0.50 < max posterior < 0.70) gates argmax FOCUS down to STATE_REST.
    X_sep = np.vstack([rng.normal(-1.0, 1.2, size=(25, 35)), rng.normal(1.0, 1.2, size=(25, 35))])
    y_sep = ([STATE_REST] * 25) + ([STATE_FOCUS] * 25)
    clf_gate = BCIClassifier(smoothing_window=1, lda_min_confidence=0.70)
    clf_gate.fit(X_sep, y_sep)

    c_rest = X_sep[:25].mean(axis=0)
    c_focus = X_sep[25:].mean(axis=0)
    midpoint = 0.5 * (c_rest + c_focus)
    # Binary-search a point along midpoint -> c_focus where FOCUS posterior is ~0.60 (above 0.50, below 0.70).
    focus_col = list(clf_gate.pipeline.classes_).index(STATE_FOCUS)
    lo_a, hi_a = 0.0, 1.0
    for _ in range(25):
        mid_a = 0.5 * (lo_a + hi_a)
        cand_vec = midpoint + mid_a * (c_focus - midpoint)
        p_focus = float(clf_gate.pipeline.predict_proba(cand_vec.reshape(1, -1))[0, focus_col])
        if p_focus < 0.60:
            lo_a = mid_a
        else:
            hi_a = mid_a

    mid_feats = dsp.extract_features(asym_rest)
    mid_feats.feature_vector = midpoint + 0.5 * (lo_a + hi_a) * (c_focus - midpoint)
    mid_feats.emg_ratio = 0.0
    mid_feats.blink_peak_uv = 0.0
    res_mid = clf_gate.predict(mid_feats, safety_ok=True)
    assert 0.55 < res_mid.confidence < 0.70 and res_mid.state == STATE_REST

    # Atomic load_model: malformed threshold leaves prior classifier untouched.
    good_model = os.path.join(str(tmp_path), "good_lda.joblib")
    bad_model = os.path.join(str(tmp_path), "bad_lda.joblib")
    clf_gate.set_blink_threshold_uv(82.0)
    clf_gate.set_focus_threshold(1.75)
    clf_gate.save_model(good_model)
    joblib.dump({"pipeline": clf_gate.pipeline, "focus_threshold": float("nan")}, bad_model)

    clf_atomic = BCIClassifier(smoothing_window=1)
    prev_pipe = clf_atomic.pipeline
    with pytest.raises(ValueError):
        clf_atomic.load_model(bad_model)
    assert not clf_atomic.is_fitted and not clf_atomic.use_ml and clf_atomic.pipeline is prev_pipe

    # CLI --model and --demo-script without --headless-seconds checks + failed set_adapter snapshot consistency.
    with pytest.raises(SystemExit):
        run_main(["--demo-script"])

    eng_lda = build_engine(model_path=good_model)
    assert eng_lda.classifier.use_ml and eng_lda.classifier.blink_threshold_uv == 82.0
    assert eng_lda.dsp.blink_threshold_uv == 82.0
    eng_lda.clear_classifier_model()
    assert not eng_lda.classifier.use_ml

    class _FailStartAdapter(OutputAdapter):
        name = "FAIL"

        def start(self) -> None:
            raise OSError("port busy")

        def stop(self) -> None:
            pass

        def on_bci_update(self, state: str, safety_ok: bool, confidence: float, metrics: Dict[str, Any]) -> None:
            pass

        def emergency_stop(self) -> None:
            pass

        def get_status(self) -> Dict[str, Any]:
            return {}

    eng_lda.register_adapter("FAIL", _FailStartAdapter())
    eng_lda.set_adapter("FLAPPY")
    assert eng_lda.get_snapshot().adapter_name == "FLAPPY"
    with pytest.raises(OSError):
        eng_lda.set_adapter("FAIL")
    snap_fail = eng_lda.get_snapshot()
    assert snap_fail.adapter_name == "NONE" and "port busy" in snap_fail.transport_error
    eng_lda.stop()


def test_epoch_error_race_lsl_gen_race_and_microbot_closed_loop_cage(monkeypatch) -> None:
    # 1) Late serial failure from an outdated source epoch must not overwrite cleared last_error after source switch.
    acq = AcquisitionManager(sample_rate=250, source=SOURCE_SERIAL, serial_port="COM99")
    entered_serial = threading.Event()
    allow_fail = threading.Event()

    def _slow_failing_serial(*_a: Any, **_kw: Any) -> Any:
        entered_serial.set()
        allow_fail.wait(timeout=1.0)
        raise OSError("COM99 late failure")

    import core.acquisition as acq_mod

    class _SlowSerialMod:
        Serial = staticmethod(_slow_failing_serial)

    monkeypatch.setattr(acq_mod, "serial", _SlowSerialMod)
    acq.start()
    try:
        assert entered_serial.wait(timeout=1.0)
        acq.set_source(SOURCE_SIMULATOR)
        allow_fail.set()
        time.sleep(0.08)
        assert acq.source == SOURCE_SIMULATOR
        assert acq.last_error == ""
    finally:
        allow_fail.set()
        acq.stop()

    # 2) Concurrent LSL set_enabled(False) while _create_outlet() is running must discard the stale outlet.
    bridge = LSLBridge(sample_rate=250)
    bridge.available = True
    in_create = threading.Event()
    finish_create = threading.Event()

    def _slow_outlet() -> object:
        in_create.set()
        finish_create.wait(timeout=1.0)
        return object()

    monkeypatch.setattr(bridge, "_create_outlet", _slow_outlet)
    res_holder: List[bool] = []
    t_enable = threading.Thread(target=lambda: res_holder.append(bridge.set_enabled(True)))
    t_enable.start()
    assert in_create.wait(timeout=1.0)
    assert bridge.set_enabled(False) is False
    finish_create.set()
    t_enable.join(timeout=1.0)
    assert res_holder == [False]
    assert bridge.enabled is False and bridge._outlet is None

    # 3) Microbot: offline instance accepts on_bci_update; stopped (_stop set) blocks updates; BLINK stops & cage repels.
    micro = MicrobotAdapter(enable_camera=False)
    micro.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.9, metrics={})
    assert micro.get_status()["cmd_linear_mm_s"] == 120  # works offline without start()
    micro._stop.set()
    micro.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.9, metrics={})
    assert micro.get_status()["cmd_linear_mm_s"] == 0  # blocked during/after stop()
    micro._stop.clear()
    micro.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.9, metrics={})
    assert micro.get_status()["cmd_linear_mm_s"] == 120
    micro.on_bci_update(STATE_BLINK, safety_ok=True, confidence=0.9, metrics={})
    assert micro.get_status()["cmd_linear_mm_s"] == 0 and micro.get_status()["cmd_angular_mrad_s"] == 0

    class _DiagSer:
        in_waiting = 16

        def read(self, _n: int) -> bytes:
            self.in_waiting = 0
            return b"boot ok\r\nESPNOW_PEERS=3\r\n"

        def write(self, data: bytes) -> int:
            return len(data)

    micro._serial = _DiagSer()
    assert micro._write_packet(pack_espnow_command(1, 0, 0)) is True
    assert micro.get_status()["coordinator_msg"] == "ESPNOW_PEERS=3"
    micro._serial = None

    # Homography calibration maps 4 pixel corners to (-1,1), (1,1), (1,-1), (-1,-1) meters.
    micro.set_arena_homography([[0, 0], [640, 0], [640, 480], [0, 480]])
    now_mono = time.monotonic()
    x_c, y_c = micro.pose_to_meters(MicrobotPose(1, 320.0, 240.0, 0.0, now_mono))
    assert x_c == pytest.approx(0.0, abs=1e-6) and y_c == pytest.approx(0.0, abs=1e-6)

    # Bot 1 at +0.96 m right boundary facing +x (0 rad) under STATE_FOCUS cannot drive outward through the wall.
    micro._poses = {1: MicrobotPose(1, 627.2, 240.0, 0.0, now_mono)}
    micro.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.9, metrics={})
    cmds_wall = micro.compute_closed_loop_commands()
    assert cmds_wall[0][0] == 1 and cmds_wall[0][1] == 0

    # Two bots 0.20 m apart (< 0.40 m min_separation_m) facing each other experience repulsion blocking head-on crash.
    micro._poses = {
        1: MicrobotPose(1, 288.0, 240.0, 0.0, now_mono),        # x = -0.10 m, facing +x
        2: MicrobotPose(2, 352.0, 240.0, math.pi, now_mono),    # x = +0.10 m, facing -x
    }
    cmds_pair = dict((bid, (lin, ang)) for bid, lin, ang in micro.compute_closed_loop_commands())
    assert cmds_pair[1][0] < 120 and cmds_pair[2][0] < 120


def test_microbot_hd_frame_rotated_homography_failclosed_flush_recorder_and_flappy_conflict(
    monkeypatch, tmp_path
) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    # 1) 1280x720 frame auto-updates arena_width_px/arena_height_px so center marker (640, 360) maps to ~(0, 0) m.
    micro_hd = MicrobotAdapter(enable_camera=True)
    micro_hd._running = True
    hd_frame = micro_hd.tracker.generate_synthetic_arena(((1, 640, 360),), width=1280, height=720)
    poses_hd = micro_hd.process_frame(hd_frame)
    assert micro_hd.arena_width_px == 1280 and micro_hd.arena_height_px == 720
    assert 1 in poses_hd
    x_hd, y_hd = micro_hd.pose_to_meters(poses_hd[1])
    assert abs(x_hd) < 0.02 and abs(y_hd) < 0.02
    micro_hd.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.9, metrics={})
    assert micro_hd.compute_closed_loop_commands() == [(1, 120, 0)]

    # Single blurry/occluded frame missing bot 2 merges poses instead of wiping bot 2; wall-clock time.time() is rejected.
    frame_two_bots = micro_hd.tracker.generate_synthetic_arena(((1, 300, 360), (2, 980, 360)), width=1280, height=720)
    micro_hd.process_frame(frame_two_bots)
    assert set(micro_hd._poses.keys()) == {1, 2}
    micro_hd.process_frame(hd_frame)  # bot 2 missing in this single frame -> retained until pose_ttl!
    assert set(micro_hd._poses.keys()) == {1, 2}

    # Wall-clock time.time() timestamp (~1.7e9 >> time.monotonic()) yields negative age < -0.5 -> rejected cleanly.
    micro_hd._poses[9] = MicrobotPose(9, 640.0, 360.0, 0.0, time.time() + 1e6)
    cmds_neg_age = dict((bid, (lin, ang)) for bid, lin, ang in micro_hd.compute_closed_loop_commands())
    assert cmds_neg_age[9] == (0, 0)
    assert 9 in micro_hd._poses  # compute_closed_loop_commands() is pure (does not mutate _poses)

    # 2) Fail-closed when enable_camera=True and poses are empty or expired (never broadcast open-loop blind).
    micro_hd._poses = {}
    assert micro_hd.compute_closed_loop_commands() == [(micro_hd.bot_id, 0, 0)]
    now_mono = time.monotonic()
    micro_hd._poses = {1: MicrobotPose(1, 640.0, 360.0, 0.0, now_mono - 5.0)}
    assert micro_hd.compute_closed_loop_commands() == [(micro_hd.bot_id, 0, 0)]

    # 3) 90-deg clockwise rotated homography maps camera +x (0 rad) -> arena -y (-pi/2 rad).
    micro_rot = MicrobotAdapter(enable_camera=True)
    micro_rot.set_arena_homography(
        [[0, 0], [640, 0], [640, 480], [0, 480]],
        [[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]],
    )
    xr, yr, thr = micro_rot.pose_to_arena(MicrobotPose(1, 320.0, 240.0, 0.0, now_mono))
    assert xr == pytest.approx(0.0, abs=1e-6) and yr == pytest.approx(0.0, abs=1e-6)
    assert thr == pytest.approx(-0.5 * math.pi, abs=1e-3)
    # Near bottom arena wall (y = -0.95 m, camera x = 624 px, y = 240 px) facing camera +x (arena -y -> into wall!):
    micro_rot._poses = {1: MicrobotPose(1, 624.0, 240.0, 0.0, now_mono)}
    micro_rot.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.9, metrics={})
    cmd_rot = micro_rot.compute_closed_loop_commands()
    assert cmd_rot[0][0] == 1 and cmd_rot[0][1] == 0  # outward escape into -y wall blocked via rotated heading!

    # 4) Avoidance overrides user STATE_LEFT/STATE_RIGHT yaw; compute_closed_loop_commands() is pure,
    #    _tx_loop() (prune=True) emits 3 redundant stop frames before pruning, and STATE_REST prunes ghost bots.
    micro_av = MicrobotAdapter(enable_camera=True)
    micro_av._poses = {
        1: MicrobotPose(1, 620.0, 200.0, 0.25, now_mono),        # active, inside right-wall repulsion zone
        7: MicrobotPose(7, 320.0, 240.0, 0.0, now_mono - 5.0),   # stale/lost bot -> explicit (7, 0, 0)
    }
    micro_av.on_bci_update(STATE_LEFT, safety_ok=True, confidence=0.9, metrics={})
    cmds_left = dict((bid, (lin, ang)) for bid, lin, ang in micro_av.compute_closed_loop_commands())
    micro_av.on_bci_update(STATE_RIGHT, safety_ok=True, confidence=0.9, metrics={})
    cmds_right = dict((bid, (lin, ang)) for bid, lin, ang in micro_av.compute_closed_loop_commands())
    assert cmds_left[1][1] == cmds_right[1][1]  # user yaw (+/-1050) overridden identically during avoidance
    assert cmds_left[7] == (0, 0) and cmds_right[7] == (0, 0) and 7 in micro_av._poses

    # With prune=True (live TX loop), lost bot 7 gets 3 redundant (7, 0, 0) packets before pruning on tick 3.
    for tick_i in (1, 2, 3):
        tx_cmds = dict((bid, (lin, ang)) for bid, lin, ang in micro_av._compute_commands_unlocked(prune=True))
        assert tx_cmds[7] == (0, 0)
        if tick_i < 3:
            assert 7 in micro_av._poses
        else:
            assert 7 not in micro_av._poses

    # Ghost bots expire cleanly during STATE_REST when _compute_commands_unlocked(prune=True) runs.
    micro_av._poses[8] = MicrobotPose(8, 320.0, 240.0, 0.0, now_mono - 5.0)
    assert micro_av.get_status()["tracked_bots"] == 2
    micro_av.on_bci_update(STATE_REST, safety_ok=True, confidence=0.9, metrics={})
    assert micro_av._compute_commands_unlocked(prune=True) == [(micro_av.bot_id, 0, 0)]
    assert 8 not in micro_av._poses and micro_av.get_status()["tracked_bots"] == 1

    # 5) MicrobotAdapter.stop() calls ser.flush() strictly before ser.close().
    order_events: List[str] = []

    class _FlushTrackingSer:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.in_waiting = 0

        def write(self, data: bytes) -> int:
            order_events.append("write")
            return len(data)

        def flush(self) -> None:
            order_events.append("flush")

        def close(self) -> None:
            order_events.append("close")

    class _FlushSerMod:
        Serial = _FlushTrackingSer

    monkeypatch.setattr(microbot_mod, "serial", _FlushSerMod)
    micro_flush = MicrobotAdapter(enable_camera=False)
    micro_flush.start()
    micro_flush.stop()
    assert order_events[-3:] == ["write", "flush", "close"]

    # 6) BCIClassifier post-blink blankout blanks FOCUS, LEFT, and RIGHT to REST while passing fresh BLINK immediately.
    dsp = DSPProcessor(sample_rate=250)
    t = np.arange(250) / 250.0
    focus_sig = np.tile((2.0 * np.sin(2 * np.pi * 10.0 * t))[:, None], (1, 8))
    for ch_name in ("F3", "F4", "C3", "C4"):
        focus_sig[:, ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"].index(ch_name)] = 20.0 * np.sin(
            2 * np.pi * 21.0 * t
        )
    left_sig = np.tile((5.0 * np.sin(2 * np.pi * 10.0 * t))[:, None], (1, 8))
    left_sig[:, ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"].index("C3")] = 32.0 * np.sin(2 * np.pi * 12.0 * t)
    left_sig[:, ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"].index("C4")] = 2.0 * np.sin(2 * np.pi * 12.0 * t)
    right_sig = np.tile((5.0 * np.sin(2 * np.pi * 10.0 * t))[:, None], (1, 8))
    right_sig[:, ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"].index("C4")] = 32.0 * np.sin(2 * np.pi * 12.0 * t)
    right_sig[:, ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"].index("C3")] = 2.0 * np.sin(2 * np.pi * 12.0 * t)
    blink_sig = np.zeros((250, 8))
    blink_sig[-30:, 3] = 95.0
    blink_sig[-30:, 4] = 95.0

    f_focus = dsp.extract_features(focus_sig)
    f_left = dsp.extract_features(left_sig)
    f_right = dsp.extract_features(right_sig)
    f_blink = dsp.extract_features(blink_sig)

    assert POST_BLINK_BLANK_TICKS == 42
    clf_rapid = BCIClassifier(smoothing_window=1, blink_hold_ticks=4, post_blink_blank_ticks=42)
    assert clf_rapid.predict(f_blink).state == STATE_BLINK
    for _ in range(3):
        assert clf_rapid.predict(f_focus).state == STATE_BLINK  # remaining 3 hold ticks
    # Inside 42-tick blankout: FOCUS, LEFT, and RIGHT are all forced to STATE_REST.
    assert clf_rapid.predict(f_focus).state == STATE_REST
    assert clf_rapid.predict(f_left).state == STATE_REST
    assert clf_rapid.predict(f_right).state == STATE_REST
    # Rapid second Flappy climb blink (~0.36 s later, well inside 42-tick blankout) fires immediately!
    assert clf_rapid.predict(f_blink).state == STATE_BLINK

    # min_dwell = (15 // 2) + 1 = 8 prevents single-tick command spikes after _history clears.
    clf_dwell = BCIClassifier(smoothing_window=15, post_blink_blank_ticks=0)
    for _ in range(7):
        assert clf_dwell.predict(f_focus).state == STATE_REST
    assert clf_dwell.predict(f_focus).state == STATE_FOCUS  # 8th tick reaches min_dwell

    # FlappyAdapter: emergency_stop() -> stop() -> start() resets last_trigger_state to "-".
    flappy_cycle = FlappyAdapter(enable_udp=False, enable_keyboard=False)
    flappy_cycle.start()
    flappy_cycle.emergency_stop()
    assert flappy_cycle.last_trigger_state == "estop"
    flappy_cycle.stop()
    flappy_cycle.start()
    assert flappy_cycle.last_trigger_state == "-"
    flappy_cycle.stop()

    # 7) CSVRecorder.record_chunk() rejects wrong channel counts and detects OneDrive paths.
    rec_check = CSVRecorder(output_dir=os.path.join(str(tmp_path), "OneDrive", "sessions"), sample_rate=250)
    assert "onedrive" in rec_check.storage_warning.lower()
    ts5 = np.arange(5, dtype=np.uint64)
    pid5 = np.arange(5, dtype=np.uint16)
    with pytest.raises(ValueError):
        rec_check.record_chunk(ts5, pid5, np.zeros((5, 4)), np.zeros((5, 4)), STATE_REST, True)
    with pytest.raises(ValueError):
        rec_check.record_chunk(ts5, pid5, np.zeros((5, 8)), np.zeros((5, 6)), STATE_REST, True)
    with pytest.raises(ValueError):
        rec_check.record_chunk(ts5, pid5, np.zeros(8), np.zeros(8), STATE_REST, True)

    # 8) FlappyBCIGame survives UDP port conflict without crashing and falls back to keyboard mode.
    occupied = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    occupied.bind(("127.0.0.1", 0))
    busy_port = occupied.getsockname()[1]
    try:
        conflict_game = FlappyBCIGame(udp_host="127.0.0.1", udp_port=busy_port)
        assert conflict_game.run(max_frames=2) == 2
        assert "unavailable" in conflict_game.udp_error
        assert conflict_game.last_udp_label == "key-only"
    finally:
        occupied.close()


def test_dropout_recovery_hold_multiwindow_rest_cal_load_baseline_reset_and_lsl_fault_isolation(tmp_path) -> None:
    import joblib
    from core.protocol import EEGFrame, uv_to_counts

    # 1) Stream dropout (LOCK_STALE) marks contacts offline, stays LOCK_STALE while disconnected,
    #    clears stale buffers, and enforces full fresh window + safety_hold_sec upon reconnection.
    engine = CoreEngine(sample_rate=250, stale_timeout_sec=0.10, safety_hold_sec=0.40)
    _pump(engine, 1.4)
    assert engine.get_snapshot().safety_ok is True
    assert engine.get_snapshot().safety_report.overall_status == "GOOD"

    time.sleep(0.14)
    snap_stale1 = engine.process_once()
    snap_stale2 = engine.process_once()
    assert snap_stale1.lock_reason == LOCK_STALE and snap_stale2.lock_reason == LOCK_STALE
    assert not snap_stale1.safety_ok and not snap_stale1.safety_report.safety_ok
    assert snap_stale1.safety_report.overall_status == "WARN"
    assert engine.filtered_buffer.size == 0 and engine._clean_samples == 0

    # First 5-sample (20 ms) batch after reconnect must NOT snap to safety_ok=True on stale data.
    _pump(engine, 0.02)
    snap_first = engine.get_snapshot()
    assert not snap_first.safety_ok
    assert snap_first.lock_reason == "no data"

    # After 1.00 s (250 fresh samples), feature window fills and enters LOCK_RECOVERING hold countdown.
    _pump(engine, 0.98)
    snap_rec = engine.get_snapshot()
    assert not snap_rec.safety_ok
    assert snap_rec.lock_reason == LOCK_RECOVERING
    assert snap_rec.hold_remaining_s > 0.30

    # Completing the remaining 0.42 s hold unlocks normal operation.
    _pump(engine, 0.44)
    snap_resumed = engine.get_snapshot()
    assert snap_resumed.safety_ok is True and snap_resumed.active_state == STATE_REST

    # 2) Multi-window (3.0 s) rest calibration averages clean history & publishes calibrated lateralization_index.
    eng_cal = CoreEngine(sample_rate=250, safety_hold_sec=0.20)
    c3_i = ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"].index("C3")
    c4_i = ["O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1"].index("C4")
    n_tot = 750  # 3.0 s at 250 SPS
    t_arr = np.arange(n_tot, dtype=np.float64) / 250.0
    sig = np.tile((10.0 * np.sin(2.0 * np.pi * 10.0 * t_arr))[:, None], (1, 8))
    sig[:, c3_i] = 24.0 * np.sin(2.0 * np.pi * 11.0 * t_arr)
    sig[:, c4_i] = 10.0 * np.sin(2.0 * np.pi * 11.0 * t_arr)
    for start in range(0, n_tot, 5):
        batch_frames = [
            EEGFrame(
                packet_id=(start + k) & 0xFFFF,
                timestamp_us=(start + k) * 4000,
                raw_counts=uv_to_counts(sig[start + k]),
                channels_uv=sig[start + k].copy(),
            )
            for k in range(5)
        ]
        eng_cal.acquisition.buffer.append_batch(batch_frames)
        eng_cal.process_once()

    assert eng_cal.get_snapshot().lateralization_index > 0.35
    c3_base, c4_base = eng_cal.calibrate_rest_baseline()
    assert c3_base > c4_base * 4.0  # (24/10)^2 = 5.76 power ratio across averaged 3 s windows
    # Feed one more 5-sample asymmetric rest batch -> published lateralization_index zeros out!
    tail_t = np.arange(n_tot, n_tot + 5, dtype=np.float64) / 250.0
    tail_sig = np.tile((10.0 * np.sin(2.0 * np.pi * 10.0 * tail_t))[:, None], (1, 8))
    tail_sig[:, c3_i] = 24.0 * np.sin(2.0 * np.pi * 11.0 * tail_t)
    tail_sig[:, c4_i] = 10.0 * np.sin(2.0 * np.pi * 11.0 * tail_t)
    eng_cal.acquisition.buffer.append_batch(
        [
            EEGFrame(
                packet_id=(n_tot + k) & 0xFFFF,
                timestamp_us=(n_tot + k) * 4000,
                raw_counts=uv_to_counts(tail_sig[k]),
                channels_uv=tail_sig[k].copy(),
            )
            for k in range(5)
        ]
    )
    snap_cal = eng_cal.process_once()
    assert abs(snap_cal.lateralization_index) < 0.05

    # 3) load_model() clears any pre-existing session rest baseline if the model payload omits has_rest_baseline.
    rng = np.random.default_rng(2026)
    X_fit = np.vstack([rng.normal(-1.5, 0.6, size=(60, 35)), rng.normal(1.5, 0.6, size=(60, 35))])
    y_fit = ([STATE_REST] * 60) + ([STATE_FOCUS] * 60)
    clf_src = BCIClassifier(smoothing_window=1)
    assert clf_src.fit(X_fit, y_fit) >= 0.90

    no_base_dict = os.path.join(str(tmp_path), "no_base_dict.joblib")
    bare_pipe = os.path.join(str(tmp_path), "bare_pipe.joblib")
    joblib.dump({"pipeline": clf_src.pipeline}, no_base_dict)
    joblib.dump(clf_src.pipeline, bare_pipe)

    for p in (no_base_dict, bare_pipe):
        clf_dst = BCIClassifier(smoothing_window=1)
        clf_dst.set_rest_baseline(220.0, 75.0)
        assert clf_dst.has_rest_baseline is True
        clf_dst.load_model(p)
        assert clf_dst.has_rest_baseline is False
        assert clf_dst.rest_baseline == (1.0, 1.0)

    # 4) Runtime exception inside LSL outlet.push_chunk() auto-disables LSL without tripping LOCK_DSP_ERROR.
    class _BrokenOutlet:
        def push_chunk(self, _rows: Any) -> None:
            raise RuntimeError("lsl multicast send failed")

    engine.lsl.available = True
    engine.lsl.enabled = True
    engine.lsl._outlet = _BrokenOutlet()
    _pump(engine, 0.04)
    snap_lsl = engine.get_snapshot()
    assert snap_lsl.lock_reason != LOCK_DSP_ERROR
    assert snap_lsl.safety_ok is True
    assert engine.lsl.enabled is False and engine.lsl._outlet is None
    assert "LSL push failed" in engine.lsl.last_error
    assert "LSL push failed" in snap_lsl.transport_error
    engine.set_lsl_enabled(False)
    assert engine.lsl.last_error == "" and engine.get_snapshot().transport_error == ""
