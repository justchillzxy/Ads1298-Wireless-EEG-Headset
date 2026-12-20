"""Dashboard entry point.

    python main.py
    python main.py --source SERIAL --serial-port COM6 --baud 921600
    python main.py --source UDP --udp-host 0.0.0.0 --udp-port 8888 --adapter DRONE --drone-host 192.168.4.1 --drone-port 5761
    python main.py --adapter DRONE --drone-serial-port COM7 --drone-serial-baud 115200
    python main.py --adapter MICROBOT --camera-index 1 --microbot-port COM8 --microbot-baud 115200
    python main.py --headless-seconds 3.5 --adapter DRONE --demo-script
"""

import argparse
import math
import signal
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

from config import (
    DEFAULT_EEG_SERIAL_BAUD,
    DEFAULT_EEG_SERIAL_PORT,
    DEFAULT_EEG_UDP_HOST,
    DEFAULT_EEG_UDP_PORT,
    DEFAULT_SAMPLE_RATE_HZ,
    DRONE_MSP_SERIAL_BAUD,
    DRONE_MSP_SERIAL_PORT,
    DRONE_MSP_UDP_HOST,
    DRONE_MSP_UDP_PORT,
    MICROBOT_CAMERA_INDEX,
    MICROBOT_SERIAL_BAUD,
    MICROBOT_SERIAL_PORT,
    SUPPORTED_SAMPLE_RATES,
    UI_REFRESH_FPS,
)
from core.acquisition import SOURCE_SIMULATOR, SOURCES
from core.engine import CoreEngine


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from exc
    if val <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {val}")
    return val


def _non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {val}")
    return val


def _non_negative_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float: {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise argparse.ArgumentTypeError(f"must be finite and >= 0, got {raw!r}")
    return val


def _port_number(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid port integer: {raw!r}") from exc
    if not (1 <= val <= 65535):
        raise argparse.ArgumentTypeError(f"port must be in 1..65535, got {val}")
    return val


def _norm_port(port: Optional[str]) -> str:
    return "" if port is None else str(port).strip().upper()


def _extract_explicit_flags(argv: Optional[Sequence[str]]) -> Set[str]:
    tokens = sys.argv[1:] if argv is None else list(argv)
    flags: Set[str] = set()
    for tok in tokens:
        if tok.startswith("--"):
            flags.add(tok.split("=", 1)[0])
    return flags


def build_engine(
    sample_rate: int = DEFAULT_SAMPLE_RATE_HZ,
    source: str = SOURCE_SIMULATOR,
    adapter: str = "NONE",
    serial_port: str = DEFAULT_EEG_SERIAL_PORT,
    serial_baud: int = DEFAULT_EEG_SERIAL_BAUD,
    udp_host: str = DEFAULT_EEG_UDP_HOST,
    udp_port: int = DEFAULT_EEG_UDP_PORT,
    drone_host: str = DRONE_MSP_UDP_HOST,
    drone_port: int = DRONE_MSP_UDP_PORT,
    drone_serial_port: str = DRONE_MSP_SERIAL_PORT,
    drone_serial_baud: int = DRONE_MSP_SERIAL_BAUD,
    drone_transport: str = "UDP",
    camera_index: int = MICROBOT_CAMERA_INDEX,
    microbot_port: str = MICROBOT_SERIAL_PORT,
    microbot_baud: int = MICROBOT_SERIAL_BAUD,
    model_path: Optional[str] = None,
) -> CoreEngine:
    engine = CoreEngine(
        sample_rate=sample_rate,
        initial_source=source,
        udp_host=udp_host,
        udp_port=udp_port,
        serial_port=serial_port,
        serial_baud=serial_baud,
    )

    def _make_flappy():
        from adapters.flappy_adapter import FlappyAdapter

        return FlappyAdapter()

    def _make_drone():
        from adapters.drone_msp_adapter import DroneMSPAdapter

        return DroneMSPAdapter(
            transport=drone_transport,
            udp_host=drone_host,
            udp_port=drone_port,
            serial_port=drone_serial_port,
            serial_baud=drone_serial_baud,
            require_flight_engage=True,
        )

    def _make_microbot():
        from adapters.microbot_adapter import MicrobotAdapter

        return MicrobotAdapter(
            camera_index=camera_index,
            serial_port=microbot_port,
            serial_baud=microbot_baud,
        )

    engine.register_adapter_factory("FLAPPY", _make_flappy)
    engine.register_adapter_factory("DRONE", _make_drone)
    engine.register_adapter_factory("MICROBOT", _make_microbot)

    try:
        if model_path is not None:
            engine.load_classifier_model(model_path)
        if adapter.upper() != "NONE":
            engine.set_adapter(adapter)
    except Exception:
        engine.stop()
        raise
    return engine


def run_headless(engine: CoreEngine, duration_sec: float, demo_script: bool = False) -> int:
    simulated = engine.get_snapshot().source == SOURCE_SIMULATOR
    # Timed so 0.5 s safety window + 1.0 s recovery hold complete before 3.5 s.
    script = (
        [
            (1.02, engine.inject_blink),
            (1.25, lambda: engine.inject_fault(True)),
            (1.45, engine.clear_injections),
        ]
        if (simulated and demo_script)
        else []
    )
    states = set()
    try:
        engine.start()
        t0 = time.monotonic()
        while True:
            elapsed = time.monotonic() - t0
            if elapsed >= duration_sec:
                break
            while script and elapsed >= script[0][0]:
                script.pop(0)[1]()
            states.add(engine.get_snapshot().active_state)
            time.sleep(0.02)
        snap = engine.get_snapshot()
    finally:
        engine.stop()

    print(
        f"source={snap.source} adapter={snap.adapter_name} state={snap.active_state} "
        f"safety_ok={snap.safety_ok} lock={snap.lock_reason or '-'} sps={snap.live_sps:.1f} "
        f"pkts={snap.packets_received} lost={snap.packets_dropped} "
        f"dsp={snap.dsp_latency_ms:.2f}ms seen={','.join(sorted(states))}"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ADS1298 Rev 1.3 8-channel BCI bench console")
    parser.add_argument("--sample-rate", type=int, choices=SUPPORTED_SAMPLE_RATES, default=DEFAULT_SAMPLE_RATE_HZ)
    parser.add_argument("--source", type=str.upper, choices=SOURCES, default=SOURCE_SIMULATOR)
    parser.add_argument("--adapter", type=str.upper, choices=["NONE", "FLAPPY", "DRONE", "MICROBOT"], default="NONE")
    parser.add_argument("--serial-port", default=DEFAULT_EEG_SERIAL_PORT, help="EEG USB serial port (e.g. COM6)")
    parser.add_argument("--baud", type=_positive_int, default=DEFAULT_EEG_SERIAL_BAUD, help="EEG USB serial baud rate")
    parser.add_argument("--udp-host", default=DEFAULT_EEG_UDP_HOST, help="EEG UDP listen address")
    parser.add_argument("--udp-port", type=_port_number, default=DEFAULT_EEG_UDP_PORT, help="EEG UDP listen port")
    parser.add_argument(
        "--drone-transport",
        type=str.upper,
        choices=["AUTO", "UDP", "SERIAL"],
        default="AUTO",
        help="Drone MSP transport selection",
    )
    parser.add_argument("--drone-host", default=None, help="Drone MSP UDP host (default from config.py)")
    parser.add_argument("--drone-port", type=_port_number, default=None, help="Drone MSP UDP port (1..65535)")
    parser.add_argument("--drone-serial-port", default=None, help="Drone MSP USB serial port")
    parser.add_argument(
        "--drone-serial-baud",
        type=_positive_int,
        default=DRONE_MSP_SERIAL_BAUD,
        help="Drone MSP USB serial baud rate",
    )
    parser.add_argument(
        "--camera-index",
        type=_non_negative_int,
        default=MICROBOT_CAMERA_INDEX,
        help="Microbot webcam index (>= 0)",
    )
    parser.add_argument("--microbot-port", default=MICROBOT_SERIAL_PORT, help="Microbot ESP-NOW serial port")
    parser.add_argument(
        "--microbot-baud",
        type=_positive_int,
        default=MICROBOT_SERIAL_BAUD,
        help="Microbot ESP-NOW serial baud rate",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to trained scikit-learn LDA .joblib model",
    )
    parser.add_argument(
        "--headless-seconds",
        type=_non_negative_float,
        default=None,
        help="run without GUI for N seconds (>= 0)",
    )
    parser.add_argument(
        "--demo-script",
        action="store_true",
        default=False,
        help="run scripted blink/fault/recovery injection during headless simulator runs",
    )
    parser.add_argument(
        "--auto-close-ms",
        type=_non_negative_int,
        default=None,
        help="close GUI automatically after N ms (>= 0)",
    )
    return parser


def _resolve_drone_transport(
    args: argparse.Namespace, parser: Optional[argparse.ArgumentParser] = None
) -> str:
    mode = str(args.drone_transport).upper()
    if mode in ("UDP", "SERIAL"):
        return mode
    has_serial = args.drone_serial_port is not None
    has_udp = (args.drone_host is not None) or (args.drone_port is not None)
    if has_serial and has_udp:
        msg = (
            "conflicting drone flags under --drone-transport AUTO: specify "
            "--drone-transport UDP or --drone-transport SERIAL explicitly"
        )
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)
    return "SERIAL" if has_serial else "UDP"


def _validate_serial_ports(
    args: argparse.Namespace,
    drone_transport: str,
    drone_serial_port: str,
    parser: argparse.ArgumentParser,
    explicit_flags: Optional[Set[str]] = None,
) -> None:
    flags = explicit_flags or set()
    claimed: Dict[str, str] = {}
    candidates: List[Tuple[str, str]] = []

    eeg_serial_requested = (args.source == "SERIAL") or ("--serial-port" in flags)
    drone_serial_requested = drone_transport == "SERIAL"
    microbot_serial_requested = (
        args.adapter == "MICROBOT"
        or "--microbot-port" in flags
        or args.microbot_port.strip().upper() != MICROBOT_SERIAL_PORT.strip().upper()
    )

    if eeg_serial_requested:
        candidates.append(("EEG --serial-port", args.serial_port))
    if drone_serial_requested:
        candidates.append(("Drone --drone-serial-port", drone_serial_port))
    if microbot_serial_requested:
        candidates.append(("Microbot --microbot-port", args.microbot_port))

    for role, raw_port in candidates:
        norm = _norm_port(raw_port)
        if not norm:
            continue
        if norm in claimed:
            parser.error(f"serial port {raw_port!r} ({norm}) assigned to both {claimed[norm]} and {role}")
        claimed[norm] = role


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    explicit_flags = _extract_explicit_flags(argv)
    args = parser.parse_args(argv)

    if args.demo_script and args.headless_seconds is None:
        parser.error("--demo-script requires --headless-seconds.")
    if args.demo_script and args.source != SOURCE_SIMULATOR:
        parser.error("--demo-script is only supported with --source SIMULATOR.")

    drone_transport = _resolve_drone_transport(args, parser)
    drone_host = DRONE_MSP_UDP_HOST if args.drone_host is None else args.drone_host
    drone_port = DRONE_MSP_UDP_PORT if args.drone_port is None else args.drone_port
    drone_serial_port = DRONE_MSP_SERIAL_PORT if args.drone_serial_port is None else args.drone_serial_port
    _validate_serial_ports(args, drone_transport, drone_serial_port, parser, explicit_flags)

    if args.headless_seconds is not None:
        engine = build_engine(
            sample_rate=args.sample_rate,
            source=args.source,
            adapter=args.adapter,
            serial_port=args.serial_port,
            serial_baud=args.baud,
            udp_host=args.udp_host,
            udp_port=args.udp_port,
            drone_host=drone_host,
            drone_port=drone_port,
            drone_serial_port=drone_serial_port,
            drone_serial_baud=args.drone_serial_baud,
            drone_transport=drone_transport,
            camera_index=args.camera_index,
            microbot_port=args.microbot_port,
            microbot_baud=args.microbot_baud,
            model_path=args.model,
        )
        return run_headless(engine, args.headless_seconds, demo_script=args.demo_script)

    from PyQt5 import QtCore, QtGui, QtWidgets

    if QtWidgets.QApplication.instance() is None:
        if hasattr(QtCore.Qt, "AA_EnableHighDpiScaling"):
            QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
        if hasattr(QtCore.Qt, "AA_UseHighDpiPixmaps"):
            QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
        if hasattr(QtCore.Qt, "HighDpiScaleFactorRoundingPolicy") and hasattr(
            QtGui.QGuiApplication, "setHighDpiScaleFactorRoundingPolicy"
        ):
            QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
                QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
            )

    from ui.dashboard import BCIDashboardWindow
    from ui.theme import apply_bench_theme

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    engine: Optional[CoreEngine] = None
    window: Optional[BCIDashboardWindow] = None
    stop_requested = [False]

    def _on_sigint(*_sig_args: object) -> None:
        stop_requested[0] = True

    def _poll_sigint() -> None:
        if stop_requested[0]:
            stop_requested[0] = False
            if window is not None:
                window.close()
            else:
                app.quit()

    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint = signal.getsignal(signal.SIGINT) if is_main_thread else None
    if is_main_thread:
        signal.signal(signal.SIGINT, _on_sigint)

    keepalive = QtCore.QTimer()
    keepalive.timeout.connect(_poll_sigint)
    keepalive.start(200)

    try:
        apply_bench_theme(app)
        engine = build_engine(
            sample_rate=args.sample_rate,
            source=args.source,
            adapter=args.adapter,
            serial_port=args.serial_port,
            serial_baud=args.baud,
            udp_host=args.udp_host,
            udp_port=args.udp_port,
            drone_host=drone_host,
            drone_port=drone_port,
            drone_serial_port=drone_serial_port,
            drone_serial_baud=args.drone_serial_baud,
            drone_transport=drone_transport,
            camera_index=args.camera_index,
            microbot_port=args.microbot_port,
            microbot_baud=args.microbot_baud,
            model_path=args.model,
        )
        window = BCIDashboardWindow(engine, refresh_fps=UI_REFRESH_FPS)
        engine.start()
        window.show()
        if args.auto_close_ms is not None:
            QtCore.QTimer.singleShot(args.auto_close_ms, window.close)
        return int(app.exec_())
    finally:
        keepalive.stop()
        if window is not None and not getattr(window, "_closed", False):
            window.close()
        if is_main_thread and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        if engine is not None:
            engine.stop()


if __name__ == "__main__":
    sys.exit(main())
