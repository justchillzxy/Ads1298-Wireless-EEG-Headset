"""Betaflight drone output over MSP v1 MSP_SET_RAW_RC.

A dedicated thread sends RC frames at 50 Hz no matter how often the engine
updates. Targets are slew-limited, every channel is clamped to 1000-2000 us,
pre-arm/stop/E-stop hold 1000 us disarm throttle until flight is explicitly
engaged, and active flight drops immediately to neutral hover when safety_ok
is False or the watchdog trips.
"""

import math
import socket
import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import serial
except ImportError:  # pragma: no cover
    serial = None  # type: ignore

from adapters.base import OutputAdapter
from config import (
    DRONE_DISARM_RC,
    DRONE_HOVER_THROTTLE_US,
    DRONE_HOVER_TRIM_MAX_US,
    DRONE_HOVER_TRIM_MIN_US,
    DRONE_HOVER_TRIM_US,
    DRONE_LOOP_HZ,
    DRONE_MAX_SLEW_US_PER_SEC,
    DRONE_MSP_SERIAL_BAUD,
    DRONE_MSP_SERIAL_PORT,
    DRONE_MSP_UDP_HOST,
    DRONE_MSP_UDP_PORT,
    DRONE_NEUTRAL_HOVER_RC,
    DRONE_RC_MAX_US,
    DRONE_RC_MIN_US,
    DRONE_STATE_TARGETS_RC,
    DRONE_WATCHDOG_TIMEOUT_SEC,
    STATE_NEUTRAL_HOVER,
)
from core import timing

MSP_HEADER = b"$M<"
MSP_SET_RAW_RC = 200
MSP_RC_CHANNEL_COUNT = 8
MSP_PAYLOAD_BYTES = MSP_RC_CHANNEL_COUNT * 2
MSP_FRAME_SIZE = len(MSP_HEADER) + 2 + MSP_PAYLOAD_BYTES + 1  # 22
_RC_STRUCT = struct.Struct("<8H")

PacketCallback = Callable[[bytes, Tuple[int, ...], float], None]


def clamp_rc_values(channels_us: Sequence[float]) -> Tuple[int, ...]:
    if len(channels_us) != MSP_RC_CHANNEL_COUNT:
        raise ValueError(f"expected {MSP_RC_CHANNEL_COUNT} RC channels, got {len(channels_us)}")
    out: List[int] = []
    for v in channels_us:
        if isinstance(v, (bool, np.bool_)):
            raise ValueError("RC channel value must not be a boolean")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"RC channel value must be finite, got {v!r}")
        out.append(int(min(DRONE_RC_MAX_US, max(DRONE_RC_MIN_US, round(fv)))))
    return tuple(out)


def _msp_checksum(size: int, cmd: int, payload: bytes) -> int:
    chk = size ^ cmd
    for b in payload:
        chk ^= b
    return chk & 0xFF


def pack_msp_set_raw_rc(channels_us: Sequence[float]) -> bytes:
    payload = _RC_STRUCT.pack(*clamp_rc_values(channels_us))
    return (
        MSP_HEADER
        + bytes((MSP_PAYLOAD_BYTES, MSP_SET_RAW_RC))
        + payload
        + bytes((_msp_checksum(MSP_PAYLOAD_BYTES, MSP_SET_RAW_RC, payload),))
    )


def unpack_msp_set_raw_rc(packet: bytes) -> Tuple[int, ...]:
    if len(packet) != MSP_FRAME_SIZE:
        raise ValueError(f"MSP frame is {len(packet)} bytes, expected {MSP_FRAME_SIZE}")
    if packet[:3] != MSP_HEADER:
        raise ValueError("bad MSP header")
    size, cmd, payload = packet[3], packet[4], packet[5:21]
    if size != MSP_PAYLOAD_BYTES or cmd != MSP_SET_RAW_RC:
        raise ValueError(f"unexpected MSP size={size} cmd={cmd}")
    if _msp_checksum(size, cmd, payload) != packet[21]:
        raise ValueError("MSP checksum mismatch")
    return _RC_STRUCT.unpack(payload)


class DroneMSPAdapter(OutputAdapter):
    name = "DRONE"

    def __init__(
        self,
        transport: str = "UDP",
        udp_host: str = DRONE_MSP_UDP_HOST,
        udp_port: int = DRONE_MSP_UDP_PORT,
        serial_port: str = DRONE_MSP_SERIAL_PORT,
        serial_baud: int = DRONE_MSP_SERIAL_BAUD,
        loop_hz: float = DRONE_LOOP_HZ,
        max_slew_us_per_sec: float = DRONE_MAX_SLEW_US_PER_SEC,
        watchdog_timeout_sec: float = DRONE_WATCHDOG_TIMEOUT_SEC,
        hover_trim_us: int = DRONE_HOVER_TRIM_US,
        require_flight_engage: bool = False,
        on_packet_sent: Optional[PacketCallback] = None,
    ) -> None:
        self.transport = transport.upper()
        if self.transport not in ("UDP", "SERIAL"):
            raise ValueError(f"unsupported transport {transport!r}; expected 'UDP' or 'SERIAL'")
        if isinstance(udp_port, (bool, np.bool_)) or not isinstance(udp_port, int) or not (1 <= udp_port <= 65535):
            raise ValueError(f"udp_port must be an integer in 1..65535, got {udp_port!r}")
        if isinstance(serial_baud, (bool, np.bool_)) or not isinstance(serial_baud, int) or serial_baud <= 0:
            raise ValueError(f"serial_baud must be a positive integer, got {serial_baud!r}")
        if isinstance(hover_trim_us, (bool, np.bool_)):
            raise ValueError("hover_trim_us must not be a boolean")
        self.udp_host = udp_host
        self.udp_port = int(udp_port)
        self.serial_port = serial_port
        self.serial_baud = int(serial_baud)
        self.loop_hz = max(10.0, float(loop_hz))
        self.max_slew_us_per_sec = max(10.0, float(max_slew_us_per_sec))
        self.watchdog_timeout_sec = max(0.05, float(watchdog_timeout_sec))
        self.hover_trim_us = max(DRONE_HOVER_TRIM_MIN_US, min(DRONE_HOVER_TRIM_MAX_US, int(hover_trim_us)))
        self.require_flight_engage = bool(require_flight_engage)
        self.on_packet_sent = on_packet_sent

        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._disarm = np.array(DRONE_DISARM_RC, dtype=np.float64)
        self._neutral = self._build_neutral_rc()

        self._flight_enabled = not self.require_flight_engage
        self._prearm_idle = True
        self._current = self._disarm.copy()
        self._target = self._disarm.copy()

        self._safety_locked = True
        self._estop_latched = False
        self._watchdog_tripped = False
        self._custom_mode = False
        self._timing_acquired = False
        self._last_update = time.monotonic()
        self._state = STATE_NEUTRAL_HOVER
        self._frames_sent = 0
        self._last_error = ""

        self._stop = threading.Event()
        self._wake = threading.Event()
        self._tx_wake = self._wake
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None
        self._serial: Optional[Any] = None

    def _build_neutral_rc(self) -> np.ndarray:
        rc = np.array(DRONE_NEUTRAL_HOVER_RC, dtype=np.float64)
        rc[2] = float(min(DRONE_RC_MAX_US, max(DRONE_RC_MIN_US, DRONE_HOVER_THROTTLE_US + self.hover_trim_us)))
        return rc

    def _state_target_rc(self, state: str) -> np.ndarray:
        base = np.array(DRONE_STATE_TARGETS_RC.get(state, DRONE_NEUTRAL_HOVER_RC), dtype=np.float64)
        if self.hover_trim_us != 0:
            base[2] += float(self.hover_trim_us)
        return np.clip(base, DRONE_RC_MIN_US, DRONE_RC_MAX_US)

    def set_flight_enabled(self, enabled: bool) -> bool:
        with self._lock:
            if not bool(enabled):
                self._flight_enabled = False
                self._prearm_idle = True
                self._safety_locked = True
                self._custom_mode = False
                self._state = STATE_NEUTRAL_HOVER
                self._target[:] = self._disarm
                self._current[:] = self._disarm
                wake = True
                result = False
            elif self._estop_latched:
                wake = False
                result = False
            else:
                self._flight_enabled = True
                self._last_update = time.monotonic()
                wake = True
                result = True
        if wake:
            self._wake.set()
        return result

    set_flight_engaged = set_flight_enabled

    def set_hover_trim_us(self, trim_us: int) -> int:
        if isinstance(trim_us, (bool, np.bool_)):
            raise ValueError("trim_us must not be a boolean")
        clamped = max(DRONE_HOVER_TRIM_MIN_US, min(DRONE_HOVER_TRIM_MAX_US, int(trim_us)))
        with self._lock:
            delta = clamped - self.hover_trim_us
            self.hover_trim_us = clamped
            self._neutral = self._build_neutral_rc()
            if not self._estop_latched and not self._prearm_idle:
                if self._safety_locked or self._watchdog_tripped:
                    self._target[:] = self._neutral
                    # Keep roll/pitch/yaw/AUX locked at neutral immediately; slew throttle smoothly in step_once().
                    self._current[:2] = self._neutral[:2]
                    self._current[3:] = self._neutral[3:]
                elif self._custom_mode:
                    self._target[2] = float(
                        min(DRONE_RC_MAX_US, max(DRONE_RC_MIN_US, self._target[2] + delta))
                    )
                else:
                    self._target[:] = self._state_target_rc(self._state)
            return self.hover_trim_us

    def _lock_neutral(self) -> None:
        # Caller holds self._lock.
        was_locked = self._safety_locked or self._watchdog_tripped
        self._safety_locked = True
        self._custom_mode = False
        self._state = STATE_NEUTRAL_HOVER
        if self._estop_latched or self._prearm_idle:
            self._target[:] = self._disarm
            self._current[:] = self._disarm
            return
        self._target[:] = self._neutral
        if not was_locked:
            # First fault transition snaps to neutral hover immediately (no ramp delay).
            self._current[:] = self._neutral
        else:
            # Already in safety/watchdog hold: keep roll/pitch/yaw/AUX locked, let step_once() slew throttle trim.
            self._current[:2] = self._neutral[:2]
            self._current[3:] = self._neutral[3:]

    def set_custom_target_rc(
        self, target_us: Sequence[float], safety_ok: bool = True, now_mono: Optional[float] = None
    ) -> None:
        """Set an explicit 8-channel target. Booleans and non-finite values are rejected outright."""
        raw_arr = np.asarray(target_us)
        if raw_arr.ndim != 1 or raw_arr.shape != (MSP_RC_CHANNEL_COUNT,):
            raise ValueError(f"expected 8 RC values, got shape {raw_arr.shape}")
        clamped = clamp_rc_values(list(target_us))
        if isinstance(now_mono, (bool, np.bool_)):
            raise ValueError("now_mono must not be a boolean")
        ts = time.monotonic() if now_mono is None else float(now_mono)
        if not math.isfinite(ts):
            raise ValueError(f"now_mono must be finite, got {now_mono!r}")
        with self._lock:
            if self._estop_latched:
                return
            self._last_update = ts
            if not safety_ok:
                self._lock_neutral()
                return
            if not self._flight_enabled:
                self._prearm_idle = True
                self._lock_neutral()
                return
            self._prearm_idle = False
            self._safety_locked = False
            self._watchdog_tripped = False
            self._custom_mode = True
            self._target[:] = np.asarray(clamped, dtype=np.float64)

    def on_bci_update(self, state: str, safety_ok: bool, confidence: float, metrics: Dict[str, Any]) -> None:
        norm = state.upper() if isinstance(state, str) else STATE_NEUTRAL_HOVER
        if norm not in DRONE_STATE_TARGETS_RC:
            norm = STATE_NEUTRAL_HOVER
        with self._lock:
            if self._estop_latched or not self._flight_enabled:
                self._prearm_idle = True
                self._safety_locked = True
                self._custom_mode = False
                if not self._estop_latched:
                    self._last_update = time.monotonic()
                    self._watchdog_tripped = False
                    self._state = norm
                self._target[:] = self._disarm
                self._current[:] = self._disarm
                return
            self._last_update = time.monotonic()
            if not safety_ok:
                self._lock_neutral()
                self._watchdog_tripped = False
                return
            self._watchdog_tripped = False
            self._prearm_idle = False
            self._safety_locked = False
            self._custom_mode = False
            self._state = norm
            self._target[:] = self._state_target_rc(norm)

    def emergency_stop(self) -> None:
        with self._lock:
            self._estop_latched = True
            self._flight_enabled = False
            self._prearm_idle = True
            self._safety_locked = True
            self._custom_mode = False
            self._state = STATE_NEUTRAL_HOVER
            self._target[:] = self._disarm
            self._current[:] = self._disarm
        self._wake.set()
        self._send(pack_msp_set_raw_rc(DRONE_DISARM_RC))

    def clear_emergency_stop(self) -> None:
        with self._lock:
            self._estop_latched = False
            self._flight_enabled = not self.require_flight_engage
            self._prearm_idle = True
            self._safety_locked = True
            self._watchdog_tripped = False
            self._custom_mode = False
            self._last_update = time.monotonic()
            self._state = STATE_NEUTRAL_HOVER
            self._target[:] = self._disarm
            self._current[:] = self._disarm
        self._wake.set()

    def step_once(self, dt_sec: float, now_mono: Optional[float] = None) -> Tuple[bytes, Tuple[int, ...]]:
        """Advance the RC output by dt_sec and build the frame to send."""
        dt = float(dt_sec)
        if not math.isfinite(dt):
            dt = 0.0
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            if self._estop_latched or self._prearm_idle:
                self._current[:] = self._disarm
                self._target[:] = self._disarm
            elif not math.isfinite(now):
                self._watchdog_tripped = True
                self._custom_mode = False
                self._state = STATE_NEUTRAL_HOVER
                self._target[:] = self._neutral
                self._current[:] = self._neutral
            elif self._safety_locked:
                self._target[:] = self._neutral
                self._current[:2] = self._neutral[:2]
                self._current[3:] = self._neutral[3:]
                step = self.max_slew_us_per_sec * max(0.0, dt)
                self._current[2] += float(np.clip(self._neutral[2] - self._current[2], -step, step))
            elif now - self._last_update > self.watchdog_timeout_sec:
                if not self._watchdog_tripped:
                    self._watchdog_tripped = True
                    self._custom_mode = False
                    self._state = STATE_NEUTRAL_HOVER
                    self._target[:] = self._neutral
                    self._current[:] = self._neutral
                else:
                    self._target[:] = self._neutral
                    self._current[:2] = self._neutral[:2]
                    self._current[3:] = self._neutral[3:]
                    step = self.max_slew_us_per_sec * max(0.0, dt)
                    self._current[2] += float(np.clip(self._neutral[2] - self._current[2], -step, step))
            else:
                step = self.max_slew_us_per_sec * max(0.0, dt)
                self._current += np.clip(self._target - self._current, -step, step)

            rc = clamp_rc_values(self._current)
        packet = pack_msp_set_raw_rc(rc)
        if self.on_packet_sent is not None:
            self.on_packet_sent(packet, rc, now)
        return packet, rc

    def _close_handles_unlocked(self) -> Tuple[Optional[socket.socket], Optional[Any]]:
        sock, ser = self._sock, self._serial
        self._sock = None
        self._serial = None
        return sock, ser

    @staticmethod
    def _safe_close(handles: Sequence[Optional[Any]]) -> None:
        for handle in handles:
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        # Clean up any stale handles if a previous thread exited without stop().
        with self._lock:
            stale = self._close_handles_unlocked()
        self._safe_close(stale)

        sock: Optional[socket.socket] = None
        ser: Optional[Any] = None
        err = ""

        if self.transport == "UDP":
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setblocking(False)
            except Exception as exc:
                err = f"MSP UDP: {exc}"
        elif self.transport == "SERIAL":
            try:
                if serial is None:
                    raise RuntimeError("pyserial is not installed")
                ser = serial.Serial(self.serial_port, self.serial_baud, timeout=0.01, write_timeout=0.01)
            except Exception as exc:
                err = f"MSP serial: {exc}"

        with self._lock:
            self._sock = sock
            self._serial = ser
            self._last_error = err
            self._estop_latched = False
            self._flight_enabled = not self.require_flight_engage
            self._prearm_idle = True
            self._safety_locked = True
            self._watchdog_tripped = False
            self._custom_mode = False
            self._last_update = time.monotonic()
            self._state = STATE_NEUTRAL_HOVER
            self._target[:] = self._disarm
            self._current[:] = self._disarm
            need_timing = not self._timing_acquired
            self._timing_acquired = True

        if need_timing:
            timing.acquire()
        self._stop.clear()
        self._wake.clear()
        try:
            self._thread = threading.Thread(target=self._run, name="BCI-DroneMSP", daemon=True)
            self._thread.start()
        except Exception:
            self._stop.set()
            self._thread = None
            with self._lock:
                handles = self._close_handles_unlocked()
                release_timing = self._timing_acquired
                self._timing_acquired = False
            self._safe_close(handles)
            if release_timing:
                timing.release()
            raise

    def stop(self) -> None:
        thread = self._thread
        with self._lock:
            self._flight_enabled = False
            self._prearm_idle = True
            self._safety_locked = True
            self._custom_mode = False
            self._state = STATE_NEUTRAL_HOVER
            self._target[:] = self._disarm
            self._current[:] = self._disarm

        self._stop.set()
        self._wake.set()
        if thread is not None:
            thread.join(timeout=2.0)
            if thread.is_alive():
                with self._lock:
                    self._last_error = "DroneMSP sender thread did not stop cleanly"
                return
        self._thread = None

        self._send(pack_msp_set_raw_rc(DRONE_DISARM_RC))
        with self._io_lock:
            with self._lock:
                sock, ser = self._close_handles_unlocked()
                release_timing = self._timing_acquired
                self._timing_acquired = False
            if ser is not None:
                try:
                    ser.flush()
                except Exception:
                    pass
            self._safe_close((sock, ser))
        if release_timing:
            timing.release()

    def _send(self, packet: bytes) -> bool:
        with self._io_lock:
            with self._lock:
                sock = self._sock
                ser = self._serial
            if sock is None and ser is None:
                return False
            try:
                if sock is not None:
                    sock.sendto(packet, (self.udp_host, self.udp_port))
                elif ser is not None:
                    waiting = int(getattr(ser, "in_waiting", 0) or 0)
                    if waiting > 0:
                        ser.read(waiting)
                    ser.write(packet)
                with self._lock:
                    self._frames_sent += 1
                return True
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                return False

    def _run(self) -> None:
        period = 1.0 / self.loop_hz
        last = time.monotonic()
        deadline = last + period
        while not self._stop.is_set():
            now = time.monotonic()
            dt = min(0.1, max(0.0, now - last))
            last = now
            try:
                packet, _ = self.step_once(dt, now)
            except Exception as exc:
                with self._lock:
                    self._last_error = f"step: {exc}"
                    self._lock_neutral()
                    fallback = clamp_rc_values(self._current)
                packet = pack_msp_set_raw_rc(fallback)
            self._send(packet)

            delay = deadline - time.monotonic()
            if delay > 0:
                woken = self._wake.wait(delay)
                if woken:
                    self._wake.clear()
                    if self._stop.is_set():
                        break
                    deadline = time.monotonic() + period
                else:
                    deadline += period
            else:
                self._wake.clear()
                deadline = time.monotonic() + period

    def get_current_rc(self) -> List[int]:
        with self._lock:
            return list(clamp_rc_values(self._current))

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            rc = list(clamp_rc_values(self._current))
            return {
                "state": self._state,
                "rc_us": rc,
                "roll_us": rc[0],
                "pitch_us": rc[1],
                "throttle_us": rc[2],
                "yaw_us": rc[3],
                "flight_enabled": self._flight_enabled,
                "prearm_idle": self._prearm_idle,
                "safety_locked": self._safety_locked,
                "estop_latched": self._estop_latched,
                "watchdog_tripped": self._watchdog_tripped,
                "connected": (self._sock is not None) or (self._serial is not None),
                "transport": self.transport,
                "hover_trim_us": self.hover_trim_us,
                "frames_sent": self._frames_sent,
                "last_error": self._last_error,
            }
