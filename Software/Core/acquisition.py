"""Thread 1: EEG acquisition from the simulator, Wi-Fi UDP or USB serial into a ring buffer."""

import socket
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import serial
except ImportError:  # pragma: no cover
    serial = None  # type: ignore

from config import (
    ADS1298_MAX_COUNT,
    CHANNEL_NAMES,
    DEFAULT_EEG_SERIAL_BAUD,
    DEFAULT_EEG_SERIAL_PORT,
    DEFAULT_EEG_UDP_HOST,
    DEFAULT_EEG_UDP_PORT,
    DEFAULT_SAMPLE_RATE_HZ,
    DEFAULT_UDP_BATCH_SAMPLES,
    FRONTAL_CHANNELS,
    MOTOR_LEFT,
    MOTOR_RIGHT,
    NUM_CHANNELS,
    POSTERIOR_CHANNELS,
    RING_BUFFER_SECONDS,
    resolve_channel_indices,
)
from core.protocol import (
    EEGFrame,
    PacketDropTracker,
    StreamFrameParser,
    UDPBatchParser,
    pack_batch,
    uv_to_counts,
)

SOURCE_SIMULATOR = "SIMULATOR"
SOURCE_UDP = "UDP"
SOURCE_SERIAL = "SERIAL"
SOURCES = (SOURCE_SIMULATOR, SOURCE_UDP, SOURCE_SERIAL)

_Window = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class CircularEEGBuffer:
    """Fixed-size ring buffer of samples protected by a single lock."""

    def __init__(self, capacity_samples: int, num_channels: int = NUM_CHANNELS) -> None:
        if isinstance(capacity_samples, bool) or int(capacity_samples) <= 0:
            raise ValueError("capacity_samples must be > 0")
        if isinstance(num_channels, bool) or int(num_channels) <= 0:
            raise ValueError("num_channels must be > 0")
        self.capacity = int(capacity_samples)
        self.num_channels = int(num_channels)
        self._lock = threading.Lock()
        self._uv = np.zeros((self.capacity, self.num_channels), dtype=np.float64)
        self._counts = np.zeros((self.capacity, self.num_channels), dtype=np.int32)
        self._ts = np.zeros(self.capacity, dtype=np.uint64)
        self._pid = np.zeros(self.capacity, dtype=np.uint16)
        self._write = 0
        self._total = 0

    @property
    def total_written(self) -> int:
        with self._lock:
            return self._total

    @property
    def size(self) -> int:
        with self._lock:
            return min(self._total, self.capacity)

    def clear(self) -> None:
        with self._lock:
            self._write = 0
            self._total = 0

    def append_frame(self, frame: EEGFrame) -> None:
        self.append_batch((frame,))

    def append_batch(self, frames: Sequence[EEGFrame]) -> None:
        if not frames:
            return
        self.append_arrays(
            np.vstack([f.channels_uv for f in frames]),
            np.vstack([f.raw_counts for f in frames]),
            np.fromiter((f.timestamp_us for f in frames), dtype=np.uint64, count=len(frames)),
            np.fromiter((f.packet_id for f in frames), dtype=np.uint16, count=len(frames)),
        )

    def append_arrays(
        self,
        uv: np.ndarray,
        counts: Optional[np.ndarray] = None,
        ts: Optional[np.ndarray] = None,
        pid: Optional[np.ndarray] = None,
    ) -> None:
        raw_uv = np.asarray(uv)
        if raw_uv.dtype == np.bool_:
            raise ValueError("uv array must be numeric, not bool")
        if raw_uv.size == 0:
            return
        if raw_uv.ndim == 2 and raw_uv.shape[1] != self.num_channels:
            raise ValueError(f"expected {self.num_channels} channels, got {raw_uv.shape[1]}")
        uv = raw_uv.astype(np.float64, copy=False).reshape(-1, self.num_channels)
        n = uv.shape[0]

        if counts is None:
            counts_arr = np.zeros((n, self.num_channels), np.int32)
        else:
            raw_counts = np.asarray(counts)
            if raw_counts.dtype == np.bool_ or raw_counts.size != n * self.num_channels:
                raise ValueError(f"counts incompatible with shape {(n, self.num_channels)}")
            counts_arr = raw_counts.astype(np.int32, copy=False).reshape(n, self.num_channels)

        if ts is None:
            ts_arr = np.zeros(n, np.uint64)
        else:
            raw_ts = np.asarray(ts)
            if raw_ts.dtype == np.bool_ or raw_ts.size != n:
                raise ValueError(f"ts incompatible with length {n}")
            ts_arr = raw_ts.astype(np.uint64, copy=False).reshape(n)

        if pid is None:
            pid_arr = np.zeros(n, np.uint16)
        else:
            raw_pid = np.asarray(pid)
            if raw_pid.dtype == np.bool_ or raw_pid.size != n:
                raise ValueError(f"pid incompatible with length {n}")
            pid_arr = raw_pid.astype(np.uint16, copy=False).reshape(n)

        with self._lock:
            if n >= self.capacity:
                self._uv[:] = uv[-self.capacity :]
                self._counts[:] = counts_arr[-self.capacity :]
                self._ts[:] = ts_arr[-self.capacity :]
                self._pid[:] = pid_arr[-self.capacity :]
                self._write = 0
            else:
                end = self._write + n
                if end <= self.capacity:
                    self._uv[self._write : end] = uv
                    self._counts[self._write : end] = counts_arr
                    self._ts[self._write : end] = ts_arr
                    self._pid[self._write : end] = pid_arr
                else:
                    first = self.capacity - self._write
                    self._uv[self._write :] = uv[:first]
                    self._uv[: end - self.capacity] = uv[first:]
                    self._counts[self._write :] = counts_arr[:first]
                    self._counts[: end - self.capacity] = counts_arr[first:]
                    self._ts[self._write :] = ts_arr[:first]
                    self._ts[: end - self.capacity] = ts_arr[first:]
                    self._pid[self._write :] = pid_arr[:first]
                    self._pid[: end - self.capacity] = pid_arr[first:]
                self._write = end % self.capacity
            self._total += n

    def repair_tail(self, repaired_uv: np.ndarray) -> None:
        """Overwrite only the trailing k samples with clean re-filtered values, preserving earlier history."""
        rep = np.asarray(repaired_uv, dtype=np.float64).reshape(-1, self.num_channels)
        with self._lock:
            sz = min(self._total, self.capacity)
            if sz == 0:
                return
            k = min(rep.shape[0], sz)
            if k == 0:
                return
            tail = rep[-k:]
            start_k = (self._write - k) % self.capacity
            if start_k < self._write:
                self._uv[start_k : self._write] = tail
            else:
                first = self.capacity - start_k
                self._uv[start_k:] = tail[:first]
                self._uv[: self._write] = tail[first:]

    def _last(self, n: int) -> _Window:
        count = min(max(0, int(n)), self._total, self.capacity)
        if count == 0:
            return (
                np.empty((0, self.num_channels), dtype=np.float64),
                np.empty((0, self.num_channels), dtype=np.int32),
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=np.uint16),
            )
        start = (self._write - count) % self.capacity
        if start < self._write:
            return (
                self._uv[start : self._write].copy(),
                self._counts[start : self._write].copy(),
                self._ts[start : self._write].copy(),
                self._pid[start : self._write].copy(),
            )
        return (
            np.concatenate((self._uv[start:], self._uv[: self._write]), axis=0),
            np.concatenate((self._counts[start:], self._counts[: self._write]), axis=0),
            np.concatenate((self._ts[start:], self._ts[: self._write])),
            np.concatenate((self._pid[start:], self._pid[: self._write])),
        )

    def get_latest(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray, int]:
        with self._lock:
            uv, counts, _, _ = self._last(n_samples)
            return uv, counts, self._total

    def read_new_since(self, last_total: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        with self._lock:
            if last_total > self._total:
                last_total = 0
            uv, counts, ts, pid = self._last(self._total - int(last_total))
            return uv, counts, ts, pid, self._total


class SyntheticEEGSimulator:
    """Synthetic 8-channel EEG mapped dynamically to CHANNEL_NAMES (Rev 1.3 PCB order).

    Includes realistic 8-25 mV per-electrode Ag/AgCl DC offsets and packs/unpacks
    every sample through the 41-byte wire protocol.
    """

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE_HZ,
        seed: int = 42,
        channel_names: Sequence[str] = CHANNEL_NAMES,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.channel_names = list(channel_names)
        self._frontal_idx = np.array(resolve_channel_indices(FRONTAL_CHANNELS, self.channel_names), dtype=np.intp)
        self._c3_idx = self.channel_names.index(MOTOR_LEFT)
        self._c4_idx = self.channel_names.index(MOTOR_RIGHT)
        self._motor_idx = np.array([self._c3_idx, self._c4_idx], dtype=np.intp)
        self._fc_idx = np.array(
            resolve_channel_indices((*FRONTAL_CHANNELS, MOTOR_LEFT, MOTOR_RIGHT), self.channel_names),
            dtype=np.intp,
        )
        self._post_idx = np.array(resolve_channel_indices(POSTERIOR_CHANNELS, self.channel_names), dtype=np.intp)

        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self._sample_idx = 0
        self._parser = UDPBatchParser()
        # Realistic Ag/AgCl skin-electrode half-cell DC offsets (+/-8 to +/-25 mV).
        signs = self._rng.choice([-1.0, 1.0], size=NUM_CHANNELS)
        self._dc_uv = signs * self._rng.uniform(8000.0, 25000.0, size=NUM_CHANNELS)
        self._phase = np.linspace(0.0, 1.2, NUM_CHANNELS)

        self._blink_remaining = 0
        self._blink_total = 1
        self._mode = "REST"
        self._mode_remaining = 0
        self._fault_enabled = False
        self._fault_channel = int(self._frontal_idx[0])  # default fault on F3
        self._rail_fault = False

    @property
    def parser(self) -> UDPBatchParser:
        return self._parser

    @property
    def fault_enabled(self) -> bool:
        with self._lock:
            return self._fault_enabled

    def reset_parser(self) -> None:
        with self._lock:
            self._parser.reset()

    def inject_blink(self, duration_s: float = 0.24) -> None:
        with self._lock:
            self._blink_total = max(8, int(round(duration_s * self.sample_rate)))
            self._blink_remaining = self._blink_total

    def _set_mode(self, mode: str, duration_s: float) -> None:
        with self._lock:
            self._mode = mode
            self._mode_remaining = max(1, int(round(duration_s * self.sample_rate)))

    def inject_focus(self, duration_s: float = 3.0) -> None:
        self._set_mode("FOCUS", duration_s)

    def inject_left(self, duration_s: float = 3.0) -> None:
        self._set_mode("LEFT", duration_s)

    def inject_right(self, duration_s: float = 3.0) -> None:
        self._set_mode("RIGHT", duration_s)

    def inject_fault(self, enabled: bool = True, channel: Optional[int] = None, rail: bool = False) -> None:
        with self._lock:
            self._fault_enabled = bool(enabled)
            if channel is not None:
                self._fault_channel = int(channel) % NUM_CHANNELS
            self._rail_fault = bool(rail)

    def toggle_fault(self, channel: Optional[int] = None) -> bool:
        with self._lock:
            self._fault_enabled = not self._fault_enabled
            if channel is not None:
                self._fault_channel = int(channel) % NUM_CHANNELS
            self._rail_fault = False
            return self._fault_enabled

    def clear_injections(self) -> None:
        with self._lock:
            self._blink_remaining = 0
            self._mode = "REST"
            self._mode_remaining = 0
            self._fault_enabled = False
            self._rail_fault = False

    def _rest(self, t: np.ndarray) -> np.ndarray:
        alpha = np.sin(2 * np.pi * 10.0 * t)
        out = np.zeros((t.size, NUM_CHANNELS))
        out[:, self._frontal_idx] = 8.0 * alpha[:, None]
        out[:, self._motor_idx] = (14.0 * alpha + 4.0 * np.sin(2 * np.pi * 20.0 * t))[:, None]
        out[:, self._post_idx] = 24.0 * alpha[:, None]
        return out

    def _active(self, mode: str, t: np.ndarray) -> np.ndarray:
        out = np.zeros((t.size, NUM_CHANNELS))
        if mode == "FOCUS":
            # Realistic ~22 uV frontal-central beta (stays below 40 uV blink slider floor).
            beta = 15.0 * np.sin(2 * np.pi * 21.0 * t) + 7.0 * np.sin(2 * np.pi * 25.0 * t)
            out[:, self._fc_idx] = beta[:, None]
            out[:, self._post_idx] = 2.5 * np.sin(2 * np.pi * 10.0 * t)[:, None]
        else:
            # Contralateral sensorimotor ERD: left-hand MI suppresses right motor (C4), leaving C3 higher.
            smr = 30.0 * np.sin(2 * np.pi * 11.0 * t) + 16.0 * np.sin(2 * np.pi * 20.0 * t)
            strong, weak = (self._c3_idx, self._c4_idx) if mode == "LEFT" else (self._c4_idx, self._c3_idx)
            out[:, strong] = smr
            out[:, weak] = 0.08 * smr
            out[:, self._post_idx] = 14.0 * np.sin(2 * np.pi * 10.0 * t)[:, None]
        return out

    def generate_frames(self, n_samples: int = DEFAULT_UDP_BATCH_SAMPLES) -> List[EEGFrame]:
        if n_samples <= 0:
            return []
        n = int(n_samples)
        with self._lock:
            idx = self._sample_idx + np.arange(n)
            t = idx / float(self.sample_rate)

            uv = self._rng.normal(0.0, 2.5, size=(n, NUM_CHANNELS))
            uv += 4.0 * np.sin(2 * np.pi * 6.0 * t[:, None] + self._phase[None, :])
            uv += 1.2 * np.sin(2 * np.pi * 50.0 * t)[:, None]
            uv += self._dc_uv

            n_active = min(n, self._mode_remaining) if self._mode != "REST" else 0
            if n_active:
                uv[:n_active] += self._active(self._mode, t[:n_active])
                self._mode_remaining -= n_active
                if self._mode_remaining == 0:
                    self._mode = "REST"
            if n_active < n:
                uv[n_active:] += self._rest(t[n_active:])

            n_blink = min(n, self._blink_remaining)
            if n_blink:
                done = self._blink_total - self._blink_remaining + np.arange(n_blink)
                env = np.sin(np.pi * done / float(self._blink_total)) ** 2
                uv[:n_blink, self._frontal_idx[0]] += 185.0 * env
                uv[:n_blink, self._frontal_idx[1]] += 178.0 * env
                uv[:n_blink, self._motor_idx] += 35.0 * env[:, None]
                self._blink_remaining -= n_blink

            counts = uv_to_counts(uv)
            if self._fault_enabled:
                ch = self._fault_channel
                if self._rail_fault:
                    counts[:, ch] = ADS1298_MAX_COUNT
                else:
                    counts[:, ch] = uv_to_counts(self._dc_uv[ch] + 380.0 * np.sin(2 * np.pi * 50.0 * t))

            ts = (idx * 1_000_000) // self.sample_rate
            batch = [
                (int(i) & 0xFFFF, int(stamp) & 0xFFFFFFFF, row)
                for i, stamp, row in zip(idx, ts, counts.tolist())
            ]
            self._sample_idx += n
            return self._parser.parse_datagram(pack_batch(batch))


class AcquisitionManager:
    """Owns the acquisition thread and the raw ring buffer."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE_HZ,
        source: str = SOURCE_SIMULATOR,
        udp_host: str = DEFAULT_EEG_UDP_HOST,
        udp_port: int = DEFAULT_EEG_UDP_PORT,
        serial_port: str = DEFAULT_EEG_SERIAL_PORT,
        serial_baud: int = DEFAULT_EEG_SERIAL_BAUD,
        ring_seconds: float = RING_BUFFER_SECONDS,
    ) -> None:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError(f"sample_rate must be a positive integer, got {sample_rate!r}")
        if isinstance(udp_port, bool) or not isinstance(udp_port, int) or not (1 <= udp_port <= 65535):
            raise ValueError(f"udp_port must be an integer in 1..65535, got {udp_port!r}")
        if isinstance(serial_baud, bool) or not isinstance(serial_baud, int) or serial_baud <= 0:
            raise ValueError(f"serial_baud must be a positive integer, got {serial_baud!r}")
        if isinstance(ring_seconds, bool) or not np.isfinite(float(ring_seconds)) or float(ring_seconds) <= 0.0:
            raise ValueError(f"ring_seconds must be positive and finite, got {ring_seconds!r}")
        self.sample_rate = int(sample_rate)
        self.udp_host = udp_host
        self.udp_port = int(udp_port)
        self.serial_port = serial_port
        self.serial_baud = int(serial_baud)

        self.buffer = CircularEEGBuffer(max(512, int(round(ring_seconds * self.sample_rate))))
        self.simulator = SyntheticEEGSimulator(sample_rate=self.sample_rate)
        self.udp_parser = UDPBatchParser()
        self.serial_parser = StreamFrameParser()

        self._source_lock = threading.Lock()
        self._source = self._check_source(source)
        self._epoch = 0
        self._last_error = ""
        self._switched = threading.Event()
        self._switched.set()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @staticmethod
    def _check_source(source: str) -> str:
        src = source.upper()
        if src not in SOURCES:
            raise ValueError(f"unsupported source: {source}")
        return src

    @property
    def source(self) -> str:
        with self._source_lock:
            return self._source

    @property
    def last_error(self) -> str:
        with self._source_lock:
            return self._last_error

    @last_error.setter
    def last_error(self, msg: str) -> None:
        with self._source_lock:
            self._last_error = str(msg)

    def _reset_parsers_unlocked(self) -> None:
        self.udp_parser.reset()
        self.serial_parser.reset()
        self.simulator.reset_parser()

    def set_source(self, new_source: str) -> None:
        src = self._check_source(new_source)
        thread = self._thread
        wait_switch = thread is not None and thread.is_alive() and threading.current_thread() is not thread
        with self._source_lock:
            self._epoch += 1
            self._source = src
            self._last_error = ""
            self._reset_parsers_unlocked()
            self.buffer.clear()
            if wait_switch:
                self._switched.clear()
        self._wake.set()
        if wait_switch:
            self._switched.wait(timeout=0.08)

    def get_stats(self) -> Dict[str, int]:
        with self._source_lock:
            src = self._source
            if src == SOURCE_UDP:
                parser = self.udp_parser
                tracker: PacketDropTracker = parser.drop_tracker
                return {
                    "received": tracker.received,
                    "dropped": tracker.dropped,
                    "checksum_errors": parser.checksum_errors,
                }
            if src == SOURCE_SERIAL:
                s_parser = self.serial_parser
                tracker = s_parser.drop_tracker
                return {
                    "received": tracker.received,
                    "dropped": tracker.dropped,
                    "checksum_errors": s_parser.checksum_errors,
                }
            with self.simulator._lock:
                sim_parser = self.simulator.parser
                tracker = sim_parser.drop_tracker
                return {
                    "received": tracker.received,
                    "dropped": tracker.dropped,
                    "checksum_errors": sim_parser.checksum_errors,
                }

    def _append_for_epoch(self, epoch: int, frames: Sequence[EEGFrame]) -> None:
        if not frames:
            return
        with self._source_lock:
            if epoch != self._epoch:
                return
            self.buffer.append_batch(frames)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._wake.clear()
        self._thread = threading.Thread(target=self._run, name="BCI-Acquisition", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
            # Keep the handle if the join timed out so start() cannot spawn a duplicate reader.
            if not thread.is_alive():
                self._thread = None

    def _open_udp(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            if sys.platform != "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            sock.settimeout(0.02)
            sock.bind((self.udp_host, self.udp_port))
        except Exception:
            try:
                sock.close()
            except Exception:
                pass
            raise
        return sock

    def _run(self) -> None:
        udp_sock: Optional[socket.socket] = None
        ser = None
        active = ""
        active_epoch = -1
        last_tick = time.perf_counter()
        owed = 0.0

        def close_transports() -> None:
            nonlocal udp_sock, ser
            for handle in (udp_sock, ser):
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass
            udp_sock, ser = None, None

        try:
            while not self._stop.is_set():
                with self._source_lock:
                    src = self._source
                    epoch = self._epoch

                if epoch != active_epoch or src != active:
                    close_transports()
                    active = src
                    active_epoch = epoch
                    last_tick = time.perf_counter()
                    owed = 0.0
                    self._switched.set()

                try:
                    if active == SOURCE_SIMULATOR:
                        now = time.perf_counter()
                        owed += min(now - last_tick, 0.25) * self.sample_rate
                        last_tick = now
                        if owed >= DEFAULT_UDP_BATCH_SAMPLES:
                            n = int(owed)
                            owed -= n
                            frames = self.simulator.generate_frames(n)
                            self._append_for_epoch(active_epoch, frames)
                        else:
                            if self._wake.wait(0.004):
                                self._wake.clear()

                    elif active == SOURCE_UDP:
                        if udp_sock is None:
                            udp_sock = self._open_udp()
                            with self._source_lock:
                                if active_epoch == self._epoch:
                                    self._last_error = ""
                        try:
                            datagram, _ = udp_sock.recvfrom(4096)
                        except socket.timeout:
                            continue
                        with self._source_lock:
                            if active_epoch == self._epoch:
                                frames = self.udp_parser.parse_datagram(datagram)
                                self.buffer.append_batch(frames)

                    elif active == SOURCE_SERIAL:
                        if serial is None:
                            raise RuntimeError("pyserial is not installed")
                        if ser is None:
                            ser = serial.Serial(port=self.serial_port, baudrate=self.serial_baud, timeout=0.02)
                            with self._source_lock:
                                if active_epoch == self._epoch:
                                    self._last_error = ""
                        data = ser.read(min(max(ser.in_waiting, 1), 4096))
                        if data:
                            with self._source_lock:
                                if active_epoch == self._epoch:
                                    frames = self.serial_parser.feed(data)
                                    self.buffer.append_batch(frames)

                except Exception as exc:
                    # A slow COM-port open can fail after the user already switched sources.
                    with self._source_lock:
                        if active_epoch == self._epoch:
                            self._last_error = f"{active}: {exc}"
                    close_transports()
                    if self._wake.wait(0.2):
                        self._wake.clear()
        finally:
            close_transports()
            self._switched.set()
