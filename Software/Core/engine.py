"""Core engine: acquisition thread -> DSP/safety/classifier thread -> active output adapter.

Thread 1 (acquisition) fills the raw ring buffer. Thread 2 (this module) wakes
at ENGINE_TICK_HZ, filters new samples, runs the safety gate and classifier,
and drives one hot-swappable output adapter. The UI polls get_snapshot() and
get_plot_windows() from a QTimer on the main thread.
"""

from collections import deque
from dataclasses import dataclass, field, replace
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from adapters.base import OutputAdapter
from config import (
    BLINK_PEAK_THRESHOLD_UV,
    DEFAULT_EEG_SERIAL_BAUD,
    DEFAULT_EEG_SERIAL_PORT,
    DEFAULT_EEG_UDP_HOST,
    DEFAULT_EEG_UDP_PORT,
    DEFAULT_FAULT_CHANNEL,
    DEFAULT_SAMPLE_RATE_HZ,
    EMG_BETA_RATIO_CEILING,
    ENGINE_TICK_HZ,
    FEATURE_WINDOW_SECONDS,
    FOCUS_INDEX_THRESHOLD,
    NUM_CHANNELS,
    RING_BUFFER_SECONDS,
    SAFETY_RELEASE_HOLD_SEC,
    SAFETY_WINDOW_SECONDS,
    STATE_NEUTRAL_HOVER,
    STREAM_STALE_TIMEOUT_SEC,
    UI_PLOT_WINDOW_SECONDS,
)
from core import timing
from core.acquisition import SOURCE_SIMULATOR, AcquisitionManager, CircularEEGBuffer
from core.classifier import BCIClassifier
from core.dsp import DSPProcessor
from core.lsl_bridge import LSLBridge
from core.recorder import CSVRecorder
from core.safety_gate import SafetyGate, SafetyReport

LOCK_NONE = ""
LOCK_NO_DATA = "no data"
LOCK_STALE = "stream stale"
LOCK_FAULT = "contact fault"
LOCK_RECOVERING = "recovering"
LOCK_DSP_ERROR = "dsp error"

AdapterFactory = Callable[[], OutputAdapter]


class _LazyAdapterDict(dict):
    """Materializes registered adapter factories on demand without eager imports."""

    def __init__(self, factories: Dict[str, AdapterFactory], lock: threading.RLock) -> None:
        super().__init__()
        self._factories = factories
        self._lock = lock

    def __getitem__(self, key: str) -> OutputAdapter:
        norm = str(key).upper()
        with self._lock:
            if super().__contains__(norm):
                return super().__getitem__(norm)
            factory = self._factories.get(norm)
            if factory is None:
                raise KeyError(key)
            # Invoke factory BEFORE popping so transient init failures remain retryable.
            instance = factory()
            self._factories.pop(norm, None)
            super().__setitem__(norm, instance)
            return instance

    def get(self, key: str, default: Any = None) -> Any:
        norm = str(key).upper()
        with self._lock:
            if super().__contains__(norm):
                return super().get(norm, default)
            if norm in self._factories:
                return self[norm]
            return default


@dataclass
class EngineSnapshot:
    timestamp: float
    source: str
    adapter_name: str
    active_state: str
    raw_state: str
    confidence: float
    classifier_mode: str
    safety_ok: bool
    lock_reason: str
    hold_remaining_s: float
    safety_report: SafetyReport
    freqs: np.ndarray
    psd: np.ndarray
    bandpowers: Dict[str, np.ndarray]
    blink_peak_uv: float = 0.0
    blink_threshold_uv: float = BLINK_PEAK_THRESHOLD_UV
    focus_index: float = 0.0
    focus_threshold: float = FOCUS_INDEX_THRESHOLD
    lateralization_index: float = 0.0
    emg_ratio: float = 0.0
    emg_ratio_ceiling: float = EMG_BETA_RATIO_CEILING
    dsp_latency_ms: float = 0.0
    live_sps: float = 0.0
    packets_received: int = 0
    packets_dropped: int = 0
    checksum_errors: int = 0
    recording_active: bool = False
    recording_path: str = ""
    recording_seconds: float = 0.0
    recorder_error: str = ""
    recorder_warning: str = ""
    lsl_enabled: bool = False
    lsl_available: bool = False
    adapter_status: Dict[str, Any] = field(default_factory=dict)
    transport_error: str = ""


class CoreEngine:
    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE_HZ,
        initial_source: str = SOURCE_SIMULATOR,
        tick_hz: float = ENGINE_TICK_HZ,
        feature_window_sec: float = FEATURE_WINDOW_SECONDS,
        plot_window_sec: float = UI_PLOT_WINDOW_SECONDS,
        stale_timeout_sec: float = STREAM_STALE_TIMEOUT_SEC,
        safety_hold_sec: float = SAFETY_RELEASE_HOLD_SEC,
        udp_host: str = DEFAULT_EEG_UDP_HOST,
        udp_port: int = DEFAULT_EEG_UDP_PORT,
        serial_port: str = DEFAULT_EEG_SERIAL_PORT,
        serial_baud: int = DEFAULT_EEG_SERIAL_BAUD,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.tick_hz = float(tick_hz)
        self.feature_window_samples = max(32, int(round(feature_window_sec * self.sample_rate)))
        self.safety_window_samples = max(32, int(round(SAFETY_WINDOW_SECONDS * self.sample_rate)))
        self.plot_window_samples = max(self.feature_window_samples, int(round(plot_window_sec * self.sample_rate)))
        self.stale_timeout_sec = float(stale_timeout_sec)
        self.hold_samples = int(round(safety_hold_sec * self.sample_rate))

        self.acquisition = AcquisitionManager(
            sample_rate=self.sample_rate,
            source=initial_source,
            udp_host=udp_host,
            udp_port=udp_port,
            serial_port=serial_port,
            serial_baud=serial_baud,
            ring_seconds=RING_BUFFER_SECONDS,
        )
        cap = self.acquisition.buffer.capacity
        self._plot_lock = threading.Lock()
        self._raw_aligned_buffer = CircularEEGBuffer(cap, NUM_CHANNELS)
        self.filtered_buffer = CircularEEGBuffer(cap, NUM_CHANNELS)
        self._pre_filtered_buffer = CircularEEGBuffer(cap, NUM_CHANNELS)

        self.dsp = DSPProcessor(sample_rate=self.sample_rate)
        self.safety_gate = SafetyGate(sample_rate=self.sample_rate)
        self.classifier = BCIClassifier()
        self.recorder = CSVRecorder(sample_rate=self.sample_rate)
        self.lsl = LSLBridge(sample_rate=self.sample_rate)

        self._adapter_lock = threading.RLock()
        self._adapter_transition_lock = threading.Lock()
        self._adapter_factories: Dict[str, AdapterFactory] = {}
        self._adapters: _LazyAdapterDict = _LazyAdapterDict(self._adapter_factories, self._adapter_lock)
        self._active_adapter = "NONE"

        self._proc_lock = threading.Lock()
        self._consumed = 0
        self._last_data_time: Optional[float] = None
        self._faulted = False
        self._rail_faulted = False
        self._clean_samples = self.hold_samples
        self._rate_window: Deque[Tuple[float, int]] = deque()

        self._snapshot_lock = threading.Lock()
        freqs = np.fft.rfftfreq(self.feature_window_samples, d=1.0 / self.sample_rate)
        self._snapshot = EngineSnapshot(
            timestamp=time.time(),
            source=self.acquisition.source,
            adapter_name="NONE",
            active_state=STATE_NEUTRAL_HOVER,
            raw_state=STATE_NEUTRAL_HOVER,
            confidence=0.0,
            classifier_mode="SAFETY_LOCK",
            safety_ok=False,
            lock_reason=LOCK_NO_DATA,
            hold_remaining_s=0.0,
            safety_report=self.safety_gate.idle_report("awaiting samples"),
            freqs=freqs,
            psd=np.zeros((freqs.size, NUM_CHANNELS)),
            bandpowers={},
            recorder_warning=self.recorder.storage_warning,
            lsl_available=self.lsl.available,
        )

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._timing_acquired = False

    def _combined_error(self, adapter_status: Optional[Dict[str, Any]] = None) -> str:
        if self.acquisition.last_error:
            return self.acquisition.last_error
        if self.recorder.last_error:
            return self.recorder.last_error
        if self.lsl.last_error:
            return self.lsl.last_error
        if adapter_status and adapter_status.get("last_error"):
            return str(adapter_status["last_error"])
        return ""

    def register_adapter(self, key: str, adapter: OutputAdapter) -> None:
        target = key.upper()
        with self._adapter_lock:
            self._adapter_factories.pop(target, None)
            dict.__setitem__(self._adapters, target, adapter)

    def register_adapter_factory(self, key: str, factory: AdapterFactory) -> None:
        target = key.upper()
        with self._adapter_lock:
            dict.pop(self._adapters, target, None)
            self._adapter_factories[target] = factory

    def list_adapters(self) -> List[str]:
        with self._adapter_lock:
            names = set(dict.keys(self._adapters)) | set(self._adapter_factories.keys())
            return ["NONE"] + sorted(names)

    @property
    def active_adapter_name(self) -> str:
        with self._adapter_lock:
            return self._active_adapter

    def get_active_adapter(self) -> Optional[OutputAdapter]:
        with self._adapter_lock:
            if self._active_adapter == "NONE":
                return None
            return dict.get(self._adapters, self._active_adapter)

    def set_adapter(self, key: str) -> None:
        target = key.upper()
        with self._adapter_transition_lock:
            with self._adapter_lock:
                known = set(dict.keys(self._adapters)) | set(self._adapter_factories.keys())
                if target != "NONE" and target not in known:
                    raise ValueError(f"unknown adapter {key!r}; registered: {sorted(known)}")
                if target == self._active_adapter:
                    return
                old = dict.get(self._adapters, self._active_adapter)
                self._active_adapter = "NONE"

            if old is not None:
                old.stop()

            if target != "NONE":
                new: Optional[OutputAdapter] = None
                try:
                    new = self._adapters[target]
                    new.start()
                except Exception as exc:
                    if new is not None:
                        try:
                            new.stop()
                        except Exception:
                            pass
                    err = self._combined_error() or f"{target}: {exc}"
                    with self._snapshot_lock:
                        self._snapshot = replace(
                            self._snapshot,
                            adapter_name="NONE",
                            adapter_status={},
                            transport_error=err,
                        )
                    raise
                with self._adapter_lock:
                    self._active_adapter = target
                adapter_status = new.get_status()
            else:
                adapter_status = {}

            with self._snapshot_lock:
                self._snapshot = replace(
                    self._snapshot,
                    adapter_name=self.active_adapter_name,
                    adapter_status=adapter_status,
                    transport_error=self._combined_error(adapter_status),
                )

    def trigger_emergency_stop(self) -> None:
        adapter = self.get_active_adapter()
        if adapter is not None:
            adapter.emergency_stop()
            status = adapter.get_status()
            with self._snapshot_lock:
                self._snapshot = replace(
                    self._snapshot,
                    adapter_status=status,
                    transport_error=self._combined_error(status),
                )

    def clear_emergency_stop(self) -> None:
        adapter = self.get_active_adapter()
        if adapter is not None:
            clear_fn = getattr(adapter, "clear_emergency_stop", None)
            if callable(clear_fn):
                clear_fn()
            status = adapter.get_status()
            with self._snapshot_lock:
                self._snapshot = replace(
                    self._snapshot,
                    adapter_status=status,
                    transport_error=self._combined_error(status),
                )

    def set_source(self, source: str) -> None:
        with self._proc_lock:
            self.acquisition.set_source(source)
            with self._plot_lock:
                self._raw_aligned_buffer.clear()
                self.filtered_buffer.clear()
                self._pre_filtered_buffer.clear()
            self.dsp.reset_state()
            self.classifier.reset()
            self._consumed = 0
            self._last_data_time = None
            self._faulted = False
            self._rail_faulted = False
            self._clean_samples = self.hold_samples
            self._rate_window.clear()
            adapter_status = self._dispatch(STATE_NEUTRAL_HOVER, False, 1.0, {"lock_reason": LOCK_NO_DATA})
            with self._snapshot_lock:
                self._snapshot = replace(
                    self._snapshot,
                    source=self.acquisition.source,
                    safety_ok=False,
                    lock_reason=LOCK_NO_DATA,
                    safety_report=self.safety_gate.idle_report("awaiting samples"),
                    active_state=STATE_NEUTRAL_HOVER,
                    raw_state=STATE_NEUTRAL_HOVER,
                    live_sps=0.0,
                    adapter_status=adapter_status,
                    transport_error=self._combined_error(adapter_status),
                )

    def start_recording(self, filepath: Optional[str] = None) -> str:
        try:
            path = self.recorder.start(filepath=filepath)
        except OSError:
            with self._snapshot_lock:
                self._snapshot = replace(
                    self._snapshot,
                    recording_active=False,
                    recorder_error=self.recorder.last_error,
                    recorder_warning=self.recorder.storage_warning,
                    transport_error=self._combined_error(self._snapshot.adapter_status),
                )
            raise
        with self._snapshot_lock:
            self._snapshot = replace(
                self._snapshot,
                recording_active=self.recorder.is_recording,
                recording_path=path,
                recorder_error=self.recorder.last_error,
                recorder_warning=self.recorder.storage_warning,
                transport_error=self._combined_error(self._snapshot.adapter_status),
            )
        return path

    def stop_recording(self) -> None:
        self.recorder.stop()
        with self._snapshot_lock:
            self._snapshot = replace(
                self._snapshot,
                recording_active=False,
                recorder_error=self.recorder.last_error,
                recorder_warning=self.recorder.storage_warning,
                transport_error=self._combined_error(self._snapshot.adapter_status),
            )

    def set_lsl_enabled(self, enabled: bool) -> bool:
        state = self.lsl.set_enabled(enabled)
        with self._snapshot_lock:
            self._snapshot = replace(
                self._snapshot,
                lsl_enabled=state,
                transport_error=self._combined_error(self._snapshot.adapter_status),
            )
        return state

    def set_blink_threshold_uv(self, threshold_uv: float) -> float:
        with self._proc_lock:
            val = self.dsp.set_blink_threshold_uv(threshold_uv)
            self.classifier.set_blink_threshold_uv(val)
        with self._snapshot_lock:
            self._snapshot = replace(self._snapshot, blink_threshold_uv=val)
        return val

    def set_focus_index_threshold(self, threshold: float) -> float:
        with self._proc_lock:
            val = self.classifier.set_focus_threshold(threshold)
        with self._snapshot_lock:
            self._snapshot = replace(self._snapshot, focus_threshold=val)
        return val

    def set_emg_beta_ratio_ceiling(self, ceiling: float) -> float:
        with self._proc_lock:
            val = self.classifier.set_emg_ratio_ceiling(ceiling)
        with self._snapshot_lock:
            self._snapshot = replace(self._snapshot, emg_ratio_ceiling=val)
        return val

    def load_classifier_model(self, filepath: str) -> None:
        with self._proc_lock:
            self.classifier.load_model(filepath)
            blink_thr = self.dsp.set_blink_threshold_uv(self.classifier.blink_threshold_uv)
            self.classifier.set_blink_threshold_uv(blink_thr)
            focus_thr = self.classifier.focus_threshold
            emg_ceil = self.classifier.emg_ratio_ceiling
        with self._snapshot_lock:
            self._snapshot = replace(
                self._snapshot,
                classifier_mode="LDA" if self._snapshot.safety_ok else self._snapshot.classifier_mode,
                blink_threshold_uv=blink_thr,
                focus_threshold=focus_thr,
                emg_ratio_ceiling=emg_ceil,
            )

    def clear_classifier_model(self) -> None:
        with self._proc_lock:
            self.classifier.clear_model()
        with self._snapshot_lock:
            self._snapshot = replace(
                self._snapshot,
                classifier_mode="RULE" if self._snapshot.safety_ok else self._snapshot.classifier_mode,
            )

    def calibrate_rest_baseline(self) -> Tuple[float, float]:
        with self._proc_lock:
            cal_samples = max(self.feature_window_samples, int(round(3.0 * self.sample_rate)))
            with self._plot_lock:
                raw_latest, cnt_latest, _ = self._raw_aligned_buffer.get_latest(self.safety_window_samples)
                raw_cal, cnt_cal, _ = self._raw_aligned_buffer.get_latest(cal_samples)
                filt_cal, _, _ = self.filtered_buffer.get_latest(cal_samples)
                pre_cal, _, _ = self._pre_filtered_buffer.get_latest(cal_samples)
            min_samples = max(32, self.feature_window_samples // 2)
            n_avail = min(raw_cal.shape[0], filt_cal.shape[0], pre_cal.shape[0])
            if n_avail < min_samples:
                raise RuntimeError("insufficient EEG history for rest calibration; wait 1 s for clean stream")
            if (
                self._faulted
                or self._clean_samples < self.hold_samples
                or not self.safety_gate.evaluate(raw_latest, cnt_latest).safety_ok
            ):
                raise RuntimeError("cannot calibrate rest baseline while safety lock or recovery hold is active")

            raw_cal = raw_cal[-n_avail:]
            cnt_cal = cnt_cal[-n_avail:]
            filt_cal = filt_cal[-n_avail:]
            pre_cal = pre_cal[-n_avail:]
            win = min(self.feature_window_samples, n_avail)
            step = max(1, win // 2)

            # Average up to 3 s of clean 50%-overlapping windows (evaluating every window, including the newest).
            c3_vals: List[float] = []
            c4_vals: List[float] = []
            end = n_avail
            while end - win >= 0:
                start = end - win
                if not self.safety_gate.evaluate(raw_cal[start:end], cnt_cal[start:end]).safety_ok:
                    if not c3_vals:
                        raise RuntimeError("recent 1.0 s EEG window is not clean enough for rest calibration")
                    break
                feats = self.dsp.extract_features(filt_cal[start:end], pre_window=pre_cal[start:end])
                c3_vals.append(feats.c3_mu_beta)
                c4_vals.append(feats.c4_mu_beta)
                if start == 0:
                    break
                end = max(win, end - step) if end - step >= win else 0

            return self.classifier.set_rest_baseline(float(np.mean(c3_vals)), float(np.mean(c4_vals)))

    def inject_blink(self, duration_s: float = 0.24) -> None:
        self.acquisition.simulator.inject_blink(duration_s)

    def inject_focus(self, duration_s: float = 3.0) -> None:
        self.acquisition.simulator.inject_focus(duration_s)

    def inject_left(self, duration_s: float = 3.0) -> None:
        self.acquisition.simulator.inject_left(duration_s)

    def inject_right(self, duration_s: float = 3.0) -> None:
        self.acquisition.simulator.inject_right(duration_s)

    def inject_fault(
        self, enabled: bool = True, channel: int = DEFAULT_FAULT_CHANNEL, rail: bool = False
    ) -> None:
        self.acquisition.simulator.inject_fault(enabled, channel, rail)

    def toggle_fault(self, channel: int = DEFAULT_FAULT_CHANNEL) -> bool:
        return self.acquisition.simulator.toggle_fault(channel)

    def clear_injections(self) -> None:
        self.acquisition.simulator.clear_injections()

    def get_snapshot(self) -> EngineSnapshot:
        with self._snapshot_lock:
            return self._snapshot

    def get_plot_windows(self, n_samples: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        n = self.plot_window_samples if n_samples is None else int(n_samples)
        with self._plot_lock:
            raw, _, _ = self._raw_aligned_buffer.get_latest(n)
            filt, _, _ = self.filtered_buffer.get_latest(n)
        m = min(raw.shape[0], filt.shape[0])
        return raw[raw.shape[0] - m :], filt[filt.shape[0] - m :]

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if not self._timing_acquired:
            timing.acquire()
            self._timing_acquired = True
        self._stop.clear()
        try:
            self.acquisition.start()
            self._thread = threading.Thread(target=self._loop, name="BCI-DSP", daemon=True)
            self._thread.start()
        except Exception:
            self._stop.set()
            self.acquisition.stop()
            self._thread = None
            if self._timing_acquired:
                timing.release()
                self._timing_acquired = False
            raise

    def stop(self) -> None:
        thread = self._thread
        self._stop.set()
        joined_cleanly = True
        if thread is not None:
            thread.join(timeout=2.0)
            joined_cleanly = not thread.is_alive()
        if joined_cleanly:
            self._thread = None
        self.set_adapter("NONE")
        self.acquisition.stop()
        self.recorder.stop()
        self.lsl.set_enabled(False)
        if self._timing_acquired and joined_cleanly:
            timing.release()
            self._timing_acquired = False

    def _loop(self) -> None:
        period = 1.0 / max(1.0, self.tick_hz)
        deadline = time.perf_counter()
        while not self._stop.is_set():
            try:
                self.process_once()
            except Exception as exc:
                err_msg = f"DSP loop: {exc}"
                try:
                    with self._proc_lock:
                        snap = replace(self._lockout(LOCK_DSP_ERROR, 0.0), transport_error=err_msg)
                    with self._snapshot_lock:
                        self._snapshot = snap
                except Exception:
                    pass
            deadline += period
            delay = deadline - time.perf_counter()
            if delay > 0:
                self._stop.wait(delay)
            else:
                deadline = time.perf_counter()

    def _update_sps(self, now: float, n_new: int) -> float:
        if n_new:
            self._rate_window.append((now, n_new))
        cutoff = now - 1.0
        while self._rate_window and self._rate_window[0][0] < cutoff:
            self._rate_window.popleft()
        if len(self._rate_window) < 2:
            return float(self.sample_rate) if self._rate_window else 0.0
        span = now - self._rate_window[0][0]
        if span <= 0.05:
            return float(self.sample_rate)
        total = sum(cnt for _, cnt in self._rate_window) - self._rate_window[0][1]
        return float(total) / span

    def process_once(self) -> EngineSnapshot:
        with self._proc_lock:
            snap = self._tick()
        with self._snapshot_lock:
            self._snapshot = snap
        return snap

    def _tick(self) -> EngineSnapshot:
        t0 = time.perf_counter()
        now = time.monotonic()
        raw_new, cnt_new, ts_new, pid_new, total = self.acquisition.buffer.read_new_since(self._consumed)
        n_new = raw_new.shape[0]
        filt_new: Optional[np.ndarray] = None
        if n_new:
            self._consumed = total
            self._last_data_time = now
            filt_new, pre_new = self.dsp.process_chunk_with_pre(raw_new)
            with self._plot_lock:
                self._raw_aligned_buffer.append_arrays(raw_new, cnt_new, ts_new, pid_new)
                self.filtered_buffer.append_arrays(filt_new, cnt_new, ts_new, pid_new)
                self._pre_filtered_buffer.append_arrays(pre_new, cnt_new, ts_new, pid_new)
            self.lsl.push_chunk(filt_new)
        live_sps = self._update_sps(now, n_new)

        if self._last_data_time is None:
            return self._lockout(LOCK_NO_DATA, live_sps)

        if now - self._last_data_time > self.stale_timeout_sec:
            return self._lockout(LOCK_STALE, 0.0)

        if self.filtered_buffer.size < self.feature_window_samples:
            if n_new and filt_new is not None:
                self.recorder.record_chunk(ts_new, pid_new, raw_new, filt_new, STATE_NEUTRAL_HOVER, False)
            return self._lockout(LOCK_NO_DATA, live_sps)

        if n_new == 0:
            prev = self.get_snapshot()
            adapter = self.get_active_adapter()
            adapter_status = adapter.get_status() if adapter is not None else {}
            stats = self.acquisition.get_stats()
            return replace(
                prev,
                timestamp=time.time(),
                source=self.acquisition.source,
                adapter_name=self.active_adapter_name,
                blink_threshold_uv=self.classifier.blink_threshold_uv,
                focus_threshold=self.classifier.focus_threshold,
                emg_ratio_ceiling=self.classifier.emg_ratio_ceiling,
                live_sps=live_sps,
                packets_received=stats["received"],
                packets_dropped=stats["dropped"],
                checksum_errors=stats["checksum_errors"],
                recording_active=self.recorder.is_recording,
                recording_path=self.recorder.current_filepath,
                recording_seconds=self.recorder.elapsed_seconds,
                recorder_error=self.recorder.last_error,
                recorder_warning=self.recorder.storage_warning,
                lsl_enabled=self.lsl.enabled,
                adapter_status=adapter_status,
                transport_error=self._combined_error(adapter_status),
            )

        # Read strictly from _raw_aligned_buffer (<= _consumed) so post-rail IIR repair
        # never advances dsp._zi into unconsumed samples arriving asynchronously.
        with self._plot_lock:
            raw_win, cnt_win, _ = self._raw_aligned_buffer.get_latest(self.safety_window_samples)
            filt_win, _, _ = self.filtered_buffer.get_latest(self.feature_window_samples)
            pre_win, _, _ = self._pre_filtered_buffer.get_latest(self.feature_window_samples)

        report = self.safety_gate.evaluate(raw_win, cnt_win)
        if not report.safety_ok:
            self._faulted = True
            if any(ch.is_railed for ch in report.channels):
                self._rail_faulted = True
            self._clean_samples = 0
        else:
            if self._faulted:
                with self._plot_lock:
                    raw_feat, _, _ = self._raw_aligned_buffer.get_latest(self.feature_window_samples)
                clean_dc = raw_win.mean(axis=0)
                pre_n = max(0, raw_feat.shape[0] - self.safety_window_samples)
                has_pre_bump = pre_n > 0 and bool(
                    np.any(~np.isfinite(raw_feat[:pre_n]))
                    or float(np.abs(raw_feat[:pre_n] - clean_dc).max()) > 2000.0
                )
                tail = filt_win[-min(25, filt_win.shape[0]) :]
                if self._rail_faulted or has_pre_bump or (tail.size > 0 and float(np.abs(tail).max()) > 250.0):
                    sanitized = np.where(
                        np.isfinite(raw_feat) & (np.abs(raw_feat) < self.safety_gate.rail_uv_threshold),
                        raw_feat,
                        clean_dc,
                    )
                    if pre_n > 0:
                        # Sub-rail electrode bumps (> 2 mV from clean DC) also ring the 1 Hz high-pass on recovery.
                        sanitized[:pre_n] = np.where(
                            np.abs(sanitized[:pre_n] - clean_dc) <= 2000.0,
                            sanitized[:pre_n],
                            clean_dc,
                        )
                    self.dsp.reset_state(clean_dc)
                    repaired_filt, repaired_pre = self.dsp.process_chunk_with_pre(sanitized)
                    with self._plot_lock:
                        self.filtered_buffer.repair_tail(repaired_filt)
                        self._pre_filtered_buffer.repair_tail(repaired_pre)
                        filt_win, _, _ = self.filtered_buffer.get_latest(self.feature_window_samples)
                        pre_win, _, _ = self._pre_filtered_buffer.get_latest(self.feature_window_samples)
                self._faulted = False
                self._rail_faulted = False
            self._clean_samples += n_new

        safety_ok = report.safety_ok and self._clean_samples >= self.hold_samples
        features = self.dsp.extract_features(filt_win, pre_window=pre_win)
        eff_lat = self.classifier.effective_lateralization(features)
        result = self.classifier.predict(features, safety_ok=safety_ok)
        dsp_ms = (time.perf_counter() - t0) * 1000.0

        state = result.state if safety_ok else STATE_NEUTRAL_HOVER
        if not report.safety_ok:
            reason = LOCK_FAULT
        elif not safety_ok:
            reason = LOCK_RECOVERING
        else:
            reason = LOCK_NONE

        if filt_new is not None:
            self.recorder.record_chunk(ts_new, pid_new, raw_new, filt_new, state, safety_ok)

        adapter_status = self._dispatch(
            state,
            safety_ok,
            result.confidence,
            {
                "blink_peak_uv": features.blink_peak_uv,
                "focus_index": features.focus_index,
                "lateralization_index": eff_lat,
                "emg_ratio": features.emg_ratio,
                "fault_channels": report.fault_channels,
            },
        )

        stats = self.acquisition.get_stats()
        return EngineSnapshot(
            timestamp=time.time(),
            source=self.acquisition.source,
            adapter_name=self.active_adapter_name,
            active_state=state,
            raw_state=result.raw_state,
            confidence=result.confidence,
            classifier_mode=result.mode,
            safety_ok=safety_ok,
            lock_reason=reason,
            hold_remaining_s=max(0, self.hold_samples - self._clean_samples) / self.sample_rate,
            safety_report=report,
            freqs=features.freqs,
            psd=features.psd,
            bandpowers=features.bandpowers,
            blink_peak_uv=features.blink_peak_uv,
            blink_threshold_uv=self.classifier.blink_threshold_uv,
            focus_index=features.focus_index,
            focus_threshold=self.classifier.focus_threshold,
            lateralization_index=eff_lat,
            emg_ratio=features.emg_ratio,
            emg_ratio_ceiling=self.classifier.emg_ratio_ceiling,
            dsp_latency_ms=dsp_ms,
            live_sps=live_sps,
            packets_received=stats["received"],
            packets_dropped=stats["dropped"],
            checksum_errors=stats["checksum_errors"],
            recording_active=self.recorder.is_recording,
            recording_path=self.recorder.current_filepath,
            recording_seconds=self.recorder.elapsed_seconds,
            recorder_error=self.recorder.last_error,
            recorder_warning=self.recorder.storage_warning,
            lsl_enabled=self.lsl.enabled,
            lsl_available=self.lsl.available,
            adapter_status=adapter_status,
            transport_error=self._combined_error(adapter_status),
        )

    def _dispatch(self, state: str, safety_ok: bool, confidence: float, metrics: Dict[str, Any]) -> Dict[str, Any]:
        adapter = self.get_active_adapter()
        if adapter is None:
            return {}
        adapter.on_bci_update(state=state, safety_ok=safety_ok, confidence=confidence, metrics=metrics)
        return adapter.get_status()

    def _lockout(self, reason: str, live_sps: float) -> EngineSnapshot:
        self.classifier.reset()
        if reason in (LOCK_STALE, LOCK_DSP_ERROR):
            # Force full recovery hold + clean filter re-seed once live samples resume.
            self._faulted = True
            self._rail_faulted = False
            self._clean_samples = 0
            self._rate_window.clear()
            self.dsp.reset_state()
            with self._plot_lock:
                self._raw_aligned_buffer.clear()
                self.filtered_buffer.clear()
                self._pre_filtered_buffer.clear()
        adapter_status = self._dispatch(STATE_NEUTRAL_HOVER, False, 1.0, {"lock_reason": reason})
        stats = self.acquisition.get_stats()
        prev = self.get_snapshot()
        return replace(
            prev,
            timestamp=time.time(),
            source=self.acquisition.source,
            adapter_name=self.active_adapter_name,
            active_state=STATE_NEUTRAL_HOVER,
            raw_state=STATE_NEUTRAL_HOVER,
            confidence=1.0,
            classifier_mode="SAFETY_LOCK",
            safety_ok=False,
            lock_reason=reason,
            hold_remaining_s=0.0,
            safety_report=self.safety_gate.idle_report(reason),
            blink_threshold_uv=self.classifier.blink_threshold_uv,
            focus_threshold=self.classifier.focus_threshold,
            emg_ratio_ceiling=self.classifier.emg_ratio_ceiling,
            live_sps=live_sps,
            packets_received=stats["received"],
            packets_dropped=stats["dropped"],
            checksum_errors=stats["checksum_errors"],
            recording_active=self.recorder.is_recording,
            recording_path=self.recorder.current_filepath,
            recording_seconds=self.recorder.elapsed_seconds,
            recorder_error=self.recorder.last_error,
            recorder_warning=self.recorder.storage_warning,
            lsl_enabled=self.lsl.enabled,
            adapter_status=adapter_status,
            transport_error=self._combined_error(adapter_status),
        )
