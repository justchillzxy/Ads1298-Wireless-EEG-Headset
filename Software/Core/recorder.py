"""Background CSV session logger. The DSP thread only enqueues; a writer thread does the I/O."""

import csv
from datetime import datetime
import os
import queue
import threading
import time
from typing import IO, List, Optional, Sequence, Tuple

import numpy as np

from config import CHANNEL_NAMES, DEFAULT_SAMPLE_RATE_HZ

# (wall_end_time, timestamps_us, packet_ids, raw_uv, filt_uv, state, safety_ok)
_Batch = Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, bool]


class CSVRecorder:
    def __init__(
        self,
        output_dir: str = "recordings",
        channel_names: Optional[Sequence[str]] = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE_HZ,
        max_queue_batches: int = 4096,
    ) -> None:
        self.output_dir = output_dir
        self.channel_names = list(channel_names) if channel_names is not None else list(CHANNEL_NAMES)
        self.sample_rate = max(1, int(sample_rate))
        self._queue: "queue.Queue[Optional[_Batch]]" = queue.Queue(maxsize=max(1, int(max_queue_batches)))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active = False
        self._start_mono = 0.0
        self._lock = threading.Lock()
        self.current_filepath = ""
        self.rows_written = 0
        self.dropped_batches = 0
        self.last_error = ""
        self.storage_warning = self._onedrive_warning_for(self.output_dir)

    @staticmethod
    def _onedrive_warning_for(path: str) -> str:
        resolved = os.path.abspath(path)
        if "onedrive" in resolved.lower():
            return (
                "OneDrive-synced recording path detected; prefer a local folder "
                "(e.g. C:\\bci_recordings) so cloud sync locks do not stall CSV flushes."
            )
        return ""

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._active

    @property
    def elapsed_seconds(self) -> float:
        with self._lock:
            if not self._active or self._start_mono <= 0.0:
                return 0.0
            start_mono = self._start_mono
        return max(0.0, time.monotonic() - start_mono)

    def build_header(self) -> List[str]:
        return (
            ["timestamp_us", "wall_time_s", "packet_id"]
            + [f"raw_{ch}_uv" for ch in self.channel_names]
            + [f"filt_{ch}_uv" for ch in self.channel_names]
            + ["active_state", "safety_ok"]
        )

    def _next_filepath(self) -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]  # YYYYMMDD_HHMMSS_mmm
        candidate = os.path.join(self.output_dir, f"bci_session_{stamp}.csv")
        seq = 1
        while os.path.exists(candidate):
            candidate = os.path.join(self.output_dir, f"bci_session_{stamp}_{seq}.csv")
            seq += 1
        return candidate

    def start(self, filepath: Optional[str] = None) -> str:
        with self._lock:
            if self._active:
                return self.current_filepath
            if self._thread is not None and self._thread.is_alive():
                self.last_error = "CSV open failed: previous writer thread has not exited"
                raise OSError(self.last_error)

            try:
                if filepath is None:
                    target = self._next_filepath()
                else:
                    target = filepath
                    parent = os.path.dirname(os.path.abspath(target))
                    if parent:
                        os.makedirs(parent, exist_ok=True)
                # Open synchronously so invalid/locked paths fail immediately instead of silently.
                fh: IO[str] = open(target, "w", newline="", encoding="utf-8")
                csv.writer(fh).writerow(self.build_header())
                fh.flush()
            except OSError as exc:
                self.last_error = f"CSV open failed: {exc}"
                self._active = False
                raise

            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

            self._stop_event.clear()
            self.current_filepath = target
            self.storage_warning = self._onedrive_warning_for(target)
            self.rows_written = 0
            self.dropped_batches = 0
            self.last_error = ""
            self._start_mono = time.monotonic()
            self._active = True
            try:
                self._thread = threading.Thread(
                    target=self._writer, args=(fh,), name="BCI-CSVRecorder", daemon=True
                )
                self._thread.start()
            except Exception:
                self._active = False
                self._thread = None
                try:
                    fh.close()
                except Exception:
                    pass
                raise
            return target

    def stop(self) -> None:
        with self._lock:
            if not self._active and self._thread is None:
                return
            self._active = False
            self._stop_event.set()
            thread = self._thread

        while True:
            try:
                self._queue.put_nowait(None)
                break
            except queue.Full:
                try:
                    evicted = self._queue.get_nowait()
                    if evicted is not None:
                        with self._lock:
                            self.dropped_batches += 1
                except queue.Empty:
                    pass

        if thread is not None:
            thread.join(timeout=3.0)
            with self._lock:
                if self._thread is thread and not thread.is_alive():
                    self._thread = None
                elif thread.is_alive():
                    self.last_error = "CSV writer thread did not stop within timeout"

    def record_chunk(
        self,
        timestamps_us: np.ndarray,
        packet_ids: np.ndarray,
        raw_uv: np.ndarray,
        filtered_uv: np.ndarray,
        active_state: str,
        safety_ok: bool,
    ) -> None:
        raw_in = np.asarray(raw_uv)
        filt_in = np.asarray(filtered_uv)
        if raw_in.dtype == np.bool_ or filt_in.dtype == np.bool_:
            raise ValueError("raw_uv and filtered_uv must be numeric, not bool")
        raw_arr = raw_in.astype(np.float64, copy=False)
        filt_arr = filt_in.astype(np.float64, copy=False)
        if (
            raw_arr.ndim != 2
            or filt_arr.ndim != 2
            or raw_arr.shape != filt_arr.shape
            or raw_arr.shape[1] != len(self.channel_names)
        ):
            raise ValueError(
                f"expected (n, {len(self.channel_names)}) raw/filt chunks, "
                f"got raw={raw_arr.shape}, filt={filt_arr.shape}"
            )
        ts_arr = np.asarray(timestamps_us, dtype=np.uint64).reshape(-1)
        pid_arr = np.asarray(packet_ids, dtype=np.uint16).reshape(-1)
        n = min(raw_arr.shape[0], filt_arr.shape[0], ts_arr.size, pid_arr.size)
        if n == 0:
            return
        with self._lock:
            if not self._active:
                return
        item: _Batch = (
            time.time(),
            ts_arr[:n].copy(),
            pid_arr[:n].copy(),
            raw_arr[:n].copy(),
            filt_arr[:n].copy(),
            str(active_state),
            bool(safety_ok),
        )
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            with self._lock:
                self.dropped_batches += 1

    def _writer(self, fh: IO[str]) -> None:
        dt = 1.0 / float(self.sample_rate)
        last_wall = 0.0
        try:
            writer = csv.writer(fh)
            pending = 0
            while True:
                try:
                    item = self._queue.get(timeout=0.1)
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    continue
                if item is None:
                    break

                wall_end, ts, pid, raw, filt, state, ok = item
                n = raw.shape[0]
                flag = 1 if ok else 0
                rows = []
                for i in range(n):
                    sample_wall = wall_end - (n - 1 - i) * dt
                    if sample_wall <= last_wall:
                        sample_wall = last_wall + 1e-6
                    last_wall = sample_wall
                    rows.append(
                        [int(ts[i]), f"{sample_wall:.6f}", int(pid[i])]
                        + [f"{v:.3f}" for v in raw[i]]
                        + [f"{v:.3f}" for v in filt[i]]
                        + [state, flag]
                    )
                writer.writerows(rows)
                with self._lock:
                    self.rows_written += n
                pending += 1
                if pending >= 10:
                    fh.flush()
                    pending = 0
            fh.flush()
        except Exception as exc:
            with self._lock:
                self.last_error = f"CSV write failed: {exc}"
                self._active = False
        finally:
            try:
                fh.close()
            except Exception:
                pass
