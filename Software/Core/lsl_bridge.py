"""Optional LSL outlet for filtered EEG. Does nothing if pylsl isn't installed."""

import threading
from typing import Any, Optional, Sequence

import numpy as np

from config import CHANNEL_NAMES, DEFAULT_SAMPLE_RATE_HZ, NUM_CHANNELS

try:
    from pylsl import StreamInfo, StreamOutlet  # type: ignore

    HAS_PYLSL = True
except ImportError:
    HAS_PYLSL = False


class LSLBridge:
    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE_HZ,
        num_channels: int = NUM_CHANNELS,
        channel_names: Sequence[str] = CHANNEL_NAMES,
    ) -> None:
        self._lock = threading.Lock()
        self.available = HAS_PYLSL
        self.enabled = False
        self.last_error: str = ""
        self._outlet: Optional[Any] = None
        self._gen: int = 0
        self._sample_rate = int(sample_rate)
        self._num_channels = int(num_channels)
        self._channel_names = tuple(channel_names)

    def _create_outlet(self) -> Any:
        info = StreamInfo(
            "ADS1298_EEG",
            "EEG",
            self._num_channels,
            float(self._sample_rate),
            "float32",
            "ads1298_rev13",
        )
        try:
            chns = info.desc().append_child("channels")
            for idx in range(self._num_channels):
                label = (
                    self._channel_names[idx]
                    if idx < len(self._channel_names)
                    else f"CH{idx + 1}"
                )
                ch = chns.append_child("channel")
                ch.append_child_value("label", str(label))
                ch.append_child_value("unit", "microvolts")
                ch.append_child_value("type", "EEG")
        except Exception:
            pass
        return StreamOutlet(info)

    def set_enabled(self, enable: bool) -> bool:
        if not enable or not self.available:
            with self._lock:
                self._gen += 1
                self.enabled = False
                self.last_error = ""
                old_outlet, self._outlet = self._outlet, None
            del old_outlet  # drop outside lock so DSP/UI threads do not contend on teardown
            return False

        with self._lock:
            self._gen += 1
            gen = self._gen
            if self._outlet is not None:
                self.enabled = True
                self.last_error = ""
                return True

        # Construct StreamOutlet outside _lock so push_chunk() never stalls during network init.
        new_outlet = self._create_outlet()
        with self._lock:
            if self._gen != gen:
                # A concurrent set_enabled(False) / stop() intervened while _create_outlet() ran.
                discard = new_outlet
                enabled = self.enabled
            else:
                if self._outlet is None:
                    self._outlet = new_outlet
                    discard = None
                else:
                    discard = new_outlet
                self.enabled = True
                self.last_error = ""
                enabled = True
        del discard
        return enabled

    def push_chunk(self, chunk_uv: np.ndarray) -> None:
        arr = np.asarray(chunk_uv, dtype=np.float32)
        if arr.size == 0:
            return
        if arr.ndim == 1:
            if arr.size != self._num_channels:
                raise ValueError(f"expected {self._num_channels} channels, got {arr.size}")
            arr = arr.reshape(1, self._num_channels)
        elif arr.ndim != 2 or arr.shape[1] != self._num_channels:
            raise ValueError(f"expected (n, {self._num_channels}) chunk, got {arr.shape}")
        with self._lock:
            enabled = self.enabled
            outlet = self._outlet
        if enabled and outlet is not None:
            try:
                outlet.push_chunk(arr.tolist())
            except Exception as exc:
                discard = None
                with self._lock:
                    self.last_error = f"LSL push failed: {exc}"
                    if self._outlet is outlet:
                        self.enabled = False
                        self._outlet = None
                        discard = outlet
                del discard
