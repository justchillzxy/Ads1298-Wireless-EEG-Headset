"""Causal real-time filtering and feature extraction.

Only scipy.signal.sosfilt with carried-over state is used here; zero-phase
filtering needs future samples and has no place in the live loop.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

from config import (
    BANDPASS_HIGH_HZ,
    BANDPASS_LOW_HZ,
    BANDPASS_ORDER,
    BLINK_PEAK_THRESHOLD_UV,
    BLINK_PEAK_WINDOW_SECONDS,
    BLINK_THRESHOLD_MAX_UV,
    BLINK_THRESHOLD_MIN_UV,
    CHANNEL_NAMES,
    DEFAULT_SAMPLE_RATE_HZ,
    EEG_BANDS,
    FRONTAL_CHANNELS,
    MAINS_NOTCH_FREQ_HZ,
    MAINS_NOTCH_Q,
    MOTOR_LEFT,
    MOTOR_RIGHT,
    NUM_CHANNELS,
    POSTERIOR_CHANNELS,
)


@dataclass
class EEGFeatures:
    bandpowers: Dict[str, np.ndarray]  # band -> (n_ch,) integrated power uV^2
    freqs: np.ndarray
    psd: np.ndarray                    # (n_freqs, n_ch) uV^2/Hz
    blink_peak_uv: float               # mean of F3/F4 peak |amplitude|
    focus_index: float                 # frontal-central beta / (posterior alpha + frontal theta/2)
    lateralization_index: float        # (C3 - C4) / (C3 + C4), mu+beta power
    feature_vector: np.ndarray         # (4*n_ch + 3,) input for the LDA (35-D on 8 channels)
    blink_detected: bool = False
    emg_ratio: float = 0.0             # mean_psd(55-95 Hz pre-LPF, or 30-40 Hz) / mean_psd(13-30 Hz) in (uV^2/Hz)
    c3_mu_beta: float = 0.0            # raw C3 alpha+beta power (uV^2) for rest-baseline normalization
    c4_mu_beta: float = 0.0            # raw C4 alpha+beta power (uV^2) for rest-baseline normalization


class DSPProcessor:
    """50 Hz notch + 1-40 Hz Butterworth band-pass with persistent per-channel state."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE_HZ,
        num_channels: int = NUM_CHANNELS,
        notch_freq_hz: float = MAINS_NOTCH_FREQ_HZ,
        notch_q: float = MAINS_NOTCH_Q,
        bandpass_low_hz: float = BANDPASS_LOW_HZ,
        bandpass_high_hz: float = BANDPASS_HIGH_HZ,
        bandpass_order: int = BANDPASS_ORDER,
        channel_names: Sequence[str] = CHANNEL_NAMES,
        blink_threshold_uv: float = BLINK_PEAK_THRESHOLD_UV,
    ) -> None:
        if isinstance(sample_rate, bool) or sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
        if isinstance(num_channels, bool) or num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels!r}")
        self.sample_rate = int(sample_rate)
        self.num_channels = int(num_channels)
        self.channel_names = list(channel_names)
        self.blink_threshold_uv = max(
            BLINK_THRESHOLD_MIN_UV, min(BLINK_THRESHOLD_MAX_UV, float(blink_threshold_uv))
        )

        # Check full 10-20 montage first; fall back per anatomical group for custom partial montages.
        required_chs = {*FRONTAL_CHANNELS, MOTOR_LEFT, MOTOR_RIGHT, *POSTERIOR_CHANNELS}
        has_named_layout = len(self.channel_names) == self.num_channels
        if has_named_layout and required_chs.issubset(self.channel_names):
            self._frontal_idx = np.array([self.channel_names.index(ch) for ch in FRONTAL_CHANNELS], dtype=np.intp)
            self._c3_idx = self.channel_names.index(MOTOR_LEFT)
            self._c4_idx = self.channel_names.index(MOTOR_RIGHT)
            self._fc_idx = np.array(
                [self.channel_names.index(ch) for ch in (*FRONTAL_CHANNELS, MOTOR_LEFT, MOTOR_RIGHT)],
                dtype=np.intp,
            )
            self._post_idx = np.array([self.channel_names.index(ch) for ch in POSTERIOR_CHANNELS], dtype=np.intp)
        else:
            frontal_matches = (
                [self.channel_names.index(ch) for ch in FRONTAL_CHANNELS if ch in self.channel_names]
                if has_named_layout
                else []
            )
            self._frontal_idx = (
                np.array(frontal_matches, dtype=np.intp)
                if frontal_matches
                else np.arange(min(2, self.num_channels), dtype=np.intp)
            )
            self._c3_idx = (
                self.channel_names.index(MOTOR_LEFT)
                if (has_named_layout and MOTOR_LEFT in self.channel_names)
                else min(2, self.num_channels - 1)
            )
            self._c4_idx = (
                self.channel_names.index(MOTOR_RIGHT)
                if (has_named_layout and MOTOR_RIGHT in self.channel_names)
                else min(3, self.num_channels - 1)
            )
            fc_list: List[int] = list(int(i) for i in self._frontal_idx)
            for m_idx in (self._c3_idx, self._c4_idx):
                if has_named_layout and (
                    (m_idx == self._c3_idx and MOTOR_LEFT in self.channel_names)
                    or (m_idx == self._c4_idx and MOTOR_RIGHT in self.channel_names)
                ):
                    if m_idx not in fc_list:
                        fc_list.append(m_idx)
            if not has_named_layout:
                fc_list = list(range(min(4, self.num_channels)))
            self._fc_idx = np.array(fc_list, dtype=np.intp)
            post_matches = (
                [self.channel_names.index(ch) for ch in POSTERIOR_CHANNELS if ch in self.channel_names]
                if has_named_layout
                else []
            )
            self._post_idx = (
                np.array(post_matches, dtype=np.intp)
                if post_matches
                else np.arange(min(4, self.num_channels), self.num_channels, dtype=np.intp)
            )

        # Stage 1 (sos_pre): 50 Hz notch + 1 Hz high-pass retains 55-95 Hz facial/jaw EMG.
        # Stage 2 (sos_lpf): 40 Hz Butterworth low-pass yields clean 1-40 Hz EEG.
        b, a = signal.iirnotch(w0=notch_freq_hz, Q=notch_q, fs=float(self.sample_rate))
        self.notch_sos = signal.tf2sos(b, a)
        self.hp_sos = signal.butter(
            N=bandpass_order,
            Wn=bandpass_low_hz,
            btype="highpass",
            fs=float(self.sample_rate),
            output="sos",
        )
        self.lp_sos = signal.butter(
            N=bandpass_order,
            Wn=bandpass_high_hz,
            btype="lowpass",
            fs=float(self.sample_rate),
            output="sos",
        )
        self.bandpass_sos = np.vstack([self.hp_sos, self.lp_sos])
        self.sos_pre = np.vstack([self.notch_sos, self.hp_sos])
        self.sos_lpf = self.lp_sos
        self.sos = np.vstack([self.sos_pre, self.sos_lpf])
        self._n_pre_sections = int(self.sos_pre.shape[0])
        self._zi_step = signal.sosfilt_zi(self.sos)

        self._zi_pre: Optional[np.ndarray] = None
        self._zi_lpf: Optional[np.ndarray] = None
        self._last_dc: np.ndarray = np.zeros(self.num_channels, dtype=np.float64)
        self._windows: Dict[int, np.ndarray] = {}
        self._band_weights: Dict[Tuple[int, float], np.ndarray] = {}
        self._band_keys: Tuple[str, ...] = tuple(EEG_BANDS.keys())

    @property
    def zi(self) -> Optional[np.ndarray]:
        if self._zi_pre is None or self._zi_lpf is None:
            return None
        return np.vstack([self._zi_pre, self._zi_lpf])

    def set_blink_threshold_uv(self, threshold_uv: float) -> float:
        if isinstance(threshold_uv, (bool, np.bool_)):
            raise ValueError("blink_threshold_uv must be numeric, not bool")
        val = float(threshold_uv)
        if not np.isfinite(val):
            raise ValueError(f"blink_threshold_uv must be finite, got {threshold_uv!r}")
        self.blink_threshold_uv = max(BLINK_THRESHOLD_MIN_UV, min(BLINK_THRESHOLD_MAX_UV, val))
        return self.blink_threshold_uv

    def reset_state(self, seed_sample: Optional[np.ndarray] = None) -> None:
        if seed_sample is None:
            self._zi_pre = None
            self._zi_lpf = None
            self._last_dc = np.zeros(self.num_channels, dtype=np.float64)
            return
        seed = np.asarray(seed_sample, dtype=np.float64).reshape(self.num_channels)
        if not np.all(np.isfinite(seed)):
            seed = np.where(np.isfinite(seed), seed, self._last_dc)
        self._last_dc = seed.copy()
        zi_full = self._zi_step[:, :, np.newaxis] * seed[np.newaxis, np.newaxis, :]
        self._zi_pre = zi_full[: self._n_pre_sections].copy()
        self._zi_lpf = zi_full[self._n_pre_sections :].copy()

    def process_chunk_with_pre(self, raw_chunk_uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Filter raw uV chunk causally, returning (filtered_1_40_uv, pre_filtered_notched_hp1_uv)."""
        raw_in = np.asarray(raw_chunk_uv)
        if raw_in.dtype == np.bool_:
            raise ValueError("raw_chunk_uv must be numeric, not bool")
        arr = raw_in.astype(np.float64, copy=False)
        single = arr.ndim == 1
        if single:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self.num_channels:
            raise ValueError(f"expected (n, {self.num_channels}) samples, got {np.shape(raw_chunk_uv)}")
        if arr.shape[0] == 0:
            empty = np.empty((0, self.num_channels), dtype=np.float64)
            return empty, empty

        if not np.all(np.isfinite(arr)):
            arr = arr.copy()
            for ch in range(self.num_channels):
                col = arr[:, ch]
                finite_mask = np.isfinite(col)
                if not np.all(finite_mask):
                    good = col[finite_mask]
                    fill = float(np.mean(good)) if good.size else float(self._last_dc[ch])
                    col[~finite_mask] = fill
        self._last_dc = np.mean(arr, axis=0)
        if (
            self._zi_pre is None
            or self._zi_lpf is None
            or not np.all(np.isfinite(self._zi_pre))
            or not np.all(np.isfinite(self._zi_lpf))
        ):
            self.reset_state(arr[0])
        pre, self._zi_pre = signal.sosfilt(self.sos_pre, arr, axis=0, zi=self._zi_pre)
        out, self._zi_lpf = signal.sosfilt(self.sos_lpf, pre, axis=0, zi=self._zi_lpf)
        if single:
            return out[0], pre[0]
        return out, pre

    def process_chunk(self, raw_chunk_uv: np.ndarray) -> np.ndarray:
        out, _ = self.process_chunk_with_pre(raw_chunk_uv)
        return out

    def _hann(self, n: int) -> np.ndarray:
        win = self._windows.get(n)
        if win is None:
            win = np.hanning(n)
            self._windows[n] = win
        return win

    def compute_psd(self, window_uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(window_uv, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        n = arr.shape[0]
        fs = float(self.sample_rate)
        if n < 8:
            freqs = np.linspace(0.0, fs / 2.0, 5)
            return freqs, np.zeros((freqs.size, arr.shape[1]))

        if n > int(1.5 * self.sample_rate):
            nperseg = self.sample_rate
            return signal.welch(arr, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=0)

        win = self._hann(n)
        spec = np.fft.rfft((arr - arr.mean(axis=0)) * win[:, np.newaxis], axis=0)
        psd = (spec.real ** 2 + spec.imag ** 2) / (fs * float(np.dot(win, win)))
        psd[1 : n // 2 + (n % 2), :] *= 2.0
        return np.fft.rfftfreq(n, d=1.0 / fs), psd

    def _weights_for(self, freqs: np.ndarray) -> np.ndarray:
        df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
        key = (int(freqs.size), round(df, 6))
        weights = self._band_weights.get(key)
        if weights is None:
            weights = np.array(
                [((freqs >= lo) & (freqs < hi)) * df for lo, hi in EEG_BANDS.values()],
                dtype=np.float64,
            )
            self._band_weights[key] = weights
        return weights

    def compute_bandpowers(self, window_uv: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        freqs, psd = self.compute_psd(window_uv)
        powers = np.maximum(self._weights_for(freqs) @ psd, 1e-12)
        return dict(zip(EEG_BANDS.keys(), powers)), freqs, psd

    def extract_blink_peak(self, filtered_uv: np.ndarray, window_sec: float = BLINK_PEAK_WINDOW_SECONDS) -> float:
        arr = np.asarray(filtered_uv, dtype=np.float64)
        if arr.shape[0] == 0:
            return 0.0
        n = max(1, min(arr.shape[0], int(round(window_sec * self.sample_rate))))
        return float(np.abs(arr[-n:, self._frontal_idx]).max(axis=0).mean())

    def extract_features(
        self,
        filtered_uv: np.ndarray,
        pre_window: Optional[np.ndarray] = None,
    ) -> EEGFeatures:
        bp, freqs, psd = self.compute_bandpowers(filtered_uv)
        blink = self.extract_blink_peak(filtered_uv)
        delta, theta, alpha, beta = bp["delta"], bp["theta"], bp["alpha"], bp["beta"]

        post_alpha = alpha[self._post_idx].mean() if self._post_idx.size else alpha.mean()
        fc_theta = theta[self._fc_idx].mean()
        fc_beta = float(beta[self._fc_idx].mean())
        focus = float(fc_beta / max(float(post_alpha + 0.5 * fc_theta), 1e-6))

        # Prefer Stage-1 55-95 Hz EMG mean PSD above 50 Hz mains; fall back to 30-40 Hz if pre_window is omitted.
        beta_bw = max(EEG_BANDS["beta"][1] - EEG_BANDS["beta"][0], 1e-6)
        mean_beta_psd = max(fc_beta / beta_bw, 1e-6)
        emg_ratio: Optional[float] = None

        if pre_window is not None:
            pre_arr = np.asarray(pre_window, dtype=np.float64)
            emg_hi_lo, emg_hi_top = EEG_BANDS.get("emg_high", (55.0, 95.0))
            nyq_safe_hi = min(emg_hi_top, 0.48 * float(self.sample_rate))
            if (
                pre_arr.ndim == 2
                and pre_arr.shape[1] == self.num_channels
                and pre_arr.shape[0] >= 16
                and nyq_safe_hi > emg_hi_lo + 1.0
            ):
                pre_freqs, pre_psd = self.compute_psd(pre_arr)
                df_pre = float(pre_freqs[1] - pre_freqs[0]) if pre_freqs.size > 1 else 1.0
                hi_mask = (pre_freqs >= emg_hi_lo) & (pre_freqs < nyq_safe_hi)
                if np.any(hi_mask):
                    emg_high_power = np.maximum(pre_psd[hi_mask].sum(axis=0) * df_pre, 1e-12)
                    bp["emg_high"] = emg_high_power
                    emg_hi_bw = max(float(np.count_nonzero(hi_mask)) * df_pre, 1e-6)
                    fc_emg_high = float(emg_high_power[self._fc_idx].mean())
                    emg_ratio = float((fc_emg_high / emg_hi_bw) / mean_beta_psd)

        if emg_ratio is None:
            emg_bw = max(EEG_BANDS["emg_guard"][1] - EEG_BANDS["emg_guard"][0], 1e-6)
            fc_emg = float(bp["emg_guard"][self._fc_idx].mean()) if "emg_guard" in bp else 0.0
            emg_ratio = float((fc_emg / emg_bw) / mean_beta_psd)

        c3 = float(alpha[self._c3_idx] + beta[self._c3_idx])
        c4 = float(alpha[self._c4_idx] + beta[self._c4_idx])
        lat = float((c3 - c4) / max(c3 + c4, 1e-9))

        vector = np.concatenate(
            [np.log10(delta), np.log10(theta), np.log10(alpha), np.log10(beta), [blink / 100.0, focus, lat]]
        )
        return EEGFeatures(
            bandpowers=bp,
            freqs=freqs,
            psd=psd,
            blink_peak_uv=blink,
            focus_index=focus,
            lateralization_index=lat,
            feature_vector=vector,
            blink_detected=blink >= self.blink_threshold_uv,
            emg_ratio=emg_ratio,
            c3_mu_beta=c3,
            c4_mu_beta=c4,
        )
