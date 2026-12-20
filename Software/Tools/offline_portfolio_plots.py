"""Report figures from a recorded session CSV (offline only, never imported by the live code).

    python tools/offline_portfolio_plots.py --csv recordings/bci_session_X.csv --outdir figures

Writes three 300 DPI PNGs: raw vs filtered PSD, a spectrogram of one channel,
and band power over time.
"""

import argparse
import csv
import os
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import CHANNEL_NAMES, DEFAULT_SAMPLE_RATE_HZ, EEG_BANDS, FRONTAL_CHANNELS  # noqa: E402

BAND_COLORS: Dict[str, str] = {
    "delta": "#64748B",
    "theta": "#0EA5E9",
    "alpha": "#10B981",
    "beta": "#8B5CF6",
    "emg_guard": "#F59E0B",
    "emg_high": "#EF4444",
}

BAND_LABELS: Dict[str, str] = {
    "delta": "Delta (1-4 Hz)",
    "theta": "Theta (4-8 Hz)",
    "alpha": "Alpha (8-13 Hz)",
    "beta": "Beta (13-30 Hz)",
    "emg_guard": "EMG Guard (30-40 Hz)",
    "emg_high": "EMG High (55-95 Hz)",
}

SHORT_BAND_LABELS: Dict[str, str] = {
    "delta": "Delta",
    "theta": "Theta",
    "alpha": "Alpha",
    "beta": "Beta",
    "emg_guard": "EMG 30-40",
    "emg_high": "EMG 55-95",
}


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from exc
    if val <= 0:
        raise argparse.ArgumentTypeError(f"sample rate must be > 0, got {val}")
    return val


def load_recorded_csv(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """Returns (time_s, raw_uv, filt_uv, channel_names, states)."""
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        raw_cols = [c for c in fields if c.startswith("raw_") and c.endswith("_uv")]
        filt_cols = [c for c in fields if c.startswith("filt_") and c.endswith("_uv")]
        if not raw_cols or not filt_cols:
            raise ValueError(f"missing raw_*_uv or filt_*_uv columns in {path}")
        if len(raw_cols) != len(filt_cols):
            raise ValueError(f"mismatched raw ({len(raw_cols)}) vs filt ({len(filt_cols)}) columns in {path}")
        names = [c[4:-3] for c in raw_cols] or list(CHANNEL_NAMES)
        ts, raw, filt, states = [], [], [], []
        for row in reader:
            ts.append(int(row["timestamp_us"]))
            raw.append([float(row[c]) for c in raw_cols])
            filt.append([float(row[c]) for c in filt_cols])
            states.append(row.get("active_state", ""))
    if not raw:
        raise ValueError(f"no samples in {path}")

    # timestamp_us is the ESP32's uint32 micros(), which wraps every ~71.6 minutes.
    ts_arr = np.asarray(ts, dtype=np.int64)
    if ts_arr.size > 1:
        wraps = np.concatenate([[0], np.cumsum(np.diff(ts_arr) < -(1 << 31))])
    else:
        wraps = np.zeros(1, dtype=np.int64)
    t = (ts_arr + wraps * (1 << 32) - ts_arr[0]) * 1e-6
    return t, np.asarray(raw, dtype=np.float64), np.asarray(filt, dtype=np.float64), names, states


def _psd_figure(raw: np.ndarray, filt: np.ndarray, names: List[str], fs: float, path: str) -> None:
    nperseg = max(1, min(raw.shape[0], int(2 * fs)))
    f, p_raw = signal.welch(raw, fs=fs, nperseg=nperseg, axis=0)
    _, p_filt = signal.welch(filt, fs=fs, nperseg=nperseg, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for i, name in enumerate(names):
        ax1.semilogy(f, np.maximum(p_raw[:, i], 1e-6), label=name, alpha=0.85)
        ax2.semilogy(f, np.maximum(p_filt[:, i], 1e-6), label=name, alpha=0.85)
    for ax, title in ((ax1, "Raw"), (ax2, "Filtered (50 Hz notch, 1-40 Hz band-pass)")):
        ax.axvline(50.0, color="#DC2626", linestyle="--", linewidth=1.0)
        ax.set_xlim(0.5, min(65.0, fs / 2))
        ax.set_xlabel("Frequency (Hz)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
    ax1.set_ylabel("PSD (uV^2/Hz)")
    ax2.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _spectrogram_figure(x: np.ndarray, name: str, fs: float, path: str) -> None:
    nperseg = max(1, min(max(32, int(fs)), x.size))
    noverlap = min(nperseg - 1, int(nperseg * 0.75)) if nperseg > 1 else 0
    f, t, sxx = signal.spectrogram(x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap)
    keep = f <= 45.0
    db = 10 * np.log10(np.maximum(sxx[keep], 1e-8))

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    if t.size >= 2 and db.shape[0] >= 2:
        mesh = ax.pcolormesh(t, f[keep], db, shading="gouraud", cmap="viridis")
        fig.colorbar(mesh, ax=ax, label="dB re 1 uV^2/Hz")
    elif db.ndim == 2 and db.shape[1] >= 1:
        ax.plot(f[keep], db[:, 0])
    ax.set_title(f"Spectrogram, {name}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _bandpower_figure(
    filt: np.ndarray,
    fs: float,
    path: str,
    t_sec: Optional[np.ndarray] = None,
    raw: Optional[np.ndarray] = None,
) -> None:
    win = max(1, min(int(fs), filt.shape[0]))
    step = max(1, win // 4)
    times: List[float] = []
    series: Dict[str, List[float]] = {band: [] for band in EEG_BANDS}
    use_t = t_sec is not None and t_sec.shape[0] == filt.shape[0]
    has_raw = raw is not None and raw.shape == filt.shape
    for start in range(0, filt.shape[0] - win + 1, step):
        f, p_filt = signal.welch(filt[start : start + win], fs=fs, nperseg=win, axis=0)
        mean_psd_filt = p_filt.mean(axis=1)
        mean_psd_raw: Optional[np.ndarray] = None
        if has_raw and raw is not None:
            _, p_raw = signal.welch(raw[start : start + win], fs=fs, nperseg=win, axis=0)
            mean_psd_raw = p_raw.mean(axis=1)
        df = float(f[1] - f[0]) if f.size > 1 else 1.0
        if use_t and t_sec is not None:
            mid_idx = min(filt.shape[0] - 1, start + win // 2)
            times.append(float(t_sec[mid_idx]))
        else:
            times.append((start + win / 2) / fs)
        for band, (lo, hi) in EEG_BANDS.items():
            src_psd = mean_psd_raw if (band == "emg_high" and mean_psd_raw is not None) else mean_psd_filt
            series[band].append(max(float(src_psd[(f >= lo) & (f < hi)].sum() * df), 1e-6))

    fig, (ax_t, ax_b) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [2.2, 1.15]})
    for band, values in series.items():
        color = BAND_COLORS.get(band, "#64748B")
        label = BAND_LABELS.get(band, band.replace("_", " ").title())
        ax_t.plot(times, values, label=label, color=color, linewidth=1.8)
    ax_t.set_title("Band power, mean of 8 channels")
    ax_t.set_xlabel("Time (s)")
    ax_t.set_ylabel("uV^2")
    ax_t.grid(True, alpha=0.3)
    ax_t.legend(fontsize=8)

    bar_labels = [SHORT_BAND_LABELS.get(b, b.capitalize()) for b in EEG_BANDS]
    ax_b.bar(
        bar_labels,
        [float(np.mean(series[b])) for b in EEG_BANDS],
        color=[BAND_COLORS.get(b, "#64748B") for b in EEG_BANDS],
    )
    ax_b.tick_params(axis="x", labelsize=8)
    ax_b.set_title("Session mean")
    ax_b.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def generate_portfolio_plots(
    csv_path: str,
    output_dir: str,
    sample_rate: int = DEFAULT_SAMPLE_RATE_HZ,
    target_channel: str = FRONTAL_CHANNELS[0],
) -> List[str]:
    if int(sample_rate) <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    os.makedirs(output_dir, exist_ok=True)
    t_sec, raw, filt, names, _ = load_recorded_csv(csv_path)
    fs = float(sample_rate)
    ch = names.index(target_channel) if target_channel in names else 0

    paths = [
        os.path.join(output_dir, "portfolio_psd_300dpi.png"),
        os.path.join(output_dir, "portfolio_spectrogram_300dpi.png"),
        os.path.join(output_dir, "portfolio_bandpowers_300dpi.png"),
    ]
    _psd_figure(raw, filt, names, fs, paths[0])
    _spectrogram_figure(filt[:, ch], names[ch], fs, paths[1])
    _bandpower_figure(filt, fs, paths[2], t_sec=t_sec, raw=raw)
    return paths


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="300 DPI report figures from a session CSV")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--outdir", default="portfolio_figures")
    parser.add_argument("--fs", type=_positive_int, default=DEFAULT_SAMPLE_RATE_HZ)
    parser.add_argument("--channel", default=FRONTAL_CHANNELS[0], help="channel for the spectrogram")
    args = parser.parse_args(argv)
    for path in generate_portfolio_plots(args.csv, args.outdir, args.fs, args.channel):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
