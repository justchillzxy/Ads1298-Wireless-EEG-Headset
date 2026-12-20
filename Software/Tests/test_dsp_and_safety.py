import inspect

import numpy as np
import pytest
from scipy import signal

import core.dsp as dsp_module
from config import (
    ADS1298_MAX_COUNT,
    ADS1298_VALID_GAINS,
    BLINK_PEAK_THRESHOLD_UV,
    CHANNEL_NAMES,
    EMG_BETA_RATIO_CEILING,
    FRONTAL_CHANNELS,
    MOTOR_LEFT,
    MOTOR_RIGHT,
    NUM_CHANNELS,
    STATE_FOCUS,
    STATE_REST,
    compute_uv_per_count,
)
from core.classifier import BCIClassifier
from core.dsp import DSPProcessor
from core.engine import CoreEngine
from core.safety_gate import STATUS_FAULT, STATUS_GOOD, STATUS_WARN, SafetyGate


def _test_signal(fs: int, n: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    x = np.empty((n, NUM_CHANNELS))
    for ch in range(NUM_CHANNELS):
        x[:, ch] = (
            20 * np.sin(2 * np.pi * (8 + ch) * t)
            + 35 * np.sin(2 * np.pi * 50 * t)
            + rng.normal(0, 3, n)
            + 8000.0 * (ch - 3.5)
        )
    return x


def test_compute_uv_per_count_strict_validation():
    for g in ADS1298_VALID_GAINS:
        assert compute_uv_per_count(2.4, g) > 0.0
    for bad_vref, bad_gain in (
        (True, 12),
        (2.4, True),
        (0.0, 12),
        (-2.4, 12),
        (float("nan"), 12),
        (float("inf"), 12),
        (2.4, 0),
        (2.4, 5),
        (2.4, 16),
    ):
        with pytest.raises(ValueError):
            compute_uv_per_count(bad_vref, bad_gain)  # type: ignore[arg-type]


def test_rev13_channel_order_and_custom_partial_montage():
    assert isinstance(CHANNEL_NAMES, tuple)
    assert CHANNEL_NAMES == ("O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1")
    assert BLINK_PEAK_THRESHOLD_UV == 60.0

    # Partial custom montages containing F3/F4 without C3/C4/posterior channels must not crash.
    dsp_2ch = DSPProcessor(sample_rate=250, num_channels=2, channel_names=("F3", "F4"))
    out_2ch = dsp_2ch.process_chunk(np.zeros((250, 2)))
    feats_2ch = dsp_2ch.extract_features(out_2ch)
    assert feats_2ch.feature_vector.shape == (2 * 4 + 3,)

    dsp = DSPProcessor(sample_rate=250)
    t = np.arange(250) / 250.0

    frontal_pulse = np.zeros((250, NUM_CHANNELS))
    for name in FRONTAL_CHANNELS:
        frontal_pulse[-60:, CHANNEL_NAMES.index(name)] = 72.0 * np.sin(np.pi * np.linspace(0, 1, 60)) ** 2
    feats_60 = dsp.extract_features(frontal_pulse)
    assert feats_60.blink_peak_uv > 65.0 and feats_60.blink_detected is True

    dsp.set_blink_threshold_uv(110.0)
    assert dsp.extract_features(frontal_pulse).blink_detected is False

    occipital_pulse = np.zeros((250, NUM_CHANNELS))
    for name in ("O1", "O2"):
        occipital_pulse[-60:, CHANNEL_NAMES.index(name)] = 150.0 * np.sin(np.pi * np.linspace(0, 1, 60)) ** 2
    assert dsp.extract_blink_peak(occipital_pulse) == pytest.approx(0.0)

    left_mi = np.tile((5.0 * np.sin(2 * np.pi * 10 * t))[:, None], (1, NUM_CHANNELS))
    left_mi[:, CHANNEL_NAMES.index(MOTOR_LEFT)] = 35.0 * np.sin(2 * np.pi * 12 * t)
    left_mi[:, CHANNEL_NAMES.index(MOTOR_RIGHT)] = 2.0 * np.sin(2 * np.pi * 12 * t)
    assert dsp.extract_features(left_mi).lateralization_index > 0.5

    right_mi = np.tile((5.0 * np.sin(2 * np.pi * 10 * t))[:, None], (1, NUM_CHANNELS))
    right_mi[:, CHANNEL_NAMES.index(MOTOR_RIGHT)] = 35.0 * np.sin(2 * np.pi * 12 * t)
    right_mi[:, CHANNEL_NAMES.index(MOTOR_LEFT)] = 2.0 * np.sin(2 * np.pi * 12 * t)
    assert dsp.extract_features(right_mi).lateralization_index < -0.5


@pytest.mark.parametrize("fs", [250, 500])
def test_broadband_jaw_emg_through_process_chunk_suppresses_focus(fs: int):
    dsp = DSPProcessor(sample_rate=fs)
    clf = BCIClassifier(smoothing_window=1)
    t = np.arange(fs * 2) / float(fs)

    # Clean 20 Hz beta filtered through process_chunk() -> STATE_FOCUS.
    clean_beta = np.tile((2.0 * np.sin(2 * np.pi * 10 * t))[:, None], (1, NUM_CHANNELS))
    for name in (*FRONTAL_CHANNELS, MOTOR_LEFT, MOTOR_RIGHT):
        clean_beta[:, CHANNEL_NAMES.index(name)] = 18.0 * np.sin(2 * np.pi * 20 * t)
    filt_clean = dsp.process_chunk(clean_beta)[-fs:]
    feats_clean = dsp.extract_features(filt_clean)
    assert feats_clean.emg_ratio < EMG_BETA_RATIO_CEILING
    assert clf.predict(feats_clean, safety_ok=True).state == STATE_FOCUS

    # Broadband white-noise jaw/frontalis muscle burst passed THROUGH 1-40 Hz Butterworth -> REST.
    dsp.reset_state()
    rng = np.random.default_rng(2026)
    jaw_noise = np.tile((2.0 * np.sin(2 * np.pi * 10 * t))[:, None], (1, NUM_CHANNELS))
    for name in (*FRONTAL_CHANNELS, MOTOR_LEFT, MOTOR_RIGHT):
        jaw_noise[:, CHANNEL_NAMES.index(name)] = rng.normal(0.0, 22.0, size=t.size)
    filt_jaw = dsp.process_chunk(jaw_noise)[-fs:]
    feats_jaw = dsp.extract_features(filt_jaw)
    assert feats_jaw.focus_index >= clf.focus_threshold
    assert feats_jaw.emg_ratio > EMG_BETA_RATIO_CEILING
    assert clf.predict(feats_jaw, safety_ok=True).state == STATE_REST

    # Two-stage process_chunk_with_pre() retains 55-95 Hz facial/jaw EMG while attenuating it out of 1-40 Hz EEG.
    dsp.reset_state()
    emg_high_burst = np.tile((2.0 * np.sin(2 * np.pi * 10 * t))[:, None], (1, NUM_CHANNELS))
    for name in (*FRONTAL_CHANNELS, MOTOR_LEFT, MOTOR_RIGHT):
        emg_high_burst[:, CHANNEL_NAMES.index(name)] = (
            18.0 * np.sin(2 * np.pi * 20 * t)
            + 26.0 * np.sin(2 * np.pi * 68 * t)
            + 22.0 * np.sin(2 * np.pi * 82 * t)
        )
    filt_hi, pre_hi = dsp.process_chunk_with_pre(emg_high_burst)
    feats_no_pre = dsp.extract_features(filt_hi[-fs:])
    feats_with_pre = dsp.extract_features(filt_hi[-fs:], pre_window=pre_hi[-fs:])
    assert feats_no_pre.emg_ratio < EMG_BETA_RATIO_CEILING  # 40 Hz LPF hid the 68/82 Hz muscle burst
    assert feats_with_pre.emg_ratio > EMG_BETA_RATIO_CEILING
    assert clf.predict(feats_with_pre, safety_ok=True).state == STATE_REST


def test_live_dsp_never_uses_filtfilt():
    assert "filtfilt" not in inspect.getsource(dsp_module)


def test_nan_inf_chunk_does_not_poison_sosfilt_state():
    dsp = DSPProcessor(sample_rate=250)
    clean = _test_signal(250, 125, seed=7)
    dsp.process_chunk(clean)

    corrupt = clean.copy()
    corrupt[10, 0] = float("nan")
    corrupt[20, 3] = float("inf")
    corrupt[30, 5] = float("-inf")
    out_corrupt = dsp.process_chunk(corrupt)
    assert np.all(np.isfinite(out_corrupt))
    assert dsp.zi is not None and np.all(np.isfinite(dsp.zi))

    out_after = dsp.process_chunk(clean)
    assert np.all(np.isfinite(out_after))
    assert np.std(out_after[:, 0]) > 1.0

    # Single NaN on a +25 mV (+25,000 uV) DC offset channel must fill with channel mean, not 0.0 (-25 mV step).
    dsp_dc = DSPProcessor(sample_rate=250)
    t_dc = np.arange(250) / 250.0
    steady_25mv = np.full((250, NUM_CHANNELS), 25000.0) + (8.0 * np.sin(2 * np.pi * 10.0 * t_dc))[:, None]
    dsp_dc.process_chunk(steady_25mv)

    t_next = (250 + np.arange(25)) / 250.0
    chunk_with_nan = np.full((25, NUM_CHANNELS), 25000.0) + (8.0 * np.sin(2 * np.pi * 10.0 * t_next))[:, None]
    chunk_with_nan[12, 0] = float("nan")
    out_nan_dc = dsp_dc.process_chunk(chunk_with_nan)
    assert np.all(np.isfinite(out_nan_dc))
    assert float(np.abs(out_nan_dc[:, 0]).max()) < 30.0


def test_psd_band_weights_distinguish_n250_vs_n251():
    dsp = DSPProcessor(sample_rate=250)
    f250 = np.fft.rfftfreq(250, d=1.0 / 250.0)
    f251 = np.fft.rfftfreq(251, d=1.0 / 250.0)
    assert f250.size == f251.size == 126

    w250 = dsp._weights_for(f250)
    w251 = dsp._weights_for(f251)
    assert len(dsp._band_weights) == 2
    assert not np.allclose(w250, w251)


@pytest.mark.parametrize("fs", [250, 500])
def test_chunked_filtering_matches_single_pass(fs):
    x = _test_signal(fs, fs * 3)
    dsp = DSPProcessor(sample_rate=fs)
    zi0 = dsp._zi_step[:, :, None] * x[0][None, None, :]
    expected, _ = signal.sosfilt(dsp.sos, x, axis=0, zi=zi0)

    sizes = [1, 5, 17, 3, 64, 5, 5, 29, 100, 7, 12]
    sizes.append(x.shape[0] - sum(sizes))
    out, pos = [], 0
    for size in sizes:
        out.append(dsp.process_chunk(x[pos : pos + size]))
        pos += size
    np.testing.assert_allclose(np.vstack(out), expected, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("fs", [250, 500])
def test_dc_offset_does_not_ring_at_startup(fs):
    t = np.arange(fs) / fs
    x = np.full((fs, NUM_CHANNELS), 25000.0) + 10 * np.sin(2 * np.pi * 10 * t)[:, None]
    out = DSPProcessor(sample_rate=fs).process_chunk(x)
    assert np.abs(out).max() < 30.0


@pytest.mark.parametrize("fs", [250, 500])
def test_notch_attenuates_50hz_and_keeps_alpha(fs):
    t = np.arange(fs * 4) / fs
    alpha = 25 * np.sin(2 * np.pi * 10 * t)
    mains = 100 * np.sin(2 * np.pi * 50 * t)
    x = np.tile((alpha + mains)[:, None], (1, NUM_CHANNELS))
    y = DSPProcessor(sample_rate=fs).process_chunk(x)

    f, p_in = signal.welch(x[fs:, 0], fs=fs, nperseg=fs)
    _, p_out = signal.welch(y[fs:, 0], fs=fs, nperseg=fs)
    i50 = int(np.argmin(np.abs(f - 50)))
    i10 = int(np.argmin(np.abs(f - 10)))
    attenuation = 10 * np.log10(p_in[i50] / p_out[i50])
    passband = abs(10 * np.log10(p_out[i10] / p_in[i10]))
    assert attenuation > 25.0, f"{attenuation:.1f} dB at 50 Hz"
    assert passband < 1.5, f"{passband:.2f} dB change at 10 Hz"


@pytest.mark.parametrize("fs", [250, 500])
def test_engine_tick_under_2ms(fs):
    engine = CoreEngine(sample_rate=fs)
    sim, buf = engine.acquisition.simulator, engine.acquisition.buffer
    batch = max(5, fs // 50)
    for _ in range(80):
        buf.append_batch(sim.generate_frames(batch))
        engine.process_once()
    timings = []
    for _ in range(150):
        buf.append_batch(sim.generate_frames(batch))
        timings.append(engine.process_once().dsp_latency_ms)
    assert np.median(timings) < 2.0, f"median tick {np.median(timings):.2f} ms"


def test_detrending_dry_electrode_50hz_flatline_rail_and_nonfinite_diagnostics():
    fs = 250
    t = np.arange(fs // 2) / fs
    gate = SafetyGate(sample_rate=fs)

    # Short windows (< 16 samples) and default idle_report() must fail closed (safety_ok=False, STATUS_WARN).
    rep_empty = gate.evaluate(np.zeros((0, NUM_CHANNELS)))
    rep_short = gate.evaluate(np.zeros((15, NUM_CHANNELS)))
    assert rep_empty.safety_ok is False and rep_empty.overall_status == STATUS_WARN
    assert rep_short.safety_ok is False and rep_short.overall_status == STATUS_WARN
    assert gate.idle_report("manual", safety_ok=True).safety_ok is True

    # Wrong channel count, mismatched counts shape, or mismatched active_channels length raises ValueError.
    with pytest.raises(ValueError):
        SafetyGate(sample_rate=fs, active_channels=[True, False])
    with pytest.raises(ValueError):
        gate.evaluate(np.zeros((64, 4)))
    with pytest.raises(ValueError):
        gate.evaluate(np.zeros((64, NUM_CHANNELS)), raw_window_counts=np.zeros((64, 4), dtype=np.int32))

    # 20 uV peak EEG + +25 mV DC offset + 1.5 mV/s (1500 uV/s) linear skin drift -> STATUS_GOOD.
    drift_uv = (1500.0 * t)[:, None]
    clean_with_drift = np.tile((20.0 * np.sin(2 * np.pi * 10.0 * t))[:, None], (1, NUM_CHANNELS)) + 25000.0 + drift_uv
    u_unit, *_ = gate._spectral_setup(clean_with_drift.shape[0])
    centered = clean_with_drift - np.mean(clean_with_drift, axis=0, keepdims=True)
    np.testing.assert_allclose(
        centered - u_unit @ (u_unit.T @ centered),
        signal.detrend(clean_with_drift, axis=0, type="linear"),
        atol=1e-11,
    )
    report = gate.evaluate(clean_with_drift)
    assert report.safety_ok and report.overall_status == STATUS_GOOD
    assert all(ch.status == STATUS_GOOD and ch.rms_uv == pytest.approx(14.14, abs=0.6) for ch in report.channels)

    # Clean 15 uV RMS EEG + modest 12 uV RMS 50 Hz pickup (< 50% ratio) -> STATUS_GOOD; 17 uV RMS -> WARN (safe).
    eeg_15 = np.sqrt(2.0) * 15.0 * np.sin(2 * np.pi * 10.0 * t)
    mains_12 = np.sqrt(2.0) * 12.0 * np.sin(2 * np.pi * 50.0 * t)
    modest_50hz = np.tile((eeg_15 + mains_12)[:, None], (1, NUM_CHANNELS)) + 15000.0
    rep_modest = gate.evaluate(modest_50hz)
    assert rep_modest.safety_ok and rep_modest.overall_status == STATUS_GOOD

    mains_17 = np.sqrt(2.0) * 17.0 * np.sin(2 * np.pi * 50.0 * t)
    warn_50hz = np.tile((eeg_15 + mains_17)[:, None], (1, NUM_CHANNELS)) + 15000.0
    rep_warn = gate.evaluate(warn_50hz)
    assert rep_warn.safety_ok and rep_warn.overall_status == STATUS_WARN

    # Dead SPI (all-zero) and shorted/stuck-constant DC channels trip flatline/short FAULT.
    zero_win = clean_with_drift.copy()
    zero_win[:, 0] = 0.0
    zero_win[:, 2] = 18500.0
    rep_flat = gate.evaluate(zero_win)
    assert not rep_flat.safety_ok
    assert rep_flat.channels[0].status == STATUS_FAULT and "flatline/short" in rep_flat.channels[0].reason
    assert rep_flat.channels[2].status == STATUS_FAULT and "flatline/short" in rep_flat.channels[2].reason

    # Single-sample crossing of rail_uv_threshold / rail_count_threshold is debounced consistently.
    near_rail = np.tile((20.0 * np.sin(2 * np.pi * 10.0 * t))[:, None], (1, NUM_CHANNELS)) + 189950.0
    near_rail[0, 0] = 190050.0
    rep_one_uv = gate.evaluate(near_rail)
    assert rep_one_uv.safety_ok and not rep_one_uv.channels[0].is_railed

    one_spike_cnt = np.zeros(clean_with_drift.shape, dtype=np.int32)
    one_spike_cnt[0, 0] = ADS1298_MAX_COUNT
    rep_one_cnt = gate.evaluate(clean_with_drift, raw_window_counts=one_spike_cnt)
    assert rep_one_cnt.safety_ok and not rep_one_cnt.channels[0].is_railed

    # Low-amplitude 50 Hz pickup (< MAINS_ABS_FAULT_UV = 35 uV RMS) with >75% ratio warns without false-faulting.
    quiet_eeg = np.sqrt(2.0) * 2.0 * np.sin(2 * np.pi * 10.0 * t)
    low_abs_50hz = np.sqrt(2.0) * 22.0 * np.sin(2 * np.pi * 50.0 * t)
    quiet_mains_win = np.tile((quiet_eeg + low_abs_50hz)[:, None], (1, NUM_CHANNELS)) + 15000.0
    rep_low_abs = gate.evaluate(quiet_mains_win)
    assert rep_low_abs.safety_ok and rep_low_abs.overall_status == STATUS_WARN
    assert all(ch.mains_50hz_ratio >= 0.75 for ch in rep_low_abs.channels)

    # Heavy 50 Hz AC pickup (>= 75% ratio AND >= 35 uV RMS) on C3 -> FAULT.
    c3_idx = CHANNEL_NAMES.index(MOTOR_LEFT)
    loose = clean_with_drift.copy()
    loose[:, c3_idx] += 140.0 * np.sin(2 * np.pi * 50.0 * t)
    report_loose = gate.evaluate(loose)
    assert not report_loose.safety_ok
    assert report_loose.overall_status == STATUS_FAULT
    assert report_loose.fault_channels == [MOTOR_LEFT]
    assert report_loose.channels[c3_idx].mains_50hz_ratio >= 0.80

    # Sustained ADC rail saturation -> FAULT with is_railed=True.
    f3_idx = CHANNEL_NAMES.index(FRONTAL_CHANNELS[0])
    railed_uv = clean_with_drift.copy()
    railed_uv[:, f3_idx] = 196000.0
    report_rail_uv = gate.evaluate(railed_uv)
    assert not report_rail_uv.safety_ok
    assert report_rail_uv.channels[f3_idx].is_railed and report_rail_uv.channels[f3_idx].status == STATUS_FAULT

    counts = np.zeros(clean_with_drift.shape, dtype=np.int32)
    counts[:, 0] = ADS1298_MAX_COUNT
    report_rail_cnt = gate.evaluate(clean_with_drift, raw_window_counts=counts)
    assert not report_rail_cnt.safety_ok
    assert report_rail_cnt.channels[0].is_railed and report_rail_cnt.channels[0].status == STATUS_FAULT

    # Non-finite sample (NaN) reports "non-finite" rather than misreporting "rail".
    nan_win = clean_with_drift.copy()
    nan_win[5, 1] = float("nan")
    report_nan = gate.evaluate(nan_win)
    assert not report_nan.safety_ok
    assert report_nan.channels[1].status == STATUS_FAULT
    assert report_nan.channels[1].is_railed is False
    assert "non-finite" in report_nan.channels[1].reason


def test_inactive_channel_cannot_fault():
    fs = 250
    t = np.arange(fs // 2) / fs
    active = [True] * NUM_CHANNELS
    active[5] = False
    x = np.tile((20 * np.sin(2 * np.pi * 10 * t))[:, None], (1, NUM_CHANNELS))
    x[:, 5] += 400 * np.sin(2 * np.pi * 50 * t)
    assert SafetyGate(sample_rate=fs, active_channels=active).evaluate(x).safety_ok
