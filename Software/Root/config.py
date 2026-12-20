"""Pipeline configuration. Units are Hz, seconds, microvolts and microseconds."""

import math
from typing import Dict, Sequence, Tuple

SUPPORTED_SAMPLE_RATES: Tuple[int, int] = (250, 500)
# Note: 500 SPS (--sample-rate 500) avoids ADS1298 sinc3 ~2-6.5 dB roll-off across 55-95 Hz EMG at 250 SPS.
DEFAULT_SAMPLE_RATE_HZ = 250
NUM_CHANNELS = 8

# Rev 1.3 PCB netlist order (J1.1..J1.8 -> ADS1298 IN1P..IN8P). Immutable tuple.
CHANNEL_NAMES: Tuple[str, ...] = ("O2", "P4", "C4", "F4", "F3", "C3", "P3", "O1")

FRONTAL_CHANNELS: Tuple[str, ...] = ("F3", "F4")
MOTOR_LEFT = "C3"
MOTOR_RIGHT = "C4"
POSTERIOR_CHANNELS: Tuple[str, ...] = ("P3", "P4", "O1", "O2")


def resolve_channel_indices(
    targets: Sequence[str], montage: Sequence[str] = CHANNEL_NAMES
) -> Tuple[int, ...]:
    return tuple(montage.index(name) for name in targets)


DEFAULT_FAULT_CHANNEL = CHANNEL_NAMES.index(FRONTAL_CHANNELS[0])

# ADS1298 front end. Must match firmware/esp32s3_ads1298_sender.ino:
#   CONFIG3 = 0xCC -> internal 2.4 V reference (VREF_4V=0, safe on 3 V AVDD)
#   CHnSET  = 0x60 -> PGA gain 12 (max gain on ADS1298)
#   TI datasheet LSB = V_REF / (Gain * 2^23), so -2^23 maps to -200,000.0 uV.
ADS1298_VALID_GAINS: Tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12)
ADS1298_VREF_VOLTS = 2.4
ADS1298_GAIN = 12
ADS1298_LSB_DIVISOR = 1 << 23      # 8,388,608
ADS1298_MAX_COUNT = (1 << 23) - 1  # +8,388,607
ADS1298_MIN_COUNT = -(1 << 23)     # -8,388,608


def compute_uv_per_count(vref_volts: float = ADS1298_VREF_VOLTS, gain: int = ADS1298_GAIN) -> float:
    if isinstance(vref_volts, bool) or isinstance(gain, bool):
        raise ValueError("vref_volts and gain must not be booleans")
    if not isinstance(vref_volts, (int, float)) or not math.isfinite(float(vref_volts)) or float(vref_volts) <= 0.0:
        raise ValueError(f"vref_volts must be finite and > 0, got {vref_volts!r}")
    if not isinstance(gain, int) or gain not in ADS1298_VALID_GAINS:
        raise ValueError(f"gain must be one of {ADS1298_VALID_GAINS}, got {gain!r}")
    return float(vref_volts) / (float(gain) * float(ADS1298_LSB_DIVISOR)) * 1e6


ADS1298_UV_PER_COUNT = compute_uv_per_count()
ADS1298_FULL_SCALE_UV = ADS1298_VREF_VOLTS / ADS1298_GAIN * 1e6  # 200,000.0 uV at 2.4 V / 12x

PROTOCOL_SYNC_BYTE_1 = 0xAA
PROTOCOL_SYNC_BYTE_2 = 0x55
PROTOCOL_FRAME_SIZE = 41
DEFAULT_UDP_BATCH_SAMPLES = 5

DEFAULT_EEG_UDP_HOST = "0.0.0.0"
DEFAULT_EEG_UDP_PORT = 8888
DEFAULT_EEG_SERIAL_PORT = "COM3"
DEFAULT_EEG_SERIAL_BAUD = 921600

RING_BUFFER_SECONDS = 8.5  # covers the 8 s oscilloscope sweep with margin

# DSP
MAINS_NOTCH_FREQ_HZ = 50.0  # India mains
MAINS_NOTCH_Q = 30.0
BANDPASS_LOW_HZ = 1.0
BANDPASS_HIGH_HZ = 40.0
BANDPASS_ORDER = 4

FEATURE_WINDOW_SECONDS = 1.0
BLINK_PEAK_WINDOW_SECONDS = 0.15
ENGINE_TICK_HZ = 50.0

EEG_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "emg_guard": (30.0, 40.0),  # 1-40 Hz fallback muscle guard band
    "emg_high": (55.0, 95.0),   # primary facial/jaw EMG band above 50 Hz mains
}
# Bandwidth-normalized mean PSD ratio: mean_psd(55-95 Hz pre-LPF, or 30-40 Hz fallback) / mean_psd(13-30 Hz) in (uV^2/Hz).
EMG_BETA_RATIO_CEILING = 0.55
EMG_RATIO_CEILING_MIN = 0.20
EMG_RATIO_CEILING_MAX = 1.50

# Contact quality / safety gate on raw (un-notched) data.
# Raw peak amplitude is checked only for ADC rail saturation; per-channel slow
# DC/drift is linearly detrended before computing AC RMS and 50 Hz mains metrics.
SAFETY_WINDOW_SECONDS = 0.5
RAIL_COUNT_FRACTION = 0.95
RAIL_COUNT_THRESHOLD = int(ADS1298_LSB_DIVISOR * RAIL_COUNT_FRACTION)
RAIL_UV_THRESHOLD = ADS1298_FULL_SCALE_UV * RAIL_COUNT_FRACTION
FLATLINE_MIN_RMS_UV = 0.25  # dead SPI / shorted input floor below ADS1298 ~0.5-1 uV noise

RMS_WARN_UV = 115.0   # detrended AC RMS uV warning level
RMS_FAULT_UV = 210.0  # detrended AC RMS uV fault ceiling

# Dry-electrode 50 Hz mains pickup thresholds (India 50 Hz mains):
# Fault requires BOTH mains ratio >= MAINS_RATIO_FAULT and 50 Hz RMS >= MAINS_ABS_FAULT_UV.
MAINS_RATIO_WARN = 0.50
MAINS_RATIO_FAULT = 0.75
MAINS_ABS_FAULT_UV = 35.0
MAINS_MIN_SIGNAL_RMS_UV = 3.0

SAFETY_RELEASE_HOLD_SEC = 1.0
STREAM_STALE_TIMEOUT_SEC = 0.5

# States
STATE_REST = "REST"
STATE_BLINK = "BLINK"
STATE_FOCUS = "FOCUS"
STATE_LEFT = "LEFT"
STATE_RIGHT = "RIGHT"
STATE_NEUTRAL_HOVER = "NEUTRAL_HOVER"

ALL_BCI_STATES: Tuple[str, ...] = (
    STATE_REST,
    STATE_BLINK,
    STATE_FOCUS,
    STATE_LEFT,
    STATE_RIGHT,
    STATE_NEUTRAL_HOVER,
)

# Voluntary blinks at F3/F4 behind the hairline are ~45-85 uV (30-50% smaller than Fp1/Fp2).
BLINK_PEAK_THRESHOLD_UV = 60.0
BLINK_THRESHOLD_MIN_UV = 40.0
BLINK_THRESHOLD_MAX_UV = 150.0
FOCUS_INDEX_THRESHOLD = 1.35
FOCUS_THRESHOLD_MIN = 0.50
FOCUS_THRESHOLD_MAX = 4.00
LATERALIZATION_THRESHOLD = 0.32  # (C3 - C4) / (C3 + C4) on mu+beta power
CLASSIFIER_SMOOTHING_WINDOW = 15
BLINK_HOLD_TICKS = 4
POST_BLINK_BLANK_TICKS = 42  # 0.84 s blankout at 50 Hz (0.15 s peak + 0.06 s hold + 0.84 s = 1.05 s > 1.00 s PSD window)
LDA_MIN_CONFIDENCE = 0.70    # hold STATE_REST below 70% posterior probability in LDA mode

# Flappy Bird
FLAPPY_UDP_HOST = "127.0.0.1"
FLAPPY_UDP_PORT = 5005
FLAPPY_COOLDOWN_SECONDS = 0.30

# Betaflight MSP_SET_RAW_RC. Channel order: roll, pitch, throttle, yaw, AUX1-4.
# Betaflight MUST use `set msp_override_channels_mask = 15` (Roll/Pitch/Throttle/Yaw only)
# so AUX1 (ARM) remains under hardware RC transmitter control.
DRONE_LOOP_HZ = 50.0
DRONE_RC_MIN_US = 1000
DRONE_RC_MAX_US = 2000
DRONE_RC_MID_US = 1500
DRONE_HOVER_THROTTLE_US = 1430  # baseline hover for a 3-inch 3S quad; tune per airframe
DRONE_HOVER_TRIM_US = 0         # 3S LiPo sag trim (-100..+150 us across 12.6 V -> 10.8 V)
DRONE_HOVER_TRIM_MIN_US = -100
DRONE_HOVER_TRIM_MAX_US = 150
DRONE_MAX_SLEW_US_PER_SEC = 450.0
DRONE_WATCHDOG_TIMEOUT_SEC = 0.50

DRONE_DISARM_RC: Tuple[int, ...] = (
    1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000
)

DRONE_NEUTRAL_HOVER_RC: Tuple[int, ...] = (
    1500, 1500, DRONE_HOVER_THROTTLE_US, 1500, 1000, 1000, 1000, 1000
)

DRONE_STATE_TARGETS_RC: Dict[str, Tuple[int, ...]] = {
    STATE_REST: DRONE_NEUTRAL_HOVER_RC,
    STATE_NEUTRAL_HOVER: DRONE_NEUTRAL_HOVER_RC,
    STATE_BLINK: DRONE_NEUTRAL_HOVER_RC,  # neutral throttle so blinks never hop altitude
    STATE_FOCUS: (1500, 1555, DRONE_HOVER_THROTTLE_US, 1500, 1000, 1000, 1000, 1000),
    STATE_LEFT: (1500, 1500, DRONE_HOVER_THROTTLE_US, 1440, 1000, 1000, 1000, 1000),
    STATE_RIGHT: (1500, 1500, DRONE_HOVER_THROTTLE_US, 1560, 1000, 1000, 1000, 1000),
}

DRONE_MSP_UDP_HOST = "127.0.0.1"
DRONE_MSP_UDP_PORT = 5761
DRONE_MSP_SERIAL_PORT = "COM4"
DRONE_MSP_SERIAL_BAUD = 115200

# Microbot swarm
MICROBOT_CAMERA_INDEX = 0
MICROBOT_SERIAL_PORT = "COM5"
MICROBOT_SERIAL_BAUD = 115200

# UI locked 1:1 to 50 Hz engine tick (20 ms interval, 5-sample UDP batch at 250 SPS)
UI_REFRESH_FPS = 50
UI_PLOT_WINDOW_SECONDS = 4.0
UI_TIMEBASE_OPTIONS_SEC: Tuple[float, ...] = (2.0, 4.0, 8.0)
