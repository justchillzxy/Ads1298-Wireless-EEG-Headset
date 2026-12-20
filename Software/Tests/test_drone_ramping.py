import threading
import time
from typing import List, Tuple

import numpy as np
import pytest

import adapters.drone_msp_adapter as drone_mod
from adapters.drone_msp_adapter import (
    DroneMSPAdapter,
    MSP_FRAME_SIZE,
    MSP_SET_RAW_RC,
    clamp_rc_values,
    pack_msp_set_raw_rc,
    unpack_msp_set_raw_rc,
)
import config as config_mod
from config import (
    DRONE_DISARM_RC,
    DRONE_HOVER_THROTTLE_US,
    DRONE_NEUTRAL_HOVER_RC,
    DRONE_RC_MAX_US,
    DRONE_RC_MIN_US,
    DRONE_STATE_TARGETS_RC,
    STATE_BLINK,
    STATE_FOCUS,
    STATE_LEFT,
    STATE_NEUTRAL_HOVER,
    STATE_REST,
    STATE_RIGHT,
)
from core import timing


def test_safe_aux_1000_yaw_only_and_3s_hover_defaults() -> None:
    assert DRONE_HOVER_THROTTLE_US == 1430
    assert DRONE_DISARM_RC == (1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000)
    assert DRONE_NEUTRAL_HOVER_RC[4:8] == (1000, 1000, 1000, 1000)
    for state, target in DRONE_STATE_TARGETS_RC.items():
        assert target[4:8] == (1000, 1000, 1000, 1000), f"{state} AUX channels must stay at 1000 us"
    assert DRONE_STATE_TARGETS_RC[STATE_BLINK][2] == DRONE_HOVER_THROTTLE_US
    assert DRONE_STATE_TARGETS_RC[STATE_LEFT][:4] == (1500, 1500, DRONE_HOVER_THROTTLE_US, 1440)
    assert DRONE_STATE_TARGETS_RC[STATE_RIGHT][:4] == (1500, 1500, DRONE_HOVER_THROTTLE_US, 1560)


def test_msp_frame_packing_checksum_clamping_bool_and_nan_guard() -> None:
    extreme = [-500, 999, 1000, 1500, 2000, 2001, 9999, 1430]
    clamped = clamp_rc_values(extreme)
    assert clamped == (1000, 1000, 1000, 1500, 2000, 2000, 2000, 1430)

    for bad_val in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            clamp_rc_values([1500, 1500, bad_val, 1500, 1000, 1000, 1000, 1000])  # type: ignore[list-item]

    pkt = pack_msp_set_raw_rc(extreme)
    assert len(pkt) == MSP_FRAME_SIZE == 22
    assert pkt[:3] == b"$M<" and pkt[3] == 16 and pkt[4] == MSP_SET_RAW_RC
    assert unpack_msp_set_raw_rc(pkt) == clamped

    corrupt = bytearray(pkt)
    corrupt[-1] ^= 0x01
    with pytest.raises(ValueError):
        unpack_msp_set_raw_rc(bytes(corrupt))


def test_prearm_flight_latch_nan_rejection_and_hover_trim_immediacy() -> None:
    # Strict constructor & target input validation (reject booleans and non-positive bauds).
    for bad_kwargs in (
        {"udp_port": True},
        {"udp_port": False},
        {"udp_port": 0},
        {"udp_port": 70000},
        {"serial_baud": 0},
        {"serial_baud": -115200},
        {"serial_baud": True},
    ):
        with pytest.raises(ValueError):
            DroneMSPAdapter(**bad_kwargs)  # type: ignore[arg-type]

    # Default require_flight_engage=False still boots & recovers at 1000 us idle until valid EEG arrives.
    default_drone = DroneMSPAdapter()
    assert default_drone.get_status()["flight_enabled"] is True
    assert default_drone.get_status()["prearm_idle"] is True
    assert tuple(default_drone.get_current_rc()) == DRONE_DISARM_RC

    default_drone.start()
    try:
        assert tuple(default_drone.get_current_rc()) == DRONE_DISARM_RC
        default_drone.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.95, metrics={})
        _, rc_ramp = default_drone.step_once(0.02)
        assert rc_ramp[2] > 1000 and default_drone.get_status()["prearm_idle"] is False

        default_drone.emergency_stop()
        assert tuple(default_drone.get_current_rc()) == DRONE_DISARM_RC
        default_drone.clear_emergency_stop()
        assert default_drone.get_status()["flight_enabled"] is True
        assert default_drone.get_status()["prearm_idle"] is True
        assert tuple(default_drone.get_current_rc()) == DRONE_DISARM_RC

        default_drone.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.95, metrics={})
        _, rc_after_clear = default_drone.step_once(0.02)
        assert rc_after_clear[2] > 1000
    finally:
        default_drone.stop()

    # Live session mode (require_flight_engage=True) holds 1000 us across STATE_REST until explicitly engaged.
    drone = DroneMSPAdapter(require_flight_engage=True)
    st = drone.get_status()
    assert st["safety_locked"] is True
    assert st["flight_enabled"] is False
    assert st["prearm_idle"] is True
    assert st["connected"] is False
    assert st["frames_sent"] == 0

    # Even when healthy STATE_REST / STATE_FOCUS updates arrive, throttle stays at 1000 us until engaged.
    for _ in range(5):
        drone.on_bci_update(STATE_REST, safety_ok=True, confidence=0.95, metrics={})
        _, rc_bench = drone.step_once(0.02)
        assert rc_bench == DRONE_DISARM_RC

    # Engaging flight + valid update unlocks hover/flight ramping; hover trim updates _target immediately.
    assert drone.set_flight_enabled(True) is True
    drone.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.95, metrics={})
    drone.set_hover_trim_us(40)
    assert config_mod.DRONE_HOVER_THROTTLE_US == 1430  # static config tuple never mutated
    assert int(round(drone._target[2])) == 1470

    for bad_trim in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError):
            drone.set_hover_trim_us(bad_trim)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        drone.set_custom_target_rc([float("nan")] * 8)
    with pytest.raises(ValueError):
        drone.set_custom_target_rc([True, 1500, 1430, 1500, 1000, 1000, 1000, 1000])  # type: ignore[list-item]

    drone.set_custom_target_rc([1700, 1700, 1600, 1500, 1000, 1000, 1000, 1000], safety_ok=True, now_mono=10.0)
    _, rc_nan_now = drone.step_once(0.02, now_mono=float("nan"))
    assert rc_nan_now[2] == 1470
    assert drone.get_status()["watchdog_tripped"] is True


def test_latched_estop_fast_wakeup_and_start_failure_cleanup(monkeypatch) -> None:
    disarm_seen = threading.Event()
    drone = DroneMSPAdapter(
        loop_hz=10.0,  # 100 ms period so fast wakeup (<15 ms) proves _wake interrupted sleep
        require_flight_engage=True,
        on_packet_sent=lambda _pkt, rc, _ts: disarm_seen.set() if rc == DRONE_DISARM_RC and drone.get_status()["estop_latched"] else None,
    )
    drone.start()
    try:
        drone.set_flight_enabled(True)
        drone.on_bci_update("UNKNOWN_MODE", safety_ok=True, confidence=0.8, metrics={})
        assert drone.get_status()["state"] == STATE_NEUTRAL_HOVER
        time.sleep(0.03)

        t0 = time.perf_counter()
        drone.emergency_stop()
        assert disarm_seen.wait(timeout=0.05)
        assert (time.perf_counter() - t0) * 1000.0 < 15.0
        assert drone.get_status()["estop_latched"] is True
        assert drone.get_status()["flight_enabled"] is False
        assert drone.set_flight_enabled(True) is False

        # Subsequent safety_ok=True updates remain blocked while E-stop is latched.
        drone.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.95, metrics={})
        _, rc_latched = drone.step_once(0.02)
        assert rc_latched == DRONE_DISARM_RC

        # Clearing E-stop keeps throttle at 1000 us across STATE_REST/STATE_FOCUS until set_flight_enabled(True).
        drone.clear_emergency_stop()
        drone.on_bci_update(STATE_REST, safety_ok=True, confidence=0.95, metrics={})
        _, rc_rest_idle = drone.step_once(0.02)
        assert rc_rest_idle == DRONE_DISARM_RC
        drone.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.95, metrics={})
        _, rc_idle = drone.step_once(0.02)
        assert rc_idle == DRONE_DISARM_RC

        assert drone.set_flight_enabled(True) is True
        drone.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.95, metrics={})
        _, rc_resumed = drone.step_once(0.02)
        assert rc_resumed[2] > 1000
    finally:
        drone.stop()

    # Failed Thread.start() inside drone.start() must close _sock and roll back timing._refs.
    refs_before = timing._refs
    bad_drone = DroneMSPAdapter(transport="UDP")
    orig_thread_cls = drone_mod.threading.Thread

    class _BoomThread:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("thread spawn failed")

    monkeypatch.setattr(drone_mod.threading, "Thread", _BoomThread)
    try:
        with pytest.raises(RuntimeError):
            bad_drone.start()
    finally:
        monkeypatch.setattr(drone_mod.threading, "Thread", orig_thread_cls)

    assert bad_drone._sock is None
    assert bad_drone._timing_acquired is False
    assert timing._refs == refs_before


def test_serial_ack_drain_and_disconnected_frames_sent(monkeypatch) -> None:
    class _FakeSerial:
        def __init__(self, *_a, **_kw) -> None:
            self.in_waiting = 12
            self.reads: List[int] = []
            self.writes: List[bytes] = []
            self.events: List[str] = []
            self.closed = False

        def read(self, n: int) -> bytes:
            self.reads.append(n)
            self.in_waiting = 0
            return b"$M>\x00\xc8\xc8" * 2

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            self.events.append("write")
            return len(data)

        def flush(self) -> None:
            self.events.append("flush")

        def close(self) -> None:
            self.events.append("close")
            self.closed = True

    created: List[_FakeSerial] = []

    class _FakeSerialMod:
        @staticmethod
        def Serial(*args, **kwargs):
            inst = _FakeSerial(*args, **kwargs)
            created.append(inst)
            return inst

    monkeypatch.setattr(drone_mod, "serial", _FakeSerialMod)
    drone = DroneMSPAdapter(transport="SERIAL", serial_port="COM44")
    drone.start()
    time.sleep(0.06)
    drone.stop()

    assert len(created) == 1
    fake = created[0]
    assert fake.reads and fake.reads[0] == 12
    assert len(fake.writes) >= 2
    assert unpack_msp_set_raw_rc(fake.writes[-1]) == DRONE_DISARM_RC
    assert fake.closed is True
    assert fake.events[-3:] == ["write", "flush", "close"]


def test_slew_rate_ramping_and_channel_bounds() -> None:
    drone = DroneMSPAdapter(max_slew_us_per_sec=500.0, watchdog_timeout_sec=0.5)
    drone.set_flight_enabled(True)
    t0 = 100.0
    drone.set_custom_target_rc([2500, 500, 1800, 1500, 1000, 1000, 1000, 1000], safety_ok=True, now_mono=t0)

    history: List[Tuple[int, ...]] = []
    for i in range(1, 12):
        _, rc = drone.step_once(dt_sec=0.02, now_mono=t0 + i * 0.02)
        history.append(rc)
        assert all(DRONE_RC_MIN_US <= ch <= DRONE_RC_MAX_US for ch in rc)

    rolls = [rc[0] for rc in history]
    pitches = [rc[1] for rc in history]
    assert rolls[0] == 1510 and rolls[4] == 1550
    assert all(rolls[i] < rolls[i + 1] for i in range(len(rolls) - 1))
    assert pitches[0] == 1490 and pitches[4] == 1450


def test_watchdog_timeout_snaps_to_neutral_hover() -> None:
    drone = DroneMSPAdapter(max_slew_us_per_sec=1600.0, watchdog_timeout_sec=0.50)
    drone.set_flight_enabled(True)
    t0 = 50.0
    drone.set_custom_target_rc([1800, 1700, 1650, 1500, 1000, 1000, 1000, 1000], safety_ok=True, now_mono=t0)

    rc = DRONE_NEUTRAL_HOVER_RC
    for i in range(1, 18):
        _, rc = drone.step_once(dt_sec=0.02, now_mono=t0 + i * 0.02)
    assert rc[0] > 1500 and rc[2] > DRONE_NEUTRAL_HOVER_RC[2]

    _, stale_rc = drone.step_once(dt_sec=0.02, now_mono=t0 + 0.55)
    assert stale_rc == DRONE_NEUTRAL_HOVER_RC
    assert drone.get_status()["watchdog_tripped"] is True


def test_safety_fault_locks_neutral_hover_without_ramp_delay() -> None:
    drone = DroneMSPAdapter(max_slew_us_per_sec=600.0, watchdog_timeout_sec=0.50)
    drone.set_flight_enabled(True)
    drone.on_bci_update(STATE_LEFT, safety_ok=True, confidence=0.9, metrics={})

    rc_active = DRONE_NEUTRAL_HOVER_RC
    for _ in range(10):
        _, rc_active = drone.step_once(dt_sec=0.02)
    assert rc_active[0] == 1500 and rc_active[3] < 1500

    drone.on_bci_update(STATE_FOCUS, safety_ok=False, confidence=1.0, metrics={})
    assert tuple(drone.get_current_rc()) == DRONE_NEUTRAL_HOVER_RC
    _, rc_after = drone.step_once(dt_sec=0.02)
    assert rc_after == DRONE_NEUTRAL_HOVER_RC
    assert drone.get_status()["safety_locked"] is True

    # Adjusting hover trim (+150 us) during safety hold must slew throttle smoothly even across 50 Hz safety_ok=False updates.
    drone.set_hover_trim_us(150)
    assert drone.get_current_rc()[2] == DRONE_HOVER_THROTTLE_US  # not snapped instantaneously to 1580
    _, rc_trim_step1 = drone.step_once(dt_sec=0.02)
    assert rc_trim_step1[:2] == (1500, 1500) and rc_trim_step1[3] == 1500
    assert rc_trim_step1[2] == DRONE_HOVER_THROTTLE_US + 12  # 600 us/s * 0.02 s = +12 us per tick

    # Interleaving a live 50 Hz safety_ok=False tick must NOT overwrite _current[2] to 1580!
    drone.on_bci_update(STATE_NEUTRAL_HOVER, safety_ok=False, confidence=1.0, metrics={})
    assert drone.get_current_rc()[2] == DRONE_HOVER_THROTTLE_US + 12
    _, rc_trim_step2 = drone.step_once(dt_sec=0.02)
    assert rc_trim_step2[2] == DRONE_HOVER_THROTTLE_US + 24

    for _ in range(15):
        drone.on_bci_update(STATE_NEUTRAL_HOVER, safety_ok=False, confidence=1.0, metrics={})
        _, rc_trim_done = drone.step_once(dt_sec=0.02)
    assert rc_trim_done[2] == DRONE_HOVER_THROTTLE_US + 150


def test_independent_50hz_sender_cadence() -> None:
    stamps: List[float] = []
    drone = DroneMSPAdapter(loop_hz=50.0, on_packet_sent=lambda _pkt, _rc, ts: stamps.append(ts))
    drone.start()
    try:
        drone.set_flight_enabled(True)
        drone.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.85, metrics={})
        time.sleep(0.22)
        drone.on_bci_update(STATE_FOCUS, safety_ok=True, confidence=0.85, metrics={})
        time.sleep(0.24)
    finally:
        drone.stop()

    assert 18 <= len(stamps) <= 30, f"expected ~23 ticks at 50 Hz, got {len(stamps)}"
