import os
import re
import warnings

import numpy as np
import pytest

from config import (
    ADS1298_FULL_SCALE_UV,
    ADS1298_GAIN,
    ADS1298_MAX_COUNT,
    ADS1298_MIN_COUNT,
    ADS1298_UV_PER_COUNT,
    ADS1298_VREF_VOLTS,
)
from core.protocol import (
    PacketDropTracker,
    ProtocolError,
    StreamFrameParser,
    UDPBatchParser,
    counts_to_uv,
    pack_batch,
    pack_frame,
    sign_extend_24bit,
    unpack_frame,
    uv_to_counts,
    validate_xor_checksum,
)
from core.acquisition import AcquisitionManager, CircularEEGBuffer

_FW_DIR = os.path.join(os.path.dirname(__file__), "..", "firmware")
_FW_ARDUINO_SKETCH = os.path.join(_FW_DIR, "esp32s3_ads1298_sender", "esp32s3_ads1298_sender.ino")
FIRMWARE = _FW_ARDUINO_SKETCH if os.path.isfile(_FW_ARDUINO_SKETCH) else os.path.join(_FW_DIR, "esp32s3_ads1298_sender.ino")


def test_frame_roundtrip_is_41_bytes():
    counts = [1000, -1000, 0, ADS1298_MAX_COUNT, ADS1298_MIN_COUNT, 42, -42, 123456]
    raw = pack_frame(513, 987654321, counts)

    assert len(raw) == 41
    assert raw[:2] == b"\xaa\x55"
    assert raw[2:4] == (513).to_bytes(2, "little")
    assert raw[40] == np.bitwise_xor.reduce(np.frombuffer(raw[:40], dtype=np.uint8))
    assert validate_xor_checksum(raw)

    frame = unpack_frame(raw)
    assert frame.packet_id == 513
    assert frame.timestamp_us == 987654321
    assert frame.raw_counts.tolist() == counts


def test_sign_extension_and_uv_scaling():
    assert sign_extend_24bit(0x000000) == 0
    assert sign_extend_24bit(0x7FFFFF) == ADS1298_MAX_COUNT
    assert sign_extend_24bit(0x800000) == ADS1298_MIN_COUNT
    assert sign_extend_24bit(0xFFFFFF) == -1

    assert ADS1298_UV_PER_COUNT == pytest.approx(ADS1298_VREF_VOLTS / (ADS1298_GAIN * (1 << 23)) * 1e6)
    neg_fs = unpack_frame(pack_frame(0, 0, [ADS1298_MIN_COUNT] * 8)).channels_uv[0]
    pos_fs = unpack_frame(pack_frame(0, 0, [ADS1298_MAX_COUNT] * 8)).channels_uv[0]
    assert neg_fs == pytest.approx(-ADS1298_FULL_SCALE_UV)
    assert pos_fs < ADS1298_FULL_SCALE_UV
    assert pos_fs == pytest.approx(ADS1298_FULL_SCALE_UV * (ADS1298_MAX_COUNT / float(1 << 23)))


def test_uv_to_counts_rejects_non_finite_without_runtime_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError):
            uv_to_counts([0.0, float("nan"), 1.0])
        with pytest.raises(ValueError):
            uv_to_counts([float("inf")])
        with pytest.raises(ValueError):
            uv_to_counts([10.0], uv_per_count=0.0)


def test_firmware_struct_matches_python_layout():
    with open(FIRMWARE, encoding="utf-8") as fh:
        src = fh.read()
    assert "__attribute__((packed)) EEGFrame41" in src
    assert "static_assert(sizeof(EEGFrame41) == 41" in src
    fields = re.findall(r"^\s+(u?int\d+_t)\s+(\w+)(\[8\])?;", src.split("EEGFrame41 {")[1].split("};")[0], re.M)
    assert [(t, n) for t, n, _ in fields] == [
        ("uint8_t", "sync1"),
        ("uint8_t", "sync2"),
        ("uint16_t", "packet_id"),
        ("uint32_t", "timestamp_us"),
        ("int32_t", "channels"),
        ("uint8_t", "xor_checksum"),
    ]
    assert "CONFIG3_VALUE = 0xCC" in src
    assert "CHNSET_VALUE = 0x60" in src
    assert "Serial.setTxBufferSize(2048);" in src
    assert "static const uint8_t TX_ZERO[27] = {0};" in src
    assert "adsSpi.transferBytes(TX_ZERO, raw, sizeof(raw));" in src
    assert "delayMicroseconds(4)" in src
    assert "adsHealthy = (devId == 0x92);" in src
    assert "udp.stop();" in src
    assert "(raw[0] & 0xF0) != 0xC0" in src
    assert "pinMode(PIN_ADS_DRDY, INPUT);" in src
    assert "adsWriteReg(REG_RLD_SENSN, 0x00);" in src
    assert "#define USE_WIFI 0" in src
    assert "xQueueCreate(TX_QUEUE_DEPTH, sizeof(EEGBatch))" in src
    assert "xTaskCreatePinnedToCore(txTask" in src
    assert "drdyCount != expectedCount" in src
    assert "now - lastDiagMs >= 2000" in src
    assert "availableForWrite(" not in src
    assert "Serial.write(bytes, len);" in src
    assert "#define USE_SRB1_REFERENCE 0" in src
    assert "vTaskNotifyGiveFromISR(" in src
    assert "ulTaskNotifyTake(" in src
    assert "xTaskGetCurrentTaskHandle()" in src
    assert "#if defined(ARDUINO_USB_CDC_ON_BOOT) && ARDUINO_USB_CDC_ON_BOOT" in src
    assert "ARDUINO_USB_MODE == 1" in src
    assert "Serial.setTxTimeoutMs(5);" in src
    assert "!ARDUINO_USB_MODE" not in src


def test_protocol_and_acquisition_reject_booleans_and_shape_mismatches():
    with pytest.raises(ValueError):
        sign_extend_24bit(True)
    with pytest.raises(ValueError):
        pack_frame(0, 0, [True] * 8)
    with pytest.raises(ValueError):
        pack_frame(True, 0, [0] * 8)
    with pytest.raises(ValueError):
        uv_to_counts([True] * 8)
    with pytest.raises(ValueError):
        counts_to_uv([True] * 8)
    with pytest.raises(ValueError):
        AcquisitionManager(serial_baud=0)
    with pytest.raises(ValueError):
        AcquisitionManager(serial_baud=True)
    with pytest.raises(ValueError):
        AcquisitionManager(sample_rate=True)

    buf = CircularEEGBuffer(32)
    buf.append_arrays(np.ones((4, 8)))
    assert buf.total_written == 4
    with pytest.raises(ValueError):
        buf.append_arrays(np.ones((4, 8)), counts=np.zeros((4, 3), dtype=np.int32))
    # Failed append must not corrupt or advance the buffer.
    assert buf.total_written == 4


def test_udp_single_batched_and_shifted_41x_datagrams():
    parser = UDPBatchParser()
    assert [f.packet_id for f in parser.parse_datagram(pack_frame(10, 4000, [10] * 8))] == [10]

    datagram = pack_batch([(11 + i, 8000 + 4000 * i, [100 * i - 200] * 8) for i in range(5)])
    assert len(datagram) == 205
    frames = parser.parse_datagram(datagram)
    assert [f.packet_id for f in frames] == [11, 12, 13, 14, 15]
    assert parser.drop_tracker.dropped == 0
    assert parser.checksum_errors == 0

    embedded = b"\x01" * 10 + pack_frame(16, 28000, [321] * 8) + b"\x02" * 31
    assert len(embedded) == 82
    recovered = parser.parse_datagram(embedded)
    assert [f.packet_id for f in recovered] == [16]
    assert recovered[0].raw_counts.tolist() == [321] * 8


def test_bad_checksum_is_rejected():
    bad = bytearray(pack_frame(1, 100, [500] * 8))
    bad[20] ^= 0x01
    assert not validate_xor_checksum(bytes(bad))
    with pytest.raises(ProtocolError):
        unpack_frame(bytes(bad))

    parser = UDPBatchParser()
    assert parser.parse_datagram(bytes(bad)) == []
    assert parser.checksum_errors == 1


def test_serial_resync_through_garbage_and_split_reads():
    a = pack_frame(100, 1000, [111] * 8)
    b = pack_frame(101, 5000, [222] * 8)
    c = pack_frame(102, 9000, [-333] * 8)
    corrupt = bytearray(pack_frame(999, 3000, [999] * 8))
    corrupt[40] ^= 0xFF
    stream = b"\x00\x13\xffjunk" + a + b"\xaa\x55\x01\x02noise" + bytes(corrupt) + b + b"\x99\x88" + c

    parser = StreamFrameParser()
    frames = []
    for i in range(0, len(stream), 3):
        frames.extend(parser.feed(stream[i : i + 3]))

    assert [f.packet_id for f in frames] == [100, 101, 102]
    assert frames[2].raw_counts.tolist() == [-333] * 8
    assert parser.checksum_errors >= 1
    assert parser.bytes_discarded > 0
    assert parser.drop_tracker.dropped == 0


def test_serial_resync_when_payload_contains_sync_bytes():
    frames_in = [pack_frame(200 + i, i * 4000, [0x0055AA] * 8) for i in range(6)]
    stream = b"".join(frames_in)[17:]

    parser = StreamFrameParser()
    out = []
    for i in range(0, len(stream), 7):
        out.extend(parser.feed(stream[i : i + 7]))

    assert [f.packet_id for f in out] == [201, 202, 203, 204, 205]
    assert all(f.raw_counts.tolist() == [0x0055AA] * 8 for f in out)


def test_drop_tracker_rollover_reorder_restart_duplicate_and_pre_first_id():
    t = PacketDropTracker()
    for pid in (65534, 65535, 0, 1):
        assert t.update(pid) == 0
    assert t.dropped == 0

    t.reset()
    t.update(65534)
    assert t.update(2) == 3  # 65535, 0, 1 lost across the wrap
    assert t.dropped == 3

    assert t.update(2) == 0
    assert t.duplicates == 1

    assert t.update(1) == 0
    assert t.late == 1 and t.dropped == 2
    assert t.update(1) == 0
    assert t.duplicates == 2 and t.dropped == 2

    # Replaying already-seen older IDs (10, 11, 15, 10, 10, 10) never decrements dropped.
    t.reset()
    for pid in (10, 11, 15, 10, 10, 10):
        t.update(pid)
    assert t.dropped == 3 and t.duplicates == 3 and t.late == 0

    # Late packet older than startup first_id (10 -> 12 drops 11; delayed 9 was never counted as dropped).
    t.reset()
    t.update(10)
    assert t.update(12) == 1
    assert t.dropped == 1 and 11 in t._missing
    assert t.update(9) == 0
    assert t.late == 1 and t.dropped == 1
    assert t.update(11) == 0
    assert t.dropped == 0 and 11 not in t._missing

    # Sender reboot: counter restarts far behind, must not count ~35k drops.
    t.reset()
    t.update(30000)
    t.update(30001)
    assert t.update(0) == 0
    assert t.restarts == 1
    assert t.update(1) == 0
    assert t.dropped == 0
