"""41-byte EEG frame protocol shared with firmware/esp32s3_ads1298_sender.ino.

Layout (little-endian, struct format <BBHI8iB):
    0..1   sync 0xAA 0x55
    2..3   uint16 packet_id, increments once per ADS1298 DRDY (wraps)
    4..7   uint32 timestamp_us
    8..39  8 x int32, sign-extended 24-bit ADC counts
    40     XOR of bytes 0..39
"""

from collections import deque
from dataclasses import dataclass
import struct
from typing import Deque, List, Optional, Sequence, Set, Tuple

import numpy as np

from config import (
    ADS1298_MAX_COUNT,
    ADS1298_MIN_COUNT,
    ADS1298_UV_PER_COUNT,
    NUM_CHANNELS,
    PROTOCOL_FRAME_SIZE,
    PROTOCOL_SYNC_BYTE_1,
    PROTOCOL_SYNC_BYTE_2,
)

SYNC_HEADER = bytes((PROTOCOL_SYNC_BYTE_1, PROTOCOL_SYNC_BYTE_2))
PAYLOAD_STRUCT = struct.Struct("<BBHI8i")
FRAME_STRUCT = struct.Struct("<BBHI8iB")

assert FRAME_STRUCT.size == PROTOCOL_FRAME_SIZE == 41


class ProtocolError(ValueError):
    pass


@dataclass
class EEGFrame:
    packet_id: int
    timestamp_us: int
    raw_counts: np.ndarray   # (8,) int32
    channels_uv: np.ndarray  # (8,) float64


def sign_extend_24bit(raw_24bit: int) -> int:
    if isinstance(raw_24bit, (bool, np.bool_)):
        raise ValueError("raw_24bit must be an integer, not bool")
    val = int(raw_24bit) & 0xFFFFFF
    return val - 0x1000000 if val & 0x800000 else val


def counts_to_uv(raw_counts: np.ndarray, uv_per_count: float = ADS1298_UV_PER_COUNT) -> np.ndarray:
    raw = np.asarray(raw_counts)
    if raw.dtype == np.bool_:
        raise ValueError("raw_counts must be numeric, not bool")
    if isinstance(uv_per_count, (bool, np.bool_)):
        raise ValueError("uv_per_count must be numeric, not bool")
    scale = float(uv_per_count)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"uv_per_count must be finite and > 0, got {uv_per_count!r}")
    return raw.astype(np.float64, copy=False) * scale


def uv_to_counts(uv_values, uv_per_count: float = ADS1298_UV_PER_COUNT) -> np.ndarray:
    raw = np.asarray(uv_values)
    if raw.dtype == np.bool_:
        raise ValueError("uv_values must be numeric, not bool")
    if isinstance(uv_per_count, (bool, np.bool_)):
        raise ValueError("uv_per_count must be numeric, not bool")
    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError("uv_values must be finite (NaN/inf cannot be converted to ADC counts)")
    scale = float(uv_per_count)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"uv_per_count must be finite and > 0, got {uv_per_count!r}")
    counts = np.rint(arr / scale)
    return np.clip(counts, ADS1298_MIN_COUNT, ADS1298_MAX_COUNT).astype(np.int32)


def compute_xor_checksum(data: bytes) -> int:
    chk = 0
    for b in data[:40]:
        chk ^= b
    return chk


def validate_xor_checksum(frame: bytes) -> bool:
    return (
        len(frame) == PROTOCOL_FRAME_SIZE
        and frame[0] == PROTOCOL_SYNC_BYTE_1
        and frame[1] == PROTOCOL_SYNC_BYTE_2
        and compute_xor_checksum(frame) == frame[40]
    )


def pack_frame(packet_id: int, timestamp_us: int, raw_counts: Sequence[int]) -> bytes:
    if isinstance(packet_id, (bool, np.bool_)) or isinstance(timestamp_us, (bool, np.bool_)):
        raise ValueError("packet_id and timestamp_us must be integers, not bool")
    if len(raw_counts) != NUM_CHANNELS:
        raise ValueError(f"expected {NUM_CHANNELS} channels, got {len(raw_counts)}")
    counts: List[int] = []
    for c in raw_counts:
        if isinstance(c, (bool, np.bool_)):
            raise ValueError("channel count must be an integer, not bool")
        counts.append(max(ADS1298_MIN_COUNT, min(ADS1298_MAX_COUNT, int(c))))
    payload = PAYLOAD_STRUCT.pack(
        PROTOCOL_SYNC_BYTE_1,
        PROTOCOL_SYNC_BYTE_2,
        int(packet_id) & 0xFFFF,
        int(timestamp_us) & 0xFFFFFFFF,
        *counts,
    )
    return payload + bytes((compute_xor_checksum(payload),))


def pack_batch(samples: Sequence[Tuple[int, int, Sequence[int]]]) -> bytes:
    return b"".join(pack_frame(pid, ts, ch) for pid, ts, ch in samples)


def _decode(frame: bytes, uv_per_count: float) -> EEGFrame:
    fields = FRAME_STRUCT.unpack(frame)
    counts = np.array(fields[4:12], dtype=np.int32)
    return EEGFrame(
        packet_id=fields[2],
        timestamp_us=fields[3],
        raw_counts=counts,
        channels_uv=counts_to_uv(counts, uv_per_count),
    )


def unpack_frame(frame: bytes, uv_per_count: float = ADS1298_UV_PER_COUNT) -> EEGFrame:
    if len(frame) != PROTOCOL_FRAME_SIZE:
        raise ProtocolError(f"frame is {len(frame)} bytes, expected {PROTOCOL_FRAME_SIZE}")
    if frame[0] != PROTOCOL_SYNC_BYTE_1 or frame[1] != PROTOCOL_SYNC_BYTE_2:
        raise ProtocolError(f"bad sync 0x{frame[0]:02X} 0x{frame[1]:02X}")
    expected = compute_xor_checksum(frame)
    if expected != frame[40]:
        raise ProtocolError(f"checksum 0x{frame[40]:02X} != 0x{expected:02X}")
    return _decode(frame, uv_per_count)


class PacketDropTracker:
    """Counts lost frames from the uint16 packet_id sequence.

    gap = (new - last - 1) & 0xFFFF handles the 65535 -> 0 wrap. Skipped IDs
    within REORDER_WINDOW are tracked explicitly so late out-of-order packets
    reconcile dropped once, while duplicate replays or packets older than
    first_id never decrement dropped falsely.
    """

    REORDER_WINDOW = 64

    def __init__(self) -> None:
        self._seen_order: Deque[int] = deque()
        self._seen_set: Set[int] = set()
        self._missing_order: Deque[int] = deque()
        self._missing_set: Set[int] = set()
        self._missing: Set[int] = self._missing_set
        self.first_id: Optional[int] = None
        self.reset()

    def reset(self) -> None:
        self.first_id = None
        self.last_id: Optional[int] = None
        self.received = 0
        self.dropped = 0
        self.duplicates = 0
        self.late = 0
        self.restarts = 0
        self._seen_order.clear()
        self._seen_set.clear()
        self._missing_order.clear()
        self._missing_set.clear()

    def _mark_seen(self, pid: int) -> None:
        if pid in self._seen_set:
            return
        if len(self._seen_order) >= self.REORDER_WINDOW * 2:
            oldest = self._seen_order.popleft()
            self._seen_set.discard(oldest)
        self._seen_order.append(pid)
        self._seen_set.add(pid)

    def _record_missing_range(self, start_after: int, gap: int) -> None:
        limit = self.REORDER_WINDOW * 2
        offset = max(0, gap - limit)
        for k in range(offset, gap):
            mid = (start_after + 1 + k) & 0xFFFF
            if mid in self._missing_set:
                continue
            if len(self._missing_order) >= limit:
                evicted = self._missing_order.popleft()
                self._missing_set.discard(evicted)
            self._missing_order.append(mid)
            self._missing_set.add(mid)

    def update(self, packet_id: int) -> int:
        """Record a packet_id and return how many frames were newly lost."""
        pid = int(packet_id) & 0xFFFF
        self.received += 1
        if self.last_id is None:
            self.first_id = pid
            self.last_id = pid
            self._mark_seen(pid)
            return 0

        gap = (pid - self.last_id - 1) & 0xFFFF
        if gap == 0xFFFF:
            self.duplicates += 1
            return 0
        if gap < 0x8000:
            if gap > 0:
                self.dropped += gap
                self._record_missing_range(self.last_id, gap)
            self.last_id = pid
            self._mark_seen(pid)
            return gap

        if 0xFFFF - gap <= self.REORDER_WINDOW:
            if pid in self._seen_set:
                self.duplicates += 1
                return 0
            self._mark_seen(pid)
            self.late += 1
            if pid in self._missing_set:
                self._missing_set.discard(pid)
                self.dropped = max(0, self.dropped - 1)
            return 0

        self.restarts += 1
        self._seen_order.clear()
        self._seen_set.clear()
        self._missing_order.clear()
        self._missing_set.clear()
        self.first_id = pid
        self.last_id = pid
        self._mark_seen(pid)
        return 0


class StreamFrameParser:
    """Re-synchronising parser for a raw serial byte stream."""

    def __init__(self, uv_per_count: float = ADS1298_UV_PER_COUNT) -> None:
        self.uv_per_count = float(uv_per_count)
        self.drop_tracker = PacketDropTracker()
        self._buf = bytearray()
        self.frames_ok = 0
        self.checksum_errors = 0
        self.bytes_discarded = 0

    def reset(self) -> None:
        self._buf.clear()
        self.drop_tracker.reset()
        self.frames_ok = 0
        self.checksum_errors = 0
        self.bytes_discarded = 0

    def feed(self, chunk: bytes) -> List[EEGFrame]:
        if not chunk:
            return []
        buf = self._buf
        buf.extend(chunk)
        n = len(buf)
        idx = 0
        frames: List[EEGFrame] = []

        while n - idx >= 2:
            pos = buf.find(SYNC_HEADER, idx)
            if pos < 0:
                keep = 1 if buf[-1] == PROTOCOL_SYNC_BYTE_1 else 0
                discard = (n - idx) - keep
                self.bytes_discarded += discard
                idx = n - keep
                break
            if pos > idx:
                self.bytes_discarded += pos - idx
                idx = pos
            if n - idx < PROTOCOL_FRAME_SIZE:
                break

            candidate = bytes(buf[idx : idx + PROTOCOL_FRAME_SIZE])
            if validate_xor_checksum(candidate):
                idx += PROTOCOL_FRAME_SIZE
                frame = _decode(candidate, self.uv_per_count)
                self.drop_tracker.update(frame.packet_id)
                self.frames_ok += 1
                frames.append(frame)
            else:
                self.checksum_errors += 1
                self.bytes_discarded += 2
                idx += 2

        if idx > 0:
            del buf[:idx]
        return frames


class UDPBatchParser:
    """Parses datagrams carrying one or more back-to-back 41-byte frames."""

    def __init__(self, uv_per_count: float = ADS1298_UV_PER_COUNT) -> None:
        self.uv_per_count = float(uv_per_count)
        self.drop_tracker = PacketDropTracker()
        self.frames_ok = 0
        self.checksum_errors = 0
        self.bad_datagrams = 0

    def reset(self) -> None:
        self.drop_tracker.reset()
        self.frames_ok = 0
        self.checksum_errors = 0
        self.bad_datagrams = 0

    def _accept(self, chunk: bytes, out: List[EEGFrame]) -> bool:
        if not validate_xor_checksum(chunk):
            self.checksum_errors += 1
            return False
        frame = _decode(chunk, self.uv_per_count)
        self.drop_tracker.update(frame.packet_id)
        self.frames_ok += 1
        out.append(frame)
        return True

    def parse_datagram(self, datagram: bytes) -> List[EEGFrame]:
        size = len(datagram) if datagram else 0
        frames: List[EEGFrame] = []
        if size < PROTOCOL_FRAME_SIZE:
            self.bad_datagrams += 1
            return frames

        if size % PROTOCOL_FRAME_SIZE == 0 and all(
            validate_xor_checksum(datagram[off : off + PROTOCOL_FRAME_SIZE])
            for off in range(0, size, PROTOCOL_FRAME_SIZE)
        ):
            for off in range(0, size, PROTOCOL_FRAME_SIZE):
                frame = _decode(datagram[off : off + PROTOCOL_FRAME_SIZE], self.uv_per_count)
                self.drop_tracker.update(frame.packet_id)
                self.frames_ok += 1
                frames.append(frame)
            return frames

        if size % PROTOCOL_FRAME_SIZE != 0:
            self.bad_datagrams += 1
        found_sync = False
        idx = 0
        while idx <= size - PROTOCOL_FRAME_SIZE:
            pos = datagram.find(SYNC_HEADER, idx)
            if pos < 0 or pos + PROTOCOL_FRAME_SIZE > size:
                break
            found_sync = True
            if self._accept(datagram[pos : pos + PROTOCOL_FRAME_SIZE], frames):
                idx = pos + PROTOCOL_FRAME_SIZE
            else:
                idx = pos + 2
        if not found_sync and size % PROTOCOL_FRAME_SIZE == 0:
            self.checksum_errors += 1
        return frames
