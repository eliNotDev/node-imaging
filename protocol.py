"""Shared wire protocol, timestamp flag handling, XOR FEC, and bounds-safe UDP reassembly."""

from collections import OrderedDict
from dataclasses import dataclass, field
import struct
import time
from typing import Iterator, Optional

# Data chunk packet: !BBHHHQ (16 bytes big-endian) + payload (<= 1400 B)
MAGIC = 0xA5
# XOR FEC parity packet: !BBHHHQ (16 B) + !BH (group_len, xor_len, 3 B) + xor_payload (<= 1400 B)
FEC_MAGIC = 0xA7
HDR_FMT = "!BBHHHQ"
HDR_SIZE = struct.calcsize(HDR_FMT)
FEC_SUBHDR_FMT = "!BH"
FEC_SUBHDR_SIZE = struct.calcsize(FEC_SUBHDR_FMT)

# Control packet: !BBHQ (12 bytes big-endian)
TRIGGER_MAGIC = 0xA6
TRIGGER_FMT = "!BBHQ"
TRIGGER_SIZE = struct.calcsize(TRIGGER_FMT)

CMD_CAPTURE = 0x01
CMD_MOVE_NODE = 0x02
CMD_SET_SIM_SCENE = 0x03
CMD_RESET_NODES = 0x04
CMD_SET_MODE = 0x10

CHUNK_SIZE = 1400
FEC_GROUP_SIZE = 8
MAX_TOTAL_CHUNKS = 512

# Bit 63 is set ONLY when an ESP32 node falls back from Wi-Fi TSF to local esp_timer_get_time().
TS_LOCAL_FLAG = 1 << 63
TS_VALUE_MASK = TS_LOCAL_FLAG - 1


def unpack_ts_us(raw_ts: int) -> tuple[int, bool]:
    """Return (timestamp_us, is_local_clock)."""
    raw = int(raw_ts) & 0xFFFFFFFFFFFFFFFF
    return raw & TS_VALUE_MASK, bool(raw & TS_LOCAL_FLAG)


def pack_data_pkt(
    node_id: int,
    frame_id: int,
    chunk_idx: int,
    total_chunks: int,
    ts_us: int,
    payload: bytes,
) -> bytes:
    hdr = struct.pack(
        HDR_FMT,
        MAGIC,
        int(node_id) & 0xFF,
        int(frame_id) & 0xFFFF,
        int(chunk_idx) & 0xFFFF,
        int(total_chunks) & 0xFFFF,
        int(ts_us) & 0xFFFFFFFFFFFFFFFF,
    )
    return hdr + payload


def pack_fec_pkt(
    node_id: int,
    frame_id: int,
    group_start: int,
    total_chunks: int,
    ts_us: int,
    group_len: int,
    xor_len: int,
    xor_payload: bytes,
) -> bytes:
    hdr = struct.pack(
        HDR_FMT,
        FEC_MAGIC,
        int(node_id) & 0xFF,
        int(frame_id) & 0xFFFF,
        int(group_start) & 0xFFFF,
        int(total_chunks) & 0xFFFF,
        int(ts_us) & 0xFFFFFFFFFFFFFFFF,
    )
    sub = struct.pack(FEC_SUBHDR_FMT, int(group_len) & 0xFF, int(xor_len) & 0xFFFF)
    return hdr + sub + xor_payload


def pack_ctrl_pkt(cmd: int, param: int, arg: int) -> bytes:
    return struct.pack(
        TRIGGER_FMT,
        TRIGGER_MAGIC,
        int(cmd) & 0xFF,
        int(param) & 0xFFFF,
        int(arg) & 0xFFFFFFFFFFFFFFFF,
    )


def unpack_ctrl_pkt(pkt: bytes) -> Optional[tuple[int, int, int]]:
    """Return (cmd, param, arg) or None if invalid."""
    if len(pkt) < TRIGGER_SIZE:
        return None
    magic, cmd, param, arg = struct.unpack(TRIGGER_FMT, pkt[:TRIGGER_SIZE])
    if magic != TRIGGER_MAGIC:
        return None
    return int(cmd), int(param), int(arg)


def _xor_bytes_into(acc: bytearray, data: bytes) -> None:
    n = len(data)
    if n > len(acc):
        acc.extend(b"\x00" * (n - len(acc)))
    for i in range(n):
        acc[i] ^= data[i]


def encode_fec_groups(
    payload: bytes,
    chunk_size: int = CHUNK_SIZE,
    group_size: int = FEC_GROUP_SIZE,
) -> Iterator[tuple[int, int, int, bytes]]:
    """Yield (group_start, group_len, xor_len, xor_payload) for consecutive data chunks."""
    if not payload or chunk_size <= 0 or group_size <= 0:
        return
    total = (len(payload) + chunk_size - 1) // chunk_size
    for gstart in range(0, total, group_size):
        gend = min(total, gstart + group_size)
        glen = gend - gstart
        xor_len = 0
        xor_buf = bytearray()
        for cidx in range(gstart, gend):
            part = payload[cidx * chunk_size : (cidx + 1) * chunk_size]
            xor_len ^= len(part)
            _xor_bytes_into(xor_buf, part)
        yield gstart, glen, xor_len, bytes(xor_buf)


@dataclass
class CompletedFrame:
    node_id: int
    frame_id: int
    ts_us: int
    is_local_clock: bool
    jpeg: bytes
    fec_recovered: bool = False


@dataclass
class _FrameSlot:
    total: int
    ts_us: int
    is_local_clock: bool
    created_mono: float
    chunks: dict[int, bytes] = field(default_factory=dict)
    fec_groups: dict[int, tuple[int, int, bytes]] = field(default_factory=dict)
    fec_recovered: bool = False


class FrameReassembler:
    """Bounds-safe UDP frame reassembler with 2-frame reorder window and single-loss XOR FEC."""

    def __init__(
        self,
        max_nodes: int = 5,
        max_in_flight_per_node: int = 2,
        stale_timeout_s: float = 1.0,
        max_total_chunks: int = MAX_TOTAL_CHUNKS,
    ):
        self.max_nodes = int(max_nodes)
        self.max_in_flight_per_node = max(1, int(max_in_flight_per_node))
        self.stale_timeout_s = float(stale_timeout_s)
        self.max_total_chunks = int(max_total_chunks)
        self._in_flight: dict[int, OrderedDict[int, _FrameSlot]] = {}

    def _try_recover_fec(self, slot: _FrameSlot) -> None:
        if len(slot.chunks) >= slot.total or not slot.fec_groups:
            return
        for gstart, (glen, xor_len, xor_payload) in list(slot.fec_groups.items()):
            gend = gstart + glen
            if gstart < 0 or gend > slot.total or glen <= 0:
                del slot.fec_groups[gstart]
                continue
            missing = [i for i in range(gstart, gend) if i not in slot.chunks]
            if len(missing) == 0:
                del slot.fec_groups[gstart]
                continue
            if len(missing) != 1:
                continue
            m = missing[0]
            rec_len = xor_len
            rec_buf = bytearray(xor_payload)
            for i in range(gstart, gend):
                if i == m:
                    continue
                part = slot.chunks[i]
                rec_len ^= len(part)
                _xor_bytes_into(rec_buf, part)
            if rec_len <= 0 or rec_len > CHUNK_SIZE or rec_len > len(rec_buf):
                # Reject impossible reconstruction from corrupt packet
                continue
            slot.chunks[m] = bytes(rec_buf[:rec_len])
            slot.fec_recovered = True
            del slot.fec_groups[gstart]

    def feed(self, pkt: bytes, now_mono: Optional[float] = None) -> tuple[Optional[CompletedFrame], list[int]]:
        """Process one UDP packet. Returns (completed_frame_or_None, dropped_node_ids)."""
        dropped_nodes: list[int] = []
        if len(pkt) <= HDR_SIZE:
            return None, dropped_nodes

        magic, nid, fid, cidx, total, raw_ts = struct.unpack(HDR_FMT, pkt[:HDR_SIZE])
        if magic not in (MAGIC, FEC_MAGIC):
            return None, dropped_nodes
        if nid >= self.max_nodes or total == 0 or total > self.max_total_chunks:
            return None, dropped_nodes

        now_m = time.monotonic() if now_mono is None else float(now_mono)
        ts_us, is_local = unpack_ts_us(raw_ts)

        node_slots = self._in_flight.setdefault(nid, OrderedDict())
        # Prune stale incomplete frames for this node
        stale_fids = [
            k for k, sl in node_slots.items() if (now_m - sl.created_mono) > self.stale_timeout_s
        ]
        for k in stale_fids:
            del node_slots[k]
            dropped_nodes.append(nid)

        if magic == MAGIC:
            if cidx >= total:
                return None, dropped_nodes
            payload = pkt[HDR_SIZE:]
            if len(payload) > CHUNK_SIZE:
                return None, dropped_nodes
        else:
            if len(pkt) < HDR_SIZE + FEC_SUBHDR_SIZE:
                return None, dropped_nodes
            glen, xor_len = struct.unpack(FEC_SUBHDR_FMT, pkt[HDR_SIZE : HDR_SIZE + FEC_SUBHDR_SIZE])
            if glen == 0 or cidx >= total or (cidx + glen) > total or xor_len > CHUNK_SIZE:
                return None, dropped_nodes
            payload = pkt[HDR_SIZE + FEC_SUBHDR_SIZE :]
            if len(payload) > CHUNK_SIZE:
                return None, dropped_nodes

        slot = node_slots.get(fid)
        if slot is None:
            while len(node_slots) >= self.max_in_flight_per_node:
                node_slots.popitem(last=False)
                dropped_nodes.append(nid)
            slot = _FrameSlot(total=total, ts_us=ts_us, is_local_clock=is_local, created_mono=now_m)
            node_slots[fid] = slot
        elif slot.total != total:
            # Conflicting total for same frame_id: reset slot safely
            slot = _FrameSlot(total=total, ts_us=ts_us, is_local_clock=is_local, created_mono=now_m)
            node_slots[fid] = slot

        if magic == MAGIC:
            slot.chunks[cidx] = payload
        else:
            slot.fec_groups[cidx] = (glen, xor_len, payload)

        if len(slot.chunks) < slot.total:
            self._try_recover_fec(slot)

        if len(slot.chunks) == slot.total:
            try:
                jpg = b"".join(slot.chunks[i] for i in range(slot.total))
            except KeyError:
                del node_slots[fid]
                dropped_nodes.append(nid)
                return None, dropped_nodes
            del node_slots[fid]
            return (
                CompletedFrame(
                    node_id=nid,
                    frame_id=fid,
                    ts_us=slot.ts_us,
                    is_local_clock=slot.is_local_clock,
                    jpeg=jpg,
                    fec_recovered=slot.fec_recovered,
                ),
                dropped_nodes,
            )

        return None, dropped_nodes

    def clear(self) -> None:
        self._in_flight.clear()
