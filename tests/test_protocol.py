import os
import struct
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import protocol as p


class TestProtocol(unittest.TestCase):
    def test_ctrl_roundtrip(self):
        pkt = p.pack_ctrl_pkt(p.CMD_CAPTURE, 0x1234, 9876543210123)
        self.assertEqual(len(pkt), p.TRIGGER_SIZE)
        self.assertEqual(p.unpack_ctrl_pkt(pkt), (p.CMD_CAPTURE, 0x1234, 9876543210123))
        self.assertIsNone(p.unpack_ctrl_pkt(b"\x00" * 12))
        self.assertIsNone(p.unpack_ctrl_pkt(pkt[:5]))

    def test_ts_local_flag(self):
        raw_tsf = 123456789
        self.assertEqual(p.unpack_ts_us(raw_tsf), (123456789, False))
        raw_local = raw_tsf | p.TS_LOCAL_FLAG
        self.assertEqual(p.unpack_ts_us(raw_local), (123456789, True))

    def test_reassembly_and_reorder_window(self):
        r = p.FrameReassembler(max_nodes=5)
        payload1 = bytes((i * 37) & 0xFF for i in range(p.CHUNK_SIZE * 2 + 123))
        payload2 = bytes((i * 13 + 7) & 0xFF for i in range(p.CHUNK_SIZE * 2 + 45))

        chunks1 = [payload1[i * p.CHUNK_SIZE : (i + 1) * p.CHUNK_SIZE] for i in range(3)]
        chunks2 = [payload2[i * p.CHUNK_SIZE : (i + 1) * p.CHUNK_SIZE] for i in range(3)]

        # Interleave frame 2 ahead of frame 1's tail (2-frame reorder window)
        self.assertIsNone(r.feed(p.pack_data_pkt(0, 1, 0, 3, 1000, chunks1[0]), now_mono=1.0)[0])
        self.assertIsNone(r.feed(p.pack_data_pkt(0, 2, 0, 3, 2000, chunks2[0]), now_mono=1.01)[0])
        self.assertIsNone(r.feed(p.pack_data_pkt(0, 1, 1, 3, 1000, chunks1[1]), now_mono=1.02)[0])
        fr1, dropped = r.feed(p.pack_data_pkt(0, 1, 2, 3, 1000, chunks1[2]), now_mono=1.03)
        self.assertEqual(dropped, [])
        self.assertIsNotNone(fr1)
        self.assertEqual(fr1.frame_id, 1)
        self.assertEqual(fr1.jpeg, payload1)
        self.assertFalse(fr1.fec_recovered)

        self.assertIsNone(r.feed(p.pack_data_pkt(0, 2, 1, 3, 2000, chunks2[1]), now_mono=1.04)[0])
        fr2, _ = r.feed(p.pack_data_pkt(0, 2, 2, 3, 2000, chunks2[2]), now_mono=1.05)
        self.assertIsNotNone(fr2)
        self.assertEqual(fr2.frame_id, 2)
        self.assertEqual(fr2.jpeg, payload2)

    def test_fec_single_loss_recovery_including_short_tail(self):
        r = p.FrameReassembler(max_nodes=5)
        # 10 chunks -> group 0 has 8 chunks, group 1 has 2 chunks (last chunk short)
        payload = bytes((i * 53 + 11) & 0xFF for i in range(p.CHUNK_SIZE * 9 + 333))
        total = (len(payload) + p.CHUNK_SIZE - 1) // p.CHUNK_SIZE
        self.assertEqual(total, 10)
        fecs = list(p.encode_fec_groups(payload))
        self.assertEqual(len(fecs), 2)

        # Drop chunk 3 from group 0 AND chunk 9 (short tail) from group 1
        out = None
        for idx in range(total):
            if idx in (3, 9):
                continue
            part = payload[idx * p.CHUNK_SIZE : (idx + 1) * p.CHUNK_SIZE]
            fr, _ = r.feed(p.pack_data_pkt(2, 7, idx, total, 5555 | p.TS_LOCAL_FLAG, part), now_mono=10.0)
            if fr is not None:
                out = fr
        self.assertIsNone(out)

        for gstart, glen, xor_len, xor_buf in fecs:
            fr, _ = r.feed(p.pack_fec_pkt(2, 7, gstart, total, 5555 | p.TS_LOCAL_FLAG, glen, xor_len, xor_buf), now_mono=10.01)
            if fr is not None:
                out = fr

        self.assertIsNotNone(out)
        self.assertTrue(out.fec_recovered)
        self.assertTrue(out.is_local_clock)
        self.assertEqual(out.ts_us, 5555)
        self.assertEqual(out.jpeg, payload)

    def test_fec_double_loss_in_same_group_not_recovered(self):
        r = p.FrameReassembler(max_nodes=5)
        payload = bytes((i * 19) & 0xFF for i in range(p.CHUNK_SIZE * 4))
        total = 4
        for idx in (0, 2):  # lose 1 and 3 in same group
            part = payload[idx * p.CHUNK_SIZE : (idx + 1) * p.CHUNK_SIZE]
            self.assertIsNone(r.feed(p.pack_data_pkt(0, 1, idx, total, 100, part), now_mono=1.0)[0])
        for gstart, glen, xor_len, xor_buf in p.encode_fec_groups(payload):
            self.assertIsNone(r.feed(p.pack_fec_pkt(0, 1, gstart, total, 100, glen, xor_len, xor_buf), now_mono=1.01)[0])

    def test_malformed_packets_never_crash(self):
        r = p.FrameReassembler(max_nodes=5)
        bad_packets = [
            b"",
            b"\xa5" * 10,
            # total == 0
            struct.pack(p.HDR_FMT, p.MAGIC, 0, 1, 0, 0, 100) + b"abcd",
            # cidx >= total
            struct.pack(p.HDR_FMT, p.MAGIC, 0, 1, 5, 3, 100) + b"abcd",
            # nid out of range
            struct.pack(p.HDR_FMT, p.MAGIC, 9, 1, 0, 1, 100) + b"abcd",
            # total > MAX_TOTAL_CHUNKS
            struct.pack(p.HDR_FMT, p.MAGIC, 0, 1, 0, 9999, 100) + b"abcd",
            # truncated FEC packet
            struct.pack(p.HDR_FMT, p.FEC_MAGIC, 0, 1, 0, 2, 100) + b"\x01",
            # invalid FEC group range
            struct.pack(p.HDR_FMT, p.FEC_MAGIC, 0, 1, 1, 2, 100) + struct.pack(p.FEC_SUBHDR_FMT, 4, 10) + b"\x00" * 10,
            # impossible xor_len > CHUNK_SIZE
            struct.pack(p.HDR_FMT, p.FEC_MAGIC, 0, 1, 0, 2, 100) + struct.pack(p.FEC_SUBHDR_FMT, 2, 2000) + b"\x00" * 10,
        ]
        for pkt in bad_packets:
            fr, _ = r.feed(pkt, now_mono=1.0)
            self.assertIsNone(fr)


if __name__ == "__main__":
    unittest.main()
