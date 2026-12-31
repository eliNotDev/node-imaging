import asyncio
import json
import os
import sys
import unittest

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from dashboard import PipelineState, create_app
from scene_modes import EMPTY_COLS, EMPTY_PTS


class TestDashboardStateAndAPI(unittest.TestCase):
    def _make_state(self):
        return PipelineState(root_dir=ROOT_DIR, num_nodes=2, has_gt=False)

    def test_lazy_jpeg_and_fast_mad(self):
        st = self._make_state()
        img1 = np.full((120, 160, 3), 50, dtype=np.uint8)
        img2 = np.full((120, 160, 3), 80, dtype=np.uint8)
        st.record_complete_frame(0, 1, 1000, b"raw1", img1, is_local_clock=False, fec_recovered=True)
        # Before get_frame("undist"), undist_jpg must NOT have been encoded yet
        self.assertIsNone(st.nodes[0]["undist_jpg"])
        data, mime, seq = st.get_frame(0, "undist")
        self.assertEqual(mime, "image/jpeg")
        self.assertEqual(seq, 1)
        self.assertTrue(data.startswith(b"\xff\xd8"))
        # Calling again returns cached bytes
        data2, _, seq2 = st.get_frame(0, "undist")
        self.assertIs(data, data2)
        self.assertEqual(seq2, 1)

        st.record_complete_frame(0, 2, 2000, b"raw2", img2, is_local_clock=True)
        snap = st.snapshot_state()
        self.assertEqual(snap["nodes"][0]["motion_mad"], 30.0)
        self.assertEqual(snap["nodes"][0]["fec_recovered"], 1)
        self.assertEqual(snap["system"]["clock_sync"], "mixed")
        self.assertIsNone(snap["system"]["live_skew_ms"])
        self.assertFalse(snap["system"]["has_gt"])

    def test_in_memory_glb_export_and_sse_route(self):
        st = self._make_state()
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        cols = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
        faces = np.array([[0, 1, 2]], dtype=np.uint32)
        st.record_cloud(pts, cols, EMPTY_PTS, EMPTY_COLS)
        st.record_mesh(pts, faces, cols, EMPTY_PTS, EMPTY_COLS)

        app = create_app(st, root_dir=ROOT_DIR)
        routes = {r.path for r in app.routes}
        self.assertIn("/api/events", routes)
        self.assertIn("/api/export/latest.glb", routes)
        self.assertIn("/api/export/latest_mesh.glb", routes)
        self.assertIn("/static", routes)

        # Call export endpoints directly without needing httpx TestClient
        ep_map = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
        r_pts = ep_map["/api/export/latest.glb"]()
        r_mesh = ep_map["/api/export/latest_mesh.glb"]()
        self.assertEqual(r_pts.media_type, "model/gltf-binary")
        self.assertTrue(r_pts.body.startswith(b"glTF"))
        self.assertEqual(r_mesh.media_type, "model/gltf-binary")
        self.assertTrue(r_mesh.body.startswith(b"glTF"))

    def test_update_batch_mesh_stats_and_control_fields(self):
        st = self._make_state()
        st.record_batch({
            "batch_idx": 7,
            "inter_node_skew_ms": 1.2,
            "clock_sync": "tsf",
            "static_quality_metrics": {"mesh": None, "mesh_mb": 0.0},
        }, {})
        st.update_batch_mesh_stats(7, {"num_faces": 1234, "tsdf_ms": 45.0, "voxel_res": 360}, 0.42)
        self.assertEqual(st.batches[-1]["static_quality_metrics"]["mesh"]["num_faces"], 1234)
        self.assertEqual(st.batches[-1]["static_quality_metrics"]["mesh_mb"], 0.42)


if __name__ == "__main__":
    unittest.main()
