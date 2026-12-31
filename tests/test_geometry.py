import os
import struct
import sys
import unittest

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import scene_modes as sm
from calibrate_node import make_board
from world_calib import calibrate_world_from_frames


class _FakePred:
    def __init__(self, depth, conf, extrinsics, intrinsics, processed_images):
        self.depth = depth
        self.conf = conf
        self.extrinsics = extrinsics
        self.intrinsics = intrinsics
        self.processed_images = processed_images


def _make_synthetic_rig(n=5, h=96, w=128):
    # Cameras arranged in an arc looking at origin (0, 0.2, 0) from +Z side
    exts = []
    ixts = []
    depths = []
    confs = []
    imgs = []
    fx = 110.0
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    target = np.array([0.0, 0.2, 0.0], dtype=np.float64)
    for i, deg in enumerate(np.linspace(-45.0, 45.0, n)):
        rad = np.radians(deg)
        cam_pos = np.array([1.8 * np.sin(rad), 0.9, 1.8 * np.cos(rad)], dtype=np.float64)
        z_fwd = (target - cam_pos)
        z_fwd /= np.linalg.norm(z_fwd)
        world_up = np.array([0.0, 1.0, 0.0])
        x_right = np.cross(z_fwd, world_up)
        x_right /= np.linalg.norm(x_right)
        y_down = np.cross(z_fwd, x_right)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0] = x_right
        c2w[:3, 1] = y_down
        c2w[:3, 2] = z_fwd
        c2w[:3, 3] = cam_pos
        w2c = np.linalg.inv(c2w).astype(np.float32)
        exts.append(w2c)
        ixts.append(K.copy())

        # Render depth of floor plane y=0 for every pixel
        us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        dirs_cam = np.stack([(us - w / 2.0) / fx, (vs - h / 2.0) / fx, np.ones_like(us)], axis=-1)
        dirs_w = dirs_cam @ c2w[:3, :3].T
        t = np.where(dirs_w[..., 1] < -1e-4, -cam_pos[1] / np.where(dirs_w[..., 1] < -1e-4, dirs_w[..., 1], -1.0), 3.0)
        t = np.clip(t, 0.4, 4.5).astype(np.float32)
        depths.append(t)
        confs.append(np.full((h, w), 2.0, dtype=np.float32))
        imgs.append(np.full((h, w, 3), 120 + i * 20, dtype=np.uint8))

    return _FakePred(
        np.stack(depths, axis=0),
        np.stack(confs, axis=0),
        np.stack(exts, axis=0),
        np.stack(ixts, axis=0),
        np.stack(imgs, axis=0),
    )


class TestGeometry(unittest.TestCase):
    def test_umeyama_sim3_exact_recovery(self):
        rng = np.random.default_rng(7)
        src = rng.normal(size=(12, 3))
        theta = 0.6
        R_gt = np.array([
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ])
        s_gt = 2.35
        t_gt = np.array([1.2, -0.5, 0.8])
        dst = (s_gt * (R_gt @ src.T)).T + t_gt
        s, R, t = sm.umeyama_sim3(src, dst)
        self.assertAlmostEqual(s, s_gt, places=5)
        np.testing.assert_allclose(R, R_gt, atol=1e-5)
        np.testing.assert_allclose(t, t_gt, atol=1e-5)

    def test_multiview_consistency_cuda_matches_cpu(self):
        pred = _make_synthetic_rig(n=5, h=80, w=100)
        valid = np.ones_like(pred.depth, dtype=bool)
        cpu_m = sm._multiview_consistency_cpu(pred.depth, pred.intrinsics, pred.extrinsics, valid, rel_tol=0.06)
        import torch
        if torch.cuda.is_available():
            cuda_m = sm._multiview_consistency_cuda(pred.depth, pred.intrinsics, pred.extrinsics, valid, rel_tol=0.06)
            diff_frac = float(np.mean(cpu_m != cuda_m))
            self.assertLess(diff_frac, 0.001, f"CUDA vs CPU diff too high: {diff_frac:.5f}")
        self.assertGreater(float(cpu_m.mean()), 0.5)

    def test_leveling_transform_produces_horizontal_floor(self):
        pred = _make_synthetic_rig(n=5, h=96, w=128)
        # Apply arbitrary 25-degree roll+pitch tilt to extrinsics
        ang = np.radians(25.0)
        R_tilt = np.array([
            [1.0, 0.0, 0.0],
            [0.0, np.cos(ang), -np.sin(ang)],
            [0.0, np.sin(ang), np.cos(ang)],
        ])
        T_tilt = np.eye(4)
        T_tilt[:3, :3] = R_tilt
        tilted_exts = np.stack([e @ np.linalg.inv(T_tilt) for e in pred.extrinsics], axis=0).astype(np.float32)
        pred_t = _FakePred(pred.depth, pred.conf, tilted_exts, pred.intrinsics, pred.processed_images)
        valid = np.ones_like(pred.depth, dtype=bool)
        A = sm.compute_leveling_transform(pred_t, valid, num_base_nodes=5)
        pts, _, _ = sm._backproject_with_mask(pred_t.depth, pred_t.intrinsics, pred_t.extrinsics, pred_t.processed_images, valid, A)
        # Floor median Y should be ~0 and camera centers on +Z
        self.assertLess(abs(float(np.median(pts[:, 1]))), 0.08)
        apices = np.stack([(A @ np.linalg.inv(sm._as_homogeneous44(e)))[:3, 3] for e in tilted_exts], axis=0)
        self.assertGreater(float(apices[:, 2].mean()), 0.0)

    def test_tsdf_scale_invariant_and_packs_normals(self):
        pred = _make_synthetic_rig(n=5, h=96, w=128)
        valid = np.ones_like(pred.depth, dtype=bool)
        A_unit = np.eye(4, dtype=np.float64)
        A_scaled = np.eye(4, dtype=np.float64)
        A_scaled[:3, :3] *= 1.65

        v1, f1, c1, n1, s1 = sm.build_tsdf_mesh(
            pred, A_unit, valid, scene_scale=3.0, vbg_div=120.0, taubin_iters=0, bilateral=False, return_normals=True
        )
        v2, f2, c2, n2, s2 = sm.build_tsdf_mesh(
            pred, A_scaled, valid, scene_scale=3.0, vbg_div=120.0, taubin_iters=0, bilateral=False, return_normals=True
        )
        self.assertGreater(len(f1), 50)
        self.assertGreater(len(f2), 50)
        # Face count should stay closely matched under 1.65x Sim(3) scale!
        ratio = len(f2) / max(1, len(f1))
        self.assertGreater(ratio, 0.7)
        self.assertLess(ratio, 1.35)
        self.assertEqual(n2.shape, v2.shape)

        # Verify pack_binary_mesh appends int8 normals cleanly
        blob = sm.pack_binary_mesh(3, v2, f2, c2, sm.EMPTY_PTS, sm.EMPTY_COLS, vnorms=n2)
        seq, nv, nf, nl = struct.unpack("<IIII", blob[:16])
        self.assertEqual((seq, nv, nf, nl), (3, len(v2), len(f2), 0))
        expected_len = 16 + nv * 12 + nf * 12 + nl * 12 + nv * 3 + nl * 3 + nv * 3
        self.assertEqual(len(blob), expected_len)

    def test_voxel_dedup_float32_and_locked_voxel_size(self):
        rng = np.random.default_rng(1)
        pts = rng.uniform(-1.0, 1.0, size=(5000, 3)).astype(np.float32)
        cols = rng.integers(0, 255, size=(5000, 3), dtype=np.uint8)
        w = np.ones(5000, dtype=np.float32)
        dp, dc, dw, st = sm.voxel_deduplicate_points(pts, cols, w, voxel_size=0.05, max_points=10000)
        self.assertEqual(dp.dtype, np.float32)
        self.assertEqual(dc.dtype, np.uint8)
        self.assertEqual(st["raw_points"], 5000)
        self.assertLessEqual(st["dedup_points"], 5000)

    def test_keyframe_bank_diversity_eviction(self):
        bank = sm.KeyframeBank(max_keyframes=7, min_mad_diff=3.0)
        base = [np.full((60, 80, 3), i * 30, dtype=np.uint8) for i in range(5)]
        bank.set_base(base)
        # Near-duplicate of base[0] should be rejected
        self.assertEqual(bank.add_keyframe(0, base[0] + 1), 5)
        # Distinct frames should be accepted and capped at max_keyframes=7
        self.assertEqual(bank.add_keyframe(0, np.full((60, 80, 3), 200, dtype=np.uint8)), 6)
        self.assertEqual(bank.add_keyframe(1, np.full((60, 80, 3), 210, dtype=np.uint8)), 7)
        # Adding a much more distinct frame should still keep count at 7
        self.assertEqual(bank.add_keyframe(2, np.full((60, 80, 3), 255, dtype=np.uint8)), 7)

    def test_dynamic_scene_tracker_leveled_and_consensus(self):
        pred = _make_synthetic_rig(n=5, h=96, w=128)
        tracker = sm.DynamicSceneTracker(num_nodes=5)
        pts, cols, lpts, lcols, m = tracker.lock_from_prediction(pred, (96, 128))
        self.assertTrue(m["rig_locked"])
        self.assertGreater(len(pts), 100)
        pts2, cols2, _, _, m2 = tracker.process(pred)
        self.assertEqual(m2["dynamic_pts"], 0)

    def test_world_calib_recovers_board_pose(self):
        board, _ = make_board(square_len_m=0.035)
        bimg = board.generateImage((700, 500), marginSize=40, borderBits=1)
        bgr = cv2.cvtColor(bimg, cv2.COLOR_GRAY2BGR)
        # Warp board image as if seen by a calibrated pinhole camera
        w, h = 800, 600
        fx = 610.0
        K = np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        canvas[50:550, 50:750] = bgr
        calib_nodes = {"0": {"K": K.tolist(), "dist": [0.0, 0.0, 0.0, 0.0, 0.0]}}
        res = calibrate_world_from_frames({0: canvas}, calib_nodes, square_len_m=0.035, min_corners=6, already_undistorted=True)
        self.assertIn("0", res["nodes"])
        self.assertLess(res["nodes"]["0"]["reproj_err_px"], 1.0)


if __name__ == "__main__":
    unittest.main()
