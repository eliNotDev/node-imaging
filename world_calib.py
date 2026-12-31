"""Multi-camera ChArUco metric world extrinsic calibration (meters, Y-up floor at Y=0)."""

import json
import os
from typing import Any, Optional

import cv2
import numpy as np


def _get_isotropic_new_k(K: np.ndarray, dist: np.ndarray, w: int, h: int) -> np.ndarray:
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0.0)
    f_iso = max(float(new_K[0, 0]), float(new_K[1, 1]))
    new_K[0, 0] = f_iso
    new_K[1, 1] = f_iso
    return new_K


def calibrate_world_from_frames(
    bgr_by_node: dict[int, np.ndarray],
    calib_nodes: dict[str, Any],
    square_len_m: float = 0.035,
    min_corners: int = 6,
    out_path: Optional[str] = None,
    already_undistorted: bool = True,
) -> dict[str, Any]:
    """Estimate metric camera extrinsics (w2c/c2w) from a shared ChArUco board on the floor.

    Board coordinate frame is mapped to Y-up glTF/Three.js world coordinates:
      board +X -> world +X
      board +Y -> world -Z
      board +Z (out of table) -> world +Y (up, floor plane Y=0)
    """
    from calibrate_node import make_board

    board, detector = make_board(square_len_m=square_len_m)
    # Orthogonal right-handed conversion from OpenCV board coords (Z up) to Y-up world (Z toward viewer)
    # R_b2w * [x, y, z]^T = [x, z, -y]^T   (det = +1)
    R_b2w = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float64)
    T_b2w = np.eye(4, dtype=np.float64)
    T_b2w[:3, :3] = R_b2w
    T_w2b = T_b2w.T

    nodes_out: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for nid in sorted(bgr_by_node.keys()):
        img = bgr_by_node[nid]
        if img is None:
            errors[str(nid)] = "missing image"
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        h, w = gray.shape[:2]

        cnode = calib_nodes.get(str(nid))
        if cnode is None:
            errors[str(nid)] = "missing intrinsics in node_params.json"
            continue

        K_raw = np.asarray(cnode["K"], dtype=np.float64)
        dist_raw = np.asarray(cnode["dist"], dtype=np.float64)
        if already_undistorted:
            K_use = _get_isotropic_new_k(K_raw, dist_raw, w, h)
            dist_use = np.zeros(5, dtype=np.float64)
        else:
            K_use = K_raw
            dist_use = dist_raw

        corners, ids, _, _ = detector.detectBoard(gray)
        if corners is None or ids is None or len(ids) < min_corners:
            found = 0 if ids is None else int(len(ids))
            errors[str(nid)] = f"only {found} ChArUco corners (need >= {min_corners})"
            continue

        obj_pts, img_pts = board.matchImagePoints(corners, ids)
        if len(obj_pts) < min_corners:
            errors[str(nid)] = f"only {len(obj_pts)} matched board points (need >= {min_corners})"
            continue

        ok, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, K_use, dist_use, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            errors[str(nid)] = "solvePnP failed"
            continue

        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K_use, dist_use)
        err_px = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts.reshape(-1, 2)) ** 2, axis=1))))

        R_b2c, _ = cv2.Rodrigues(rvec)
        T_b2c = np.eye(4, dtype=np.float64)
        T_b2c[:3, :3] = R_b2c
        T_b2c[:3, 3] = tvec.reshape(3)

        # World-to-camera in metric Y-up world coordinates
        T_w2c = T_b2c @ T_w2b
        T_c2w = np.linalg.inv(T_w2c)

        nodes_out[str(nid)] = {
            "K": K_use.tolist(),
            "w2c": T_w2c.tolist(),
            "c2w": T_c2w.tolist(),
            "reproj_err_px": round(err_px, 4),
            "num_corners": int(len(obj_pts)),
            "img_size": [int(w), int(h)],
        }

    result = {
        "units": "meters",
        "coord_frame": "y_up_floor_y0",
        "square_len_m": float(square_len_m),
        "nodes": nodes_out,
        "errors": errors,
    }

    if out_path is not None and len(nodes_out) > 0:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(result, f, indent=2)
        os.replace(tmp, out_path)

    return result


def load_world_extrinsics(path: str) -> Optional[dict[str, Any]]:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict) or not data.get("nodes"):
            return None
        return data
    except Exception:
        return None
