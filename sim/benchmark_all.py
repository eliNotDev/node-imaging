import json, os, random, time
import cv2
import numpy as np
import torch
from depth_anything_3.api import DepthAnything3

import sys
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
from dashboard import compute_pose_metrics
from scene_modes import make_distortion_map

OUT_DIR = os.path.join(ROOT_DIR, "sim_bench")
os.makedirs(OUT_DIR, exist_ok=True)


def prepare_views(tag, gt_path, oracle_nodes, est_nodes=None, undistort=True):
    with open(gt_path) as f:
        meta = json.load(f)
    w, h = meta["out_size"]
    K_render = np.array(meta["K_render"], dtype=np.float64)
    np_rng = np.random.default_rng(7)
    sdir = os.path.join(OUT_DIR, tag)
    os.makedirs(sdir, exist_ok=True)
    paths = []

    for cam in meta["cameras"]:
        nid = str(cam["node_id"])
        pinhole = cv2.imread(cam["image"])
        Ko = np.array(oracle_nodes[nid]["K"], dtype=np.float64)
        do = np.array(oracle_nodes[nid]["dist"], dtype=np.float64)
        mx_d, my_d = make_distortion_map(w, h, Ko, do, K_render)
        distorted = cv2.remap(pinhole, mx_d, my_d, cv2.INTER_LINEAR)
        noise = np_rng.normal(0.0, 2.5, distorted.shape).astype(np.float32)
        degraded = np.clip(distorted.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", degraded, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)

        if undistort:
            cfg = est_nodes[nid] if est_nodes is not None else oracle_nodes[nid]
            Ke = np.array(cfg["K"], dtype=np.float64)
            de = np.array(cfg["dist"], dtype=np.float64)
            new_K, _ = cv2.getOptimalNewCameraMatrix(Ke, de, (w, h), alpha=0.0)
            mx_u, my_u = cv2.initUndistortRectifyMap(Ke, de, None, new_K, (w, h), cv2.CV_32FC1)
            out_img = cv2.remap(decoded, mx_u, my_u, cv2.INTER_LINEAR)
        else:
            out_img = decoded

        p = os.path.join(sdir, f"node_{nid}.jpg")
        cv2.imwrite(p, out_img)
        paths.append(p)
    return paths


def main():
    model_name = "depth-anything/DA3-LARGE-1.1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {model_name} onto {device}...", flush=True)
    model = DepthAnything3.from_pretrained(model_name).to(device)

    gt65 = os.path.join(ROOT_DIR, "sim_frames", "gt_cameras.json")
    gt120 = os.path.join(ROOT_DIR, "sim_frames_fov120", "gt_cameras.json")
    oracle_calib_path = os.path.join(ROOT_DIR, "sim_calib", "oracle_params.json")
    charuco_calib_path = os.path.join(ROOT_DIR, "calib", "node_params_charuco.json")

    with open(oracle_calib_path) as f:
        oracle65 = json.load(f)["nodes"]
    with open(charuco_calib_path) as f:
        charuco65 = json.load(f)["nodes"]

    # Build 120° FOV wide-angle oracle distortion (k1 in [-0.44, -0.36])
    with open(gt120) as f:
        meta120 = json.load(f)
    rng120 = random.Random(42)
    oracle120 = {}
    for cam in meta120["cameras"]:
        nid = str(cam["node_id"])
        oracle120[nid] = {
            "K": meta120["K_out"],
            "dist": [rng120.uniform(-0.44, -0.36), rng120.uniform(0.10, 0.16), rng120.uniform(-0.002, 0.002), rng120.uniform(-0.002, 0.002), 0.0],
        }

    scenarios = [
        ("fov65_oracle",  "65° FOV — Oracle Calib (Undistorted)",          gt65,  oracle65,  None,      True),
        ("fov65_charuco", "65° FOV — ChArUco Calib (decentered OV5640)",   gt65,  oracle65,  charuco65, True),
        ("fov65_raw",     "65° FOV — Uncalibrated (Raw Distorted)",        gt65,  oracle65,  None,      False),
        ("fov120_oracle", "120° FOV — Oracle Calib (k1≈-0.40)",            gt120, oracle120, None,      True),
        ("fov120_raw",    "120° FOV — Uncalibrated (k1≈-0.40)",            gt120, oracle120, None,      False),
    ]

    results = []
    print("\n=== Benchmark Results (DA3-LARGE-1.1) ===")
    print(f"{'Scenario':<48} {'Time(s)':<9} {'ATE(cm)':<9} {'Max(cm)':<9} {'Rot(deg)':<9}")
    for tag, label, gt_path, oracle_n, est_n, undist in scenarios:
        paths = prepare_views(tag, gt_path, oracle_n, est_nodes=est_n, undistort=undist)
        torch.cuda.empty_cache()
        t0 = time.monotonic()
        with torch.no_grad():
            pred = model.inference(paths)
        dt = time.monotonic() - t0
        pm = compute_pose_metrics(pred.extrinsics, gt_path)
        row = {
            "tag": tag,
            "label": label,
            "time_s": round(dt, 3),
            "ate_rmse_cm": round(pm["ate_rmse_m"] * 100.0, 2) if pm else None,
            "ate_max_cm": round(pm["ate_max_m"] * 100.0, 2) if pm else None,
            "rot_mean_deg": round(pm["rot_err_mean_deg"], 2) if pm else None,
            "rot_max_deg": round(pm["rot_err_max_deg"], 2) if pm else None,
            "conf_mean": round(float(np.mean(pred.conf)), 3) if pred.conf is not None else None,
        }
        results.append(row)
        print(f"{label:<48} {row['time_s']:<9.2f} {row['ate_rmse_cm']:<9.2f} {row['ate_max_cm']:<9.2f} {row['rot_mean_deg']:<9.2f}", flush=True)

    out_json = os.path.join(ROOT_DIR, "da3_out", "benchmarks.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"model": model_name, "results": results}, f, indent=2)
    print(f"\nSaved benchmarks -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
