import json, os, random, subprocess, sys
import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from scene_modes import make_distortion_map

SIM_CALIB = os.path.join(ROOT_DIR, "sim_calib")
PINHOLE_META = os.path.join(SIM_CALIB, "pinhole_meta.json")
ORACLE_PATH = os.path.join(SIM_CALIB, "oracle_params.json")
CHARUCO_OUT = os.path.join(ROOT_DIR, "calib", "node_params_charuco.json")
REPORT_PATH = os.path.join(SIM_CALIB, "validation_report.json")


def main():
    with open(PINHOLE_META) as f:
        meta = json.load(f)
    w, h = meta["out_size"]
    K_base = np.array(meta["K_out"], dtype=np.float64)
    K_render = np.array(meta["K_render"], dtype=np.float64)
    pinholes = [cv2.imread(p) for p in meta["poses"]]

    rng = random.Random(101)
    np_rng = np.random.default_rng(101)
    oracle = {"out_size": [w, h], "nodes": {}}

    for nid in range(5):
        K_node = K_base.copy()
        # Realistic OV5640 variance: focal +/-15 px, decentered principal point +/-18/14 px
        K_node[0, 0] += rng.uniform(-15.0, 15.0)
        K_node[1, 1] += rng.uniform(-15.0, 15.0)
        K_node[0, 2] += rng.uniform(-18.0, 18.0)
        K_node[1, 2] += rng.uniform(-14.0, 14.0)
        dist = np.array([
            rng.uniform(-0.29, -0.20),
            rng.uniform(0.05, 0.12),
            rng.uniform(-0.0025, 0.0025),
            rng.uniform(-0.0025, 0.0025),
            0.0,
        ], dtype=np.float64)
        oracle["nodes"][str(nid)] = {"K": K_node.tolist(), "dist": dist.tolist()}

        mx, my = make_distortion_map(w, h, K_node, dist, K_render)
        ndir = os.path.join(SIM_CALIB, f"node_{nid}")
        os.makedirs(ndir, exist_ok=True)
        for idx, ph in enumerate(pinholes):
            distorted = cv2.remap(ph, mx, my, cv2.INTER_LINEAR)
            noise = np_rng.normal(0.0, 2.0, distorted.shape).astype(np.float32)
            degraded = np.clip(distorted.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(ndir, f"pose_{idx:02d}.jpg"), degraded, [int(cv2.IMWRITE_JPEG_QUALITY), 75])

    with open(ORACLE_PATH, "w") as f:
        json.dump(oracle, f, indent=2)

    if os.path.exists(CHARUCO_OUT):
        os.remove(CHARUCO_OUT)

    subprocess.check_call([
        sys.executable,
        os.path.join(ROOT_DIR, "calibrate_node.py"),
        "--all-sim-dir", SIM_CALIB,
        "--out", CHARUCO_OUT,
    ])

    with open(CHARUCO_OUT) as f:
        est = json.load(f)

    report = {"nodes": {}}
    print("\n=== ChArUco Estimation Error vs Oracle ===")
    print(f"{'Node':<6} {'Views':<6} {'RMS(px)':<9} {'dfx':<8} {'dfy':<8} {'dcx':<8} {'dcy':<8} {'dk1':<9}")
    for nid_str, o in oracle["nodes"].items():
        e = est["nodes"][nid_str]
        Ko, Ke = np.array(o["K"]), np.array(e["K"])
        do, de = np.array(o["dist"]), np.array(e["dist"])
        row = {
            "num_views": e["num_views"],
            "reproj_rmse_px": e["reproj_rmse_px"],
            "dfx": round(float(Ke[0, 0] - Ko[0, 0]), 2),
            "dfy": round(float(Ke[1, 1] - Ko[1, 1]), 2),
            "dcx": round(float(Ke[0, 2] - Ko[0, 2]), 2),
            "dcy": round(float(Ke[1, 2] - Ko[1, 2]), 2),
            "dk1": round(float(de[0] - do[0]), 4),
            "oracle_k1": round(float(do[0]), 4),
            "est_k1": round(float(de[0]), 4),
        }
        report["nodes"][nid_str] = row
        print(
            f"Node {nid_str:<1} {row['num_views']:<6} {row['reproj_rmse_px']:<9.3f} "
            f"{row['dfx']:+<8.2f} {row['dfy']:+<8.2f} {row['dcx']:+<8.2f} {row['dcy']:+<8.2f} {row['dk1']:+<9.4f}"
        )

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved validation report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
