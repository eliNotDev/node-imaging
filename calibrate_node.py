import argparse, glob, json, os, socket, time
import cv2
import numpy as np
from PIL import Image, ImageDraw

from protocol import FrameReassembler, pack_ctrl_pkt, CMD_CAPTURE

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CALIB = os.path.join(ROOT_DIR, "calib", "node_params.json")
DEFAULT_WORLD_CALIB = os.path.join(ROOT_DIR, "calib", "world_extrinsics.json")
DEFAULT_BOARD_PDF = os.path.join(ROOT_DIR, "calib", "charuco_7x5_35mm.pdf")

SQUARES_X = 7
SQUARES_Y = 5
SQUARE_LEN_M = 0.035
MARKER_LEN_M = 0.026
DICT_ID = cv2.aruco.DICT_5X5_100


def make_board(square_len_m: float = SQUARE_LEN_M):
    marker_len_m = square_len_m * (MARKER_LEN_M / SQUARE_LEN_M)
    aruco_dict = cv2.aruco.getPredefinedDictionary(DICT_ID)
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), square_len_m, marker_len_m, aruco_dict)
    detector = cv2.aruco.CharucoDetector(board)
    return board, detector


def generate_board_png(out_path: str, width: int = 2100, height: int = 1500, square_mm: float = 35.0):
    board, _ = make_board(square_len_m=square_mm / 1000.0)
    img = board.generateImage((width, height), marginSize=60, borderBits=1)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, img)
    print(f"Saved printable ChArUco board PNG ({SQUARES_X}x{SQUARES_Y}, {width}x{height}) -> {out_path}")


def generate_board_pdf(out_path: str, paper: str = "letter", square_mm: float = 35.0, dpi: int = 300):
    """Generate a true-scale printable PDF ChArUco target with a 100 mm verification bar."""
    if paper.lower() == "a4":
        page_w_mm, page_h_mm = 297.0, 210.0  # landscape A4
    else:
        page_w_mm, page_h_mm = 279.4, 215.9  # landscape US Letter

    board_w_mm = SQUARES_X * square_mm
    board_h_mm = SQUARES_Y * square_mm
    if board_w_mm > page_w_mm - 14.0 or board_h_mm > page_h_mm - 28.0:
        raise ValueError(
            f"Board ({board_w_mm:.1f}x{board_h_mm:.1f} mm) does not fit on landscape {paper.upper()} "
            f"({page_w_mm:.1f}x{page_h_mm:.1f} mm) with margins"
        )

    px_per_mm = dpi / 25.4
    page_w_px = int(round(page_w_mm * px_per_mm))
    page_h_px = int(round(page_h_mm * px_per_mm))
    board_w_px = int(round(board_w_mm * px_per_mm))
    board_h_px = int(round(board_h_mm * px_per_mm))

    board, _ = make_board(square_len_m=square_mm / 1000.0)
    board_gray = board.generateImage((board_w_px, board_h_px), marginSize=0, borderBits=1)

    canvas = Image.new("RGB", (page_w_px, page_h_px), (255, 255, 255))
    board_rgb = Image.fromarray(cv2.cvtColor(board_gray, cv2.COLOR_GRAY2RGB))

    x0 = (page_w_px - board_w_px) // 2
    y0 = int(round(14.0 * px_per_mm))
    canvas.paste(board_rgb, (x0, y0))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([x0 - 2, y0 - 2, x0 + board_w_px + 2, y0 + board_h_px + 2], outline=(160, 160, 160), width=2)

    header = (
        f"ChArUco {SQUARES_X}x{SQUARES_Y}  |  DICT_5X5_100  |  "
        f"Square = {square_mm:.1f} mm  |  Print at 100% Actual Size (NO scaling / Fit to Page OFF)"
    )
    draw.text((x0, int(round(5.0 * px_per_mm))), header, fill=(20, 20, 20))

    bar_w_px = int(round(100.0 * px_per_mm))
    bar_x0 = (page_w_px - bar_w_px) // 2
    bar_y = y0 + board_h_px + int(round(8.0 * px_per_mm))
    draw.line([(bar_x0, bar_y), (bar_x0 + bar_w_px, bar_y)], fill=(0, 0, 0), width=6)
    for tick_mm in (0, 25, 50, 75, 100):
        tx = bar_x0 + int(round(tick_mm * px_per_mm))
        tick_h = 22 if tick_mm in (0, 50, 100) else 12
        draw.line([(tx, bar_y - tick_h), (tx, bar_y + tick_h)], fill=(0, 0, 0), width=4)
    draw.text((bar_x0, bar_y + 28), "Verify with ruler: 0 mm", fill=(20, 20, 20))
    draw.text((bar_x0 + bar_w_px - 90, bar_y + 28), "100 mm", fill=(20, 20, 20))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path, "PDF", resolution=float(dpi))
    print(
        f"Saved true-scale PDF ({paper.upper()} landscape, {SQUARES_X}x{SQUARES_Y}, "
        f"{square_mm:.1f} mm squares, {board_w_mm:.0f}x{board_h_mm:.0f} mm board, {dpi} DPI) -> {out_path}"
    )


def merge_calib_node(out_path: str, node_id: int, img_size: tuple[int, int], entry: dict):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.exists(out_path):
        with open(out_path) as f:
            data = json.load(f)
    else:
        data = {"out_size": [img_size[0], img_size[1]], "nodes": {}}
    data["out_size"] = [img_size[0], img_size[1]]
    data["nodes"][str(node_id)] = entry
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, out_path)


def compute_board_metrics(gray: np.ndarray, corners: np.ndarray) -> tuple[float, np.ndarray, set[tuple[int, int]]]:
    """Return (laplacian_sharpness_in_roi, 4D_pose_descriptor, 3x3_grid_cells)."""
    pts = corners.reshape(-1, 2)
    h, w = gray.shape[:2]
    x_min = max(0, int(np.floor(pts[:, 0].min())) - 12)
    y_min = max(0, int(np.floor(pts[:, 1].min())) - 12)
    x_max = min(w, int(np.ceil(pts[:, 0].max())) + 12)
    y_max = min(h, int(np.ceil(pts[:, 1].max())) + 12)
    roi = gray[y_min:y_max, x_min:x_max]
    sharpness = float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size > 0 else 0.0

    bw = max(1.0, float(pts[:, 0].max() - pts[:, 0].min()))
    bh = max(1.0, float(pts[:, 1].max() - pts[:, 1].min()))
    cx_norm = float(pts[:, 0].mean() / max(1.0, float(w)))
    cy_norm = float(pts[:, 1].mean() / max(1.0, float(h)))
    area_norm = float(np.sqrt((bw * bh) / max(1.0, float(w * h))))
    aspect_norm = float(np.clip(bw / bh, 0.25, 4.0) / 4.0)
    desc = np.array([cx_norm, cy_norm, area_norm, aspect_norm], dtype=np.float32)

    cells = {
        (min(2, max(0, int(3 * p[0] / w))), min(2, max(0, int(3 * p[1] / h))))
        for p in pts
    }
    return sharpness, desc, cells


def is_pose_diverse(desc: np.ndarray, accepted_descs: list[np.ndarray], min_dist: float = 0.08) -> bool:
    for prev in accepted_descs:
        if float(np.linalg.norm(desc - prev)) < min_dist:
            return False
    return True


def calibrate_from_images(images: list[np.ndarray], min_corners: int = 8, square_mm: float = 35.0) -> dict:
    board, detector = make_board(square_len_m=square_mm / 1000.0)
    all_obj = []
    all_img = []
    img_size = None

    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        img_size = (gray.shape[1], gray.shape[0])
        corners, ids, _, _ = detector.detectBoard(gray)
        if corners is None or ids is None or len(ids) < min_corners:
            continue
        obj_pts, img_pts = board.matchImagePoints(corners, ids)
        if len(obj_pts) < min_corners:
            continue
        all_obj.append(obj_pts)
        all_img.append(img_pts)

    if len(all_obj) < 6:
        raise RuntimeError(f"Only {len(all_obj)} valid ChArUco views found (need >= 6)")

    rms, K, dist, _, _ = cv2.calibrateCamera(all_obj, all_img, img_size, None, None)
    return {
        "img_size": img_size,
        "entry": {
            "K": K.tolist(),
            "dist": dist.reshape(-1).tolist(),
            "reproj_rmse_px": round(float(rms), 4),
            "num_views": len(all_obj),
            "square_mm": float(square_mm),
            "source": "charuco",
        },
    }


def calibrate_dir(
    img_dir: str,
    node_id: int,
    out_path: str,
    min_corners: int = 8,
    max_rms: float = 0.5,
    force: bool = False,
    square_mm: float = 35.0,
) -> dict:
    paths = sorted(
        p for pat in ("*.png", "*.jpg", "*.jpeg")
        for p in glob.glob(os.path.join(img_dir, pat))
    )
    imgs = [cv2.imread(p) for p in paths]
    imgs = [im for im in imgs if im is not None]
    res = calibrate_from_images(imgs, min_corners=min_corners, square_mm=square_mm)
    rms = res["entry"]["reproj_rmse_px"]
    if rms > max_rms and not force:
        raise RuntimeError(f"Node {node_id} RMS {rms:.3f}px exceeds max_rms={max_rms:.3f}px (use --force to save anyway)")
    merge_calib_node(out_path, node_id, res["img_size"], res["entry"])
    K = res["entry"]["K"]
    d = res["entry"]["dist"]
    print(
        f"[Node {node_id}] Calibrated from {res['entry']['num_views']}/{len(imgs)} views (sq={square_mm:.1f}mm) -> "
        f"RMS={rms:.3f}px, fx={K[0][0]:.2f}, fy={K[1][1]:.2f}, cx={K[0][2]:.2f}, cy={K[1][2]:.2f}, "
        f"k1={d[0]:.4f}, k2={d[1]:.4f}"
    )
    return res["entry"]


def calibrate_live_udp(
    port: int,
    node_id: int,
    samples: int,
    out_path: str,
    min_corners: int = 10,
    min_sharpness: float = 80.0,
    max_rms: float = 0.5,
    min_pose_dist: float = 0.08,
    force: bool = False,
    square_mm: float = 35.0,
    max_nodes: int = 5,
):
    _, detector = make_board(square_len_m=square_mm / 1000.0)
    reassembler = FrameReassembler(max_nodes=max(max_nodes, node_id + 1))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("0.0.0.0", port))
    print(
        f"Listening on UDP :{port} for Node {node_id} ChArUco views "
        f"(sq={square_mm:.1f}mm, target={samples}, min_corners={min_corners}, min_sharpness={min_sharpness:.0f}, max_rms={max_rms:.2f}px)..."
    )

    accepted = []
    accepted_descs: list[np.ndarray] = []
    covered_cells: set[tuple[int, int]] = set()
    blur_skips = 0
    dup_skips = 0

    try:
        while len(accepted) < samples:
            pkt, _ = sock.recvfrom(65535)
            frame, _ = reassembler.feed(pkt)
            if frame is None or frame.node_id != node_id:
                continue
            img = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            corners, ids, _, _ = detector.detectBoard(gray)
            if corners is None or ids is None or len(ids) < min_corners:
                continue

            sharp, desc, cells = compute_board_metrics(gray, corners)
            if sharp < min_sharpness:
                blur_skips += 1
                continue
            if not is_pose_diverse(desc, accepted_descs, min_dist=min_pose_dist):
                dup_skips += 1
                continue

            accepted.append(img)
            accepted_descs.append(desc)
            covered_cells |= cells
            print(
                f"  view {len(accepted)}/{samples} | corners={len(ids)} | sharp={sharp:.0f} | grid={len(covered_cells)}/9"
                f"  (skipped blur={blur_skips}, dup={dup_skips})",
                flush=True,
            )
    finally:
        sock.close()

    res = calibrate_from_images(accepted, min_corners=8, square_mm=square_mm)
    rms = res["entry"]["reproj_rmse_px"]
    if rms > max_rms and not force:
        raise RuntimeError(
            f"Node {node_id} calibration REJECTED: RMS={rms:.3f}px > max_rms={max_rms:.3f}px "
            f"(recapture with better lighting/coverage, or pass --force)"
        )
    merge_calib_node(out_path, node_id, res["img_size"], res["entry"])
    print(f"Saved Node {node_id} calibration -> {out_path} (RMS={rms:.3f}px, grid={len(covered_cells)}/9)")


def calibrate_world_live_udp(
    port: int,
    trigger_port: int,
    trigger_target: str,
    calib_path: str,
    world_out: str,
    num_nodes: int = 5,
    square_mm: float = 35.0,
    min_corners: int = 6,
    timeout_s: float = 5.0,
):
    from world_calib import calibrate_world_from_frames

    if not os.path.exists(calib_path):
        raise FileNotFoundError(f"Intrinsics file not found: {calib_path}")
    with open(calib_path) as f:
        calib_nodes = json.load(f).get("nodes", {})

    reassembler = FrameReassembler(max_nodes=num_nodes)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.25)

    trig = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if trigger_target.endswith(".255"):
        trig.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    frames: dict[int, np.ndarray] = {}
    try:
        trig.sendto(pack_ctrl_pkt(CMD_CAPTURE, 1, int(time.time() * 1e6)), (trigger_target, trigger_port))
        deadline = time.monotonic() + timeout_s
        while len(frames) < num_nodes and time.monotonic() < deadline:
            try:
                pkt, _ = sock.recvfrom(65535)
            except socket.timeout:
                continue
            fr, _ = reassembler.feed(pkt)
            if fr is None:
                continue
            img = cv2.imdecode(np.frombuffer(fr.jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                frames[fr.node_id] = img
    finally:
        sock.close()
        trig.close()

    if not frames:
        raise RuntimeError("No frames received for world calibration")

    res = calibrate_world_from_frames(
        frames, calib_nodes, square_len_m=square_mm / 1000.0,
        min_corners=min_corners, out_path=world_out, already_undistorted=False,
    )
    print(f"World calibration: {len(res['nodes'])}/{num_nodes} nodes solved -> {world_out}")
    for nid, info in res["nodes"].items():
        print(f"  Node {nid}: corners={info['num_corners']} reproj={info['reproj_err_px']:.3f}px")
    for nid, err in res["errors"].items():
        print(f"  Node {nid}: SKIPPED ({err})")


def main():
    ap = argparse.ArgumentParser(description="ChArUco camera calibration for ESP32-S3 OV5640 nodes")
    ap.add_argument("--print-board", nargs="?", const=DEFAULT_BOARD_PDF, default=None,
                    help="Generate printable ChArUco board PDF (default) or PNG at path")
    ap.add_argument("--paper", choices=["letter", "a4"], default="letter")
    ap.add_argument("--square-mm", type=float, default=35.0)
    ap.add_argument("--from-dir", default=None, help="Directory of calibration images for one node")
    ap.add_argument("--all-sim-dir", default=None, help="Directory containing node_0/, node_1/, ... subdirs")
    ap.add_argument("--live-udp", action="store_true", help="Capture calibration views live over UDP")
    ap.add_argument("--calibrate-world", action="store_true", help="Capture all nodes over UDP and solve metric floor extrinsics")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--trigger-port", type=int, default=5006)
    ap.add_argument("--trigger-target", default="255.255.255.255")
    ap.add_argument("--num-nodes", type=int, default=5)
    ap.add_argument("--node-id", type=int, default=0)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--min-corners", type=int, default=8)
    ap.add_argument("--min-sharpness", type=float, default=80.0)
    ap.add_argument("--max-rms", type=float, default=0.5)
    ap.add_argument("--force", action="store_true", help="Save calibration even if RMS exceeds --max-rms")
    ap.add_argument("--out", default=DEFAULT_CALIB)
    ap.add_argument("--world-out", default=DEFAULT_WORLD_CALIB)
    args = ap.parse_args()

    if args.print_board:
        if args.print_board.lower().endswith(".pdf"):
            generate_board_pdf(args.print_board, paper=args.paper, square_mm=args.square_mm)
        else:
            generate_board_png(args.print_board, square_mm=args.square_mm)
        return

    if args.calibrate_world:
        calibrate_world_live_udp(
            args.port, args.trigger_port, args.trigger_target, args.out, args.world_out,
            num_nodes=args.num_nodes, square_mm=args.square_mm, min_corners=min(6, args.min_corners),
        )
        return

    if args.all_sim_dir:
        node_dirs = sorted(
            d for d in os.listdir(args.all_sim_dir)
            if d.startswith("node_") and os.path.isdir(os.path.join(args.all_sim_dir, d))
        )
        for nd in node_dirs:
            nid = int(nd.split("_")[1])
            calibrate_dir(
                os.path.join(args.all_sim_dir, nd), nid, args.out,
                min_corners=args.min_corners, max_rms=args.max_rms, force=args.force, square_mm=args.square_mm,
            )
        print(f"Merged {len(node_dirs)} nodes into {args.out}")
        return

    if args.from_dir:
        calibrate_dir(
            args.from_dir, args.node_id, args.out,
            min_corners=args.min_corners, max_rms=args.max_rms, force=args.force, square_mm=args.square_mm,
        )
        return

    if args.live_udp:
        calibrate_live_udp(
            args.port, args.node_id, args.samples, args.out,
            min_corners=max(10, args.min_corners),
            min_sharpness=args.min_sharpness,
            max_rms=args.max_rms,
            force=args.force,
            square_mm=args.square_mm,
            max_nodes=args.num_nodes,
        )
        return

    ap.print_help()


if __name__ == "__main__":
    main()
