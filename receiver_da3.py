import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import json
import os
import queue
import socket
import threading
import time
import urllib.request

import cv2
import numpy as np
import torch
from depth_anything_3.api import DepthAnything3

from dashboard import PipelineState, compute_pose_metrics, start_dashboard_server
from protocol import (
    CMD_CAPTURE,
    CMD_MOVE_NODE,
    CMD_RESET_NODES,
    CMD_SET_SIM_SCENE,
    FrameReassembler,
    pack_ctrl_pkt,
)
from scene_modes import (
    AsyncTSDFWorker,
    DynamicSceneTracker,
    KeyframeBank,
    RobustAnchorAligner,
    _apply_T,
    build_point_cloud_in_memory,
)
from world_calib import calibrate_world_from_frames, load_world_extrinsics

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_undistort_maps(calib_path: str):
    """Load calibration JSON -> (maps_by_nid, new_Ks_by_nid, raw_nodes_dict)."""
    with open(calib_path) as f:
        cfg = json.load(f)
    w, h = cfg["out_size"]
    maps = {}
    new_Ks = {}
    raw_nodes = cfg.get("nodes", {})
    for nid_str, p in raw_nodes.items():
        nid = int(nid_str)
        K = np.array(p["K"], dtype=np.float64)
        dist = np.array(p["dist"], dtype=np.float64)
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0.0)
        f_iso = max(float(new_K[0, 0]), float(new_K[1, 1]))
        new_K[0, 0] = f_iso
        new_K[1, 1] = f_iso
        maps[nid] = cv2.initUndistortRectifyMap(K, dist, None, new_K, (w, h), cv2.CV_32FC1)
        new_Ks[nid] = new_K.astype(np.float32)
    return maps, new_Ks, raw_nodes


def _compute_array_stats(arr: np.ndarray, num_nodes: int) -> dict:
    per_node = []
    for i in range(min(num_nodes, arr.shape[0])):
        vals = arr[i]
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            per_node.append({"node_id": i, "min": 0.0, "mean": 0.0, "max": 0.0})
        else:
            per_node.append({
                "node_id": i,
                "min": round(float(finite.min()), 4),
                "mean": round(float(finite.mean()), 4),
                "max": round(float(finite.max()), 4),
            })
    all_finite = arr[np.isfinite(arr)]
    if all_finite.size == 0:
        return {"min": 0.0, "mean": 0.0, "max": 0.0, "per_node": per_node}
    return {
        "min": round(float(all_finite.min()), 4),
        "mean": round(float(all_finite.mean()), 4),
        "max": round(float(all_finite.max()), 4),
        "per_node": per_node,
    }


def _colorize_depth(depth_map: np.ndarray) -> bytes:
    finite = np.isfinite(depth_map)
    if not np.any(finite):
        vis = np.zeros((*depth_map.shape, 3), dtype=np.uint8)
    else:
        lo, hi = np.percentile(depth_map[finite], [2.0, 98.0])
        if hi <= lo:
            hi = lo + 1e-6
        norm = np.clip((depth_map - lo) / (hi - lo), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    return buf.tobytes() if ok else b""


def udp_receiver_loop(
    sock: socket.socket,
    state: PipelineState,
    calib_path: str,
    calib_holder: dict,
    calib_lock: threading.Lock,
    num_nodes: int,
    latest_frames: dict,
    node_ips: dict,
    frame_lock: threading.Lock,
    frames_ready: threading.Event,
    stop_event: threading.Event,
):
    reassembler = FrameReassembler(max_nodes=num_nodes)
    undist_maps = None
    cached_mtime = 0.0

    sock.settimeout(0.5)
    while not stop_event.is_set():
        try:
            pkt, addr = sock.recvfrom(65535)
        except socket.timeout:
            continue
        except OSError:
            break

        if len(pkt) <= 16:
            continue
        nid_peek = pkt[1]
        if nid_peek < num_nodes:
            with frame_lock:
                node_ips[nid_peek] = addr[0]
            state.record_packet(nid_peek, len(pkt))

        frame, dropped = reassembler.feed(pkt)
        for dnid in dropped:
            state.record_dropped_frame(dnid)
        if frame is None:
            continue

        # Hot-reload calibration JSON whenever its mtime changes on disk
        if os.path.exists(calib_path):
            try:
                mt = os.path.getmtime(calib_path)
                if mt != cached_mtime:
                    undist_maps, new_Ks, raw_nodes = load_undistort_maps(calib_path)
                    with calib_lock:
                        calib_holder["new_Ks"] = new_Ks
                        calib_holder["raw_nodes"] = raw_nodes
                    cached_mtime = mt
                    print(f"[CALIB] Loaded/reloaded intrinsics from {calib_path} ({len(undist_maps)} nodes)", flush=True)
            except Exception as exc:
                print(f"[WARN] Failed loading calib {calib_path}: {exc}", flush=True)

        img = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            state.record_dropped_frame(frame.node_id)
            continue

        if state.get_control("undistort_enabled", True) and undist_maps and frame.node_id in undist_maps:
            mx, my = undist_maps[frame.node_id]
            out_img = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
        else:
            out_img = img

        rx_mono = time.monotonic()
        state.record_complete_frame(
            frame.node_id,
            frame.frame_id,
            frame.ts_us,
            frame.jpeg,
            out_img,
            is_local_clock=frame.is_local_clock,
            fec_recovered=frame.fec_recovered,
        )
        with frame_lock:
            latest_frames[frame.node_id] = (out_img, rx_mono, frame.ts_us, frame.is_local_clock)
            if len(latest_frames) >= num_nodes:
                frames_ready.set()


def _send_ctrl(trig_sock: socket.socket, target: str, port: int, cmd: int, param: int, arg: int) -> float:
    pkt = pack_ctrl_pkt(cmd, param, arg)
    t_mono = time.monotonic()
    trig_sock.sendto(pkt, (target, port))
    return t_mono


def _capture_one_triggered(
    trig_sock,
    target,
    port,
    seq_counter: list[int],
    num_nodes,
    latest_frames,
    node_ips,
    frame_lock,
    timeout_s=1.5,
):
    seq = seq_counter[0]
    seq_counter[0] += 1
    arg = int(time.time() * 1e6)
    with frame_lock:
        ips_snap = dict(node_ips)

    real_ips = {nid: ip for nid, ip in ips_snap.items() if 0 <= nid < num_nodes and ip != "127.0.0.1"}
    trig_mono = time.monotonic()
    sent_targets = set()
    for ip in real_ips.values():
        if ip not in sent_targets:
            _send_ctrl(trig_sock, ip, port, CMD_CAPTURE, seq, arg)
            sent_targets.add(ip)
    if len(real_ips) < num_nodes and target not in sent_targets:
        _send_ctrl(trig_sock, target, port, CMD_CAPTURE, seq, arg)

    deadline = trig_mono + timeout_s
    retried = False
    while time.monotonic() < deadline:
        with frame_lock:
            fresh = {
                i: latest_frames[i]
                for i in range(num_nodes)
                if i in latest_frames and latest_frames[i][1] >= trig_mono
            }
            ips_snap = dict(node_ips)
        if len(fresh) == num_nodes:
            return {i: fresh[i] for i in range(num_nodes)}, []
        if (not retried) and (time.monotonic() - trig_mono) >= 0.55:
            retried = True
            # Increment seq on selective retry so ESP32 dedup never drops the recovery trigger!
            retry_seq = seq_counter[0]
            seq_counter[0] += 1
            missing_now = [i for i in range(num_nodes) if i not in fresh]
            retry_targets = set()
            for nid in missing_now:
                ip = ips_snap.get(nid)
                dst = ip if (ip and ip != "127.0.0.1") else target
                if dst not in retry_targets:
                    _send_ctrl(trig_sock, dst, port, CMD_CAPTURE, retry_seq, int(time.time() * 1e6))
                    retry_targets.add(dst)
        time.sleep(0.008)
    with frame_lock:
        missing = [i for i in range(num_nodes) if i not in latest_frames or latest_frames[i][1] < trig_mono]
    return None, missing


def _run_model(
    model,
    rgb_imgs,
    process_res: int,
    device,
    use_bf16: bool,
    use_ray_pose: bool = False,
    extrinsics=None,
    intrinsics=None,
    align_scale: bool = False,
):
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if (device.type == "cuda" and use_bf16)
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), amp_ctx:
        if extrinsics is not None and intrinsics is not None:
            return model.inference(
                rgb_imgs,
                extrinsics=extrinsics,
                intrinsics=intrinsics,
                align_to_input_ext_scale=align_scale,
                process_res=process_res,
                use_ray_pose=use_ray_pose,
                ref_view_strategy="saddle_sim_range",
                export_dir=None,
            )
        return model.inference(
            rgb_imgs,
            process_res=process_res,
            use_ray_pose=use_ray_pose,
            ref_view_strategy="saddle_sim_range",
            export_dir=None,
        )


def _run_model_safe(
    model,
    rgb_imgs,
    run_res: int,
    device,
    use_bf16: bool,
    use_ray_pose: bool = False,
    extrinsics=None,
    intrinsics=None,
    align_scale: bool = False,
):
    """Run DA3 inference with automatic OOM step-down and bf16 -> fp32 fallback."""
    fallback_chain = list(dict.fromkeys(r for r in (run_res, 672, 504, 336, 280) if r <= run_res))
    bf16_failed = False
    for cand_res in fallback_chain:
        try:
            pred = _run_model(
                model, rgb_imgs, cand_res, device, use_bf16 and not bf16_failed,
                use_ray_pose=use_ray_pose, extrinsics=extrinsics, intrinsics=intrinsics, align_scale=align_scale,
            )
            return pred, cand_res, bf16_failed
        except torch.cuda.OutOfMemoryError:
            print(f"[WARN] CUDA OOM at {len(rgb_imgs)} views @ {cand_res}px; stepping down...", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except RuntimeError as exc:
            if use_bf16 and not bf16_failed:
                print(f"[WARN] bf16 failed ({exc}); retrying fp32", flush=True)
                bf16_failed = True
                try:
                    pred = _run_model(
                        model, rgb_imgs, cand_res, device, False,
                        use_ray_pose=use_ray_pose, extrinsics=extrinsics, intrinsics=intrinsics, align_scale=align_scale,
                    )
                    return pred, cand_res, True
                except torch.cuda.OutOfMemoryError:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    continue
            raise
    return None, run_res, bf16_failed


def _post_exposure_async(ips: list[tuple[int, str]], locked: bool) -> None:
    def _worker():
        flag = 1 if locked else 0
        for nid, ip in ips:
            if not ip or ip == "127.0.0.1":
                continue
            try:
                req = urllib.request.Request(f"http://{ip}:8081/exposure?lock={flag}", method="POST")
                with urllib.request.urlopen(req, timeout=2.0):
                    pass
                print(f"[AE] Node {nid} ({ip}) exposure {'LOCKED' if locked else 'AUTO'}", flush=True)
            except Exception as exc:
                print(f"[WARN] Exposure lock failed on node {nid} ({ip}): {exc}", flush=True)

    threading.Thread(target=_worker, name="ae-http", daemon=True).start()


def _compute_skew_stats(snapshot: dict, num_nodes: int) -> tuple[float | None, float, str]:
    ts_list = [snapshot[i][2] for i in range(num_nodes)]
    local_flags = [snapshot[i][3] for i in range(num_nodes)]
    rx_list = [snapshot[i][1] for i in range(num_nodes)]
    rx_spread_ms = round((max(rx_list) - min(rx_list)) * 1000.0, 1)
    if any(local_flags):
        return None, rx_spread_ms, "mixed"
    skew_ms = round((max(ts_list) - min(ts_list)) / 1000.0, 2)
    return skew_ms, rx_spread_ms, "tsf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--num-nodes", type=int, default=5)
    ap.add_argument("--model", default="depth-anything/DA3-LARGE-1.1")
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--calib", default=os.path.join(ROOT_DIR, "calib", "node_params.json"))
    ap.add_argument("--world-calib", default=os.path.join(ROOT_DIR, "calib", "world_extrinsics.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "da3_out"))
    ap.add_argument("--continuous", action="store_true")
    ap.add_argument("--dashboard-host", default="0.0.0.0")
    ap.add_argument("--dashboard-port", type=int, default=8080)
    ap.add_argument("--no-undistort", action="store_true")
    ap.add_argument("--use-calib-k", action="store_true", help="Condition DA3 with calibrated intrinsics/world extrinsics")
    ap.add_argument("--capture-mode", choices=["free", "triggered"], default="triggered")
    ap.add_argument("--recon-mode", choices=["static_scan", "dynamic"], default="static_scan")
    ap.add_argument("--trigger-target", default="127.0.0.1")
    ap.add_argument("--trigger-port", type=int, default=5006)
    ap.add_argument("--max-age-ms", type=float, default=500.0)
    ap.add_argument("--no-anchor-lock", action="store_true")
    ap.add_argument("--no-gt", action="store_true", help="Disable Blender ground-truth pose comparison (real hardware mode)")
    args = ap.parse_args()

    anchor_aligner = RobustAnchorAligner(num_nodes=args.num_nodes)
    kf_bank = KeyframeBank(max_keyframes=12)
    dyn_tracker = DynamicSceneTracker(num_nodes=args.num_nodes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = PipelineState(
        root_dir=ROOT_DIR,
        model_name=args.model,
        device_name=str(device),
        udp_port=args.port,
        num_nodes=args.num_nodes,
        calib_path=args.calib,
        world_calib_path=args.world_calib,
        out_dir=args.out_dir,
        undistort_enabled=not args.no_undistort,
        continuous_inference=args.continuous,
        capture_mode=args.capture_mode,
        recon_mode=args.recon_mode,
        sim_scene="static",
        process_res=args.process_res,
        use_bf16=not args.no_bf16,
        use_ray_pose=True,
        clean_filter=True,
        use_calib_k=args.use_calib_k,
        burst_frames=4,
        auto_mesh=True,
        max_age_ms=args.max_age_ms,
        anchor_lock_enabled=not args.no_anchor_lock,
        has_gt=not args.no_gt,
    )

    if args.dashboard_port > 0:
        state.set_status("Loading Depth Anything 3...", model_loading=True)
        start_dashboard_server(state, host=args.dashboard_host, port=args.dashboard_port)
        print(f"Dashboard available at http://127.0.0.1:{args.dashboard_port}", flush=True)

    print(f"Loading {args.model} @ {args.process_res}px onto {device}...", flush=True)
    model = DepthAnything3.from_pretrained(args.model).to(device)
    state.set_status(f"Listening on UDP :{args.port}", inference_running=False, model_loading=False)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("0.0.0.0", args.port))

    trig_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if args.trigger_target.endswith(".255"):
        trig_sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    latest_frames = {}
    node_ips = {}
    calib_holder: dict = {"new_Ks": {}, "raw_nodes": {}}
    calib_lock = threading.Lock()
    frame_lock = threading.Lock()
    frames_ready = threading.Event()
    stop_event = threading.Event()
    pending_kf_nodes: set[int] = set()
    prev_edge_settles: dict[int, int] = {}
    auto_kf_lock = threading.Lock()

    def _on_mesh_done(verts, faces, vcols, vnorms, lpts, lcols, mesh_stats, b_idx):
        if len(verts) > 0 and len(faces) > 0:
            _, mesh_mb = state.record_mesh(verts, faces, vcols, lpts, lcols, vnorms=vnorms)
            state.update_batch_mesh_stats(b_idx, mesh_stats, mesh_mb)

    tsdf_worker = AsyncTSDFWorker(on_done=_on_mesh_done)

    def _poll_one_hw(item):
        nid, ip = item
        try:
            with urllib.request.urlopen(f"http://{ip}:8081/status", timeout=1.2) as r:
                data = json.loads(r.read().decode("utf-8"))
            state.record_hw_telemetry(nid, data)
            settles = int(data.get("edge_settles", 0) or 0)
            with auto_kf_lock:
                prev = prev_edge_settles.get(nid)
                prev_edge_settles[nid] = settles
                if prev is not None and settles > prev and state.get_control("recon_mode") == "static_scan":
                    pending_kf_nodes.add(nid)
                    state.trigger_event.set()
                    print(f"[EDGE-KF] Node {nid} settled (#{settles}) -> queued keyframe", flush=True)
        except Exception:
            pass

    def hw_telemetry_poller():
        with ThreadPoolExecutor(max_workers=max(1, args.num_nodes)) as pool:
            while not stop_event.is_set():
                with frame_lock:
                    ips_snap = [(nid, ip) for nid, ip in node_ips.items() if ip and ip != "127.0.0.1"]
                if ips_snap:
                    list(pool.map(_poll_one_hw, ips_snap))
                stop_event.wait(3.0)

    threading.Thread(
        target=udp_receiver_loop,
        args=(
            sock, state, args.calib, calib_holder, calib_lock, args.num_nodes,
            latest_frames, node_ips, frame_lock, frames_ready, stop_event,
        ),
        name="udp-receiver",
        daemon=True,
    ).start()
    threading.Thread(target=hw_telemetry_poller, name="hw-poller", daemon=True).start()

    batch_idx = 0
    seq_counter = [0]
    has_run_initial = False
    bf16_failed = False
    pending_refine_hires = False
    pending_add_all_kf = False
    auto_capture_after: dict[int, float] = {}
    gt_path = None if args.no_gt else os.path.join(ROOT_DIR, "sim_frames", "gt_cameras.json")
    world_calib_data = load_world_extrinsics(args.world_calib)

    def drain_commands():
        nonlocal model, bf16_failed, pending_refine_hires, pending_add_all_kf, world_calib_data
        while True:
            try:
                cmd = state.pending_commands.get_nowait()
            except queue.Empty:
                break
            kind = cmd["cmd"]
            now_m = time.monotonic()
            if kind == "move_node":
                nid = int(cmd["node_id"])
                dur_ms = int(cmd["duration_ms"])
                _send_ctrl(trig_sock, args.trigger_target, args.trigger_port, CMD_MOVE_NODE, nid, dur_ms)
                auto_capture_after[nid] = now_m + (dur_ms / 1000.0) + 0.35
                if cmd.get("add_kf"):
                    with auto_kf_lock:
                        pending_kf_nodes.add(nid)
            elif kind == "reset_nodes":
                dur_ms = int(cmd["duration_ms"])
                _send_ctrl(trig_sock, args.trigger_target, args.trigger_port, CMD_RESET_NODES, 0, dur_ms)
                for i in range(args.num_nodes):
                    auto_capture_after[i] = now_m + (dur_ms / 1000.0) + 0.35
            elif kind == "set_sim_scene":
                is_dyn = 1 if cmd["scene"] == "dynamic" else 0
                _send_ctrl(trig_sock, args.trigger_target, args.trigger_port, CMD_SET_SIM_SCENE, is_dyn, 0)
            elif kind == "reset_map":
                kf_bank.reset()
                anchor_aligner.reset()
                with auto_kf_lock:
                    pending_kf_nodes.clear()
                with state._lock:
                    state.keyframe_count = 0
                print("[MAP] Reset keyframe bank & anchor reference", flush=True)
            elif kind == "add_keyframes":
                pending_add_all_kf = True
                state.trigger_event.set()
            elif kind == "refine_hires":
                pending_refine_hires = True
                state.trigger_event.set()
            elif kind == "lock_rig_bg":
                dyn_tracker.reset()
                state.trigger_event.set()
            elif kind == "calibrate_world":
                with frame_lock:
                    snap_bgr = {i: latest_frames[i][0].copy() for i in range(args.num_nodes) if i in latest_frames}
                with calib_lock:
                    raw_nodes = dict(calib_holder.get("raw_nodes", {}))
                if len(snap_bgr) >= 3 and raw_nodes:
                    res = calibrate_world_from_frames(
                        snap_bgr, raw_nodes, out_path=args.world_calib, already_undistorted=True,
                    )
                    if res["nodes"]:
                        world_calib_data = res
                        state.set_has_world_calib(True)
                        state.set_status(f"World calibrated ({len(res['nodes'])} nodes)", inference_running=False)
                        print(f"[WORLD] Calibrated {len(res['nodes'])} nodes -> {args.world_calib}", flush=True)
                    else:
                        state.set_status("World calib: board not visible", inference_running=False)
                        print(f"[WORLD] Failed: {res['errors']}", flush=True)
                else:
                    state.set_status("World calib needs frames + intrinsics", inference_running=False)
            elif kind == "set_node_exposure":
                nid = int(cmd["node_id"])
                with frame_lock:
                    ip = node_ips.get(nid)
                if ip and ip != "127.0.0.1":
                    _post_exposure_async([(nid, ip)], bool(cmd.get("locked")))
            elif kind == "lock_all_exposure":
                with frame_lock:
                    ips = [(nid, ip) for nid, ip in node_ips.items() if ip and ip != "127.0.0.1"]
                if ips:
                    _post_exposure_async(ips, bool(cmd.get("locked", True)))
            elif kind == "set_recon_mode":
                if cmd["mode"] == "dynamic" and not dyn_tracker.is_locked:
                    state.trigger_event.set()
            elif kind == "set_process_res":
                dyn_tracker.reset()
                state.trigger_event.set()
            elif kind == "set_model":
                new_name = cmd["model_name"]
                print(f"[MODEL] Switching {state.get_control('model_name')} -> {new_name}...", flush=True)
                state.set_status(f"Loading {new_name}...", inference_running=False, model_loading=True)
                try:
                    del model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    model = DepthAnything3.from_pretrained(new_name).to(device)
                    state.set_model_name(new_name)
                    bf16_failed = False
                    dyn_tracker.reset()
                    state.trigger_event.set()
                except Exception as exc:
                    print(f"[ERROR] Failed loading {new_name}: {exc}", flush=True)
                finally:
                    state.set_status("Ready (streaming live)", inference_running=False, model_loading=False)

    try:
        while True:
            drain_commands()

            if state.relock_anchor_event.is_set():
                state.relock_anchor_event.clear()
                anchor_aligner.reset()
                kf_bank.reset()
                with auto_kf_lock:
                    pending_kf_nodes.clear()

            now_m = time.monotonic()
            moving_now = [nid for nid, t_end in auto_capture_after.items() if now_m < t_end]
            just_settled = [nid for nid, t_end in auto_capture_after.items() if now_m >= t_end]
            if just_settled and not moving_now:
                for nid in just_settled:
                    del auto_capture_after[nid]
                if state.get_control("recon_mode") == "static_scan":
                    state.trigger_event.set()

            if moving_now:
                state.set_status(f"Moving cameras {sorted(moving_now)}...", inference_running=False)
                time.sleep(0.03)
                continue

            cont = bool(state.get_control("continuous_inference", False))
            trig = state.trigger_event.is_set()
            recon_mode = state.get_control("recon_mode", "static_scan")

            # Idle-skip in continuous static_scan when scene and cameras are completely still
            if has_run_initial and cont and (not trig) and recon_mode == "static_scan":
                with auto_kf_lock:
                    has_pending_kf = bool(pending_kf_nodes)
                if (not has_pending_kf) and (not pending_add_all_kf) and (not pending_refine_hires):
                    if state.get_max_motion_mad() < 1.0:
                        state.set_status("Ready (idle — scene static)", inference_running=False)
                        time.sleep(0.08)
                        continue

            should_run = (not has_run_initial) or cont or trig
            if not should_run:
                state.set_status("Ready (streaming live)", inference_running=False)
                time.sleep(0.025)
                continue

            mode = state.get_control("capture_mode", "triggered")
            burst_k = int(state.get_control("burst_frames", 4)) if (recon_mode == "static_scan" and mode == "triggered") else 1

            # Capture (single or temporal burst average with uint16 accumulation)
            if mode == "triggered":
                if pending_refine_hires and kf_bank.has_base():
                    rgb_imgs = None
                    inter_node_skew_ms = state.last_skew_ms
                    rx_spread_ms = 0.0
                    clock_sync = state.clock_sync
                else:
                    stacks = {i: [] for i in range(args.num_nodes)}
                    last_snap = None
                    missing = []
                    for _ in range(burst_k):
                        snap, missing = _capture_one_triggered(
                            trig_sock, args.trigger_target, args.trigger_port,
                            seq_counter, args.num_nodes, latest_frames, node_ips, frame_lock,
                        )
                        if snap is None:
                            break
                        last_snap = snap
                        for i in range(args.num_nodes):
                            stacks[i].append(snap[i][0])

                    with state._lock:
                        state.stale_nodes = missing

                    if last_snap is None or not stacks[0]:
                        state.trigger_event.clear()
                        state.set_status(f"Trigger timeout (missing {missing})", inference_running=False)
                        time.sleep(0.2)
                        continue

                    if len(stacks[0]) > 1:
                        k_n = len(stacks[0])
                        rgb_imgs = [
                            cv2.cvtColor(
                                (np.sum(np.stack(stacks[i], axis=0), axis=0, dtype=np.uint16) // k_n).astype(np.uint8),
                                cv2.COLOR_BGR2RGB,
                            )
                            for i in range(args.num_nodes)
                        ]
                    else:
                        rgb_imgs = [cv2.cvtColor(last_snap[i][0], cv2.COLOR_BGR2RGB) for i in range(args.num_nodes)]

                    inter_node_skew_ms, rx_spread_ms, clock_sync = _compute_skew_stats(last_snap, args.num_nodes)
            else:
                if not frames_ready.wait(timeout=0.15):
                    continue
                now_m = time.monotonic()
                max_age = float(state.get_control("max_age_ms", 500.0))
                with frame_lock:
                    stale = [
                        i for i in range(args.num_nodes)
                        if i not in latest_frames or (now_m - latest_frames[i][1]) * 1000.0 > max_age
                    ]
                    if stale:
                        with state._lock:
                            state.stale_nodes = stale
                        state.set_status(f"Waiting: stale {stale}", inference_running=False)
                        time.sleep(0.03)
                        continue
                    with state._lock:
                        state.stale_nodes = []
                    snapshot = {i: latest_frames[i] for i in range(args.num_nodes)}
                rgb_imgs = [cv2.cvtColor(snapshot[i][0], cv2.COLOR_BGR2RGB) for i in range(args.num_nodes)]
                inter_node_skew_ms, rx_spread_ms, clock_sync = _compute_skew_stats(snapshot, args.num_nodes)

            state.trigger_event.clear()
            used_undist = bool(state.get_control("undistort_enabled", True))
            sim_scene = state.get_control("sim_scene", "static")
            is_hires = pending_refine_hires
            pending_refine_hires = False
            proc_res = int(state.get_control("process_res", args.process_res))
            run_res = max(672, proc_res) if is_hires else proc_res
            use_bf16 = bool(state.get_control("use_bf16", True)) and (not bf16_failed)
            use_ray_pose = bool(state.get_control("use_ray_pose", True)) if recon_mode == "static_scan" else False
            clean_filter = bool(state.get_control("clean_filter", True))
            use_calib_k = bool(state.get_control("use_calib_k", False))
            cur_model_name = state.get_control("model_name", args.model)

            batch_name = f"batch_{batch_idx:04d}"
            state.set_status(f"{'Hi-Res ' if is_hires else ''}{recon_mode} {batch_name} ({run_res}px)", inference_running=True)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            anchor_metrics = None
            dynamic_metrics = None
            pose_metrics = None
            static_quality_metrics = None

            t0 = time.monotonic()
            if recon_mode == "dynamic":
                input_hw = rgb_imgs[0].shape[:2]
                use_pose_cond = dyn_tracker.is_locked
                pred, actual_res, fell_back = _run_model_safe(
                    model, rgb_imgs, run_res, device, use_bf16,
                    use_ray_pose=False,
                    extrinsics=dyn_tracker.locked_extrinsics if use_pose_cond else None,
                    intrinsics=dyn_tracker.locked_intrinsics if use_pose_cond else None,
                    align_scale=use_pose_cond,
                )
                if fell_back:
                    bf16_failed = True
                    use_bf16 = False
                if pred is None:
                    state.set_status("CUDA OOM at all resolutions", inference_running=False)
                    time.sleep(0.25)
                    continue
                run_res = actual_res
                t_fwd = time.monotonic()
                if use_pose_cond:
                    out_pts, out_cols, out_lpts, out_lcols, dynamic_metrics = dyn_tracker.process(pred)
                else:
                    # Auto-lock exposure on connected real hardware nodes for stable BG subtraction
                    with frame_lock:
                        real_ips = [(nid, ip) for nid, ip in node_ips.items() if ip and ip != "127.0.0.1"]
                    if real_ips:
                        _post_exposure_async(real_ips, True)
                    pose_metrics = compute_pose_metrics(pred.extrinsics, gt_path) if gt_path else None
                    scale_hint = pose_metrics["scale_factor"] if pose_metrics else None
                    out_pts, out_cols, out_lpts, out_lcols, dynamic_metrics = dyn_tracker.lock_from_prediction(
                        pred, input_hw, scale_to_m=scale_hint,
                    )
            else:
                if rgb_imgs is not None:
                    if not kf_bank.has_base():
                        kf_bank.set_base(rgb_imgs)
                    with auto_kf_lock:
                        kf_nodes_snap = sorted(pending_kf_nodes)
                        pending_kf_nodes.clear()
                    if kf_nodes_snap:
                        for nid in kf_nodes_snap:
                            kf_bank.add_keyframe(nid, rgb_imgs[nid])
                    elif pending_add_all_kf:
                        for nid in range(args.num_nodes):
                            kf_bank.add_keyframe(nid, rgb_imgs[nid], force=True)
                        pending_add_all_kf = False
                all_rgbs = kf_bank.all_rgbs()
                with state._lock:
                    state.keyframe_count = len(all_rgbs)

                # Optional calibrated world extrinsics / known-K conditioning
                cond_exts = None
                cond_ixts = None
                align_sc = False
                if use_calib_k and world_calib_data and len(all_rgbs) == args.num_nodes:
                    wnodes = world_calib_data.get("nodes", {})
                    if all(str(i) in wnodes for i in range(args.num_nodes)):
                        cond_exts = np.stack([np.asarray(wnodes[str(i)]["w2c"], dtype=np.float32) for i in range(args.num_nodes)], axis=0)
                        cond_ixts = np.stack([np.asarray(wnodes[str(i)]["K"], dtype=np.float32) for i in range(args.num_nodes)], axis=0)
                        align_sc = True

                pred, actual_res, fell_back = _run_model_safe(
                    model, all_rgbs, run_res, device, use_bf16,
                    use_ray_pose=use_ray_pose,
                    extrinsics=cond_exts,
                    intrinsics=cond_ixts,
                    align_scale=align_sc,
                )
                if fell_back:
                    bf16_failed = True
                    use_bf16 = False
                if pred is None:
                    state.set_status("CUDA OOM at all resolutions", inference_running=False)
                    time.sleep(0.25)
                    continue

                # 2-pass known-K conditioning if intrinsics exist (no full world extrinsics needed)
                if use_calib_k and cond_exts is None:
                    with calib_lock:
                        new_Ks = dict(calib_holder.get("new_Ks", {}))
                    if len(all_rgbs) == args.num_nodes and all(i in new_Ks for i in range(args.num_nodes)):
                        Ks_arr = np.stack([new_Ks[i] for i in range(args.num_nodes)], axis=0)
                        e4 = np.repeat(np.eye(4, dtype=np.float32)[None], len(all_rgbs), axis=0)
                        exts_in = np.asarray(pred.extrinsics, dtype=np.float32)
                        e4[:, :3, :4] = exts_in[:, :3, :4]
                        pred2, actual_res2, fb2 = _run_model_safe(
                            model, all_rgbs, actual_res, device, use_bf16,
                            use_ray_pose=use_ray_pose, extrinsics=e4, intrinsics=Ks_arr, align_scale=False,
                        )
                        if pred2 is not None:
                            pred = pred2
                            actual_res = actual_res2
                        if fb2:
                            bf16_failed = True
                            use_bf16 = False

                run_res = actual_res
                t_fwd = time.monotonic()

                locked_vs = anchor_aligner.get_locked_voxel_size()
                pts, cols, _, lpts, lcols, apices, scene_scale, A_cur, clean_mask, filter_stats = build_point_cloud_in_memory(
                    pred, max_points=300_000, clean_filter=clean_filter,
                    num_base_nodes=args.num_nodes, locked_voxel_size=locked_vs, use_cuda=(device.type == "cuda"),
                )
                if locked_vs is None:
                    anchor_aligner.set_locked_voxel_size(max(0.002, scene_scale / 360.0))

                pose_metrics = compute_pose_metrics(pred.extrinsics[: args.num_nodes], gt_path) if gt_path else None
                scale_hint = pose_metrics["scale_factor"] if pose_metrics else None
                T = np.eye(4, dtype=np.float64)
                if state.get_control("anchor_lock_enabled", True):
                    T, anchor_metrics, _ = anchor_aligner.align_apices(apices[: args.num_nodes], scale_to_m=scale_hint)
                    pts = _apply_T(pts, T)
                    lpts = _apply_T(lpts, T)

                out_pts, out_cols, out_lpts, out_lcols = pts, cols, lpts, lcols
                static_quality_metrics = {
                    "keyframes": len(all_rgbs),
                    "burst_frames": burst_k,
                    "use_ray_pose": use_ray_pose,
                    "filter": filter_stats,
                    "mesh": None,
                    "mesh_mb": 0.0,
                    "actual_res": actual_res,
                }

            # Publish point cloud IMMEDIATELY before TSDF meshing starts!
            cloud_seq, cloud_mb = state.record_cloud(out_pts, out_cols, out_lpts, out_lcols)
            if recon_mode == "static_scan" and (state.get_control("auto_mesh", True) or is_hires):
                vbg_div = 460.0 if is_hires else 360.0
                tsdf_worker.submit(
                    batch_idx, pred, T @ A_cur, clean_mask, scene_scale, vbg_div,
                    out_pts[:: max(1, len(out_pts) // 25_000)], out_lpts, out_lcols, taubin_iters=4,
                )

            depth_jpgs = {i: _colorize_depth(pred.depth[i]) for i in range(min(args.num_nodes, pred.depth.shape[0]))}
            t_end = time.monotonic()

            forward_ms = round((t_fwd - t0) * 1000.0, 1)
            post_ms = round((t_end - t_fwd) * 1000.0, 1)
            total_s = round(t_end - t0, 3)
            vram_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else None

            batch_dict = {
                "batch_name": batch_name,
                "batch_idx": batch_idx,
                "timestamp": time.time(),
                "model_name": cur_model_name,
                "process_res": run_res,
                "bf16": use_bf16,
                "capture_mode": mode,
                "recon_mode": recon_mode,
                "sim_scene": sim_scene,
                "inter_node_skew_ms": inter_node_skew_ms,
                "clock_sync": clock_sync,
                "rx_spread_ms": rx_spread_ms,
                "undistort_enabled": used_undist,
                "forward_ms": forward_ms,
                "post_ms": post_ms,
                "inference_time_s": total_s,
                "total_time_s": total_s,
                "vram_peak_mb": vram_peak_mb,
                "depth_shape": list(pred.depth.shape) if pred.depth is not None else None,
                "cloud_seq": cloud_seq,
                "cloud_mb": cloud_mb,
                "depth_stats": _compute_array_stats(pred.depth, args.num_nodes) if pred.depth is not None else None,
                "conf_stats": _compute_array_stats(pred.conf, args.num_nodes) if pred.conf is not None else None,
                "pose_metrics": pose_metrics,
                "anchor_metrics": anchor_metrics,
                "static_quality_metrics": static_quality_metrics,
                "dynamic_metrics": dynamic_metrics,
            }
            state.record_batch(batch_dict, depth_jpgs)

            extra = ""
            if static_quality_metrics:
                fs = static_quality_metrics["filter"]
                ate = f"ATE={pose_metrics['ate_rmse_m']*100:.2f}cm" if pose_metrics else ""
                extra = f"kfs={static_quality_metrics['keyframes']} kept={fs['kept_pct']:.0f}% {ate}"
            elif dynamic_metrics:
                extra = f"dyn_pts={dynamic_metrics['dynamic_pts']}"
            print(f"[{batch_name}] {cur_model_name}@{run_res}px fwd={forward_ms:.0f}ms post={post_ms:.0f}ms {extra}", flush=True)

            has_run_initial = True
            batch_idx += 1
            state.set_status("Ready (streaming live)", inference_running=False)
    except KeyboardInterrupt:
        print("\nShutting down...", flush=True)
    finally:
        tsdf_worker.stop()
        stop_event.set()
        sock.close()
        trig_sock.close()


if __name__ == "__main__":
    main()
