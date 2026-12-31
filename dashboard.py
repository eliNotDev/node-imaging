import argparse, asyncio, base64, collections, json, math, os, queue, threading, time
from typing import Any, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from scene_modes import (
    export_cloud_to_glb_bytes,
    export_mesh_to_glb_bytes,
    pack_binary_cloud,
    pack_binary_mesh,
    umeyama_sim3,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ALLOWED_MODELS = {
    "depth-anything/DA3-SMALL",
    "depth-anything/da3-base",
    "depth-anything/DA3-LARGE-1.1",
}
ALLOWED_RES = {280, 336, 504, 560, 672, 784}
ALLOWED_BURST = {1, 4, 8}
NODE_COLORS_HEX = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185"]


def _make_placeholder_jpg(label: str, sublabel: str = "", w: int = 640, h: int = 480) -> bytes:
    img = np.full((h, w, 3), (24, 17, 11), dtype=np.uint8)
    cv2.rectangle(img, (1, 1), (w - 2, h - 2), (55, 42, 30), 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.85, 2)
    cv2.putText(img, label, ((w - tw) // 2, (h + th) // 2 - (12 if sublabel else 0)), font, 0.85, (180, 170, 160), 2, cv2.LINE_AA)
    if sublabel:
        (sw, _), _ = cv2.getTextSize(sublabel, font, 0.55, 1)
        cv2.putText(img, sublabel, ((w - sw) // 2, (h + th) // 2 + 24), font, 0.55, (125, 115, 105), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return buf.tobytes() if ok else b""


def compute_pose_metrics(pred_extrinsics: Optional[np.ndarray], gt_path: Optional[str]) -> Optional[dict[str, Any]]:
    if pred_extrinsics is None or not gt_path or not os.path.exists(gt_path):
        return None
    try:
        with open(gt_path) as f:
            gt_meta = json.load(f)
    except Exception:
        return None

    cams = sorted(gt_meta.get("cameras", []), key=lambda c: int(c["node_id"]))
    if len(cams) < 3 or len(pred_extrinsics) < len(cams):
        return None

    flip = np.diag([1.0, -1.0, -1.0])
    t_gt_list, R_gt_list = [], []
    t_est_list, R_est_list = [], []

    for i, cam in enumerate(cams):
        c2w_bl = np.asarray(cam["c2w_blender"], dtype=np.float64)
        R_gt_list.append(c2w_bl[:3, :3] @ flip)
        t_gt_list.append(c2w_bl[:3, 3])

        ext = np.asarray(pred_extrinsics[i], dtype=np.float64)
        if ext.shape not in ((3, 4), (4, 4)):
            return None
        R_w2c = ext[:3, :3]
        t_w2c = ext[:3, 3]
        R_est_list.append(R_w2c.T)
        t_est_list.append(-R_w2c.T @ t_w2c)

    t_gt = np.stack(t_gt_list, axis=0)
    t_est = np.stack(t_est_list, axis=0)

    scale, R_align, t_align = umeyama_sim3(t_est, t_gt)
    t_aligned = (scale * (R_align @ t_est.T)).T + t_align
    pos_errs = np.linalg.norm(t_aligned - t_gt, axis=1)

    rot_errs = []
    per_node = []
    for i, cam in enumerate(cams):
        R_aligned_i = R_align @ R_est_list[i]
        R_diff = R_aligned_i.T @ R_gt_list[i]
        cos_theta = float(np.clip((np.trace(R_diff) - 1.0) * 0.5, -1.0, 1.0))
        ang_deg = float(math.degrees(math.acos(cos_theta)))
        rot_errs.append(ang_deg)
        per_node.append({
            "node_id": int(cam["node_id"]),
            "pos_err_m": round(float(pos_errs[i]), 5),
            "rot_err_deg": round(ang_deg, 3),
        })

    return {
        "ate_rmse_m": round(float(np.sqrt(np.mean(pos_errs ** 2))), 5),
        "ate_max_m": round(float(np.max(pos_errs)), 5),
        "scale_factor": round(scale, 4),
        "rot_err_mean_deg": round(float(np.mean(rot_errs)), 3),
        "rot_err_max_deg": round(float(np.max(rot_errs)), 3),
        "per_node": per_node,
    }


def _get_vram_stats() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            return {
                "cuda_available": True,
                "allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
                "reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 1),
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
                "free_mb": round(free_b / (1024 * 1024), 1),
                "total_mb": round(total_b / (1024 * 1024), 1),
                "device_name": torch.cuda.get_device_name(0),
            }
    except Exception:
        pass
    return {
        "cuda_available": False,
        "allocated_mb": 0.0,
        "reserved_mb": 0.0,
        "peak_allocated_mb": 0.0,
        "free_mb": 0.0,
        "total_mb": 0.0,
        "device_name": "CPU",
    }


class PipelineState:
    def __init__(
        self,
        root_dir: str = ROOT_DIR,
        model_name: str = "depth-anything/DA3-LARGE-1.1",
        device_name: str = "cuda",
        udp_port: int = 5005,
        num_nodes: int = 5,
        calib_path: Optional[str] = None,
        world_calib_path: Optional[str] = None,
        out_dir: Optional[str] = None,
        undistort_enabled: bool = True,
        continuous_inference: bool = False,
        capture_mode: str = "triggered",
        recon_mode: str = "static_scan",
        sim_scene: str = "static",
        process_res: int = 504,
        use_bf16: bool = True,
        use_ray_pose: bool = True,
        clean_filter: bool = True,
        use_calib_k: bool = False,
        burst_frames: int = 4,
        auto_mesh: bool = True,
        max_age_ms: float = 500.0,
        anchor_lock_enabled: bool = True,
        has_gt: bool = True,
    ):
        self.root_dir = root_dir
        self.sim_dir = os.path.join(root_dir, "sim_frames")
        self.calib_path = calib_path or os.path.join(root_dir, "calib", "node_params.json")
        self.world_calib_path = world_calib_path or os.path.join(root_dir, "calib", "world_extrinsics.json")
        self.out_dir = out_dir or os.path.join(root_dir, "da3_out")
        self.gt_path = os.path.join(self.sim_dir, "gt_cameras.json")

        self.model_name = model_name
        self.device_name = device_name
        self.udp_port = udp_port
        self.num_nodes = num_nodes
        self.start_time = time.time()

        self._lock = threading.Lock()
        self._version = 0
        self._version_event = threading.Event()

        self.status = "Initializing"
        self.inference_running = False
        self.model_loading = False
        self.undistort_enabled = undistort_enabled
        self.continuous_inference = continuous_inference
        self.capture_mode = capture_mode
        self.recon_mode = recon_mode
        self.sim_scene = sim_scene
        self.process_res = int(process_res)
        self.use_bf16 = bool(use_bf16)
        self.use_ray_pose = bool(use_ray_pose)
        self.clean_filter = bool(clean_filter)
        self.use_calib_k = bool(use_calib_k)
        self.burst_frames = int(burst_frames)
        self.auto_mesh = bool(auto_mesh)
        self.has_gt = bool(has_gt) and os.path.exists(self.gt_path)
        self.has_world_calib = os.path.exists(self.world_calib_path)
        self.keyframe_count = 0
        self.max_age_ms = float(max_age_ms)
        self.anchor_lock_enabled = anchor_lock_enabled
        self.trigger_event = threading.Event()
        self.relock_anchor_event = threading.Event()
        self.pending_commands: queue.Queue = queue.Queue()
        self.last_skew_ms: Optional[float] = None
        self.clock_sync: str = "tsf"
        self.stale_nodes: list[int] = []

        self.latest_cloud_seq = 0
        self.latest_cloud_bytes: Optional[bytes] = None
        self.latest_cloud_raw: Optional[tuple] = None

        self.latest_mesh_seq = 0
        self.latest_mesh_bytes: Optional[bytes] = None
        self.latest_mesh_raw: Optional[tuple] = None

        self._batch_times: collections.deque = collections.deque(maxlen=6)
        self.nodes: dict[int, dict[str, Any]] = {i: self._new_node_state() for i in range(num_nodes)}
        self.batches: collections.deque = collections.deque(maxlen=30)
        self._gt_cache: dict[int, bytes] = {}
        self._calib_cache: dict[str, Any] = {}
        self._calib_mtime: float = 0.0

    def _bump_locked(self) -> None:
        self._version += 1
        self._version_event.set()

    def get_version(self) -> int:
        with self._lock:
            return self._version

    def wait_for_update(self, last_ver: int, timeout: float = 0.4) -> int:
        with self._lock:
            if self._version != last_ver:
                return self._version
            self._version_event.clear()
        self._version_event.wait(timeout=timeout)
        with self._lock:
            return self._version

    def get_control(self, name: str, default: Any = None) -> Any:
        with self._lock:
            return getattr(self, name, default)

    def set_model_name(self, model_name: str) -> None:
        with self._lock:
            self.model_name = model_name
            self._bump_locked()

    def set_has_world_calib(self, val: bool) -> None:
        with self._lock:
            self.has_world_calib = bool(val)
            self._bump_locked()

    @staticmethod
    def _new_node_state() -> dict[str, Any]:
        return {
            "packets_rx": 0,
            "bytes_rx": 0,
            "frames_complete": 0,
            "frames_dropped": 0,
            "fec_recovered": 0,
            "last_frame_id": None,
            "last_jpeg_bytes": 0,
            "last_seen_ts": None,
            "last_rx_mono": None,
            "last_sender_ts_us": None,
            "last_is_local_clock": False,
            "frame_events": collections.deque(),
            "packet_events": collections.deque(),
            "raw_jpg": None,
            "undist_bgr": None,
            "undist_jpg": None,
            "undist_jpg_seq": -1,
            "depth_jpg": None,
            "raw_seq": 0,
            "undist_seq": 0,
            "depth_seq": 0,
            "moved": False,
            "moving_until": 0.0,
            "motion_mad": 0.0,
            "_prev_thumb": None,
            "hw": None,
        }

    def record_hw_telemetry(self, nid: int, data: dict[str, Any]):
        with self._lock:
            st = self._ensure_node(nid)
            st["hw"] = {
                "ip": data.get("ip"),
                "rssi": data.get("rssi"),
                "temp_c": data.get("temp_c"),
                "batt_mv": data.get("batt_mv"),
                "batt_pct": data.get("batt_pct"),
                "tsf_active": bool(data.get("tsf_active", False)),
                "espnow_tx": data.get("espnow_tx", 0),
                "espnow_rx": data.get("espnow_rx", 0),
                "edge_state": data.get("edge_state"),
                "edge_mad": data.get("edge_mad"),
                "edge_sharp": data.get("edge_sharp"),
                "edge_settles": data.get("edge_settles", 0),
                "exposure_locked": bool(data.get("exposure_locked", False)),
                "ble_active": bool(data.get("ble_active", False)),
                "fw_version": data.get("fw_version"),
            }
            self._bump_locked()

    def set_status(self, status: str, inference_running: Optional[bool] = None, model_loading: Optional[bool] = None):
        with self._lock:
            changed = (status != self.status)
            self.status = status
            if inference_running is not None:
                changed = changed or (inference_running != self.inference_running)
                self.inference_running = inference_running
            if model_loading is not None:
                changed = changed or (model_loading != self.model_loading)
                self.model_loading = model_loading
            if changed:
                self._bump_locked()

    def _ensure_node(self, nid: int) -> dict[str, Any]:
        if nid not in self.nodes:
            self.nodes[nid] = self._new_node_state()
        return self.nodes[nid]

    def record_packet(self, nid: int, nbytes: int):
        now_m = time.monotonic()
        cutoff = now_m - 3.0
        with self._lock:
            st = self._ensure_node(nid)
            st["packets_rx"] += 1
            st["bytes_rx"] += nbytes
            st["last_seen_ts"] = time.time()
            pe = st["packet_events"]
            pe.append((now_m, nbytes))
            while pe and pe[0][0] < cutoff:
                pe.popleft()

    def record_dropped_frame(self, nid: int):
        with self._lock:
            st = self._ensure_node(nid)
            st["frames_dropped"] += 1

    def record_complete_frame(
        self,
        nid: int,
        fid: int,
        ts_us: int,
        raw_jpg: bytes,
        undist_bgr: np.ndarray,
        is_local_clock: bool = False,
        fec_recovered: bool = False,
    ):
        # Fast strided green-channel MAD (~0.05 ms); JPEG re-encode is deferred lazily to /api/frames!
        thumb = undist_bgr[::12, ::12, 1].astype(np.float32)

        now_m = time.monotonic()
        cutoff = now_m - 3.0
        with self._lock:
            st = self._ensure_node(nid)
            prev = st["_prev_thumb"]
            if prev is not None and prev.shape == thumb.shape:
                st["motion_mad"] = round(float(np.mean(np.abs(thumb - prev))), 2)
            st["_prev_thumb"] = thumb

            st["frames_complete"] += 1
            if fec_recovered:
                st["fec_recovered"] += 1
            st["last_frame_id"] = int(fid)
            st["last_jpeg_bytes"] = len(raw_jpg)
            st["last_seen_ts"] = time.time()
            st["last_rx_mono"] = now_m
            st["last_sender_ts_us"] = int(ts_us)
            st["last_is_local_clock"] = bool(is_local_clock)
            st["raw_jpg"] = raw_jpg
            st["raw_seq"] += 1
            st["undist_bgr"] = undist_bgr
            st["undist_seq"] += 1
            fe = st["frame_events"]
            fe.append((now_m, len(raw_jpg)))
            while fe and fe[0][0] < cutoff:
                fe.popleft()

    def get_max_motion_mad(self) -> float:
        with self._lock:
            if not self.nodes:
                return 0.0
            return max(float(st["motion_mad"]) for st in self.nodes.values())

    def record_cloud(self, pts: np.ndarray, cols: np.ndarray, line_pts: np.ndarray, line_cols: np.ndarray) -> tuple[int, float]:
        with self._lock:
            next_seq = self.latest_cloud_seq + 1
        blob = pack_binary_cloud(next_seq, pts, cols, line_pts, line_cols)
        with self._lock:
            self.latest_cloud_seq = next_seq
            self.latest_cloud_bytes = blob
            self.latest_cloud_raw = (pts, cols, line_pts, line_cols)
            self._bump_locked()
        return next_seq, round(len(blob) / (1024.0 * 1024.0), 2)

    def record_mesh(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        vcols: np.ndarray,
        line_pts: np.ndarray,
        line_cols: np.ndarray,
        vnorms: Optional[np.ndarray] = None,
    ) -> tuple[int, float]:
        with self._lock:
            next_seq = self.latest_mesh_seq + 1
        blob = pack_binary_mesh(next_seq, verts, faces, vcols, line_pts, line_cols, vnorms=vnorms)
        with self._lock:
            self.latest_mesh_seq = next_seq
            self.latest_mesh_bytes = blob
            self.latest_mesh_raw = (verts, faces, vcols, line_pts, line_cols)
            self._bump_locked()
        return next_seq, round(len(blob) / (1024.0 * 1024.0), 2)

    def update_batch_mesh_stats(self, batch_idx: int, mesh_stats: dict[str, Any], mesh_mb: float) -> None:
        with self._lock:
            for b in reversed(self.batches):
                if b.get("batch_idx") == batch_idx:
                    sqm = b.get("static_quality_metrics")
                    if sqm is not None:
                        sqm["mesh"] = mesh_stats
                        sqm["mesh_mb"] = mesh_mb
                    self._bump_locked()
                    break

    def record_batch(self, batch_dict: dict[str, Any], depth_jpgs_by_node: dict[int, bytes]):
        now_m = time.monotonic()
        with self._lock:
            for nid, jpg in depth_jpgs_by_node.items():
                st = self._ensure_node(nid)
                st["depth_jpg"] = jpg
                st["depth_seq"] += 1
            if batch_dict.get("inter_node_skew_ms") is not None:
                self.last_skew_ms = batch_dict["inter_node_skew_ms"]
            if batch_dict.get("clock_sync"):
                self.clock_sync = batch_dict["clock_sync"]
            self._batch_times.append(now_m)
            self.batches.append(batch_dict)
            self._bump_locked()

    def get_frame(self, nid: int, view: str) -> tuple[Optional[bytes], str, int]:
        if view == "gt":
            with self._lock:
                cached = self._gt_cache.get(nid)
            if cached is not None:
                return cached, "image/png", 1
            gt_img = os.path.join(self.sim_dir, f"cam_{nid}.png")
            if os.path.exists(gt_img):
                with open(gt_img, "rb") as f:
                    data = f.read()
                with self._lock:
                    self._gt_cache[nid] = data
                return data, "image/png", 1
            return None, "image/png", 0

        bgr_to_encode = None
        target_seq = 0
        with self._lock:
            st = self.nodes.get(nid)
            if st is None:
                return None, "image/jpeg", 0
            if view == "raw":
                return st["raw_jpg"], "image/jpeg", st["raw_seq"]
            if view == "depth":
                return st["depth_jpg"], "image/jpeg", st["depth_seq"]
            # Lazy JPEG encoding for undistorted view, cached by undist_seq
            if st["undist_bgr"] is None:
                return None, "image/jpeg", 0
            if st["undist_jpg"] is not None and st["undist_jpg_seq"] == st["undist_seq"]:
                return st["undist_jpg"], "image/jpeg", st["undist_seq"]
            bgr_to_encode = st["undist_bgr"]
            target_seq = st["undist_seq"]

        ok, enc = cv2.imencode(".jpg", bgr_to_encode, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            return None, "image/jpeg", 0
        jpg_bytes = enc.tobytes()
        with self._lock:
            st = self.nodes.get(nid)
            if st is not None and st["undist_seq"] == target_seq:
                st["undist_jpg"] = jpg_bytes
                st["undist_jpg_seq"] = target_seq
        return jpg_bytes, "image/jpeg", target_seq

    def _read_calib_summary(self) -> dict[str, Any]:
        try:
            mt = os.path.getmtime(self.calib_path)
            if mt != self._calib_mtime:
                with open(self.calib_path) as f:
                    self._calib_cache = json.load(f).get("nodes", {})
                self._calib_mtime = mt
            return self._calib_cache
        except Exception:
            return {}

    def snapshot_state(self) -> dict[str, Any]:
        now_m = time.monotonic()
        now_w = time.time()
        cutoff = now_m - 3.0
        calib_nodes = self._read_calib_summary()
        vram = _get_vram_stats()

        with self._lock:
            nodes_out = []
            ts_list = []
            any_local_ts = False
            for nid in sorted(self.nodes.keys()):
                st = self.nodes[nid]
                fe = st["frame_events"]
                while fe and fe[0][0] < cutoff:
                    fe.popleft()
                pe = st["packet_events"]
                while pe and pe[0][0] < cutoff:
                    pe.popleft()

                window = 3.0
                if len(fe) >= 2:
                    dt = max(0.15, fe[-1][0] - fe[0][0])
                    fps = (len(fe) - 1) / dt
                elif len(fe) == 1:
                    fps = 1.0 / window
                else:
                    fps = 0.0

                bytes_win = sum(b for _, b in pe)
                kbps = (bytes_win * 8.0) / (window * 1000.0)
                total_f = st["frames_complete"] + st["frames_dropped"]
                drop_pct = (st["frames_dropped"] / total_f * 100.0) if total_f > 0 else 0.0
                last_age_ms = (now_m - st["last_rx_mono"]) * 1000.0 if st["last_rx_mono"] is not None else None
                if self.capture_mode == "free":
                    is_stale = last_age_ms is not None and last_age_ms > self.max_age_ms
                else:
                    is_stale = nid in self.stale_nodes
                if st["last_sender_ts_us"] is not None:
                    ts_list.append(st["last_sender_ts_us"])
                    if st["last_is_local_clock"]:
                        any_local_ts = True

                cnode = calib_nodes.get(str(nid), {})
                dist = cnode.get("dist", [0.0, 0.0])
                nodes_out.append({
                    "node_id": nid,
                    "color": NODE_COLORS_HEX[nid % len(NODE_COLORS_HEX)],
                    "packets_rx": st["packets_rx"],
                    "frames_complete": st["frames_complete"],
                    "frames_dropped": st["frames_dropped"],
                    "fec_recovered": st["fec_recovered"],
                    "drop_pct": round(drop_pct, 2),
                    "fps": round(fps, 1),
                    "kbps": round(kbps, 1),
                    "age_ms": round(last_age_ms, 0) if last_age_ms is not None else None,
                    "is_stale": bool(is_stale),
                    "moved": bool(st["moved"]),
                    "is_moving": bool(now_m < st["moving_until"]),
                    "motion_mad": st["motion_mad"],
                    "k1": round(float(dist[0]), 4) if len(dist) >= 1 else None,
                    "raw_seq": st["raw_seq"],
                    "undist_seq": st["undist_seq"],
                    "depth_seq": st["depth_seq"],
                    "hw": st.get("hw"),
                })

            recon_fps = 0.0
            if len(self._batch_times) >= 2 and (now_m - self._batch_times[-1]) < 4.0:
                dt = max(0.05, self._batch_times[-1] - self._batch_times[0])
                recon_fps = round((len(self._batch_times) - 1) / dt, 2)

            live_skew_ms = None
            if len(ts_list) >= 2 and not any_local_ts:
                live_skew_ms = round((max(ts_list) - min(ts_list)) / 1000.0, 2)

            batches_out = list(self.batches)
            controls = {
                "undistort_enabled": self.undistort_enabled,
                "continuous_inference": self.continuous_inference,
                "capture_mode": self.capture_mode,
                "recon_mode": self.recon_mode,
                "sim_scene": self.sim_scene,
                "process_res": self.process_res,
                "use_bf16": self.use_bf16,
                "use_ray_pose": self.use_ray_pose,
                "clean_filter": self.clean_filter,
                "use_calib_k": self.use_calib_k,
                "burst_frames": self.burst_frames,
                "auto_mesh": self.auto_mesh,
                "model_name": self.model_name,
                "max_age_ms": self.max_age_ms,
                "anchor_lock_enabled": self.anchor_lock_enabled,
                "trigger_pending": self.trigger_event.is_set(),
            }
            return {
                "system": {
                    "model": self.model_name,
                    "device": self.device_name,
                    "udp_port": self.udp_port,
                    "num_nodes": self.num_nodes,
                    "status": self.status,
                    "inference_running": self.inference_running,
                    "model_loading": self.model_loading,
                    "recon_fps": recon_fps,
                    "keyframe_count": self.keyframe_count,
                    "cloud_seq": self.latest_cloud_seq,
                    "mesh_seq": self.latest_mesh_seq,
                    "uptime_s": round(now_w - self.start_time, 1),
                    "has_calib": os.path.exists(self.calib_path),
                    "has_world_calib": self.has_world_calib,
                    "has_gt": self.has_gt,
                    "live_skew_ms": live_skew_ms,
                    "last_skew_ms": self.last_skew_ms,
                    "clock_sync": "mixed" if any_local_ts else self.clock_sync,
                },
                "vram": vram,
                "controls": controls,
                "nodes": nodes_out,
                "batches": batches_out,
            }


class ControlUpdate(BaseModel):
    undistort_enabled: Optional[bool] = None
    continuous_inference: Optional[bool] = None
    trigger_batch: Optional[bool] = None
    capture_mode: Optional[str] = None
    recon_mode: Optional[str] = None
    sim_scene: Optional[str] = None
    process_res: Optional[int] = None
    model_name: Optional[str] = None
    use_bf16: Optional[bool] = None
    use_ray_pose: Optional[bool] = None
    clean_filter: Optional[bool] = None
    use_calib_k: Optional[bool] = None
    burst_frames: Optional[int] = None
    auto_mesh: Optional[bool] = None
    add_keyframes: Optional[bool] = None
    refine_hires: Optional[bool] = None
    calibrate_world: Optional[bool] = None
    max_age_ms: Optional[float] = None
    anchor_lock_enabled: Optional[bool] = None
    relock_anchor: Optional[bool] = None
    move_node: Optional[int] = None
    move_duration_ms: Optional[int] = 3000
    reset_nodes: Optional[bool] = None
    reset_map: Optional[bool] = None
    lock_rig_bg: Optional[bool] = None
    lock_all_exposure: Optional[bool] = None
    node_exposure: Optional[dict[str, Any]] = None


def create_app(state: PipelineState, root_dir: str = ROOT_DIR) -> FastAPI:
    app = FastAPI(title="ESP32-S3 x DA3 HQ SIL Dashboard")
    static_dir = os.path.join(root_dir, "static")
    if os.path.isdir(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")
    placeholders: dict[tuple[int, str], bytes] = {}

    def get_placeholder(nid: int, view: str) -> bytes:
        key = (nid, view)
        if key not in placeholders:
            sub = "Waiting for UDP frame..." if view in ("raw", "undist") else "No data yet"
            placeholders[key] = _make_placeholder_jpg(f"Node {nid} ({view})", sub)
        return placeholders[key]

    @app.get("/")
    def index():
        idx = os.path.join(static_dir, "index.html")
        if not os.path.exists(idx):
            raise HTTPException(status_code=404, detail="static/index.html not found")
        return FileResponse(idx)

    @app.get("/api/state")
    def api_state():
        return JSONResponse(state.snapshot_state(), headers={"Cache-Control": "no-store"})

    @app.get("/api/events")
    async def api_events(request: Request):
        async def event_stream():
            last_ver = -1
            while True:
                if await request.is_disconnected():
                    break
                cur_ver = await asyncio.to_thread(state.wait_for_update, last_ver, 0.4)
                last_ver = cur_ver
                payload = json.dumps(state.snapshot_state(), separators=(",", ":"))
                yield f"event: state\ndata: {payload}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/cloud/latest")
    def api_cloud_latest(since: int = Query(0)):
        with state._lock:
            seq = state.latest_cloud_seq
            blob = state.latest_cloud_bytes
        if blob is None or seq <= since:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return Response(content=blob, media_type="application/octet-stream", headers={"X-Cloud-Seq": str(seq), "Cache-Control": "no-store"})

    @app.get("/api/mesh/latest")
    def api_mesh_latest(since: int = Query(0)):
        with state._lock:
            seq = state.latest_mesh_seq
            blob = state.latest_mesh_bytes
        if blob is None or seq <= since:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return Response(content=blob, media_type="application/octet-stream", headers={"X-Mesh-Seq": str(seq), "Cache-Control": "no-store"})

    @app.get("/api/export/latest.glb")
    def api_export_glb():
        with state._lock:
            raw = state.latest_cloud_raw
        if raw is None:
            raise HTTPException(status_code=404, detail="No point cloud available yet")
        pts, cols, lpts, lcols = raw
        glb_bytes = export_cloud_to_glb_bytes(pts, cols, lpts, lcols)
        return Response(
            content=glb_bytes,
            media_type="model/gltf-binary",
            headers={"Content-Disposition": 'attachment; filename="da3_points.glb"', "Cache-Control": "no-store"},
        )

    @app.get("/api/export/latest_mesh.glb")
    def api_export_mesh_glb():
        with state._lock:
            raw = state.latest_mesh_raw
        if raw is None:
            raise HTTPException(status_code=404, detail="No solid mesh available yet")
        verts, faces, vcols, lpts, lcols = raw
        glb_bytes = export_mesh_to_glb_bytes(verts, faces, vcols, lpts, lcols)
        return Response(
            content=glb_bytes,
            media_type="model/gltf-binary",
            headers={"Content-Disposition": 'attachment; filename="da3_mesh.glb"', "Cache-Control": "no-store"},
        )

    @app.get("/api/frames")
    def api_frames(view: str = Query("undist", pattern="^(raw|undist|depth|gt|split)$"), seqs: str = Query("")):
        prev: dict[str, int] = {}
        if seqs:
            for item in seqs.split(","):
                if ":" in item:
                    k, v = item.split(":", 1)
                    try:
                        prev[k.strip()] = int(v.strip())
                    except ValueError:
                        pass

        def pack(nid: int, v: str, key: str) -> dict[str, Any]:
            data, media_type, seq = state.get_frame(nid, v)
            if data is None:
                if prev.get(key) == -1:
                    return {"seq": -1, "unchanged": True}
                ph = get_placeholder(nid, v)
                return {"seq": -1, "mime": "image/jpeg", "b64": base64.b64encode(ph).decode("ascii")}
            if prev.get(key) == seq:
                return {"seq": seq, "unchanged": True}
            return {"seq": seq, "mime": media_type, "b64": base64.b64encode(data).decode("ascii")}

        frames: dict[str, Any] = {}
        for nid in range(state.num_nodes):
            if view == "split":
                frames[str(nid)] = {"raw": pack(nid, "raw", f"{nid}_raw"), "undist": pack(nid, "undist", f"{nid}_undist")}
            else:
                frames[str(nid)] = pack(nid, view, str(nid))
        return JSONResponse({"view": view, "frames": frames}, headers={"Cache-Control": "no-store"})

    @app.get("/api/gt/overview.png")
    def api_gt_overview():
        p = os.path.join(state.sim_dir, "overview.png")
        if not os.path.exists(p):
            raise HTTPException(status_code=404, detail="overview.png not found")
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/gt/scene.glb")
    def api_gt_glb():
        p = os.path.join(state.sim_dir, "gt_scene.glb")
        if not os.path.exists(p):
            raise HTTPException(status_code=404, detail="gt_scene.glb not found")
        return FileResponse(p, media_type="model/gltf-binary", headers={"Cache-Control": "no-store"})

    @app.post("/api/control")
    def api_control(body: ControlUpdate):
        now_m = time.monotonic()
        with state._lock:
            if body.undistort_enabled is not None:
                state.undistort_enabled = bool(body.undistort_enabled)
            if body.continuous_inference is not None:
                state.continuous_inference = bool(body.continuous_inference)
            if body.capture_mode in ("free", "triggered"):
                state.capture_mode = body.capture_mode
            if body.recon_mode in ("static_scan", "dynamic"):
                state.recon_mode = body.recon_mode
                state.pending_commands.put({"cmd": "set_recon_mode", "mode": body.recon_mode})
            if body.sim_scene in ("static", "dynamic"):
                state.sim_scene = body.sim_scene
                state.pending_commands.put({"cmd": "set_sim_scene", "scene": body.sim_scene})
            if body.process_res is not None and int(body.process_res) in ALLOWED_RES:
                res = int(body.process_res)
                if res != state.process_res:
                    state.process_res = res
                    state.pending_commands.put({"cmd": "set_process_res", "process_res": res})
            if body.model_name is not None and body.model_name in ALLOWED_MODELS:
                if body.model_name != state.model_name:
                    state.pending_commands.put({"cmd": "set_model", "model_name": body.model_name})
            if body.use_bf16 is not None:
                state.use_bf16 = bool(body.use_bf16)
            if body.use_ray_pose is not None:
                state.use_ray_pose = bool(body.use_ray_pose)
            if body.clean_filter is not None:
                state.clean_filter = bool(body.clean_filter)
            if body.use_calib_k is not None:
                state.use_calib_k = bool(body.use_calib_k)
            if body.burst_frames is not None and int(body.burst_frames) in ALLOWED_BURST:
                state.burst_frames = int(body.burst_frames)
            if body.auto_mesh is not None:
                state.auto_mesh = bool(body.auto_mesh)
            if body.add_keyframes:
                state.pending_commands.put({"cmd": "add_keyframes"})
            if body.refine_hires:
                state.pending_commands.put({"cmd": "refine_hires"})
                state.trigger_event.set()
            if body.calibrate_world:
                state.pending_commands.put({"cmd": "calibrate_world"})
            if body.max_age_ms is not None and body.max_age_ms > 0:
                state.max_age_ms = float(body.max_age_ms)
            if body.anchor_lock_enabled is not None:
                state.anchor_lock_enabled = bool(body.anchor_lock_enabled)
            if body.relock_anchor:
                state.relock_anchor_event.set()
            if body.move_node is not None and 0 <= body.move_node < state.num_nodes:
                nid = int(body.move_node)
                dur_ms = max(500, int(body.move_duration_ms or 3000))
                st = state.nodes[nid]
                moving_to_new = not st["moved"]
                st["moved"] = moving_to_new
                st["moving_until"] = now_m + (dur_ms / 1000.0) + 0.35
                state.pending_commands.put({"cmd": "move_node", "node_id": nid, "duration_ms": dur_ms, "add_kf": moving_to_new})
            if body.reset_nodes:
                dur_ms = 2000
                for nid, st in state.nodes.items():
                    if st["moved"]:
                        st["moved"] = False
                        st["moving_until"] = now_m + (dur_ms / 1000.0) + 0.35
                state.pending_commands.put({"cmd": "reset_nodes", "duration_ms": dur_ms})
            if body.reset_map:
                state.pending_commands.put({"cmd": "reset_map"})
            if body.lock_rig_bg:
                state.pending_commands.put({"cmd": "lock_rig_bg"})
            if body.lock_all_exposure is not None:
                state.pending_commands.put({"cmd": "lock_all_exposure", "locked": bool(body.lock_all_exposure)})
            if body.node_exposure and "node_id" in body.node_exposure:
                state.pending_commands.put({
                    "cmd": "set_node_exposure",
                    "node_id": int(body.node_exposure["node_id"]),
                    "locked": bool(body.node_exposure.get("locked", False)),
                })
            if body.trigger_batch:
                state.trigger_event.set()
            state._bump_locked()
            return JSONResponse({
                "undistort_enabled": state.undistort_enabled,
                "continuous_inference": state.continuous_inference,
                "recon_mode": state.recon_mode,
                "process_res": state.process_res,
                "use_ray_pose": state.use_ray_pose,
                "clean_filter": state.clean_filter,
                "use_calib_k": state.use_calib_k,
                "burst_frames": state.burst_frames,
                "auto_mesh": state.auto_mesh,
                "model_name": state.model_name,
            })

    return app


def start_dashboard_server(state: PipelineState, host: str = "0.0.0.0", port: int = 8080) -> threading.Thread:
    app = create_app(state, root_dir=state.root_dir)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, name="dashboard-server", daemon=True)
    t.start()
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    state = PipelineState(root_dir=ROOT_DIR)
    state.set_status("Standalone Replay Mode")
    uvicorn.run(create_app(state, root_dir=ROOT_DIR), host=args.host, port=args.port, log_level="info")
