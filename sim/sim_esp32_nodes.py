import argparse, json, math, os, queue, random, socket, sys, threading, time
import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from protocol import (
    CHUNK_SIZE,
    CMD_CAPTURE,
    CMD_MOVE_NODE,
    CMD_RESET_NODES,
    CMD_SET_SIM_SCENE,
    encode_fec_groups,
    pack_data_pkt,
    pack_fec_pkt,
    unpack_ctrl_pkt,
)
from scene_modes import make_distortion_map

GT_PATH = os.path.join(ROOT_DIR, "sim_frames", "gt_cameras.json")
CALIB_PATH = os.path.join(ROOT_DIR, "calib", "node_params.json")


def _send_frame(
    sock, node_id, frame_id, pinhole, map_x, map_y, gain, host, port, jpeg_q, loss_prob, ts_us, chunk_pace_us, use_fec=True
):
    distorted = cv2.remap(pinhole, map_x, map_y, cv2.INTER_LINEAR)
    noise = np.random.normal(0, 2.5, distorted.shape).astype(np.float32)
    degraded = np.clip(distorted.astype(np.float32) * gain + noise, 0, 255).astype(np.uint8)

    ok, buf = cv2.imencode(".jpg", degraded, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    if not ok:
        return
    payload = buf.tobytes()
    total = math.ceil(len(payload) / CHUNK_SIZE)
    pace_s = max(0.0, chunk_pace_us / 1e6)
    for idx in range(total):
        if loss_prob > 0.0 and random.random() < loss_prob:
            continue
        part = payload[idx * CHUNK_SIZE : (idx + 1) * CHUNK_SIZE]
        sock.sendto(pack_data_pkt(node_id, frame_id, idx, total, ts_us, part), (host, port))
        if pace_s > 0.0 and idx + 1 < total:
            time.sleep(pace_s)

    if use_fec:
        for gstart, glen, xor_len, xor_payload in encode_fec_groups(payload, chunk_size=CHUNK_SIZE):
            if loss_prob > 0.0 and random.random() < loss_prob:
                continue
            sock.sendto(
                pack_fec_pkt(node_id, frame_id, gstart, total, ts_us, glen, xor_len, xor_payload),
                (host, port),
            )


class NodeAnimState:
    def __init__(self, n_steps: int):
        self.n_steps = max(1, n_steps)
        self.start_pos = 0.0
        self.target_pos = 0.0
        self.start_t = 0.0
        self.duration_s = 0.0
        self._lock = threading.Lock()

    def _raw_pos_locked(self, now: float) -> float:
        if self.duration_s <= 1e-6 or now >= self.start_t + self.duration_s:
            return self.target_pos
        u = max(0.0, min(1.0, (now - self.start_t) / self.duration_s))
        s = u * u * (3.0 - 2.0 * u)
        return self.start_pos + (self.target_pos - self.start_pos) * s

    def trigger_toggle(self, duration_s: float = 3.0) -> float:
        now = time.monotonic()
        with self._lock:
            cur = self._raw_pos_locked(now)
            self.start_pos = cur
            self.target_pos = 1.0 if cur < 0.5 else 0.0
            self.start_t = now
            self.duration_s = max(0.4, duration_s)
            return self.target_pos

    def move_to(self, target_pos: float, duration_s: float = 2.0):
        now = time.monotonic()
        with self._lock:
            cur = self._raw_pos_locked(now)
            if abs(cur - target_pos) < 1e-3:
                return
            self.start_pos = cur
            self.target_pos = float(target_pos)
            self.start_t = now
            self.duration_s = max(0.4, duration_s)

    def step_index(self, now: float) -> int:
        with self._lock:
            p = self._raw_pos_locked(now)
        return int(round(p * (self.n_steps - 1)))

    def is_moving(self, now: float) -> bool:
        with self._lock:
            return self.duration_s > 1e-6 and now < self.start_t + self.duration_s


class SimSceneController:
    def __init__(self, num_nodes: int, n_dyn: int, move_step_counts: dict[int, int]):
        self.num_nodes = num_nodes
        self.n_dyn = n_dyn
        self.sim_scene = "static"
        self.dyn_idx = 0
        self.anims = {i: NodeAnimState(move_step_counts.get(i, 1)) for i in range(num_nodes)}
        self._lock = threading.Lock()

    def set_scene(self, scene_name: str):
        with self._lock:
            self.sim_scene = "dynamic" if scene_name == "dynamic" else "static"
            if self.sim_scene == "dynamic":
                self.dyn_idx = 0

    def next_dynamic_index(self) -> int:
        with self._lock:
            if self.n_dyn <= 0:
                return 0
            idx = self.dyn_idx
            self.dyn_idx = (self.dyn_idx + 1) % self.n_dyn
            return idx

    def current_dynamic_index(self) -> int:
        with self._lock:
            return self.dyn_idx % max(1, self.n_dyn)

    def get_scene(self) -> str:
        with self._lock:
            return self.sim_scene


def node_worker(
    node_id,
    base_img,
    move_imgs,
    dyn_imgs,
    ctrl: SimSceneController,
    map_x,
    map_y,
    host,
    port,
    preview_fps,
    jpeg_q,
    loss_prob,
    mode,
    trig_queue,
    stagger_ms,
    chunk_pace_us,
    use_fec=True,
):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    frame_id = 0
    gain = np.array([random.uniform(0.94, 1.06) for _ in range(3)], dtype=np.float32)
    preview_dt = 1.0 / max(1.0, preview_fps)

    def pick_frame(now_m: float, dyn_override: int | None = None):
        if ctrl.get_scene() == "dynamic" and dyn_imgs:
            di = dyn_override if dyn_override is not None else ctrl.current_dynamic_index()
            return dyn_imgs[di % len(dyn_imgs)]
        if move_imgs:
            si = ctrl.anims[node_id].step_index(now_m)
            return move_imgs[si]
        return base_img

    if mode == "triggered":
        was_moving = False
        last_preview_t = 0.0
        while True:
            now_m = time.monotonic()
            moving = ctrl.anims[node_id].is_moving(now_m)
            # Stream smooth 12 FPS previews while moving OR while dynamic object is playing
            if moving or was_moving or ctrl.get_scene() == "dynamic":
                if (now_m - last_preview_t) >= preview_dt or (was_moving and not moving):
                    frame_img = pick_frame(now_m)
                    _send_frame(
                        sock, node_id, frame_id, frame_img, map_x, map_y, gain,
                        host, port, jpeg_q, loss_prob, int(time.time() * 1e6), chunk_pace_us, use_fec=use_fec,
                    )
                    frame_id += 1
                    last_preview_t = now_m
                was_moving = moving

            try:
                trig_seq, shutter_ts_us, dyn_idx = trig_queue.get(timeout=0.025)
            except queue.Empty:
                continue

            if stagger_ms > 0.0 and node_id > 0:
                time.sleep((node_id * stagger_ms) / 1000.0)
            frame_img = pick_frame(time.monotonic(), dyn_override=dyn_idx)
            _send_frame(
                sock, node_id, frame_id, frame_img, map_x, map_y, gain,
                host, port, jpeg_q, loss_prob, shutter_ts_us, chunk_pace_us, use_fec=use_fec,
            )
            frame_id += 1
    else:
        while True:
            t0 = time.monotonic()
            frame_img = pick_frame(t0)
            _send_frame(
                sock, node_id, frame_id, frame_img, map_x, map_y, gain,
                host, port, jpeg_q, loss_prob, int(time.time() * 1e6), chunk_pace_us, use_fec=use_fec,
            )
            frame_id += 1
            dt = max(0.0, preview_dt - (time.monotonic() - t0))
            time.sleep(dt)


def trigger_listener(trigger_port: int, trig_queues: list, ctrl: SimSceneController):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", trigger_port))
    print(f"Listening for UDP control commands on :{trigger_port}", flush=True)
    while True:
        pkt, _ = sock.recvfrom(1024)
        parsed = unpack_ctrl_pkt(pkt)
        if parsed is None:
            continue
        cmd, param, arg = parsed
        if cmd == CMD_CAPTURE:
            shutter_ts_us = int(time.time() * 1e6)
            dyn_idx = ctrl.next_dynamic_index() if ctrl.get_scene() == "dynamic" else 0
            for q in trig_queues:
                q.put((param, shutter_ts_us, dyn_idx))
        elif cmd == CMD_MOVE_NODE:
            nid = int(param)
            dur_s = max(0.5, float(arg) / 1000.0) if arg > 0 else 3.0
            if nid in ctrl.anims:
                ctrl.anims[nid].trigger_toggle(dur_s)
        elif cmd == CMD_SET_SIM_SCENE:
            ctrl.set_scene("dynamic" if param == 1 else "static")
        elif cmd == CMD_RESET_NODES:
            dur_s = max(0.5, float(arg) / 1000.0) if arg > 0 else 2.0
            for anim in ctrl.anims.values():
                anim.move_to(0.0, dur_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=GT_PATH)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--preview-fps", type=float, default=12.0)
    ap.add_argument("--quality", type=int, default=65)
    ap.add_argument("--loss", type=float, default=0.0)
    ap.add_argument("--mode", choices=["free", "triggered"], default="triggered")
    ap.add_argument("--trigger-port", type=int, default=5006)
    ap.add_argument("--stagger-ms", type=float, default=10.0)
    ap.add_argument("--chunk-pace-us", type=float, default=100.0)
    ap.add_argument("--calib-out", default=CALIB_PATH)
    ap.add_argument("--no-write-calib", action="store_true")
    ap.add_argument("--no-fec", action="store_true")
    args = ap.parse_args()

    with open(args.gt) as f:
        meta = json.load(f)

    w, h = meta["out_size"]
    K_base = np.array(meta["K_out"], dtype=np.float64)
    K_render = np.array(meta["K_render"], dtype=np.float64)

    move_imgs_by_node = {}
    move_step_counts = {}
    for cam in meta["cameras"]:
        nid = cam["node_id"]
        imgs = [cv2.imread(s["image"]) for s in meta.get("node_moves", {}).get(str(nid), [])]
        imgs = [im for im in imgs if im is not None]
        move_imgs_by_node[nid] = imgs
        move_step_counts[nid] = len(imgs)

    dyn_meta = meta.get("dynamic_frames", [])
    dyn_imgs_by_node = {cam["node_id"]: [] for cam in meta["cameras"]}
    for df in dyn_meta:
        for i, p in enumerate(df["images"]):
            if i in dyn_imgs_by_node:
                im = cv2.imread(p)
                if im is not None:
                    dyn_imgs_by_node[i].append(im)

    ctrl = SimSceneController(len(meta["cameras"]), len(dyn_meta), move_step_counts)
    rng = random.Random(42)
    calib_data = {"out_size": [w, h], "nodes": {}}
    trig_queues = [queue.Queue() for _ in meta["cameras"]]
    threads = []

    for idx, cam in enumerate(meta["cameras"]):
        nid = cam["node_id"]
        base_img = cv2.imread(cam["image"])
        dist = np.array([
            rng.uniform(-0.28, -0.20),
            rng.uniform(0.05, 0.11),
            rng.uniform(-0.002, 0.002),
            rng.uniform(-0.002, 0.002),
            0.0,
        ], dtype=np.float64)
        calib_data["nodes"][str(nid)] = {"K": K_base.tolist(), "dist": dist.tolist()}
        mx, my = make_distortion_map(w, h, K_base, dist, K_render)

        threads.append(threading.Thread(
            target=node_worker,
            args=(
                nid, base_img, move_imgs_by_node[nid], dyn_imgs_by_node[nid], ctrl,
                mx, my, args.host, args.port, args.preview_fps, args.quality, args.loss,
                args.mode, trig_queues[idx], args.stagger_ms, args.chunk_pace_us, not args.no_fec,
            ),
            daemon=True,
        ))

    if not args.no_write_calib:
        os.makedirs(os.path.dirname(os.path.abspath(args.calib_out)), exist_ok=True)
        tmp_path = args.calib_out + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(calib_data, f, indent=2)
        os.replace(tmp_path, args.calib_out)

    threading.Thread(target=trigger_listener, args=(args.trigger_port, trig_queues, ctrl), daemon=True).start()
    print(
        f"Streaming 5 virtual ESP32-S3 nodes -> {args.host}:{args.port} "
        f"(mode={args.mode}, preview={args.preview_fps:.0f}fps, stagger={args.stagger_ms:.0f}ms, pace={args.chunk_pace_us:.0f}us)",
        flush=True,
    )
    for t in threads:
        t.start()
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
