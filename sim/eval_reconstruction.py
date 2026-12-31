import argparse, contextlib, json, os, sys, time
from typing import Any, Optional

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
import trimesh

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import scene_modes as sm

SCRATCH_DIR = os.environ.get("EVAL_SCRATCH_DIR", os.path.join(ROOT_DIR, "sim_bench", "eval_scratch"))
CACHE_DIR = os.path.join(SCRATCH_DIR, "eval_cache")
MESH_DIR = os.path.join(SCRATCH_DIR, "eval_meshes")
GT_GLB = os.path.join(ROOT_DIR, "sim_frames", "gt_scene.glb")
GT_JSON = os.path.join(ROOT_DIR, "sim_frames", "gt_cameras.json")
CALIB_JSON = os.path.join(ROOT_DIR, "calib", "node_params.json")


class CachedPrediction:
    def __init__(self, depth, conf, extrinsics, intrinsics, processed_images):
        self.depth = depth
        self.conf = conf
        self.extrinsics = extrinsics
        self.intrinsics = intrinsics
        self.processed_images = processed_images


_make_distortion_map = sm.make_distortion_map


def _simulate_node_burst(img_path, mx, my, undist_mx, undist_my, seed, burst=4, jpeg_q=65):
    pinhole = cv2.imread(img_path)
    if pinhole is None:
        raise FileNotFoundError(img_path)
    rng = np.random.default_rng(seed)
    gain = rng.uniform(0.95, 1.05, size=3).astype(np.float32)
    distorted = cv2.remap(pinhole, mx, my, cv2.INTER_LINEAR)
    stack = []
    for _ in range(burst):
        noise = rng.normal(0.0, 2.5, distorted.shape).astype(np.float32)
        degraded = np.clip(distorted.astype(np.float32) * gain + noise, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", degraded, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        undist = cv2.remap(dec, undist_mx, undist_my, cv2.INTER_LINEAR)
        stack.append(undist.astype(np.float32))
    avg_bgr = np.clip(np.mean(np.stack(stack, axis=0), axis=0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(avg_bgr, cv2.COLOR_BGR2RGB)


def build_sim_views_with_K(
    kf_set: str = "9kf", burst: int = 4, isotropic: bool = False
) -> tuple[list[np.ndarray], np.ndarray]:
    with open(GT_JSON) as f:
        meta = json.load(f)
    with open(CALIB_JSON) as f:
        calib = json.load(f)
    w, h = meta["out_size"]
    K_render = np.array(meta["K_render"], dtype=np.float64)

    dist_maps = {}
    undist_maps = {}
    new_Ks = {}
    for nid in range(5):
        p = calib["nodes"][str(nid)]
        K = np.array(p["K"], dtype=np.float64)
        dist = np.array(p["dist"], dtype=np.float64)
        dist_maps[nid] = _make_distortion_map(w, h, K, dist, K_render)
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0.0)
        if isotropic:
            f_iso = max(float(new_K[0, 0]), float(new_K[1, 1]))
            new_K[0, 0] = f_iso
            new_K[1, 1] = f_iso
        new_Ks[nid] = new_K.astype(np.float32)
        undist_maps[nid] = cv2.initUndistortRectifyMap(K, dist, None, new_K, (w, h), cv2.CV_32FC1)

    rgbs = []
    Ks = []
    for cam in meta["cameras"]:
        nid = cam["node_id"]
        rgbs.append(_simulate_node_burst(cam["image"], *dist_maps[nid], *undist_maps[nid], seed=100 + nid, burst=burst))
        Ks.append(new_Ks[nid])

    if kf_set == "9kf":
        for idx, nid in enumerate([4, 0, 2, 1]):
            steps = meta["node_moves"][str(nid)]
            img_path = steps[-1]["image"]
            rgbs.append(_simulate_node_burst(img_path, *dist_maps[nid], *undist_maps[nid], seed=200 + idx, burst=burst))
            Ks.append(new_Ks[nid])
    return rgbs, np.stack(Ks, axis=0)


def build_sim_views(kf_set: str = "9kf", burst: int = 4, isotropic: bool = False) -> list[np.ndarray]:
    rgbs, _ = build_sim_views_with_K(kf_set=kf_set, burst=burst, isotropic=isotropic)
    return rgbs


def load_or_run_prediction(
    model_ref,
    tag: str,
    kf_set: str,
    process_res: int,
    use_ray_pose: bool = True,
    isotropic: bool = False,
    pass1_pred: Optional[CachedPrediction] = None,
    use_calib_K: bool = False,
) -> CachedPrediction:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{tag}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return CachedPrediction(d["depth"], d["conf"], d["extrinsics"], d["intrinsics"], d["processed_images"])

    import torch
    from depth_anything_3.api import DepthAnything3

    if model_ref["model"] is None:
        print("Loading depth-anything/DA3-LARGE-1.1 onto CUDA...", flush=True)
        model_ref["model"] = DepthAnything3.from_pretrained("depth-anything/DA3-LARGE-1.1").to("cuda")
    model = model_ref["model"]
    rgbs, Ks = build_sim_views_with_K(kf_set=kf_set, burst=4, isotropic=isotropic)
    print(
        f"Running DA3 inference for {tag} ({len(rgbs)} views @ {process_res}px, "
        f"ray_pose={use_ray_pose}, iso={isotropic}, 2passK={pass1_pred is not None and use_calib_K})...",
        flush=True,
    )
    t0 = time.monotonic()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        if pass1_pred is not None and use_calib_K:
            exts_in = np.asarray(pass1_pred.extrinsics, dtype=np.float32)
            # DA3 expects (N, 4, 4) extrinsics
            if exts_in.ndim == 3 and exts_in.shape[1] == 3:
                e4 = np.repeat(np.eye(4, dtype=np.float32)[None], len(exts_in), axis=0)
                e4[:, :3, :4] = exts_in
                exts_in = e4
            pred = model.inference(
                rgbs,
                extrinsics=exts_in,
                intrinsics=Ks,
                align_to_input_ext_scale=False,
                process_res=process_res,
                use_ray_pose=use_ray_pose,
                export_dir=None,
            )
        else:
            pred = model.inference(rgbs, process_res=process_res, use_ray_pose=use_ray_pose, export_dir=None)
    dt = time.monotonic() - t0
    print(f"  done in {dt:.2f}s | depth={pred.depth.shape}", flush=True)
    if pass1_pred is not None and use_calib_K:
        H, W = pred.depth.shape[1:]
        orig_H, orig_W = rgbs[0].shape[:2]
        sx, sy = W / float(orig_W), H / float(orig_H)
        k_exp = Ks[0].copy()
        k_exp[0, :] *= sx
        k_exp[1, :] *= sy
        print(
            f"  2passK check cam0: expected fx={k_exp[0,0]:.1f} fy={k_exp[1,1]:.1f} cx={k_exp[0,2]:.1f} cy={k_exp[1,2]:.1f} "
            f"| pred fx={pred.intrinsics[0,0,0]:.1f} fy={pred.intrinsics[0,1,1]:.1f} cx={pred.intrinsics[0,0,2]:.1f} cy={pred.intrinsics[0,1,2]:.1f}",
            flush=True,
        )
    np.savez(
        path,
        depth=np.asarray(pred.depth, dtype=np.float32),
        conf=np.asarray(pred.conf, dtype=np.float32),
        extrinsics=np.asarray(pred.extrinsics, dtype=np.float32),
        intrinsics=np.asarray(pred.intrinsics, dtype=np.float32),
        processed_images=np.asarray(pred.processed_images, dtype=np.uint8),
    )
    res = CachedPrediction(
        np.asarray(pred.depth, dtype=np.float32),
        np.asarray(pred.conf, dtype=np.float32),
        np.asarray(pred.extrinsics, dtype=np.float32),
        np.asarray(pred.intrinsics, dtype=np.float32),
        np.asarray(pred.processed_images, dtype=np.uint8),
    )
    del pred
    torch.cuda.empty_cache()
    return res


def load_gt_data():
    scene = trimesh.load(GT_GLB, force="scene")
    full_meshes = []
    obj_meshes = []
    for node_name in scene.graph.nodes_geometry:
        if node_name.startswith("CamMarker"):
            continue
        T, gname = scene.graph[node_name]
        m = scene.geometry[gname].copy()
        m.apply_transform(T)
        full_meshes.append(m)
        if node_name != "Floor":
            obj_meshes.append(m)

    gt_full = trimesh.util.concatenate(full_meshes)
    gt_objs = trimesh.util.concatenate(obj_meshes)

    rng = np.random.default_rng(123)
    np.random.seed(123)
    full_pts, full_fidx = trimesh.sample.sample_surface(gt_full, 250_000)
    full_nrm = gt_full.face_normals[full_fidx]
    obj_pts, obj_fidx = trimesh.sample.sample_surface(gt_objs, 150_000)
    obj_nrm = gt_objs.face_normals[obj_fidx]

    # Ground-truth camera positions & rotations in glTF Y-up: Blender (x,y,z) -> (x,z,-y)
    B2G = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
    with open(GT_JSON) as f:
        meta = json.load(f)
    gt_pos = []
    gt_fwd = []
    for cam in meta["cameras"]:
        c2w_b = np.array(cam["c2w_blender"], dtype=np.float64)
        gt_pos.append(B2G @ c2w_b[:3, 3])
        gt_fwd.append(B2G @ (-c2w_b[:3, 2]))
    return {
        "full_pts": np.asarray(full_pts, dtype=np.float64),
        "full_nrm": np.asarray(full_nrm, dtype=np.float64),
        "full_tree": cKDTree(full_pts),
        "obj_pts": np.asarray(obj_pts, dtype=np.float64),
        "obj_nrm": np.asarray(obj_nrm, dtype=np.float64),
        "obj_tree": cKDTree(obj_pts),
        "gt_cam_pos": np.asarray(gt_pos, dtype=np.float64),
        "gt_cam_fwd": np.asarray(gt_fwd, dtype=np.float64),
    }


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    s, R, t = sm.umeyama_sim3(src, dst)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return s, R, t, T


_rotation_between_vectors = sm._rotation_between_vectors


def compute_leveling_transform(pred, valid_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute a rigid Y-up leveling transform via scene_modes and return (A_final, residual_tilt_deg)."""
    N = pred.depth.shape[0]
    c2ws = [np.linalg.inv(sm._as_homogeneous44(pred.extrinsics[i])) for i in range(N)]
    up_vec = np.stack([-c[:3, 1] for c in c2ws], axis=0).mean(axis=0)
    up_vec /= max(np.linalg.norm(up_vec), 1e-12)
    A_final = sm.compute_leveling_transform(pred, valid_mask, num_base_nodes=min(5, N))
    apices_base = np.stack([(A_final @ c)[:3, 3] for c in c2ws[: min(5, N)]], axis=0)
    assert float(apices_base[:, 2].mean()) > 0.0, f"Yaw flip detected: mean base cam Z={apices_base[:, 2].mean()}"
    tilt_deg = float(np.degrees(np.arccos(np.clip(np.dot(A_final[:3, :3] @ up_vec, [0, 1, 0]), -1.0, 1.0))))
    return A_final, tilt_deg


def _measure_floor_tilt_deg(pts: np.ndarray) -> float:
    if len(pts) < 200:
        return float("nan")
    step = max(1, len(pts) // 25_000)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts[::step].astype(np.float64))
    plane, _ = pcd.segment_plane(distance_threshold=0.025, ransac_n=3, num_iterations=600)
    n = np.array(plane[:3], dtype=np.float64)
    n /= max(np.linalg.norm(n), 1e-12)
    return float(np.degrees(np.arccos(np.clip(abs(n[1]), 0.0, 1.0))))


def _bilateral_filter_depth(depth: np.ndarray, valid_mask: np.ndarray, d: int = 5, sigma_color: float = 0.04, sigma_space: float = 3.0) -> np.ndarray:
    """Edge-preserving bilateral smoothing over valid depth pixels without bleeding zeros."""
    N, H, W = depth.shape
    out = depth.copy()
    for i in range(N):
        dep = depth[i].astype(np.float32)
        m = (valid_mask[i] & np.isfinite(dep) & (dep > 0)).astype(np.float32)
        if m.sum() < 10:
            continue
        # Normalized convolution style: smooth both dep*m and m via Gaussian or masked bilateral
        dep_fill = dep.copy()
        med = float(np.median(dep[m > 0.5]))
        dep_fill[m < 0.5] = med
        filt = cv2.bilateralFilter(dep_fill, d=d, sigmaColor=sigma_color * med, sigmaSpace=sigma_space)
        out[i] = np.where(m > 0.5, filt, dep)
    return out


def build_tsdf_custom(
    pred,
    A_final: np.ndarray,
    valid_mask: np.ndarray,
    engine: str = "uniform",
    resolution: int = 208,
    voxel_len_m: float = 0.010,
    vbg_div: float = 480.0,
    sdf_trunc_mult: float = 3.5,
    taubin_iters: int = 0,
    depth_override: Optional[np.ndarray] = None,
    min_cluster_tris: int = 100,
    scene_scale: float = 1.0,
):
    t0 = time.monotonic()
    depth_src = depth_override if depth_override is not None else pred.depth
    N, H, W = depth_src.shape
    s_a = float(abs(np.linalg.det(A_final[:3, :3])) ** (1.0 / 3.0))
    if not np.isfinite(s_a) or s_a < 1e-6:
        s_a = 1.0
    R_a = A_final[:3, :3] / s_a

    sub_mask = np.zeros_like(valid_mask)
    sub_mask[:, ::4, ::4] = valid_mask[:, ::4, ::4]
    pts_sub, _, _ = sm._backproject_with_mask(depth_src, pred.intrinsics, pred.extrinsics, pred.processed_images, sub_mask, A_final)
    if len(pts_sub) < 50:
        return sm.EMPTY_PTS, sm.EMPTY_FACES, sm.EMPTY_COLS, {"num_verts": 0, "num_faces": 0, "tsdf_ms": 0.0}

    lo = np.percentile(pts_sub, 1, axis=0)
    hi = np.percentile(pts_sub, 99, axis=0)
    center = 0.5 * (lo + hi)
    length = float(max(np.max(hi - lo), 0.25) * 1.15)
    origin = center - 0.5 * length

    if engine == "vbg":
        vlen = max(0.002, float(scene_scale / vbg_div))
        depth_trunc = float(max(length * 2.5, np.percentile(depth_src[valid_mask], 99) * s_a * 1.25))
        vbg = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
            attr_channels=((1), (1), (3)),
            voxel_size=vlen,
            block_resolution=8,
            block_count=25000,
            device=o3d.core.Device("CPU:0"),
        )
        for i in range(N):
            d_clean = np.where(valid_mask[i], depth_src[i] * s_a, 0.0).astype(np.float32)
            col_f = np.ascontiguousarray(pred.processed_images[i], dtype=np.float32) / 255.0
            dep_t = o3d.t.geometry.Image(np.ascontiguousarray(d_clean))
            col_t = o3d.t.geometry.Image(col_f)
            K_t = o3d.core.Tensor(np.asarray(pred.intrinsics[i], dtype=np.float64))
            c2w_i = np.linalg.inv(sm._as_homogeneous44(pred.extrinsics[i]))
            c2w_rigid = np.eye(4, dtype=np.float64)
            c2w_rigid[:3, :3] = R_a @ c2w_i[:3, :3]
            c2w_rigid[:3, 3] = (A_final @ c2w_i)[:3, 3]
            ext_t = o3d.core.Tensor(np.linalg.inv(c2w_rigid))
            frustum = vbg.compute_unique_block_coordinates(dep_t, K_t, ext_t, depth_scale=1.0, depth_max=depth_trunc)
            vbg.integrate(
                frustum, dep_t, col_t, K_t, ext_t,
                depth_scale=1.0, depth_max=depth_trunc, trunc_voxel_multiplier=float(sdf_trunc_mult),
            )
        mesh = vbg.extract_triangle_mesh(weight_threshold=1.5).to_legacy()
    else:
        if engine == "scalable":
            vlen = float(voxel_len_m * s_a)
            sdf_trunc = float(vlen * sdf_trunc_mult)
            vol = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=vlen,
                sdf_trunc=sdf_trunc,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
            )
            depth_trunc = float(max(length * 2.5, np.percentile(depth_src[valid_mask], 99) * s_a * 1.25))
        else:
            vlen = length / float(resolution)
            sdf_trunc = vlen * sdf_trunc_mult
            vol = o3d.pipelines.integration.UniformTSDFVolume(
                length=length,
                resolution=resolution,
                sdf_trunc=sdf_trunc,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
                origin=origin.tolist(),
            )
            depth_trunc = float(length * 2.5)

        for i in range(N):
            d_clean = np.where(valid_mask[i], depth_src[i] * s_a, 0.0).astype(np.float32)
            rgb = np.ascontiguousarray(pred.processed_images[i], dtype=np.uint8)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(rgb),
                o3d.geometry.Image(np.ascontiguousarray(d_clean)),
                depth_scale=1.0,
                depth_trunc=depth_trunc,
                convert_rgb_to_intensity=False,
            )
            K = pred.intrinsics[i]
            intr = o3d.camera.PinholeCameraIntrinsic(W, H, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
            c2w_i = np.linalg.inv(sm._as_homogeneous44(pred.extrinsics[i]))
            c2w_rigid = np.eye(4, dtype=np.float64)
            c2w_rigid[:3, :3] = R_a @ c2w_i[:3, :3]
            c2w_rigid[:3, 3] = (A_final @ c2w_i)[:3, 3]
            ext_tsdf = np.linalg.inv(c2w_rigid)
            vol.integrate(rgbd, intr, ext_tsdf)

        mesh = vol.extract_triangle_mesh()
    if len(mesh.triangles) > 0 and min_cluster_tris > 0:
        tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
        tri_clusters = np.asarray(tri_clusters)
        cluster_n_tris = np.asarray(cluster_n_tris)
        remove_mask = cluster_n_tris[tri_clusters] < min_cluster_tris
        if np.any(remove_mask) and np.sum(~remove_mask) > 0:
            mesh.remove_triangles_by_mask(remove_mask)
            mesh.remove_unreferenced_vertices()
    if taubin_iters > 0 and len(mesh.triangles) > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=taubin_iters)
    mesh.compute_vertex_normals()

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.uint32)
    vcols = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
    tsdf_ms = round((time.monotonic() - t0) * 1000.0, 1)
    return verts, faces, vcols, {
        "num_verts": int(len(verts)),
        "num_faces": int(len(faces)),
        "engine": engine,
        "voxel_len": round(float(vlen), 5),
        "tsdf_ms": tsdf_ms,
    }


def run_config(pred, cfg: dict[str, Any]):
    t0 = time.monotonic()
    N, H, W = pred.depth.shape
    conf_pct = cfg.get("conf_percentile", 40.0)
    fp_thresh = cfg.get("fp_thresh", 0.045)
    mv_tol = cfg.get("mv_tol", 0.055)
    clean_filter = cfg.get("clean_filter", True)
    level = cfg.get("level", False)
    bilat_d = cfg.get("bilat_d", 0)
    engine = cfg.get("engine", "uniform")
    res = cfg.get("resolution", 208)
    voxel_len_m = cfg.get("voxel_len_m", 0.010)
    sdf_trunc_mult = cfg.get("sdf_trunc_mult", 3.5)
    taubin_iters = cfg.get("taubin_iters", 0)
    voxel_div = cfg.get("voxel_div", 360.0)
    max_points = cfg.get("max_points", 300_000)
    min_cluster_tris = cfg.get("min_cluster_tris", 100)

    if pred.conf is not None:
        conf_thr = float(np.percentile(pred.conf, conf_pct))
        base_mask = (pred.conf >= conf_thr) & np.isfinite(pred.depth) & (pred.depth > 0)
    else:
        base_mask = np.isfinite(pred.depth) & (pred.depth > 0)

    if clean_filter:
        fp_mask = sm.compute_flying_pixel_mask(pred.depth, rel_grad_thresh=fp_thresh)
        after_fp = base_mask & fp_mask
        mv_mask = sm.compute_multiview_consistency_mask(pred.depth, pred.intrinsics, pred.extrinsics, after_fp, rel_tol=mv_tol)
        clean_mask = after_fp & mv_mask
    else:
        clean_mask = base_mask

    depth_use = _bilateral_filter_depth(pred.depth, clean_mask, d=bilat_d, sigma_color=cfg.get("bilat_sc", 0.04), sigma_space=cfg.get("bilat_ss", 3.0)) if bilat_d > 0 else pred.depth

    if level:
        A_cur, _ = compute_leveling_transform(pred, clean_mask)
        pts, cols, weights = sm._backproject_with_mask(depth_use, pred.intrinsics, pred.extrinsics, pred.processed_images, clean_mask, A_cur, conf=pred.conf)
    else:
        M = np.eye(4, dtype=np.float64)
        M[1, 1] = -1.0
        M[2, 2] = -1.0
        A_no_center = M @ sm._as_homogeneous44(pred.extrinsics[0])
        pts, cols, weights = sm._backproject_with_mask(depth_use, pred.intrinsics, pred.extrinsics, pred.processed_images, clean_mask, A_no_center, conf=pred.conf)
        center = np.median(pts, axis=0).astype(np.float64) if len(pts) > 0 else np.zeros(3)
        pts = pts - center.astype(np.float32)
        T_center = np.eye(4, dtype=np.float64)
        T_center[:3, 3] = -center
        A_cur = T_center @ A_no_center

    if len(pts) > 10:
        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        scene_scale = float(np.linalg.norm(hi - lo))
    else:
        scene_scale = 1.0

    voxel_size = max(0.002, scene_scale / voxel_div)
    pts, cols, weights, dedup_stats = sm.voxel_deduplicate_points(pts, cols, weights, voxel_size=voxel_size, max_points=max_points)

    apices = np.stack(
        [(A_cur @ np.linalg.inv(sm._as_homogeneous44(pred.extrinsics[i])))[:3, 3] for i in range(N)],
        axis=0,
    ).astype(np.float64)
    lpts, lcols = sm.build_frustum_lines(pred.intrinsics, pred.extrinsics, W, H, scene_scale * 0.04, A_cur, num_base_nodes=5)

    verts, faces, vcols, mesh_stats = build_tsdf_custom(
        pred, A_cur, clean_mask,
        engine=engine, resolution=res, voxel_len_m=voxel_len_m,
        vbg_div=cfg.get("vbg_div", 480.0),
        sdf_trunc_mult=sdf_trunc_mult, taubin_iters=taubin_iters,
        depth_override=depth_use, min_cluster_tris=min_cluster_tris,
        scene_scale=scene_scale,
    )
    post_ms = round((time.monotonic() - t0) * 1000.0, 1)
    kept_pct = round(100.0 * float(clean_mask.sum()) / max(1, int(base_mask.sum())), 1)
    return {
        "pts": pts, "cols": cols, "lpts": lpts, "lcols": lcols,
        "verts": verts, "faces": faces, "vcols": vcols,
        "apices": apices, "A_cur": A_cur,
        "post_ms": post_ms, "tsdf_ms": mesh_stats["tsdf_ms"],
        "kept_pct": kept_pct, "dedup_stats": dedup_stats, "mesh_stats": mesh_stats,
    }


def _f1(d_pred_to_gt: np.ndarray, d_gt_to_pred: np.ndarray, thr: float) -> float:
    p = float(np.mean(d_pred_to_gt <= thr))
    r = float(np.mean(d_gt_to_pred <= thr))
    return (2.0 * p * r / (p + r) * 100.0) if (p + r) > 0 else 0.0


def _eval_cloud_pair(recon_pts: np.ndarray, gt_pts: np.ndarray, gt_tree: cKDTree):
    if len(recon_pts) < 50:
        return {"acc": 99.0, "p95": 99.0, "comp": 99.0, "chamfer": 99.0, "f1_1": 0.0, "f1_2": 0.0, "f1_5": 0.0}
    d_p2g, _ = gt_tree.query(recon_pts, workers=-1)
    r_tree = cKDTree(recon_pts)
    d_g2p, _ = r_tree.query(gt_pts, workers=-1)
    return {
        "acc": float(np.mean(d_p2g) * 100.0),
        "p95": float(np.percentile(d_p2g, 95) * 100.0),
        "comp": float(np.mean(d_g2p) * 100.0),
        "chamfer": float((np.mean(d_p2g) + np.mean(d_g2p)) * 50.0),
        "f1_1": _f1(d_p2g, d_g2p, 0.01),
        "f1_2": _f1(d_p2g, d_g2p, 0.02),
        "f1_5": _f1(d_p2g, d_g2p, 0.05),
    }


def evaluate_output(name: str, out: dict[str, Any], pred, gt: dict[str, Any], export_glb: bool = False) -> dict[str, Any]:
    verts, faces, vcols = out["verts"], out["faces"], out["vcols"]
    pts = out["pts"]

    # Tilt measured in RAW viewer frame (before GT Sim(3) alignment!)
    floor_tilt_deg = _measure_floor_tilt_deg(verts if len(verts) > 200 else pts)

    # Umeyama Sim(3) align 5 base cameras to GT glTF Y-up cameras
    s, R, t, T = umeyama_sim3(out["apices"][:5], gt["gt_cam_pos"])
    aligned_apices = (s * (R @ out["apices"][:5].T)).T + t
    ate_cm = float(np.sqrt(np.mean(np.sum((aligned_apices - gt["gt_cam_pos"]) ** 2, axis=1))) * 100.0)

    # Camera forward rotation error
    rot_errs = []
    for i in range(5):
        c2w_i = np.linalg.inv(sm._as_homogeneous44(pred.extrinsics[i]))
        fwd_cur = (out["A_cur"][:3, :3] @ c2w_i[:3, 2])
        fwd_aln = R @ fwd_cur
        fwd_aln /= max(np.linalg.norm(fwd_aln), 1e-12)
        g_fwd = gt["gt_cam_fwd"][i]
        g_fwd /= max(np.linalg.norm(g_fwd), 1e-12)
        rot_errs.append(np.degrees(np.arccos(np.clip(np.dot(fwd_aln, g_fwd), -1.0, 1.0))))
    rot_err_deg = float(np.mean(rot_errs))

    # Mesh surface samples + normals in GT frame
    if len(verts) < 10 or len(faces) < 10:
        return {
            "name": name,
            "tilt_deg": round(floor_tilt_deg, 2),
            "ate_cm": round(ate_cm, 2),
            "rot_deg": round(rot_err_deg, 2),
            "floor_flat_mm": float("nan"),
            "floor_y_cm": float("nan"),
            "mesh_full": {"acc": 99.0, "p95": 99.0, "comp": 99.0, "chamfer": 99.0, "f1_1": 0.0, "f1_2": 0.0, "f1_5": 0.0},
            "mesh_obj": {"acc": 99.0, "p95": 99.0, "comp": 99.0, "chamfer": 99.0, "f1_1": 0.0, "f1_2": 0.0, "f1_5": 0.0},
            "obj_nrm_deg": float("nan"),
            "pts_full": {"acc": 99.0, "p95": 99.0, "comp": 99.0, "chamfer": 99.0, "f1_1": 0.0, "f1_2": 0.0, "f1_5": 0.0},
            "pts_obj": {"acc": 99.0, "p95": 99.0, "comp": 99.0, "chamfer": 99.0, "f1_1": 0.0, "f1_2": 0.0, "f1_5": 0.0},
            "num_pts": int(len(pts)),
            "num_faces": int(len(faces)),
            "kept_pct": out["kept_pct"],
            "post_ms": out["post_ms"],
            "tsdf_ms": out["tsdf_ms"],
        }

    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    np.random.seed(42)
    m_pts_raw, m_fidx = trimesh.sample.sample_surface(tm, min(200_000, max(50_000, len(faces) * 2)))
    m_nrm_raw = tm.face_normals[m_fidx]
    m_pts = (s * (R @ m_pts_raw.T)).T + t
    m_nrm = (R @ m_nrm_raw.T).T
    m_nrm /= np.maximum(np.linalg.norm(m_nrm, axis=1, keepdims=True), 1e-12)

    p_pts = (s * (R @ pts.astype(np.float64).T)).T + t

    # Crop full scene to floor disk r_xz <= 3.05 m (matching plane edges roughly)
    m_rad = np.hypot(m_pts[:, 0], m_pts[:, 2])
    m_full = m_pts[(m_rad <= 3.05) & (np.abs(m_pts[:, 1]) <= 1.5)]
    p_rad = np.hypot(p_pts[:, 0], p_pts[:, 2])
    p_full = p_pts[(p_rad <= 3.05) & (np.abs(p_pts[:, 1]) <= 1.5)]

    mesh_full = _eval_cloud_pair(m_full, gt["full_pts"], gt["full_tree"])
    pts_full = _eval_cloud_pair(p_full, gt["full_pts"], gt["full_tree"])

    # Objects only: Y > 0.03m, [-1.2, 1.2] XZ ROI
    m_obj_mask = (m_pts[:, 1] > 0.03) & (np.abs(m_pts[:, 0]) <= 1.2) & (np.abs(m_pts[:, 2]) <= 1.2)
    m_obj = m_pts[m_obj_mask]
    m_obj_nrm = m_nrm[m_obj_mask]
    p_obj = p_pts[(p_pts[:, 1] > 0.03) & (np.abs(p_pts[:, 0]) <= 1.2) & (np.abs(p_pts[:, 2]) <= 1.2)]

    mesh_obj = _eval_cloud_pair(m_obj, gt["obj_pts"], gt["obj_tree"])
    pts_obj = _eval_cloud_pair(p_obj, gt["obj_pts"], gt["obj_tree"])

    if len(m_obj) > 50:
        _, nn_idx = gt["obj_tree"].query(m_obj, workers=-1)
        dots = np.abs(np.sum(m_obj_nrm * gt["obj_nrm"][nn_idx], axis=1))
        obj_normal_err_deg = float(np.mean(np.degrees(np.arccos(np.clip(dots, 0.0, 1.0)))))
    else:
        obj_normal_err_deg = float("nan")

    # Floor flatness RMSE (mm) & mean Y offset (cm) on aligned mesh vertices near Y=0
    fl_mask = (np.abs(m_pts[:, 1]) < 0.08) & (m_rad <= 2.8)
    fl_pts = m_pts[fl_mask]
    if len(fl_pts) > 200:
        step = max(1, len(fl_pts) // 25_000)
        fpcd = o3d.geometry.PointCloud()
        fpcd.points = o3d.utility.Vector3dVector(fl_pts[::step])
        plane, inliers = fpcd.segment_plane(distance_threshold=0.03, ransac_n=3, num_iterations=400)
        n = np.array(plane[:3])
        nl = np.linalg.norm(n)
        d = np.abs(fl_pts[::step][inliers] @ n + plane[3]) / max(nl, 1e-12)
        floor_flat_mm = float(np.sqrt(np.mean(d ** 2)) * 1000.0)
        floor_y_cm = float(np.median(fl_pts[::step][inliers, 1]) * 100.0)
    else:
        floor_flat_mm = float("nan")
        floor_y_cm = float("nan")

    if export_glb:
        os.makedirs(MESH_DIR, exist_ok=True)
        glb_path = os.path.join(MESH_DIR, f"{name}.glb")
        sm.export_mesh_to_glb(verts, faces, vcols, out["lpts"], out["lcols"], glb_path)

    return {
        "name": name,
        "tilt_deg": round(floor_tilt_deg, 2),
        "ate_cm": round(ate_cm, 2),
        "rot_deg": round(rot_err_deg, 2),
        "floor_flat_mm": round(floor_flat_mm, 2),
        "floor_y_cm": round(floor_y_cm, 2),
        "mesh_full": {k: round(v, 2) for k, v in mesh_full.items()},
        "mesh_obj": {k: round(v, 2) for k, v in mesh_obj.items()},
        "obj_nrm_deg": round(obj_normal_err_deg, 2),
        "pts_full": {k: round(v, 2) for k, v in pts_full.items()},
        "pts_obj": {k: round(v, 2) for k, v in pts_obj.items()},
        "num_pts": int(len(pts)),
        "num_faces": int(len(faces)),
        "kept_pct": out["kept_pct"],
        "post_ms": out["post_ms"],
        "tsdf_ms": out["tsdf_ms"],
    }


def print_row(r: dict[str, Any]):
    mf, mo, po = r["mesh_full"], r["mesh_obj"], r["pts_obj"]
    print(
        f"{r['name']:22s} | tilt={r['tilt_deg']:5.2f}° | ate={r['ate_cm']:4.2f} | "
        f"fl={r['floor_flat_mm']:4.1f}mm y={r.get('floor_y_cm', 0):+5.2f}cm | "
        f"M.acc/cmp={mf['acc']:4.1f}/{mf['comp']:4.1f} F1@2/5={mf['f1_2']:4.1f}/{mf['f1_5']:4.1f} | "
        f"O.acc/cmp={mo['acc']:4.2f}/{mo['comp']:4.2f} OF1@1/2={mo['f1_1']:4.1f}/{mo['f1_2']:4.1f} nrm={r['obj_nrm_deg']:4.1f}° | "
        f"P.OF1@2={po['f1_2']:4.1f} | faces={r['num_faces']:6d} | "
        f"tsdf={r['tsdf_ms']:4.0f} post={r['post_ms']:4.0f}ms",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, choices=[1, 2], default=1)
    ap.add_argument("--export-all", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    out_json = args.out_json or os.path.join(SCRATCH_DIR, f"round{args.round}_results.json")
    gt = load_gt_data()
    model_ref = {"model": None}

    if args.round == 2:
        p5_iso = load_or_run_prediction(model_ref, "5kf_504_iso", "5kf", 504, True, isotropic=True)
        p9_iso = load_or_run_prediction(model_ref, "9kf_504_iso", "9kf", 504, True, isotropic=True)
        p9_noray = load_or_run_prediction(model_ref, "9kf_504_iso_noray", "9kf", 504, False, isotropic=True)
        p9_2p = load_or_run_prediction(
            model_ref, "9kf_504_iso_2passK", "9kf", 504, True, isotropic=True, pass1_pred=p9_iso, use_calib_K=True
        )
        p9_672_iso = load_or_run_prediction(model_ref, "9kf_672_iso", "9kf", 672, True, isotropic=True)
        p9_672_2p = load_or_run_prediction(
            model_ref, "9kf_672_iso_2passK", "9kf", 672, True, isotropic=True, pass1_pred=p9_672_iso, use_calib_K=True
        )

        experiments = [
            ("r2_5kf_504_iso_u208", p5_iso, {"level": True, "engine": "uniform", "resolution": 208}, True),
            ("r2_9kf_504_iso_u208", p9_iso, {"level": True, "engine": "uniform", "resolution": 208}, False),
            ("r2_9kf_504_iso_noray", p9_noray, {"level": True, "engine": "uniform", "resolution": 208}, False),
            ("r2_9kf_504_iso_2passK", p9_2p, {"level": True, "engine": "uniform", "resolution": 208}, False),
            ("r2_9kf_504_vbg360", p9_iso, {"level": True, "engine": "vbg", "vbg_div": 360.0, "sdf_trunc_mult": 4.0}, False),
            ("r2_9kf_504_vbg480", p9_iso, {"level": True, "engine": "vbg", "vbg_div": 480.0, "sdf_trunc_mult": 4.0}, False),
            ("r2_9kf_504_vbg600", p9_iso, {"level": True, "engine": "vbg", "vbg_div": 600.0, "sdf_trunc_mult": 4.0}, False),
            ("r2_9kf_504_vbg480_t4", p9_iso, {"level": True, "engine": "vbg", "vbg_div": 480.0, "sdf_trunc_mult": 4.0, "taubin_iters": 4}, False),
            ("r2_9kf_504_vbg480_t6_m8", p9_iso, {"level": True, "engine": "vbg", "vbg_div": 480.0, "sdf_trunc_mult": 4.0, "taubin_iters": 6, "mv_tol": 0.080}, False),
            ("r2_9kf_504_vbg480_b5_t4", p9_iso, {"level": True, "engine": "vbg", "vbg_div": 480.0, "sdf_trunc_mult": 4.0, "bilat_d": 5, "taubin_iters": 4}, False),
            ("r2_9kf_504_2p_vbg480_t4", p9_2p, {"level": True, "engine": "vbg", "vbg_div": 480.0, "sdf_trunc_mult": 4.0, "taubin_iters": 4}, False),
            ("r2_9kf_672_iso_vbg480_t4", p9_672_iso, {"level": True, "engine": "vbg", "vbg_div": 480.0, "sdf_trunc_mult": 4.0, "taubin_iters": 4}, False),
            ("r2_9kf_672_2p_vbg480_t4", p9_672_2p, {"level": True, "engine": "vbg", "vbg_div": 480.0, "sdf_trunc_mult": 4.0, "taubin_iters": 4}, False),
            ("r2_9kf_672_iso_vbg600_t4", p9_672_iso, {"level": True, "engine": "vbg", "vbg_div": 600.0, "sdf_trunc_mult": 4.0, "taubin_iters": 4}, False),
        ]
        results = []
        outputs_cache = {}
        for name, pred, cfg, exp_glb in experiments:
            try:
                out = run_config(pred, cfg)
                res = evaluate_output(name, out, pred, gt, export_glb=(exp_glb or args.export_all))
            except Exception as exc:
                print(f"[ERROR] {name}: {exc}", flush=True)
                continue
            print_row(res)
            results.append(res)
            outputs_cache[name] = (out, cfg, pred)

        r504 = [r for r in results if "_504_" in r["name"] and "9kf" in r["name"] and r["num_faces"] > 0]
        r672 = [r for r in results if "_672_" in r["name"] and r["num_faces"] > 0]
        best_504 = max(r504, key=lambda r: (r["mesh_obj"]["f1_2"], r["mesh_obj"]["f1_1"])) if r504 else None
        best_672 = max(r672, key=lambda r: (r["mesh_obj"]["f1_2"], r["mesh_obj"]["f1_1"])) if r672 else None
        os.makedirs(MESH_DIR, exist_ok=True)
        for label, best in [("round2_best_9kf_504", best_504), ("round2_best_9kf_672", best_672)]:
            if best is None:
                continue
            print(f"\nBEST {label}: {best['name']} (O.F1@2={best['mesh_obj']['f1_2']}%, O.F1@1={best['mesh_obj']['f1_1']}%, M.F1@5={best['mesh_full']['f1_5']}%, y={best['floor_y_cm']}cm, tilt={best['tilt_deg']}°)")
            out, _, _ = outputs_cache[best["name"]]
            glb_path = os.path.join(MESH_DIR, f"{label}.glb")
            sm.export_mesh_to_glb(out["verts"], out["faces"], out["vcols"], out["lpts"], out["lcols"], glb_path)
            print(f"Exported {glb_path}")
        if "r2_5kf_504_iso_u208" in outputs_cache:
            out, _, _ = outputs_cache["r2_5kf_504_iso_u208"]
            glb_path = os.path.join(MESH_DIR, "r2_5kf_504_iso.glb")
            sm.export_mesh_to_glb(out["verts"], out["faces"], out["vcols"], out["lpts"], out["lcols"], glb_path)
            print(f"Exported {glb_path}")
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved results to {out_json}")
        return

    pred_5_504 = load_or_run_prediction(model_ref, "5kf_504", "5kf", 504, True)
    pred_9_504 = load_or_run_prediction(model_ref, "9kf_504", "9kf", 504, True)
    pred_9_672 = load_or_run_prediction(model_ref, "9kf_672", "9kf", 672, True)

    experiments = [
        # Baselines (exact current scene_modes.py behavior)
        ("baseline_5kf_504", pred_5_504, {"level": False, "engine": "uniform", "resolution": 208}, True),
        ("baseline_9kf_504", pred_9_504, {"level": False, "engine": "uniform", "resolution": 208}, True),
        ("baseline_9kf_672", pred_9_672, {"level": False, "engine": "uniform", "resolution": 208}, False),
        # Exp 1: Auto-Leveling
        ("exp1_leveled_9kf_504", pred_9_504, {"level": True, "engine": "uniform", "resolution": 208}, True),
        # Exp 2: TSDF Engine & Resolution
        ("exp2_u288_9kf_504", pred_9_504, {"level": True, "engine": "uniform", "resolution": 288}, False),
        ("exp2_u320_9kf_504", pred_9_504, {"level": True, "engine": "uniform", "resolution": 320}, False),
        ("exp2_scal_v010_504", pred_9_504, {"level": True, "engine": "scalable", "voxel_len_m": 0.010, "sdf_trunc_mult": 4.0}, False),
        ("exp2_scal_v007_504", pred_9_504, {"level": True, "engine": "scalable", "voxel_len_m": 0.007, "sdf_trunc_mult": 4.0}, False),
        ("exp2_u320_taub3_504", pred_9_504, {"level": True, "engine": "uniform", "resolution": 320, "taubin_iters": 3}, False),
        # Exp 3: Depth & Filter Tuning (on leveled u288)
        ("exp3_conf15_504", pred_9_504, {"level": True, "engine": "uniform", "resolution": 288, "conf_percentile": 15.0}, False),
        ("exp3_conf25_504", pred_9_504, {"level": True, "engine": "uniform", "resolution": 288, "conf_percentile": 25.0}, False),
        ("exp3_bilat5_504", pred_9_504, {"level": True, "engine": "uniform", "resolution": 288, "bilat_d": 5}, False),
        ("exp3_fp030_504", pred_9_504, {"level": True, "engine": "uniform", "resolution": 288, "fp_thresh": 0.030}, False),
        ("exp3_mv080_504", pred_9_504, {"level": True, "engine": "uniform", "resolution": 288, "mv_tol": 0.080}, False),
        # 672px leveled comparison
        ("exp2_u320_9kf_672", pred_9_672, {"level": True, "engine": "uniform", "resolution": 320}, False),
        ("exp2_scal_v007_672", pred_9_672, {"level": True, "engine": "scalable", "voxel_len_m": 0.007, "sdf_trunc_mult": 4.0}, False),
    ]

    results = []
    outputs_cache = {}
    for name, pred, cfg, exp_glb in experiments:
        out = run_config(pred, cfg)
        res = evaluate_output(name, out, pred, gt, export_glb=(exp_glb or args.export_all))
        print_row(res)
        results.append(res)
        outputs_cache[name] = (out, cfg, pred)

    # Export best 504px and best 672px by Object F1@2cm (breaking ties by Obj F1@1cm)
    r504 = [r for r in results if r["name"].endswith("504") and not r["name"].startswith("baseline")]
    r672 = [r for r in results if r["name"].endswith("672") and not r["name"].startswith("baseline")]
    best_504 = max(r504, key=lambda r: (r["mesh_obj"]["f1_2"], r["mesh_obj"]["f1_1"]))
    best_672 = max(r672, key=lambda r: (r["mesh_obj"]["f1_2"], r["mesh_obj"]["f1_1"]))
    print(f"\nBEST 504: {best_504['name']} (O.F1@2={best_504['mesh_obj']['f1_2']}%, O.F1@1={best_504['mesh_obj']['f1_1']}%, tilt={best_504['tilt_deg']}°)")
    print(f"BEST 672: {best_672['name']} (O.F1@2={best_672['mesh_obj']['f1_2']}%, O.F1@1={best_672['mesh_obj']['f1_1']}%, tilt={best_672['tilt_deg']}°)")

    for label, best in [("round1_best_9kf_504", best_504), ("round1_best_9kf_672", best_672)]:
        out, _, _ = outputs_cache[best["name"]]
        os.makedirs(MESH_DIR, exist_ok=True)
        glb_path = os.path.join(MESH_DIR, f"{label}.glb")
        sm.export_mesh_to_glb(out["verts"], out["faces"], out["vcols"], out["lpts"], out["lcols"], glb_path)
        print(f"Exported {glb_path}")

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_json}")


if __name__ == "__main__":
    main()
