import io
import itertools
import os
import struct
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np
import open3d as o3d
import trimesh

NODE_COLORS_RGB = np.array([
    [56, 189, 248],   # Node 0
    [167, 139, 250],  # Node 1
    [52, 211, 153],   # Node 2
    [251, 191, 36],   # Node 3
    [251, 113, 133],  # Node 4
], dtype=np.uint8)

EXTRA_KF_COLOR_RGB = np.array([250, 204, 21], dtype=np.uint8)  # Gold for added keyframes

EMPTY_PTS = np.zeros((0, 3), dtype=np.float32)
EMPTY_FACES = np.zeros((0, 3), dtype=np.uint32)
EMPTY_COLS = np.zeros((0, 3), dtype=np.uint8)
EMPTY_NORMS = np.zeros((0, 3), dtype=np.float32)

_PIX_GRID_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_pix_grid(H: int, W: int) -> np.ndarray:
    key = (int(H), int(W))
    cached = _PIX_GRID_CACHE.get(key)
    if cached is None:
        us, vs = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        cached = np.stack([us, vs, np.ones_like(us)], axis=-1).reshape(-1, 3)
        _PIX_GRID_CACHE[key] = cached
    return cached


def make_distortion_map(w: int, h: int, K_out: np.ndarray, dist: np.ndarray, K_render: np.ndarray):
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts = np.stack([u, v], axis=-1).reshape(-1, 1, 2)
    undist = cv2.undistortPoints(pts, K_out, dist, P=K_render).reshape(h, w, 2)
    return undist[:, :, 0], undist[:, :, 1]


def pack_binary_cloud(
    seq: int,
    pts: np.ndarray,
    cols: np.ndarray,
    line_pts: Optional[np.ndarray] = None,
    line_cols: Optional[np.ndarray] = None,
) -> bytes:
    """Pack point cloud + line segments into a 4-byte-aligned binary buffer."""
    pts_f = np.ascontiguousarray(pts, dtype="<f4") if (pts is not None and len(pts) > 0) else EMPTY_PTS
    cols_u = np.ascontiguousarray(cols, dtype=np.uint8) if (cols is not None and len(cols) > 0) else EMPTY_COLS
    lp_f = np.ascontiguousarray(line_pts, dtype="<f4") if (line_pts is not None and len(line_pts) > 0) else EMPTY_PTS
    lc_u = np.ascontiguousarray(line_cols, dtype=np.uint8) if (line_cols is not None and len(line_cols) > 0) else EMPTY_COLS

    hdr = struct.pack("<IIII", int(seq) & 0xFFFFFFFF, int(len(pts_f)), int(len(lp_f)), 0)
    return hdr + pts_f.tobytes() + lp_f.tobytes() + cols_u.tobytes() + lc_u.tobytes()


def pack_binary_mesh(
    seq: int,
    verts: np.ndarray,
    faces: np.ndarray,
    vcols: np.ndarray,
    line_pts: Optional[np.ndarray] = None,
    line_cols: Optional[np.ndarray] = None,
    vnorms: Optional[np.ndarray] = None,
) -> bytes:
    """Pack vertex-colored triangle mesh + camera lines (+ optional int8 normals).

    Layout:
      header (16 B, <IIII): seq, num_verts, num_faces, num_line_verts
      verts:     float32[V * 3]
      faces:     uint32[F * 3]
      line_pts:  float32[L * 3]
      vcols:     uint8[V * 3]
      line_cols: uint8[L * 3]
      vnorms:    int8[V * 3] (optional; quantized round(n * 127))
    """
    vf = np.ascontiguousarray(verts, dtype="<f4") if (verts is not None and len(verts) > 0) else EMPTY_PTS
    fu = np.ascontiguousarray(faces, dtype="<u4") if (faces is not None and len(faces) > 0) else EMPTY_FACES
    vc = np.ascontiguousarray(vcols, dtype=np.uint8) if (vcols is not None and len(vcols) > 0) else EMPTY_COLS
    lp = np.ascontiguousarray(line_pts, dtype="<f4") if (line_pts is not None and len(line_pts) > 0) else EMPTY_PTS
    lc = np.ascontiguousarray(line_cols, dtype=np.uint8) if (line_cols is not None and len(line_cols) > 0) else EMPTY_COLS

    hdr = struct.pack("<IIII", int(seq) & 0xFFFFFFFF, int(len(vf)), int(len(fu)), int(len(lp)))
    parts = [hdr, vf.tobytes(), fu.tobytes(), lp.tobytes(), vc.tobytes(), lc.tobytes()]
    if vnorms is not None and len(vnorms) == len(vf) and len(vf) > 0:
        vn_i8 = np.ascontiguousarray(np.clip(np.round(np.asarray(vnorms, dtype=np.float32) * 127.0), -127, 127), dtype=np.int8)
        parts.append(vn_i8.tobytes())
    return b"".join(parts)


def _add_grouped_line_paths(sc: trimesh.Scene, line_pts: Optional[np.ndarray], line_cols: Optional[np.ndarray]):
    if line_pts is None or len(line_pts) < 2:
        return
    segs = line_pts.reshape(-1, 2, 3)
    if line_cols is not None and len(line_cols) >= len(line_pts):
        ec = line_cols[0::2]
        start = 0
        while start < len(segs):
            end = start + 1
            while end < len(segs) and np.array_equal(ec[end], ec[start]):
                end += 1
            path = trimesh.load_path(segs[start:end])
            rgba = np.array([int(ec[start, 0]), int(ec[start, 1]), int(ec[start, 2]), 255], dtype=np.uint8)
            path.colors = np.tile(rgba, (len(path.entities), 1))
            sc.add_geometry(path)
            start = end
    else:
        sc.add_geometry(trimesh.load_path(segs))


def export_cloud_to_glb_bytes(
    pts: np.ndarray,
    cols: np.ndarray,
    line_pts: Optional[np.ndarray],
    line_cols: Optional[np.ndarray],
) -> bytes:
    sc = trimesh.Scene()
    if pts is not None and len(pts) > 0:
        sc.add_geometry(trimesh.points.PointCloud(vertices=pts, colors=cols))
    _add_grouped_line_paths(sc, line_pts, line_cols)
    return sc.export(file_type="glb")


def export_cloud_to_glb(
    pts: np.ndarray,
    cols: np.ndarray,
    line_pts: Optional[np.ndarray],
    line_cols: Optional[np.ndarray],
    out_path: str,
) -> str:
    data = export_cloud_to_glb_bytes(pts, cols, line_pts, line_cols)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, out_path)
    return out_path


def export_mesh_to_glb_bytes(
    verts: np.ndarray,
    faces: np.ndarray,
    vcols: np.ndarray,
    line_pts: Optional[np.ndarray],
    line_cols: Optional[np.ndarray],
) -> bytes:
    sc = trimesh.Scene()
    if verts is not None and faces is not None and len(verts) > 0 and len(faces) > 0:
        rgba = np.concatenate([vcols, np.full((len(vcols), 1), 255, dtype=np.uint8)], axis=1)
        tm = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=rgba, process=False)
        sc.add_geometry(tm)
    _add_grouped_line_paths(sc, line_pts, line_cols)
    return sc.export(file_type="glb")


def export_mesh_to_glb(
    verts: np.ndarray,
    faces: np.ndarray,
    vcols: np.ndarray,
    line_pts: Optional[np.ndarray],
    line_cols: Optional[np.ndarray],
    out_path: str,
) -> str:
    data = export_mesh_to_glb_bytes(verts, faces, vcols, line_pts, line_cols)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, out_path)
    return out_path


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute (scale, R, t) such that dst ~= scale * (R @ src.T).T + t."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    S_c = src - mu_s
    D_c = dst - mu_d
    sigma = (D_c.T @ S_c) / n
    U, D, Vt = np.linalg.svd(sigma)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float(np.mean(np.sum(S_c ** 2, axis=1)))
    scale = float(np.sum(D * np.diag(S)) / var_s) if var_s > 1e-12 else 1.0
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


_umeyama_sim3 = umeyama_sim3


def _as_homogeneous44(ext: np.ndarray) -> np.ndarray:
    ext = np.asarray(ext, dtype=np.float64)
    if ext.shape == (4, 4):
        return ext
    H = np.eye(4, dtype=np.float64)
    H[:3, :4] = ext[:3, :4]
    return H


def _apply_T(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return EMPTY_PTS
    return (pts @ T[:3, :3].T + T[:3, 3]).astype(np.float32)


def compute_flying_pixel_mask(depth: np.ndarray, rel_grad_thresh: float = 0.045) -> np.ndarray:
    """Reject steep depth discontinuities (flying edge pixels) and erode silhouettes by 1 px."""
    N, H, W = depth.shape
    out = np.zeros((N, H, W), dtype=bool)
    kernel = np.ones((3, 3), dtype=np.uint8)
    for i in range(N):
        d = depth[i]
        valid = np.isfinite(d) & (d > 1e-4)
        denom = np.maximum(d, 1e-4)
        edge = np.zeros((H, W), dtype=bool)
        edge[:, :-1] |= (np.abs(d[:, :-1] - d[:, 1:]) / denom[:, :-1]) > rel_grad_thresh
        edge[:, 1:] |= (np.abs(d[:, 1:] - d[:, :-1]) / denom[:, 1:]) > rel_grad_thresh
        edge[:-1, :] |= (np.abs(d[:-1, :] - d[1:, :]) / denom[:-1, :]) > rel_grad_thresh
        edge[1:, :] |= (np.abs(d[1:, :] - d[:-1, :]) / denom[1:, :]) > rel_grad_thresh
        keep = (valid & (~edge)).astype(np.uint8)
        out[i] = cv2.erode(keep, kernel, iterations=1).astype(bool)
    return out


def compute_grazing_mask(
    depth: np.ndarray,
    K: np.ndarray,
    min_abs_cos: float = 0.20,
) -> np.ndarray:
    """Reject oblique/grazing pixels where surface normal is nearly perpendicular to view ray."""
    N, H, W = depth.shape
    out = np.ones((N, H, W), dtype=bool)
    us, vs = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    for i in range(N):
        d = np.asarray(depth[i], dtype=np.float32)
        Ki = np.asarray(K[i], dtype=np.float32)
        fx = max(float(Ki[0, 0]), 1e-4)
        fy = max(float(Ki[1, 1]), 1e-4)
        cx, cy = float(Ki[0, 2]), float(Ki[1, 2])
        x = (us - cx) * d / fx
        y = (vs - cy) * d / fy
        z = d
        pts = np.stack([x, y, z], axis=-1)

        dx = np.zeros_like(pts)
        dy = np.zeros_like(pts)
        dx[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
        dy[1:-1, :] = pts[2:, :] - pts[:-2, :]
        nrm = np.cross(dx, dy)
        nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
        vlen = np.linalg.norm(pts, axis=-1, keepdims=True)
        valid = np.isfinite(d) & (d > 1e-4) & (nlen[..., 0] > 1e-9) & (vlen[..., 0] > 1e-6)
        cos_ang = np.abs(np.sum((nrm / np.maximum(nlen, 1e-9)) * (pts / np.maximum(vlen, 1e-6)), axis=-1))
        out[i] = (~valid) | (cos_ang >= min_abs_cos)
    return out


def _bilateral_filter_depth(
    depth: np.ndarray,
    valid_mask: np.ndarray,
    d: int = 5,
    sigma_color: float = 0.035,
    sigma_space: float = 2.5,
) -> np.ndarray:
    """Fast edge-preserving bilateral smoothing over valid depth pixels."""
    N = depth.shape[0]
    out = np.array(depth, dtype=np.float32, copy=True)
    for i in range(N):
        dep = out[i]
        m = valid_mask[i] & np.isfinite(dep) & (dep > 0)
        if int(m.sum()) < 16:
            continue
        med = float(np.median(dep[m]))
        dep_fill = np.where(m, dep, med).astype(np.float32)
        filt = cv2.bilateralFilter(dep_fill, d=d, sigmaColor=max(1e-3, sigma_color * med), sigmaSpace=sigma_space)
        out[i] = np.where(m, filt, dep)
    return out


def _multiview_consistency_cuda(
    depth: np.ndarray,
    K: np.ndarray,
    ext_w2c: np.ndarray,
    valid_mask: np.ndarray,
    rel_tol: float,
) -> np.ndarray:
    import torch

    N, H, W = depth.shape
    exts_np = np.stack([_as_homogeneous44(ext_w2c[i]) for i in range(N)], axis=0).astype(np.float32)
    c2ws_np = np.stack([np.linalg.inv(exts_np[i]) for i in range(N)], axis=0).astype(np.float32)
    Ks_np = np.asarray(K, dtype=np.float32)
    K_invs_np = np.stack([np.linalg.inv(Ks_np[i]) for i in range(N)], axis=0).astype(np.float32)

    device = torch.device("cuda")
    with torch.no_grad():
        dep_t = torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32)).to(device)
        vm_t = torch.from_numpy(np.ascontiguousarray(valid_mask, dtype=bool)).to(device)
        exts_t = torch.from_numpy(exts_np).to(device)
        c2ws_t = torch.from_numpy(c2ws_np).to(device)
        Ks_t = torch.from_numpy(Ks_np).to(device)
        Kinvs_t = torch.from_numpy(K_invs_np).to(device)
        pix_t = torch.from_numpy(_get_pix_grid(H, W)).to(device)  # (HW, 3)

        dep_flat = dep_t.view(N, -1)
        out_t = torch.zeros((N, H * W), dtype=torch.bool, device=device)

        for i in range(N):
            vidx = torch.nonzero(vm_t[i].view(-1), as_tuple=False).squeeze(-1)
            if vidx.numel() == 0:
                continue
            d_sel = dep_flat[i, vidx]
            Xc = (pix_t[vidx] @ Kinvs_t[i].T) * d_sel.unsqueeze(1)
            Xw = Xc @ c2ws_t[i, :3, :3].T + c2ws_t[i, :3, 3]

            observed = torch.zeros(vidx.numel(), dtype=torch.int16, device=device)
            agree = torch.zeros(vidx.numel(), dtype=torch.int16, device=device)
            for j in range(N):
                if j == i:
                    continue
                Xj = Xw @ exts_t[j, :3, :3].T + exts_t[j, :3, 3]
                zj = Xj[:, 2]
                in_front = zj > 1e-4
                uv_x = (Xj[:, 0] * Ks_t[j, 0, 0] + Xj[:, 1] * Ks_t[j, 0, 1] + zj * Ks_t[j, 0, 2]) / torch.clamp(zj, min=1e-4)
                uv_y = (Xj[:, 0] * Ks_t[j, 1, 0] + Xj[:, 1] * Ks_t[j, 1, 1] + zj * Ks_t[j, 1, 2]) / torch.clamp(zj, min=1e-4)
                u = torch.round(uv_x).to(torch.long)
                v = torch.round(uv_y).to(torch.long)
                inside = in_front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
                u_c = torch.clamp(u, 0, W - 1)
                v_c = torch.clamp(v, 0, H - 1)
                dj = dep_t[j, v_c, u_c]
                valid_obs = inside & torch.isfinite(dj) & (dj > 1e-4)
                observed += valid_obs.to(torch.int16)
                ok = valid_obs & (torch.abs(dj - zj) <= rel_tol * zj)
                agree += ok.to(torch.int16)

            if N >= 8:
                req = torch.where(observed >= 4, torch.tensor(2, dtype=torch.int16, device=device), torch.tensor(1, dtype=torch.int16, device=device))
            else:
                req = 1
            keep = agree >= req
            out_t[i, vidx[keep]] = True

        return out_t.view(N, H, W).cpu().numpy()


def _multiview_consistency_cpu(
    depth: np.ndarray,
    K: np.ndarray,
    ext_w2c: np.ndarray,
    valid_mask: np.ndarray,
    rel_tol: float,
) -> np.ndarray:
    N, H, W = depth.shape
    pix = _get_pix_grid(H, W)
    exts = [_as_homogeneous44(ext_w2c[i]).astype(np.float32) for i in range(N)]
    c2ws = [np.linalg.inv(e).astype(np.float32) for e in exts]
    Ks = [np.asarray(K[i], dtype=np.float32) for i in range(N)]
    K_invs = [np.linalg.inv(k).astype(np.float32) for k in Ks]

    out = np.zeros((N, H, W), dtype=bool)
    for i in range(N):
        vidx = np.flatnonzero(valid_mask[i].reshape(-1))
        if vidx.size == 0:
            continue
        d_sel = depth[i].reshape(-1)[vidx].astype(np.float32)
        Xc = (pix[vidx] @ K_invs[i].T) * d_sel[:, None]
        Xw = Xc @ c2ws[i][:3, :3].T + c2ws[i][:3, 3]

        observed = np.zeros(vidx.size, dtype=np.int16)
        agree = np.zeros(vidx.size, dtype=np.int16)
        for j in range(N):
            if j == i:
                continue
            Xj = Xw @ exts[j][:3, :3].T + exts[j][:3, 3]
            zj = Xj[:, 2]
            in_front = zj > 1e-4
            if not np.any(in_front):
                continue
            uv = Xj[in_front] @ Ks[j].T
            u = np.round(uv[:, 0] / zj[in_front]).astype(np.int32)
            v = np.round(uv[:, 1] / zj[in_front]).astype(np.int32)
            inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if not np.any(inside):
                continue
            idx_local = np.flatnonzero(in_front)[inside]
            dj = depth[j, v[inside], u[inside]].astype(np.float32)
            zp = zj[in_front][inside]
            valid_obs = np.isfinite(dj) & (dj > 1e-4)
            observed[idx_local[valid_obs]] += 1
            ok = valid_obs & (np.abs(dj - zp) <= rel_tol * zp)
            agree[idx_local[ok]] += 1

        req = np.where((N >= 8) & (observed >= 4), 2, 1)
        keep_flat = np.zeros(H * W, dtype=bool)
        keep_flat[vidx[agree >= req]] = True
        out[i] = keep_flat.reshape(H, W)
    return out


def compute_multiview_consistency_mask(
    depth: np.ndarray,
    K: np.ndarray,
    ext_w2c: np.ndarray,
    valid_mask: np.ndarray,
    rel_tol: float = 0.055,
    use_cuda: bool = True,
) -> np.ndarray:
    """Require each valid pixel's 3D point to agree with depth in neighboring views."""
    N = depth.shape[0]
    if N < 2:
        return valid_mask
    if use_cuda:
        try:
            import torch
            if torch.cuda.is_available():
                return _multiview_consistency_cuda(depth, K, ext_w2c, valid_mask, rel_tol)
        except Exception:
            pass
    return _multiview_consistency_cpu(depth, K, ext_w2c, valid_mask, rel_tol)


def _backproject_with_mask(
    depth: np.ndarray,
    K: np.ndarray,
    ext_w2c: np.ndarray,
    rgb_u8: np.ndarray,
    mask: np.ndarray,
    A_glb: np.ndarray,
    conf: Optional[np.ndarray] = None,
):
    N, H, W = depth.shape
    pix = _get_pix_grid(H, W)

    pts_all, col_all, w_all = [], [], []
    for i in range(N):
        valid = mask[i] & np.isfinite(depth[i]) & (depth[i] > 0)
        if not np.any(valid):
            continue
        vidx = np.flatnonzero(valid.reshape(-1))
        d_sel = depth[i].reshape(-1)[vidx].astype(np.float32)
        K_inv = np.linalg.inv(np.asarray(K[i], dtype=np.float64)).astype(np.float32)
        c2w = np.linalg.inv(_as_homogeneous44(ext_w2c[i]))
        M = (A_glb @ c2w).astype(np.float32)
        rays = (pix[vidx] @ K_inv.T) * d_sel[:, None]
        pts_all.append(rays @ M[:3, :3].T + M[:3, 3])
        col_all.append(rgb_u8[i].reshape(-1, 3)[vidx].astype(np.uint8))
        if conf is not None:
            cv = np.clip(conf[i].reshape(-1)[vidx].astype(np.float32), 0.1, 10.0)
            w_all.append(cv * cv)
        else:
            w_all.append(np.ones(vidx.size, dtype=np.float32))

    if not pts_all:
        return EMPTY_PTS, EMPTY_COLS, np.zeros((0,), dtype=np.float32)
    return (
        np.concatenate(pts_all, axis=0),
        np.concatenate(col_all, axis=0),
        np.concatenate(w_all, axis=0),
    )


def build_frustum_lines(
    K: np.ndarray,
    ext_w2c: np.ndarray,
    W: int,
    H: int,
    scale: float,
    A_glb: np.ndarray,
    num_base_nodes: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    N = K.shape[0]
    corners = np.array([[0, 0, 1.0], [W - 1, 0, 1.0], [W - 1, H - 1, 1.0], [0, H - 1, 1.0]], dtype=np.float64)
    all_pts, all_cols = [], []
    for i in range(N):
        K_inv = np.linalg.inv(np.asarray(K[i], dtype=np.float64))
        c2w = np.linalg.inv(_as_homogeneous44(ext_w2c[i]))
        M = A_glb @ c2w
        Cw = M[:3, 3]
        rays = (K_inv @ corners.T).T
        z = np.where(rays[:, 2:3] == 0, 1.0, rays[:, 2:3])
        plane_cam = (rays / z) * scale
        plane_w = plane_cam @ M[:3, :3].T + M[:3, 3]
        segs = np.array([
            Cw, plane_w[0], Cw, plane_w[1], Cw, plane_w[2], Cw, plane_w[3],
            plane_w[0], plane_w[1], plane_w[1], plane_w[2], plane_w[2], plane_w[3], plane_w[3], plane_w[0],
        ], dtype=np.float32)
        col = NODE_COLORS_RGB[i] if i < num_base_nodes else EXTRA_KF_COLOR_RGB
        all_pts.append(segs)
        all_cols.append(np.tile(col, (16, 1)))
    if not all_pts:
        return EMPTY_PTS, EMPTY_COLS
    return np.concatenate(all_pts, axis=0), np.concatenate(all_cols, axis=0)


def build_bbox_lines(bmin: np.ndarray, bmax: np.ndarray, color_rgb=(244, 63, 94)) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    c = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float32)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    pts = np.array([p for a, b in edges for p in (c[a], c[b])], dtype=np.float32)
    cols = np.tile(np.array(color_rgb, dtype=np.uint8), (len(pts), 1))
    return pts, cols


def voxel_deduplicate_points(
    pts: np.ndarray,
    cols: np.ndarray,
    weights: np.ndarray,
    voxel_size: float,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Collapse overlapping 3D points into confidence-weighted voxel centroids (float32)."""
    finite = np.isfinite(pts).all(axis=1)
    if not np.any(finite):
        return (
            EMPTY_PTS,
            EMPTY_COLS,
            np.empty((0,), dtype=np.float32),
            {"raw_points": 0, "dedup_points": 0, "mean_obs": 0.0},
        )
    pts_f = np.asarray(pts[finite], dtype=np.float32)
    cols_f = np.asarray(cols[finite], dtype=np.float32)
    w_f = np.maximum(np.asarray(weights[finite], dtype=np.float32), 1e-6)
    n_raw = len(pts_f)

    off = 1 << 20
    ijk = np.floor(pts_f / np.float32(voxel_size)).astype(np.int64) + off
    ijk = np.clip(ijk, 0, (1 << 21) - 1)
    keys = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]

    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_voxels = len(counts)
    sum_w = np.bincount(inv, weights=w_f).astype(np.float32)
    inv_w = 1.0 / np.maximum(sum_w, 1e-6)
    dedup_pts = (
        np.column_stack([
            np.bincount(inv, weights=pts_f[:, 0] * w_f),
            np.bincount(inv, weights=pts_f[:, 1] * w_f),
            np.bincount(inv, weights=pts_f[:, 2] * w_f),
        ]).astype(np.float32) * inv_w[:, None]
    )
    dedup_cols = np.clip(
        np.column_stack([
            np.bincount(inv, weights=cols_f[:, 0] * w_f),
            np.bincount(inv, weights=cols_f[:, 1] * w_f),
            np.bincount(inv, weights=cols_f[:, 2] * w_f),
        ]).astype(np.float32) * inv_w[:, None],
        0,
        255,
    ).astype(np.uint8)
    dedup_w = sum_w

    if n_voxels > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(n_voxels, max_points, replace=False)
        dedup_pts = dedup_pts[idx]
        dedup_cols = dedup_cols[idx]
        dedup_w = dedup_w[idx]

    stats = {
        "raw_points": int(n_raw),
        "dedup_points": int(n_voxels),
        "mean_obs": round(float(counts.mean()), 2),
    }
    return dedup_pts, dedup_cols, dedup_w, stats


def _rotation_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -1.0 + 1e-9:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= max(np.linalg.norm(axis), 1e-12)
        return -np.eye(3) + 2.0 * np.outer(axis, axis)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3) + vx + (vx @ vx) / (1.0 + c)


def compute_leveling_transform(pred, valid_mask: np.ndarray, num_base_nodes: int = 5) -> np.ndarray:
    """Compute a rigid Y-up leveling transform placing the floor flat on Y=0 and cameras on +Z."""
    N = pred.depth.shape[0]
    c2ws = [np.linalg.inv(_as_homogeneous44(pred.extrinsics[i])) for i in range(N)]
    cam_ups = np.stack([-c[:3, 1] for c in c2ws], axis=0)
    up_vec = cam_ups.mean(axis=0)
    up_vec /= max(np.linalg.norm(up_vec), 1e-12)

    R_cam = _rotation_between_vectors(up_vec, np.array([0.0, 1.0, 0.0]))
    A_init = np.eye(4, dtype=np.float64)
    A_init[:3, :3] = R_cam

    # Back-project subsampled points ONCE and apply subsequent rotations in memory
    sub = np.zeros_like(valid_mask)
    sub[:, ::4, ::4] = valid_mask[:, ::4, ::4]
    pts_sub, _, _ = _backproject_with_mask(pred.depth, pred.intrinsics, pred.extrinsics, pred.processed_images, sub, A_init)
    pts_cur = pts_sub.astype(np.float64)

    plane_y0 = float(np.median(pts_cur[:, 1])) if len(pts_cur) > 0 else 0.0
    R_level = R_cam
    if len(pts_cur) >= 200:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_cur)
        plane, inliers = pcd.segment_plane(distance_threshold=0.025, ransac_n=3, num_iterations=600)
        if len(inliers) >= max(100, int(0.18 * len(pts_cur))):
            n = np.array(plane[:3], dtype=np.float64)
            n /= max(np.linalg.norm(n), 1e-12)
            if n[1] < 0:
                n = -n
            if float(np.dot(n, np.array([0.0, 1.0, 0.0]))) > np.cos(np.radians(35.0)):
                R_fine = _rotation_between_vectors(n, np.array([0.0, 1.0, 0.0]))
                R_level = R_fine @ R_cam
                pts_cur = pts_cur @ R_fine.T
                plane_y0 = float(np.median(pts_cur[inliers, 1]))

    sc_xz = np.array([float(np.median(pts_cur[:, 0])), 0.0, float(np.median(pts_cur[:, 2]))]) if len(pts_cur) > 0 else np.zeros(3)
    cam_pos_lvl = np.stack([(R_level @ c[:3, 3]) for c in c2ws[: min(num_base_nodes, N)]], axis=0)
    cam_mean_xz = np.array([float(cam_pos_lvl[:, 0].mean()), 0.0, float(cam_pos_lvl[:, 2].mean())]) - sc_xz
    if np.linalg.norm(cam_mean_xz) > 1e-6:
        cam_mean_xz /= np.linalg.norm(cam_mean_xz)
        yaw = np.arctan2(cam_mean_xz[0], cam_mean_xz[2])
        cy, sy = np.cos(-yaw), np.sin(-yaw)
        R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        R_level = R_yaw @ R_level
        pts_cur = pts_cur @ R_yaw.T

    cx = float(np.median(pts_cur[:, 0])) if len(pts_cur) > 0 else 0.0
    cz = float(np.median(pts_cur[:, 2])) if len(pts_cur) > 0 else 0.0

    A_final = np.eye(4, dtype=np.float64)
    A_final[:3, :3] = R_level
    A_final[0, 3] = -cx
    A_final[1, 3] = -plane_y0
    A_final[2, 3] = -cz
    return A_final


def build_point_cloud_in_memory(
    pred,
    max_points: int = 280_000,
    conf_percentile: float = 40.0,
    clean_filter: bool = True,
    num_base_nodes: int = 5,
    locked_voxel_size: Optional[float] = None,
    use_cuda: bool = True,
):
    N, H, W = pred.depth.shape

    if pred.conf is not None:
        conf_thr = float(np.percentile(pred.conf, conf_percentile))
        base_mask = (pred.conf >= conf_thr) & np.isfinite(pred.depth) & (pred.depth > 0)
    else:
        base_mask = np.isfinite(pred.depth) & (pred.depth > 0)

    n_base = int(base_mask.sum())
    if clean_filter and n_base > 0:
        fp_mask = compute_flying_pixel_mask(pred.depth, rel_grad_thresh=0.045)
        after_fp = base_mask & fp_mask
        n_fp_drop = n_base - int(after_fp.sum())

        mv_mask = compute_multiview_consistency_mask(
            pred.depth, pred.intrinsics, pred.extrinsics, after_fp, rel_tol=0.065, use_cuda=use_cuda,
        )
        clean_mask = after_fp & mv_mask
        n_mv_drop = int(after_fp.sum()) - int(clean_mask.sum())
        n_kept = int(clean_mask.sum())
        filter_stats = {
            "enabled": True,
            "flying_px_pct": round(100.0 * n_fp_drop / max(1, n_base), 1),
            "mv_inconsistent_pct": round(100.0 * n_mv_drop / max(1, n_base), 1),
            "kept_pct": round(100.0 * n_kept / max(1, n_base), 1),
        }
    else:
        clean_mask = base_mask
        filter_stats = {"enabled": False, "flying_px_pct": 0.0, "mv_inconsistent_pct": 0.0, "kept_pct": 100.0}

    A_cur = compute_leveling_transform(pred, clean_mask, num_base_nodes=num_base_nodes)

    pts, cols, weights = _backproject_with_mask(
        pred.depth, pred.intrinsics, pred.extrinsics, pred.processed_images, clean_mask, A_cur, conf=pred.conf,
    )

    apices = np.stack(
        [(A_cur @ np.linalg.inv(_as_homogeneous44(pred.extrinsics[i])))[:3, 3] for i in range(N)],
        axis=0,
    ).astype(np.float64)

    if len(pts) > 10:
        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        scene_scale = float(np.linalg.norm(hi - lo))
    else:
        scene_scale = 1.0

    voxel_size = float(locked_voxel_size) if (locked_voxel_size is not None and locked_voxel_size > 1e-4) else max(0.002, scene_scale / 360.0)
    pts, cols, weights, dedup_stats = voxel_deduplicate_points(
        pts, cols, weights, voxel_size=voxel_size, max_points=max_points,
    )
    filter_stats.update(dedup_stats)

    line_pts, line_cols = build_frustum_lines(
        pred.intrinsics, pred.extrinsics, W, H, scene_scale * 0.04, A_cur, num_base_nodes=num_base_nodes,
    )
    return pts, cols, weights, line_pts, line_cols, apices, scene_scale, A_cur, clean_mask, filter_stats


def build_tsdf_mesh(
    pred,
    A_final: np.ndarray,
    valid_mask: np.ndarray,
    resolution: int = 224,
    scene_scale: Optional[float] = None,
    vbg_div: float = 380.0,
    taubin_iters: int = 4,
    weight_threshold: float = 1.5,
    pts_for_bounds: Optional[np.ndarray] = None,
    bilateral: bool = True,
    grazing_filter: bool = True,
    return_normals: bool = False,
):
    """Fuse cleaned depth maps into a solid vertex-colored triangle mesh via sparse VoxelBlockGrid TSDF."""
    t0 = time.monotonic()
    N, H, W = pred.depth.shape
    s_a = float(abs(np.linalg.det(A_final[:3, :3])) ** (1.0 / 3.0))
    if not np.isfinite(s_a) or s_a < 1e-6:
        s_a = 1.0
    R_a = A_final[:3, :3] / s_a

    # Prefer already-computed points in A_final space to avoid redundant back-projection
    if pts_for_bounds is not None and len(pts_for_bounds) >= 50:
        pts_sub = pts_for_bounds
    else:
        sub_mask = np.zeros_like(valid_mask)
        sub_mask[:, ::4, ::4] = valid_mask[:, ::4, ::4]
        pts_sub, _, _ = _backproject_with_mask(pred.depth, pred.intrinsics, pred.extrinsics, pred.processed_images, sub_mask, A_final)

    if len(pts_sub) < 50:
        stats = {"num_verts": 0, "num_faces": 0, "tsdf_ms": 0.0, "engine": "vbg", "voxel_res": int(round(vbg_div))}
        if return_normals:
            return EMPTY_PTS, EMPTY_FACES, EMPTY_COLS, EMPTY_NORMS, stats
        return EMPTY_PTS, EMPTY_FACES, EMPTY_COLS, stats

    lo = np.percentile(pts_sub, 1, axis=0)
    hi = np.percentile(pts_sub, 99, axis=0)
    center = 0.5 * (lo + hi)
    length = float(max(np.max(hi - lo), 0.25) * 1.15)
    origin = center - 0.5 * length

    # Compute voxel scale directly in A_final space so non-unit Sim(3) scale s_a never mismatches vlen!
    p5 = np.percentile(pts_sub, 5, axis=0)
    p95 = np.percentile(pts_sub, 95, axis=0)
    scale_in_afinal = float(np.linalg.norm(p95 - p5))
    if scale_in_afinal > 1e-4:
        scale_use = scale_in_afinal
    elif scene_scale is not None and scene_scale > 1e-4:
        scale_use = float(scene_scale) * s_a
    else:
        scale_use = length

    # Apply grazing-angle rejection and edge-preserving bilateral depth smoothing
    int_mask = valid_mask
    if grazing_filter:
        int_mask = int_mask & compute_grazing_mask(pred.depth, pred.intrinsics, min_abs_cos=0.20)
    depth_src = _bilateral_filter_depth(pred.depth, int_mask) if bilateral else pred.depth

    valid_vals = depth_src[int_mask]
    p99_d = float(np.percentile(valid_vals, 99)) if valid_vals.size > 0 else length
    depth_trunc = float(max(length * 2.5, p99_d * s_a * 1.25))

    engine_used = "vbg"
    voxel_res_out = int(round(vbg_div))
    mesh = None
    try:
        vlen = max(0.002, scale_use / float(vbg_div))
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
            d_clean = np.where(int_mask[i], depth_src[i] * s_a, 0.0).astype(np.float32)
            col_f = np.ascontiguousarray(pred.processed_images[i], dtype=np.float32) / 255.0
            dep_t = o3d.t.geometry.Image(np.ascontiguousarray(d_clean))
            col_t = o3d.t.geometry.Image(col_f)
            K_t = o3d.core.Tensor(np.asarray(pred.intrinsics[i], dtype=np.float64))
            c2w_i = np.linalg.inv(_as_homogeneous44(pred.extrinsics[i]))
            c2w_rigid = np.eye(4, dtype=np.float64)
            c2w_rigid[:3, :3] = R_a @ c2w_i[:3, :3]
            c2w_rigid[:3, 3] = (A_final @ c2w_i)[:3, 3]
            ext_t = o3d.core.Tensor(np.linalg.inv(c2w_rigid))
            frustum = vbg.compute_unique_block_coordinates(dep_t, K_t, ext_t, depth_scale=1.0, depth_max=depth_trunc)
            vbg.integrate(
                frustum, dep_t, col_t, K_t, ext_t,
                depth_scale=1.0, depth_max=depth_trunc, trunc_voxel_multiplier=4.0,
            )
        mesh = vbg.extract_triangle_mesh(weight_threshold=float(weight_threshold)).to_legacy()
    except Exception:
        engine_used = "uniform"
        voxel_res_out = int(resolution)
        voxel_len = length / float(resolution)
        sdf_trunc = voxel_len * 3.5
        vol = o3d.pipelines.integration.UniformTSDFVolume(
            length=length,
            resolution=resolution,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
            origin=origin.tolist(),
        )
        for i in range(N):
            d_clean = np.where(int_mask[i], depth_src[i] * s_a, 0.0).astype(np.float32)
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
            c2w_i = np.linalg.inv(_as_homogeneous44(pred.extrinsics[i]))
            c2w_rigid = np.eye(4, dtype=np.float64)
            c2w_rigid[:3, :3] = R_a @ c2w_i[:3, :3]
            c2w_rigid[:3, 3] = (A_final @ c2w_i)[:3, 3]
            ext_tsdf = np.linalg.inv(c2w_rigid)
            vol.integrate(rgbd, intr, ext_tsdf)
        mesh = vol.extract_triangle_mesh()

    if len(mesh.triangles) > 0:
        tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
        tri_clusters = np.asarray(tri_clusters)
        cluster_n_tris = np.asarray(cluster_n_tris)
        remove_mask = cluster_n_tris[tri_clusters] < 100
        if np.any(remove_mask) and np.sum(~remove_mask) > 0:
            mesh.remove_triangles_by_mask(remove_mask)
            mesh.remove_unreferenced_vertices()
    if taubin_iters > 0 and len(mesh.triangles) > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=int(taubin_iters))
    mesh.compute_vertex_normals()

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.uint32)
    vcols = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
    vnorms = np.asarray(mesh.vertex_normals, dtype=np.float32)
    tsdf_ms = round((time.monotonic() - t0) * 1000.0, 1)
    stats = {
        "num_verts": int(len(verts)),
        "num_faces": int(len(faces)),
        "engine": engine_used,
        "voxel_res": voxel_res_out,
        "tsdf_ms": tsdf_ms,
    }
    if return_normals:
        return verts, faces, vcols, vnorms, stats
    return verts, faces, vcols, stats


class _TSDFPredSnapshot:
    __slots__ = ("depth", "intrinsics", "extrinsics", "processed_images")

    def __init__(self, pred):
        self.depth = np.array(pred.depth, dtype=np.float32, copy=True)
        self.intrinsics = np.array(pred.intrinsics, dtype=np.float32, copy=True)
        self.extrinsics = np.array(pred.extrinsics, dtype=np.float32, copy=True)
        self.processed_images = np.array(pred.processed_images, dtype=np.uint8, copy=True)


class AsyncTSDFWorker:
    """Single latest-wins background worker for non-blocking TSDF mesh extraction."""

    def __init__(self, on_done: Callable):
        self._on_done = on_done
        self._cond = threading.Condition()
        self._pending: Optional[dict[str, Any]] = None
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="tsdf-worker", daemon=True)
        self._thread.start()

    def submit(
        self,
        batch_idx: int,
        pred,
        A_final: np.ndarray,
        valid_mask: np.ndarray,
        scene_scale: float,
        vbg_div: float,
        pts_for_bounds: np.ndarray,
        line_pts: np.ndarray,
        line_cols: np.ndarray,
        taubin_iters: int = 4,
    ) -> None:
        job = {
            "batch_idx": int(batch_idx),
            "pred": _TSDFPredSnapshot(pred),
            "A_final": np.array(A_final, dtype=np.float64, copy=True),
            "valid_mask": np.array(valid_mask, dtype=bool, copy=True),
            "scene_scale": float(scene_scale),
            "vbg_div": float(vbg_div),
            "pts_for_bounds": np.array(pts_for_bounds, dtype=np.float32, copy=True),
            "line_pts": np.array(line_pts, dtype=np.float32, copy=True),
            "line_cols": np.array(line_cols, dtype=np.uint8, copy=True),
            "taubin_iters": int(taubin_iters),
        }
        with self._cond:
            self._pending = job
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                job = self._pending
                self._pending = None
            try:
                verts, faces, vcols, vnorms, stats = build_tsdf_mesh(
                    job["pred"],
                    job["A_final"],
                    job["valid_mask"],
                    scene_scale=job["scene_scale"],
                    vbg_div=job["vbg_div"],
                    taubin_iters=job["taubin_iters"],
                    pts_for_bounds=job["pts_for_bounds"],
                    return_normals=True,
                )
                self._on_done(
                    verts, faces, vcols, vnorms,
                    job["line_pts"], job["line_cols"],
                    stats, job["batch_idx"],
                )
            except Exception as exc:
                print(f"[WARN] Async TSDF failed for batch {job['batch_idx']}: {exc}", flush=True)


def _frame_descriptor(rgb: np.ndarray) -> np.ndarray:
    small = cv2.resize(rgb, (32, 24), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 else small
    return gray.astype(np.float32)


class KeyframeBank:
    """Stores base 5 views + diverse new camera vantage points for joint multi-view DA3."""

    def __init__(self, max_keyframes: int = 12, min_mad_diff: float = 3.0):
        self.max_keyframes = max_keyframes
        self.min_mad_diff = float(min_mad_diff)
        self.base_frames: list[np.ndarray] = []
        self.base_descs: list[np.ndarray] = []
        self.extra_frames: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def reset(self):
        with self._lock:
            self.base_frames = []
            self.base_descs = []
            self.extra_frames = []

    def set_base(self, rgb_list: list[np.ndarray]):
        with self._lock:
            self.base_frames = [im.copy() for im in rgb_list]
            self.base_descs = [_frame_descriptor(im) for im in rgb_list]

    def has_base(self) -> bool:
        with self._lock:
            return len(self.base_frames) > 0

    def add_keyframe(self, node_id: int, rgb: np.ndarray, force: bool = False) -> int:
        desc = _frame_descriptor(rgb)
        with self._lock:
            if not force:
                # Reject near-duplicate vantage points from the same node
                if 0 <= node_id < len(self.base_descs):
                    if float(np.mean(np.abs(desc - self.base_descs[node_id]))) < self.min_mad_diff:
                        return len(self.base_frames) + len(self.extra_frames)
                for e in self.extra_frames:
                    if e["node_id"] == int(node_id):
                        if float(np.mean(np.abs(desc - e["desc"]))) < self.min_mad_diff:
                            return len(self.base_frames) + len(self.extra_frames)

            self.extra_frames.append({"node_id": int(node_id), "rgb": rgb.copy(), "desc": desc, "ts": time.time()})
            max_extra = max(0, self.max_keyframes - len(self.base_frames))
            # Evict the most redundant extra frame (smallest min pairwise descriptor distance)
            while len(self.extra_frames) > max_extra and len(self.extra_frames) > 0:
                if max_extra == 0:
                    self.extra_frames.clear()
                    break
                all_d = self.base_descs + [e["desc"] for e in self.extra_frames]
                n_base = len(self.base_descs)
                worst_idx = 0
                worst_score = float("inf")
                for ei in range(len(self.extra_frames)):
                    de = self.extra_frames[ei]["desc"]
                    min_dist = min(
                        float(np.mean(np.abs(de - od)))
                        for oi, od in enumerate(all_d)
                        if oi != (n_base + ei)
                    ) if len(all_d) > 1 else float("inf")
                    if min_dist < worst_score:
                        worst_score = min_dist
                        worst_idx = ei
                del self.extra_frames[worst_idx]
            return len(self.base_frames) + len(self.extra_frames)

    def all_rgbs(self) -> list[np.ndarray]:
        with self._lock:
            return list(self.base_frames) + [e["rgb"] for e in self.extra_frames]

    def count(self) -> int:
        with self._lock:
            return len(self.base_frames) + len(self.extra_frames)


class RobustAnchorAligner:
    """Pure-NumPy leave-one-out Sim(3) aligner locking world coordinates across runs."""

    def __init__(self, num_nodes: int = 5):
        self.num_nodes = num_nodes
        self.ref_apices: Optional[np.ndarray] = None
        self.ref_scale_to_m: Optional[float] = None
        self.locked_voxel_size: Optional[float] = None
        self._lock = threading.Lock()

    def reset(self):
        with self._lock:
            self.ref_apices = None
            self.ref_scale_to_m = None
            self.locked_voxel_size = None

    def set_locked_voxel_size(self, voxel_size: float) -> float:
        with self._lock:
            if self.locked_voxel_size is None and voxel_size > 1e-4:
                self.locked_voxel_size = float(voxel_size)
            return self.locked_voxel_size or float(voxel_size)

    def get_locked_voxel_size(self) -> Optional[float]:
        with self._lock:
            return self.locked_voxel_size

    def align_apices(
        self,
        apices: np.ndarray,
        scale_to_m: Optional[float] = None,
        moving_nodes: tuple[int, ...] = (),
    ) -> tuple[np.ndarray, Optional[dict[str, Any]], np.ndarray]:
        n = apices.shape[0]
        if n < 4:
            return np.eye(4), None, apices.copy()

        with self._lock:
            if self.ref_apices is None or self.ref_apices.shape[0] != n:
                self.ref_apices = apices.copy()
                self.ref_scale_to_m = scale_to_m
                return (
                    np.eye(4),
                    {
                        "locked": True,
                        "is_reference": True,
                        "anchor_nodes": list(range(n)),
                        "anchor_rmse_glb": 0.0,
                        "anchor_rmse_cm": 0.0 if scale_to_m is not None else None,
                        "moved_node_id": None,
                        "movable_disp_glb": 0.0,
                        "movable_disp_m": 0.0 if scale_to_m is not None else None,
                        "per_node_disp_cm": [0.0] * n,
                    },
                    apices.copy(),
                )
            ref = self.ref_apices.copy()
            s_m = self.ref_scale_to_m if self.ref_scale_to_m is not None else scale_to_m

        explicit_anchors = [i for i in range(n) if i not in moving_nodes]
        if moving_nodes and len(explicit_anchors) >= 3:
            best_anchors = explicit_anchors
            best_fit = umeyama_sim3(apices[best_anchors], ref[best_anchors])
        else:
            best_rmse = float("inf")
            best_anchors = list(range(n))
            best_fit = umeyama_sim3(apices, ref)
            for subset in itertools.combinations(range(n), n - 1):
                sub = list(subset)
                sc_f, R_f, t_f = umeyama_sim3(apices[sub], ref[sub])
                al = (sc_f * (R_f @ apices[sub].T)).T + t_f
                rmse = float(np.sqrt(np.mean(np.sum((al - ref[sub]) ** 2, axis=1))))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_anchors = sub
                    best_fit = (sc_f, R_f, t_f)

        scale, R, t = best_fit
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = scale * R
        T[:3, 3] = t

        aligned = (scale * (R @ apices.T)).T + t
        all_disp_glb = np.linalg.norm(aligned - ref, axis=1)
        anchor_rmse_glb = float(np.sqrt(np.mean(all_disp_glb[best_anchors] ** 2)))
        moved_id = int(np.argmax(all_disp_glb))
        moved_disp_glb = float(all_disp_glb[moved_id])

        if s_m is not None:
            per_node_cm = [round(float(d * s_m * 100.0), 2) for d in all_disp_glb]
            anc_cm = round(anchor_rmse_glb * s_m * 100.0, 2)
            moved_m = round(moved_disp_glb * s_m, 4)
        else:
            per_node_cm = [round(float(d), 4) for d in all_disp_glb]
            anc_cm = None
            moved_m = None

        return (
            T,
            {
                "locked": True,
                "is_reference": False,
                "anchor_nodes": best_anchors,
                "anchor_rmse_glb": round(anchor_rmse_glb, 5),
                "anchor_rmse_cm": anc_cm,
                "moved_node_id": moved_id if (moved_disp_glb > 0.025) else None,
                "movable_disp_glb": round(moved_disp_glb, 5),
                "movable_disp_m": moved_m,
                "per_node_disp_cm": per_node_cm,
            },
            aligned,
        )


def _multiview_fg_consensus(
    fg_pts_per_view: list[np.ndarray],
    voxel_size: float,
    min_views: int = 2,
) -> np.ndarray:
    """Keep foreground 3D points whose coarse voxel is observed by >= min_views cameras."""
    if not fg_pts_per_view:
        return EMPTY_PTS
    off = 1 << 20
    voxel_sets: list[np.ndarray] = []
    for pts in fg_pts_per_view:
        if len(pts) == 0:
            continue
        ijk = np.floor(pts / np.float32(voxel_size)).astype(np.int64) + off
        ijk = np.clip(ijk, 0, (1 << 21) - 1)
        keys = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
        voxel_sets.append(np.unique(keys))

    all_fg = np.concatenate([p for p in fg_pts_per_view if len(p) > 0], axis=0) if any(len(p) > 0 for p in fg_pts_per_view) else EMPTY_PTS
    if len(voxel_sets) < min_views or len(all_fg) == 0:
        return all_fg

    merged = np.concatenate(voxel_sets, axis=0)
    ukeys, counts = np.unique(merged, return_counts=True)
    good = ukeys[counts >= min_views]
    if good.size == 0:
        return EMPTY_PTS

    ijk_all = np.floor(all_fg / np.float32(voxel_size)).astype(np.int64) + off
    ijk_all = np.clip(ijk_all, 0, (1 << 21) - 1)
    k_all = (ijk_all[:, 0] << 42) | (ijk_all[:, 1] << 21) | ijk_all[:, 2]
    in_good = np.isin(k_all, good)
    return all_fg[in_good]


class DynamicSceneTracker:
    """In-memory leveled pose-conditioned dynamic scene tracker with 3D FG consensus."""

    def __init__(self, num_nodes: int = 5):
        self.num_nodes = num_nodes
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.locked = False
            self.locked_extrinsics: Optional[np.ndarray] = None
            self.locked_intrinsics: Optional[np.ndarray] = None
            self.locked_A_glb: Optional[np.ndarray] = None
            self.scale_to_m: Optional[float] = None
            self.bg_rgbs: Optional[np.ndarray] = None
            self.bg_depths: Optional[np.ndarray] = None
            self.scene_scale: float = 1.0
            self.prev_centroid_glb: Optional[np.ndarray] = None

    @property
    def is_locked(self) -> bool:
        with self._lock:
            return self.locked

    def lock_from_prediction(self, pred, input_hw: tuple[int, int], scale_to_m: Optional[float] = None):
        N, H, W = pred.depth.shape
        orig_H, orig_W = input_hw
        sx = orig_W / float(W)
        sy = orig_H / float(H)

        exts = np.stack([_as_homogeneous44(pred.extrinsics[i]) for i in range(N)], axis=0).astype(np.float32)
        ixts = pred.intrinsics.copy().astype(np.float32)
        ixts[:, 0, :] *= sx
        ixts[:, 1, :] *= sy

        conf_thr = float(np.percentile(pred.conf, 40.0)) if pred.conf is not None else 0.0
        mask = (pred.conf >= conf_thr) if pred.conf is not None else np.ones((N, H, W), dtype=bool)
        mask = mask & np.isfinite(pred.depth) & (pred.depth > 0)
        A_glb = compute_leveling_transform(pred, mask, num_base_nodes=self.num_nodes)

        sub = np.zeros_like(mask)
        sub[:, ::4, ::4] = mask[:, ::4, ::4]
        pts_tmp, _, _ = _backproject_with_mask(pred.depth, pred.intrinsics, exts, pred.processed_images, sub, A_glb)
        if len(pts_tmp) > 10:
            lo = np.percentile(pts_tmp, 5, axis=0)
            hi = np.percentile(pts_tmp, 95, axis=0)
            scene_scale = float(np.linalg.norm(hi - lo))
        else:
            scene_scale = 1.0

        with self._lock:
            self.locked_extrinsics = exts
            self.locked_intrinsics = ixts
            self.locked_A_glb = A_glb
            self.scale_to_m = scale_to_m
            self.bg_rgbs = pred.processed_images.copy()
            self.bg_depths = pred.depth.copy()
            self.scene_scale = max(0.5, scene_scale)
            self.prev_centroid_glb = None
            self.locked = True

        return self.process(pred, is_lock_frame=True)

    def process(self, pred, is_lock_frame: bool = False, max_points: int = 160_000):
        with self._lock:
            A_glb = self.locked_A_glb.copy()
            bg_rgbs = self.bg_rgbs
            bg_depths = self.bg_depths
            s_m = self.scale_to_m
            scene_scale = self.scene_scale
            prev_c = self.prev_centroid_glb.copy() if self.prev_centroid_glb is not None else None

        N, H, W = pred.depth.shape
        conf_thr = float(np.percentile(pred.conf, 40.0)) if pred.conf is not None else 0.0
        base_mask = (pred.conf >= conf_thr) if pred.conf is not None else np.ones((N, H, W), dtype=bool)
        base_mask = base_mask & compute_flying_pixel_mask(pred.depth, rel_grad_thresh=0.045)

        pts, cols, _ = _backproject_with_mask(pred.depth, pred.intrinsics, pred.extrinsics, pred.processed_images, base_mask, A_glb)
        if len(pts) > max_points:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(pts), max_points, replace=False)
            pts, cols = pts[idx], cols[idx]

        line_pts, line_cols = build_frustum_lines(pred.intrinsics, pred.extrinsics, W, H, scene_scale * 0.04, A_glb)

        dyn_pts_count = 0
        centroid = None
        disp_m = None
        disp_glb = None
        bbox_size_cm = None

        if (not is_lock_frame) and bg_rgbs is not None and bg_depths is not None and bg_rgbs.shape == pred.processed_images.shape:
            rgb_diff = np.max(np.abs(pred.processed_images.astype(np.int16) - bg_rgbs.astype(np.int16)), axis=-1)
            med_d = float(np.median(bg_depths[np.isfinite(bg_depths)])) if np.any(np.isfinite(bg_depths)) else 1.0
            depth_diff = np.abs(pred.depth - bg_depths)
            fg_mask = base_mask & ((rgb_diff > 32) | (depth_diff > 0.09 * med_d))

            # Per-view foreground backprojection -> multi-view 3D consensus filter
            fg_per_view = []
            for i in range(N):
                m_i = np.zeros_like(fg_mask)
                m_i[i] = fg_mask[i]
                if not np.any(m_i[i]):
                    continue
                fp_i, _, _ = _backproject_with_mask(pred.depth, pred.intrinsics, pred.extrinsics, pred.processed_images, m_i, A_glb)
                if len(fp_i) > 0:
                    fg_per_view.append(fp_i)

            fg_consensus = _multiview_fg_consensus(fg_per_view, voxel_size=max(0.015, scene_scale / 80.0), min_views=2)
            if len(fg_consensus) >= 120:
                fg_pts = fg_consensus
            else:
                fg_pts = np.concatenate(fg_per_view, axis=0) if fg_per_view else EMPTY_PTS
            dyn_pts_count = int(len(fg_pts))

            if dyn_pts_count >= 120:
                lo = np.percentile(fg_pts, 10, axis=0)
                hi = np.percentile(fg_pts, 90, axis=0)
                inlier = np.all((fg_pts >= lo) & (fg_pts <= hi), axis=1)
                core = fg_pts[inlier] if np.any(inlier) else fg_pts
                centroid = core.mean(axis=0)
                bmin, bmax = core.min(axis=0), core.max(axis=0)
                bpts, bcols = build_bbox_lines(bmin, bmax)
                line_pts = np.concatenate([line_pts, bpts], axis=0)
                line_cols = np.concatenate([line_cols, bcols], axis=0)

                if prev_c is not None:
                    disp_glb = float(np.linalg.norm(centroid - prev_c))
                    disp_m = round(disp_glb * s_m, 4) if s_m is not None else None
                if s_m is not None:
                    bbox_size_cm = [round(float(x * s_m * 100.0), 1) for x in (bmax - bmin)]

                with self._lock:
                    self.prev_centroid_glb = centroid.copy()

        metrics = {
            "rig_locked": True,
            "is_lock_frame": is_lock_frame,
            "dynamic_pts": dyn_pts_count,
            "centroid_glb": [round(float(x), 4) for x in centroid] if centroid is not None else None,
            "obj_disp_glb": round(disp_glb, 5) if disp_glb is not None else 0.0,
            "obj_disp_cm": round(disp_m * 100.0, 2) if disp_m is not None else None,
            "bbox_size_cm": bbox_size_cm,
        }
        return pts, cols, line_pts, line_cols, metrics
