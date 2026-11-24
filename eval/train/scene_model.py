#!/usr/bin/env python3
"""Scene and radiance-field model definitions for the uncertainty benchmark.

This module is numpy-only and is the single definition of
  * the camera model (pinhole, OpenCV axes, rays with unit camera-z so that the
    ray parameter equals z-depth),
  * the procedural object-centric scenes and their analytic ground-truth
    renderer (colour, z-depth, semantic feature),
  * the two radiance-field model families used by the benchmark and how a
    stored model renders an image:
      - "voxel": a dense density/colour grid ray-marched with N bin-midpoint
        samples between the near and far planes (NeRF-style volume rendering),
      - "gaussian": 3D Gaussians projected to the image, depth sorted and alpha
        composited (3DGS-style rasterisation).
    Both composite a constant background behind the scene: background colour,
    the far-plane depth and a background semantic feature.

The evaluators keep verbatim copies of this file (eval/train/scene_model.py and
eval/test/scene_model.py) so that they never import agent-editable code.
"""

from __future__ import annotations

import numpy as np

IMG_SIZE = 64
FOV_DEG = 48.0
CAM_RADIUS = 3.2
NEAR = 1.8
FAR = 4.6
N_SAMPLES = 128
BBOX = 1.3
BG_COLOR = np.array([1.0, 1.0, 1.0])
SEM_DIM = 8
NUM_CLASSES = 6
MAX_OBJECTS = 8
LIGHT_DIR = np.array([0.4, 0.3, 0.85]) / np.linalg.norm([0.4, 0.3, 0.85])
AMBIENT = 0.35
SEM_NOISE_AMP = 0.15
SEM_NOISE_TERMS = 3
ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.99
GS_NEAR_CLIP = 0.2
GS_LOWPASS = 0.3

_EPS = 1e-6


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------


def focal_length(size: int = IMG_SIZE, fov_deg: float = FOV_DEG) -> float:
    return float(0.5 * size / np.tan(0.5 * np.deg2rad(fov_deg)))


def look_at(position: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
    """Camera-to-world matrix with OpenCV axes (x right, y down, z forward)."""
    target = np.zeros(3) if target is None else np.asarray(target, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0])
    forward = target - position
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = forward
    c2w[:3, 3] = position
    return c2w


def spherical_pose(azim_deg: float, elev_deg: float, radius: float = CAM_RADIUS) -> np.ndarray:
    a = np.deg2rad(azim_deg)
    e = np.deg2rad(elev_deg)
    pos = radius * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return look_at(pos)


def pixel_rays(c2w: np.ndarray, size: int = IMG_SIZE, focal: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rays through pixel centres, row-major (row = image y). d has camera z = 1."""
    f = focal_length(size) if focal is None else float(focal)
    rows, cols = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64), indexing="ij")
    dirs = np.stack(
        [(cols + 0.5 - 0.5 * size) / f, (rows + 0.5 - 0.5 * size) / f, np.ones_like(cols)],
        axis=-1,
    ).reshape(-1, 3)
    c2w = np.asarray(c2w, dtype=np.float64)
    d = dirs @ c2w[:3, :3].T
    o = np.broadcast_to(c2w[:3, 3], d.shape).copy()
    return o, d


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Rotation matrices from (w, x, y, z) quaternions; q has shape [..., 4]."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rot = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    )
    return rot.reshape(q.shape[:-1] + (3, 3))


# ---------------------------------------------------------------------------
# Procedural scenes
# ---------------------------------------------------------------------------

SCENE_KEYS = (
    "obj_active", "obj_shape", "obj_center", "obj_semi", "obj_quat", "obj_class",
    "obj_tex", "obj_color_a", "obj_color_b", "obj_tex_dir", "obj_tex_freq",
    "obj_tex_phase", "obj_blob_freq", "obj_blob_phase",
)


def class_embeddings() -> np.ndarray:
    rng = np.random.default_rng(314159)
    emb = rng.normal(size=(NUM_CLASSES, SEM_DIM))
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def random_scene(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Draw 5-8 textured primitives (ellipsoids, boxes, cylinders)."""
    n = int(rng.integers(5, MAX_OBJECTS + 1))
    centers = rng.uniform(-0.6, 0.6, size=(MAX_OBJECTS, 3))
    radius = np.linalg.norm(centers, axis=1, keepdims=True)
    centers = np.where(radius > 0.6, centers * 0.6 / np.maximum(radius, 1e-9), centers)
    quats = rng.normal(size=(MAX_OBJECTS, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    tex_dir = rng.normal(size=(MAX_OBJECTS, 3))
    tex_dir /= np.linalg.norm(tex_dir, axis=1, keepdims=True)
    return {
        "obj_active": np.arange(MAX_OBJECTS) < n,
        "obj_shape": rng.integers(0, 3, size=MAX_OBJECTS),
        "obj_center": centers,
        "obj_semi": rng.uniform(0.14, 0.38, size=(MAX_OBJECTS, 3)),
        "obj_quat": quats,
        "obj_class": rng.integers(0, NUM_CLASSES, size=MAX_OBJECTS),
        "obj_tex": rng.integers(0, 2, size=MAX_OBJECTS),
        "obj_color_a": rng.uniform(0.05, 0.95, size=(MAX_OBJECTS, 3)),
        "obj_color_b": rng.uniform(0.05, 0.95, size=(MAX_OBJECTS, 3)),
        "obj_tex_dir": tex_dir,
        "obj_tex_freq": rng.uniform(0.6, 2.0, size=MAX_OBJECTS),
        "obj_tex_phase": rng.uniform(0.0, 2.0 * np.pi, size=MAX_OBJECTS),
        "obj_blob_freq": rng.normal(0.0, 2.0, size=(MAX_OBJECTS, 3, 3)),
        "obj_blob_phase": rng.uniform(0.0, 2.0 * np.pi, size=(MAX_OBJECTS, 3)),
    }


def random_sem_noise(rng: np.random.Generator, num_views: int) -> dict[str, np.ndarray]:
    """Smooth view-dependent perturbations of the semantic feature labels."""
    shape = (num_views, SEM_NOISE_TERMS, SEM_DIM)
    freq = rng.uniform(0.5, 2.0, size=shape + (2,)) * rng.choice([-1.0, 1.0], size=shape + (2,))
    return {
        "noise_freq": freq,
        "noise_phase": rng.uniform(0.0, 2.0 * np.pi, size=shape),
        "noise_amp": rng.uniform(0.3, 1.0, size=shape) * SEM_NOISE_AMP,
    }


def sem_noise_image(freq: np.ndarray, phase: np.ndarray, amp: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """One view's noise image [H, W, SEM_DIM] from its [T, D(, 2)] parameters."""
    rows, cols = np.meshgrid((np.arange(size) + 0.5) / size, (np.arange(size) + 0.5) / size, indexing="ij")
    arg = 2.0 * np.pi * (
        freq[None, None, ..., 0] * cols[..., None, None] + freq[None, None, ..., 1] * rows[..., None, None]
    ) + phase[None, None]
    return np.sum(amp[None, None] * np.sin(arg), axis=2)


def _to_local(o, d, center, quat, semi):
    rot = quat_to_rot(quat)
    ol = ((o - center) @ rot) / semi
    dl = (d @ rot) / semi
    return ol, dl, rot


def _hit_ellipsoid(ol, dl):
    a = np.sum(dl * dl, axis=1)
    b = 2.0 * np.sum(ol * dl, axis=1)
    c = np.sum(ol * ol, axis=1) - 1.0
    disc = b * b - 4.0 * a * c
    sq = np.sqrt(np.maximum(disc, 0.0))
    t0 = (-b - sq) / (2.0 * a)
    t1 = (-b + sq) / (2.0 * a)
    t = np.where(t0 > _EPS, t0, t1)
    hit = (disc >= 0.0) & (t > _EPS)
    t = np.where(hit, t, np.inf)
    p = ol + np.where(hit, t, 0.0)[:, None] * dl
    return t, p


def _hit_box(ol, dl):
    zero = dl == 0.0
    safe = np.where(zero, 1.0, dl)
    t1 = (-1.0 - ol) / safe
    t2 = (1.0 - ol) / safe
    lo = np.minimum(t1, t2)
    hi = np.maximum(t1, t2)
    inside = np.abs(ol) <= 1.0
    lo = np.where(zero, np.where(inside, -np.inf, np.inf), lo)
    hi = np.where(zero, np.where(inside, np.inf, -np.inf), hi)
    tmin = lo.max(axis=1)
    tmax = hi.min(axis=1)
    hit = (tmax >= tmin) & (tmin > _EPS)
    axis = lo.argmax(axis=1)
    normal = np.zeros_like(ol)
    rows = np.arange(ol.shape[0])
    normal[rows, axis] = -np.sign(dl[rows, axis])
    return np.where(hit, tmin, np.inf), normal


def _hit_cylinder(ol, dl):
    a = dl[:, 0] ** 2 + dl[:, 1] ** 2
    b = 2.0 * (ol[:, 0] * dl[:, 0] + ol[:, 1] * dl[:, 1])
    c = ol[:, 0] ** 2 + ol[:, 1] ** 2 - 1.0
    disc = b * b - 4.0 * a * c
    sq = np.sqrt(np.maximum(disc, 0.0))
    a_safe = np.where(a > 0.0, a, 1.0)
    ts = [(-b - sq) / (2.0 * a_safe), (-b + sq) / (2.0 * a_safe)]
    t_side = np.full(ol.shape[0], np.inf)
    for t in ts[::-1]:
        z = ol[:, 2] + t * dl[:, 2]
        ok = (disc >= 0.0) & (a > 0.0) & (t > _EPS) & (np.abs(z) <= 1.0)
        t_side = np.where(ok, t, t_side)
    dz_safe = np.where(dl[:, 2] == 0.0, 1.0, dl[:, 2])
    caps = []
    for zc in (-1.0, 1.0):
        t = (zc - ol[:, 2]) / dz_safe
        x = ol[:, 0] + t * dl[:, 0]
        y = ol[:, 1] + t * dl[:, 1]
        ok = (dl[:, 2] != 0.0) & (t > _EPS) & (x * x + y * y <= 1.0)
        caps.append(np.where(ok, t, np.inf))
    t_all = np.stack([t_side, caps[0], caps[1]], axis=1)
    which = np.argmin(t_all, axis=1)
    t = t_all[np.arange(ol.shape[0]), which]
    p = ol + np.where(np.isfinite(t), t, 0.0)[:, None] * dl
    normal = np.zeros_like(ol)
    normal[:, 0] = np.where(which == 0, p[:, 0], 0.0)
    normal[:, 1] = np.where(which == 0, p[:, 1], 0.0)
    normal[:, 2] = np.where(which == 1, -1.0, np.where(which == 2, 1.0, 0.0))
    return t, normal, p


def _albedo(scene: dict[str, np.ndarray], k: int, pl: np.ndarray) -> np.ndarray:
    if int(scene["obj_tex"][k]) == 0:
        m = 0.5 + 0.5 * np.sin(2.0 * np.pi * scene["obj_tex_freq"][k] * (pl @ scene["obj_tex_dir"][k]) + scene["obj_tex_phase"][k])
    else:
        s = np.sum(np.sin(pl @ scene["obj_blob_freq"][k].T + scene["obj_blob_phase"][k][None, :]), axis=1)
        m = 1.0 / (1.0 + np.exp(-2.5 * s))
    return scene["obj_color_a"][k][None, :] * (1.0 - m[:, None]) + scene["obj_color_b"][k][None, :] * m[:, None]


def render_gt(
    scene: dict[str, np.ndarray],
    c2w: np.ndarray,
    noise: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    size: int = IMG_SIZE,
) -> dict[str, np.ndarray]:
    """Analytic ground-truth colour, z-depth and semantic feature of one view."""
    o, d = pixel_rays(c2w, size)
    num = o.shape[0]
    best_t = np.full(num, np.inf)
    best_k = np.full(num, -1, dtype=np.int64)
    best_n = np.zeros((num, 3))
    best_p = np.zeros((num, 3))
    for k in range(MAX_OBJECTS):
        if not bool(scene["obj_active"][k]):
            continue
        semi = scene["obj_semi"][k]
        ol, dl, rot = _to_local(o, d, scene["obj_center"][k], scene["obj_quat"][k], semi)
        shape = int(scene["obj_shape"][k])
        if shape == 0:
            t, p = _hit_ellipsoid(ol, dl)
            nl = p
        elif shape == 1:
            t, nl = _hit_box(ol, dl)
            p = ol + np.where(np.isfinite(t), t, 0.0)[:, None] * dl
        else:
            t, nl, p = _hit_cylinder(ol, dl)
        closer = t < best_t
        if not np.any(closer):
            continue
        nw = (nl / semi) @ rot.T
        nw = nw / np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-12)
        best_t = np.where(closer, t, best_t)
        best_k = np.where(closer, k, best_k)
        best_n[closer] = nw[closer]
        best_p[closer] = p[closer]
    hit = best_k >= 0
    rgb = np.broadcast_to(BG_COLOR, (num, 3)).copy()
    depth = np.full(num, FAR)
    sem = np.zeros((num, SEM_DIM))
    emb = class_embeddings()
    shade = AMBIENT + (1.0 - AMBIENT) * np.maximum(best_n @ LIGHT_DIR, 0.0)
    for k in range(MAX_OBJECTS):
        sel = best_k == k
        if not np.any(sel):
            continue
        rgb[sel] = np.clip(_albedo(scene, k, best_p[sel]) * shade[sel, None], 0.0, 1.0)
        sem[sel] = emb[int(scene["obj_class"][k])]
    depth[hit] = best_t[hit]
    sem = sem.reshape(size, size, SEM_DIM)
    if noise is not None:
        sem = sem + sem_noise_image(noise[0], noise[1], noise[2], size)
    return {
        "rgb": rgb.reshape(size, size, 3),
        "depth": depth.reshape(size, size),
        "semantic": sem,
        "hit": hit.reshape(size, size),
    }


# ---------------------------------------------------------------------------
# Radiance-field models (stored model -> per-ray quantities -> renders)
# ---------------------------------------------------------------------------


def trilinear(grid: np.ndarray, pts: np.ndarray, bmin: float, bmax: float) -> np.ndarray:
    """Trilinear lookup of grid[ix, iy, iz, C] at pts[..., 3]; corners outside are 0."""
    res = grid.shape[0]
    g = (pts - bmin) / (bmax - bmin) * (res - 1)
    i0 = np.floor(g).astype(np.int64)
    fr = g - i0
    out = np.zeros(pts.shape[:-1] + (grid.shape[-1],))
    for dx in (0, 1):
        wx = fr[..., 0] if dx else 1.0 - fr[..., 0]
        ix = i0[..., 0] + dx
        for dy in (0, 1):
            wy = fr[..., 1] if dy else 1.0 - fr[..., 1]
            iy = i0[..., 1] + dy
            for dz in (0, 1):
                wz = fr[..., 2] if dz else 1.0 - fr[..., 2]
                iz = i0[..., 2] + dz
                valid = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res) & (iz >= 0) & (iz < res)
                vals = grid[np.clip(ix, 0, res - 1), np.clip(iy, 0, res - 1), np.clip(iz, 0, res - 1)]
                out += (wx * wy * wz * valid)[..., None] * vals
    return out


def voxel_ray_samples(field: dict[str, np.ndarray], c2w: np.ndarray, n_samples: int = N_SAMPLES) -> dict[str, np.ndarray]:
    """Bin-midpoint samples of a voxel field along every pixel ray of one view.

    Returns t [N] (z-depth of each sample), delta [P] (physical bin length per
    ray), sigma [P, N] and rgb [P, N, 3].
    """
    o, d = pixel_rays(c2w, int(field["img_size"]), float(field["focal"]))
    near, far = float(field["near"]), float(field["far"])
    t = near + (np.arange(n_samples) + 0.5) * (far - near) / n_samples
    pts = o[:, None, :] + t[None, :, None] * d[:, None, :]
    bmin, bmax = float(field["bbox_min"]), float(field["bbox_max"])
    sigma = trilinear(np.asarray(field["voxel_sigma"], dtype=np.float64)[..., None], pts, bmin, bmax)[..., 0]
    rgb = trilinear(np.asarray(field["voxel_rgb"], dtype=np.float64) / 255.0, pts, bmin, bmax)
    delta = (far - near) / n_samples * np.linalg.norm(d, axis=1)
    return {"t": t, "delta": delta, "sigma": np.maximum(sigma, 0.0), "rgb": rgb}


def gaussian_projection(field: dict[str, np.ndarray], c2w: np.ndarray) -> dict[str, np.ndarray]:
    """Project the 3D Gaussians of a stored model into one view.

    Returns alpha [P, G'] for the visible Gaussians in front-to-back order
    (sorted by camera z of the mean), their indices into the model arrays and
    their camera depths z [G'].
    """
    size = int(field["img_size"])
    f = float(field["focal"])
    c2w = np.asarray(c2w, dtype=np.float64)
    rot, pos = c2w[:3, :3], c2w[:3, 3]
    means = np.asarray(field["gs_means"], dtype=np.float64)
    mu = (means - pos) @ rot
    z = mu[:, 2]
    keep = np.flatnonzero(z > GS_NEAR_CLIP)
    mu, z = mu[keep], z[keep]
    rg = quat_to_rot(np.asarray(field["gs_quats"], dtype=np.float64)[keep])
    scales = np.asarray(field["gs_scales"], dtype=np.float64)[keep]
    m = rg * scales[:, None, :]
    cov_w = m @ np.transpose(m, (0, 2, 1))
    cov_c = rot.T[None] @ cov_w @ rot[None]
    lim = 1.3 * 0.5 * size / f
    x = np.clip(mu[:, 0] / z, -lim, lim) * z
    y = np.clip(mu[:, 1] / z, -lim, lim) * z
    jac = np.zeros((len(z), 2, 3))
    jac[:, 0, 0] = f / z
    jac[:, 0, 2] = -f * x / (z * z)
    jac[:, 1, 1] = f / z
    jac[:, 1, 2] = -f * y / (z * z)
    cov2 = jac @ cov_c @ np.transpose(jac, (0, 2, 1))
    ca = cov2[:, 0, 0] + GS_LOWPASS
    cb = cov2[:, 0, 1]
    cc = cov2[:, 1, 1] + GS_LOWPASS
    det = ca * cc - cb * cb
    u = f * mu[:, 0] / z + 0.5 * size
    v = f * mu[:, 1] / z + 0.5 * size
    mid = 0.5 * (ca + cc)
    radius = 3.0 * np.sqrt(mid + np.sqrt(np.maximum(mid * mid - det, 0.0)))
    onscreen = (u + radius > 0) & (u - radius < size) & (v + radius > 0) & (v - radius < size) & (det > 0)
    sel = np.flatnonzero(onscreen)
    order = sel[np.argsort(z[sel], kind="stable")]
    inv_a = cc[order] / det[order]
    inv_b = -cb[order] / det[order]
    inv_c = ca[order] / det[order]
    opac = np.asarray(field["gs_opacities"], dtype=np.float64)[keep][order]
    rows, cols = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5, indexing="ij")
    px = cols.reshape(-1)
    py = rows.reshape(-1)
    dx = px[:, None] - u[order][None, :]
    dy = py[:, None] - v[order][None, :]
    power = -0.5 * (inv_a[None] * dx * dx + inv_c[None] * dy * dy) - inv_b[None] * dx * dy
    alpha = np.minimum(ALPHA_MAX, opac[None] * np.exp(np.minimum(power, 0.0)))
    alpha = np.where((power > 0.0) | (alpha < ALPHA_MIN), 0.0, alpha)
    return {"alpha": alpha, "index": keep[order], "z": z[order]}


def composite_weights(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Front-to-back compositing weights w_i = T_i alpha_i and final transmittance."""
    trans = np.cumprod(1.0 - alpha, axis=1)
    excl = np.concatenate([np.ones_like(alpha[:, :1]), trans[:, :-1]], axis=1)
    return excl * alpha, trans[:, -1]


def voxel_alpha(samples: dict[str, np.ndarray]) -> np.ndarray:
    return 1.0 - np.exp(-samples["sigma"] * samples["delta"][:, None])


def render_mean(field: dict[str, np.ndarray], c2w: np.ndarray) -> dict[str, np.ndarray]:
    """The model's standard render of one view: colour, depth (and semantic)."""
    size = int(field["img_size"])
    far = float(field["far"])
    bg = np.asarray(field["bg_color"], dtype=np.float64)
    if str(field["field_type"]) == "voxel":
        s = voxel_ray_samples(field, c2w)
        w, t_final = composite_weights(voxel_alpha(s))
        rgb = np.einsum("pn,pnc->pc", w, s["rgb"]) + t_final[:, None] * bg
        depth = w @ s["t"] + t_final * far
        out = {"rgb": rgb, "depth": depth, "acc": 1.0 - t_final}
    else:
        proj = gaussian_projection(field, c2w)
        w, t_final = composite_weights(proj["alpha"])
        idx = proj["index"]
        rgb = w @ np.asarray(field["gs_rgb"], dtype=np.float64)[idx] + t_final[:, None] * bg
        depth = w @ proj["z"] + t_final * far
        sem = w @ np.asarray(field["gs_semantic"], dtype=np.float64)[idx] + t_final[:, None] * np.asarray(
            field["bg_semantic"], dtype=np.float64
        )
        out = {"rgb": rgb, "depth": depth, "semantic": sem.reshape(size, size, -1), "acc": 1.0 - t_final}
    out["rgb"] = out["rgb"].reshape(size, size, 3)
    out["depth"] = out["depth"].reshape(size, size)
    out["acc"] = out["acc"].reshape(size, size)
    return out


FIELD_KEYS_VOXEL = ("voxel_sigma", "voxel_rgb", "bbox_min", "bbox_max")
FIELD_KEYS_GAUSSIAN = ("gs_means", "gs_scales", "gs_quats", "gs_opacities", "gs_rgb", "gs_semantic")
SPEC_KEYS = ("field_type", "img_size", "focal", "near", "far", "n_samples", "bg_color", "bg_semantic")
