#!/usr/bin/env python3
"""Train the benchmark's radiance-field models (torch).

Two model families are fitted to a scene's training views:
  * a dense voxel grid (density + colour) trained by NeRF-style volume
    rendering of random ray batches with stratified samples, and
  * a set of 3D Gaussians (3DGS-style, no densification) initialised uniformly
    inside a cube with random colours and 60% opacity, trained on full images
    with colour (and semantic-feature) L1 losses.

The rendering maths matches data/scene_model.py, which is what renders the
stored models everywhere else.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from data import scene_model as sm


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _t(x, dev, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=dev)


# ---------------------------------------------------------------------------
# Voxel field
# ---------------------------------------------------------------------------


def _voxel_render_rays(raw_sigma, raw_rgb, o, d, near, far, n, bmin, bmax, bg, stratified, gen):
    batch = o.shape[0]
    if stratified:
        jitter = torch.rand(batch, n, device=o.device, generator=gen)
    else:
        jitter = torch.full((batch, n), 0.5, device=o.device)
    t = near + (torch.arange(n, device=o.device)[None, :] + jitter) * (far - near) / n
    pts = o[:, None, :] + t[..., None] * d[:, None, :]
    grid = (2.0 * (pts - bmin) / (bmax - bmin) - 1.0).view(1, batch, n, 1, 3)
    sigma_grid = torch.exp(torch.clamp(raw_sigma, max=7.0))
    rgb_grid = torch.sigmoid(raw_rgb)
    vol = torch.cat([sigma_grid, rgb_grid], dim=1)
    s = F.grid_sample(vol, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, :, :, :, 0]
    sigma = s[0]
    rgb = s[1:].permute(1, 2, 0)
    delta = (far - near) / n * torch.linalg.norm(d, dim=-1)
    alpha = 1.0 - torch.exp(-sigma * delta[:, None])
    trans = torch.cumprod(1.0 - alpha, dim=1)
    excl = torch.cat([torch.ones_like(alpha[:, :1]), trans[:, :-1]], dim=1)
    w = excl * alpha
    return torch.sum(w[..., None] * rgb, dim=1) + trans[:, -1:] * bg


def _tv(x):
    return (
        (x[..., 1:, :, :] - x[..., :-1, :, :]).pow(2).mean()
        + (x[..., :, 1:, :] - x[..., :, :-1, :]).pow(2).mean()
        + (x[..., :, :, 1:] - x[..., :, :, :-1]).pow(2).mean()
    )


def train_voxel(images: np.ndarray, c2ws: np.ndarray, seed: int, iters: int = 2000, res: int = 48,
                batch: int = 4096, tv_sigma: float = 1e-4, tv_rgb: float = 1e-3) -> dict[str, np.ndarray]:
    dev = device()
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rays_o, rays_d = [], []
    for c2w in c2ws:
        o, d = sm.pixel_rays(c2w)
        rays_o.append(o)
        rays_d.append(d)
    rays_o = _t(np.concatenate(rays_o), dev)
    rays_d = _t(np.concatenate(rays_d), dev)
    target = _t(images.reshape(-1, 3), dev)
    raw_sigma = torch.full((1, 1, res, res, res), -3.0, device=dev, requires_grad=True)
    raw_rgb = torch.zeros((1, 3, res, res, res), device=dev, requires_grad=True)
    opt = torch.optim.Adam([{"params": [raw_sigma], "lr": 0.1}, {"params": [raw_rgb], "lr": 0.05}])
    base = [0.1, 0.05]
    bg = _t(sm.BG_COLOR, dev)
    total = rays_o.shape[0]
    for it in range(iters):
        decay = 0.1 ** (it / max(iters, 1))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * decay
        idx = torch.as_tensor(rng.integers(0, total, size=batch), device=dev)
        pred = _voxel_render_rays(raw_sigma, raw_rgb, rays_o[idx], rays_d[idx], sm.NEAR, sm.FAR, sm.N_SAMPLES,
                                  -sm.BBOX, sm.BBOX, bg, True, gen)
        loss = F.mse_loss(pred, target[idx]) + tv_sigma * _tv(raw_sigma) + tv_rgb * _tv(raw_rgb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        sigma = torch.exp(torch.clamp(raw_sigma, max=7.0))[0, 0].permute(2, 1, 0).cpu().numpy()
        rgb = torch.sigmoid(raw_rgb)[0].permute(3, 2, 1, 0).cpu().numpy()
    return {
        "voxel_sigma": sigma.astype(np.float16),
        "voxel_rgb": np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8),
        "bbox_min": np.array(-sm.BBOX),
        "bbox_max": np.array(sm.BBOX),
    }


# ---------------------------------------------------------------------------
# Gaussian field
# ---------------------------------------------------------------------------


def _quat_to_rot_t(q):
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).view(q.shape[:-1] + (3, 3))


def render_gaussians_t(p: dict[str, torch.Tensor], c2w: torch.Tensor, pix: torch.Tensor, with_sem: bool = True):
    """Differentiable twin of scene_model.gaussian_projection + render_mean."""
    size = sm.IMG_SIZE
    f = sm.focal_length()
    rot, pos = c2w[:3, :3], c2w[:3, 3]
    mu_all = (p["means"] - pos) @ rot
    with torch.no_grad():
        keep = torch.nonzero(mu_all[:, 2] > sm.GS_NEAR_CLIP).squeeze(1)
    mu = mu_all[keep]
    z = mu[:, 2]
    scales = torch.exp(p["log_scales"][keep])
    rg = _quat_to_rot_t(p["quats"][keep])
    m = rg * scales[:, None, :]
    cov_w = m @ m.transpose(1, 2)
    cov_c = rot.T[None] @ cov_w @ rot[None]
    lim = 1.3 * 0.5 * size / f
    x = torch.clamp(mu[:, 0] / z, -lim, lim) * z
    y = torch.clamp(mu[:, 1] / z, -lim, lim) * z
    zeros = torch.zeros_like(z)
    jac = torch.stack(
        [torch.stack([f / z, zeros, -f * x / (z * z)], -1), torch.stack([zeros, f / z, -f * y / (z * z)], -1)], 1
    )
    cov2 = jac @ cov_c @ jac.transpose(1, 2)
    ca = cov2[:, 0, 0] + sm.GS_LOWPASS
    cb = cov2[:, 0, 1]
    cc = cov2[:, 1, 1] + sm.GS_LOWPASS
    det = ca * cc - cb * cb
    u = f * mu[:, 0] / z + 0.5 * size
    v = f * mu[:, 1] / z + 0.5 * size
    with torch.no_grad():
        mid = 0.5 * (ca + cc)
        radius = 3.0 * torch.sqrt(mid + torch.sqrt(torch.clamp(mid * mid - det, min=0.0)))
        onscreen = (u + radius > 0) & (u - radius < size) & (v + radius > 0) & (v - radius < size) & (det > 0)
        sel = torch.nonzero(onscreen).squeeze(1)
        order = sel[torch.argsort(z[sel], stable=True)]
    inv_a = (cc / det)[order]
    inv_b = (-cb / det)[order]
    inv_c = (ca / det)[order]
    dx = pix[:, 0:1] - u[order][None, :]
    dy = pix[:, 1:2] - v[order][None, :]
    power = -0.5 * (inv_a[None] * dx * dx + inv_c[None] * dy * dy) - inv_b[None] * dx * dy
    opac = torch.sigmoid(p["opacity_logits"][keep][order])
    alpha = torch.clamp(opac[None] * torch.exp(torch.clamp(power, max=0.0)), max=sm.ALPHA_MAX)
    alpha = torch.where((power > 0.0) | (alpha < sm.ALPHA_MIN), torch.zeros_like(alpha), alpha)
    trans = torch.cumprod(1.0 - alpha, dim=1)
    excl = torch.cat([torch.ones_like(alpha[:, :1]), trans[:, :-1]], dim=1)
    w = excl * alpha
    tf = trans[:, -1:]
    idx = keep[order]
    rgb = w @ torch.sigmoid(p["rgb_logits"][idx]) + tf * p["_bg"][None]
    out = {"rgb": rgb}
    if with_sem:
        out["semantic"] = w @ p["semantic"][idx] + tf * p["_bg_sem"][None]
    return out


def _pixel_grid(dev):
    rows, cols = np.meshgrid(np.arange(sm.IMG_SIZE) + 0.5, np.arange(sm.IMG_SIZE) + 0.5, indexing="ij")
    return _t(np.stack([cols.reshape(-1), rows.reshape(-1)], -1), dev)


def init_gaussians(num: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "gs_means": rng.uniform(-1.0, 1.0, size=(num, 3)),
        "gs_scales": np.full((num, 3), 0.05),
        "gs_quats": np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (num, 1)),
        "gs_opacities": np.full(num, 0.6),
        "gs_rgb": rng.uniform(0.05, 0.95, size=(num, 3)),
        "gs_semantic": np.zeros((num, sm.SEM_DIM)),
    }


def _logit(x):
    x = np.clip(x, 1e-4, 1 - 1e-4)
    return np.log(x / (1 - x))


def train_gaussians(images: np.ndarray, sems: np.ndarray | None, c2ws: np.ndarray, seed: int,
                    init: dict[str, np.ndarray], iters: int = 3000, lr_scale: float = 1.0,
                    sem_weight: float = 0.5) -> dict[str, np.ndarray]:
    dev = device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    p = {
        "means": _t(init["gs_means"], dev).requires_grad_(True),
        "log_scales": _t(np.log(np.asarray(init["gs_scales"])), dev).requires_grad_(True),
        "quats": _t(init["gs_quats"], dev).requires_grad_(True),
        "opacity_logits": _t(_logit(np.asarray(init["gs_opacities"])), dev).requires_grad_(True),
        "rgb_logits": _t(_logit(np.asarray(init["gs_rgb"])), dev).requires_grad_(True),
        "semantic": _t(init["gs_semantic"], dev).requires_grad_(True),
    }
    lrs = {"means": 1.5e-3, "log_scales": 5e-3, "quats": 1e-3, "opacity_logits": 0.05, "rgb_logits": 0.025,
           "semantic": 0.025}
    groups = [{"params": [p[k]], "lr": lrs[k] * lr_scale, "name": k} for k in lrs]
    opt = torch.optim.Adam(groups, eps=1e-15)
    p["_bg"] = _t(sm.BG_COLOR, dev)
    p["_bg_sem"] = torch.zeros(sm.SEM_DIM, device=dev)
    pix = _pixel_grid(dev)
    imgs = _t(images.reshape(len(c2ws), -1, 3), dev)
    sem_t = None if sems is None else _t(sems.reshape(len(c2ws), -1, sm.SEM_DIM), dev)
    cams = _t(c2ws, dev)
    for it in range(iters):
        frac = it / max(iters, 1)
        for g in opt.param_groups:
            base = lrs[g["name"]] * lr_scale
            g["lr"] = base * (0.01 ** frac) if g["name"] == "means" else base
        k = int(rng.integers(0, len(c2ws)))
        out = render_gaussians_t(p, cams[k], pix, with_sem=sem_t is not None)
        loss = (out["rgb"] - imgs[k]).abs().mean()
        if sem_t is not None:
            loss = loss + sem_weight * (out["semantic"] - sem_t[k]).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            p["log_scales"].clamp_(math.log(1e-3), math.log(0.5))
    with torch.no_grad():
        q = p["quats"] / torch.linalg.norm(p["quats"], dim=-1, keepdim=True)
        out = {
            "gs_means": p["means"].double().cpu().numpy().astype(np.float32),
            "gs_scales": torch.exp(p["log_scales"]).double().cpu().numpy().astype(np.float32),
            "gs_quats": q.double().cpu().numpy().astype(np.float32),
            "gs_opacities": torch.sigmoid(p["opacity_logits"]).double().cpu().numpy().astype(np.float32),
            "gs_rgb": torch.sigmoid(p["rgb_logits"]).double().cpu().numpy().astype(np.float32),
            "gs_semantic": p["semantic"].double().cpu().numpy().astype(np.float32),
        }
    # Lossless pruning: a Gaussian whose opacity is below the alpha cut-off can
    # never contribute to any pixel (alpha <= opacity < ALPHA_MIN -> 0).
    alive = out["gs_opacities"].astype(np.float64) >= sm.ALPHA_MIN
    return {k: v[alive] for k, v in out.items()}


def set_threads() -> None:
    n = os.cpu_count() or 1
    torch.set_num_threads(max(1, n))
