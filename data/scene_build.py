#!/usr/bin/env python3
"""Build benchmark scenes: draw a procedural scene, render its training views,
train both radiance-field models on them and record the views to evaluate.

Used by data/build_train.py (public training scenes) and by the hidden test's
asset builder (held-out scenes, private seeds).
"""

from __future__ import annotations

import time

import numpy as np

from data import scene_model as sm
from data import train_fields as tf

FULL = {
    "corr_train_views": 10,
    "corr_query_views": 8,
    "voxel_iters": 2000,
    "voxel_res": 48,
    "gs_num": 2000,
    "gs_iters": 3000,
    "nbv_init_views": 4,
    "nbv_candidates": 8,
    "nbv_eval_views": 8,
    "nbv_init_iters": 2000,
    "nbv_finetune_iters": 800,
}

SMOKE = dict(FULL, voxel_iters=60, gs_iters=60, gs_num=400, nbv_init_iters=40, nbv_finetune_iters=20,
             corr_query_views=3, nbv_candidates=3, nbv_eval_views=2)


def spec_arrays(field_type: str) -> dict[str, np.ndarray]:
    return {
        "field_type": np.array(field_type),
        "img_size": np.array(sm.IMG_SIZE),
        "focal": np.array(sm.focal_length()),
        "near": np.array(sm.NEAR),
        "far": np.array(sm.FAR),
        "n_samples": np.array(sm.N_SAMPLES),
        "bg_color": sm.BG_COLOR.copy(),
        "bg_semantic": np.zeros(sm.SEM_DIM),
    }


def _render_views(scene, poses, noise):
    rgbs, sems = [], []
    for i, c2w in enumerate(poses):
        gt = sm.render_gt(scene, c2w, (noise["noise_freq"][i], noise["noise_phase"][i], noise["noise_amp"][i]))
        rgbs.append(gt["rgb"])
        sems.append(gt["semantic"])
    return np.stack(rgbs), np.stack(sems)


def _psnr(a, b):
    return float(-10.0 * np.log10(np.mean((a - b) ** 2) + 1e-12))


def _model_psnr(field, scene, poses):
    vals = []
    for c2w in poses:
        vals.append(_psnr(sm.render_mean(field, c2w)["rgb"], sm.render_gt(scene, c2w)["rgb"]))
    return float(np.mean(vals))


def corr_poses(rng, cfg):
    k = cfg["corr_train_views"]
    offset = rng.uniform(0, 360)
    train = [
        sm.spherical_pose(offset + i * 360.0 / k + rng.uniform(-10, 10), rng.uniform(0, 55)) for i in range(k)
    ]
    query = [sm.spherical_pose(rng.uniform(0, 360), rng.uniform(-20, 70)) for _ in range(cfg["corr_query_views"])]
    return np.stack(train), np.stack(query)


def build_corr_scene(seed: int, cfg: dict) -> dict[str, np.ndarray]:
    """A correlation scene: both models trained on sparse views + query views."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    scene = sm.random_scene(rng)
    train_c2w, query_c2w = corr_poses(rng, cfg)
    train_noise = sm.random_sem_noise(rng, len(train_c2w))
    query_noise = sm.random_sem_noise(rng, len(query_c2w))
    imgs, sems = _render_views(scene, train_c2w, train_noise)
    voxel = tf.train_voxel(imgs, train_c2w, seed=seed, iters=cfg["voxel_iters"], res=cfg["voxel_res"])
    gauss = tf.train_gaussians(imgs, sems, train_c2w, seed=seed + 1,
                               init=tf.init_gaussians(cfg["gs_num"], seed + 2), iters=cfg["gs_iters"])
    out = {k: scene[k] for k in sm.SCENE_KEYS}
    out.update({f"voxel__{k}": v for k, v in voxel.items()})
    out.update({f"gaussian__{k}": v for k, v in gauss.items()})
    out["train_c2w"] = train_c2w
    out["query_c2w"] = query_c2w
    out.update({f"query_{k}": v for k, v in query_noise.items()})
    vf = dict(spec_arrays("voxel"), **voxel)
    gf = dict(spec_arrays("gaussian"), **gauss)
    out["diag_voxel_train_psnr"] = np.array(_model_psnr(vf, scene, train_c2w[:3]))
    out["diag_voxel_query_psnr"] = np.array(_model_psnr(vf, scene, query_c2w))
    out["diag_gaussian_train_psnr"] = np.array(_model_psnr(gf, scene, train_c2w[:3]))
    out["diag_gaussian_query_psnr"] = np.array(_model_psnr(gf, scene, query_c2w))
    out["diag_build_seconds"] = np.array(time.time() - t0)
    return out


def nbv_poses(rng, cfg):
    k0 = cfg["nbv_init_views"]
    a0 = rng.uniform(0, 360)
    init = [sm.spherical_pose(a0 + i * 25.0, rng.uniform(10, 40)) for i in range(k0)]
    m = cfg["nbv_candidates"]
    start = a0 + 12.5 * (k0 - 1)
    cands = [
        sm.spherical_pose(start + (c + rng.uniform(-0.3, 0.3)) * 360.0 / m, rng.uniform(-15, 60)) for c in range(m)
    ]
    perm = rng.permutation(m)
    cands = [cands[i] for i in perm]
    e = cfg["nbv_eval_views"]
    off = rng.uniform(0, 360)
    evals = [sm.spherical_pose(off + i * 360.0 / e, rng.uniform(0, 50)) for i in range(e)]
    return np.stack(init), np.stack(cands), np.stack(evals)


def build_nbv_scene(seed: int, cfg: dict) -> dict[str, np.ndarray]:
    """An NBV scene: a Gaussian model from a few clustered views, a candidate
    pool, and the PSNR on held-out evaluation views after adding each
    candidate and continuing training (the selection value table)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    scene = sm.random_scene(rng)
    init_c2w, cand_c2w, eval_c2w = nbv_poses(rng, cfg)
    init_noise = sm.random_sem_noise(rng, len(init_c2w))
    cand_noise = sm.random_sem_noise(rng, len(cand_c2w))
    imgs, sems = _render_views(scene, init_c2w, init_noise)
    cimgs, csems = _render_views(scene, cand_c2w, cand_noise)
    model0 = tf.train_gaussians(imgs, sems, init_c2w, seed=seed + 1,
                                init=tf.init_gaussians(cfg["gs_num"], seed + 2), iters=cfg["nbv_init_iters"])
    f0 = dict(spec_arrays("gaussian"), **model0)
    eval_gt = [sm.render_gt(scene, c2w)["rgb"] for c2w in eval_c2w]

    def eval_psnr(model):
        field = dict(spec_arrays("gaussian"), **model)
        return float(np.mean([_psnr(sm.render_mean(field, c2w)["rgb"], g) for c2w, g in zip(eval_c2w, eval_gt)]))

    table = []
    for c in range(len(cand_c2w)):
        views = np.concatenate([init_c2w, cand_c2w[c:c + 1]])
        vi = np.concatenate([imgs, cimgs[c:c + 1]])
        vs = np.concatenate([sems, csems[c:c + 1]])
        model = tf.train_gaussians(vi, vs, views, seed=seed + 3, init=model0, iters=cfg["nbv_finetune_iters"],
                                   lr_scale=0.5)
        table.append(eval_psnr(model))
    out = {k: scene[k] for k in sm.SCENE_KEYS}
    out.update({f"gaussian__{k}": v for k, v in model0.items()})
    out["train_c2w"] = init_c2w
    out["candidate_c2w"] = cand_c2w
    out["eval_c2w"] = eval_c2w
    out["nbv_psnr"] = np.array(table)
    out["diag_initial_psnr"] = np.array(eval_psnr(model0))
    _ = f0
    out["diag_build_seconds"] = np.array(time.time() - t0)
    return out
