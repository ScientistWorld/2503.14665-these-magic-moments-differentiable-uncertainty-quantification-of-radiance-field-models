#!/usr/bin/env python3
"""Check that the torch training renderers and the numpy model renderer agree
(axis conventions, compositing, background) and that the evaluators' copies of
the model definition are verbatim."""

from __future__ import annotations

import filecmp
from pathlib import Path

import numpy as np
import torch

from data import scene_model as sm
from data import train_fields as tf

ROOT = Path(__file__).resolve().parents[2]


def _logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def main() -> None:
    for copy in ("eval/train/scene_model.py", "eval/test/scene_model.py"):
        same = filecmp.cmp(ROOT / "data" / "scene_model.py", ROOT / copy, shallow=False)
        print(f"{copy} identical to data/scene_model.py: {same}")
        assert same
    path = sorted((ROOT / "data" / "assets" / "train").glob("corr_*.npz"))[0]
    with np.load(path) as f:
        asset = {k: np.array(f[k]) for k in f.files}
    dev = torch.device("cpu")
    c2w = asset["query_c2w"][0]
    spec = {"img_size": np.array(sm.IMG_SIZE), "focal": np.array(sm.focal_length()), "near": np.array(sm.NEAR),
            "far": np.array(sm.FAR), "n_samples": np.array(sm.N_SAMPLES), "bg_color": sm.BG_COLOR.copy(),
            "bg_semantic": np.zeros(sm.SEM_DIM)}

    g = dict(spec, field_type=np.array("gaussian"),
             **{k.split("__", 1)[1]: v for k, v in asset.items() if k.startswith("gaussian__")})
    ref = sm.render_mean(g, c2w)
    p = {
        "means": torch.tensor(g["gs_means"], dtype=torch.float64),
        "log_scales": torch.tensor(np.log(g["gs_scales"]), dtype=torch.float64),
        "quats": torch.tensor(g["gs_quats"], dtype=torch.float64),
        "opacity_logits": torch.tensor(_logit(g["gs_opacities"].astype(np.float64)), dtype=torch.float64),
        "rgb_logits": torch.tensor(_logit(g["gs_rgb"].astype(np.float64)), dtype=torch.float64),
        "semantic": torch.tensor(g["gs_semantic"], dtype=torch.float64),
        "_bg": torch.tensor(sm.BG_COLOR, dtype=torch.float64),
        "_bg_sem": torch.zeros(sm.SEM_DIM, dtype=torch.float64),
    }
    rows, cols = np.meshgrid(np.arange(sm.IMG_SIZE) + 0.5, np.arange(sm.IMG_SIZE) + 0.5, indexing="ij")
    pix = torch.tensor(np.stack([cols.reshape(-1), rows.reshape(-1)], -1), dtype=torch.float64)
    with torch.no_grad():
        out = tf.render_gaussians_t(p, torch.tensor(c2w, dtype=torch.float64), pix)
    d_rgb = np.abs(out["rgb"].numpy().reshape(ref["rgb"].shape) - ref["rgb"]).max()
    d_sem = np.abs(out["semantic"].numpy().reshape(ref["semantic"].shape) - ref["semantic"]).max()
    print(f"gaussian torch vs numpy render: max |rgb diff| {d_rgb:.2e}, max |sem diff| {d_sem:.2e}")
    assert d_rgb < 1e-3 and d_sem < 1e-3

    v = dict(spec, field_type=np.array("voxel"),
             **{k.split("__", 1)[1]: v for k, v in asset.items() if k.startswith("voxel__")})
    ref = sm.render_mean(v, c2w)
    sig = np.asarray(v["voxel_sigma"], dtype=np.float64)
    rgb = np.asarray(v["voxel_rgb"], dtype=np.float64) / 255.0
    raw_sigma = torch.tensor(np.log(np.maximum(sig, 1e-12)), dtype=torch.float64)[None, None].permute(0, 1, 4, 3, 2)
    raw_rgb = torch.tensor(_logit(rgb), dtype=torch.float64).permute(3, 2, 1, 0)[None]
    o, d = sm.pixel_rays(c2w)
    with torch.no_grad():
        pred = tf._voxel_render_rays(raw_sigma, raw_rgb, torch.tensor(o), torch.tensor(d), sm.NEAR, sm.FAR,
                                     sm.N_SAMPLES, -sm.BBOX, sm.BBOX, torch.tensor(sm.BG_COLOR), False, None)
    d_vox = np.abs(pred.numpy().reshape(ref["rgb"].shape) - ref["rgb"]).max()
    print(f"voxel torch vs numpy render: max |rgb diff| {d_vox:.2e}")
    assert d_vox < 1e-3
    print("consistency OK")


if __name__ == "__main__":
    main()
