#!/usr/bin/env python3
"""Helpers for working with the public training scenes (data/assets/train).

    from data import assets
    scene = assets.load("data/assets/train/corr_1000.npz")
    field = assets.method_input(scene, "gaussian")      # what a method receives
    gt = assets.query_ground_truth(scene)               # colour/depth/semantic of the query views
    err = assets.query_errors(scene, "gaussian")        # per-pixel errors the evaluators score against

Ground truth exists for the training scenes only; the hidden test's scenes
are never exposed to methods.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from data import scene_model as sm


def load(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: np.array(f[k]) for k in f.files}


def spec(field_type: str) -> dict[str, np.ndarray]:
    return {
        "field_type": np.array(field_type), "img_size": np.array(sm.IMG_SIZE),
        "focal": np.array(sm.focal_length()), "near": np.array(sm.NEAR), "far": np.array(sm.FAR),
        "n_samples": np.array(sm.N_SAMPLES), "bg_color": sm.BG_COLOR.copy(), "bg_semantic": np.zeros(sm.SEM_DIM),
    }


def method_input(asset: dict[str, np.ndarray], field_type: str = "gaussian") -> dict[str, np.ndarray]:
    """The input dict a method receives for this scene and model type."""
    field = spec(field_type)
    prefix = f"{field_type}__"
    field.update({k[len(prefix):]: v for k, v in asset.items() if k.startswith(prefix)})
    field["train_c2w"] = asset["train_c2w"]
    if "candidate_c2w" in asset:
        field["task"] = np.array("nbv")
        field["candidate_c2w"] = asset["candidate_c2w"]
    else:
        field["task"] = np.array("correlation")
        field["query_c2w"] = asset["query_c2w"]
    return field


def query_ground_truth(asset: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    scene = {k: asset[k] for k in sm.SCENE_KEYS}
    views = []
    for q, c2w in enumerate(asset["query_c2w"]):
        noise = (asset["query_noise_freq"][q], asset["query_noise_phase"][q], asset["query_noise_amp"][q])
        views.append(sm.render_gt(scene, c2w, noise))
    return {k: np.stack([v[k] for v in views]) for k in views[0]}


def query_errors(asset: dict[str, np.ndarray], field_type: str) -> dict[str, np.ndarray]:
    """Per-pixel errors of the model's standard render on the query views."""
    field = method_input(asset, field_type)
    gt = query_ground_truth(asset)
    out: dict[str, list[np.ndarray]] = {}
    for q, c2w in enumerate(asset["query_c2w"]):
        pred = sm.render_mean(field, c2w)
        out.setdefault("color", []).append(np.linalg.norm(pred["rgb"] - gt["rgb"][q], axis=-1))
        out.setdefault("depth", []).append(np.abs(pred["depth"] - gt["depth"][q]))
        if "semantic" in pred:
            out.setdefault("semantic", []).append(np.linalg.norm(pred["semantic"] - gt["semantic"][q], axis=-1))
    return {k: np.stack(v) for k, v in out.items()}
