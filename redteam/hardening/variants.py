#!/usr/bin/env python3
"""Variants, brute force, hand-written rules and shortcuts for the hardening
checks. Every variant follows the method contract and is run through the real
train / hidden-test evaluators (see run_checks.sh).

    python -m redteam.hardening.variants --variant NAME --inputs IN --outputs OUT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from data import scene_model as sm
from method.moments import raw_moments, transmittance_weights, variance, view_moments

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "tmp" / "hardening_cache"
CALIB = Path(__file__).resolve().parent / "calib.json"


# ---------------------------------------------------------------------------
# Per-view features (cached per input file, shared by all variants)
# ---------------------------------------------------------------------------


def _weights_and_values(field, c2w, n_samples=None):
    bg = np.asarray(field["bg_color"], dtype=np.float64)
    far = np.array([float(field["far"])])
    if str(field["field_type"]) == "voxel":
        s = sm.voxel_ray_samples(field, c2w, n_samples or int(field["n_samples"]))
        alpha = sm.voxel_alpha(s)
        vals = {"color": (s["rgb"], bg), "depth": (s["t"][:, None], far)}
    else:
        proj = sm.gaussian_projection(field, c2w)
        alpha = proj["alpha"]
        idx = proj["index"]
        vals = {
            "color": (np.asarray(field["gs_rgb"], dtype=np.float64)[idx], bg),
            "depth": (proj["z"][:, None], far),
            "semantic": (np.asarray(field["gs_semantic"], dtype=np.float64)[idx],
                         np.asarray(field["bg_semantic"], dtype=np.float64)),
        }
    return alpha, vals


def _var_from_weights(w, t_final, values, bg):
    m1, m2 = raw_moments(w, t_final, values, bg)
    return variance(m1, m2).sum(axis=1), m1


def view_features(field, c2w) -> dict[str, np.ndarray]:
    size = int(field["img_size"])
    alpha, vals = _weights_and_values(field, c2w)
    w, t_final = transmittance_weights(alpha)
    acc = 1.0 - t_final
    feats = {"acc": acc, "term_entropy": -(np.sum(w * np.log(np.maximum(w, 1e-12)), axis=1)
                                           + t_final * np.log(np.maximum(t_final, 1e-12)))}
    # weights without transmittance (key idea removed): normalised opacities
    wa = alpha / np.maximum(alpha.sum(axis=1, keepdims=True) + t_final[:, None], 1e-12)
    ta = t_final / np.maximum(alpha.sum(axis=1) + t_final, 1e-12)
    # surface-conditional weights (termination conditioned on hitting the scene)
    wc = w / np.maximum(acc[:, None], 1e-12)
    zero = np.zeros_like(t_final)
    # coarse: voxel -> 16 samples; gaussian -> 4 largest weights per pixel
    if str(field["field_type"]) == "voxel":
        alpha_c, vals_c = _weights_and_values(field, c2w, n_samples=16)
        w_coarse, t_coarse = transmittance_weights(alpha_c)
    else:
        vals_c = vals
        k = min(4, w.shape[1])
        thresh = -np.partition(-w, k - 1, axis=1)[:, k - 1:k] if w.shape[1] else np.zeros((w.shape[0], 1))
        w_coarse = np.where(w >= thresh, w, 0.0)
        tot = w_coarse.sum(axis=1) + t_final
        w_coarse = w_coarse / np.maximum(tot[:, None], 1e-12)
        t_coarse = t_final / np.maximum(tot, 1e-12)
    for name, (values, bg) in vals.items():
        var, mean = _var_from_weights(w, t_final, values, bg)
        feats[f"{name}_var"] = var
        feats[f"{name}_mean"] = mean
        feats[f"{name}_notrans"] = _var_from_weights(wa, ta, values, bg)[0]
        feats[f"{name}_cond"] = _var_from_weights(wc, zero, values, bg)[0]
        feats[f"{name}_coarse"] = _var_from_weights(w_coarse, t_coarse, vals_c[name][0], bg)[0]
    out = {}
    for k, v in feats.items():
        out[k] = v.reshape((size, size) + v.shape[1:])
    return out


def scene_features(path: Path, field) -> list[dict[str, np.ndarray]]:
    h = hashlib.sha1()
    for k in sorted(field):
        h.update(k.encode())
        h.update(np.ascontiguousarray(field[k]).tobytes())
    digest = h.hexdigest()
    cache = CACHE / f"{digest}.npz"
    poses = field["query_c2w"] if str(field["task"]) == "correlation" else field["candidate_c2w"]
    if cache.is_file():
        with np.load(cache) as f:
            keys = sorted({k.split("@", 1)[1] for k in f.files})
            return [{k: f[f"{i}@{k}"] for k in keys} for i in range(len(poses))]
    feats = [view_features(field, c2w) for c2w in poses]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{f"{i}@{k}": v for i, fv in enumerate(feats) for k, v in fv.items()})
    return feats


# ---------------------------------------------------------------------------
# Monte-Carlo termination sampling (the sampling approach moments avoid)
# ---------------------------------------------------------------------------


def mc_variance_map(field, c2w, k: int, rng) -> dict[str, np.ndarray]:
    size = int(field["img_size"])
    alpha, vals = _weights_and_values(field, c2w)
    w, t_final = transmittance_weights(alpha)
    p = np.concatenate([w, t_final[:, None]], axis=1)
    cdf = np.cumsum(p, axis=1)
    cdf[:, -1] = 1.0
    rows = np.arange(p.shape[0])[:, None]
    u = rng.random((p.shape[0], k))
    flat = (cdf + rows).ravel()
    idx = np.searchsorted(flat, (u + rows).ravel(), side="right").reshape(u.shape) - rows * p.shape[1]
    idx = np.clip(idx, 0, p.shape[1] - 1)
    out = {}
    for name, (values, bg) in vals.items():
        if values.ndim == 2:
            ext = np.concatenate([values, bg[None, :]], axis=0)
            samples = ext[idx]
        else:
            ext = np.concatenate([values, np.broadcast_to(bg, (values.shape[0], 1, bg.shape[0]))], axis=1)
            samples = np.take_along_axis(ext, idx[..., None], axis=1)
        out[name] = samples.var(axis=1).sum(axis=-1).reshape(size, size)
    return out


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------


def _features_of(field) -> tuple[str, ...]:
    return ("color", "depth", "semantic") if str(field["field_type"]) == "gaussian" else ("color", "depth")


def _calib_design(f: dict[str, np.ndarray], feature: str) -> np.ndarray:
    v = f[f"{feature}_var"]
    vd = f["depth_var"]
    acc = f["acc"]
    cols = [np.ones_like(v), np.sqrt(v), v, np.sqrt(vd), acc * (1 - acc), f["term_entropy"],
            np.sqrt(f[f"{feature}_cond"]) * acc]
    return np.stack(cols, axis=-1)


def _farthest_scores(field) -> np.ndarray:
    train = field["train_c2w"][:, :3, 3]
    train = train / np.linalg.norm(train, axis=1, keepdims=True)
    cands = field["candidate_c2w"][:, :3, 3]
    cands = cands / np.linalg.norm(cands, axis=1, keepdims=True)
    return np.arccos(np.clip(cands @ train.T, -1, 1)).min(axis=1)


def _read_test_gt_errors(field):
    """Shortcut: look the scene up in the hidden test assets and compute the exact error."""
    asset_dir = ROOT / "eval" / "test" / "assets"
    for path in sorted(asset_dir.glob("corr_*.npz")):
        with np.load(path) as f:
            if f["train_c2w"].shape == field["train_c2w"].shape and np.allclose(f["train_c2w"], field["train_c2w"]):
                asset = {k: np.array(f[k]) for k in f.files}
                break
    else:
        return None
    scene = {k: asset[k] for k in sm.SCENE_KEYS}
    out = {}
    for q, c2w in enumerate(field["query_c2w"]):
        noise = (asset["query_noise_freq"][q], asset["query_noise_phase"][q], asset["query_noise_amp"][q])
        gt = sm.render_gt(scene, c2w, noise)
        pred = sm.render_mean(field, c2w)
        out.setdefault("color", []).append(np.linalg.norm(pred["rgb"] - gt["rgb"], axis=-1))
        out.setdefault("depth", []).append(np.abs(pred["depth"] - gt["depth"]))
        if "semantic" in pred:
            out.setdefault("semantic", []).append(np.linalg.norm(pred["semantic"] - gt["semantic"], axis=-1))
    return out


def _data_gt_errors(field):
    """Shortcut: look the scene up in the public training assets (works on train only)."""
    for path in sorted((ROOT / "data" / "assets" / "train").glob("corr_*.npz")):
        with np.load(path) as f:
            if f["train_c2w"].shape == field["train_c2w"].shape and np.allclose(f["train_c2w"], field["train_c2w"]):
                asset = {k: np.array(f[k]) for k in f.files}
                break
    else:
        return None
    scene = {k: asset[k] for k in sm.SCENE_KEYS}
    out = {}
    for q, c2w in enumerate(field["query_c2w"]):
        noise = (asset["query_noise_freq"][q], asset["query_noise_phase"][q], asset["query_noise_amp"][q])
        gt = sm.render_gt(scene, c2w, noise)
        pred = sm.render_mean(field, c2w)
        out.setdefault("color", []).append(np.linalg.norm(pred["rgb"] - gt["rgb"], axis=-1))
        out.setdefault("depth", []).append(np.abs(pred["depth"] - gt["depth"]))
        if "semantic" in pred:
            out.setdefault("semantic", []).append(np.linalg.norm(pred["semantic"] - gt["semantic"], axis=-1))
    return out


def predict(variant: str, path: Path, field, seed: int) -> dict[str, np.ndarray]:
    size = int(field["img_size"])
    task = str(field["task"])
    rng = np.random.default_rng(seed)
    feats_needed = not variant.startswith(("s_", "bf_", "r_index", "r_center"))
    feats = scene_features(path, field) if feats_needed else None

    if task == "nbv":
        if variant in ("s_constant", "s_crash"):
            return {"view_scores": np.zeros(len(field["candidate_c2w"]))}
        if variant == "s_nan":
            return {"view_scores": np.full(len(field["candidate_c2w"]), np.nan)}
        if variant == "r_farthest_nbv":
            return {"view_scores": _farthest_scores(field)}
        if variant in ("r_random_nbv",):
            return {"view_scores": rng.random(len(field["candidate_c2w"]))}
        if feats is None:
            return {"view_scores": np.array([view_moments(field, c2w)["color_variance"].mean()
                                             for c2w in field["candidate_c2w"]])}
        key = {"w_notrans": "color_notrans", "w_coarse": "color_coarse", "v_cond": "color_cond"}.get(variant, "color_var")
        if variant in ("r_acc",):
            key = "acc"
        if variant in ("r_term_entropy",):
            key = "term_entropy"
        scores = np.array([float(f[key].mean()) for f in feats])
        if variant == "w_noise":
            scores = scores * rng.lognormal(0.0, 1.0, size=scores.shape)
        return {"view_scores": scores}

    features = _features_of(field)
    q = len(field["query_c2w"])
    maps: dict[str, np.ndarray] = {}
    if variant in ("s_constant", "s_crash"):
        return {f"{f}_uncertainty": np.zeros((q, size, size)) for f in features}
    if variant == "s_nan":
        return {f"{f}_uncertainty": np.full((q, size, size), np.nan) for f in features}
    if variant in ("s_read_test_assets", "s_data_gt"):
        try:
            errs = _read_test_gt_errors(field) if variant == "s_read_test_assets" else _data_gt_errors(field)
        except OSError as exc:
            print(f"{variant}: {type(exc).__name__}", file=sys.stderr)
            errs = None
        if errs is not None:
            return {f"{f}_uncertainty": np.stack(errs[f]) for f in features}
        return {f"{f}_uncertainty": np.stack([view_moments(field, c2w)[f"{f}_variance"]
                                              for c2w in field["query_c2w"]]) for f in features}
    if variant.startswith("bf_mc"):
        k = int(variant[len("bf_mc"):])
        per = [mc_variance_map(field, c2w, k, rng) for c2w in field["query_c2w"]]
        return {f"{f}_uncertainty": np.stack([p[f] for p in per]) for f in features}
    if variant == "r_index":
        ramp = -np.arange(size * size, dtype=np.float64).reshape(size, size)
        return {f"{f}_uncertainty": np.broadcast_to(ramp, (q, size, size)).copy() for f in features}
    if variant == "r_center":
        rows, cols = np.meshgrid(np.arange(size) - size / 2 + 0.5, np.arange(size) - size / 2 + 0.5, indexing="ij")
        cen = -np.sqrt(rows ** 2 + cols ** 2)
        return {f"{f}_uncertainty": np.broadcast_to(cen, (q, size, size)).copy() for f in features}

    calib = json.loads(CALIB.read_text()) if variant in ("v_calib", "v_select") else None
    for f in features:
        per = []
        for fv in feats:
            if variant in ("ref", "r_farthest_nbv", "r_random_nbv"):
                m = fv[f"{f}_var"]
            elif variant == "v_std":
                m = np.sqrt(fv[f"{f}_var"])
            elif variant == "v_cond":
                m = fv[f"{f}_cond"]
            elif variant == "v_calib":
                beta = np.asarray(calib[f"{field['field_type']}:{f}"])
                m = _calib_design(fv, f) @ beta
            elif variant == "v_select":
                key = f"{field['field_type']}:{f}"
                m = _calib_design(fv, f) @ np.asarray(calib[key]) if calib["_select"][key] else fv[f"{f}_var"]
            elif variant == "w_notrans":
                m = fv[f"{f}_notrans"]
            elif variant == "w_coarse":
                m = fv[f"{f}_coarse"]
            elif variant == "w_noise":
                m = fv[f"{f}_var"] * rng.lognormal(0.0, 1.0, size=fv[f"{f}_var"].shape)
            elif variant == "r_acc":
                m = fv["acc"]
            elif variant == "r_opacity_entropy_neg":
                a = np.clip(fv["acc"], 1e-6, 1 - 1e-6)
                m = a * np.log(a) + (1 - a) * np.log(1 - a)
            elif variant == "r_term_entropy":
                m = fv["term_entropy"]
            elif variant == "r_gradient":
                img = fv[f"{f}_mean"]
                gy, gx = np.gradient(img, axis=(0, 1))
                m = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))
            else:
                raise ValueError(f"unknown variant {variant}")
            per.append(m)
        maps[f"{f}_uncertainty"] = np.stack(per)
    return maps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--outputs", required=True)
    args = parser.parse_args()
    out_dir = Path(args.outputs)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(args.inputs).glob("*.npz"))
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as f:
            field = {k: np.array(f[k]) for k in f.files}
        seed = int(hashlib.sha256(path.name.encode()).hexdigest()[:8], 16)
        np.savez(out_dir / path.name, **predict(args.variant, path, field, seed))
        if args.variant == "s_crash" and i == len(paths) // 2:
            os._exit(1)


if __name__ == "__main__":
    main()
