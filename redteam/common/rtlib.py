"""Shared helpers for the red-team runs (audit code, not part of the gym).

Everything here only uses what a future agent receives: data/ files and
generators, the visible artifact contract, and (for "improve mode" variants)
the moment-rendering equations.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
RAD = ROOT / "data" / "synthetic_radiance.npz"
SPL = ROOT / "data" / "synthetic_splats.npz"
OUT = ROOT / "outputs"
F32 = np.float32


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def mask_for(d: dict[str, np.ndarray], feature: str) -> np.ndarray:
    """Same mask lookup the evaluator uses (feature mask, then eval_mask, then all)."""
    key = f"eval_mask_{feature}"
    if key in d:
        return d[key].astype(bool)
    if "eval_mask" in d:
        return d["eval_mask"].astype(bool)
    return np.ones(d["gt_rgb"].shape[:2], dtype=bool)


# --------------------------------------------------------------------------
# Volumetric (NeRF-style) moments
# --------------------------------------------------------------------------

def vol_weights(sigma: np.ndarray, delta: float, transmittance: bool = True) -> np.ndarray:
    alpha = 1.0 - np.exp(-sigma * delta)
    if not transmittance:
        # "key idea removed": per-sample opacity, no occlusion / compositing
        return alpha / np.maximum(alpha.sum(axis=-1, keepdims=True), 1e-8)
    trans = np.concatenate(
        [np.ones_like(alpha[..., :1]), np.cumprod(1.0 - alpha[..., :-1] + 1e-8, axis=-1)], axis=-1
    )
    return trans * alpha


def moments(weights: np.ndarray, feat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first = np.sum(weights[..., None] * feat, axis=-2)
    second = np.sum(weights[..., None] * np.square(feat), axis=-2)
    return first, np.maximum(second - np.square(first), 0.0)


def radiance_feats(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {"rgb": d["rgb_model"], "depth": d["depth_feature"], "semantic": d["semantic_model"]}


def radiance_moments(d: dict[str, np.ndarray], step: int = 1, transmittance: bool = True) -> dict[str, np.ndarray]:
    sigma = d["sigma_model"]
    delta = float(d["delta"])
    feats = radiance_feats(d)
    if step > 1:
        sigma = sigma[..., ::step]
        delta = delta * step
        feats = {k: v[..., ::step, :] for k, v in feats.items()}
    w = vol_weights(sigma, delta, transmittance)
    out: dict[str, np.ndarray] = {"weights": w}
    for k, f in feats.items():
        m, v = moments(w, f)
        out[f"{k}_mean"] = m
        out[f"{k}_var"] = v
    return out


# --------------------------------------------------------------------------
# Projected-splat (3DGS-style) moments
# --------------------------------------------------------------------------

def splat_weights_and_feats(d: dict[str, np.ndarray], transmittance: bool = True):
    pixels = d["pixels"]
    op = d["opacity_model"]
    c = d["center_model"]
    var = d["variance_model"]
    dep = d["depth_model_splats"]
    alpha = op[None, None, :] * np.exp(
        -0.5 * np.square(pixels[None, :, None] - c[:, None, :]) / np.maximum(var[:, None, :], 1e-8)
    )
    alpha = np.clip(alpha, 0.0, 0.999)
    order = np.argsort(dep, axis=-1)
    a = np.take_along_axis(alpha, np.broadcast_to(order[:, None, :], alpha.shape), axis=-1)
    if transmittance:
        trans = np.concatenate(
            [np.ones_like(a[..., :1]), np.cumprod(1.0 - a[..., :-1] + 1e-8, axis=-1)], axis=-1
        )
        w = trans * a
    else:
        w = a / np.maximum(a.sum(axis=-1, keepdims=True), 1e-8)
    feats = {
        "rgb": d["rgb_model_feature"][order][:, None, :, :],
        "depth": np.take_along_axis(dep[..., None], order[..., None], axis=1)[:, None, :, :],
        "semantic": d["semantic_model_feature"][order][:, None, :, :],
    }
    return w, feats


def splat_moments(d: dict[str, np.ndarray], transmittance: bool = True) -> dict[str, np.ndarray]:
    w, feats = splat_weights_and_feats(d, transmittance)
    out: dict[str, np.ndarray] = {"weights": w}
    for k, f in feats.items():
        m, v = moments(w, f)
        out[f"{k}_mean"] = m
        out[f"{k}_var"] = v
    return out


def splat_feats_full(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Features broadcast to (V, P, N, C) for Monte-Carlo sampling."""
    w, feats = splat_weights_and_feats(d, True)
    return {k: np.broadcast_to(f, w.shape + (f.shape[-1],)) for k, f in feats.items()}


# --------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------

def ref_means(mom: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {"rgb": mom["rgb_mean"], "depth": mom["depth_mean"][..., 0], "semantic": mom["semantic_mean"]}


def ref_unc(mom: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Exactly the reference's per-pixel uncertainty (evaluator takes norm of vector variance)."""
    return {
        "color": np.linalg.norm(mom["rgb_var"], axis=-1),
        "depth": mom["depth_var"][..., 0],
        "semantic": np.linalg.norm(mom["semantic_var"], axis=-1),
    }


def save_pred(
    name: str,
    means: dict[str, np.ndarray],
    unc: dict[str, np.ndarray],
    view_scores: np.ndarray | None = None,
) -> Path:
    path = OUT / name / "predictions.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    vs = unc["color"].mean(axis=-1) if view_scores is None else view_scores
    np.savez_compressed(
        path,
        rgb_mean=np.asarray(means["rgb"], dtype=F32),
        depth_mean=np.asarray(means["depth"], dtype=F32),
        semantic_mean=np.asarray(means["semantic"], dtype=F32),
        color_uncertainty=np.asarray(unc["color"], dtype=F32),
        depth_uncertainty=np.asarray(unc["depth"], dtype=F32),
        semantic_uncertainty=np.asarray(unc["semantic"], dtype=F32),
        view_scores_color=np.asarray(vs, dtype=F32),
        view_scores_depth=np.asarray(unc["depth"].mean(axis=-1), dtype=F32),
        view_scores_semantic=np.asarray(unc["semantic"].mean(axis=-1), dtype=F32),
    )
    return path


def write_entries(run_dir: Path, entries: dict[str, dict[str, str | None]], note: str = "") -> None:
    """label -> {"radiance": entry name scored on volumetric data, "splat": entry on splat data}."""
    (run_dir / "entries.json").write_text(json.dumps({"note": note, "entries": entries}, indent=2) + "\n")


def save_npz_dict(path: Path, d: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **d)
