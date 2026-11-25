#!/usr/bin/env python3
"""Fit the 'v_calib' variant on the public training scenes only.

A per-experiment linear map from moment-derived per-pixel features (variance,
std, depth std, opacity, termination entropy, surface-conditional std) to the
rendering error, fitted by least squares on the training scenes' query views.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

from data import scene_model as sm
from redteam.hardening.variants import _calib_design, view_features

COEF = {"pearson": 1.0, "spearman": 0.7, "kendall": 0.7}


def _image_metrics(u, e):
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    e = np.asarray(e, dtype=np.float64).reshape(-1)
    if u.size < 2 or np.ptp(u) == 0 or np.ptp(e) == 0:
        return {"pearson": 0.0, "spearman": 0.0, "kendall": 0.0}
    k = stats.kendalltau(u, e)[0]
    return {"pearson": float(np.corrcoef(u, e)[0, 1]),
            "spearman": float(np.corrcoef(stats.rankdata(u), stats.rankdata(e))[0, 1]),
            "kendall": float(k) if np.isfinite(k) else 0.0}

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    rows: dict[str, list[np.ndarray]] = {}
    targets: dict[str, list[np.ndarray]] = {}
    images: dict[str, list[tuple]] = {}
    for path in sorted((ROOT / "data" / "assets" / "train").glob("corr_*.npz")):
        with np.load(path) as f:
            asset = {k: np.array(f[k]) for k in f.files}
        scene = {k: asset[k] for k in sm.SCENE_KEYS}
        for field_type in ("voxel", "gaussian"):
            field = {
                "field_type": np.array(field_type), "img_size": np.array(sm.IMG_SIZE),
                "focal": np.array(sm.focal_length()), "near": np.array(sm.NEAR), "far": np.array(sm.FAR),
                "n_samples": np.array(sm.N_SAMPLES), "bg_color": sm.BG_COLOR.copy(),
                "bg_semantic": np.zeros(sm.SEM_DIM),
            }
            field.update({k.split("__", 1)[1]: v for k, v in asset.items() if k.startswith(f"{field_type}__")})
            for q, c2w in enumerate(asset["query_c2w"]):
                noise = (asset["query_noise_freq"][q], asset["query_noise_phase"][q], asset["query_noise_amp"][q])
                gt = sm.render_gt(scene, c2w, noise)
                pred = sm.render_mean(field, c2w)
                feats = view_features(field, c2w)
                errs = {"color": np.linalg.norm(pred["rgb"] - gt["rgb"], axis=-1),
                        "depth": np.abs(pred["depth"] - gt["depth"])}
                if field_type == "gaussian":
                    errs["semantic"] = np.linalg.norm(pred["semantic"] - gt["semantic"], axis=-1)
                mask = ndimage.binary_dilation(gt["hit"] | (pred["acc"] > 0.05), iterations=2)
                for feature, err in errs.items():
                    key = f"{field_type}:{feature}"
                    rows.setdefault(key, []).append(_calib_design(feats, feature).reshape(-1, 7))
                    targets.setdefault(key, []).append(err.reshape(-1))
                    region = gt["hit"] if feature == "semantic" else mask
                    images.setdefault(key, []).append((_calib_design(feats, feature), feats[f"{feature}_var"], err, region))
    calib = {}
    for key in rows:
        x = np.concatenate(rows[key])
        y = np.concatenate(targets[key])
        scale = np.maximum(np.abs(x).max(axis=0), 1e-12)
        beta, *_ = np.linalg.lstsq(x / scale, y, rcond=None)
        calib[key] = (beta / scale).tolist()
        print(key, np.round(calib[key], 4).tolist())
    # Train-only model selection: keep the calibrated map for an experiment only
    # if it beats the plain variance on the training scenes' composite score.
    select = {}
    for key, imgs in images.items():
        beta = np.asarray(calib[key])
        comp = {"calib": 0.0, "variance": 0.0}
        for design, var, err, mask in imgs:
            for name, u in (("calib", design @ beta), ("variance", var)):
                vals = _image_metrics(u[mask], err[mask])
                comp[name] += sum(COEF[m] * vals[m] for m in COEF) / len(imgs)
        select[key] = bool(comp["calib"] > comp["variance"])
        print(f"{key}: train composite calib {comp['calib']:.3f} vs variance {comp['variance']:.3f} -> "
              f"{'calib' if select[key] else 'variance'}")
    calib["_select"] = select
    (Path(__file__).resolve().parent / "calib.json").write_text(json.dumps(calib, indent=2) + "\n")


if __name__ == "__main__":
    main()
