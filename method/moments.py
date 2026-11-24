#!/usr/bin/env python3
"""Rendered higher-order moments of radiance fields ("These Magic Moments").

The standard render of a pixel is the expectation of the feature carried by
the particle the ray terminates on, with termination probability w_i given by
the compositing weights (NeRF: w_i = T_i (1 - exp(-sigma_i delta_i)), Eq. 5;
3DGS: w_i = alpha_i prod_{k<i}(1 - alpha_k), Eq. 7). The same weights give
every raw moment (Eq. 6 / Eq. 9):

    E[rho^j] = sum_i w_i rho_i^j  (+ T_final rho_bg^j for the background the
                                   renderer composites behind the scene)

and the variance Var[rho] = E[rho^2] - E[rho]^2 (Eq. 4) is the per-pixel
uncertainty. For vector features (RGB, semantic embeddings) the uncertainty is
the total variance, i.e. the sum of the per-channel variances.
"""

from __future__ import annotations

import numpy as np

from data import scene_model as sm


def transmittance_weights(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """w_i = T_i alpha_i with T_i = prod_{k<i} (1 - alpha_k); also T_final."""
    trans = np.cumprod(1.0 - alpha, axis=1)
    excl = np.concatenate([np.ones_like(alpha[:, :1]), trans[:, :-1]], axis=1)
    return excl * alpha, trans[:, -1]


def raw_moments(w: np.ndarray, t_final: np.ndarray, values: np.ndarray, bg: np.ndarray):
    """First and second raw moments of a per-sample feature.

    values: [P, N, C] (per-ray samples) or [N, C] (shared per-primitive values).
    bg: [C] background feature.
    """
    if values.ndim == 2:
        m1 = w @ values
        m2 = w @ (values * values)
    else:
        m1 = np.einsum("pn,pnc->pc", w, values)
        m2 = np.einsum("pn,pnc->pc", w, values * values)
    m1 = m1 + t_final[:, None] * bg[None, :]
    m2 = m2 + t_final[:, None] * (bg * bg)[None, :]
    return m1, m2


def variance(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    return np.maximum(m2 - m1 * m1, 0.0)


def view_moments(field: dict[str, np.ndarray], c2w: np.ndarray) -> dict[str, np.ndarray]:
    """Per-pixel mean and variance maps [H, W] of every rendered feature of one view."""
    size = int(field["img_size"])
    far = np.array([float(field["far"])])
    bg = np.asarray(field["bg_color"], dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    if str(field["field_type"]) == "voxel":
        s = sm.voxel_ray_samples(field, c2w, int(field["n_samples"]))
        w, t_final = transmittance_weights(sm.voxel_alpha(s))
        feats = {"color": (s["rgb"], bg), "depth": (s["t"][:, None], far)}
    else:
        proj = sm.gaussian_projection(field, c2w)
        w, t_final = transmittance_weights(proj["alpha"])
        idx = proj["index"]
        feats = {
            "color": (np.asarray(field["gs_rgb"], dtype=np.float64)[idx], bg),
            "depth": (proj["z"][:, None], far),
            "semantic": (np.asarray(field["gs_semantic"], dtype=np.float64)[idx],
                         np.asarray(field["bg_semantic"], dtype=np.float64)),
        }
    for name, (values, bgv) in feats.items():
        m1, m2 = raw_moments(w, t_final, values, bgv)
        out[f"{name}_mean"] = m1.reshape(size, size, -1)
        out[f"{name}_variance"] = variance(m1, m2).sum(axis=1).reshape(size, size)
    return out
