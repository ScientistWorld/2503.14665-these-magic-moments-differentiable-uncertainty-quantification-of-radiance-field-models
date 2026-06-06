#!/usr/bin/env python3
"""Generate a controlled 3D Gaussian splat uncertainty benchmark.

The scene is intentionally small, but it preserves the paper's 3DGS rendering
case: projected Gaussian opacities are sorted by depth and alpha-composited.
Ground-truth splats contain an opaque front mode, while the learned splats leave
a conflicting rear mode visible in a subset of views.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def render_splats(
    pixels: np.ndarray,
    opacity: np.ndarray,
    centers: np.ndarray,
    variances: np.ndarray,
    depths: np.ndarray,
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Alpha-composite projected splats and return mean plus accumulated alpha."""
    alpha = opacity[None, None, :] * np.exp(
        -0.5 * np.square(pixels[None, :, None] - centers[:, None, :]) / np.maximum(variances[:, None, :], 1e-8)
    )
    alpha = np.clip(alpha, 0.0, 0.999)
    order = np.argsort(depths, axis=-1)
    order_pix = np.broadcast_to(order[:, None, :], alpha.shape)
    alpha_sorted = np.take_along_axis(alpha, order_pix, axis=-1)
    if features.ndim == 2:
        feature_sorted = features[order][:, None, :, :]
    else:
        feature_sorted = np.take_along_axis(features, order[..., None], axis=1)[:, None, :, :]
    transmittance = np.concatenate(
        [
            np.ones_like(alpha_sorted[..., :1]),
            np.cumprod(1.0 - alpha_sorted[..., :-1] + 1e-8, axis=-1),
        ],
        axis=-1,
    )
    weights = transmittance * alpha_sorted
    return np.sum(weights[..., None] * feature_sorted, axis=-2), np.sum(weights, axis=-1)


def _make_parameters(views: np.ndarray) -> dict[str, np.ndarray]:
    num_views = views.shape[0]
    ambiguity = _sigmoid(-5.0 * views)

    centers = np.zeros((num_views, 6), dtype=np.float32)
    front_track = -0.18 + 0.34 * views
    centers[:, 0] = front_track
    centers[:, 1] = front_track + 0.025 + 0.44 * _sigmoid(4.0 * views)
    centers[:, 2] = 0.48 - 0.20 * views
    centers[:, 3] = -0.62 + 0.12 * np.sin(2.0 * views)
    centers[:, 4] = 0.06 + 0.08 * np.cos(3.0 * views)
    centers[:, 5] = 0.78 - 0.05 * views

    center_gt = centers.copy()
    center_model = centers.copy()
    center_model[:, 0] += 0.015 * np.sin(3.0 * views)
    center_model[:, 1] += 0.015 * np.cos(2.0 * views)

    variance_gt = np.broadcast_to(np.array([0.0028, 0.0038, 0.0030, 0.0040, 0.0025, 0.0032], dtype=np.float32), centers.shape)
    variance_model = variance_gt.copy()
    variance_model[:, 0] = 0.0058
    variance_model[:, 1] = 0.0065 + 0.0040 * ambiguity
    variance_model[:, 4] = 0.0042

    depth_gt = np.broadcast_to(np.array([1.00, 1.78, 1.18, 1.36, 0.92, 1.55], dtype=np.float32), centers.shape).copy()
    depth_model = depth_gt.copy()
    depth_model[:, 0] += 0.025 * np.sin(views)
    depth_model[:, 1] -= 0.045 * ambiguity
    depth_model[:, 4] += 0.020 * np.cos(2.0 * views)

    opacity_gt = np.array([0.94, 0.25, 0.88, 0.84, 0.80, 0.72], dtype=np.float32)
    opacity_model = np.array([0.53, 0.78, 0.86, 0.80, 0.72, 0.70], dtype=np.float32)

    rgb_features = np.array(
        [
            [0.82, 0.19, 0.12],
            [0.10, 0.55, 0.86],
            [0.24, 0.74, 0.30],
            [0.90, 0.69, 0.18],
            [0.62, 0.23, 0.78],
            [0.18, 0.70, 0.72],
        ],
        dtype=np.float32,
    )
    semantic_features = np.array(
        [
            [0.88, 0.08, 0.06, 0.02],
            [0.08, 0.15, 0.80, 0.42],
            [0.12, 0.84, 0.10, 0.05],
            [0.78, 0.52, 0.08, 0.10],
            [0.28, 0.08, 0.66, 0.78],
            [0.10, 0.55, 0.58, 0.68],
        ],
        dtype=np.float32,
    )

    return {
        "opacity_gt": opacity_gt,
        "opacity_model": opacity_model,
        "center_gt": center_gt.astype(np.float32),
        "center_model": center_model.astype(np.float32),
        "variance_gt": variance_gt.astype(np.float32),
        "variance_model": variance_model.astype(np.float32),
        "depth_gt_splats": depth_gt.astype(np.float32),
        "depth_model_splats": depth_model.astype(np.float32),
        "rgb_gt_feature": rgb_features,
        "rgb_model_feature": rgb_features,
        "semantic_gt_feature": semantic_features,
        "semantic_model_feature": semantic_features,
    }


def generate(output: Path, num_views: int = 9, num_pixels: int = 128) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    views = np.linspace(-1.0, 1.0, num_views, dtype=np.float32)
    pixels = np.linspace(-1.0, 1.0, num_pixels, dtype=np.float32)
    params = _make_parameters(views)

    gt_rgb, gt_alpha = render_splats(
        pixels,
        params["opacity_gt"],
        params["center_gt"],
        params["variance_gt"],
        params["depth_gt_splats"],
        params["rgb_gt_feature"],
    )
    gt_depth, _ = render_splats(
        pixels,
        params["opacity_gt"],
        params["center_gt"],
        params["variance_gt"],
        params["depth_gt_splats"],
        params["depth_gt_splats"][..., None],
    )
    gt_semantic, _ = render_splats(
        pixels,
        params["opacity_gt"],
        params["center_gt"],
        params["variance_gt"],
        params["depth_gt_splats"],
        params["semantic_gt_feature"],
    )
    semantic_noise = 0.34 * np.stack(
        [
            np.sin(5.5 * pixels[None, :] + 1.7 * views[:, None]),
            np.cos(4.0 * pixels[None, :] - 2.1 * views[:, None]),
            np.sin(3.2 * pixels[None, :] + 0.8 * views[:, None]),
            np.cos(6.4 * pixels[None, :] - 0.3 * views[:, None]),
        ],
        axis=-1,
    )
    gt_semantic = gt_semantic + semantic_noise.astype(np.float32)

    model_alpha = render_splats(
        pixels,
        params["opacity_model"],
        params["center_model"],
        params["variance_model"],
        params["depth_model_splats"],
        params["rgb_model_feature"],
    )[1]

    np.savez_compressed(
        output,
        views=views,
        pixels=pixels,
        eval_mask=((gt_alpha > 0.05) | (model_alpha > 0.05)),
        eval_mask_color=(
            (_sigmoid(-5.0 * views)[:, None] > 0.25)
            & (np.abs(pixels[None, :] - params["center_model"][:, 0:1]) < 0.18)
        ),
        eval_mask_semantic=((gt_alpha > 0.03) | (model_alpha > 0.03)),
        gt_rgb=gt_rgb.astype(np.float32),
        gt_depth=gt_depth[..., 0].astype(np.float32),
        gt_semantic=gt_semantic.astype(np.float32),
        **params,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic_splats.npz")
    parser.add_argument("--num-views", type=int, default=9)
    parser.add_argument("--num-pixels", type=int, default=128)
    args = parser.parse_args()
    generate(Path(args.output), args.num_views, args.num_pixels)


if __name__ == "__main__":
    main()
