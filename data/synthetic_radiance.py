#!/usr/bin/env python3
"""Generate a controlled radiance-field uncertainty benchmark.

The benchmark stores per-ray samples from a ground-truth field and an imperfect
learned field. Method code must render moments from the learned samples; eval
compares those artifacts against held-out ground-truth renders.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _surface_color(world_x: np.ndarray, view: np.ndarray, surface: int) -> np.ndarray:
    if surface == 0:
        return np.stack(
            [
                0.72 + 0.18 * np.sin(2.8 * world_x),
                0.34 + 0.16 * np.cos(4.2 * world_x + 0.5 * view),
                0.20 + 0.15 * _sigmoid(3.0 * (world_x - 0.1)),
            ],
            axis=-1,
        )
    return np.stack(
        [
            0.16 + 0.20 * _sigmoid(-4.0 * world_x),
            0.56 + 0.18 * np.sin(3.5 * world_x - view),
            0.76 + 0.12 * np.cos(2.0 * world_x),
        ],
        axis=-1,
    )


def _field_samples(views: np.ndarray, pixels: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]:
    vv, uu, zz = np.meshgrid(views, pixels, z, indexing="ij")
    world_x = uu + 0.34 * vv

    z_front = 1.10 + 0.20 * np.sin(3.2 * world_x) + 0.10 * vv
    z_back = 2.05 + 0.16 * np.cos(2.5 * world_x - 0.3) - 0.07 * vv
    edge_ambiguity = _sigmoid(10.0 * (np.abs(world_x) - 0.32))
    view_ambiguity = _sigmoid(-5.0 * vv)
    ambiguity = edge_ambiguity * view_ambiguity

    sigma_front = 22.0 * np.exp(-0.5 * ((zz - z_front) / 0.045) ** 2)
    sigma_back = (1.0 + 30.0 * ambiguity) * np.exp(-0.5 * ((zz - z_back) / 0.060) ** 2)
    sigma_gt = sigma_front + sigma_back

    front_rgb = np.clip(
        np.stack(
            [
                0.78 + 0.05 * np.sin(2.0 * world_x),
                0.22 + 0.04 * np.cos(3.0 * vv),
                0.18 + 0.05 * np.sin(world_x + vv),
            ],
            axis=-1,
        ),
        0.0,
        1.0,
    )
    back_rgb = np.clip(
        np.stack(
            [
                0.12 + 0.05 * np.cos(2.0 * world_x),
                0.62 + 0.06 * np.sin(2.5 * world_x),
                0.86 + 0.04 * np.cos(vv),
            ],
            axis=-1,
        ),
        0.0,
        1.0,
    )
    mix = sigma_back / np.maximum(sigma_gt, 1e-8)
    rgb_gt = np.clip((1.0 - mix)[..., None] * front_rgb + mix[..., None] * back_rgb, 0.0, 1.0)

    # Imperfect learned field: broadens and slightly misplaces surfaces, with
    # feature estimates biased where sparse views leave front/back ambiguity.
    z_front_m = z_front + 0.020 * np.sin(5.0 * world_x + vv)
    z_back_m = z_back - 0.030 * np.cos(4.0 * world_x - 0.5 * vv)
    sigma_front_m = 18.0 * np.exp(-0.5 * ((zz - z_front_m) / 0.065) ** 2)
    sigma_back_m = (0.05 + 24.0 * ambiguity) * np.exp(-0.5 * ((zz - z_back_m) / (0.055 + 0.070 * ambiguity)) ** 2)
    sigma_model = sigma_front_m + sigma_back_m

    learned_mix = sigma_back_m / np.maximum(sigma_model, 1e-8)
    bias = 0.06 * ambiguity[..., None] * np.stack(
        [np.sin(5.5 * world_x), -np.cos(3.0 * world_x + vv), np.sin(2.0 * vv + world_x)],
        axis=-1,
    )
    rgb_model = np.clip((1.0 - learned_mix)[..., None] * front_rgb + learned_mix[..., None] * back_rgb + bias, 0.0, 1.0)

    front_sem = np.stack(
        [
            0.80 + 0.08 * np.sin(2.4 * world_x),
            0.12 + 0.05 * np.cos(2.0 * vv),
            0.20 + 0.06 * np.sin(world_x + vv),
            0.04 + 0.04 * _sigmoid(-world_x),
        ],
        axis=-1,
    )
    back_sem = np.stack(
        [
            0.10 + 0.04 * np.cos(1.7 * world_x),
            0.18 + 0.06 * np.sin(2.5 * vv),
            0.72 + 0.10 * _sigmoid(world_x),
            0.54 + 0.08 * np.cos(world_x - vv),
        ],
        axis=-1,
    )
    # Semantic labels include structured view-dependent feature noise, matching
    # the paper's observation that CLIP-LSeg features vary across viewpoints.
    semantic_noise = 0.42 * np.stack(
        [
            np.sin(6.0 * world_x + 1.3 * vv),
            np.cos(4.5 * world_x - 1.7 * vv),
            np.sin(3.0 * world_x + 2.2 * vv),
            np.cos(5.0 * world_x + 0.4 * vv),
        ],
        axis=-1,
    )
    semantic_gt = front_sem + semantic_noise
    semantic_bias = 0.02 * ambiguity[..., None] * np.stack(
        [np.cos(3.0 * world_x), np.sin(2.0 * world_x - vv), -np.cos(2.5 * vv), np.sin(world_x + 1.5 * vv)],
        axis=-1,
    )
    semantic_model = (1.0 - learned_mix)[..., None] * front_sem + learned_mix[..., None] * back_sem + semantic_bias

    depth_feature = np.broadcast_to(zz[..., None], rgb_model.shape[:-1] + (1,))
    delta = np.diff(z).mean().astype(np.float32)
    return {
        "sigma_gt": sigma_gt.astype(np.float32),
        "rgb_gt": rgb_gt.astype(np.float32),
        "sigma_model": sigma_model.astype(np.float32),
        "rgb_model": rgb_model.astype(np.float32),
        "semantic_gt": semantic_gt.astype(np.float32),
        "semantic_model": semantic_model.astype(np.float32),
        "depth_feature": depth_feature.astype(np.float32),
        "views": views.astype(np.float32),
        "pixels": pixels.astype(np.float32),
        "z": z.astype(np.float32),
        "delta": np.array(delta, dtype=np.float32),
        "eval_mask": (ambiguity.max(axis=-1) > 0.20),
        "eval_mask_semantic": np.ones_like(ambiguity.max(axis=-1), dtype=bool),
    }


def render_expected(sigma: np.ndarray, feature: np.ndarray, delta: float) -> np.ndarray:
    alpha = 1.0 - np.exp(-sigma * delta)
    trans = np.concatenate(
        [np.ones_like(alpha[..., :1]), np.cumprod(1.0 - alpha[..., :-1] + 1e-8, axis=-1)],
        axis=-1,
    )
    weights = trans * alpha
    return np.sum(weights[..., None] * feature, axis=-2)


def generate(output: Path, num_views: int = 9, num_pixels: int = 96, num_samples: int = 96) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    views = np.linspace(-1.0, 1.0, num_views, dtype=np.float32)
    pixels = np.linspace(-1.0, 1.0, num_pixels, dtype=np.float32)
    z = np.linspace(0.55, 2.75, num_samples, dtype=np.float32)
    samples = _field_samples(views, pixels, z)
    delta = float(samples["delta"])

    gt_rgb = render_expected(samples["sigma_gt"], samples["rgb_gt"], delta)
    gt_depth = render_expected(samples["sigma_gt"], samples["depth_feature"], delta)[..., 0]
    gt_semantic = render_expected(samples["sigma_gt"], samples["semantic_gt"], delta)

    np.savez_compressed(
        output,
        **samples,
        gt_rgb=gt_rgb.astype(np.float32),
        gt_depth=gt_depth.astype(np.float32),
        gt_semantic=gt_semantic.astype(np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic_radiance.npz")
    parser.add_argument("--num-views", type=int, default=9)
    parser.add_argument("--num-pixels", type=int, default=96)
    parser.add_argument("--num-samples", type=int, default=96)
    args = parser.parse_args()
    generate(Path(args.output), args.num_views, args.num_pixels, args.num_samples)


if __name__ == "__main__":
    main()
