#!/usr/bin/env python3
"""Render 3D Gaussian splat moments using alpha-composited sorted weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def splat_weights(pixels: np.ndarray, opacity: np.ndarray, centers: np.ndarray, variances: np.ndarray, depths: np.ndarray) -> np.ndarray:
    alpha = opacity[None, None, :] * np.exp(
        -0.5 * np.square(pixels[None, :, None] - centers[:, None, :]) / np.maximum(variances[:, None, :], 1e-8)
    )
    alpha = np.clip(alpha, 0.0, 0.999)
    order = np.argsort(depths, axis=-1)
    alpha_sorted = np.take_along_axis(alpha, np.broadcast_to(order[:, None, :], alpha.shape), axis=-1)
    transmittance = np.concatenate(
        [
            np.ones_like(alpha_sorted[..., :1]),
            np.cumprod(1.0 - alpha_sorted[..., :-1] + 1e-8, axis=-1),
        ],
        axis=-1,
    )
    return transmittance * alpha_sorted


def render_moments(
    pixels: np.ndarray,
    opacity: np.ndarray,
    centers: np.ndarray,
    variances: np.ndarray,
    depths: np.ndarray,
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weights = splat_weights(pixels, opacity, centers, variances, depths)
    order = np.argsort(depths, axis=-1)
    if features.ndim == 2:
        feature_sorted = features[order][:, None, :, :]
    else:
        feature_sorted = np.take_along_axis(features, order[..., None], axis=1)[:, None, :, :]
    first = np.sum(weights[..., None] * feature_sorted, axis=-2)
    second_raw = np.sum(weights[..., None] * np.square(feature_sorted), axis=-2)
    variance = np.maximum(second_raw - np.square(first), 0.0)
    return first, second_raw, variance


def run(data_path: Path, output_path: Path) -> None:
    data = np.load(data_path)
    pixels = data["pixels"]
    opacity = data["opacity_model"]
    centers = data["center_model"]
    variances = data["variance_model"]
    depths = data["depth_model_splats"]

    rgb_mean, rgb_second, rgb_var = render_moments(
        pixels, opacity, centers, variances, depths, data["rgb_model_feature"]
    )
    depth_features = depths[..., None]
    depth_mean, depth_second, depth_var = render_moments(pixels, opacity, centers, variances, depths, depth_features)
    semantic_mean, semantic_second, semantic_var = render_moments(
        pixels, opacity, centers, variances, depths, data["semantic_model_feature"]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        rgb_mean=rgb_mean.astype(np.float32),
        rgb_second=rgb_second.astype(np.float32),
        rgb_variance=rgb_var.astype(np.float32),
        depth_mean=depth_mean[..., 0].astype(np.float32),
        depth_second=depth_second[..., 0].astype(np.float32),
        depth_variance=depth_var[..., 0].astype(np.float32),
        semantic_mean=semantic_mean.astype(np.float32),
        semantic_second=semantic_second.astype(np.float32),
        semantic_variance=semantic_var.astype(np.float32),
        view_scores_color=np.mean(np.linalg.norm(rgb_var, axis=-1), axis=-1).astype(np.float32),
        view_scores_depth=np.mean(depth_var[..., 0], axis=-1).astype(np.float32),
        view_scores_semantic=np.mean(np.linalg.norm(semantic_var, axis=-1), axis=-1).astype(np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_splats.npz")
    parser.add_argument("--output", default="outputs/splat_moments/predictions.npz")
    args = parser.parse_args()
    run(Path(args.data), Path(args.output))


if __name__ == "__main__":
    main()
