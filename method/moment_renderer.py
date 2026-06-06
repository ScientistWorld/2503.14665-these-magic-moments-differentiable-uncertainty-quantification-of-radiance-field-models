#!/usr/bin/env python3
"""Render first and second moments using the paper's transmittance weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def alpha_weights(sigma: np.ndarray, delta: float) -> np.ndarray:
    alpha = 1.0 - np.exp(-sigma * delta)
    transmittance = np.concatenate(
        [np.ones_like(alpha[..., :1]), np.cumprod(1.0 - alpha[..., :-1] + 1e-8, axis=-1)],
        axis=-1,
    )
    return transmittance * alpha


def render_moments(sigma: np.ndarray, feature: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weights = alpha_weights(sigma, delta)
    first = np.sum(weights[..., None] * feature, axis=-2)
    second_raw = np.sum(weights[..., None] * np.square(feature), axis=-2)
    variance = np.maximum(second_raw - np.square(first), 0.0)
    return first, second_raw, variance


def run(data_path: Path, output_path: Path) -> None:
    data = np.load(data_path)
    delta = float(data["delta"])
    rgb_mean, rgb_second, rgb_var = render_moments(data["sigma_model"], data["rgb_model"], delta)
    depth_mean, depth_second, depth_var = render_moments(data["sigma_model"], data["depth_feature"], delta)
    semantic_mean, semantic_second, semantic_var = render_moments(
        data["sigma_model"], data["semantic_model"], delta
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
    parser.add_argument("--data", default="data/synthetic_radiance.npz")
    parser.add_argument("--output", default="outputs/magic_moments/predictions.npz")
    args = parser.parse_args()
    run(Path(args.data), Path(args.output))


if __name__ == "__main__":
    main()
