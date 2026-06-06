#!/usr/bin/env python3
"""Simple non-moment uncertainty baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def run(data_path: Path, output_path: Path, name: str) -> None:
    data = np.load(data_path)
    sigma = data["sigma_model"]
    delta = float(data["delta"])
    alpha = 1.0 - np.exp(-sigma * delta)
    opacity = 1.0 - np.prod(1.0 - alpha + 1e-8, axis=-1)
    entropy = -(opacity * np.log(opacity + 1e-8) + (1.0 - opacity) * np.log(1.0 - opacity + 1e-8))

    rng = np.random.default_rng(17)
    if name == "random":
        color_unc = rng.random(opacity.shape, dtype=np.float32)
        depth_unc = rng.random(opacity.shape, dtype=np.float32)
        semantic_unc = rng.random(opacity.shape, dtype=np.float32)
    elif name == "opacity_entropy":
        color_unc = entropy.astype(np.float32)
        depth_unc = entropy.astype(np.float32)
        semantic_unc = entropy.astype(np.float32)
    else:
        raise ValueError(f"unknown baseline: {name}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        color_uncertainty=color_unc,
        depth_uncertainty=depth_unc,
        semantic_uncertainty=semantic_unc,
        view_scores_color=np.mean(color_unc, axis=-1).astype(np.float32),
        view_scores_depth=np.mean(depth_unc, axis=-1).astype(np.float32),
        view_scores_semantic=np.mean(semantic_unc, axis=-1).astype(np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="opacity_entropy", choices=["opacity_entropy", "random"])
    parser.add_argument("--data", default="data/synthetic_radiance.npz")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    output = args.output or f"outputs/{args.name}/predictions.npz"
    run(Path(args.data), Path(output), args.name)


if __name__ == "__main__":
    main()
