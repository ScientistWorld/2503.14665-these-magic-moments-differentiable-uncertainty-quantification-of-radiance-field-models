#!/usr/bin/env python3
"""Build the public training scenes in data/assets/train/ (resumable).

Each corr_<seed>.npz holds a procedural scene (its primitive description),
both trained models, the training and query camera poses and the semantic
label perturbation of each query view. Ground truth for the query views is
rendered on demand with data.scene_model.render_gt (see data/assets.py).
Each nbv_<seed>.npz holds a Gaussian model trained from a few clustered
views, the candidate and evaluation poses and the selection value table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data import scene_build as sb
from data import train_fields as tf

CORR_SEEDS = tuple(range(1000, 1012))
NBV_SEEDS = tuple(range(2000, 2008))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/assets/train")
    parser.add_argument("--smoke", action="store_true", help="tiny settings for a pipeline smoke test")
    parser.add_argument("--n-corr", type=int, default=len(CORR_SEEDS))
    parser.add_argument("--n-nbv", type=int, default=len(NBV_SEEDS))
    args = parser.parse_args()
    tf.set_threads()
    cfg = sb.SMOKE if args.smoke else sb.FULL
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"device={tf.device()}", flush=True)
    for seed in CORR_SEEDS[: args.n_corr]:
        path = out / f"corr_{seed}.npz"
        if path.exists():
            continue
        data = sb.build_corr_scene(seed, cfg)
        np.savez_compressed(path, **data)
        print(
            f"{path.name}: voxel train/query PSNR {float(data['diag_voxel_train_psnr']):.2f}/"
            f"{float(data['diag_voxel_query_psnr']):.2f}  gaussian {float(data['diag_gaussian_train_psnr']):.2f}/"
            f"{float(data['diag_gaussian_query_psnr']):.2f}  ({float(data['diag_build_seconds']):.0f}s)",
            flush=True,
        )
    for seed in NBV_SEEDS[: args.n_nbv]:
        path = out / f"nbv_{seed}.npz"
        if path.exists():
            continue
        data = sb.build_nbv_scene(seed, cfg)
        np.savez_compressed(path, **data)
        print(
            f"{path.name}: initial PSNR {float(data['diag_initial_psnr']):.2f}  candidates "
            f"{np.round(data['nbv_psnr'], 2).tolist()}  ({float(data['diag_build_seconds']):.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
