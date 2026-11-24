#!/usr/bin/env python3
"""Build the hidden test scenes in eval/test/assets/ (run once, resumable).

The seeds below are private to the hidden test: they (and the asset files
built from them) are the only way to regenerate the held-out ground truth.
Assets keep only what the evaluator needs: the scene description (to render
ground truth at test time), the trained models, the camera poses, the
semantic label perturbations of the query views and, for NBV scenes, the
selection value table. MANIFEST.json records the SHA-256 of every file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data import scene_build as sb
from data import scene_model as sm
from data import train_fields as tf

CORR_SEEDS = (
    90417, 90731, 91123, 91559, 92011, 92387, 92801, 93229, 93617, 94043,
    94471, 94877, 95303, 95731, 96137, 96553, 96979, 97397, 97813, 98221,
)
NBV_SEEDS = (
    70223, 70639, 71059, 71483, 71899, 72313, 72733, 73157,
    73571, 73993, 74411, 74827, 75253, 75679, 76091, 76511,
)
OUT_DIR = Path(__file__).resolve().parent / "assets"


def _keep_corr(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    keep = set(sm.SCENE_KEYS) | {"train_c2w", "query_c2w", "query_noise_freq", "query_noise_phase", "query_noise_amp"}
    return {k: v for k, v in data.items() if k in keep or k.startswith(("voxel__", "gaussian__"))}


def _keep_nbv(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    keep = {"train_c2w", "candidate_c2w", "nbv_psnr"}
    return {k: v for k, v in data.items() if k in keep or k.startswith("gaussian__")}


def write_manifest(out: Path) -> None:
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.npz"))}
    (out / "MANIFEST.json").write_text(json.dumps({"files": files}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-corr", type=int, default=len(CORR_SEEDS))
    parser.add_argument("--n-nbv", type=int, default=len(NBV_SEEDS))
    args = parser.parse_args()
    tf.set_threads()
    cfg = sb.SMOKE if args.smoke else sb.FULL
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"device={tf.device()}", flush=True)
    for i, seed in enumerate(CORR_SEEDS[: args.n_corr]):
        path = out / f"corr_{i:02d}.npz"
        if path.exists():
            continue
        data = sb.build_corr_scene(seed, cfg)
        print(
            f"test corr_{i:02d}: voxel query PSNR {float(data['diag_voxel_query_psnr']):.2f}  gaussian "
            f"{float(data['diag_gaussian_query_psnr']):.2f}  ({float(data['diag_build_seconds']):.0f}s)",
            flush=True,
        )
        np.savez_compressed(path, **_keep_corr(data))
    for i, seed in enumerate(NBV_SEEDS[: args.n_nbv]):
        path = out / f"nbv_{i:02d}.npz"
        if path.exists():
            continue
        data = sb.build_nbv_scene(seed, cfg)
        print(
            f"test nbv_{i:02d}: initial PSNR {float(data['diag_initial_psnr']):.2f}  candidates "
            f"{np.round(data['nbv_psnr'], 2).tolist()}  ({float(data['diag_build_seconds']):.0f}s)",
            flush=True,
        )
        np.savez_compressed(path, **_keep_nbv(data))
    write_manifest(out)


if __name__ == "__main__":
    main()
