#!/usr/bin/env python3
"""Simple non-moment uncertainty baselines (same contract as method.predict).

  random            uniform noise maps and view scores (fixed seed)
  opacity_entropy   binary entropy of the accumulated opacity of each pixel
  render_gradient   image-gradient magnitude of the model's own render
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from data import scene_model as sm


def _entropy(acc: np.ndarray) -> np.ndarray:
    a = np.clip(acc, 1e-6, 1 - 1e-6)
    return -(a * np.log(a) + (1 - a) * np.log(1 - a))


def _grad(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = img[..., None]
    gy, gx = np.gradient(img, axis=(0, 1))
    return np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))


def _maps(name: str, field: dict[str, np.ndarray], c2w: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    size = int(field["img_size"])
    features = ("color", "depth", "semantic") if str(field["field_type"]) == "gaussian" else ("color", "depth")
    if name == "random":
        return {f: rng.random((size, size)) for f in features}
    render = sm.render_mean(field, c2w)
    if name == "opacity_entropy":
        h = _entropy(render["acc"])
        return {f: h for f in features}
    if name == "render_gradient":
        key = {"color": "rgb", "depth": "depth", "semantic": "semantic"}
        return {f: _grad(render[key[f]]) for f in features}
    raise ValueError(f"unknown baseline {name}")


def predict_scene(name: str, field: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    if str(field["task"]) == "nbv":
        return {"view_scores": np.array([float(_maps(name, field, c2w, rng)["color"].mean())
                                         for c2w in field["candidate_c2w"]])}
    out: dict[str, list[np.ndarray]] = {}
    for c2w in field["query_c2w"]:
        for f, m in _maps(name, field, c2w, rng).items():
            out.setdefault(f"{f}_uncertainty", []).append(m)
    return {k: np.stack(v).astype(np.float32) for k, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, choices=["random", "opacity_entropy", "render_gradient"])
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--outputs", required=True)
    args = parser.parse_args()
    out_dir = Path(args.outputs)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(args.inputs).glob("*.npz")):
        with np.load(path, allow_pickle=False) as f:
            field = {k: np.array(f[k]) for k in f.files}
        seed = int(hashlib.sha256(path.name.encode()).hexdigest()[:8], 16)
        np.savez(out_dir / path.name, **predict_scene(args.name, field, seed))


if __name__ == "__main__":
    main()
