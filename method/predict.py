#!/usr/bin/env python3
"""Method entry point: per-pixel uncertainty from rendered moments.

Contract (shared by every method registered in scripts/methods/):
    python -m method.predict --inputs IN_DIR --outputs OUT_DIR
For every IN_DIR/<name>.npz write OUT_DIR/<name>.npz with
  * task == "correlation": color_uncertainty, depth_uncertainty [Q, H, W]
    (+ semantic_uncertainty for Gaussian models), one map per query view;
  * task == "nbv": view_scores [M], higher = acquire this candidate view.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from method.moments import view_moments


def predict_scene(field: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    task = str(field["task"])
    if task == "correlation":
        maps: dict[str, list[np.ndarray]] = {}
        for c2w in field["query_c2w"]:
            mom = view_moments(field, c2w)
            for feature in ("color", "depth", "semantic"):
                key = f"{feature}_variance"
                if key in mom:
                    maps.setdefault(f"{feature}_uncertainty", []).append(mom[key])
        return {k: np.stack(v).astype(np.float32) for k, v in maps.items()}
    if task == "nbv":
        # Paper Sec. 4.2: pick the candidate whose rendered colour variance is highest.
        scores = [float(view_moments(field, c2w)["color_variance"].mean()) for c2w in field["candidate_c2w"]]
        return {"view_scores": np.asarray(scores, dtype=np.float64)}
    raise ValueError(f"unknown task {task!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--outputs", required=True)
    args = parser.parse_args()
    out_dir = Path(args.outputs)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(args.inputs).glob("*.npz")):
        with np.load(path, allow_pickle=False) as f:
            field = {k: np.array(f[k]) for k in f.files}
        np.savez(out_dir / path.name, **predict_scene(field))


if __name__ == "__main__":
    main()
