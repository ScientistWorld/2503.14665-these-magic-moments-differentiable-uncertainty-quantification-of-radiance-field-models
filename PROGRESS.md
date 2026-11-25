# Progress

## Current state (hardening iteration, 2026-11-25)

- **Benchmark:** procedural object scenes; per scene, a voxel-grid NeRF-style model and a 3D Gaussian model trained from 10 sparse 64x64 views (`data/scene_build.py`, `data/train_fields.py`). Public training scenes in `data/assets/train/`; held-out scenes only in `eval/test/assets/`.
- **Method:** `method/moments.py`: raw moments E[rho], E[rho^2] accumulated with the compositing weights (paper Eq. 3-9, with the background as the final termination outcome); the variance is the uncertainty; NBV picks the candidate with the highest mean colour variance. Registered as `scripts/methods/ours_moments.sh`.
- **Evaluation:** `scripts/evaluate_test.sh` (hidden test, no arguments) runs every `scripts/methods/*.sh` on anonymised inputs, renders the models and the ground truth itself, and scores per-image Pearson/Spearman/Kendall plus NBV PSNR after retraining. `scripts/evaluate_train.sh` does the same on the public scenes.
- **Results (hidden test):** see `scoring/scores_test.json` and `HARDENING.md`; the hardening checks are in `redteam/hardening/summary.md`.

## Deviations from the paper

- Synthetic procedural scenes at 64x64 with sparse views, instead of Blender/Mip360/TUM; small models (48³ voxel grid; 2000 Gaussians, no densification).
- Semantic labels are 8-D class embeddings with smooth view-dependent noise, not CLIP-LSeg features.
- NBV adds one view, with retraining precomputed by the benchmark, and scores PSNR only.
- Active ray sampling, runtime and the paper's other uncertainty baselines are not scored.
