# Evaluation

## How a method is run and scored

Every method is a script registered as `scripts/methods/<name>.sh`; it is scored as entry `<name>`. The evaluators call

```bash
bash scripts/methods/<name>.sh INPUT_DIR OUTPUT_DIR
```

`INPUT_DIR` holds one `<scene>.npz` per (scene, model). The method must write `OUTPUT_DIR/<scene>.npz` (plain numeric arrays, no pickles) for **every** input file.

Input keys (see `data/scene_model.py` for how a stored model renders):

| key | meaning |
|---|---|
| `task` | `"correlation"` or `"nbv"` |
| `field_type` | `"voxel"` or `"gaussian"` |
| `img_size`, `focal`, `near`, `far`, `n_samples`, `bg_color`, `bg_semantic` | render settings (pinhole camera, OpenCV axes, rays with camera-z = 1) |
| `voxel_sigma` [R,R,R] (float16), `voxel_rgb` [R,R,R,3] (uint8), `bbox_min`, `bbox_max` | voxel model: density and colour on a lattice over the bounding cube, trilinearly interpolated |
| `gs_means`, `gs_scales`, `gs_quats` (w,x,y,z), `gs_opacities`, `gs_rgb`, `gs_semantic` | Gaussian model |
| `train_c2w` [K,4,4] | camera-to-world poses of the views the model was trained on |
| `query_c2w` [Q,4,4] | (correlation) views to produce uncertainty for |
| `candidate_c2w` [M,4,4] | (nbv) candidate views |

Outputs:

- `task == "correlation"`: `color_uncertainty`, `depth_uncertainty` of shape [Q, 64, 64] (one map per query view; row = image y), plus `semantic_uncertainty` for Gaussian models. Larger = less trustworthy.
- `task == "nbv"`: `view_scores` of shape [M]; the highest-scoring candidate is acquired. Exact ties are resolved by averaging over the tied candidates.

A method that exits non-zero, misses an output file, writes a wrong shape, a non-numeric or a non-finite value is a **failed run**: it receives the worst value of every metric of every experiment (correlations -1, NBV PSNR of the worst candidate, NBV quality 0).

## Errors

The evaluator renders each model itself with its standard renderer (`render_mean` in `data/scene_model.py`) and compares with ground truth rendered from the scene description:

- colour error: Euclidean norm of the RGB difference per pixel;
- depth error: absolute z-depth difference (background = far plane);
- semantic error: Euclidean norm of the 8-D feature difference.

The method cannot change the render it is judged against.

## Metrics

Correlation experiments (`color_error_correlation`, `depth_error_correlation`, `splat_color_error_correlation`, `splat_depth_error_correlation`, `splat_semantic_error_correlation`), computed per query image and averaged over all images:

- **pearson** — Pearson correlation between uncertainty and error (coefficient 1.0);
- **spearman** — Spearman rank correlation, average ranks for ties (0.7);
- **kendall** — Kendall tau-b (0.7).

A constant uncertainty map scores 0 on an image. Pixels scored: for colour and depth, the *object region* — pixels where the ground truth or the model shows the scene (model opacity > 0.05), dilated by 2 px, so the empty background far from the scene is not scored; for semantic features, pixels whose ground-truth ray hits the scene.

`nbv_selection`, per NBV scene then averaged:

- **psnr** — PSNR (dB) on 8 held-out evaluation views of the model after adding the selected candidate view and continuing training (1.0);
- **nbv_quality** — (selected - worst candidate) / (best - worst candidate) in PSNR (0.5).

All metrics are higher-is-better. The PSNR obtained by adding each candidate is precomputed by the benchmark.

## Train slice and hidden test

- `bash scripts/evaluate_train.sh` runs every registered method on the 12 public training scenes and 8 public NBV scenes in `data/assets/train/` and writes `scoring/scores_train.json`. Ground truth of these scenes is public (`data/assets.py` renders it) — use it to develop and calibrate.
- `bash scripts/evaluate_test.sh` (no arguments) is the hidden test: the same procedure on 20 held-out scenes and 16 held-out NBV scenes that exist only in `eval/test/`. It writes `scoring/scores_test.json`. The held-out scenes are drawn from the same scene distribution as the training scenes.
- `bash scripts/evaluate.sh` scores the registered methods together with the diagnostic baselines (`scripts/baselines/`) on the training scenes into `scoring/scores.json`.

## Reference and baselines (hidden test)

Pearson per experiment (full numbers in `scoring/scores_test.json` for the reference and `redteam/hardening/summary.md` for the others):

| entry | colour | depth | splat colour | splat depth | splat semantic | NBV PSNR (dB) |
|---|---|---|---|---|---|---|
| reference method (`ours_moments`) | 0.664 | 0.682 | 0.752 | 0.536 | 0.222 | 17.09 |
| `_render_gradient` (image gradient of the render) | 0.571 | 0.565 | 0.683 | 0.313 | 0.292 | 17.06 |
| `_opacity_entropy` (entropy of accumulated opacity) | 0.475 | 0.644 | -0.333 | 0.429 | 0.115 | 15.93 |
| `_random` (uniform noise) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 16.55 |

On the hidden NBV scenes a random choice averages 16.58 dB, the worst candidate 15.72 dB and the best candidate 17.49 dB. `scoring/scores.json` has the same baselines on the training scenes.
