# Evaluation Targets

The scored experiments (keys of `scoring/reference.json`, `scores_train.json`, `scores_test.json`) are exactly:

| experiment | weight | metrics (coefficient) | paper result it reproduces |
|---|---|---|---|
| `splat_color_error_correlation` | 0.25 | pearson (1.0), spearman (0.7), kendall (0.7) | Table 1 (3DGS colour) |
| `splat_depth_error_correlation` | 0.15 | pearson, spearman, kendall | Table 2 (3DGS depth) |
| `splat_semantic_error_correlation` | 0.10 | pearson, spearman, kendall | Table 3 (semantic features) |
| `color_error_correlation` | 0.15 | pearson, spearman, kendall | Eq. 5-6 NeRF-style model, Table 1 protocol |
| `depth_error_correlation` | 0.15 | pearson, spearman, kendall | Eq. 5-6 NeRF-style model, Table 2 protocol |
| `nbv_selection` | 0.20 | psnr (1.0), nbv_quality (0.5) | Table 4 (NBV, PSNR after adding the view) |

All metrics are higher-is-better. How to run: register a method as `scripts/methods/<name>.sh` (contract in `briefing/evaluation.md`), then `bash scripts/evaluate_train.sh` (public scenes) and `bash scripts/evaluate_test.sh` (hidden test).

## Benefit and constraint

- **Benefit:** correlation of the uncertainty with the actual rendering error (five experiments) and the reconstruction quality reached by uncertainty-guided view selection (`nbv_selection`).
- **Constraints (enforced by the evaluator, not traded off):** the error is measured against the given model's own standard render, computed by the evaluator, so uncertainty cannot be bought by changing the render; the method sees no ground truth and no images, only the trained model and camera poses; every registered method must produce valid finite outputs for every scene or it is scored as a failed run with the worst value of every metric; the NBV view budget (one view) and the candidate pool are fixed by the benchmark.

## Not scored

- Uncertainty rendering time (paper Tables 1-2, "Time [ms]") — hardware-dependent.
- Active ray sampling during NeRF training (paper Sec. 4.3, Figs. 4, 6, 7) — it requires retraining per method, which the hidden test does not do.
- SSIM/LPIPS after NBV (paper Table 4) — PSNR only.
