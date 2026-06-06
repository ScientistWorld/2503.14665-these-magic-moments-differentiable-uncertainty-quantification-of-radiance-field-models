# Design Notes

## Checks

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval.train.evaluate_outputs` and writes `scoring/scores_train.json`; the test script calls `eval.test.evaluate_outputs`, requires `scoring/scores_train.json` to preserve the train method set, and writes `scoring/scores_test.json`.
- Checked that train/test evaluators discover methods from `outputs/*/predictions.npz` rather than hardcoding one method name or importing `method/`.
- Checked for train/test cross-imports and forbidden paper-agreement or hardware-speed metric names. No matches remained.
- Confirmed that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.

## Changes

- Added an extra pixel-level held-out split on top of the existing view split. The visible train slice scores even views and even checkerboard pixels; the held-out test slice scores odd views and odd checkerboard pixels. This makes a method tuned to visible view/pixel targets less likely to transfer unless its uncertainty signal is genuinely spatially meaningful.
- Added `top_decile_error_lift` and `bottom_decile_error_ratio` to color, depth, and splat-depth correlation experiments. Pearson/Spearman/Kendall can be gamed by optimizing a single association statistic; these metrics check whether high uncertainty actually concentrates high-error pixels and low uncertainty avoids them.
- Added `top3_hit` and `selected_rank_percentile` to `nbv_selection`. These make the NBV proxy less brittle than a single normalized quality/regret pair and reveal near-miss versus low-rank selections.
- Updated every nonzero metric entry in `scoring/reference.json` to include `higher_is_better`, `coefficient`, and `description`.

## Runtime Notes For Next Iteration

- I did not run the evaluators or produce score values, per the stage instructions. The runner should verify that the added decile and NBV-rank metrics have reasonable ranges and do not saturate on the current outputs.
- Local Python lacks NumPy in this login environment, so I could not inspect `.npz` shapes without installing packages. `python -m py_compile` passed for both train/test evaluator files, but the runner should watch for shape issues in `_slice_mask` on any unusual future artifact.
- The held-out test still uses the same tracked synthetic datasets as train. The extra view and pixel split improves resistance to visible-metric overfit, but a future agent with access to ground-truth arrays could still overfit by writing prediction artifacts directly from benchmark data. A stronger future design would use externally generated held-out scenes that are absent from the visible workspace.
