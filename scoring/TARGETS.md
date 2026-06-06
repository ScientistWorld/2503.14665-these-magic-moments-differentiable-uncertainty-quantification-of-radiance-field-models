# Evaluation Targets

The intended `scores.json` experiments for this reproduction are exactly:

- `color_error_correlation`
- `depth_error_correlation`
- `splat_color_error_correlation`
- `splat_depth_error_correlation`
- `splat_semantic_error_correlation`
- `nbv_selection`

The proposed-method reference values are paper-reported targets where the same metric appears in the paper, with notes in `reference.json` for controlled proxy metrics that do not have direct paper-table values. Local opacity-entropy and random baselines are written as diagnostic underscore-prefixed entries in `scores.json`; they are not included in `reference.json` because they are controlled-benchmark baselines rather than paper-reported rows.

The compact volumetric semantic diagnostic is implemented but is not part of the official scored target set because it does not match the paper's semantic-correlation magnitude. Future agents may add it only if they also update `reference.json`, `scores.json`, and this target list consistently.

## Primary: color_error_correlation

Tests whether a rendered per-pixel uncertainty image identifies where held-out color renders are wrong.

- **Metric**: Pearson, Spearman, and Kendall correlation between color uncertainty and color rendering error; higher is better.
- **How to run**: produce color uncertainty and color predictions for the fixed held-out views, then run `scripts/evaluate.sh` to score the method outputs.

## Primary: depth_error_correlation

Tests whether a rendered per-pixel uncertainty image identifies where held-out depth renders are wrong.

- **Metric**: Pearson, Spearman, and Kendall correlation between depth uncertainty and depth rendering error; higher is better.
- **How to run**: produce depth uncertainty and depth predictions for the fixed held-out views, then run `scripts/evaluate.sh` to score the method outputs.

## Secondary: splat_depth_error_correlation

Tests whether uncertainty estimates identify inaccurate depth-rendered pixels in a fixed projected-splat scene.

- **Metric**: Pearson, Spearman, and Kendall correlation between depth uncertainty and depth rendering error; higher is better.
- **How to run**: produce depth uncertainty and depth predictions for the fixed projected-splat views, then run `scripts/evaluate.sh`.

## Secondary: splat_color_error_correlation

Tests whether uncertainty estimates identify inaccurate color-rendered pixels in the fixed projected-splat scene.

- **Metric**: Pearson, Spearman, and Kendall correlation between color uncertainty and color rendering error; higher is better.
- **How to run**: produce color uncertainty and color predictions for the fixed projected-splat views, then run `scripts/evaluate.sh`.

## Secondary: splat_semantic_error_correlation

Tests whether uncertainty estimates identify inaccurate semantic-feature rendered pixels in the fixed projected-splat scene.

- **Metric**: Pearson, Spearman, and Kendall correlation between semantic uncertainty and semantic-feature rendering error; higher is better.
- **How to run**: produce semantic-feature uncertainty and predictions for the fixed projected-splat views, then run `scripts/evaluate.sh`.

## Constraint: nbv_selection

Tests whether uncertainty is useful for active data acquisition rather than only correlating with already-observed errors.

- **Metric**: `nbv_quality` is higher-is-better and `selection_regret` is lower-is-better.
- **How to run**: use the fixed candidate-view pool, select the view according to the submitted uncertainty signal, and run `scripts/evaluate.sh`.
