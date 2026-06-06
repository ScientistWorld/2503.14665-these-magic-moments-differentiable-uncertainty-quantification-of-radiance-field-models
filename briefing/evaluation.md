# Evaluation

## Metrics

The benchmark evaluates uncertainty quality and downstream utility.

- **Pearson correlation (`pearson`)**: linear correlation between per-pixel uncertainty and per-pixel rendering error. Higher is better.
- **Spearman correlation (`spearman`)**: rank correlation between uncertainty and rendering error. Higher is better.
- **Kendall correlation (`kendall`)**: rank-order agreement between uncertainty and rendering error. Higher is better.
- **Top-decile error lift (`top_decile_error_lift`)**: mean rendering error inside the highest-uncertainty decile divided by overall mean error. Higher is better.
- **Bottom-decile error ratio (`bottom_decile_error_ratio`)**: mean rendering error inside the lowest-uncertainty decile divided by overall mean error. Lower is better.
- **Next-best-view quality (`nbv_quality`)**: normalized value of the selected candidate view relative to the oracle candidate under the fixed candidate pool. Higher is better.
- **Selection regret (`selection_regret`)**: oracle candidate value minus selected candidate value. Lower is better.
- **Oracle hit (`oracle_hit`)** and **selected rank percentile (`selected_rank_percentile`)**: whether the selected candidate exactly matches the oracle and how highly it ranks among candidates. Higher is better.

The original paper also reports image-quality metrics after full next-best-view retraining and uncertainty-rendering latency. This workspace uses a lightweight fixed-candidate proxy for next-best-view utility and does not score wall-clock latency because runtimes are hardware-dependent; comparisons should instead keep the candidate set, render resolution, and scene scale fixed.

## Baselines and Targets

This scaled reproduction focuses on four intended score experiments:

- `color_error_correlation`: uncertainty should correlate with held-out color-rendering error.
- `depth_error_correlation`: uncertainty should correlate with held-out depth-rendering error.
- `splat_color_error_correlation`: uncertainty should correlate with held-out color-rendering error in the fixed projected-primitive benchmark.
- `splat_depth_error_correlation`: uncertainty should correlate with held-out depth-rendering error in the fixed projected-primitive benchmark.
- `splat_semantic_error_correlation`: uncertainty should correlate with held-out semantic-feature rendering error in the fixed projected-primitive benchmark.
- `nbv_selection`: uncertainty-guided view selection should improve final rendered image quality.

`scoring/reference.json` records paper-reported correlation values where the metric exists directly in the paper. Metrics introduced by this controlled benchmark, such as decile lift and normalized next-best-view quality, include notes in `reference.json` explaining the proxy.

## Evaluation Protocol

For error-correlation experiments, render held-out views from the evaluated radiance-field model, compute per-pixel absolute or vector-norm rendering error against held-out ground truth, and compute Pearson, Spearman, and Kendall correlations between the error image and the corresponding uncertainty image. The same camera poses, scene state, image resolution, masking rules, and preprocessing must be used for every compared method.

For next-best-view evaluation, score the fixed candidate-view pool using only information available before held-out targets are observed. The evaluator compares the selected candidate with an oracle candidate defined from held-out value under the same scene, candidate set, and masking rules. Candidate views and held-out test views must not be changed between methods.

The controlled reproduction may use a smaller synthetic volumetric benchmark than the paper's full Blender, Mip360, and TUM settings, but it must remain non-trivial: a random or uninformed uncertainty baseline should leave clear room for improvement on correlation and next-best-view selection.
