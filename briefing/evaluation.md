# Evaluation

## Metrics

The benchmark evaluates uncertainty quality and downstream utility.

- **Pearson correlation (`pearson`)**: linear correlation between per-pixel uncertainty and per-pixel rendering error. Higher is better.
- **Spearman correlation (`spearman`)**: rank correlation between uncertainty and rendering error. Higher is better.
- **Kendall correlation (`kendall`)**: rank-order agreement between uncertainty and rendering error. Higher is better.
- **PSNR (`psnr`)**: rendered color quality after next-best-view acquisition. Higher is better.
- **SSIM (`ssim`)**: structural similarity of rendered color images after acquisition. Higher is better.
- **LPIPS (`lpips`)**: perceptual image distance after acquisition. Lower is better.

The paper also reports uncertainty-rendering latency in Tables 1, 2, and 4. This workspace does not use wall-clock latency as a scoring metric because runtimes are hardware-dependent; comparisons should instead keep the candidate set, render resolution, and scene scale fixed.

## Baselines and Targets

The paper reports correlation targets on Blender, Mip360, and TUM for color uncertainty, Blender and TUM for depth uncertainty, Mip360 for semantic uncertainty, and next-best-view quality on Blender and TUM. `scoring/reference.json` records the reported numeric values from Tables 1, 2, and 4 for the official non-runtime metrics reproduced here. Semantic rendering support is implemented as exploratory code, but semantic correlation is not an official scoring target because the compact controlled benchmark did not reach the paper's Mip360 Table 3 target closely enough for validation.

This scaled reproduction focuses on three intended score experiments:

- `color_error_correlation`: uncertainty should correlate with held-out color-rendering error.
- `depth_error_correlation`: uncertainty should correlate with held-out depth-rendering error.
- `nbv_selection`: uncertainty-guided view selection should improve final rendered image quality.

## Evaluation Protocol

For error-correlation experiments, render held-out views from the evaluated radiance-field model, compute per-pixel absolute or vector-norm rendering error against held-out ground truth, and compute Pearson, Spearman, and Kendall correlations between the error image and the corresponding uncertainty image. The same camera poses, scene state, image resolution, masking rules, and preprocessing must be used for every compared method.

For next-best-view evaluation, begin from the fixed initial training-view set, score the fixed candidate-view pool, add the selected view or views according to the benchmark schedule, continue reconstruction under the same training budget, and evaluate final held-out color-rendering quality with PSNR, SSIM, and LPIPS. Candidate views and held-out test views must not be changed between methods.

The controlled reproduction may use a smaller synthetic volumetric benchmark than the paper's full Blender, Mip360, and TUM settings, but it must remain non-trivial: a random or uninformed uncertainty baseline should leave clear room for improvement on correlation and next-best-view selection.
