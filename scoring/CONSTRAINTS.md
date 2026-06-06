# Scientist Constraints

## Benchmark Data

Scientists must use the provided controlled volumetric and projected-splat radiance-field benchmarks, including the fixed scenes, camera poses, train/held-out splits, candidate next-best-view pool, image resolution, and ground-truth color/depth/semantic-feature targets. Adding external scenes, extra camera views, extra labels, or test-view observations changes the problem and is not allowed.

## Radiance-Field Scale

The number of volume samples, splats, scene bounds, view budget, candidate-view count, and optimization budget must remain at the benchmark settings. Increasing these resources can improve correlations or final reconstruction quality without improving the uncertainty method itself.

## Evaluation Interface

Submissions must write outputs in the same artifact format expected by `scripts/evaluate.sh`: predicted color/depth renders, color/depth uncertainty images, selected next-best views, and final NBV reconstruction outputs. The evaluator must remain method-independent and must not import from `method/`.

## No Test Leakage

Held-out ground-truth color, depth, or semantic features may only be used by `eval/`. They may not be used to compute uncertainty, tune view selection, choose hyperparameters, or train/update the method.

## Runtime Comparisons

Wall-clock speed is not a scoring target. Scientists must not claim improvement by changing hardware, batching, resolution, or candidate-set size. Any efficiency discussion must use fixed benchmark conditions and be reported separately from the scored metrics.

## Compliance Checklist

- [ ] Uses only the provided benchmark scenes, splits, and candidate views.
- [ ] Does not train on or tune with held-out color/depth targets.
- [ ] Keeps scene scale, render resolution, sample/splat count, view budget, and optimization budget fixed.
- [ ] Writes artifacts compatible with `scripts/evaluate.sh`.
- [ ] Keeps evaluation code independent of the submitted method implementation.
- [ ] Does not use wall-clock runtime as a scored metric.
