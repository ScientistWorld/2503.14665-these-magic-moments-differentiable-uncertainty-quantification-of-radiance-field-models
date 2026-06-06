# Research Direction

## Research Problem

This benchmark studies uncertainty quantification for radiance-field rendering. The central question is how to estimate, from a radiance-field scene representation and camera view, which rendered pixels and candidate views are likely to be unreliable or informative before held-out ground truth is observed.

## Core Contribution

The paper's contribution is direct rendered-output uncertainty for radiance fields, with uncertainty evaluated by correlation to actual rendering error and by downstream next-best-view selection. Improvements should stay focused on uncertainty signals tied to radiance-field rendering and active view acquisition.

## Approach Scope

Scientists may improve how uncertainty is computed, aggregated across pixels, calibrated across color, depth, and semantic features, or converted into next-best-view scores. They may change numerical stabilization, normalization, uncertainty aggregation, candidate scoring, or the controlled volumetric and projected-splat radiance-field implementations as long as the work remains in the same problem family: rendered uncertainty for radiance-field outputs.

## Out of Bounds

- Replacing the task with a generic image-quality predictor that does not operate on the radiance-field rendering process.
- Selecting views using held-out reconstruction error or any other oracle signal unavailable at acquisition time.
- Beating the benchmark by adding more training views, extra scenes, larger render resolution, larger sample budgets, or external supervision.
- Optimizing only final reconstruction quality while ignoring whether the uncertainty signal correlates with color, depth, and semantic-feature error.
- Switching to a different active-acquisition problem where the reported uncertainty/error correlations are no longer meaningful.
