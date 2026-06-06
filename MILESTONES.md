# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 07:28] - method_runs
- Implemented the paper's NeRF-style moment rendering equations over sampled radiance-field rays.
- Generated method artifacts with first moments, second raw moments, and variance for color, depth, and semantic features.

### [2026-06-06 07:40] - core_claim
- Managed CPU job `67a649a3-cdb` completed successfully and validated the artifact-based evaluation pipeline.
- Controlled color and depth uncertainty correlations were positive for the proposed moment renderer and clearly above random/opacity baselines.
- NBV is currently scored as a fixed candidate-view proxy, not the paper's full retraining protocol.

### [2026-06-06 07:52] - core_claim
- Added semantic feature correlation back to the official targets with a controlled visible-surface semantic benchmark.
- Kept the milestone at `core_claim` until the managed job verifies the semantic extension.

### [2026-06-06 07:59] - core_claim
- Added a compact projected-splat benchmark and moment renderer for the paper's 3DGS-style alpha-composited equations.
- Kept the milestone at `core_claim` until the managed job verifies semantic and splat scores.
