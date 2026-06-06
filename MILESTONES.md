# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 07:31] - core_claim
- Implemented the paper's actual higher-order moment rendering computation for volumetric radiance-field samples.
- Ran the controlled benchmark end-to-end in the managed container: method artifacts, opacity-entropy and random baselines, artifact-only evaluation, and `python validate.py --compare`.
- Results support the paper's central claim at reduced scale: rendered variance has positive non-trivial color/depth error correlation and selects the oracle next-best-view candidate, while local baselines are near-zero or worse on correlation and lower on NBV quality.

### [2026-06-06 07:41] - core_claim audit
- Extended the implementation to vector-valued semantic features and rendered semantic moments with the same transmittance-weighted computation.
- The controlled semantic score (`pearson=0.049744`) was 3.62x below the paper's Table 3 target (`pearson=0.180`), so it is retained as exploratory code but removed from official scoring and not claimed as a secondary milestone.

### [2026-06-06 07:28] - method_runs
- Implemented first raw moment, second raw moment, and variance from the same transmittance weights used by volumetric rendering.
- Added scripts for method execution, baselines, evaluation, and end-to-end reproduction.

## Stop Justification
- Current milestone is `core_claim`; higher milestones would require training/evaluating full Blender, Mip360, or TUM radiance-field models rather than the compact controlled benchmark.
