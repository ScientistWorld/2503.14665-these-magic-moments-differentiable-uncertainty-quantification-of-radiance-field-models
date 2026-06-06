# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-06 07:41] - secondary_claims
- Extended the controlled benchmark to vector-valued semantic features and rendered semantic first/second moments with the same transmittance-weighted moment computation.
- Managed CPU job `67a649a3-cdb` completed with exit code 0 and `python validate.py --compare` passed.
- Reproduced the secondary feature-generalization claim at controlled scale: semantic moment variance had positive correlation with semantic rendering error (`pearson=0.049744`, `spearman=0.081379`, `kendall=0.108058`), while random and opacity-entropy diagnostics were negative.

### [2026-06-06 07:41] - core_claim_plus
- Added an additional evaluated output type beyond color/depth and reran the full artifact-only evaluation pipeline.
- The method continues to support the core color/depth/NBV claims after the semantic extension.

### [2026-06-06 07:31] - core_claim
- Implemented the paper's actual higher-order moment rendering computation for volumetric radiance-field samples.
- Ran the controlled benchmark end-to-end in the managed container: method artifacts, opacity-entropy and random baselines, artifact-only evaluation, and `python validate.py --compare`.
- Results support the paper's central claim at reduced scale: rendered variance has positive non-trivial color/depth error correlation and selects the oracle next-best-view candidate, while local baselines are near-zero or worse on correlation and lower on NBV quality.

### [2026-06-06 07:28] - method_runs
- Implemented first raw moment, second raw moment, and variance from the same transmittance weights used by volumetric rendering.
- Added scripts for method execution, baselines, evaluation, and end-to-end reproduction.

## Stop Justification
- Current milestone is `secondary_claims`; higher milestones would require training/evaluating full Blender, Mip360, or TUM radiance-field models rather than the compact controlled benchmark.
