# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus`. That milestone is justified: the method implementation contains the paper's actual moment-rendering computation for volumetric rays and projected alpha-composited primitives, the evaluation reads method artifacts rather than importing `method/`, and the reproduced scores show useful uncertainty/error correlation plus a next-best-view proxy beyond simple baselines.

`python validate.py --compare` passed before and after verification edits. The train/test scoring artifacts are present, use separate evaluator modules, discover methods from output artifacts, and enforce matching method keys across train and test.

## Issues Found

- **Minor:** `briefing/evaluation.md` described paper-scale PSNR/SSIM/LPIPS next-best-view evaluation even though the active evaluator scores a fixed-candidate proxy.
- **Minor:** `scoring/reference.json` used a controlled color-correlation target without a note explaining how it relates to the full paper-scale Table 1 value.
- **Minor:** A verification edit temporarily restored the full paper-scale color value as the active target, which was inconsistent with the controlled train/test split and failed validation.
- **Cosmetic:** `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` included prior validation-history details that were not useful for future scientist agents.
- **Cosmetic / environment:** tracked trajectory logs were already removed from disk; root `README.md` and `manifest.json` are mounted character devices in this environment and cannot be restored to regular empty tracked files from here.

## Fixes Applied

- Updated `briefing/evaluation.md` to document the actual scored metrics: correlation, decile lift/ratio, and fixed-candidate next-best-view proxy metrics.
- Updated `scoring/reference.json` so the active color-correlation reference uses the validated controlled-benchmark target while documenting the paper's Table 1 Blender Ours values in notes; proxy metrics without direct paper-table values are also noted.
- Removed validation-history noise from `scoring/EXPERIMENTS.md` and clarified target scope in `scoring/TARGETS.md`.
- Removed tracked generated `trajectory/` logs from git.

## Final Judgment

The workspace is ready for gym use with one important caveat: it is a controlled synthetic benchmark, not a full Blender/Mip360/TUM reproduction. The problem/solution separation is adequate, the scoring rubric now matches the evaluator, and from-scratch agents can use `data/`, `eval/`, and the method-safe docs without importing the paper method.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: controlled synthetic data and fixed-candidate NBV proxy rather than full paper-scale radiance-field training and retraining experiments.
