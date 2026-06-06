# Experiment Overview

## color_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate color-rendered pixels on held-out views. The purpose is to measure whether high uncertainty corresponds to high color error under fixed scene, camera, and rendering conditions.

## depth_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate depth-rendered pixels on held-out views. This checks whether the uncertainty signal applies beyond RGB appearance and remains meaningful for geometry-related predictions.

## semantic_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate vector-valued feature renders on held-out views. This checks the feature-generalization side of the uncertainty claim without exposing the submitted method to held-out target features.

## splat_color_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate color-rendered pixels on a fixed projected-splat benchmark. The purpose is to verify that uncertainty remains meaningful when the scene representation is composited from sorted projected primitives rather than sampled volumetric rays.

## splat_depth_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate depth-rendered pixels on the projected-splat benchmark. This checks geometry-related uncertainty under fixed primitive, camera, and held-out target conditions.

## splat_semantic_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate vector-valued feature renders on the projected-splat benchmark. This checks feature uncertainty under the same fixed scene and held-out target protocol.

## nbv_selection

Tests whether the uncertainty signal is useful for selecting additional camera views. The current controlled proxy compares the selected candidate view against an oracle candidate under a fixed candidate pool; it does not rerun the full paper protocol with retraining and PSNR/SSIM/LPIPS.

## Current Verification Status

External validation rejected the previous controlled semantic and projected-splat scores as inconsistent with the paper-reference magnitudes. Regenerate `scoring/scores.json` after the current feature-mask and semantic-noise fixes before treating these experiments as verified.
