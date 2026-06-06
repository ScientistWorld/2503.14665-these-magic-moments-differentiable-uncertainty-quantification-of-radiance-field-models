# Experiment Overview

## color_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate color-rendered pixels on held-out views. The purpose is to measure whether high uncertainty corresponds to high color error under fixed scene, camera, and rendering conditions.

## depth_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate depth-rendered pixels on held-out views. This checks whether the uncertainty signal applies beyond RGB appearance and remains meaningful for geometry-related predictions.

## splat_depth_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate depth-rendered pixels on the projected-splat benchmark. This checks geometry-related uncertainty under fixed primitive, camera, and held-out target conditions.

## nbv_selection

Tests whether the uncertainty signal is useful for selecting additional camera views. The current controlled proxy compares the selected candidate view against an oracle candidate under a fixed candidate pool; it does not rerun the full paper protocol with retraining and PSNR/SSIM/LPIPS.

## Current Verification Status

External validation rejected the previous controlled semantic, splat-color, and splat-semantic scores as inconsistent with the paper-reference magnitudes. Those implemented diagnostics are excluded from the official scored target set until a future agent can reproduce them at consistent paper-reference scale.
