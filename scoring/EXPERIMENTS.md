# Experiment Overview

## color_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate color-rendered pixels on held-out views. The purpose is to measure whether high uncertainty corresponds to high color error under fixed scene, camera, and rendering conditions.

## depth_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate depth-rendered pixels on held-out views. This checks whether the uncertainty signal applies beyond RGB appearance and remains meaningful for geometry-related predictions.

## semantic_error_correlation

Tests whether the submitted system's uncertainty estimates identify inaccurate rendered semantic-feature vectors on held-out views. This checks the paper's claim that the same uncertainty machinery generalizes beyond color and scalar depth.

## nbv_selection

Tests whether the uncertainty signal is useful for selecting additional camera views. The experiment measures the final reconstruction quality after active acquisition under a fixed initial view set, candidate pool, and training budget.
