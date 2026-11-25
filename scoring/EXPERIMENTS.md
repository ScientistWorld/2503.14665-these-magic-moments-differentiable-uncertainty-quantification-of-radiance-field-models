# Experiment Overview

All experiments are scored by the hidden test on held-out scenes the method never sees; the train slice runs the same procedure on public scenes.

## color_error_correlation

Does the method's per-pixel uncertainty identify where a volumetric (voxel-grid, ray-marched) radiance field renders the wrong colour on novel views? Measured by per-image Pearson, Spearman and Kendall correlation between the uncertainty map and the model's actual colour error, over the region where the scene is visible.

## depth_error_correlation

The same question for the volumetric model's rendered depth: geometry errors (misplaced surfaces, floaters, boundaries where foreground and background mix) rather than appearance.

## splat_color_error_correlation

Colour-error correlation for a 3D Gaussian splatting model of the same scenes. Establishes that the uncertainty signal works for a rasterised, explicitly alpha-composited model family, not only for ray-marched volumes.

## splat_depth_error_correlation

Depth-error correlation for the Gaussian model.

## splat_semantic_error_correlation

Whether uncertainty generalises to non-RGB rendered features: correlation with the error of rendered semantic feature vectors, whose labels are themselves noisy and view-dependent. Scored where the ground-truth ray hits the scene. Expected to be much weaker than colour or depth.

## nbv_selection

Whether the uncertainty signal is useful downstream: from a model trained on a few clustered views, choose which of 8 candidate views to acquire; the benchmark adds the chosen view, continues training, and measures PSNR on held-out evaluation views. Compares the selection against the candidate pool's worst, average (random choice) and best outcomes.
