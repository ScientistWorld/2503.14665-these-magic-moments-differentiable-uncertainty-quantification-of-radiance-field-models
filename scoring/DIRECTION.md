# Research Direction

## Research Problem

Per-pixel uncertainty for radiance-field renders: given a trained volumetric or Gaussian-splatting model and a camera, predict where the model's rendered colour, depth and semantic features are wrong, and use that to decide which new view to acquire.

## Core Contribution Being Tested

The benchmark rewards uncertainty that is (a) computed from the trained model itself without ground truth, (b) applicable to both model families and to every rendered quantity, and (c) predictive of the model's actual errors on novel views, both per pixel and when aggregated to choose the next view.

## Approach Scope

In scope: how uncertainty is derived from the model's rendering process or parameters; how different rendered quantities' uncertainties inform each other; calibration learned on the public training scenes; aggregation of per-pixel uncertainty into view scores; information-theoretic or sensitivity-based uncertainty over the training poses; numerical choices (sampling, normalisation, transforms of the uncertainty).

## Out of Bounds

- Using held-out ground truth, the hidden test's assets or the scene generator to compute the error directly.
- Retraining or replacing the given model (the score is about this model's errors).
- Position priors or other signals that ignore the model (they score near zero here).
- Claiming improvements through runtime, hardware or extra views.
