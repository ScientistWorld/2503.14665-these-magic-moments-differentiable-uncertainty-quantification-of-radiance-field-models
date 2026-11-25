# Paper's Method

## Key Contribution

The paper ("These Magic Moments", 2503.14665) reads the radiance-field rendering equation as the expectation of a random variable: a ray terminates on a particle with probability density sigma(r(s)) T(s), and the rendered colour/depth/semantic feature is the expected feature of that particle. The same termination probabilities therefore give every higher moment of the rendered quantity, and the variance Var[rho] = E[rho^2] - E[rho]^2 (Eq. 4) is a per-pixel uncertainty that needs no extra training, no ensembles and no post-processing.

## Approach

- **NeRF-style volume rendering (Eq. 5-6):** with samples t_i along a ray, alpha_i = 1 - exp(-sigma_i delta_i), T_i = prod_{k<i} (1 - alpha_k) and w_i = T_i alpha_i, E[rho^j] = sum_i w_i rho_i^j.
- **3D Gaussian splatting (Eq. 7-9):** Gaussians are projected, sorted by depth and alpha-composited; with per-pixel opacities alpha_i(x, d), w_i = alpha_i prod_{k<i}(1 - alpha_k) and E[rho^j] = sum_i w_i rho_i^j, with rho_i the Gaussian's colour, depth or semantic feature.
- **Variance** from the first two raw moments; for vector features this implementation uses the total variance (sum over channels).
- **Next-best-view (Sec. 4.2):** render the colour variance of every candidate view and pick the one with the highest mean variance (the paper's best variant, "Ours (Color Var.)").

## Implementation in this gym

`method/moments.py` (registered as `scripts/methods/ours_moments.sh` through `method/predict.py`). It uses the stored model's own sample/projection code from `data/scene_model.py` and accumulates the raw moments with the compositing weights. Because the benchmark's renderer composites a background (white colour, far-plane depth, zero semantic vector) with the leftover transmittance T_final, the background enters the moments as one more termination outcome: E[rho^j] = sum_i w_i rho_i^j + T_final rho_bg^j. This keeps E[rho] equal to the standard render, as the paper's derivation requires.

## Main Claims

- Rendered variance correlates strongly with colour and depth rendering error (Tables 1-2), for both NeRF and 3DGS models.
- The same computation generalises to semantic features, with weaker correlation because of noisy, view-dependent labels (Table 3).
- Colour-variance NBV selection gives better reconstructions than random or Fisher-information selection (Table 4).
- It is orders of magnitude faster than ensembles, Bayes' Rays, FisherRF or CF-NeRF (not scored here).
