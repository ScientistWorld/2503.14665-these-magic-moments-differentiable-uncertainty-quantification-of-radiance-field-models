# Overview

- **Paper ID:** 2503.14665
- **Title:** These Magic Moments: Differentiable Uncertainty Quantification of Radiance Field Models
- **Domain:** Computer Vision / Radiance Fields / Uncertainty Quantification
- **TL;DR:** The paper computes per-pixel radiance-field uncertainty by rendering higher-order moments, showing that variance correlates with rendering error and can guide next-best-view selection.

## Short Summary

The paper addresses uncertainty estimation for radiance-field models, where users need to know which rendered pixels are likely inaccurate. It derives differentiable moment-rendering formulas for NeRF-style ray marching and 3D Gaussian Splatting alpha compositing, then uses variance as a direct output uncertainty estimate. The main experiments show strong correlation between variance and color/depth rendering error and demonstrate that variance-guided next-best-view selection improves final reconstruction quality.

## Key Results

- In Table 1, the proposed color variance achieves the best reported Pearson correlation on Blender, Mip360, and TUM: 0.716, 0.885, and 0.781.
- In Table 2, the proposed depth variance has the best rank correlations on Blender and TUM and competitive Pearson correlation: Blender Spearman/Kendall 0.792/0.700 and TUM 0.685/0.519.
- In Table 4, color-variance next-best-view selection reports the strongest PSNR and LPIPS among listed methods on Blender and the best PSNR on TUM.
