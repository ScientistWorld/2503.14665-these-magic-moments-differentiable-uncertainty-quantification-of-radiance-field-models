# Overview

- **Paper ID:** 2503.14665
- **Title:** These Magic Moments: Differentiable Uncertainty Quantification of Radiance Field Models
- **Domain:** Computer Vision / Radiance Fields / Uncertainty Quantification
- **TL;DR:** Per-pixel uncertainty for NeRF and 3DGS renders from the higher-order moments of the rendering equation; the variance correlates with rendering error and guides next-best-view selection.

## Short Summary

The paper treats volume rendering and Gaussian alpha compositing as an expectation over where a ray terminates, so the same weights give the second moment and hence a per-pixel variance for colour, depth and semantic features at almost no extra cost. It shows that this variance correlates with rendering error better than or on par with FisherRF, CF-NeRF, Bayes' Rays and 3DGS ensembles, and that colour-variance next-best-view selection improves reconstruction quality.

## This gym

Procedural object scenes; voxel (NeRF-style) and 3D Gaussian models trained from 10 sparse 64x64 views; the hidden test runs each method on 20 held-out scenes (both model families, 8 query views each) and 16 held-out NBV scenes. See `briefing/problem.md`, `briefing/evaluation.md` and `HARDENING.md`.

## Key Results of the Paper

- Table 1 (colour, Ours): Pearson 0.716 / 0.885 / 0.781 on Blender / Mip360 / TUM.
- Table 2 (depth, Ours): Blender Pearson/Spearman/Kendall 0.718/0.792/0.700; TUM 0.671/0.685/0.519.
- Table 3 (semantic, Mip360): 0.180 / 0.200 / 0.135.
- Table 4 (NBV, Blender PSNR): colour variance 23.944 vs random 23.072, FisherRF 23.658.
