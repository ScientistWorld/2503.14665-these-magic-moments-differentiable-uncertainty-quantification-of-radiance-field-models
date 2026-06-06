# Paper's Method

## Key Contribution

The paper interprets radiance-field rendering as a probabilistic process and computes differentiable higher-order moments of rendered quantities directly from the same compositing weights used for standard rendering. The second central moment, or variance, is used as a per-pixel uncertainty estimate for color, depth, and semantic outputs without training an extra uncertainty model.

## Approach

For a rendered feature value `rho` along a ray, the standard rendering equation is treated as the expected value of a random variable whose collision density is determined by radiance-field opacity or density. The paper computes raw moments by replacing each sample or splat feature value with `rho^j` while keeping the same transmittance and alpha-compositing weights. Variance is then computed as:

```text
Var[rho] = E[rho^2] - E[rho]^2
```

For NeRF-style volumetric rendering, the moments are accumulated over sampled points along each ray using the usual transmittance weights. For 3D Gaussian Splatting, the moments are accumulated over depth-ordered projected Gaussians using the usual alpha-compositing weights. Because the computation shares the differentiable rendering pipeline, it does not require Monte Carlo ensembles, post-hoc parameter uncertainty, or a separately trained uncertainty head.

The reproduction target is a scaled controlled volumetric radiance-field benchmark that preserves this moment-rendering algorithm. The implementation should render expected color/depth and second moments from the same per-ray weights, derive pixel-wise variance, correlate variance with held-out rendering error, and use aggregated candidate-view variance for next-best-view selection.

## Main Claims

- **Primary claim:** rendered variance from radiance-field moments is strongly correlated with actual color and depth rendering error.
- **Primary downstream claim:** using rendered variance as a next-best-view selection criterion improves final reconstruction quality compared with uninformed or weaker uncertainty criteria.
- **Secondary claim:** the same moment computation generalizes across rendered quantities such as color, depth, and semantics.
- **Efficiency claim:** the uncertainty computation avoids additional training and expensive post-processing, although this workspace does not score wall-clock runtime directly.
