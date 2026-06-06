# Problem Definition

## Research Question

Radiance field reconstructions are often used to render novel color, depth, or semantic views, but downstream users also need to know where those rendered outputs are likely to be wrong. The benchmark asks whether a system can produce per-pixel uncertainty estimates for rendered radiance-field outputs that are meaningfully correlated with actual rendering error, and whether those estimates can guide data acquisition by selecting informative new camera views.

## Why It Matters

Reliable uncertainty estimates make radiance fields more useful for robotic perception, inspection, mapping, and active reconstruction. A good uncertainty signal should identify under-modeled regions before ground truth is available and should help decide where to observe next.

## Success Criteria

A successful solution should:

- Produce per-pixel uncertainty images for color and depth renders.
- Produce per-pixel uncertainty images for semantic-feature renders when semantic features are available.
- Achieve positive, non-trivial correlation between uncertainty and held-out rendering error.
- Select next-best views that improve reconstruction quality over uninformed selection.
- Preserve the same scene, camera, and evaluation conditions across compared uncertainty signals so that improvements reflect the quality of the uncertainty estimate, not extra data or compute.
