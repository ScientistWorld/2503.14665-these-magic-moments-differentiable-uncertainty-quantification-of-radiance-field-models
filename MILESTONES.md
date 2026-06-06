# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 00:00] - none
- Read the paper markdown sections covering the method and Tables 1-4.
- Created method-agnostic problem and evaluation documentation.
- Created method-specific paper summary documentation.
- Added scoring metadata for the intended controlled reproduction experiments.

### [2026-06-06 00:00] - method_runs
- Implemented the paper's moment-rendering equations for a volumetric radiance field.
- Ran the method end to end on the controlled benchmark and wrote method artifacts under `outputs/magic_moments/`.

### [2026-06-06 00:00] - core_claim
- On the controlled benchmark, rendered variance positively correlates with held-out color and depth rendering error.
- The variance-guided candidate view achieves the best normalized NBV selection score among the implemented baselines.
- Managed CPU job `66411c89-8d0` reran the full pipeline in the container and passed `validate.py --compare`.

## Stop Justification
- Stopping at `core_claim`: the core moment-rendering algorithm is implemented, artifact-based evaluation is packaged, and the managed container run passed. Reaching higher milestones would require full-scale NeRF/3DGS training on Blender, Mip360, and TUM.
