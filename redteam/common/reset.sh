#!/bin/bash
# Restore the gym's start-of-iteration state before each red-team run:
# pristine generators and scoring files, regenerated data, and the reference
# + baseline artifacts in outputs/ (all deterministic, regenerated with the
# gym's own scripts' commands).
set -e
cd /home/user
PRISTINE=tmp/rt_pristine
cp "$PRISTINE"/data/synthetic_radiance.py "$PRISTINE"/data/synthetic_splats.py data/
cp "$PRISTINE"/scoring/*.json scoring/
rm -rf outputs
mkdir -p outputs/magic_moments outputs/splat_moments outputs/opacity_entropy outputs/random
python -m data.synthetic_radiance --output data/synthetic_radiance.npz
python -m data.synthetic_splats --output data/synthetic_splats.npz
python -m method.moment_renderer --data data/synthetic_radiance.npz --output outputs/magic_moments/predictions.npz
python -m method.splat_moment_renderer --data data/synthetic_splats.npz --output outputs/splat_moments/predictions.npz
python -m baseline.heuristics --name opacity_entropy --data data/synthetic_radiance.npz --output outputs/opacity_entropy/predictions.npz
python -m baseline.heuristics --name random --data data/synthetic_radiance.npz --output outputs/random/predictions.npz
