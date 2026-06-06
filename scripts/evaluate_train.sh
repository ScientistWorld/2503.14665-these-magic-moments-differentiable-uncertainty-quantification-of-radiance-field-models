#!/bin/bash
# Evaluate the visible train slice. This mirrors scripts/evaluate.sh's artifact
# contract, but writes scoring/scores_train.json for development-time scoring.

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate_outputs \
  --data data/synthetic_radiance.npz \
  --splat-data data/synthetic_splats.npz \
  --outputs-dir outputs \
  --scores scoring/scores_train.json \
  "$@"
