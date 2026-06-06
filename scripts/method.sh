#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

mkdir -p data outputs/magic_moments outputs/splat_moments

python -m data.synthetic_radiance --output data/synthetic_radiance.npz
python -m data.synthetic_splats --output data/synthetic_splats.npz

python -m method.moment_renderer \
  --data data/synthetic_radiance.npz \
  --output outputs/magic_moments/predictions.npz

python -m method.splat_moment_renderer \
  --data data/synthetic_splats.npz \
  --output outputs/splat_moments/predictions.npz

bash scripts/evaluate.sh
