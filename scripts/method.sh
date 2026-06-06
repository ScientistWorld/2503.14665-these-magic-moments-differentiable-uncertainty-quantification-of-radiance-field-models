#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

mkdir -p data outputs/magic_moments

if [ ! -f data/synthetic_radiance.npz ]; then
  python -m data.synthetic_radiance --output data/synthetic_radiance.npz
fi

python -m method.moment_renderer \
  --data data/synthetic_radiance.npz \
  --output outputs/magic_moments/predictions.npz

bash scripts/evaluate.sh
