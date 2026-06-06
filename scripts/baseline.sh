#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

NAME="${1:-opacity_entropy}"

mkdir -p data "outputs/${NAME}"

if [ ! -f data/synthetic_radiance.npz ]; then
  python -m data.synthetic_radiance --output data/synthetic_radiance.npz
fi

python -m baseline.heuristics \
  --name "${NAME}" \
  --data data/synthetic_radiance.npz \
  --output "outputs/${NAME}/predictions.npz"

bash scripts/evaluate.sh
