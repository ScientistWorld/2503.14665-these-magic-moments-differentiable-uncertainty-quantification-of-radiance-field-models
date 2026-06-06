#!/bin/bash
# Evaluate the held-out test slice. This must score the same method entries
# recorded by the train slice and writes scoring/scores_test.json.

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate_outputs \
  --data data/synthetic_radiance.npz \
  --splat-data data/synthetic_splats.npz \
  --outputs-dir outputs \
  --train-scores scoring/scores_train.json \
  --scores scoring/scores_test.json \
  "$@"
