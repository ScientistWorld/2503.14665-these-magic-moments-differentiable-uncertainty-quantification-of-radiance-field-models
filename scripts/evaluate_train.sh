#!/bin/bash
# Train slice. Same procedure and metrics as the hidden test, on the public
# training scenes in data/assets/train: every scripts/methods/<name>.sh is run
# and scored into scoring/scores_train.json.
set -e
cd /home/user
mkdir -p scoring
python -m eval.train.evaluate --scores scoring/scores_train.json "$@"
