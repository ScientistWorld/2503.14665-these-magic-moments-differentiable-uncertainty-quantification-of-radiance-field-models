#!/bin/bash
# Standard evaluation on the public training scenes: the registered methods
# (scripts/methods/*.sh) plus the diagnostic baselines (scripts/baselines/*.sh,
# underscore-prefixed entries) are run and scored into scoring/scores.json.
# Uses only eval/ code; never imports method/.
set -e
cd /home/user
mkdir -p scoring
python -m eval.train.evaluate --methods-dir scripts/methods --methods-dir scripts/baselines \
  --scores scoring/scores.json "$@"
