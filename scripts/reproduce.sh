#!/bin/bash
# Reproduce the reference end to end:
#   1. build any missing benchmark scenes (committed assets are reused),
#   2. score the paper's method and the baselines on the training scenes
#      (scoring/scores.json),
#   3. train slice and hidden test for every registered method
#      (scoring/scores_train.json, scoring/scores_test.json).
set -e
cd /home/user
bash scripts/build_data.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
