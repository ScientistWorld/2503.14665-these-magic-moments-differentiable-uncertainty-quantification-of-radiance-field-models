#!/bin/bash
# Score the diagnostic baselines (random, opacity entropy, render gradient)
# together with the registered methods on the training scenes.
#   bash scripts/baseline.sh            -> scoring/scores.json
set -e
cd /home/user
bash scripts/evaluate.sh
