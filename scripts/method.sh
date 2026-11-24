#!/bin/bash
# Run the paper's method (rendered-moment variance) through the standard
# evaluation. The method itself is method/predict.py, registered for the
# train/test evaluators as scripts/methods/ours_moments.sh.
set -e
cd /home/user
bash scripts/evaluate.sh
