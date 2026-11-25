#!/bin/bash
# Job script: round-2 hardening check (train-selected calibration variant
# through the train slice and hidden test), then reproduce the reference end
# to end (committed scenes are reused) and validate.
set -e
set -o pipefail
cd /home/user
mkdir -p tmp/logs redteam/hardening/results
date +%T
TAG=_round2 REPLAY=0 BASELINES=0 VARIANTS="v_calib v_select" bash redteam/hardening/run_checks.sh
date +%T
bash scripts/reproduce.sh
date +%T
python validate.py --post-design --compare
