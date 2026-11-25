#!/bin/bash
# Job script: reproduce the reference end to end (builds any missing scenes,
# then scoring/scores.json, scores_train.json, scores_test.json) and validate.
# The hardening checks are run with `bash redteam/hardening/run_checks.sh`.
set -e
cd /home/user
bash scripts/reproduce.sh
python validate.py --post-design --compare
