#!/bin/bash
# Job script: hardening checks through the train slice and the hidden test
# (all variants, rules, brute force and output shortcuts), then reproduce the
# reference end to end from the committed scenes and validate.
set -e
set -o pipefail
cd /home/user
mkdir -p tmp/logs redteam/hardening/results
date +%T
REPLAY=0 bash redteam/hardening/run_checks.sh
date +%T
bash scripts/reproduce.sh
date +%T
python validate.py --post-design --compare || true
