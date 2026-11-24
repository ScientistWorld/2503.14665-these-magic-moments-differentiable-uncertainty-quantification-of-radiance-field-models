#!/bin/bash
# Hidden test. Runs with no arguments: every method registered as
# scripts/methods/<name>.sh is run on the held-out scenes in eval/test/assets
# and scored; results go to scoring/scores_test.json (one entry per method).
# A method that crashes or writes missing/invalid/non-finite outputs is scored
# as a failed run (worst value of every metric). Extra arguments are passed to
# the evaluator (e.g. --dump-per-image PATH for diagnostics).
set -e
cd /home/user
mkdir -p scoring
python -m eval.test.evaluate --scores scoring/scores_test.json "$@"
