#!/bin/bash
# Job script (resumable after preemption: finished steps are skipped).
#   checks   - hardening checks through the train slice and hidden test
#   build    - build any missing scenes (committed scenes are reused)
#   eval_*   - reproduce the reference: scores.json, scores_train.json, scores_test.json
set -e
set -o pipefail
cd /home/user
MK=tmp/job_markers/final_semantic_fg
mkdir -p "$MK"
step() {
  local name="$1"; shift
  if [ -f "$MK/$name" ]; then echo "=== step $name already done"; return 0; fi
  echo "=== step $name $(date +%T)"
  "$@"
  touch "$MK/$name"
}
step checks env REPLAY=0 bash redteam/hardening/run_checks.sh
step build bash scripts/build_data.sh
step eval_std bash scripts/evaluate.sh
step eval_train bash scripts/evaluate_train.sh
step eval_test bash scripts/evaluate_test.sh
date +%T
python validate.py --post-design --compare || true
