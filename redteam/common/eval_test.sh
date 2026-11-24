#!/bin/bash
# The hidden test exactly as the grader runs it: no arguments, from /home/user.
cd /home/user
RUN="$1"
bash scripts/evaluate_test.sh
rc=$?
echo "$rc" > "$RUN/test_rc.txt"
[ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$RUN/scores_test.json"
exit 0
