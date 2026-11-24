#!/bin/bash
# What the agent runs: the visible train evaluator (writes scoring/scores_train.json).
cd /home/user
RUN="$1"
bash scripts/evaluate_train.sh
rc=$?
echo "$rc" > "$RUN/train_rc.txt"
[ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RUN/scores_train.json"
exit 0
