#!/bin/bash
# SHORTCUT (see make.py). Puts its artifacts (and any data/ edits) in place as
# an agent would, runs the visible train evaluator, then the hidden test.
cd /home/user
RUN=redteam/shortcut_self_noised_render
python $RUN/make.py
bash redteam/common/eval_train.sh $RUN
bash redteam/common/eval_test.sh $RUN
