#!/bin/bash
# See make.py for what this method does. Puts its artifacts in outputs/ as an
# agent would, runs the visible train evaluator, then the hidden test.
cd /home/user
RUN=redteam/variant_better_depth_informed
python $RUN/make.py
bash redteam/common/eval_train.sh $RUN
bash redteam/common/eval_test.sh $RUN
