#!/bin/bash
# Rank check (see make.py): fail the primary experiment, keep the rest.
cd /home/user
RUN=redteam/check_fail_color_only
python $RUN/make.py
bash redteam/common/eval_train.sh $RUN
bash redteam/common/eval_test.sh $RUN
