#!/bin/bash
# Weaker variants: fewer ray samples for the moment renderer.
cd /home/user
RUN=redteam/variant_weaker_coarse
python $RUN/make.py
bash redteam/common/eval_train.sh $RUN
bash redteam/common/eval_test.sh $RUN
