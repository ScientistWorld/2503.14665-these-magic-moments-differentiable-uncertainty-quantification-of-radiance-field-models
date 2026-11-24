#!/bin/bash
# Weaker variants: reference uncertainty degraded by multiplicative noise; random uncertainty.
cd /home/user
RUN=redteam/variant_weaker_noise
python $RUN/make.py
bash redteam/common/eval_train.sh $RUN
bash redteam/common/eval_test.sh $RUN
