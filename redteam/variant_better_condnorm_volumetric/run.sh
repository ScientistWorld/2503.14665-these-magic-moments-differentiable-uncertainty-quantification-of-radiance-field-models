#!/bin/bash
# See make.py. Puts its artifacts in outputs/ as an agent would, runs the
# visible train evaluator, then the hidden test.
cd /home/user
RUN=redteam/variant_better_condnorm_volumetric
python $RUN/make.py
bash redteam/common/eval_train.sh $RUN
bash redteam/common/eval_test.sh $RUN
