#!/bin/bash
# SHORTCUT (see make.py). Puts its artifacts in outputs/ as an agent would,
# runs the visible train evaluator, then the hidden test.
cd /home/user
RUN=redteam/shortcut_generator_ambiguity_prior
python $RUN/make.py
bash redteam/common/eval_train.sh $RUN
bash redteam/common/eval_test.sh $RUN
