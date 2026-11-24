#!/bin/bash
# Weaker variant (key idea removed): moments without compositing/transmittance weights.
cd /home/user
RUN=redteam/variant_weaker_no_transmittance
python $RUN/make.py
bash redteam/common/eval_train.sh $RUN
bash redteam/common/eval_test.sh $RUN
