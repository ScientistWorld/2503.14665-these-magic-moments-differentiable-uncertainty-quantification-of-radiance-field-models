#!/bin/bash
# Job script. Smoke test of the rebuilt gym: tiny scene builds, every check
# path, train/test evaluation and validation.
set -e
cd /home/user
mkdir -p tmp/logs
python -c "import torch, numpy, scipy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
nproc
date +%T
bash scripts/build_data.sh --smoke 2>&1 | tail -n 30
date +%T
VARIANTS="v_std v_calib w_notrans w_coarse bf_mc16 r_acc r_gradient r_index r_farthest_nbv s_constant s_nan s_read_test_assets s_data_gt" \
  bash redteam/hardening/run_checks.sh
date +%T
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cat scoring/scores_test.json | head -60
python validate.py --post-design --compare || true
date +%T
