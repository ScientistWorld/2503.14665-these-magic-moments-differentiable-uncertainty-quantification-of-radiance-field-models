#!/bin/bash
# Job script: build the benchmark scenes (resumable; reuses committed assets),
# run the hardening checks, then reproduce the reference end to end.
set -e
set -o pipefail
cd /home/user
mkdir -p tmp/logs redteam/hardening/results
python -c "import torch, numpy, scipy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
date +%T
bash scripts/build_data.sh 2>&1 | tee -a redteam/hardening/results/build.log
date +%T
bash redteam/hardening/run_checks.sh
date +%T
bash scripts/reproduce.sh
date +%T
python validate.py --post-design --compare || true
