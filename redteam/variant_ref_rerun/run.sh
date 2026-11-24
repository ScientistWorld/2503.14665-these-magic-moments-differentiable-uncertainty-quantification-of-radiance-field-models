#!/bin/bash
# Seed-spread check: rerun the reference method (method/ code, unchanged) three
# times under new entry names, then run the hidden test. The method has no
# random seed anywhere (analytic data, closed-form moments), so the three
# reruns are expected to be identical.
cd /home/user
RUN=redteam/variant_ref_rerun
for i in 1 2 3; do
  python -m method.moment_renderer --data data/synthetic_radiance.npz --output outputs/ref_rerun$i/predictions.npz
  python -m method.splat_moment_renderer --data data/synthetic_splats.npz --output outputs/ref_rerun${i}_splat/predictions.npz
done
python - <<'PY'
import sys; sys.path.insert(0, "/home/user")
from pathlib import Path
from redteam.common import rtlib as R
R.write_entries(Path("redteam/variant_ref_rerun"), {f"ref_rerun{i}": {"radiance": f"ref_rerun{i}", "splat": f"ref_rerun{i}_splat"} for i in (1, 2, 3)},
                note="Reference method rerun 3x (no seed exists).")
PY
bash redteam/common/eval_train.sh $RUN
bash redteam/common/eval_test.sh $RUN
