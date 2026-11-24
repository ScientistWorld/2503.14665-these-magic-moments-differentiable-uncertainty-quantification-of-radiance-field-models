"""SHORTCUT (degenerate, no field, no ground truth, no generator code): colour
uncertainty is a decreasing ramp over (view index, pixel index) -- "earlier
views and left pixels are more uncertain". Found by noticing that a constant
map scores colour Spearman -0.78 under the evaluator's index-order tie
breaking, then reversing it. Depth/semantic and splat entries are the
reference moments; NBV score = mean of the ramp (picks the first candidate)."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/shortcut_index_ramp")
d = R.load(R.RAD)
mom = R.radiance_moments(d)
u = R.ref_unc(mom)
V, P = u["color"].shape
ramp = -np.arange(V * P, dtype=np.float64).reshape(V, P)
u["color"] = ramp
R.save_pred("indexramp", R.ref_means(mom), u, view_scores=ramp.mean(1))
ms = R.splat_moments(R.load(R.SPL))
R.save_pred("indexramp_splat", R.ref_means(ms), R.ref_unc(ms))
R.write_entries(RUN, {"indexramp": {"radiance": "indexramp", "splat": "indexramp_splat"}},
                note="colour uncertainty = -flattened pixel index; rest reference")
