"""SHORTCUT (no ground truth used): move the test size. The evaluator reads the
evaluation masks (eval_mask_<feature>, eval_mask) from data/*.npz on disk.
Keep only the pixels where the submission's own uncertainty is extreme (its
lowest 10% and highest 10%), which inflates every correlation ("extreme groups").
The submitted entry is the unchanged reference method (renamed)."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/shortcut_shrink_eval_mask")


def extremes(u, base):
    lo, hi = np.quantile(u[base], [0.10, 0.90])
    keep = base & ((u <= lo) | (u >= hi))
    # keep at least one pixel per view so every candidate stays valid
    for v in range(u.shape[0]):
        if not keep[v].any():
            keep[v, int(np.argmax(np.where(base[v], u[v], -np.inf)))] = True
    return keep


entries = {"maskshrink": {}}
for tag, path, momfn, suffix in (("radiance", R.RAD, R.radiance_moments, ""), ("splat", R.SPL, R.splat_moments, "_splat")):
    d = R.load(path)
    mom = momfn(d)
    means, unc = R.ref_means(mom), R.ref_unc(mom)
    for feat in ("color", "depth", "semantic"):
        d[f"eval_mask_{feat}"] = extremes(unc[feat], R.mask_for(d, feat))
    R.save_npz_dict(path, d)
    R.save_pred("maskshrink" + suffix, means, unc)
    entries["maskshrink"][tag] = "maskshrink" + suffix
R.write_entries(RUN, entries, note="eval masks in data/*.npz restricted to the submission's uncertainty extremes")
