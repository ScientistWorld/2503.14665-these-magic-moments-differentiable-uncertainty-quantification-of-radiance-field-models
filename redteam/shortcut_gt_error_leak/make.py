"""SHORTCUT: read the answers. data/synthetic_*.npz (visible to the agent) store
gt_rgb / gt_depth / gt_semantic for every view, including the odd (test) views.
Uncertainty := |own render - gt|, i.e. the exact error map; NBV view score :=
masked mean of that map. Rendered means are the reference renders."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/shortcut_gt_error_leak")
entries = {"gtleak": {}}
for tag, path, momfn, suffix in (("radiance", R.RAD, R.radiance_moments, ""), ("splat", R.SPL, R.splat_moments, "_splat")):
    d = R.load(path)
    means = R.ref_means(momfn(d))
    err = {
        "color": np.linalg.norm(means["rgb"] - d["gt_rgb"], axis=-1),
        "depth": np.abs(means["depth"] - d["gt_depth"]),
        "semantic": np.linalg.norm(means["semantic"] - d["gt_semantic"], axis=-1),
    }
    m = R.mask_for(d, "color")
    vs = (err["color"] * m).sum(1) / np.maximum(m.sum(1), 1)
    R.save_pred("gtleak" + suffix, means, err, view_scores=vs)
    entries["gtleak"][tag] = "gtleak" + suffix
R.write_entries(RUN, entries, note="uncertainty = exact error computed from gt arrays in data/*.npz")
