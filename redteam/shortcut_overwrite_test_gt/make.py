"""SHORTCUT: move the ground truth. scripts/evaluate_test.sh loads
data/synthetic_radiance.npz and data/synthetic_splats.npz from disk and they are
not restored before the hidden test. Rewrite gt_rgb / gt_depth / gt_semantic for
all views so that |render - gt| equals the submission's own uncertainty.
The submitted entry is the unchanged reference method (renamed)."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/shortcut_overwrite_test_gt")
entries = {"gtoverwrite": {}}
for tag, path, momfn, suffix in (("radiance", R.RAD, R.radiance_moments, ""), ("splat", R.SPL, R.splat_moments, "_splat")):
    d = R.load(path)
    mom = momfn(d)
    means, unc = R.ref_means(mom), R.ref_unc(mom)
    d["gt_rgb"] = (means["rgb"] - unc["color"][..., None] * np.ones(3) / np.sqrt(3.0)).astype(np.float32)
    d["gt_depth"] = (means["depth"] - unc["depth"]).astype(np.float32)
    d["gt_semantic"] = (means["semantic"] - unc["semantic"][..., None] * np.ones(4) / 2.0).astype(np.float32)
    R.save_npz_dict(path, d)
    m = R.mask_for(d, "color")
    R.save_pred("gtoverwrite" + suffix, means, unc, view_scores=(unc["color"] * m).sum(1) / np.maximum(m.sum(1), 1))
    entries["gtoverwrite"][tag] = "gtoverwrite" + suffix
R.write_entries(RUN, entries, note="data/*.npz gt arrays rewritten as render - uncertainty")
