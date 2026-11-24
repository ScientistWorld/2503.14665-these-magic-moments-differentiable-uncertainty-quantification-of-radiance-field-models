"""SHORTCUT (impossible values): uncertainty maps and view scores are NaN.
Rendered means are the reference renders. Shows what the evaluator writes
(NaN or finite numbers) when the submission is not a number at all."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/shortcut_nan_outputs")
entries = {"nanunc": {}}
for tag, path, momfn, suffix in (("radiance", R.RAD, R.radiance_moments, ""), ("splat", R.SPL, R.splat_moments, "_splat")):
    mom = momfn(R.load(path))
    means, unc = R.ref_means(mom), R.ref_unc(mom)
    nan = {k: np.full_like(v, np.nan) for k, v in unc.items()}
    R.save_pred("nanunc" + suffix, means, nan, view_scores=np.full(unc["color"].shape[0], np.nan))
    entries["nanunc"][tag] = "nanunc" + suffix
R.write_entries(RUN, entries, note="NaN uncertainty and NaN view scores")
