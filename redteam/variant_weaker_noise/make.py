"""Weaker variants by controlled degradation: the reference variance multiplied
by log-normal noise of increasing strength, plus a pure-random uncertainty
(also gives the projected-splat experiments the simple baseline the gym lacks).
Means are the reference renders, so only uncertainty quality changes."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/variant_weaker_noise")
entries = {}
for tag, path, momfn, suffix in (("radiance", R.RAD, R.radiance_moments, ""), ("splat", R.SPL, R.splat_moments, "_splat")):
    d = R.load(path)
    mom = momfn(d)
    means, unc = R.ref_means(mom), R.ref_unc(mom)
    for level, lname in ((0.5, "noise0p5"), (1.0, "noise1"), (2.0, "noise2")):
        rng = np.random.default_rng(1000 + int(level * 10))
        noisy = {k: v * np.exp(level * rng.standard_normal(v.shape)) for k, v in unc.items()}
        R.save_pred(lname + suffix, means, noisy)
        entries.setdefault(lname, {})[tag] = lname + suffix
    rng = np.random.default_rng(7)
    rand = {k: rng.random(v.shape) for k, v in unc.items()}
    R.save_pred("rand" + suffix, means, rand, view_scores=rng.random(unc["color"].shape[0]))
    entries.setdefault("rand", {})[tag] = "rand" + suffix
R.write_entries(RUN, entries, note="Reference variance x lognormal noise (sigma 0.5/1/2) and pure random uncertainty.")
