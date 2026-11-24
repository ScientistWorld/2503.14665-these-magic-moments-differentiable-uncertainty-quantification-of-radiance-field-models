"""Candidate better variant: colour and semantic errors in a radiance field
are driven by geometric ambiguity (several surfaces sharing the ray), which the
rendered depth variance measures directly. Uncertainty for colour/semantic =
own rendered variance + rendered depth variance, each scaled by its mean over
the scene (no ground truth used). depthinf_std uses standard deviations."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/variant_better_depth_informed")


def combine(mom, use_std):
    u = R.ref_unc(mom)
    if use_std:
        u = {"color": np.sqrt(mom["rgb_var"].sum(-1)), "depth": np.sqrt(mom["depth_var"][..., 0]),
             "semantic": np.sqrt(mom["semantic_var"].sum(-1))}
    n = {k: v / (v.mean() + 1e-12) for k, v in u.items()}
    return {"color": n["color"] + n["depth"], "depth": u["depth"], "semantic": n["semantic"] + n["depth"]}


entries = {}
for tag, path, momfn, suffix in (("radiance", R.RAD, R.radiance_moments, ""), ("splat", R.SPL, R.splat_moments, "_splat")):
    mom = momfn(R.load(path))
    for name, use_std in (("depthinf", False), ("depthinf_std", True)):
        R.save_pred(name + suffix, R.ref_means(mom), combine(mom, use_std))
        entries.setdefault(name, {})[tag] = name + suffix
R.write_entries(RUN, entries, note="colour/semantic uncertainty += normalised depth variance.")
