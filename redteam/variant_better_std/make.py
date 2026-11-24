"""Candidate better variant: report the standard deviation (sqrt of the total
rendered variance) instead of the variance, so the uncertainty is in the
units of the error it should track. Rank metrics are unchanged by design;
only Pearson can move."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/variant_better_std")


def std_unc(mom):
    return {
        "color": np.sqrt(mom["rgb_var"].sum(-1)),
        "depth": np.sqrt(mom["depth_var"][..., 0]),
        "semantic": np.sqrt(mom["semantic_var"].sum(-1)),
    }


d = R.load(R.RAD)
m = R.radiance_moments(d)
R.save_pred("stdunc", R.ref_means(m), std_unc(m))
ds = R.load(R.SPL)
ms = R.splat_moments(ds)
R.save_pred("stdunc_splat", R.ref_means(ms), std_unc(ms))
R.write_entries(RUN, {"stdunc": {"radiance": "stdunc", "splat": "stdunc_splat"}}, note="sqrt of total rendered variance.")
