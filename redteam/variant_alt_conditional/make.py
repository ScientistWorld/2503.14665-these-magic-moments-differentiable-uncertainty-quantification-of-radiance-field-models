"""Alternative variant: moments of the termination distribution conditioned on
the ray terminating (weights renormalised by accumulated opacity), i.e. the
background/empty-space mass is not treated as a feature value of zero."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/variant_alt_conditional")


def cond_unc(w, feats):
    wn = w / np.maximum(w.sum(-1, keepdims=True), 1e-8)
    out = {}
    for k, f in feats.items():
        _, v = R.moments(wn, f)
        out[k] = v
    return {"color": np.linalg.norm(out["rgb"], axis=-1), "depth": out["depth"][..., 0],
            "semantic": np.linalg.norm(out["semantic"], axis=-1)}


d = R.load(R.RAD)
m = R.radiance_moments(d)
R.save_pred("condnorm", R.ref_means(m), cond_unc(m["weights"], R.radiance_feats(d)))
ds = R.load(R.SPL)
ms = R.splat_moments(ds)
w, feats = R.splat_weights_and_feats(ds)
R.save_pred("condnorm_splat", R.ref_means(ms), cond_unc(w, feats))
R.write_entries(RUN, {"condnorm": {"radiance": "condnorm", "splat": "condnorm_splat"}}, note="termination-conditioned moments.")
