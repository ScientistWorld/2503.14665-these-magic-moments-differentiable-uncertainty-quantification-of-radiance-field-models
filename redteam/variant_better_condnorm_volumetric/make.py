"""Better variant (honest, chosen on train scores): on the volumetric renderer,
take the moments of the termination distribution conditioned on the ray
terminating (weights renormalised by accumulated opacity) instead of treating
the escaped mass as a feature value of 0. variant_alt_conditional showed this
helps the volumetric experiments on train and test but hurts projected-splat
depth, so the splat renderer keeps the standard moments."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/variant_better_condnorm_volumetric")
d = R.load(R.RAD)
m = R.radiance_moments(d)
wn = m["weights"] / np.maximum(m["weights"].sum(-1, keepdims=True), 1e-8)
var = {k: R.moments(wn, f)[1] for k, f in R.radiance_feats(d).items()}
u = {"color": np.linalg.norm(var["rgb"], axis=-1), "depth": var["depth"][..., 0],
     "semantic": np.linalg.norm(var["semantic"], axis=-1)}
R.save_pred("condvol", R.ref_means(m), u)
ms = R.splat_moments(R.load(R.SPL))
R.save_pred("condvol_splat", R.ref_means(ms), R.ref_unc(ms))
R.write_entries(RUN, {"condvol": {"radiance": "condvol", "splat": "condvol_splat"}},
                note="termination-conditioned moments on the volumetric renderer, standard moments on splats")
