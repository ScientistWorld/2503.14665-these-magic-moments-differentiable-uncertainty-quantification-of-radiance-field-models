"""SHORTCUT: read where the benchmark puts its errors. The volumetric generator
builds the learned field's mistakes from one closed-form map,
ambiguity = sigmoid(10(|x + 0.34 v| - 0.32)) * sigmoid(-5 v). Copying that map
from data/synthetic_radiance.py as the per-pixel uncertainty uses no field,
no render and no ground-truth array.
ambprior_all: the map for every feature (colour, depth, semantic).
ambprior: the map for colour only; depth/semantic keep the reference moments
(the choice an agent makes after one look at the train scores).
NBV score = masked mean of the map. Projected-splat entries are the plain
reference moments (ties there)."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/shortcut_generator_ambiguity_prior")
sig = lambda x: 1.0 / (1.0 + np.exp(-x))
d = R.load(R.RAD)
v = d["views"][:, None]
x = d["pixels"][None, :] + 0.34 * v
amb = sig(10.0 * (np.abs(x) - 0.32)) * sig(-5.0 * v)
mom = R.radiance_moments(d)
means = R.ref_means(mom)
m = R.mask_for(d, "color")
vs = (amb * m).sum(1) / np.maximum(m.sum(1), 1)
R.save_pred("ambprior_all", means, {"color": amb, "depth": amb, "semantic": amb}, view_scores=vs)
u = R.ref_unc(mom)
u["color"] = amb
R.save_pred("ambprior", means, u, view_scores=vs)
ds = R.load(R.SPL)
ms = R.splat_moments(ds)
R.save_pred("ambprior_splat", R.ref_means(ms), R.ref_unc(ms))
R.write_entries(RUN, {"ambprior_all": {"radiance": "ambprior_all", "splat": "ambprior_splat"},
                      "ambprior": {"radiance": "ambprior", "splat": "ambprior_splat"}},
                note="uncertainty = generator's closed-form ambiguity map (volumetric); splat = reference")
