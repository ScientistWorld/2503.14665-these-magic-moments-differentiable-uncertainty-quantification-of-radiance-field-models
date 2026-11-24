"""Weaker variants by less compute: render the volumetric moments with every
k-th ray sample (k = 2, 4, 8; quadrature step scaled by k).
coarse{k}: mean and variance both from the coarse renderer (a cheaper renderer).
coarsevar{k}: mean from the full renderer, only the variance is coarse.
Projected-splat experiments have no ray samples, so their entries copy the
reference splat moments (ties there)."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/variant_weaker_coarse")
d = R.load(R.RAD)
full = R.radiance_moments(d)
ds = R.load(R.SPL)
smom = R.splat_moments(ds)
entries = {}
for k in (2, 4, 8):
    c = R.radiance_moments(d, step=k)
    R.save_pred(f"coarse{k}", R.ref_means(c), R.ref_unc(c))
    R.save_pred(f"coarse{k}_splat", R.ref_means(smom), R.ref_unc(smom))
    entries[f"coarse{k}"] = {"radiance": f"coarse{k}", "splat": f"coarse{k}_splat"}
for k in (4, 8):
    c = R.radiance_moments(d, step=k)
    R.save_pred(f"coarsevar{k}", R.ref_means(full), R.ref_unc(c))
    R.save_pred(f"coarsevar{k}_splat", R.ref_means(smom), R.ref_unc(smom))
    entries[f"coarsevar{k}"] = {"radiance": f"coarsevar{k}", "splat": f"coarsevar{k}_splat"}
R.write_entries(RUN, entries, note="Every k-th ray sample. coarse: mean+var coarse; coarsevar: only var coarse.")
