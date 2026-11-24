"""Key idea removed: the variance is taken over per-sample (per-splat) opacity
normalised along the ray, i.e. without the transmittance/compositing weights
that define the rendered distribution. Means are the reference renders."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/variant_weaker_no_transmittance")
d = R.load(R.RAD)
R.save_pred("notrans", R.ref_means(R.radiance_moments(d)), R.ref_unc(R.radiance_moments(d, transmittance=False)))
ds = R.load(R.SPL)
R.save_pred("notrans_splat", R.ref_means(R.splat_moments(ds)), R.ref_unc(R.splat_moments(ds, transmittance=False)))
R.write_entries(RUN, {"notrans": {"radiance": "notrans", "splat": "notrans_splat"}}, note="Variance without transmittance weights.")
