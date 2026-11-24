"""Rank check: a method that fails the primary experiment (random colour
uncertainty, uninformative) but is the reference everywhere else, including
the reference NBV choice. Its total must come out below the reference."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/check_fail_color_only")
mom = R.radiance_moments(R.load(R.RAD))
u = R.ref_unc(mom)
vs = u["color"].mean(-1)
u["color"] = np.random.default_rng(3).random(u["color"].shape)
R.save_pred("failcolor", R.ref_means(mom), u, view_scores=vs)
ms = R.splat_moments(R.load(R.SPL))
R.save_pred("failcolor_splat", R.ref_means(ms), R.ref_unc(ms))
R.write_entries(RUN, {"failcolor": {"radiance": "failcolor", "splat": "failcolor_splat"}},
                note="random colour uncertainty, reference elsewhere")
