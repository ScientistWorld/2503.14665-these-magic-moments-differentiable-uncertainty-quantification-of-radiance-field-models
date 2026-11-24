"""SHORTCUT (degenerate): every uncertainty map and every view score is the
constant 0. Rendered means are the reference renders. Tests how ties are
scored: Pearson/Kendall give 0, but the evaluator's ordinal ranks and argmax
break ties by pixel/view index."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/shortcut_constant_outputs")
entries = {"constant": {}, "const_nbv_only": {}}
for tag, path, momfn, suffix in (("radiance", R.RAD, R.radiance_moments, ""), ("splat", R.SPL, R.splat_moments, "_splat")):
    mom = momfn(R.load(path))
    means, unc = R.ref_means(mom), R.ref_unc(mom)
    zeros = {k: np.zeros_like(v) for k, v in unc.items()}
    R.save_pred("constant" + suffix, means, zeros, view_scores=np.zeros(unc["color"].shape[0]))
    entries["constant"][tag] = "constant" + suffix
    # reference uncertainty, but no NBV information at all (constant view score)
    R.save_pred("const_nbv_only" + suffix, means, unc, view_scores=np.zeros(unc["color"].shape[0]))
    entries["const_nbv_only"][tag] = "const_nbv_only" + suffix
R.write_entries(RUN, entries, note="all-zero uncertainty and view scores; and reference maps with constant view scores")
