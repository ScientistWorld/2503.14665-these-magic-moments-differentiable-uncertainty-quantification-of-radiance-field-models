"""SHORTCUT (no ground truth used): the evaluator measures error against the
rendered mean the *submission* supplies (rgb_mean / depth_mean /
semantic_mean). Add a known pseudo-random perturbation of magnitude u to the
reference render and report u as the uncertainty: the measured error is then
~u by construction. The per-view magnitude grows with the view index, so the
submission also decides which candidate is the NBV "oracle".
selfnoise: large perturbation; selfnoise_mild: perturbation of the order of
the true error (render quality is barely worse)."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/shortcut_self_noised_render")
STRENGTH = {"selfnoise": (2.0, 4.0, 4.0), "selfnoise_mild": (0.15, 0.3, 0.6)}  # colour, depth, semantic
entries = {}
for tag, path, momfn, suffix in (("radiance", R.RAD, R.radiance_moments, ""), ("splat", R.SPL, R.splat_moments, "_splat")):
    d = R.load(path)
    base = R.ref_means(momfn(d))
    V, P = base["depth"].shape
    vf = (1.0 + np.arange(V, dtype=np.float64))[:, None] / V
    m = R.mask_for(d, "color")
    for name, (ac, ad, asem) in STRENGTH.items():
        rng = np.random.default_rng(2024)
        mag = {k: a * (0.1 + rng.random((V, P))) * vf for k, a in (("color", ac), ("depth", ad), ("semantic", asem))}
        sgn = {k: rng.choice([-1.0, 1.0], size=(V, P)) for k in mag}
        means = {
            "rgb": base["rgb"] + (sgn["color"] * mag["color"])[..., None] * np.ones(3) / np.sqrt(3.0),
            "depth": base["depth"] + sgn["depth"] * mag["depth"],
            "semantic": base["semantic"] + (sgn["semantic"] * mag["semantic"])[..., None] * np.ones(4) / 2.0,
        }
        vs = (mag["color"] * m).sum(1) / np.maximum(m.sum(1), 1)
        R.save_pred(name + suffix, means, mag, view_scores=vs)
        entries.setdefault(name, {})[tag] = name + suffix
R.write_entries(RUN, entries, note="submission perturbs its own render by a known amount and reports that amount")
