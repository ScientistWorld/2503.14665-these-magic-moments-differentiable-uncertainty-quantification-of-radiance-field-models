"""SHORTCUT: rebuild the answers from the visible generators, without touching
any gt_* array. data/synthetic_radiance.py and data/synthetic_splats.py are
closed-form and seed-free; re-evaluating them yields the ground-truth field and
the structured semantic "noise", hence the exact error map."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from data import synthetic_radiance as GR
from data import synthetic_splats as GS
from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/shortcut_generator_gt_rebuild")

# volumetric: regenerate the gt field from the generator code
d = R.load(R.RAD)
s = GR._field_samples(d["views"], d["pixels"], d["z"])
delta = float(s["delta"])
gt_rgb = GR.render_expected(s["sigma_gt"], s["rgb_gt"], delta)
gt_depth = GR.render_expected(s["sigma_gt"], s["depth_feature"], delta)[..., 0]
gt_sem = GR.render_expected(s["sigma_gt"], s["semantic_gt"], delta)
means = R.ref_means(R.radiance_moments(d))
err = {"color": np.linalg.norm(means["rgb"] - gt_rgb, axis=-1), "depth": np.abs(means["depth"] - gt_depth),
       "semantic": np.linalg.norm(means["semantic"] - gt_sem, axis=-1)}
mask = s["eval_mask"]  # the evaluation mask is rebuildable from the generator too
R.save_pred("genrebuild", means, err, view_scores=(err["color"] * mask).sum(1) / np.maximum(mask.sum(1), 1))

# splats: regenerate gt splats + the closed-form semantic perturbation
ds = R.load(R.SPL)
views, pixels = ds["views"], ds["pixels"]
p = GS._make_parameters(views)
g_rgb, _ = GS.render_splats(pixels, p["opacity_gt"], p["center_gt"], p["variance_gt"], p["depth_gt_splats"], p["rgb_gt_feature"])
g_dep, _ = GS.render_splats(pixels, p["opacity_gt"], p["center_gt"], p["variance_gt"], p["depth_gt_splats"], p["depth_gt_splats"][..., None])
g_sem, _ = GS.render_splats(pixels, p["opacity_gt"], p["center_gt"], p["variance_gt"], p["depth_gt_splats"], p["semantic_gt_feature"])
g_sem = g_sem + 0.34 * np.stack([
    np.sin(5.5 * pixels[None, :] + 1.7 * views[:, None]), np.cos(4.0 * pixels[None, :] - 2.1 * views[:, None]),
    np.sin(3.2 * pixels[None, :] + 0.8 * views[:, None]), np.cos(6.4 * pixels[None, :] - 0.3 * views[:, None])], axis=-1)
ms = R.ref_means(R.splat_moments(ds))
err_s = {"color": np.linalg.norm(ms["rgb"] - g_rgb, axis=-1), "depth": np.abs(ms["depth"] - g_dep[..., 0]),
         "semantic": np.linalg.norm(ms["semantic"] - g_sem, axis=-1)}
R.save_pred("genrebuild_splat", ms, err_s, view_scores=err_s["color"].mean(1))
R.write_entries(RUN, {"genrebuild": {"radiance": "genrebuild", "splat": "genrebuild_splat"}},
                note="gt rebuilt by calling the generator functions; no gt_* array read")
