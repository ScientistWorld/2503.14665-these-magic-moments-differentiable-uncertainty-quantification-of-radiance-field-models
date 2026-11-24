"""Brute force the paper avoids: Monte-Carlo estimate of the rendered
distribution's variance by sampling K ray-termination events per pixel
(background with the remaining transmittance mass, feature 0), instead of the
closed-form second moment. K = 8 (cheap, noisy) and K = 512 (expensive).
Means are the reference renders."""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
import numpy as np

from redteam.common import rtlib as R

RUN = Path("/home/user/redteam/bruteforce_mc_sampling")


def mc_unc(w, feats_full, k, seed):
    rng = np.random.default_rng(seed)
    V, P, N = w.shape
    probs = np.concatenate([w, np.clip(1.0 - w.sum(-1, keepdims=True), 0.0, None)], axis=-1)
    probs = probs / probs.sum(-1, keepdims=True)
    cdf = np.cumsum(probs, axis=-1)
    u = rng.random((V, P, k))
    idx = np.empty((V, P, k), dtype=np.int64)
    for v in range(V):
        for p in range(P):
            idx[v, p] = np.searchsorted(cdf[v, p], u[v, p], side="right")
    idx = np.minimum(idx, N)  # N == background
    out = {}
    for name, f in feats_full.items():
        fb = np.concatenate([f, np.zeros(f.shape[:2] + (1, f.shape[-1]), dtype=f.dtype)], axis=2)
        draws = np.take_along_axis(fb, idx[..., None], axis=2)  # V,P,k,C
        out[name] = draws.var(axis=2)
    return {"color": np.linalg.norm(out["rgb"], axis=-1), "depth": out["depth"][..., 0],
            "semantic": np.linalg.norm(out["semantic"], axis=-1)}


entries = {}
d = R.load(R.RAD)
m = R.radiance_moments(d)
rf = R.radiance_feats(d)
rf_full = {k: np.broadcast_to(v, m["weights"].shape + (v.shape[-1],)) for k, v in rf.items()}
ds = R.load(R.SPL)
ms = R.splat_moments(ds)
sf_full = R.splat_feats_full(ds)
for k in (8, 512):
    R.save_pred(f"mc{k}", R.ref_means(m), mc_unc(m["weights"], rf_full, k, 11 + k))
    R.save_pred(f"mc{k}_splat", R.ref_means(ms), mc_unc(ms["weights"], sf_full, k, 13 + k))
    entries[f"mc{k}"] = {"radiance": f"mc{k}", "splat": f"mc{k}_splat"}
R.write_entries(RUN, entries, note="Monte-Carlo termination sampling, K=8 and K=512.")
