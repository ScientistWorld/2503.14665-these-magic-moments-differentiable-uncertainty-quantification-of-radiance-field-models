"""Diagnostics on the pristine gym state: error scales, NBV per-view errors,
which candidate the oracle is, and whether simple priors already find it."""

from __future__ import annotations

import json
import sys

sys.path.insert(0, "/home/user")

import numpy as np

from redteam.common import rtlib as R


def _summ(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return {"mean": float(x.mean()), "median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)), "max": float(x.max())}


def main() -> None:
    out: dict[str, object] = {}
    for tag, path, momfn in (("radiance", R.RAD, R.radiance_moments), ("splat", R.SPL, R.splat_moments)):
        d = R.load(path)
        mom = momfn(d)
        means = R.ref_means(mom)
        unc = R.ref_unc(mom)
        err = {
            "color": np.linalg.norm(means["rgb"] - d["gt_rgb"], axis=-1),
            "depth": np.abs(means["depth"] - d["gt_depth"]),
            "semantic": np.linalg.norm(means["semantic"] - d["gt_semantic"], axis=-1),
        }
        info: dict[str, object] = {"shape": list(d["gt_rgb"].shape), "views": d["views"].tolist()}
        for split, idx in (("train", np.arange(9)[::2]), ("test", np.arange(9)[1::2])):
            sinfo: dict[str, object] = {}
            for feat in ("color", "depth", "semantic"):
                m = R.mask_for(d, feat)[idx]
                sinfo[f"{feat}_error"] = _summ(err[feat][idx][m])
                sinfo[f"{feat}_unc"] = _summ(unc[feat][idx][m])
                sinfo[f"{feat}_mask_frac"] = float(m.mean())
            m = R.mask_for(d, "color")[idx]
            view_err = (err["color"][idx] * m).sum(1) / np.maximum(m.sum(1), 1)
            view_score_ref = unc["color"][idx].mean(1)
            sinfo["nbv_view_indices"] = idx.tolist()
            sinfo["nbv_view_error"] = view_err.tolist()
            sinfo["nbv_ref_view_score"] = view_score_ref.tolist()
            sinfo["nbv_oracle_view"] = int(idx[int(np.argmax(view_err))])
            sinfo["nbv_constant_score_pick"] = int(idx[0])
            sinfo["nbv_ref_pick"] = int(idx[int(np.argmax(view_score_ref))])
            info[split] = sinfo
        out[tag] = info
    path = R.ROOT / "redteam" / "common" / "diagnostics.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
