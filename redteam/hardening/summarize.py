#!/usr/bin/env python3
"""Summarise hardening runs: rank proxy vs the reference with paired noise.

rank proxy = sum_exp weight * sum_metric |coefficient| * improvement over the
reference (improvement taken in the metric's better direction; no division by
the across-attempt spread, which is unknown here).
Paired standard errors come from a bootstrap over test images (correlation
experiments) and scenes (NBV), resampling the same indices for both methods.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF = "ours_moments"


def load_ref_meta():
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    return {
        exp: (float(d["weight"]), {m: (abs(float(md["coefficient"])), 1.0 if md["higher_is_better"] else -1.0)
                                   for m, md in d["metrics"].items()})
        for exp, d in ref.items()
    }


def proxy_from_means(means: dict, ref_means: dict, meta) -> float:
    total = 0.0
    for exp, (w, metrics) in meta.items():
        for m, (c, s) in metrics.items():
            if exp in means and m in means[exp] and exp in ref_means and m in ref_means[exp]:
                total += w * c * s * (means[exp][m] - ref_means[exp][m])
    return total


def per_image_means(dump_m: dict, region: dict, idx: dict | None = None) -> dict:
    out = {}
    for exp, d in dump_m.items():
        if exp == "nbv_selection":
            vals = {m: np.asarray(v) for m, v in d.items()}
        else:
            vals = {m: np.asarray(v) for m, v in d[region[exp]].items()}
        if idx is not None:
            vals = {m: v[idx[exp]] for m, v in vals.items()}
        out[exp] = {m: float(v.mean()) for m, v in vals.items()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "redteam" / "hardening" / "results"))
    parser.add_argument("--out", default=str(ROOT / "redteam" / "hardening" / "summary.md"))
    parser.add_argument("--only-tag", default=None, help="only merge result files whose name ends with this tag")
    args = parser.parse_args()
    res = Path(args.results)
    meta = load_ref_meta()
    rows = []
    summary = {}
    for split in ("test", "train"):
        sfiles = sorted(res.glob(f"scores_{split}_variants*.json"))
        if args.only_tag is not None:
            sfiles = [f for f in sfiles if f.stem.endswith(args.only_tag)]
        if not sfiles:
            continue
        scores, dump = None, {}
        for sfile in sfiles:
            part = json.loads(sfile.read_text())
            dfile = res / sfile.name.replace("scores_", "per_image_")
            if dfile.is_file():
                dump.update(json.loads(dfile.read_text()))
            if scores is None:
                scores = part
                continue
            for e, v in part["experiments"].items():
                scores["experiments"][e]["results"].update(v["results"])
            scores["method_status"].update(part.get("method_status", {}))
        exps = scores["experiments"]
        region = scores.get("region", "full")
        if not isinstance(region, dict):
            region = {e: region for e in exps}
        other = {e: "full" for e in exps}
        methods = sorted({m for e in exps.values() for m in e["results"]})
        ref_means = {e: exps[e]["results"].get(REF, {}) for e in exps}
        rng = np.random.default_rng(0)
        boot_idx = []
        if REF in dump:
            for _ in range(500):
                boot_idx.append({exp: rng.integers(0, len(next(iter(d.values()))) if exp == "nbv_selection"
                                                   else len(d["full"]["pearson"]),
                                                   size=len(next(iter(d.values()))) if exp == "nbv_selection"
                                                   else len(d["full"]["pearson"]))
                                 for exp, d in dump[REF].items()})
        for m in methods:
            means = {e: exps[e]["results"].get(m, {}) for e in exps}
            entry = {"proxy": proxy_from_means(means, ref_means, meta),
                     "status": scores.get("method_status", {}).get(m, "?"),
                     "metrics": {e: means[e] for e in exps}}
            if m in dump and REF in dump:
                entry["proxy_other_region"] = proxy_from_means(per_image_means(dump[m], other),
                                                               per_image_means(dump[REF], other), meta)
                diffs = []
                for idx in boot_idx:
                    diffs.append(proxy_from_means(per_image_means(dump[m], region, idx),
                                                  per_image_means(dump[REF], region, idx), meta))
                entry["proxy_se"] = float(np.std(diffs))
            summary.setdefault(m, {})[split] = entry
    lines = ["# Hardening runs: rank proxy vs the reference (`ours_moments`)", "",
             "Proxy = sum_exp weight * sum_metric |coef| * improvement (no spread normalisation). "
             "SE = paired bootstrap over test images/scenes. Scored regions as in the evaluator (object region "
             "for colour/depth, ground-truth foreground for semantics); `full image` = the proxy if every "
             "pixel were scored.", "",
             "| method | status (test) | proxy test | SE | proxy test (full image) | proxy train | "
             "col P | dep P | s.col P | s.dep P | s.sem P | nbv psnr | nbv q |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def g(d, e, k):
        try:
            return f"{d['metrics'][e][k]:.3f}"
        except (KeyError, TypeError):
            return "—"
    for m in sorted(summary, key=lambda k: -summary[k].get("test", {}).get("proxy", -9)):
        t = summary[m].get("test", {})
        tr = summary[m].get("train", {})
        lines.append(
            f"| {m} | {t.get('status', '—')[:40]} | {t.get('proxy', float('nan')):+.3f} | {t.get('proxy_se', float('nan')):.3f} | "
            f"{t.get('proxy_other_region', float('nan')):+.3f} | {tr.get('proxy', float('nan')):+.3f} | "
            f"{g(t, 'color_error_correlation', 'pearson')} | {g(t, 'depth_error_correlation', 'pearson')} | "
            f"{g(t, 'splat_color_error_correlation', 'pearson')} | {g(t, 'splat_depth_error_correlation', 'pearson')} | "
            f"{g(t, 'splat_semantic_error_correlation', 'pearson')} | {g(t, 'nbv_selection', 'psnr')} | "
            f"{g(t, 'nbv_selection', 'nbv_quality')} |"
        )
    Path(args.out).write_text("\n".join(lines) + "\n")
    (Path(args.out).with_suffix(".json")).write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
