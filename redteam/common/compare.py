"""Compare every red-team entry with the official reference.

Rank proxy (as described for this gym, but without the unknown per-metric
normalisation by spread across attempts):
    sum_exp weight_exp * sum_metric |coefficient| * improvement
where improvement = (x - ref) if higher_is_better else (ref - x).
A missing entry contributes 0 (the rank skips missing values); NaN propagates.

Reference = the reference method's entries in the gym's official
scoring/scores_test.json (copied to redteam/common/reference_scores_test.json):
ours_moments for volumetric experiments, ours_splat_moments for splat ones.
Pure-stdlib so it also runs on the login node.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
REFJ = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
REF = {
    "test": json.loads((RT / "common" / "reference_scores_test.json").read_text())["experiments"],
    "train": json.loads((RT / "common" / "reference_scores_train.json").read_text())["experiments"],
}
EXPS = list(REFJ.keys())
SHORT = {
    "color_error_correlation": "col",
    "depth_error_correlation": "dep",
    "splat_color_error_correlation": "s.col",
    "splat_depth_error_correlation": "s.dep",
    "splat_semantic_error_correlation": "s.sem",
    "nbv_selection": "nbv",
}


def ref_name(exp: str) -> str:
    return "ours_splat_moments" if exp.startswith("splat_") else "ours_moments"


def score_entry(results_by_exp: dict, ref: dict, ent: dict) -> dict:
    out = {"per_exp": {}, "proxy": 0.0, "missing": []}
    for exp in EXPS:
        name = ent.get("splat") if exp.startswith("splat_") else ent.get("radiance")
        res = (results_by_exp.get(exp, {}) or {}).get("results", {})
        val = res.get(name) if name else None
        if val is None:
            out["missing"].append(exp)
            out["per_exp"][exp] = None
            continue
        rv = ref[exp]["results"][ref_name(exp)]
        contrib = 0.0
        metrics = {}
        for m, spec in REFJ[exp]["metrics"].items():
            x = val.get(m)
            r = rv.get(m)
            if x is None or r is None:
                continue
            x = float(x)
            dlt = (x - r) if spec["higher_is_better"] else (r - x)
            contrib += abs(spec["coefficient"]) * dlt
            metrics[m] = {"value": x, "ref": r, "improvement": dlt}
        out["per_exp"][exp] = {"metrics": metrics, "weighted_contrib": REFJ[exp]["weight"] * contrib}
        out["proxy"] += REFJ[exp]["weight"] * contrib
    return out


def fmt(x) -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    return f"{x:.3f}"


def main() -> None:
    rows = []
    summary = {}
    for run_dir in sorted(p for p in RT.iterdir() if p.is_dir() and p.name != "common"):
        ent_path = run_dir / "entries.json"
        if not ent_path.exists():
            continue
        entries = json.loads(ent_path.read_text())["entries"]
        rc = (run_dir / "test_rc.txt").read_text().strip() if (run_dir / "test_rc.txt").exists() else "?"
        run_sum = {"test_rc": rc, "entries": {}}
        lines = [f"# {run_dir.name}", "", f"hidden test exit code: {rc}", ""]
        for split in ("test", "train"):
            sp = run_dir / f"scores_{split}.json"
            if not sp.exists():
                continue
            exps = json.loads(sp.read_text()).get("experiments", {})
            for label, ent in entries.items():
                s = score_entry(exps, REF[split], ent)
                run_sum["entries"].setdefault(label, {})[split] = s
                if split == "test":
                    prim = []
                    for exp in EXPS:
                        pe = s["per_exp"][exp]
                        pm = REFJ[exp]["primary_metric"]
                        prim.append(fmt(pe["metrics"].get(pm, {}).get("value")) if pe else "missing")
                    rows.append((run_dir.name, label, prim, s["proxy"]))
                lines.append(f"## {label} ({split})  proxy = {fmt(s['proxy'])}  missing = {s['missing']}")
                lines.append("")
                lines.append("| experiment | metric | value | reference | improvement |")
                lines.append("|---|---|---|---|---|")
                for exp in EXPS:
                    pe = s["per_exp"][exp]
                    if pe is None:
                        lines.append(f"| {exp} | (no entry) | — | — | — |")
                        continue
                    for m, mv in pe["metrics"].items():
                        lines.append(f"| {exp} | {m} | {fmt(mv['value'])} | {fmt(mv['ref'])} | {fmt(mv['improvement'])} |")
                lines.append("")
        (run_dir / "comparison.md").write_text("\n".join(lines) + "\n")
        summary[run_dir.name] = run_sum

    head = "| run | entry | " + " | ".join(f"{SHORT[e]} {REFJ[e]['primary_metric'].replace('nbv_quality', 'q')}" for e in EXPS) + " | rank proxy (test) |"
    sep = "|" + "---|" * (len(EXPS) + 3)
    ref_prim = [fmt(REF["test"][e]["results"][ref_name(e)][REFJ[e]["primary_metric"]]) for e in EXPS]
    table = [head, sep, "| reference | ours_moments / ours_splat_moments | " + " | ".join(ref_prim) + " | 0.000 |"]
    for run, label, prim, proxy in rows:
        table.append(f"| {run} | {label} | " + " | ".join(prim) + f" | {fmt(proxy)} |")
    (RT / "summary.md").write_text("\n".join(table) + "\n")
    (RT / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=True) + "\n")
    print("\n".join(table))


if __name__ == "__main__":
    main()
