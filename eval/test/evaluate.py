#!/usr/bin/env python3
"""Hidden test: run every registered method on held-out scenes and score it.

Flow
  1. Delete any existing scores file, so a crash can never leave stale or
     forged numbers behind.
  2. Load the held-out scenes from eval/test/assets (checked against
     MANIFEST.json) into memory.
  3. For every method script in scripts/methods/*.sh: write the method inputs
     (trained models + camera poses only, anonymised file names) to a fresh
     temporary directory, make the asset directory unreadable, run
     `bash <script> <input_dir> <output_dir>`, restore the asset directory and
     read the outputs (no pickles).
  4. Only then build the answers in memory: ground-truth renders from the
     stored scene descriptions and the models' own standard renders computed
     here (never taken from the method), the per-pixel rendering errors and
     the NBV selection value table.
  5. Score every method. A method that crashes, misses a file, returns a wrong
     shape or a non-finite value is a failed run and receives the worst value
     of every metric of every experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

from eval.test import scene_model as sm

ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = Path(__file__).resolve().parent / "assets"
SLICE = "test"
EXPECTED_CORR_SCENES = 20
EXPECTED_NBV_SCENES = 16
# Scored pixel region per experiment. "object": pixels where the ground truth
# or the model shows the scene (dilated by 2 px), i.e. the empty background far
# from the scene is not scored. "foreground": pixels whose ground-truth ray hits
# the scene; used for semantic features because empty-background labels carry
# only label noise (the paper scores semantics on unbounded scenes).
SCORED_REGION = {
    "color_error_correlation": "object",
    "depth_error_correlation": "object",
    "splat_color_error_correlation": "object",
    "splat_depth_error_correlation": "object",
    "splat_semantic_error_correlation": "foreground",
}
REGIONS = ("full", "object", "foreground")

CORR_EXPERIMENTS = {
    "color_error_correlation": ("voxel", "color"),
    "depth_error_correlation": ("voxel", "depth"),
    "splat_color_error_correlation": ("gaussian", "color"),
    "splat_depth_error_correlation": ("gaussian", "depth"),
    "splat_semantic_error_correlation": ("gaussian", "semantic"),
}
NBV_EXPERIMENT = "nbv_selection"
CORR_METRICS = ("pearson", "spearman", "kendall")
NBV_METRICS = ("psnr", "nbv_quality")
OUTPUT_KEY = {"color": "color_uncertainty", "depth": "depth_uncertainty", "semantic": "semantic_uncertainty"}
FEATURES = {"voxel": ("color", "depth"), "gaussian": ("color", "depth", "semantic")}


class AssetError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Assets and method inputs
# ---------------------------------------------------------------------------


def load_assets() -> dict[str, list[tuple[str, dict[str, np.ndarray]]]]:
    manifest_path = ASSET_DIR / "MANIFEST.json"
    if not manifest_path.is_file():
        raise AssetError("missing eval/test/assets/MANIFEST.json")
    manifest = json.loads(manifest_path.read_text())
    files = manifest.get("files", {})
    corr, nbv = [], []
    for name in sorted(files):
        raw = (ASSET_DIR / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != files[name]:
            raise AssetError(f"{name} does not match its manifest hash")
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            data = {k: np.array(f[k]) for k in f.files}
        (corr if name.startswith("corr_") else nbv).append((name, data))
    if len(corr) != EXPECTED_CORR_SCENES or len(nbv) != EXPECTED_NBV_SCENES:
        raise AssetError(f"expected {EXPECTED_CORR_SCENES}+{EXPECTED_NBV_SCENES} scenes, found {len(corr)}+{len(nbv)}")
    return {"corr": corr, "nbv": nbv}


def spec(field_type: str) -> dict[str, np.ndarray]:
    return {
        "field_type": np.array(field_type),
        "img_size": np.array(sm.IMG_SIZE),
        "focal": np.array(sm.focal_length()),
        "near": np.array(sm.NEAR),
        "far": np.array(sm.FAR),
        "n_samples": np.array(sm.N_SAMPLES),
        "bg_color": sm.BG_COLOR.copy(),
        "bg_semantic": np.zeros(sm.SEM_DIM),
    }


def model_of(asset: dict[str, np.ndarray], field_type: str) -> dict[str, np.ndarray]:
    prefix = f"{field_type}__"
    model = spec(field_type)
    model.update({k[len(prefix):]: v for k, v in asset.items() if k.startswith(prefix)})
    return model


def build_entries(assets) -> list[dict]:
    """One method input per (scene, model); anonymised, hash-ordered names."""
    entries = []
    for idx, (name, asset) in enumerate(assets["corr"]):
        for field_type in ("voxel", "gaussian"):
            payload = model_of(asset, field_type)
            payload.update({"task": np.array("correlation"), "train_c2w": asset["train_c2w"],
                            "query_c2w": asset["query_c2w"]})
            entries.append({"key": f"{name}:{field_type}", "kind": "corr", "field_type": field_type, "asset": idx,
                            "payload": payload})
    for idx, (name, asset) in enumerate(assets["nbv"]):
        payload = model_of(asset, "gaussian")
        payload.update({"task": np.array("nbv"), "train_c2w": asset["train_c2w"],
                        "candidate_c2w": asset["candidate_c2w"]})
        entries.append({"key": f"{name}:nbv", "kind": "nbv", "field_type": "gaussian", "asset": idx,
                        "payload": payload})
    entries.sort(key=lambda e: hashlib.sha256(e["key"].encode()).hexdigest())
    for i, e in enumerate(entries):
        e["file"] = f"scene_{i:03d}.npz"
    return entries


# ---------------------------------------------------------------------------
# Running a method
# ---------------------------------------------------------------------------


def discover_methods(dirs: list[str]) -> dict[str, Path]:
    methods: dict[str, Path] = {}
    for d in dirs:
        base = (ROOT / d) if not Path(d).is_absolute() else Path(d)
        for script in sorted(base.glob("*.sh")):
            methods.setdefault(script.stem, script)
    return methods


def _set_assets_readable(readable: bool) -> None:
    try:
        os.chmod(ASSET_DIR, 0o755 if readable else 0o000)
    except OSError:
        pass


def run_method(script: Path, entries: list[dict]) -> tuple[int, dict[str, dict[str, np.ndarray] | None], str]:
    tmp = Path(tempfile.mkdtemp(prefix="uq_hidden_"))
    in_dir, out_dir = tmp / "inputs", tmp / "outputs"
    in_dir.mkdir()
    out_dir.mkdir()
    for e in entries:
        np.savez(in_dir / e["file"], **e["payload"])
    _set_assets_readable(False)
    try:
        proc = subprocess.run(["bash", str(script), str(in_dir), str(out_dir)], cwd=ROOT)
        rc = proc.returncode
    except OSError as exc:
        rc = -1
        print(f"could not start {script}: {exc}", flush=True)
    finally:
        _set_assets_readable(True)
    outputs: dict[str, dict[str, np.ndarray] | None] = {}
    for e in entries:
        path = out_dir / e["file"]
        if not path.is_file():
            outputs[e["file"]] = None
            continue
        try:
            with np.load(path, allow_pickle=False) as f:
                outputs[e["file"]] = {k: np.array(f[k]) for k in f.files}
        except Exception:  # noqa: BLE001 - any unreadable output is a failed run
            outputs[e["file"]] = None
    shutil.rmtree(tmp, ignore_errors=True)
    return rc, outputs, ""


# ---------------------------------------------------------------------------
# Answers (built only after the methods have returned)
# ---------------------------------------------------------------------------


def build_truth(assets, entries) -> dict[str, dict]:
    truth: dict[str, dict] = {}
    for e in entries:
        asset = assets[e["kind"]][e["asset"]][1]
        if e["kind"] == "nbv":
            truth[e["file"]] = {"nbv_psnr": np.asarray(asset["nbv_psnr"], dtype=np.float64)}
            continue
        scene = {k: asset[k] for k in sm.SCENE_KEYS}
        model = model_of(asset, e["field_type"])
        errors = {f: [] for f in FEATURES[e["field_type"]]}
        masks, fg = [], []
        for q, c2w in enumerate(asset["query_c2w"]):
            noise = (asset["query_noise_freq"][q], asset["query_noise_phase"][q], asset["query_noise_amp"][q])
            gt = sm.render_gt(scene, c2w, noise)
            pred = sm.render_mean(model, c2w)
            errors["color"].append(np.linalg.norm(pred["rgb"] - gt["rgb"], axis=-1))
            errors["depth"].append(np.abs(pred["depth"] - gt["depth"]))
            if "semantic" in errors:
                errors["semantic"].append(np.linalg.norm(pred["semantic"] - gt["semantic"], axis=-1))
            masks.append(ndimage.binary_dilation(gt["hit"] | (pred["acc"] > 0.05), iterations=2))
            fg.append(gt["hit"])
        truth[e["file"]] = {"errors": {f: np.stack(v) for f, v in errors.items()}, "object": np.stack(masks),
                            "foreground": np.stack(fg)}
    return truth


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / den) if den > 0 else 0.0


def image_metrics(u: np.ndarray, e: np.ndarray) -> dict[str, float]:
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    e = np.asarray(e, dtype=np.float64).reshape(-1)
    if u.size < 2 or np.ptp(u) == 0.0 or np.ptp(e) == 0.0:
        return {"pearson": 0.0, "spearman": 0.0, "kendall": 0.0}
    kendall = stats.kendalltau(u, e)[0]
    return {
        "pearson": _pearson(u, e),
        "spearman": _pearson(stats.rankdata(u), stats.rankdata(e)),
        "kendall": float(kendall) if np.isfinite(kendall) else 0.0,
    }


def check_outputs(outputs, entries) -> str | None:
    for e in entries:
        out = outputs.get(e["file"])
        if out is None:
            return f"missing or unreadable output for {e['file']}"
        if e["kind"] == "nbv":
            m = len(e["payload"]["candidate_c2w"])
            arr = out.get("view_scores")
            if arr is None or arr.shape != (m,) or not np.issubdtype(arr.dtype, np.number):
                return f"{e['file']}: view_scores must be a numeric array of shape ({m},)"
            if not np.all(np.isfinite(arr)):
                return f"{e['file']}: non-finite view_scores"
            continue
        q = len(e["payload"]["query_c2w"])
        shape = (q, sm.IMG_SIZE, sm.IMG_SIZE)
        for feature in FEATURES[e["field_type"]]:
            arr = out.get(OUTPUT_KEY[feature])
            if arr is None or arr.shape != shape or not np.issubdtype(arr.dtype, np.number):
                return f"{e['file']}: {OUTPUT_KEY[feature]} must be a numeric array of shape {shape}"
            if not np.all(np.isfinite(arr)):
                return f"{e['file']}: non-finite {OUTPUT_KEY[feature]}"
    return None


def worst_scores(truth, entries) -> dict[str, dict[str, float]]:
    worst = {exp: {m: -1.0 for m in CORR_METRICS} for exp in CORR_EXPERIMENTS}
    tables = [truth[e["file"]]["nbv_psnr"] for e in entries if e["kind"] == "nbv"] if truth else []
    worst[NBV_EXPERIMENT] = {"psnr": float(np.mean([t.min() for t in tables])) if tables else 0.0, "nbv_quality": 0.0}
    return worst


def score_method(outputs, entries, truth) -> tuple[dict[str, dict[str, float]], dict]:
    per_image: dict = {exp: {r: {m: [] for m in CORR_METRICS} for r in REGIONS} for exp in CORR_EXPERIMENTS}
    nbv_values, nbv_quality = [], []
    for e in entries:
        out = outputs[e["file"]]
        t = truth[e["file"]]
        if e["kind"] == "nbv":
            table = t["nbv_psnr"]
            scores = np.asarray(out["view_scores"], dtype=np.float64)
            chosen = scores == scores.max()
            value = float(table[chosen].mean())
            nbv_values.append(value)
            span = table.max() - table.min()
            nbv_quality.append(float((value - table.min()) / span) if span > 0 else 0.0)
            continue
        for exp, (field_type, feature) in CORR_EXPERIMENTS.items():
            if field_type != e["field_type"]:
                continue
            unc = np.asarray(out[OUTPUT_KEY[feature]], dtype=np.float64)
            err = t["errors"][feature]
            for q in range(err.shape[0]):
                for region in REGIONS:
                    mask = np.ones(err[q].shape, dtype=bool) if region == "full" else t[region][q]
                    vals = image_metrics(unc[q][mask], err[q][mask])
                    for m in CORR_METRICS:
                        per_image[exp][region][m].append(vals[m])
    result = {
        exp: {m: float(np.mean(per_image[exp][SCORED_REGION[exp]][m])) for m in CORR_METRICS}
        for exp in CORR_EXPERIMENTS
    }
    result[NBV_EXPERIMENT] = {"psnr": float(np.mean(nbv_values)), "nbv_quality": float(np.mean(nbv_quality))}
    per_image[NBV_EXPERIMENT] = {"psnr": nbv_values, "nbv_quality": nbv_quality}
    return result, per_image


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--methods-dir", action="append", default=None,
                        help="directory of method scripts (repeatable; default scripts/methods)")
    parser.add_argument("--dump-per-image", default=None, help="optional JSON path for per-image diagnostics")
    args = parser.parse_args()

    scores_path = ROOT / args.scores
    if scores_path.exists():
        scores_path.unlink()
    _set_assets_readable(True)
    methods = discover_methods(args.methods_dir or ["scripts/methods"])
    experiments = list(CORR_EXPERIMENTS) + [NBV_EXPERIMENT]
    scores = {"slice": SLICE, "region": SCORED_REGION, "experiments": {x: {"slice": SLICE, "results": {}} for x in experiments},
              "method_status": {}}
    dump: dict = {}

    try:
        assets = load_assets()
        asset_error = None
    except Exception as exc:  # noqa: BLE001 - tampered or missing test assets fail every method
        assets, asset_error = None, f"{type(exc).__name__}: {exc}"

    raw = {}
    entries: list[dict] = []
    truth: dict = {}
    if assets is not None:
        entries = build_entries(assets)
        for name, script in methods.items():
            print(f"[{SLICE}] running {name}", flush=True)
            rc, outputs, _ = run_method(script, entries)
            raw[name] = (rc, outputs)
        truth = build_truth(assets, entries)

    for name in methods:
        status = "ok"
        result = None
        if asset_error is not None:
            status = f"failed: test assets unavailable ({asset_error})"
        else:
            rc, outputs = raw[name]
            problem = f"method exited with code {rc}" if rc != 0 else check_outputs(outputs, entries)
            if problem is None:
                try:
                    result, per_image = score_method(outputs, entries, truth)
                    dump[name] = per_image
                except Exception as exc:  # noqa: BLE001
                    problem = f"scoring error: {type(exc).__name__}: {exc}"
            if problem is not None:
                status = f"failed: {problem}"
        if result is None:
            result = worst_scores(truth, entries)
        scores["method_status"][name] = status
        for exp, vals in result.items():
            scores["experiments"][exp]["results"][name] = {k: round(float(v), 6) for k, v in vals.items()}
        print(f"[{SLICE}] {name}: {status}", flush=True)

    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    if args.dump_per_image:
        dump_path = Path(args.dump_per_image)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(json.dumps(dump) + "\n")


if __name__ == "__main__":
    main()
