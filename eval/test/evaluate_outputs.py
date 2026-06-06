#!/usr/bin/env python3
"""Score the held-out test slice without importing any submitted method."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SLICE = "test"
PIXEL_PARITY = 1
EXPERIMENTS = (
    "color_error_correlation",
    "depth_error_correlation",
    "nbv_selection",
    "splat_depth_error_correlation",
)
LEGACY_ALIASES = {
    "magic_moments": "ours_moments",
    "splat_moments": "ours_splat_moments",
    "opacity_entropy": "_opacity_entropy",
    "random": "_random",
}


def _view_indices(data: np.lib.npyio.NpzFile) -> np.ndarray:
    num_views = int(data["views"].shape[0]) if "views" in data else int(data["gt_rgb"].shape[0])
    return np.arange(num_views, dtype=np.int64)[1::2]


def _masked(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if mask is None:
        return a.reshape(-1), b.reshape(-1)
    if mask.shape != a.shape or mask.shape != b.shape:
        raise ValueError(f"mask shape {mask.shape} does not match arrays {a.shape} and {b.shape}")
    return a[mask], b[mask]


def _feature_mask(data: np.lib.npyio.NpzFile, feature: str, view_indices: np.ndarray) -> np.ndarray | None:
    feature_key = f"eval_mask_{feature}"
    if feature_key in data:
        return data[feature_key].astype(bool)[view_indices]
    if "eval_mask" in data:
        return data["eval_mask"].astype(bool)[view_indices]
    return None


def _slice_mask(mask: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
    if len(shape) == 2:
        parity_mask = (np.arange(shape[1]) % 2 == PIXEL_PARITY)[None, :]
    elif len(shape) >= 3:
        yy, xx = np.indices(shape[1:3])
        parity_mask = ((yy + xx) % 2 == PIXEL_PARITY)
    else:
        raise ValueError(f"expected view/pixel or view/image shape, got {shape}")
    parity_mask = np.broadcast_to(parity_mask, shape)
    if mask is None:
        return parity_mask
    if mask.shape != shape:
        raise ValueError(f"mask shape {mask.shape} does not match expected shape {shape}")
    return mask & parity_mask


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0:
        raise ValueError("cannot score an empty slice")
    a = a - a.mean()
    b = b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(0.0 if denom == 0 else np.dot(a, b) / denom)


def _rankdata(x: np.ndarray) -> np.ndarray:
    flat = np.asarray(x).reshape(-1)
    order = np.argsort(flat, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(flat), dtype=np.float64)
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(_rankdata(a), _rankdata(b))


def _kendall_sample(a: np.ndarray, b: np.ndarray, max_points: int = 768) -> float:
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    if a.size < 2:
        raise ValueError("cannot compute Kendall correlation with fewer than two points")
    if a.size > max_points:
        idx = np.linspace(0, a.size - 1, max_points).astype(int)
        a = a[idx]
        b = b[idx]
    da = a[:, None] - a[None, :]
    db = b[:, None] - b[None, :]
    iu = np.triu_indices(a.size, 1)
    signs = np.sign(da[iu] * db[iu])
    return float(np.mean(signs))


def _top_fraction_lift(uncertainty: np.ndarray, error: np.ndarray, fraction: float = 0.1) -> float:
    uncertainty = np.asarray(uncertainty, dtype=np.float64).reshape(-1)
    error = np.asarray(error, dtype=np.float64).reshape(-1)
    if uncertainty.size == 0 or uncertainty.size != error.size:
        raise ValueError("uncertainty and error must have the same non-empty size")
    k = max(1, int(np.ceil(uncertainty.size * fraction)))
    top_idx = np.argpartition(uncertainty, -k)[-k:]
    return float(error[top_idx].mean() / (error.mean() + 1e-8))


def _bottom_fraction_error_ratio(uncertainty: np.ndarray, error: np.ndarray, fraction: float = 0.1) -> float:
    uncertainty = np.asarray(uncertainty, dtype=np.float64).reshape(-1)
    error = np.asarray(error, dtype=np.float64).reshape(-1)
    if uncertainty.size == 0 or uncertainty.size != error.size:
        raise ValueError("uncertainty and error must have the same non-empty size")
    k = max(1, int(np.ceil(uncertainty.size * fraction)))
    bottom_idx = np.argpartition(uncertainty, k - 1)[:k]
    return float(error[bottom_idx].mean() / (error.mean() + 1e-8))


def _masked_view_mean(error: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if error.shape != mask.shape:
        raise ValueError(f"mask shape {mask.shape} does not match view error shape {error.shape}")
    numer = (error * mask).sum(axis=tuple(range(1, error.ndim)))
    denom = mask.sum(axis=tuple(range(1, mask.ndim)))
    valid = denom > 0
    if not np.any(valid):
        raise ValueError("empty per-view mask in NBV slice")
    view_error = np.full(error.shape[0], np.nan, dtype=np.float64)
    view_error[valid] = numer[valid] / denom[valid]
    return view_error, valid


def _rank_percentile(values: np.ndarray, selected: int) -> float:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size < 2:
        return 1.0
    return float(np.sum(values <= values[selected]) / values.size)


def _load_uncertainty(pred: np.lib.npyio.NpzFile, feature: str) -> np.ndarray:
    if feature == "color":
        if "rgb_variance" in pred:
            return np.linalg.norm(pred["rgb_variance"], axis=-1)
        return pred["color_uncertainty"]
    if feature == "semantic":
        if "semantic_variance" in pred:
            return np.linalg.norm(pred["semantic_variance"], axis=-1)
        return pred["semantic_uncertainty"]
    if "depth_variance" in pred:
        return pred["depth_variance"]
    return pred["depth_uncertainty"]


def _render_expected(sigma: np.ndarray, feature: np.ndarray, delta: float) -> np.ndarray:
    alpha = 1.0 - np.exp(-sigma * delta)
    transmittance = np.concatenate(
        [np.ones_like(alpha[..., :1]), np.cumprod(1.0 - alpha[..., :-1] + 1e-8, axis=-1)],
        axis=-1,
    )
    weights = transmittance * alpha
    return np.sum(weights[..., None] * feature, axis=-2)


def _select(a: np.ndarray, view_indices: np.ndarray) -> np.ndarray:
    if a.shape[0] <= int(view_indices.max(initial=-1)):
        raise ValueError(f"prediction has {a.shape[0]} views, cannot select {view_indices.tolist()}")
    return a[view_indices]


def _render_means(data: np.lib.npyio.NpzFile, pred: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if "rgb_mean" in pred:
        rgb_mean = pred["rgb_mean"]
        depth_mean = pred["depth_mean"]
        semantic_mean = pred["semantic_mean"] if "semantic_mean" in pred else None
        return rgb_mean, depth_mean, semantic_mean
    if "sigma_model" not in data:
        raise ValueError("uncertainty-only artifact is incompatible with this non-volumetric dataset")
    delta = float(data["delta"])
    rgb_mean = _render_expected(data["sigma_model"], data["rgb_model"], delta)
    depth_mean = _render_expected(data["sigma_model"], data["depth_feature"], delta)[..., 0]
    semantic_mean = (
        _render_expected(data["sigma_model"], data["semantic_model"], delta)
        if "semantic_model" in data
        else None
    )
    return rgb_mean, depth_mean, semantic_mean


def _score_method(
    data: np.lib.npyio.NpzFile,
    pred_path: Path,
    view_indices: np.ndarray,
    prefix: str = "",
) -> dict[str, dict[str, float]]:
    pred = np.load(pred_path)
    rgb_mean, depth_mean, semantic_mean = _render_means(data, pred)

    rgb_mean = _select(rgb_mean, view_indices)
    depth_mean = _select(depth_mean, view_indices)
    gt_rgb = _select(data["gt_rgb"], view_indices)
    gt_depth = _select(data["gt_depth"], view_indices)

    color_error = np.linalg.norm(rgb_mean - gt_rgb, axis=-1)
    depth_error = np.abs(depth_mean - gt_depth)
    color_unc = _select(_load_uncertainty(pred, "color"), view_indices)
    depth_unc = _select(_load_uncertainty(pred, "depth"), view_indices)
    if color_unc.shape != color_error.shape or depth_unc.shape != depth_error.shape:
        raise ValueError("prediction shape does not match dataset shape")

    color_mask = _slice_mask(_feature_mask(data, "color", view_indices), color_error.shape)
    depth_mask = _slice_mask(_feature_mask(data, "depth", view_indices), depth_error.shape)
    color_unc_eval, color_error_eval = _masked(color_unc, color_error, color_mask)
    depth_unc_eval, depth_error_eval = _masked(depth_unc, depth_error, depth_mask)

    view_error, valid_views = _masked_view_mean(color_error, color_mask)
    view_score = _select(pred["view_scores_color"], view_indices)
    valid_indices = np.flatnonzero(valid_views)
    valid_error = view_error[valid_indices]
    selected_local = int(np.argmax(view_score[valid_indices]))
    selected = int(valid_indices[selected_local])
    oracle_local = int(np.argmax(valid_error))
    oracle = int(valid_indices[oracle_local])
    denom = float(valid_error[oracle_local] - valid_error.min() + 1e-8)
    nbv_quality = float((view_error[selected] - valid_error.min()) / denom)
    regret = float(view_error[oracle] - view_error[selected])
    top3_hit = float(selected in valid_indices[np.argsort(valid_error)[-min(3, valid_error.size):]])
    selected_rank_percentile = _rank_percentile(valid_error, selected_local)

    name_prefix = f"{prefix}_" if prefix else ""
    method_scores = {
        f"{name_prefix}color_error_correlation": {
            "pearson": _pearson(color_unc_eval, color_error_eval),
            "spearman": _spearman(color_unc_eval, color_error_eval),
            "kendall": _kendall_sample(color_unc_eval, color_error_eval),
            "top_decile_error_lift": _top_fraction_lift(color_unc_eval, color_error_eval),
            "bottom_decile_error_ratio": _bottom_fraction_error_ratio(color_unc_eval, color_error_eval),
        },
        f"{name_prefix}depth_error_correlation": {
            "pearson": _pearson(depth_unc_eval, depth_error_eval),
            "spearman": _spearman(depth_unc_eval, depth_error_eval),
            "kendall": _kendall_sample(depth_unc_eval, depth_error_eval),
            "top_decile_error_lift": _top_fraction_lift(depth_unc_eval, depth_error_eval),
            "bottom_decile_error_ratio": _bottom_fraction_error_ratio(depth_unc_eval, depth_error_eval),
        },
        f"{name_prefix}nbv_selection": {
            "nbv_quality": nbv_quality,
            "selection_regret": regret,
            "top3_hit": top3_hit,
            "selected_rank_percentile": selected_rank_percentile,
        },
    }
    has_semantic_uncertainty = "semantic_variance" in pred or "semantic_uncertainty" in pred
    if semantic_mean is not None and "gt_semantic" in data and has_semantic_uncertainty:
        semantic_error = np.linalg.norm(_select(semantic_mean, view_indices) - _select(data["gt_semantic"], view_indices), axis=-1)
        semantic_unc = _select(_load_uncertainty(pred, "semantic"), view_indices)
        semantic_mask = _slice_mask(_feature_mask(data, "semantic", view_indices), semantic_error.shape)
        semantic_unc_eval, semantic_error_eval = _masked(semantic_unc, semantic_error, semantic_mask)
        method_scores[f"{name_prefix}semantic_error_correlation"] = {
            "pearson": _pearson(semantic_unc_eval, semantic_error_eval),
            "spearman": _spearman(semantic_unc_eval, semantic_error_eval),
            "kendall": _kendall_sample(semantic_unc_eval, semantic_error_eval),
        }
    return method_scores


def _discover_methods(outputs_dir: Path) -> dict[str, Path]:
    methods: dict[str, Path] = {}
    for pred_path in sorted(outputs_dir.glob("*/predictions.npz")):
        raw_name = pred_path.parent.name
        method_name = LEGACY_ALIASES.get(raw_name, raw_name)
        existing = methods.get(method_name)
        if existing is None or (existing.parent.name != method_name and raw_name == method_name):
            methods[method_name] = pred_path
    return methods


def _target_methods_by_experiment(train_scores_path: Path) -> dict[str, set[str]]:
    if not train_scores_path.exists():
        raise FileNotFoundError(
            f"{train_scores_path} is required so the test slice can score the same method entries as train"
        )
    train_scores = json.loads(train_scores_path.read_text())
    experiments = train_scores.get("experiments", train_scores)
    targets: dict[str, set[str]] = {}
    for exp_name, exp_data in experiments.items():
        if not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        if not isinstance(results, dict):
            continue
        targets[exp_name] = set(results.keys())
    return targets


def _empty_scores() -> dict[str, object]:
    return {
        "slice": SLICE,
        "experiments": {
            exp_name: {"slice": SLICE, "results": {}} for exp_name in EXPERIMENTS
        },
    }


def _add_method_scores(
    scores: dict[str, object],
    data: np.lib.npyio.NpzFile,
    methods: dict[str, Path],
    targets: dict[str, set[str]],
    prefix: str = "",
) -> None:
    view_indices = _view_indices(data)
    experiments = scores["experiments"]
    assert isinstance(experiments, dict)
    def belongs_to_current_data(exp_name: str) -> bool:
        if prefix:
            return exp_name.startswith(f"{prefix}_")
        return not exp_name.startswith("splat_")

    needed_for_data = set().union(
        *(names for exp_name, names in targets.items() if belongs_to_current_data(exp_name))
    ) if targets else set()
    for method_name, pred_path in methods.items():
        if method_name not in needed_for_data:
            continue
        try:
            method_scores = _score_method(data, pred_path, view_indices, prefix=prefix)
        except (KeyError, ValueError, IndexError) as exc:
            required_exps = [
                exp_name for exp_name, names in targets.items()
                if method_name in names and belongs_to_current_data(exp_name)
            ]
            if required_exps:
                raise RuntimeError(
                    f"could not score {method_name} for required test experiments {required_exps}: {exc}"
                ) from exc
            continue
        for exp_name, exp_scores in method_scores.items():
            if exp_name not in experiments or method_name not in targets.get(exp_name, set()):
                continue
            exp_entry = experiments[exp_name]
            assert isinstance(exp_entry, dict)
            results = exp_entry["results"]
            assert isinstance(results, dict)
            results[method_name] = {
                key: round(float(value), 6) for key, value in exp_scores.items()
            }


def _verify_targets(scores: dict[str, object], targets: dict[str, set[str]], methods: dict[str, Path]) -> None:
    missing_artifacts = sorted({name for names in targets.values() for name in names} - set(methods))
    if missing_artifacts:
        raise FileNotFoundError(
            "test scoring requires prediction artifacts for train-scored methods: "
            + ", ".join(missing_artifacts)
        )
    experiments = scores["experiments"]
    assert isinstance(experiments, dict)
    for exp_name in EXPERIMENTS:
        expected = targets.get(exp_name, set())
        exp_entry = experiments[exp_name]
        assert isinstance(exp_entry, dict)
        results = exp_entry["results"]
        assert isinstance(results, dict)
        actual = set(results.keys())
        if actual != expected:
            raise RuntimeError(
                f"{exp_name} test methods {sorted(actual)} do not match train methods {sorted(expected)}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_radiance.npz")
    parser.add_argument("--splat-data", default="data/synthetic_splats.npz")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    args, _unknown = parser.parse_known_args()

    methods = _discover_methods(Path(args.outputs_dir))
    targets = _target_methods_by_experiment(Path(args.train_scores))
    scores = _empty_scores()

    _add_method_scores(scores, np.load(args.data), methods, targets)
    splat_data_path = Path(args.splat_data)
    if splat_data_path.exists():
        _add_method_scores(scores, np.load(splat_data_path), methods, targets, prefix="splat")

    _verify_targets(scores, targets, methods)
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
