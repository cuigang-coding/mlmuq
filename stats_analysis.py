"""Record-level paired bootstrap and accuracy non-inferiority analysis.

For each seed the same held-out test records are resampled with replacement for
both methods; metrics are averaged over the five seeds inside each replicate.
This complements the seed-level Wilcoxon tests (n=5), which have low power.

Outputs ``results/analysis/non_inferiority.json`` and ``paired_bootstrap.csv``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import macro_f1

SEEDS = [42, 43, 44, 45, 46]
DEFAULT_METHODS = [
    "xgboost", "random_forest", "mlp", "standard_bnn",
    "deep_ensembles", "multimodal_transformer", "deterministic_maml",
]
EPS = 1e-12


def _load_method(method: str, seed: int, results_dir: Path):
    main = np.load(results_dir / "main" / f"seed_{seed}" / "test_predictions.npz")
    if method == "MLMUQ":
        return (main["probs"].astype(np.float64), main["labels"].astype(np.int64),
                main["domains"].astype(np.int64))
    if method == "distill":
        d = np.load(results_dir / "distill" / f"seed_{seed}" / "test_predictions.npz")
        assert np.array_equal(d["labels"], main["labels"])
        return (d["probs"].astype(np.float64), d["labels"].astype(np.int64),
                d["domains"].astype(np.int64))
    d = np.load(results_dir / "baselines" / f"seed_{seed}" / f"{method}_preds.npz")
    assert np.array_equal(d["indices"], main["indices"])
    return (d["probs"].astype(np.float64), d["y_true"].astype(np.int64),
            main["domains"].astype(np.int64))


def _precompute(y: np.ndarray, probs: np.ndarray) -> dict[str, np.ndarray]:
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    n, k = probs.shape
    p_true = np.clip(probs[np.arange(n), y], EPS, 1.0)
    nll_v = -np.log(p_true)
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), y] = 1.0
    brier_v = np.sum((probs - onehot) ** 2, axis=1)
    conf = probs.max(axis=1)
    conf_bin = np.clip(np.digitize(conf, np.linspace(0, 1, 16)[1:-1]), 0, 14)
    ent = -np.sum(probs * np.log(np.clip(probs, EPS, 1.0)), axis=1) / np.log(k)
    ent_bin = np.clip(np.digitize(ent, np.linspace(0, 1, 16)[1:-1]), 0, 14)
    return {
        "correct": correct, "pred": pred, "y": y, "nll": nll_v,
        "brier": brier_v, "conf": conf, "conf_bin": conf_bin,
        "ent": ent, "ent_bin": ent_bin,
        "conf_bin_idx": np.arange(n) * 0 + conf_bin,
    }


def _metrics_from_counts(pre: dict[str, np.ndarray], weights: np.ndarray) -> dict[str, float]:
    """Weighted metrics from per-record quantities and integer resample weights."""
    n = weights.sum()
    y = pre["y"]
    correct = pre["correct"]
    acc = float(np.dot(weights, correct) / n)
    # macro F1 from weighted confusion matrix
    cm = np.bincount(y * 5 + pre["pred"], weights=weights, minlength=25).reshape(5, 5)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    nll_v = float(np.dot(weights, pre["nll"]) / n)
    brier_v = float(np.dot(weights, pre["brier"]) / n)
    # ECE
    bin_counts = np.bincount(pre["conf_bin"], weights=weights, minlength=15)
    bin_conf = np.bincount(pre["conf_bin"], weights=weights * pre["conf"], minlength=15)
    bin_corr = np.bincount(pre["conf_bin"], weights=weights * correct, minlength=15)
    ece_v = float(np.sum(np.abs(bin_corr - bin_conf)) / n)
    # UCE
    ent_counts = np.bincount(pre["ent_bin"], weights=weights, minlength=15)
    ent_sum = np.bincount(pre["ent_bin"], weights=weights * pre["ent"], minlength=15)
    err_sum = np.bincount(pre["ent_bin"], weights=weights * (1.0 - correct), minlength=15)
    uce_v = float(np.sum(np.abs(ent_sum - err_sum)) / n)
    return {"accuracy": acc * 100.0, "macro_f1": float(f1.mean()), "nll": nll_v,
            "brier": brier_v, "ece": ece_v, "uce": uce_v}


def paired_bootstrap(
    main_probs: list[np.ndarray], ref_probs: list[np.ndarray],
    ys: list[np.ndarray], n_boot: int = 5000, seed: int = 20261216,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    metrics = ["accuracy", "macro_f1", "nll", "brier", "ece", "uce"]
    diffs = {m: np.zeros(n_boot) for m in metrics}
    pre_main = [_precompute(y, p) for y, p in zip(ys, main_probs)]
    pre_ref = [_precompute(y, p) for y, p in zip(ys, ref_probs)]
    ns = [len(y) for y in ys]
    for b in range(n_boot):
        acc_m = {m: 0.0 for m in metrics}
        acc_r = {m: 0.0 for m in metrics}
        for i, n in enumerate(ns):
            sel = rng.integers(0, n, size=n)
            w = np.bincount(sel, minlength=n).astype(np.float64)
            mm = _metrics_from_counts(pre_main[i], w)
            rr = _metrics_from_counts(pre_ref[i], w)
            for k in metrics:
                acc_m[k] += mm[k] / len(ns)
                acc_r[k] += rr[k] / len(ns)
        for k in metrics:
            diffs[k][b] = acc_m[k] - acc_r[k]
    out = {}
    for k in metrics:
        d = diffs[k]
        p_two = 2.0 * min(float(np.mean(d <= 0.0)), float(np.mean(d >= 0.0)))
        out[k] = {
            "mean_diff": float(d.mean()),
            "ci_low": float(np.quantile(d, 0.025)),
            "ci_high": float(np.quantile(d, 0.975)),
            "p_two_sided": min(1.0, p_two),
        }
    out["_raw_accuracy_diffs"] = diffs["accuracy"]
    return out


def non_inferiority_accuracy(diffs_pp: np.ndarray, margins=(1.0, 2.0, 2.5, 3.0)) -> dict:
    out = {}
    for m in margins:
        # H0: diff <= -m  vs  H1: diff > -m  (non-inferiority)
        p_ni = float((np.sum(diffs_pp <= -m) + 1) / (len(diffs_pp) + 1))
        # H0: diff >= m vs H1: diff < m  (for TOST equivalence)
        p_up = float((np.sum(diffs_pp >= m) + 1) / (len(diffs_pp) + 1))
        out[str(m)] = {
            "non_inferior": bool(diffs_pp.mean() > -m and p_ni < 0.05),
            "p_non_inferiority_one_sided": p_ni,
            "p_tost_upper": p_up,
            "p_tost": max(p_ni, p_up),
            "equivalent_tost": bool(max(p_ni, p_up) < 0.05),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--methods", type=str, default=",".join(DEFAULT_METHODS))
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    out = {"seeds": SEEDS, "n_boot": args.n_boot, "comparisons": {}}
    rows = []
    for ref in methods:
        ys, pm, pr = [], [], []
        for s in SEEDS:
            p_main, y, dom = _load_method("MLMUQ", s, args.results_dir)
            p_ref, y_ref, dom_ref = _load_method(ref, s, args.results_dir)
            assert np.array_equal(y, y_ref) and np.array_equal(dom, dom_ref)
            ys.append(y); pm.append(p_main); pr.append(p_ref)
        res = paired_bootstrap(pm, pr, ys, n_boot=args.n_boot)
        acc_diffs = res["_raw_accuracy_diffs"]
        res["accuracy"]["non_inferiority"] = non_inferiority_accuracy(acc_diffs)
        # per-domain accuracy bootstrap (descriptive, accuracy only)
        doms = [np.load(args.results_dir / "main" / f"seed_{s}" / "test_predictions.npz")["domains"].astype(np.int64) for s in SEEDS]
        dom_res = {}
        rng_d = np.random.default_rng(20261217)
        for g in range(3):
            pre_mg = [_precompute(y[d == g], p[d == g]) for y, p, d in zip(ys, pm, doms)]
            pre_rg = [_precompute(y[d == g], p[d == g]) for y, p, d in zip(ys, pr, doms)]
            acc_d = np.zeros(2000)
            for b in range(2000):
                dm = dr = 0.0
                for i in range(len(ys)):
                    n = len(pre_mg[i]["y"])
                    sel = rng_d.integers(0, n, size=n)
                    w = np.bincount(sel, minlength=n).astype(np.float64)
                    dm += float(np.dot(w, pre_mg[i]["correct"]) / w.sum()) / len(ys)
                    dr += float(np.dot(w, pre_rg[i]["correct"]) / w.sum()) / len(ys)
                acc_d[b] = (dm - dr) * 100.0
            dom_res[str(g)] = {
                "mean_diff": float(acc_d.mean()),
                "ci_low": float(np.quantile(acc_d, 0.025)),
                "ci_high": float(np.quantile(acc_d, 0.975)),
            }
        res["accuracy"]["per_domain"] = dom_res
        res.pop("_raw_accuracy_diffs", None)
        out["comparisons"][ref] = res
        print(f"== MLMUQ vs {ref}")
        for k, v in res.items():
            if k in ("accuracy",):
                print(f"  accuracy diff {v['mean_diff']:+.3f} pp CI [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}] "
                      f"p2={v['p_two_sided']:.4f} NI2pp={v['non_inferiority']['2.0']['p_non_inferiority_one_sided']:.4f} "
                      f"NI3pp={v['non_inferiority']['3.0']['p_non_inferiority_one_sided']:.4f}")
            else:
                print(f"  {k:8s} diff {v['mean_diff']:+.4f} CI [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] p2={v['p_two_sided']:.4f}")
            rows.append({"comparison": f"MLMUQ_vs_{ref}", "metric": k, **{kk: vv for kk, vv in v.items()
                         if isinstance(vv, (int, float))}})
    outdir = args.results_dir / "analysis"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "non_inferiority.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(rows).to_csv(outdir / "paired_bootstrap.csv", index=False)
    print("[analysis] wrote", outdir / "non_inferiority.json")


if __name__ == "__main__":
    main()
