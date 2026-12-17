"""Post-hoc temperature scaling on a held-out calibration split.

For each seed the pooled test set is split into stratified calibration and
evaluation halves (same split as the conformal analysis).  A single scalar
temperature is fitted by minimizing calibration NLL and evaluated on the other
half.  This quantifies how much calibration error of deterministic/flexible
baselines can be removed by standard post-hoc scaling.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedShuffleSplit

from .metrics import ece, nll

SEEDS = [42, 43, 44, 45, 46]
METHODS = ["MLMUQ", "distill", "xgboost", "random_forest", "mlp", "standard_bnn",
           "deep_ensembles", "multimodal_transformer", "deterministic_maml"]


def _load(method: str, seed: int):
    if method == "MLMUQ":
        d = np.load(f"results/main/seed_{seed}/test_predictions.npz")
        return d["probs"].astype(np.float64), d["labels"].astype(np.int64)
    if method == "distill":
        d = np.load(f"results/distill/seed_{seed}/test_predictions.npz")
        return d["probs"].astype(np.float64), d["labels"].astype(np.int64)
    d = np.load(f"results/baselines/seed_{seed}/{method}_preds.npz")
    return d["probs"].astype(np.float64), d["y_true"].astype(np.int64)


def _apply(p: np.ndarray, t: float) -> np.ndarray:
    logits = np.log(np.clip(p, 1e-12, 1.0)) / t
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def evaluate_method(method: str) -> dict:
    recs = []
    for seed in SEEDS:
        p, y = _load(method, seed)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1000)
        cal, ev = next(sss.split(p, y))
        res = minimize_scalar(
            lambda t: nll(y[cal], _apply(p[cal], float(t))),
            bounds=(0.05, 5.0), method="bounded",
        )
        t = float(res.x)
        recs.append({
            "seed": seed, "temperature": t,
            "raw_nll": nll(y[ev], p[ev]),
            "scaled_nll": nll(y[ev], _apply(p[ev], t)),
            "raw_ece": ece(y[ev], p[ev]),
            "scaled_ece": ece(y[ev], _apply(p[ev], t)),
        })
    out = {"per_seed": recs}
    for k in ["temperature", "raw_nll", "scaled_nll", "raw_ece", "scaled_ece"]:
        vals = np.array([r[k] for r in recs])
        out[k] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}
    return out


def main() -> None:
    out = {}
    for m in METHODS:
        if m == "distill" and not Path("results/distill/seed_42/test_predictions.npz").exists():
            continue
        print("[temperature]", m, flush=True)
        out[m] = evaluate_method(m)
        r = out[m]
        print(f"  T={r['temperature']['mean']:.3f} raw NLL {r['raw_nll']['mean']:.4f} -> "
              f"{r['scaled_nll']['mean']:.4f}; raw ECE {r['raw_ece']['mean']:.4f} -> "
              f"{r['scaled_ece']['mean']:.4f}")
    p = Path("results/analysis/temperature_scaling.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
