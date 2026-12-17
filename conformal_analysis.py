"""Split-conformal ordinal prediction-set evaluation on saved test predictions."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from .conformal import nonconformity, conformal_threshold, prediction_sets, evaluate_sets

SEEDS = [42, 43, 44, 45, 46]
METHODS = ["MLMUQ", "distill", "xgboost", "random_forest", "mlp", "standard_bnn",
           "deep_ensembles", "multimodal_transformer", "deterministic_maml"]


def _load(method: str, seed: int):
    if method == "MLMUQ":
        d = np.load(f"results/main/seed_{seed}/test_predictions.npz")
        return d["probs"].astype(np.float64), d["labels"].astype(np.int64), d["domains"].astype(np.int64)
    if method == "distill":
        d = np.load(f"results/distill/seed_{seed}/test_predictions.npz")
        return d["probs"].astype(np.float64), d["labels"].astype(np.int64), d["domains"].astype(np.int64)
    d = np.load(f"results/baselines/seed_{seed}/{method}_preds.npz")
    dm = np.load(f"results/main/seed_{seed}/test_predictions.npz")
    return d["probs"].astype(np.float64), d["y_true"].astype(np.int64), dm["domains"].astype(np.int64)


def evaluate_method(method: str, alphas=(0.1, 0.2), scores=("lac", "ordinal"), modes=("marginal", "domain")):
    records = []
    for seed in SEEDS:
        p, y, dom = _load(method, seed)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1000)
        cal, ev = next(sss.split(p, y))
        for alpha in alphas:
            for score in scores:
                full_cal = nonconformity(p[cal], None, score)
                full_ev = nonconformity(p[ev], None, score)
                for mode in modes:
                    mask_ev = np.zeros((len(ev), p.shape[1]), dtype=bool)
                    covs_groups = {}
                    if mode == "marginal":
                        sc = full_cal[np.arange(len(cal)), y[cal]]
                        q = conformal_threshold(sc, alpha)
                        mask_ev = full_ev <= q + 1e-12
                    else:
                        for g in np.unique(dom[ev]):
                            mc = dom[cal] == g
                            me = dom[ev] == g
                            sc = full_cal[mc][np.arange(mc.sum()), y[cal][mc]]
                            q = conformal_threshold(sc, alpha)
                            mask_ev[me] = full_ev[me] <= q + 1e-12
                    met = evaluate_sets(mask_ev, y[ev])
                    # per-domain coverage diagnostics
                    for g in range(3):
                        me = dom[ev] == g
                        if me.sum():
                            covs_groups[f"domain{g}_coverage"] = float(
                                mask_ev[me][np.arange(me.sum()), y[ev][me]].mean()
                            )
                    met.update(covs_groups)
                    met.update({"seed": seed, "alpha": alpha, "score": score,
                                "mode": mode, "target_coverage": 1 - alpha})
                    records.append(met)
    # aggregate mean/sd per configuration
    summary = {}
    keys_cfg = sorted({(r["alpha"], r["score"], r["mode"]) for r in records})
    for alpha, score, mode in keys_cfg:
        sub = [r for r in records if r["alpha"] == alpha and r["score"] == score and r["mode"] == mode]
        s = {}
        for k in sub[0]:
            if k in ("seed", "alpha", "score", "mode"):
                continue
            vals = np.array([r[k] for r in sub], dtype=float)
            s[k] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
        summary[f"alpha={alpha}_{score}_{mode}"] = s
    return {"records": records, "summary": summary}


def main():
    out = {}
    for m in METHODS:
        if m == "distill" and not Path("results/distill/seed_42/test_predictions.npz").exists():
            print("[conformal] distill predictions not found; skipping", flush=True)
            continue
        print("[conformal]", m, flush=True)
        out[m] = evaluate_method(m)
    outdir = Path("results/conformal"); outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "summary.json").write_text(json.dumps(out, indent=2))
    for m in out:
        s = out[m]["summary"]["alpha=0.1_lac_marginal"]
        sd = out[m]["summary"]["alpha=0.1_ordinal_domain"]
        print(f"{m:24s} LAC cov {s['coverage']['mean']:.3f} size {s['avg_set_size']['mean']:.2f} | "
              f"ord-domain cov {sd['coverage']['mean']:.3f} width {sd['avg_interval_width']['mean']:.2f}")

if __name__ == "__main__":
    main()
