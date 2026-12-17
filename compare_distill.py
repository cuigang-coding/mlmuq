"""Compare 5-seed distilled MLMUQ against the main MLMUQ configuration."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import compute_metrics, mean_sd_ci
from .stats_analysis import paired_bootstrap

SEEDS = [42, 43, 44, 45, 46]
METRICS = ["accuracy", "macro_f1", "nll", "brier", "ece", "uce"]


def main() -> None:
    main_probs, dist_probs, ys, domains = [], [], [], []
    rows = {"MLMUQ": {k: [] for k in METRICS}, "distill": {k: [] for k in METRICS}}
    domain_rows = {"MLMUQ": {}, "distill": {}}
    for seed in SEEDS:
        mp = np.load(f"results/main/seed_{seed}/test_predictions.npz")
        dp = np.load(f"results/distill/seed_{seed}/test_predictions.npz")
        assert np.array_equal(mp["indices"], dp["indices"])
        assert np.array_equal(mp["labels"], dp["labels"])
        y = mp["labels"].astype(np.int64)
        pm = mp["probs"].astype(np.float64)
        pd = dp["probs"].astype(np.float64)
        main_probs.append(pm); dist_probs.append(pd); ys.append(y)
        domains.append(mp["domains"].astype(np.int64))
        mm = compute_metrics(y, pm); md = compute_metrics(y, pd)
        for k in METRICS:
            rows["MLMUQ"][k].append(mm[k]); rows["distill"][k].append(md[k])
        for g, name in enumerate(["ECS", "JP", "NG"]):
            m = mp["domains"] == g
            domain_rows["MLMUQ"].setdefault(name, []).append(compute_metrics(y[m], pm[m])["accuracy"])
            domain_rows["distill"].setdefault(name, []).append(compute_metrics(y[m], pd[m])["accuracy"])
    out = {}
    out["summary"] = {
        name: {k: mean_sd_ci(v) for k, v in d.items()} for name, d in rows.items()
    }
    out["per_domain_accuracy"] = {
        name: {d: mean_sd_ci(v) for d, v in dd.items()} for name, dd in domain_rows.items()
    }
    out["paired_bootstrap_distill_minus_main"] = paired_bootstrap(
        dist_probs, main_probs, ys, n_boot=2000, seed=20261218
    )
    # remove raw arrays if present
    out["paired_bootstrap_distill_minus_main"].pop("_raw_accuracy_diffs", None)
    p = Path("results/distill/comparison.json")
    p.write_text(json.dumps(out, indent=2))
    for name in ["MLMUQ", "distill"]:
        s = out["summary"][name]
        print(name, {k: (round(s[k]["mean"], 4), round(s[k]["sd"], 4)) for k in METRICS})
    print("paired distill-main:")
    for k, v in out["paired_bootstrap_distill_minus_main"].items():
        print(f"  {k:9s} diff {v['mean_diff']:+.4f} CI [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] p={v['p_two_sided']:.4f}")


if __name__ == "__main__":
    main()
