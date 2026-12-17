from __future__ import annotations

"""Auxiliary analyses used to replace unsupported numbers in the original draft:

  * ``kl``: empirical KL(q||p_meta) per parameter for the learned data-dependent
    prior versus a fixed N(0, I) prior, computed on the saved main checkpoints.
  * ``fewshot``: adaptation performance with support-set sizes 5/10/15/30/50
    per class drawn from the meta-training split of each dataset; adapted
    models are evaluated on the full held-out test split (pooled and per
    dataset).

Usage:
  python -m mlmuq.extra_analyses --part kl
  python -m mlmuq.extra_analyses --part fewshot --support-sizes 5,10,15,30,50
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import DOMAIN_NAMES, batch_from_indices, domain_class_priors, load_and_preprocess
from .metrics import compute_metrics
from .meta_trainer import predict_indices
from .train_mlmuq import SEEDS, load_model_from_checkpoint


def _write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def run_kl(args):
    out = {}
    per_seed = []
    for seed in args.seeds:
        ckpt_path = args.results_dir / "main" / f"seed_{seed}" / "checkpoint.pt"
        if not ckpt_path.exists():
            continue
        ds = load_and_preprocess(args.ecs_csv, args.jp_csv, args.ng_csv, seed=seed)
        model, _ = load_model_from_checkpoint(ckpt_path, ds, device="cpu")
        with torch.no_grad():
            kl_learned_sum = float(model.kl_sum().item())
            # fixed standard-normal prior
            saved_mu, saved_sigma = model.prior_mu.clone(), model.prior_sigma.clone()
            model.prior_mu.zero_()
            model.prior_sigma.fill_(1.0)
            kl_fixed_sum = float(model.kl_sum().item())
            model.prior_mu.copy_(saved_mu)
            model.prior_sigma.copy_(saved_sigma)
        n_params = model.num_params
        rec = {
            "seed": seed,
            "kl_learned_per_param": kl_learned_sum / n_params,
            "kl_fixed_per_param": kl_fixed_sum / n_params,
            "kl_learned_sum": kl_learned_sum,
            "kl_fixed_sum": kl_fixed_sum,
            "prior_scale_mean": float(saved_sigma.mean().item()),
        }
        per_seed.append(rec)
        print(f"[kl] seed {seed}: learned/param={rec['kl_learned_per_param']:.6f} "
              f"fixed/param={rec['kl_fixed_per_param']:.6f}")
    if per_seed:
        out = {
            "per_seed": per_seed,
            "mean_learned_per_param": float(np.mean([r["kl_learned_per_param"] for r in per_seed])),
            "sd_learned_per_param": float(np.std([r["kl_learned_per_param"] for r in per_seed], ddof=1)),
            "mean_fixed_per_param": float(np.mean([r["kl_fixed_per_param"] for r in per_seed])),
            "sd_fixed_per_param": float(np.std([r["kl_fixed_per_param"] for r in per_seed], ddof=1)),
        }
    _write(args.results_dir / "extra" / "kl_analysis.json", out)
    print("[kl] done")


def run_fewshot(args):
    support_sizes = [int(x) for x in args.support_sizes.split(",")]
    results = {str(k): [] for k in support_sizes}
    for seed in args.seeds:
        ckpt_path = args.results_dir / "main" / f"seed_{seed}" / "checkpoint.pt"
        if not ckpt_path.exists():
            continue
        ds = load_and_preprocess(args.ecs_csv, args.jp_csv, args.ng_csv, seed=seed)
        model, _ = load_model_from_checkpoint(ckpt_path, ds, device="cpu")
        labels = ds.labels.numpy()
        domains = ds.domains.numpy()
        train_mask = ds.train_mask.numpy()
        test_idx = np.where(ds.test_mask.numpy())[0]
        prior = domain_class_priors(ds) if args.prior_adjust else None
        orig_mu = model.mu.detach().clone()
        rng = np.random.default_rng(seed * 131 + 7)
        for k in support_sizes:
            mu_copy = orig_mu.clone()
            probs_all = np.zeros((len(test_idx), 5), dtype=np.float32)
            for dom in range(3):
                sup = []
                dom_train = np.where(train_mask & (domains == dom))[0]
                for c in range(5):
                    cls_idx = dom_train[labels[dom_train] == c]
                    if len(cls_idx) == 0:
                        continue
                    replace = len(cls_idx) < k
                    sup.extend(rng.choice(cls_idx, size=k, replace=replace).tolist())
                sup_t = torch.tensor(sorted(sup), dtype=torch.long)
                # inner-loop adaptation from the posterior mean
                theta = orig_mu.clone().requires_grad_(True)
                x_s, mask_s, y_s = batch_from_indices(ds, sup_t, "cpu")
                for _ in range(5):
                    logits, _ = model.forward_deterministic(theta, x_s, mask_s, training=True)
                    loss = F.cross_entropy(logits, y_s)
                    g = torch.autograd.grad(loss, theta)[0]
                    theta = (theta - 0.05 * g).detach().requires_grad_(True)
                # evaluate adapted posterior mean with MC posterior predictive
                with torch.no_grad():
                    model.mu.copy_(theta.detach())
                dom_test_local = np.where(domains[test_idx] == dom)[0]
                dom_test_global = test_idx[dom_test_local]
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed * 1000 + 7 + dom)
                    pred = predict_indices(
                        model, ds, dom_test_global, "cpu", num_samples=args.eval_samples,
                        prior_adjust=prior,
                    )
                probs_all[dom_test_local] = pred["probs"]
                with torch.no_grad():
                    model.mu.copy_(orig_mu)
            y_test = labels[test_idx]
            m = compute_metrics(y_test, probs_all)
            rec = {"seed": seed, "support_per_class": k, **m}
            results[str(k)].append(rec)
            print(f"[fewshot] seed {seed} k={k}: acc={m['accuracy']:.2f} nll={m['nll']:.3f} uce={m['uce']:.3f}")
        # restore
        with torch.no_grad():
            model.mu.copy_(orig_mu)
    summary = {}
    for k, recs in results.items():
        if not recs:
            continue
        entry = {"support_per_class": int(k), "seeds": [r["seed"] for r in recs]}
        for metric in ["accuracy", "macro_f1", "nll", "brier", "ece", "uce"]:
            vals = [r[metric] for r in recs]
            entry[metric] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        summary[k] = entry
    _write(args.results_dir / "extra" / "fewshot_adaptation.json", {"summary": summary, "per_seed": results})
    print("[fewshot] done")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["kl", "fewshot"], required=True)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--seeds", type=str, default="42,43,44,45,46")
    p.add_argument("--ecs-csv", type=str, default="../数据集/1-400 education_career_success.csv")
    p.add_argument("--jp-csv", type=str, default="../数据集/2-700 job_placement.csv")
    p.add_argument("--ng-csv", type=str, default="../数据集/3-5219 nigerian-graduates.csv")
    p.add_argument("--support-sizes", type=str, default="5,10,15,30,50")
    p.add_argument("--eval-samples", type=int, default=30)
    p.add_argument("--prior-adjust", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.part == "kl":
        run_kl(args)
    else:
        run_fewshot(args)


if __name__ == "__main__":
    main()
