from __future__ import annotations

"""Experiment runners for the reviewer-requested analyses.

Sub-commands (``--which``):
  main       5 seeds x main MLMUQ (kl_weight tuning on 10% meta-train val)
  baselines  XGBoost, Random Forest, MLP, MC-dropout BNN, Deep Ensembles,
             Multimodal Transformer, Deterministic MAML
  ablations  w/o data-dependent prior, w/o uncertainty decomposition,
             w/o cross-modality attention, w/o adaptive policy (3 datasets)
  controlled training coverage, label noise, missing modality, OOD transfer
  fairness   subgroup fairness audit
  error      confusion matrices and error analysis
  stats      paired McNemar / Wilcoxon / Holm tests and summary tables
"""

import argparse
import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from .baselines import (
    run_mlp_baselines,
    run_tree_baselines,
    train_deterministic_maml,
    train_multimodal_transformer,
)
from .config import MLMUQConfig
from .data import (
    DOMAIN_NAMES,
    MetaDataset,
    domain_class_priors,
    load_and_preprocess,
    tabular_feature_names,
    course_to_discipline_table,
)
from .meta_trainer import evaluate_indices, predict_indices
from .metrics import (
    compute_metrics,
    ece,
    holm_correction,
    mcnemar_paired,
    mean_sd_ci,
    per_class_report,
    uce,
    macro_f1,
    nll,
    brier_score,
    wilcoxon_paired,
)
from .train_mlmuq import (
    SEEDS,
    build_model_specs,
    evaluate_all_splits,
    load_model_from_checkpoint,
    save_run_artifacts,
    split_meta_train_val,
    train_model,
    tune_kl_weight,
)


DEFAULT_DATA = {
    "ecs": "../数据集/1-400 education_career_success.csv",
    "jp": "../数据集/2-700 job_placement.csv",
    "ng": "../数据集/3-5219 nigerian-graduates.csv",
}


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default, ensure_ascii=False)


def _load_dataset(args, seed: int) -> MetaDataset:
    return load_and_preprocess(
        args.ecs_csv, args.jp_csv, args.ng_csv, seed=seed, max_institutions=args.max_institutions
    )


def _parse_seeds(text: str) -> list[int]:
    return [int(s.strip()) for s in text.split(",") if s.strip()]


def _base_cfg(args, seed: int, **overrides) -> MLMUQConfig:
    cfg = MLMUQConfig(
        seed=seed,
        outer_iterations=args.outer_iters,
        meta_batch_size=args.meta_batch_size,
        support_per_class=args.support_per_class,
        query_per_class=args.query_per_class,
        kl_weight=args.kl_weight,
        inner_lr=args.inner_lr,
        reptile_lr=args.reptile_lr,
        svi_lr=args.svi_lr,
        train_mc_samples=args.train_mc_samples,
        eval_mc_samples=args.eval_mc_samples,
        kl_sum_normalizer=args.kl_sum_normalizer,
        hidden_dim=args.hidden_dim,
        encoder_dims=tuple(int(x) for x in args.encoder_dims.split(",")),
        norm_type=args.norm_type,
        domain_sampling=args.domain_sampling,
        query_sampling=args.query_sampling,
        use_prior_adjustment=args.prior_adjust,
        device=args.device,
        log_every=args.log_every,
        class_weight_power=args.class_weight_power,
        ordinal_penalty_weight=args.ordinal_penalty_weight,
        label_smoothing=args.label_smoothing,
        distill_weight=args.distill_weight,
        distill_temperature=args.distill_temperature,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _get_main_kl_weight(results_dir: Path, seed: int, default: float) -> float:
    p = results_dir / "main" / f"seed_{seed}" / "metrics.json"
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        return float(data.get("kl_weight", default))
    return float(default)


def _summarize_metrics(metric_dicts: list[dict[str, Any]], keys: list[str] | None = None) -> dict[str, Any]:
    if not metric_dicts:
        return {}
    if keys is None:
        keys = sorted(
            {
                k
                for d in metric_dicts
                for k, v in d.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
        )
    out = {}
    for k in keys:
        vals = [float(d[k]) for d in metric_dicts if k in d and d[k] is not None and np.isfinite(d[k])]
        if vals:
            out[k] = mean_sd_ci(vals)
    return out


# ===========================================================================
# Main experiments
# ===========================================================================
def run_main(args) -> None:
    out_root = args.results_dir / "main"
    seeds = _parse_seeds(args.seeds)
    for seed in seeds:
        out_dir = out_root / f"seed_{seed}"
        if args.resume and (out_dir / "metrics.json").exists():
            print(f"[main] seed {seed}: already completed, skipping")
            continue
        dataset = _load_dataset(args, seed)
        cfg = _base_cfg(args, seed)
        tuning_records = None
        kl_w = args.kl_weight
        if not args.skip_tune:
            kl_w, tuning_records = tune_kl_weight(
                dataset, cfg, seed=seed, tune_iters=args.tune_iters, device=args.device
            )
        train_idx = np.where(dataset.train_mask.numpy())[0]
        model, trainer, info = train_model(
            dataset, cfg, seed=seed, train_indices=train_idx,
            kl_weight=kl_w, device=args.device,
        )
        metrics, pred, test_idx = evaluate_all_splits(
            model, dataset, cfg, device=args.device, return_predictions=True
        )
        if tuning_records is not None:
            metrics["kl_tuning"] = tuning_records
        save_run_artifacts(
            out_dir, model, dataset, cfg, seed, kl_w, metrics, info,
            device=args.device, precomputed_pred=pred, precomputed_test_idx=test_idx,
        )
        print(f"[main] seed {seed} done: pooled=", {k: round(metrics['pooled'][k], 3) for k in ["accuracy", "macro_f1", "nll", "uce"]})

    # Summary over seeds
    pooled_list = []
    per_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAIN_NAMES}
    for seed in seeds:
        p = out_root / f"seed_{seed}" / "metrics.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text(encoding="utf-8"))["metrics"]
        pooled_list.append(m["pooled"])
        for d in DOMAIN_NAMES:
            if d in m:
                per_domain[d].append(m[d])
    summary = {"pooled": _summarize_metrics(pooled_list)}
    for d in DOMAIN_NAMES:
        if per_domain[d]:
            summary[d] = _summarize_metrics(per_domain[d])
    _write_json(out_root / "summary.json", summary)


# ===========================================================================
# Baselines
# ===========================================================================
def _save_method(
    seed_dir: Path,
    name: str,
    probs: np.ndarray,
    y_true: np.ndarray,
    indices: np.ndarray,
    extra: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    seed_dir.mkdir(parents=True, exist_ok=True)
    arrays = {"probs": probs, "y_true": y_true, "indices": indices}
    if extra:
        arrays.update(extra)
    np.savez_compressed(seed_dir / f"{name}_preds.npz", **arrays)
    metrics = compute_metrics(y_true, probs)
    if extra:
        if "epistemic" in extra:
            metrics["epistemic_mean"] = float(np.mean(extra["epistemic"]))
            metrics["aleatoric_mean"] = float(np.mean(extra["aleatoric"]))
    _write_json(seed_dir / f"{name}_metrics.json", metrics)
    return metrics


def run_baselines(args) -> None:
    out_root = args.results_dir / "baselines"
    seeds = _parse_seeds(args.seeds)
    for seed in seeds:
        seed_dir = out_root / f"seed_{seed}"
        if args.resume and (seed_dir / "all_metrics.json").exists():
            print(f"[baselines] seed {seed}: already completed, skipping")
            continue
        dataset = _load_dataset(args, seed)
        cfg = _base_cfg(args, seed)
        # Baseline backbones use the original 0.3 dropout setting.
        cfg.dropout = 0.3
        specs = build_model_specs(dataset)
        train_idx = np.where(dataset.train_mask.numpy())[0]
        test_idx = np.where(dataset.test_mask.numpy())[0]
        all_metrics: dict[str, Any] = {}

        tree_res = run_tree_baselines(dataset, seed, train_idx, test_idx)
        for name, r in tree_res.items():
            all_metrics[name] = _save_method(
                seed_dir, name, r["probs"], r["y_true"], test_idx
            )

        mlp_res = run_mlp_baselines(
            dataset, seed, train_idx, test_idx, epochs=args.mlp_epochs, device=args.device
        )
        for name, r in mlp_res.items():
            extra = {}
            if "epistemic" in r:
                extra = {"epistemic": r["epistemic"], "aleatoric": r["aleatoric"]}
            all_metrics[name] = _save_method(
                seed_dir, name, r["probs"], r["y_true"], test_idx, extra=extra
            )

        mt = train_multimodal_transformer(
            dataset, specs, seed, train_idx, test_idx, cfg,
            device=args.device, epochs=args.mt_epochs,
        )
        all_metrics["multimodal_transformer"] = _save_method(
            seed_dir, "multimodal_transformer", mt["probs"], mt["y_true"], test_idx
        )

        maml = train_deterministic_maml(
            dataset, specs, seed, train_idx, test_idx, cfg,
            device=args.device, outer_iters=args.maml_iters,
        )
        all_metrics["deterministic_maml"] = _save_method(
            seed_dir, "deterministic_maml", maml["probs"], maml["y_true"], test_idx
        )

        _write_json(seed_dir / "all_metrics.json", all_metrics)
        print(f"[baselines] seed {seed} done:", {k: round(v["accuracy"], 2) for k, v in all_metrics.items()})

    # summary
    method_names = [
        "xgboost", "random_forest", "mlp", "standard_bnn", "deep_ensembles",
        "multimodal_transformer", "deterministic_maml",
    ]
    summary = {}
    for name in method_names:
        recs = []
        for seed in seeds:
            p = out_root / f"seed_{seed}" / f"{name}_metrics.json"
            if p.exists():
                recs.append(json.loads(p.read_text(encoding="utf-8")))
        summary[name] = _summarize_metrics(recs)
    _write_json(out_root / "summary.json", summary)


# ===========================================================================
# Ablations
# ===========================================================================
ABLATIONS = {
    "wo_data_dependent_prior": {"use_data_dependent_prior": False},
    "wo_uncertainty_decomposition": {"use_uncertainty_weighting": False},
    "wo_cross_modality_attention": {"use_cross_modality_attention": False},
}


def run_ablations(args) -> None:
    out_root = args.results_dir / "ablations"
    seeds = _parse_seeds(args.seeds)
    for seed in seeds:
        seed_dir = out_root / f"seed_{seed}"
        dataset = _load_dataset(args, seed)
        kl_w = _get_main_kl_weight(args.results_dir, seed, args.kl_weight)
        train_idx = np.where(dataset.train_mask.numpy())[0]
        test_idx = np.where(dataset.test_mask.numpy())[0]

        selected_variants = ABLATIONS if args.ablation_variant == "all" else {
            args.ablation_variant: ABLATIONS[args.ablation_variant]
        }
        for variant, flags in selected_variants.items():
            if args.resume and (seed_dir / f"{variant}.json").exists():
                print(f"[ablations] seed {seed} {variant}: exists, skipping")
                continue
            cfg = _base_cfg(args, seed, **flags)
            model, _, info = train_model(
                dataset, cfg, seed=seed, train_indices=train_idx,
                kl_weight=kl_w, device=args.device,
            )
            metrics, pred, test_idx = evaluate_all_splits(
                model, dataset, cfg, device=args.device, return_predictions=True
            )
            metrics["variant"] = variant
            metrics["seed"] = seed
            metrics["train_info"] = info
            _write_json(seed_dir / f"{variant}.json", metrics)
            np.savez_compressed(
                seed_dir / f"{variant}_preds.npz",
                probs=pred["probs"], y_true=dataset.labels.numpy()[test_idx],
                preds=pred["preds"], indices=test_idx,
                epistemic=pred["epistemic"], aleatoric=pred["aleatoric"],
            )
            print(f"[ablations] seed {seed} {variant}: pooled acc=",
                  round(metrics["pooled"]["accuracy"], 2))

        # w/o adaptive policy: the deterministic heuristic only maps
        # uncertainty to guidance actions; predictive metrics are identical.
        policy_path = seed_dir / "wo_adaptive_policy.json"
        if args.ablation_variant in ("all", "wo_adaptive_policy") and not (args.resume and policy_path.exists()):
            main_path = args.results_dir / "main" / f"seed_{seed}" / "metrics.json"
            main_metrics = None
            if main_path.exists():
                main_metrics = json.loads(main_path.read_text(encoding="utf-8"))["metrics"]
            _write_json(
                policy_path,
                {
                    "variant": "wo_adaptive_policy",
                    "seed": seed,
                    "note": "The guidance heuristic does not alter predictive probabilities; "
                    "predictive metrics are identical to the full model by construction.",
                    "pooled": main_metrics["pooled"] if main_metrics else None,
                    "domains": {
                        d: main_metrics.get(d) for d in DOMAIN_NAMES
                    } if main_metrics else None,
                },
            )

    # summary per variant (pooled and per dataset)
    summary: dict[str, Any] = {}
    for variant in list(ABLATIONS.keys()) + ["wo_adaptive_policy"]:
        pooled_list = []
        per_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAIN_NAMES}
        for seed in seeds:
            p = out_root / f"seed_{seed}" / f"{variant}.json"
            if not p.exists():
                continue
            rec = json.loads(p.read_text(encoding="utf-8"))
            if record_dict_safe(rec.get("pooled")):
                pooled_list.append(rec["pooled"])
            for d in DOMAIN_NAMES:
                dd = rec.get(d) if d in rec else (rec.get("domains", {}) or {}).get(d)
                if dd:
                    per_domain[d].append(dd)
        entry = {"pooled": _summarize_metrics(pooled_list)}
        for d in DOMAIN_NAMES:
            if per_domain[d]:
                entry[d] = _summarize_metrics(per_domain[d])
        summary[variant] = entry
    _write_json(out_root / "summary.json", summary)


def record_dict_safe(rec: Any) -> bool:
    return isinstance(rec, dict) and "accuracy" in rec


# ===========================================================================
# Controlled experiments (R3-3)
# ===========================================================================
def _stratified_subsample(dataset: MetaDataset, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed * 7919 + int(frac * 1000))
    idx = np.where(dataset.train_mask.numpy())[0]
    domains = dataset.domains.numpy()
    labels = dataset.labels.numpy()
    selected = []
    for dom in range(3):
        for c in range(5):
            cls_idx = idx[(domains[idx] == dom) & (labels[idx] == c)]
            if len(cls_idx) == 0:
                continue
            n_take = max(1, int(round(len(cls_idx) * frac)))
            n_take = min(n_take, len(cls_idx))
            selected.extend(rng.choice(cls_idx, size=n_take, replace=False).tolist())
    return np.sort(np.asarray(selected))


def _main_test_metrics_by_seed(results_dir: Path, seeds: list[int]) -> list[dict[str, Any]]:
    out = []
    for seed in seeds:
        p = results_dir / "main" / f"seed_{seed}" / "metrics.json"
        if p.exists():
            rec = json.loads(p.read_text(encoding="utf-8"))
            out.append(rec["metrics"]["pooled"])
    return out


def run_controlled(args) -> None:
    out_root = args.results_dir / "controlled"
    seeds_main = _parse_seeds(args.seeds)
    seeds_ctrl = _parse_seeds(args.controlled_seeds)

    part = getattr(args, "controlled_part", "all")

    # ---------------------------------------------------------------- 1. coverage
    coverage_out: dict[str, Any] = {}
    coverage_fracs = [float(x) for x in args.coverage_fracs.split(",") if x.strip()]
    for frac in (coverage_fracs if part in ("all", "coverage") else []):
        key = f"coverage_{frac}"
        p = out_root / "coverage.json"
        if frac == 1.0:
            recs = _main_test_metrics_by_seed(args.results_dir, seeds_main)
            coverage_out[key] = {
                "fraction": frac,
                "seeds": seeds_main,
                "summary": _summarize_metrics(recs),
            }
            continue
        recs = []
        for seed in seeds_ctrl:
            cache = out_root / "coverage_runs" / f"frac_{frac}_seed_{seed}.json"
            if args.resume and cache.exists():
                recs.append(json.loads(cache.read_text(encoding="utf-8")))
                continue
            dataset = _load_dataset(args, seed)
            cfg = _base_cfg(args, seed)
            kl_w = _get_main_kl_weight(args.results_dir, seed, args.kl_weight)
            sub_idx = _stratified_subsample(dataset, frac, seed)
            model, _, info = train_model(
                dataset, cfg, seed=seed, train_indices=sub_idx,
                kl_weight=kl_w, device=args.device, verbose=False,
            )
            test_idx = np.where(dataset.test_mask.numpy())[0]
            prior_adj = domain_class_priors(dataset) if args.prior_adjust else None
            ev = evaluate_indices(model, dataset, test_idx, args.device,
                                  num_samples=cfg.eval_mc_samples, prior_adjust=prior_adj)
            rec = {"seed": seed, "n_train": int(len(sub_idx)), **ev}
            _write_json(cache, rec)
            recs.append(rec)
        cache_files = sorted((out_root / "coverage_runs").glob(f"frac_{frac}_seed_*.json"))
        recs_all = [json.loads(cf.read_text(encoding="utf-8")) for cf in cache_files]
        coverage_out[key] = {
            "fraction": frac,
            "seeds": sorted(r["seed"] for r in recs_all),
            "summary": _summarize_metrics(recs_all),
        }
    if part in ("all", "coverage"):
        _write_json(out_root / "coverage.json", coverage_out)

    # ------------------------------------------------------------- 2. label noise
    noise_out: dict[str, Any] = {}
    noise_rates = [float(x) for x in args.noise_rates.split(",") if x.strip()]
    for rate in (noise_rates if part in ("all", "noise") else []):
        key = f"noise_{rate}"
        if rate == 0.0:
            recs = _main_test_metrics_by_seed(args.results_dir, seeds_main)
            noise_out[key] = {"rate": rate, "seeds": seeds_main, "summary": _summarize_metrics(recs)}
            continue
        recs = []
        for seed in seeds_ctrl:
            cache = out_root / "noise_runs" / f"noise_{rate}_seed_{seed}.json"
            if args.resume and cache.exists():
                recs.append(json.loads(cache.read_text(encoding="utf-8")))
                continue
            dataset = _load_dataset(args, seed)
            cfg = _base_cfg(args, seed)
            kl_w = _get_main_kl_weight(args.results_dir, seed, args.kl_weight)
            # Corrupt only meta-training labels (test labels stay clean).
            noisy = copy.copy(dataset)
            labels = dataset.labels.clone()
            train_idx = torch.where(dataset.train_mask)[0].numpy()
            rng = np.random.default_rng(seed * 3301 + int(rate * 100))
            n_flip = int(round(rate * len(train_idx)))
            flip_rows = rng.choice(train_idx, size=n_flip, replace=False)
            y_np = labels.numpy()
            for r in flip_rows:
                true_c = y_np[r]
                other = rng.integers(0, 4)
                if other >= true_c:
                    other += 1
                y_np[r] = other
            labels = torch.tensor(y_np, dtype=torch.long)
            noisy.labels = labels
            train_idx_all = np.where(dataset.train_mask.numpy())[0]
            model, _, info = train_model(
                noisy, cfg, seed=seed, train_indices=train_idx_all,
                kl_weight=kl_w, device=args.device, verbose=False,
            )
            test_idx = np.where(dataset.test_mask.numpy())[0]
            prior_adj = domain_class_priors(dataset) if args.prior_adjust else None
            ev = evaluate_indices(model, dataset, test_idx, args.device,
                                  num_samples=cfg.eval_mc_samples, prior_adjust=prior_adj)
            rec = {"seed": seed, "rate": rate, **ev}
            _write_json(cache, rec)
            recs.append(rec)
        cache_files = sorted((out_root / "noise_runs").glob(f"noise_{rate}_seed_*.json"))
        recs_all = [json.loads(cf.read_text(encoding="utf-8")) for cf in cache_files]
        noise_out[key] = {
            "rate": rate,
            "seeds": sorted(r["seed"] for r in recs_all),
            "summary": _summarize_metrics(recs_all),
        }
    if part in ("all", "noise"):
        _write_json(out_root / "label_noise.json", noise_out)

    # ------------------------------------------------------- 3. missing modality
    missing_out: dict[str, Any] = {}
    condition_defs = {
        "none": None,
        "drop_academic": 0,
        "drop_skills": 1,
        "drop_experience": 2,
    }
    per_condition: dict[str, list[dict[str, Any]]] = {k: [] for k in condition_defs}
    per_condition["missing_rate_academic"] = []
    for seed in (seeds_main if part in ("all", "missing") else []):
        dataset = _load_dataset(args, seed)
        ckpt_path = args.results_dir / "main" / f"seed_{seed}" / "checkpoint.pt"
        if not ckpt_path.exists():
            continue
        model, ckpt = load_model_from_checkpoint(ckpt_path, dataset, device=args.device)
        cfg = _base_cfg(args, seed)
        prior_adj = domain_class_priors(dataset) if args.prior_adjust else None
        test_idx = np.where(dataset.test_mask.numpy())[0]
        for cond, drop_mod in condition_defs.items():
            override = dataset.mask.clone()
            if drop_mod is not None:
                override[:, drop_mod] = 0.0
            ev = evaluate_indices(
                model, dataset, test_idx, args.device,
                num_samples=cfg.eval_mc_samples, mask_override=override,
                prior_adjust=prior_adj,
            )
            per_condition[cond].append({"seed": seed, **ev})
        # missing-rate sweep on the academic modality
        for rate in [0.25, 0.5, 0.75, 1.0]:
            rng = np.random.default_rng(seed * 5501 + int(rate * 100))
            override = dataset.mask.clone()
            available = (dataset.mask[:, 0] > 0.5).numpy()
            rows = test_idx[available[test_idx]]
            n_drop = int(round(rate * len(rows)))
            drop_rows = rng.choice(rows, size=n_drop, replace=False) if n_drop > 0 else []
            if len(drop_rows) > 0:
                override[torch.tensor(drop_rows, dtype=torch.long), 0] = 0.0
            ev = evaluate_indices(
                model, dataset, test_idx, args.device,
                num_samples=cfg.eval_mc_samples, mask_override=override,
                prior_adjust=prior_adj,
            )
            per_condition["missing_rate_academic"].append(
                {"seed": seed, "rate": rate, **ev}
            )
    if part in ("all", "missing"):
        for cond, recs in per_condition.items():
            missing_out[cond] = _summarize_metrics(recs)
        _write_json(out_root / "missing_modality.json", missing_out)

    # ------------------------------------------------------------- 4. OOD transfer
    transfer_out: dict[str, Any] = {}
    transfer_dirs = [x.strip() for x in args.transfer_directions.split(",") if x.strip()]
    for direction in (transfer_dirs if part in ("all", "transfer") else []):
        recs = []
        for seed in seeds_ctrl:
            cache = out_root / "transfer_runs" / f"{direction}_seed_{seed}.json"
            if args.resume and cache.exists():
                recs.append(json.loads(cache.read_text(encoding="utf-8")))
                continue
            dataset = _load_dataset(args, seed)
            cfg = _base_cfg(args, seed)
            kl_w = _get_main_kl_weight(args.results_dir, seed, args.kl_weight)
            domains = dataset.domains.numpy()
            train_mask = dataset.train_mask.numpy()
            test_mask = dataset.test_mask.numpy()
            if direction == "us_to_ng":
                train_idx = np.where(train_mask & np.isin(domains, [0, 1]))[0]
                eval_idx = np.where(test_mask & (domains == 2))[0]
                eval_name = "NG"
            else:
                train_idx = np.where(train_mask & (domains == 2))[0]
                eval_idx = np.where(test_mask & np.isin(domains, [0, 1]))[0]
                eval_name = "ECS+JP"
            model, _, info = train_model(
                dataset, cfg, seed=seed, train_indices=train_idx,
                kl_weight=kl_w, device=args.device, verbose=False,
            )
            prior_adj = None
            if args.prior_adjust:
                # Source-domain empirical class prior (meta-training labels only)
                train_labels = dataset.labels.numpy()[train_idx]
                counts = np.bincount(train_labels, minlength=5).astype(np.float32)
                counts = counts / max(1.0, float(counts.sum()))
                prior_adj = np.tile(counts[None, :], (dataset.num_samples, 1))
            ev = evaluate_indices(model, dataset, eval_idx, args.device,
                                  num_samples=cfg.eval_mc_samples, prior_adjust=prior_adj)
            rec = {
                "seed": seed,
                "direction": direction,
                "eval_split": eval_name,
                "n_train": int(len(train_idx)),
                "n_eval": int(len(eval_idx)),
                **ev,
            }
            _write_json(cache, rec)
            recs.append(rec)
        cache_files = sorted((out_root / "transfer_runs").glob(f"{direction}_seed_*.json"))
        recs_all = [json.loads(cf.read_text(encoding="utf-8")) for cf in cache_files]
        transfer_out[direction] = {
            "seeds": sorted(r["seed"] for r in recs_all),
            "summary": _summarize_metrics(recs_all),
            "runs": recs_all,
        }
    if part in ("all", "transfer"):
        _write_json(out_root / "cross_dataset_transfer.json", transfer_out)


# ===========================================================================
# Fairness subgroup audit
# ===========================================================================
def _subgroup_metrics(y: np.ndarray, probs: np.ndarray, groups: pd.Series) -> list[dict[str, Any]]:
    rows = []
    for g in sorted(groups.dropna().unique().tolist()):
        mask = (groups == g).to_numpy()
        if mask.sum() == 0:
            continue
        yy = y[mask]
        pp = probs[mask]
        m = compute_metrics(yy, pp)
        rows.append(
            {
                "group": str(g),
                "n": int(mask.sum()),
                "small_sample": bool(mask.sum() < 30),
                "accuracy": float(m["accuracy"]),
                "macro_f1": float(m["macro_f1"]),
                "nll": float(m["nll"]),
                "ece": float(m["ece"]),
                "uce": float(m["uce"]),
            }
        )
    return rows


def run_fairness(args) -> None:
    out_root = args.results_dir / "fairness"
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = _parse_seeds(args.seeds)
    records = []
    for seed in seeds:
        dataset = _load_dataset(args, seed)
        pred_path = args.results_dir / "main" / f"seed_{seed}" / "test_predictions.npz"
        if not pred_path.exists():
            print(f"[fairness] missing main predictions for seed {seed}, skipping")
            continue
        pred = np.load(pred_path)
        idx = pred["indices"]
        y = pred["labels"]
        probs = pred["probs"]
        epi = pred["epistemic"]
        ale = pred["aleatoric"]
        fair = dataset.fairness.iloc[idx].reset_index(drop=True)

        # Derived grouping variables
        fair["age_group"] = pd.cut(
            fair["age"].astype(float),
            bins=[-np.inf, 22, 24, np.inf],
            labels=["<=22", "23-24", ">=25"],
        ).astype(str)
        fair.loc[fair["age"].isna(), "age_group"] = "not_recorded"
        # School grouping: top-5 schools in this test set + Other for NG.
        schools = fair["school"].astype(str)
        if fair["dataset"].iloc[0] == "NG":
            top5 = schools.value_counts().head(5).index.tolist()
            fair["school_group"] = schools.where(schools.isin(top5), "Other")
        else:
            fair["school_group"] = "not_recorded"

        for domain_name in fair["dataset"].unique():
            dmask = fair["dataset"] == domain_name
            sub_fair = fair.loc[dmask].reset_index(drop=True)
            y_d = y[dmask.to_numpy()]
            p_d = probs[dmask.to_numpy()]
            epi_d = epi[dmask.to_numpy()]
            ale_d = ale[dmask.to_numpy()]
            variable_candidates = [
                ("gender", sub_fair["gender"]),
                ("age_group", sub_fair["age_group"]),
                ("discipline", sub_fair["discipline"]),
                ("field_raw", sub_fair["field_raw"]),
            ]
            if domain_name == "NG":
                variable_candidates.append(("grad_year", sub_fair["grad_year"].astype(str)))
                variable_candidates.append(("school_group", sub_fair["school_group"]))
            for var, series in variable_candidates:
                for row in _subgroup_metrics(y_d, p_d, series):
                    group_mask = (series.astype(str) == row["group"]).to_numpy()
                    row["epistemic_mean"] = float(epi_d[group_mask].mean())
                    row["aleatoric_mean"] = float(ale_d[group_mask].mean())
                    row["seed"] = seed
                    row["dataset"] = domain_name
                    row["variable"] = var
                    records.append(row)

    df = pd.DataFrame(records)
    df.to_csv(out_root / "fairness_audit_per_seed.csv", index=False)
    if len(df) > 0:
        agg = (
            df.groupby(["dataset", "variable", "group"])
            .agg(
                n=("n", "mean"),
                accuracy_mean=("accuracy", "mean"),
                accuracy_sd=("accuracy", "std"),
                macro_f1_mean=("macro_f1", "mean"),
                nll_mean=("nll", "mean"),
                ece_mean=("ece", "mean"),
                uce_mean=("uce", "mean"),
                epistemic_mean=("epistemic_mean", "mean"),
                aleatoric_mean=("aleatoric_mean", "mean"),
                small_sample=("small_sample", "max"),
            )
            .reset_index()
        )
        agg.to_csv(out_root / "fairness_audit_summary.csv", index=False)
        _write_json(
            out_root / "fairness_audit_summary.json",
            agg.to_dict(orient="records"),
        )
    print(f"[fairness] wrote {len(records)} subgroup rows")


# ===========================================================================
# Error analysis / confusion matrices
# ===========================================================================
def run_error(args) -> None:
    out_root = args.results_dir / "error_analysis"
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = _parse_seeds(args.seeds)
    per_seed = []
    confusion_stack = []
    perclass_rows = []
    for seed in seeds:
        pred_path = args.results_dir / "main" / f"seed_{seed}" / "test_predictions.npz"
        if not pred_path.exists():
            continue
        pred = np.load(pred_path)
        y = pred["labels"]
        probs = pred["probs"]
        pcs = pred["preds"]
        rep = per_class_report(y, probs, num_classes=5)
        cm = np.asarray(rep["confusion_matrix"])
        confusion_stack.append(cm)
        # High-risk class error summaries
        true_l1 = y == 0
        true_l5 = y == 4
        false_reassurance = float(np.mean(pcs[true_l1] > 0)) if true_l1.any() else float("nan")
        premium_underestimate = float(np.mean(pcs[true_l5] < 4)) if true_l5.any() else float("nan")
        rec = {
            "seed": seed,
            "per_class": rep,
            "unemployed_false_reassurance_rate": false_reassurance,
            "premium_underestimate_rate": premium_underestimate,
        }
        per_seed.append(rec)
        for c in range(5):
            perclass_rows.append(
                {
                    "seed": seed,
                    "class": f"L{c + 1}",
                    "precision": rep["precision"][c],
                    "recall": rep["recall"][c],
                    "f1": rep["f1"][c],
                    "support": rep["support"][c],
                }
            )
        print(
            f"[error] seed {seed}: L1 false reassurance={false_reassurance:.3f}, "
            f"L5 underestimate={premium_underestimate:.3f}"
        )
    mean_cm = np.mean(np.stack(confusion_stack, 0), axis=0) if confusion_stack else np.zeros((5, 5))
    sd_cm = np.std(np.stack(confusion_stack, 0), axis=0, ddof=1) if len(confusion_stack) > 1 else np.zeros((5, 5))
    pcs_df = pd.DataFrame(perclass_rows)
    if len(pcs_df) > 0:
        pcs_df.to_csv(out_root / "per_class_per_seed.csv", index=False)
        pcs_df.groupby("class").agg(
            precision_mean=("precision", "mean"),
            precision_sd=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_sd=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
            support_mean=("support", "mean"),
        ).reset_index().to_csv(out_root / "per_class_summary.csv", index=False)
    _write_json(
        out_root / "error_analysis.json",
        {
            "per_seed": per_seed,
            "mean_confusion_matrix": mean_cm.tolist(),
            "sd_confusion_matrix": sd_cm.tolist(),
        },
    )
    np.savetxt(out_root / "mean_confusion_matrix.csv", mean_cm, delimiter=",", fmt="%.2f")
    print("[error] done")


# ===========================================================================
# Paired significance tests + summary tables
# ===========================================================================
def _load_main_preds(results_dir: Path, seed: int) -> dict[str, np.ndarray] | None:
    p = results_dir / "main" / f"seed_{seed}" / "test_predictions.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return {k: d[k] for k in d.files}


def _load_method_preds(results_dir: Path, seed: int, name: str) -> dict[str, np.ndarray] | None:
    p = results_dir / "baselines" / f"seed_{seed}" / f"{name}_preds.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return {k: d[k] for k in d.files}


def _continuous_metrics(y: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = np.asarray(probs).argmax(axis=1)
    return {
        "macro_f1": macro_f1(y, p),
        "nll": nll(y, probs),
        "brier": brier_score(y, probs),
        "ece": ece(y, probs),
        "uce": uce(y, probs),
    }


def _paired_comparison(
    y_list: list[np.ndarray],
    base_probs_list: list[np.ndarray],
    cmp_probs_list: list[np.ndarray],
) -> dict[str, Any]:
    acc_base, acc_cmp = [], []
    bl = []
    cl = []
    b = []
    c = []
    for y, pb, pc in zip(y_list, base_probs_list, cmp_probs_list):
        pred_b = pb.argmax(axis=1)
        pred_c = pc.argmax(axis=1)
        acc_b = float(np.mean(pred_b == y))
        acc_c = float(np.mean(pred_c == y))
        acc_base.append(acc_b)
        acc_cmp.append(acc_c)
        b.append(int(np.sum((pred_b == y) & (pred_c != y))))
        c.append(int(np.sum((pred_b != y) & (pred_c == y))))
        bl.append(_continuous_metrics(y, pb))
        cl.append(_continuous_metrics(y, pc))
    mc = mcnemar_paired(y_list, [pc.argmax(1) for pc in cmp_probs_list], [pb.argmax(1) for pb in base_probs_list])
    out: dict[str, Any] = {
        "accuracy_base": mean_sd_ci(acc_base),
        "accuracy_cmp": mean_sd_ci(acc_cmp),
        "mcnemar": mc,
    }
    for k in ["macro_f1", "nll", "brier", "ece", "uce"]:
        out[k] = wilcoxon_paired([d[k] for d in cl], [d[k] for d in bl])
    return out


def run_stats(args) -> None:
    out_root = args.results_dir / "stats"
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = _parse_seeds(args.seeds)
    method_names = [
        "xgboost", "random_forest", "mlp", "standard_bnn", "deep_ensembles",
        "multimodal_transformer", "deterministic_maml",
    ]
    splits = ["pooled"] + DOMAIN_NAMES
    results: dict[str, Any] = {}
    for split in splits:
        split_res: dict[str, Any] = {}
        for method in method_names:
            y_list = []
            base_probs_list = []
            cmp_probs_list = []
            for seed in seeds:
                mp = _load_main_preds(args.results_dir, seed)
                bp = _load_method_preds(args.results_dir, seed, method)
                if mp is None or bp is None:
                    continue
                y = mp["labels"]
                if split != "pooled":
                    dom_i = DOMAIN_NAMES.index(split)
                    mask = mp["domains"] == dom_i
                    y = y[mask]
                    p_main = mp["probs"][mask]
                    p_base = bp["probs"][mask]
                else:
                    p_main = mp["probs"]
                    p_base = bp["probs"]
                # Ensure aligned ordering
                if len(p_base) != len(p_main):
                    continue
                y_list.append(y)
                base_probs_list.append(p_base)
                cmp_probs_list.append(p_main)
            if not y_list:
                continue
            split_res[method] = _paired_comparison(y_list, base_probs_list, cmp_probs_list)
        # Holm correction across baselines for each test family
        methods_present = list(split_res.keys())
        if methods_present:
            p_mc = [split_res[m]["mcnemar"]["mcnemar_p"] for m in methods_present]
            adj = holm_correction(p_mc)
            for m, p in zip(methods_present, adj):
                split_res[m]["mcnemar"]["mcnemar_p_holm"] = p
            for metric in ["macro_f1", "nll", "brier", "ece", "uce"]:
                ps = [split_res[m][metric]["wilcoxon_p"] for m in methods_present]
                adj = holm_correction(ps)
                for m, p in zip(methods_present, adj):
                    split_res[m][metric]["wilcoxon_p_holm"] = p
        results[split] = split_res
    _write_json(out_root / "paired_tests.json", results)

    # summary table CSV: MLMUQ vs baselines (pooled) with mean ± sd / CI
    rows = []
    for method in ["MLMUQ"] + method_names:
        recs = []
        for seed in seeds:
            if method == "MLMUQ":
                p = args.results_dir / "main" / f"seed_{seed}" / "metrics.json"
                if p.exists():
                    recs.append(json.loads(p.read_text(encoding="utf-8"))["metrics"]["pooled"])
            else:
                p = args.results_dir / "baselines" / f"seed_{seed}" / f"{method}_metrics.json"
                if p.exists():
                    recs.append(json.loads(p.read_text(encoding="utf-8")))
        if not recs:
            continue
        summ = _summarize_metrics(recs)
        row = {"method": method}
        for k in ["accuracy", "macro_f1", "nll", "brier", "ece", "uce"]:
            if k in summ:
                row[f"{k}_mean"] = summ[k]["mean"]
                row[f"{k}_sd"] = summ[k]["sd"]
                row[f"{k}_ci_low"] = summ[k]["ci_low"]
                row[f"{k}_ci_high"] = summ[k]["ci_high"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_root / "table1_summary.csv", index=False)
    print("[stats] done")


# ===========================================================================
# CLI
# ===========================================================================
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MLMUQ experiment pipeline")
    p.add_argument("--which", type=str, required=True,
                   choices=["main", "baselines", "ablations", "controlled", "fairness", "error", "stats", "all"])
    p.add_argument("--ecs-csv", type=Path, default=Path(DEFAULT_DATA["ecs"]))
    p.add_argument("--jp-csv", type=Path, default=Path(DEFAULT_DATA["jp"]))
    p.add_argument("--ng-csv", type=Path, default=Path(DEFAULT_DATA["ng"]))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--seeds", type=str, default="42,43,44,45,46")
    p.add_argument("--controlled-seeds", type=str, default="42,43,44")
    p.add_argument("--ablation-variant", type=str, default="all",
                   choices=["all", "wo_data_dependent_prior", "wo_uncertainty_decomposition",
                            "wo_cross_modality_attention", "wo_adaptive_policy"])
    p.add_argument("--controlled-part", type=str, default="all",
                   choices=["all", "coverage", "noise", "missing", "transfer"])
    p.add_argument("--coverage-fracs", type=str, default="1.0,0.5,0.25,0.1")
    p.add_argument("--noise-rates", type=str, default="0.0,0.1,0.2,0.3")
    p.add_argument("--transfer-directions", type=str, default="us_to_ng,ng_to_us")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--outer-iters", type=int, default=1200)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--norm-type", type=str, default="batch", choices=["batch", "layer", "none"])
    p.add_argument("--encoder-dims", type=str, default="128,64,64")
    p.add_argument("--domain-sampling", type=str, default="uniform", choices=["uniform", "proportional"])
    p.add_argument("--query-sampling", type=str, default="natural", choices=["balanced", "natural", "weighted"])
    p.add_argument("--prior-adjust", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--meta-batch-size", type=int, default=4)
    p.add_argument("--support-per-class", type=int, default=5)
    p.add_argument("--query-per-class", type=int, default=15)
    p.add_argument("--kl-weight", type=float, default=0.05)
    p.add_argument("--inner-lr", type=float, default=0.05)
    p.add_argument("--reptile-lr", type=float, default=0.02)
    p.add_argument("--svi-lr", type=float, default=1e-3)
    p.add_argument("--train-mc-samples", type=int, default=10)
    p.add_argument("--eval-mc-samples", type=int, default=100)
    p.add_argument("--kl-sum-normalizer", type=float, default=200.0)
    p.add_argument("--max-institutions", type=int, default=30)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--skip-tune", action="store_true")
    p.add_argument("--tune-iters", type=int, default=80)
    p.add_argument("--mlp-epochs", type=int, default=40)
    p.add_argument("--mt-epochs", type=int, default=30)
    p.add_argument("--maml-iters", type=int, default=600)
    p.add_argument("--class-weight-power", type=float, default=0.0)
    p.add_argument("--ordinal-penalty-weight", type=float, default=0.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--distill-weight", type=float, default=0.0)
    p.add_argument("--distill-temperature", type=float, default=2.0)
    p.add_argument("--resume", action="store_true")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    # Save the complete NG course->discipline mapping used for the paper.
    try:
        table = course_to_discipline_table(args.ng_csv)
        table.to_csv(args.results_dir / "ng_course_discipline_mapping.csv", index=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] could not write course mapping: {exc}")

    if args.which in ("main", "all"):
        run_main(args)
    if args.which in ("baselines", "all"):
        run_baselines(args)
    if args.which in ("ablations", "all"):
        run_ablations(args)
    if args.which in ("controlled", "all"):
        run_controlled(args)
    if args.which in ("fairness", "all"):
        run_fairness(args)
    if args.which in ("error", "all"):
        run_error(args)
    if args.which in ("stats", "all"):
        run_stats(args)


if __name__ == "__main__":
    main()
