from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .config import MLMUQConfig
from .data import (
    DOMAIN_NAMES,
    MetaDataset,
    MODALITY_ORDER,
    domain_class_priors,
    load_and_preprocess,
)
from .meta_trainer import MetaTrainer, evaluate_indices, predict_indices
from .metrics import compute_metrics
from .model import MLMUQBase, MLMUQModel, ModalitySpec


SEEDS = [42, 43, 44, 45, 46]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_specs(dataset: MetaDataset) -> dict[str, ModalitySpec]:
    return {
        m: ModalitySpec(
            continuous_dim=int(dataset.modalities[m].continuous.shape[1]),
            categorical_cardinalities=list(dataset.modalities[m].cardinalities),
        )
        for m in MODALITY_ORDER
    }


def build_model(dataset: MetaDataset, cfg: MLMUQConfig, device: str = "cpu") -> MLMUQModel:
    specs = build_model_specs(dataset)
    base = MLMUQBase(
        modality_specs=specs,
        embedding_dim=cfg.embedding_dim,
        hidden_dims=cfg.encoder_dims,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        num_heads=cfg.attention_heads,
        num_classes=cfg.num_classes,
        norm_type=getattr(cfg, "norm_type", "batch"),
        attention_sigma_norm=getattr(cfg, "attention_sigma_norm", "none"),
        fusion_mode=getattr(cfg, "fusion_mode", "attn"),
    )
    model = MLMUQModel(
        base,
        num_classes=cfg.num_classes,
        init_sigma=cfg.init_posterior_sigma,
        use_uncertainty_weighting=cfg.use_uncertainty_weighting,
        use_attention=cfg.use_cross_modality_attention,
    )
    return model.to(device)


def split_meta_train_val(
    dataset: MetaDataset, seed: int, val_frac: float = 0.10
) -> tuple[np.ndarray, np.ndarray]:
    """Carve a stratified 10% validation set out of the meta-training partition."""
    train_idx = np.where(dataset.train_mask.numpy())[0]
    domains = dataset.domains.numpy()
    labels = dataset.labels.numpy()
    rng = np.random.default_rng(seed + 99991)
    inner_parts = []
    val_parts = []
    for dom in range(3):
        idx = train_idx[domains[train_idx] == dom]
        y = labels[idx]
        # Ensure every class has at least 2 examples for stratification.
        strat = y if np.min(np.bincount(y)) >= 2 else None
        try:
            tr, va = train_test_split(
                idx, test_size=val_frac, random_state=seed + dom, stratify=strat
            )
        except ValueError:
            rng.shuffle(idx)
            n_val = max(1, int(round(len(idx) * val_frac)))
            tr, va = idx[n_val:], idx[:n_val]
        inner_parts.append(np.sort(tr))
        val_parts.append(np.sort(va))
    return np.sort(np.concatenate(inner_parts)), np.sort(np.concatenate(val_parts))


def train_model(
    dataset: MetaDataset,
    cfg: MLMUQConfig,
    seed: int,
    train_indices: np.ndarray,
    kl_weight: float | None = None,
    device: str = "cpu",
    verbose: bool = True,
    teacher_probs: np.ndarray | None = None,
) -> tuple[MLMUQModel, MetaTrainer, dict[str, Any]]:
    set_seed(seed)
    model = build_model(dataset, cfg, device=device)
    trainer = MetaTrainer(
        model=model,
        cfg=cfg,
        dataset=dataset,
        device=device,
        train_indices=train_indices,
        kl_weight=kl_weight,
        teacher_probs=teacher_probs,
    )
    if verbose:
        print(
            f"[seed {seed}] training MLMUQ: iters={cfg.outer_iterations} "
            f"meta_batch={cfg.meta_batch_size} support={cfg.support_per_class} "
            f"query={cfg.query_per_class} kl_weight={trainer.kl_weight} "
            f"ddp={cfg.use_data_dependent_prior} uw={cfg.use_uncertainty_weighting} "
            f"attn={cfg.use_cross_modality_attention}"
        )
    state = trainer.train()
    info = {
        "final_support_loss": state.avg_support_loss,
        "final_query_loss": state.avg_query_loss,
        "final_nll": state.avg_nll,
        "final_kl": state.kl,
        "kl_weight": trainer.kl_weight,
        "history": state.history,
    }
    return model, trainer, info


def tune_kl_weight(
    dataset: MetaDataset,
    cfg: MLMUQConfig,
    seed: int,
    tune_iters: int = 80,
    device: str = "cpu",
) -> tuple[float, list[dict[str, float]]]:
    """Select kl_weight from cfg.kl_weight_candidates by validation NLL on a
    stratified 10% split of the meta-training data."""
    inner_idx, val_idx = split_meta_train_val(dataset, seed=seed, val_frac=0.10)
    records = []
    best_w = cfg.kl_weight
    best_nll = float("inf")
    for candidate in cfg.kl_weight_candidates:
        tune_cfg = MLMUQConfig(**asdict(cfg))
        tune_cfg.outer_iterations = tune_iters
        tune_cfg.log_every = max(tune_cfg.log_every, tune_iters)
        model, _, _ = train_model(
            dataset,
            tune_cfg,
            seed=seed,
            train_indices=inner_idx,
            kl_weight=candidate,
            device=device,
            verbose=False,
        )
        prior_adj = (
            domain_class_priors(dataset)
            if getattr(cfg, "use_prior_adjustment", False)
            else None
        )
        ev = evaluate_indices(
            model, dataset, val_idx, device, num_samples=cfg.eval_mc_samples,
            prior_adjust=prior_adj,
        )
        val_nll = float(ev["nll"])
        records.append(
            {
                "kl_weight": float(candidate),
                "val_nll": val_nll,
                "val_accuracy": float(ev["accuracy"]),
            }
        )
        print(
            f"[seed {seed}] kl_weight={candidate:.3f} -> val NLL={val_nll:.4f} "
            f"acc={ev['accuracy']:.2f}"
        )
        if val_nll < best_nll:
            best_nll = val_nll
            best_w = float(candidate)
    return best_w, records


def _metrics_from_prediction(
    dataset: MetaDataset, test_idx: np.ndarray, pred: dict[str, np.ndarray], mask: np.ndarray
) -> dict[str, Any]:
    from .metrics import compute_metrics

    y = dataset.labels.numpy()[test_idx][mask]
    probs = pred["probs"][mask]
    m = compute_metrics(y, probs)
    m.update(
        {
            "epistemic_mean": float(pred["epistemic"][mask].mean()),
            "aleatoric_mean": float(pred["aleatoric"][mask].mean()),
            "total_uncertainty_mean": float(pred["total_uncertainty"][mask].mean()),
            "sigma_academic_mean": float(pred["sigma_modality"][mask, 0].mean()),
            "sigma_skills_mean": float(pred["sigma_modality"][mask, 1].mean()),
            "sigma_experience_mean": float(pred["sigma_modality"][mask, 2].mean()),
        }
    )
    return m


def evaluate_all_splits(
    model: MLMUQModel,
    dataset: MetaDataset,
    cfg: MLMUQConfig,
    device: str = "cpu",
    return_predictions: bool = False,
):
    test_idx = np.where(dataset.test_mask.numpy())[0]
    domains = dataset.domains.numpy()
    prior_adj = (
        domain_class_priors(dataset)
        if getattr(cfg, "use_prior_adjustment", False)
        else None
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(cfg.seed) * 1000 + 7)
        pred = predict_indices(
            model, dataset, test_idx, device, num_samples=cfg.eval_mc_samples,
            prior_adjust=prior_adj,
        )
    y_dom = domains[test_idx]
    metrics: dict[str, Any] = {}
    metrics["pooled"] = _metrics_from_prediction(
        dataset, test_idx, pred, np.ones(len(test_idx), dtype=bool)
    )
    counts = {}
    for d, name in enumerate(DOMAIN_NAMES):
        mask = y_dom == d
        counts[name] = int(mask.sum())
        if mask.sum() > 0:
            metrics[name] = _metrics_from_prediction(dataset, test_idx, pred, mask)
    metrics["test_n_by_domain"] = counts
    if return_predictions:
        return metrics, pred, test_idx
    return metrics


def save_run_artifacts(
    out_dir: Path,
    model: MLMUQModel,
    dataset: MetaDataset,
    cfg: MLMUQConfig,
    seed: int,
    kl_weight: float,
    metrics: dict[str, Any],
    train_info: dict[str, Any],
    save_predictions: bool = True,
    device: str = "cpu",
    precomputed_pred: dict[str, np.ndarray] | None = None,
    precomputed_test_idx: np.ndarray | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_state": model.state_dict(),
        "cfg": {
            "hidden_dim": cfg.hidden_dim,
            "encoder_dims": list(cfg.encoder_dims),
            "embedding_dim": cfg.embedding_dim,
            "dropout": cfg.dropout,
            "attention_heads": cfg.attention_heads,
            "num_classes": cfg.num_classes,
            "norm_type": getattr(cfg, "norm_type", "batch"),
            "attention_sigma_norm": getattr(cfg, "attention_sigma_norm", "none"),
            "fusion_mode": getattr(cfg, "fusion_mode", "attn"),
            "use_data_dependent_prior": cfg.use_data_dependent_prior,
            "use_uncertainty_weighting": cfg.use_uncertainty_weighting,
            "use_cross_modality_attention": cfg.use_cross_modality_attention,
        },
        "seed": seed,
        "kl_weight": kl_weight,
    }
    torch.save(ckpt, out_dir / "checkpoint.pt")
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"seed": seed, "kl_weight": kl_weight, "metrics": metrics, "train_info": train_info}, f, indent=2)

    if save_predictions:
        if precomputed_pred is not None and precomputed_test_idx is not None:
            test_idx = precomputed_test_idx
            pred = precomputed_pred
        else:
            test_idx = np.where(dataset.test_mask.numpy())[0]
            prior_adj = (
                domain_class_priors(dataset)
                if getattr(cfg, "use_prior_adjustment", False)
                else None
            )
            pred = predict_indices(
                model, dataset, test_idx, device,
                num_samples=cfg.eval_mc_samples, prior_adjust=prior_adj,
            )
        np.savez_compressed(
            out_dir / "test_predictions.npz",
            indices=test_idx,
            probs=pred["probs"],
            preds=pred["preds"],
            epistemic=pred["epistemic"],
            aleatoric=pred["aleatoric"],
            total_uncertainty=pred["total_uncertainty"],
            sigma_modality=pred["sigma_modality"],
            attention=pred.get("attention", np.zeros((len(test_idx), 0))),
            labels=dataset.labels.numpy()[test_idx],
            domains=dataset.domains.numpy()[test_idx],
        )


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MLMUQ B-lite training (PyTorch)")
    p.add_argument("--ecs-csv", type=Path, required=True)
    p.add_argument("--jp-csv", type=Path, required=True)
    p.add_argument("--ng-csv", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outer-iters", type=int, default=1200)
    p.add_argument("--meta-batch-size", type=int, default=4)
    p.add_argument("--support-per-class", type=int, default=5)
    p.add_argument("--query-per-class", type=int, default=15)
    p.add_argument("--kl-weight", type=float, default=0.05)
    p.add_argument("--tune-kl", action="store_true")
    p.add_argument("--tune-iters", type=int, default=80)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--exp-dir", type=Path, default=Path("runs/mlmuq"))
    return p


def main() -> None:
    args = build_argparser().parse_args()
    cfg = MLMUQConfig(
        seed=args.seed,
        outer_iterations=args.outer_iters,
        meta_batch_size=args.meta_batch_size,
        support_per_class=args.support_per_class,
        query_per_class=args.query_per_class,
        kl_weight=args.kl_weight,
        device=args.device,
    )
    dataset = load_and_preprocess(
        args.ecs_csv, args.jp_csv, args.ng_csv, seed=args.seed
    )
    kl_weight = cfg.kl_weight
    tuning_records = None
    if args.tune_kl:
        kl_weight, tuning_records = tune_kl_weight(
            dataset, cfg, seed=args.seed, tune_iters=args.tune_iters, device=args.device
        )
    train_idx = np.where(dataset.train_mask.numpy())[0]
    model, _, info = train_model(
        dataset,
        cfg,
        seed=args.seed,
        train_indices=train_idx,
        kl_weight=kl_weight,
        device=args.device,
    )
    metrics, pred, test_idx = evaluate_all_splits(
        model, dataset, cfg, device=args.device, return_predictions=True
    )
    out_dir = args.exp_dir / f"seed_{args.seed}"
    if tuning_records is not None:
        metrics["kl_tuning"] = tuning_records
    save_run_artifacts(
        out_dir, model, dataset, cfg, args.seed, kl_weight, metrics, info,
        device=args.device, precomputed_pred=pred, precomputed_test_idx=test_idx,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()


def load_model_from_checkpoint(
    checkpoint_path: Path | str,
    dataset: MetaDataset,
    device: str = "cpu",
) -> tuple[MLMUQModel, dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    c = ckpt["cfg"]
    cfg = MLMUQConfig(
        hidden_dim=c["hidden_dim"],
        norm_type=c.get("norm_type", "batch"),
        attention_sigma_norm=c.get("attention_sigma_norm", "none"),
        fusion_mode=c.get("fusion_mode", "attn"),
        encoder_dims=tuple(c["encoder_dims"]),
        embedding_dim=c["embedding_dim"],
        dropout=c["dropout"],
        attention_heads=c["attention_heads"],
        num_classes=c["num_classes"],
        use_data_dependent_prior=c.get("use_data_dependent_prior", True),
        use_uncertainty_weighting=c.get("use_uncertainty_weighting", True),
        use_cross_modality_attention=c.get("use_cross_modality_attention", True),
    )
    model = build_model(dataset, cfg, device=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt
