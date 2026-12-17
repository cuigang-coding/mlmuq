"""Full meta-training run with optional tree-teacher distillation.

The out-of-fold XGBoost teacher is built on the meta-training partition only;
the evaluated student remains MLMUQ alone.  Writes main-comparable artifacts
under ``results/distill/seed_<s>/``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import MLMUQConfig
from .data import load_and_preprocess
from .distill import make_oof_teacher
from .train_mlmuq import evaluate_all_splits, save_run_artifacts, train_model

DEFAULT_DATA = {
    "ecs": "../数据集/1-400 education_career_success.csv",
    "jp": "../数据集/2-700 job_placement.csv",
    "ng": "../数据集/3-5219 nigerian-graduates.csv",
}


def main() -> None:
    p = argparse.ArgumentParser(description="Full MLMUQ training with tree distillation")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--weight", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--results-dir", type=Path, default=Path("results/distill"))
    p.add_argument("--ecs-csv", type=Path, default=Path(DEFAULT_DATA["ecs"]))
    p.add_argument("--jp-csv", type=Path, default=Path(DEFAULT_DATA["jp"]))
    p.add_argument("--ng-csv", type=Path, default=Path(DEFAULT_DATA["ng"]))
    p.add_argument("--outer-iters", type=int, default=1200)
    args = p.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    t0 = time.time()
    dataset = load_and_preprocess(args.ecs_csv, args.jp_csv, args.ng_csv, seed=args.seed)
    cfg = MLMUQConfig(
        seed=args.seed,
        outer_iterations=args.outer_iters,
        device="cpu",
        distill_weight=args.weight,
        distill_temperature=args.temperature,
    )
    train_idx = np.where(dataset.train_mask.numpy())[0]
    teacher = make_oof_teacher(dataset, train_idx, seed=args.seed, n_splits=5)
    t_teacher = time.time() - t0
    model, trainer, info = train_model(
        dataset, cfg, seed=args.seed, train_indices=train_idx,
        kl_weight=cfg.kl_weight, device="cpu", verbose=False,
        teacher_probs=teacher,
    )
    metrics, pred, test_idx = evaluate_all_splits(
        model, dataset, cfg, device="cpu", return_predictions=True
    )
    out_dir = args.results_dir / f"seed_{args.seed}"
    save_run_artifacts(
        out_dir, model, dataset, cfg, args.seed, cfg.kl_weight, metrics, info,
        device="cpu", precomputed_pred=pred, precomputed_test_idx=test_idx,
    )
    meta = {
        "seed": args.seed,
        "distill_weight": args.weight,
        "distill_temperature": args.temperature,
        "train_indices": int(len(train_idx)),
        "teacher_seconds": t_teacher,
        "total_seconds": time.time() - t0,
    }
    (out_dir / "distill_meta.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(out_dir / "teacher_probs.npz", teacher=teacher)
    print(
        f"[distill] seed {args.seed} acc={metrics['pooled']['accuracy']:.2f} "
        f"f1={metrics['pooled']['macro_f1']:.4f} nll={metrics['pooled']['nll']:.4f} "
        f"ece={metrics['pooled']['ece']:.4f} time={time.time()-t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
