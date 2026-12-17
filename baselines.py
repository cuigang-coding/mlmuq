from __future__ import annotations

"""Baseline methods evaluated on the identical harmonised splits.

Implemented baselines (Table 1):
  * XGBoost (multi:softprob probabilities)
  * Random Forest (predict_proba tree-vote probabilities)
  * MLP (512-256-128 with dropout)
  * Standard BNN (same MLP with Monte-Carlo dropout, S=30 samples)
  * Deep Ensembles (5 MLPs, probability averaging)
  * Deterministic MAML (same multimodal backbone, first-order episodic update)
  * Multimodal Transformer (same backbone with standard attention, no
    uncertainty weighting, supervised training)
"""

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from .config import MLMUQConfig
from .data import (
    MetaDataset,
    batch_from_indices,
    domain_class_priors,
    sample_task_episodes,
    tabular_features,
)
from .metrics import compute_metrics
from .model import MLMUQBase, ModalitySpec


class TabularMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, int, int] = (512, 256, 128),
        dropout: float = 0.3,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        d1, d2, d3 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_dim, d1),
            nn.BatchNorm1d(d1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d1, d2),
            nn.BatchNorm1d(d2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d2, d3),
            nn.BatchNorm1d(d3),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(d3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


def train_tabular_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    hidden_dims: tuple[int, int, int] = (512, 256, 128),
    device: str = "cpu",
) -> TabularMLP:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TabularMLP(
        X_train.shape[1], hidden_dims=hidden_dims, dropout=dropout, num_classes=5
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict_mlp(model: TabularMLP, X: np.ndarray, mc_samples: int = 1, device: str = "cpu"):
    x_t = torch.tensor(X, dtype=torch.float32, device=device)
    if mc_samples <= 1:
        model.eval()
        probs = torch.softmax(model(x_t), dim=-1)
        return probs.cpu().numpy(), None
    # Monte-Carlo dropout: keep dropout active, average S stochastic passes.
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    # BatchNorm keeps running statistics (eval mode) while dropout is active.
    probs_list = []
    for _ in range(mc_samples):
        probs_list.append(torch.softmax(model(x_t), dim=-1))
    probs_stack = torch.stack(probs_list, dim=0)  # [S, N, C]
    mean_probs = probs_stack.mean(dim=0)
    eps = 1e-12
    ent = -(probs_stack * torch.log(probs_stack.clamp_min(eps))).sum(-1).mean(0)
    pred_ent = -(mean_probs * torch.log(mean_probs.clamp_min(eps))).sum(-1)
    epistemic = (pred_ent - ent).clamp_min(0.0)
    return mean_probs.cpu().numpy(), {
        "epistemic": epistemic.cpu().numpy(),
        "aleatoric": ent.cpu().numpy(),
    }


def run_tree_baselines(
    dataset: MetaDataset,
    seed: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    X_train = tabular_features(dataset, train_idx)
    X_test = tabular_features(dataset, test_idx)
    y_train = dataset.labels.numpy()[train_idx]
    y_test = dataset.labels.numpy()[test_idx]

    results: dict[str, dict[str, np.ndarray]] = {}

    xgb = XGBClassifier(
        objective="multi:softprob",
        num_class=5,
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=4,
    )
    xgb.fit(X_train, y_train)
    probs_xgb = xgb.predict_proba(X_test)
    results["xgboost"] = {"probs": probs_xgb, "y_true": y_test}

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(X_train, y_train)
    probs_rf = rf.predict_proba(X_test)
    results["random_forest"] = {"probs": probs_rf, "y_true": y_test}
    return results


def run_mlp_baselines(
    dataset: MetaDataset,
    seed: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    epochs: int = 60,
    device: str = "cpu",
) -> dict[str, dict[str, Any]]:
    X_train = tabular_features(dataset, train_idx)
    X_test = tabular_features(dataset, test_idx)
    y_train = dataset.labels.numpy()[train_idx]
    y_test = dataset.labels.numpy()[test_idx]

    results: dict[str, dict[str, Any]] = {}

    # MLP
    mlp = train_tabular_mlp(X_train, y_train, seed=seed, epochs=epochs, device=device)
    probs_mlp, _ = predict_mlp(mlp, X_test, mc_samples=1, device=device)
    results["mlp"] = {"probs": probs_mlp, "y_true": y_test}

    # Standard BNN = MC dropout (S=30)
    bnn = train_tabular_mlp(X_train, y_train, seed=seed + 1, epochs=epochs, device=device)
    probs_bnn, unc_bnn = predict_mlp(bnn, X_test, mc_samples=30, device=device)
    results["standard_bnn"] = {
        "probs": probs_bnn,
        "y_true": y_test,
        "epistemic": unc_bnn["epistemic"],
        "aleatoric": unc_bnn["aleatoric"],
    }

    # Deep Ensembles (5 MLPs)
    ensemble_probs = []
    for i in range(5):
        m = train_tabular_mlp(
            X_train, y_train, seed=seed * 10 + i + 7, epochs=epochs, device=device
        )
        p, _ = predict_mlp(m, X_test, mc_samples=1, device=device)
        ensemble_probs.append(p)
    probs_ens = np.mean(np.stack(ensemble_probs, 0), axis=0)
    results["deep_ensembles"] = {"probs": probs_ens, "y_true": y_test}
    return results


# ---------------------------------------------------------------------------
# Deterministic multimodal baselines (same backbone as MLMUQ)
# ---------------------------------------------------------------------------
def _flatten_params(module: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()])


def _forward_flat_multimodal(
    base: MLMUQBase,
    theta: torch.Tensor,
    x: dict[str, dict[str, torch.Tensor]],
    mask: torch.Tensor,
    training: bool,
    use_uncertainty: bool = False,
    use_attention: bool = True,
) -> torch.Tensor:
    names = [name for name, _ in base.named_parameters()]
    params = {}
    offset = 0
    for name, p in base.named_parameters():
        numel = p.numel()
        params[name] = theta[offset : offset + numel].view_as(p)
        offset += numel
    base.train(training)
    h = functional_call(base, params, (), {"stage": "encode", "x": x})
    sigma = torch.ones_like(mask)
    logits, _ = functional_call(
        base,
        params,
        (),
        {
            "stage": "classify",
            "h": h,
            "mask": mask,
            "sigma": sigma,
            "use_uncertainty": use_uncertainty,
            "use_attention": use_attention,
        },
    )
    return logits


@torch.no_grad()
def _predict_multimodal(
    base: MLMUQBase,
    dataset: MetaDataset,
    indices: np.ndarray,
    device: torch.device,
    use_uncertainty: bool = False,
    use_attention: bool = True,
    batch_size: int = 256,
) -> np.ndarray:
    base.eval()
    probs_list = []
    for start in range(0, len(indices), batch_size):
        idx = torch.tensor(indices[start : start + batch_size], dtype=torch.long)
        x, mask, _ = batch_from_indices(dataset, idx, device)
        theta = _flatten_params(base)
        logits = _forward_flat_multimodal(
            base,
            theta,
            x,
            mask,
            training=False,
            use_uncertainty=use_uncertainty,
            use_attention=use_attention,
        )
        probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs_list, axis=0)


def train_multimodal_transformer(
    dataset: MetaDataset,
    specs: dict[str, ModalitySpec],
    seed: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: MLMUQConfig,
    device: str = "cpu",
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """Multimodal Transformer baseline: same encoders + standard attention
    (no uncertainty weighting), trained supervised on the meta-train split."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    base = MLMUQBase(
        modality_specs=specs,
        embedding_dim=cfg.embedding_dim,
        hidden_dims=cfg.encoder_dims,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        num_heads=cfg.attention_heads,
        num_classes=cfg.num_classes,
        norm_type=getattr(cfg, "norm_type", "batch"),
    ).to(device)
    opt = torch.optim.Adam(base.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    base.train()
    for epoch in range(epochs):
        perm = rng.permutation(len(train_idx))
        for start in range(0, len(perm), batch_size):
            batch_rows = train_idx[perm[start : start + batch_size]]
            if len(batch_rows) < 2:
                continue
            idx = torch.tensor(batch_rows, dtype=torch.long)
            x, mask, y = batch_from_indices(dataset, idx, device)
            h = base.encode(x)
            sigma = torch.ones_like(mask)
            logits, _ = base.classify(
                h, mask, sigma=sigma, use_uncertainty=False, use_attention=True
            )
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    probs = _predict_multimodal(
        base, dataset, test_idx, torch.device(device), use_uncertainty=False, use_attention=True
    )
    return {"probs": probs, "y_true": dataset.labels.numpy()[test_idx]}


def train_deterministic_maml(
    dataset: MetaDataset,
    specs: dict[str, ModalitySpec],
    seed: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: MLMUQConfig,
    device: str = "cpu",
    outer_iters: int = 200,
) -> dict[str, Any]:
    """Deterministic MAML baseline using first-order episodic updates."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    base = MLMUQBase(
        modality_specs=specs,
        embedding_dim=cfg.embedding_dim,
        hidden_dims=cfg.encoder_dims,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        num_heads=cfg.attention_heads,
        num_classes=cfg.num_classes,
        norm_type=getattr(cfg, "norm_type", "batch"),
    ).to(device)
    opt = torch.optim.Adam(base.parameters(), lr=cfg.svi_lr)
    params = [p for p in base.parameters()]
    for it in range(1, outer_iters + 1):
        episodes = sample_task_episodes(
            dataset=dataset,
            num_tasks=cfg.meta_batch_size,
            support_per_class=cfg.support_per_class,
            query_per_class=cfg.query_per_class,
            num_classes=cfg.num_classes,
            seed=seed * 100000 + it,
            allowed_indices=train_idx,
        )
        accum_grads = [torch.zeros_like(p) for p in params]
        for ep in episodes:
            x_spt, mask_spt, y_spt = batch_from_indices(dataset, ep.support_idx, device)
            x_q, mask_q, y_q = batch_from_indices(dataset, ep.query_idx, device)
            theta = _flatten_params(base).requires_grad_(True)
            for _ in range(cfg.inner_steps):
                logits = _forward_flat_multimodal(
                    base, theta, x_spt, mask_spt, training=True,
                    use_uncertainty=False, use_attention=True,
                )
                loss = F.cross_entropy(logits, y_spt)
                g = torch.autograd.grad(loss, theta, create_graph=False)[0]
                theta = (theta - cfg.inner_lr * g).detach().requires_grad_(True)
            logits_q = _forward_flat_multimodal(
                base, theta, x_q, mask_q, training=True,
                use_uncertainty=False, use_attention=True,
            )
            qloss = F.cross_entropy(logits_q, y_q)
            gq = torch.autograd.grad(qloss, theta, create_graph=False)[0]
            offset = 0
            for j, p in enumerate(params):
                numel = p.numel()
                accum_grads[j] += gq[offset : offset + numel].view_as(p)
                offset += numel
        opt.zero_grad()
        inv = 1.0 / len(episodes)
        for p, g in zip(params, accum_grads):
            p.grad = g * inv
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        if it % 50 == 0:
            print(f"[det-maml iter {it:04d}] query_loss={float(qloss.item()):.4f}")
    probs = _predict_multimodal(
        base, dataset, test_idx, torch.device(device), use_uncertainty=False, use_attention=True
    )
    # Deterministic MAML is trained with the same class-balanced episodic
    # protocol as MLMUQ, so apply the same meta-train class-prior correction.
    priors = domain_class_priors(dataset)[test_idx]
    probs = probs * priors
    probs = probs / probs.sum(axis=1, keepdims=True).clip(min=1e-12)
    return {"probs": probs, "y_true": dataset.labels.numpy()[test_idx]}
