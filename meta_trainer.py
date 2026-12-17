from __future__ import annotations

"""First-order Bayesian meta-training loop for the B-lite MLMUQ.

For each outer iteration:
  1. Sample a meta-batch of episodic tasks from the meta-training partition.
  2. Inner loop (per task): starting from the posterior-mean parameters mu,
     perform K=5 SGD steps on the support set -> adapted theta_i.
  3. Outer SVI/ELBO step: Monte-Carlo samples from the full-network
     variational posterior q_phi are used to compute the query-set
     negative log-likelihood plus the KL(q_phi || p_meta) term.
  4. First-order Reptile-style update of the posterior mean:
        mu <- mu + eta * (mean_i theta_i - mu).
  5. Every 10 outer iterations: update the full-network data-dependent prior
     by quantile matching.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import MLMUQConfig
from .data import MetaDataset, MODALITY_ORDER, batch_from_indices, sample_task_episodes
from .metrics import compute_metrics
from .model import MLMUQModel


@dataclass
class TrainState:
    iteration: int = 0
    avg_support_loss: float = 0.0
    avg_query_loss: float = 0.0
    avg_nll: float = 0.0
    kl: float = 0.0
    loss: float = 0.0
    history: list[dict[str, float]] = field(default_factory=list)


class MetaTrainer:
    def __init__(
        self,
        model: MLMUQModel,
        cfg: MLMUQConfig,
        dataset: MetaDataset,
        device: torch.device | str,
        train_indices: np.ndarray | torch.Tensor | None = None,
        kl_weight: float | None = None,
        teacher_probs: np.ndarray | None = None,
    ) -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.dataset = dataset
        self.device = torch.device(device)
        self.kl_weight = float(cfg.kl_weight if kl_weight is None else kl_weight)

        if train_indices is None:
            idx = torch.where(dataset.train_mask)[0].numpy()
        elif isinstance(train_indices, torch.Tensor):
            idx = train_indices.detach().cpu().numpy()
        else:
            idx = np.asarray(train_indices)
        self.train_indices = idx

        # Optional teacher distributions [N, C] for training-time distillation.
        self.teacher_probs = None
        if teacher_probs is not None:
            self.teacher_probs = torch.tensor(
                np.asarray(teacher_probs, dtype=np.float32), device=self.device
            )

        # Optional inverse-frequency class weights computed on train_indices.
        self.class_weights = None
        cw_power = float(getattr(cfg, "class_weight_power", 0.0))
        if cw_power > 0.0:
            labels_all = dataset.labels.detach().cpu().numpy()
            counts = np.bincount(labels_all[idx], minlength=cfg.num_classes).astype(np.float64)
            counts = np.maximum(counts, 1.0)
            w = (counts.sum() / (cfg.num_classes * counts)) ** cw_power
            w = w / w.mean()
            self.class_weights = torch.tensor(w, dtype=torch.float32, device=self.device)

        wd = float(getattr(cfg, "svi_weight_decay", 0.0))
        self.optimizer = torch.optim.AdamW(
            [
                {"params": [self.model.mu], "weight_decay": wd},
                {"params": [self.model.log_sigma], "weight_decay": 0.0},
            ],
            lr=cfg.svi_lr,
        )
        self.scheduler = None
        if getattr(cfg, "svi_lr_schedule", "constant") == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, int(cfg.outer_iterations))
            )

    # ------------------------------------------------------------------ inner
    def adapt_task(
        self,
        support_idx: torch.Tensor,
        query_idx: torch.Tensor,
        adapt_lr: float | None = None,
        adapt_steps: int | None = None,
    ) -> dict[str, Any]:
        """Adapt a copy of the posterior-mean parameters on a support set."""
        cfg = self.cfg
        lr = cfg.inner_lr if adapt_lr is None else adapt_lr
        steps = cfg.inner_steps if adapt_steps is None else adapt_steps
        x_spt, mask_spt, y_spt = batch_from_indices(self.dataset, support_idx, self.device)
        theta = self.model.mu.detach().clone().requires_grad_(True)
        for _ in range(steps):
            logits, _ = self.model.forward_deterministic(theta, x_spt, mask_spt, training=True)
            loss = F.cross_entropy(logits, y_spt)
            grad = torch.autograd.grad(loss, theta, create_graph=False)[0]
            theta = (theta - lr * grad).detach().requires_grad_(True)

        with torch.no_grad():
            logits_s, _ = self.model.forward_deterministic(theta, x_spt, mask_spt, training=True)
            support_loss = float(F.cross_entropy(logits_s, y_spt).item())
            query_loss = float("nan")
            if query_idx is not None and len(query_idx) > 0:
                x_q, mask_q, y_q = batch_from_indices(
                    self.dataset, query_idx, self.device
                )
                logits_q, _ = self.model.forward_deterministic(
                    theta, x_q, mask_q, training=True
                )
                query_loss = float(F.cross_entropy(logits_q, y_q).item())
        return {
            "theta": theta.detach(),
            "support_loss": support_loss,
            "query_loss": query_loss,
        }

    def _ordinal_penalty(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        levels = torch.arange(self.cfg.num_classes, dtype=probs.dtype, device=probs.device)
        return (probs * (levels.unsqueeze(0) - y.to(probs.dtype).unsqueeze(1)).abs()).sum(dim=-1).mean()

    # ------------------------------------------------------------------ outer
    def train(self, eval_callback=None, eval_every: int = 0) -> TrainState:
        """Run the outer meta-training loop.

        If ``eval_callback`` is provided it is called as ``eval_callback(it, self)``
        every ``eval_every`` outer iterations (used for validation tracking /
        checkpoint selection during tuning; default behaviour is unchanged).
        """
        cfg = self.cfg
        state = TrainState()
        history: list[dict[str, float]] = []
        model = self.model

        for it in range(1, cfg.outer_iterations + 1):
            domain_probs = None
            if getattr(cfg, "domain_sampling", "uniform") == "proportional":
                dom_all = self.dataset.domains.detach().cpu().numpy()
                counts = np.array(
                    [np.sum(dom_all[self.train_indices] == d) for d in range(3)],
                    dtype=np.float64,
                )
                counts = np.where(counts > 0, counts, 0.0)
                if counts.sum() > 0:
                    domain_probs = counts / counts.sum()
            episodes = sample_task_episodes(
                dataset=self.dataset,
                num_tasks=cfg.meta_batch_size,
                support_per_class=cfg.support_per_class,
                query_per_class=cfg.query_per_class,
                num_classes=cfg.num_classes,
                seed=cfg.seed * 100000 + it,
                allowed_indices=self.train_indices,
                domain_probs=domain_probs,
                query_sampling=getattr(cfg, "query_sampling", "balanced"),
                query_prior_exponent=getattr(cfg, "query_prior_exponent", 1.0),
            )

            adapted_thetas = []
            support_losses = []
            query_losses = []
            for ep in episodes:
                info = self.adapt_task(ep.support_idx, ep.query_idx)
                adapted_thetas.append(info["theta"])
                support_losses.append(info["support_loss"])
                if np.isfinite(info["query_loss"]):
                    query_losses.append(info["query_loss"])

            # ---- full-network SVI / ELBO step on concatenated query sets ----
            q_idx = torch.cat([ep.query_idx for ep in episodes], dim=0)
            x_q, mask_q, y_q = batch_from_indices(self.dataset, q_idx, self.device)
            logits, sigma, _ = model.forward_mc(
                x_q,
                mask_q,
                num_samples=cfg.train_mc_samples,
                training=True,
                return_attn=False,
            )
            logits_flat = logits.reshape(-1, cfg.num_classes)
            y_flat = y_q.repeat(cfg.train_mc_samples)
            ls = float(getattr(cfg, "label_smoothing", 0.0))
            nll = F.cross_entropy(
                logits_flat, y_flat, weight=self.class_weights, label_smoothing=ls
            )
            ord_w = float(getattr(cfg, "ordinal_penalty_weight", 0.0))
            if ord_w > 0.0:
                nll = nll + ord_w * self._ordinal_penalty(logits_flat, y_flat)
            dist_w = float(getattr(cfg, "distill_weight", 0.0))
            if dist_w > 0.0 and self.teacher_probs is not None:
                T = float(getattr(cfg, "distill_temperature", 2.0))
                t_idx = q_idx.detach().cpu().numpy()
                teacher_q = self.teacher_probs[torch.tensor(t_idx, dtype=torch.long, device=self.device)]
                kd = F.kl_div(
                    F.log_softmax(logits_flat / T, dim=-1),
                    teacher_q.repeat(cfg.train_mc_samples, 1),
                    reduction="batchmean",
                ) * (T * T)
                nll = nll + dist_w * kd
            global_nll = None
            if getattr(cfg, "use_global_elbo", False):
                rng = np.random.default_rng(cfg.seed * 100003 + it + 17)
                if getattr(cfg, "global_domain_balance", False):
                    dom_all = self.dataset.domains.detach().cpu().numpy()
                    tr_idx = np.asarray(self.train_indices)
                    per_dom = max(1, int(cfg.global_batch_size) // 3)
                    parts = []
                    for d in range(3):
                        pool = tr_idx[dom_all[tr_idx] == d]
                        if len(pool) == 0:
                            continue
                        parts.append(
                            rng.choice(pool, size=per_dom, replace=len(pool) < per_dom)
                        )
                    g_idx = np.concatenate(parts)
                else:
                    tr_idx = np.asarray(self.train_indices)
                    g_idx = rng.choice(
                        tr_idx, size=int(cfg.global_batch_size),
                        replace=len(tr_idx) < int(cfg.global_batch_size),
                    )
                g_idx_t = torch.tensor(g_idx, dtype=torch.long)
                x_g, mask_g, y_g = batch_from_indices(self.dataset, g_idx_t, self.device)
                logits_g, _, _ = model.forward_mc(
                    x_g, mask_g, num_samples=cfg.train_mc_samples,
                    training=True, return_attn=False,
                )
                logits_g_flat = logits_g.reshape(-1, cfg.num_classes)
                y_g_flat = y_g.repeat(cfg.train_mc_samples)
                global_nll = F.cross_entropy(
                    logits_g_flat, y_g_flat, weight=self.class_weights, label_smoothing=ls
                )
                if ord_w > 0.0:
                    global_nll = global_nll + ord_w * self._ordinal_penalty(logits_g_flat, y_g_flat)
                if dist_w > 0.0 and self.teacher_probs is not None:
                    T = float(getattr(cfg, "distill_temperature", 2.0))
                    teacher_g = self.teacher_probs[
                        torch.tensor(g_idx, dtype=torch.long, device=self.device)
                    ]
                    kd_g = F.kl_div(
                        F.log_softmax(logits_g_flat / T, dim=-1),
                        teacher_g.repeat(cfg.train_mc_samples, 1),
                        reduction="batchmean",
                    ) * (T * T)
                    global_nll = global_nll + dist_w * kd_g
            kl = model.kl_sum()
            kl_coef = self.kl_weight / cfg.kl_sum_normalizer
            loss = nll + kl_coef * kl
            if global_nll is not None:
                loss = loss + float(getattr(cfg, "global_batch_weight", 1.0)) * global_nll

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([model.mu, model.log_sigma], 5.0)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            # ---- first-order Reptile-style update of the posterior mean ----
            with torch.no_grad():
                mean_adapt = torch.stack(adapted_thetas, dim=0).mean(dim=0)
                model.mu.add_(cfg.reptile_lr * (mean_adapt - model.mu))

            # ---- periodic data-dependent prior update ----
            if cfg.use_data_dependent_prior and it % cfg.prior_update_every == 0:
                model.update_data_dependent_prior(
                    cfg.prior_reg,
                    scale_mode=getattr(cfg, "prior_scale_mode", "additive"),
                )

            record = {
                "iteration": int(it),
                "support_loss": float(np.mean(support_losses)),
                "query_loss": float(np.mean(query_losses)) if query_losses else float("nan"),
                "nll": float(nll.item()),
                "kl": float(kl.item()),
                "kl_coef": float(kl_coef),
                "loss": float(loss.item()),
                "sigma_mean": float(model.sigma().mean().item()),
            }
            history.append(record)
            state = TrainState(
                iteration=it,
                avg_support_loss=record["support_loss"],
                avg_query_loss=record["query_loss"],
                avg_nll=record["nll"],
                kl=record["kl"],
                loss=record["loss"],
                history=history,
            )
            if it % cfg.log_every == 0 or it == 1:
                print(
                    f"[iter {it:04d}] loss={record['loss']:.4f} nll={record['nll']:.4f} "
                    f"kl={record['kl']:.2f} sigma={record['sigma_mean']:.4f} "
                    f"spt={record['support_loss']:.4f} qry={record['query_loss']:.4f}"
                )
            if eval_callback is not None and eval_every > 0 and it % eval_every == 0:
                eval_callback(it, self)
        state.history = history
        return state


@torch.no_grad()
def predict_indices(
    model: MLMUQModel,
    dataset: MetaDataset,
    indices: np.ndarray | torch.Tensor,
    device: torch.device | str,
    num_samples: int = 30,
    batch_size: int = 256,
    return_attention: bool = True,
    mask_override: torch.Tensor | None = None,
    prior_adjust: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run the MC posterior predictive for the given row indices.

    ``mask_override`` (if given) replaces the dataset modality mask for the
    selected rows (used by controlled missing-modality experiments).
    """
    model.eval()
    device = torch.device(device)
    if isinstance(indices, torch.Tensor):
        idx_all = indices.detach().cpu().numpy()
    else:
        idx_all = np.asarray(indices)

    chunks = []
    for start in range(0, len(idx_all), batch_size):
        idx = torch.tensor(idx_all[start : start + batch_size], dtype=torch.long)
        x, mask, _ = batch_from_indices(dataset, idx, device)
        if mask_override is not None:
            mask = mask_override[idx].to(device)
        prior_t = None
        if prior_adjust is not None:
            prior_np = prior_adjust[idx_all[start : start + batch_size]]
            prior_t = torch.tensor(prior_np, dtype=torch.float32, device=device)
        out = model.predict_details(
            x, mask, num_samples=num_samples, return_attn=return_attention,
            prior_adjust=prior_t,
        )
        chunk = {
            "probs": out["mean_probs"].cpu().numpy(),
            "preds": out["preds"].cpu().numpy(),
            "epistemic": out["epistemic"].cpu().numpy(),
            "aleatoric": out["aleatoric"].cpu().numpy(),
            "total_uncertainty": out["total_uncertainty"].cpu().numpy(),
            "sigma_modality": out["sigma_modality"].cpu().numpy(),
        }
        if "attention" in out:
            chunk["attention"] = out["attention"].cpu().numpy()  # [B, 3, 3]
        chunks.append(chunk)

    result: dict[str, np.ndarray] = {}
    keys = chunks[0].keys()
    for k in keys:
        result[k] = np.concatenate([c[k] for c in chunks], axis=0)
    return result


def evaluate_indices(
    model: MLMUQModel,
    dataset: MetaDataset,
    indices: np.ndarray | torch.Tensor,
    device: torch.device | str,
    num_samples: int = 30,
    batch_size: int = 256,
    mask_override: torch.Tensor | None = None,
    prior_adjust: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        pred = predict_indices(
            model, dataset, indices, device, num_samples=num_samples, batch_size=batch_size,
            mask_override=mask_override, prior_adjust=prior_adjust,
        )
    if isinstance(indices, torch.Tensor):
        idx_np = indices.detach().cpu().numpy()
    else:
        idx_np = np.asarray(indices)
    y = dataset.labels.detach().cpu().numpy()[idx_np]
    metrics = compute_metrics(y, pred["probs"])
    metrics.update(
        {
            "epistemic_mean": float(pred["epistemic"].mean()),
            "aleatoric_mean": float(pred["aleatoric"].mean()),
            "total_uncertainty_mean": float(pred["total_uncertainty"].mean()),
            "sigma_academic_mean": float(pred["sigma_modality"][:, 0].mean()),
            "sigma_skills_mean": float(pred["sigma_modality"][:, 1].mean()),
            "sigma_experience_mean": float(pred["sigma_modality"][:, 2].mean()),
        }
    )
    return metrics
