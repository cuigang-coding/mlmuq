from __future__ import annotations

"""Full-network mean-field Bayesian MLMUQ (B-lite implementation).

Key properties (aligned with the revised manuscript description):
  * The variational posterior q_phi(theta) is a diagonal Gaussian over ALL
    parameters (three modality encoders, uncertainty-weighted cross-modality
    attention, and the classification head).
  * Modality uncertainty sigma_i is estimated from Monte-Carlo posterior
    samples of the modality representation:
        sigma_i^2 = (1 / (S d)) sum_s || h_i^(s) - mean_s h_i^(s) ||_2^2,
        sigma_i   = sqrt(sigma_i^2) + 1e-6,
    and enters the attention logits by dividing by sigma_i * sigma_j.
  * The data-dependent prior p_meta is defined over all network parameters as a
    diagonal Gaussian initialised to N(0, I) and updated every prior_update_every
    outer iterations by quantile matching.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call


@dataclass
class ModalitySpec:
    continuous_dim: int
    categorical_cardinalities: list[int]


class ModalityEncoder(nn.Module):
    def __init__(
        self,
        spec: ModalitySpec,
        embedding_dim: int,
        hidden_dims: tuple[int, int, int],
        out_dim: int,
        dropout: float,
        norm_type: str = "batch",
    ) -> None:
        super().__init__()
        self.spec = spec
        self.embeddings = nn.ModuleList(
            [nn.Embedding(card, embedding_dim) for card in spec.categorical_cardinalities]
        )
        in_dim = spec.continuous_dim + len(spec.categorical_cardinalities) * embedding_dim
        d1, d2, d3 = hidden_dims
        def make_norm(dim: int):
            if norm_type == "layer":
                return nn.LayerNorm(dim)
            if norm_type == "none":
                return nn.Identity()
            return nn.BatchNorm1d(dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d1),
            make_norm(d1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d1, d2),
            make_norm(d2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d2, d3),
            make_norm(d3),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.project = nn.Linear(d3, out_dim)

    def forward(self, continuous: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        parts = [continuous]
        for i, emb in enumerate(self.embeddings):
            parts.append(emb(categorical[:, i]))
        x = torch.cat(parts, dim=-1)
        return self.project(self.mlp(x))


class UncertaintyWeightedCrossAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.g_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, M, D] -> [B, M, H, dh] -> [B, H, M, dh]
        b, m, _ = x.shape
        return x.view(b, m, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def forward(
        self,
        h: torch.Tensor,
        sigma: torch.Tensor,
        mask: torch.Tensor,
        use_uncertainty: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        h: [B, M, D] modality representations
        sigma: [B, M] MC-estimated modality uncertainties (> 0)
        mask: [B, M] availability mask (1 = modality present)
        Returns fused representation [B, D] and attention weights [B, H, M, M].
        """
        b, m, _ = h.shape
        q = self._shape(self.q_proj(h))
        k = self._shape(self.k_proj(h))
        v = self._shape(self.v_proj(h))
        g = torch.sigmoid(self._shape(self.g_proj(h)))

        scores = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(self.head_dim)
        if use_uncertainty:
            # Eq. (6): divide by sigma_i * sigma_j (same convention as original code).
            sigma_pair = sigma.unsqueeze(-1) * sigma.unsqueeze(-2)  # [B, M, M]
            scores = scores / (sigma_pair.unsqueeze(1) + 1e-12)

        valid = mask > 0.5  # [B, M]
        valid_pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)  # [B, M, M]
        scores = scores.masked_fill(~valid_pair.unsqueeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1) * valid_pair.unsqueeze(1).float()

        ctx = torch.einsum("bhij,bhjd->bhid", attn, v) * g  # [B, H, M, dh]
        ctx = ctx.permute(0, 2, 1, 3).reshape(b, m, self.hidden_dim)

        valid_f = valid.unsqueeze(-1).float()
        denom = valid_f.sum(dim=1).clamp_min(1.0)
        fused = (ctx * valid_f).sum(dim=1) / denom
        z = self.out(fused)
        return z, attn


class MLMUQBase(nn.Module):
    """Deterministic architecture shared by the Bayesian wrapper and baselines."""

    def __init__(
        self,
        modality_specs: dict[str, ModalitySpec],
        embedding_dim: int,
        hidden_dims: tuple[int, int, int],
        hidden_dim: int,
        dropout: float,
        num_heads: int,
        num_classes: int,
        norm_type: str = "batch",
        attention_sigma_norm: str = "none",
        fusion_mode: str = "attn",
    ) -> None:
        super().__init__()
        self.attention_sigma_norm = attention_sigma_norm
        self.fusion_mode = fusion_mode
        self.modality_order = ["academic", "skills", "experience"]
        self.encoders = nn.ModuleDict(
            {
                m: ModalityEncoder(
                    spec=modality_specs[m],
                    embedding_dim=embedding_dim,
                    hidden_dims=hidden_dims,
                    out_dim=hidden_dim,
                    dropout=dropout,
                    norm_type=norm_type,
                )
                for m in self.modality_order
            }
        )
        self.fusion = UncertaintyWeightedCrossAttention(hidden_dim=hidden_dim, num_heads=num_heads)
        if fusion_mode == "attn_concat":
            self.concat_proj = nn.Linear(3 * hidden_dim, hidden_dim)
            self.classifier = nn.Sequential(
                nn.LayerNorm(2 * hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(2 * hidden_dim, num_classes),
            )
        else:
            self.classifier = nn.Linear(hidden_dim, num_classes)

    def encode(self, x: dict[str, dict[str, torch.Tensor]]) -> torch.Tensor:
        reps = [
            self.encoders[m](x[m]["continuous"], x[m]["categorical"])
            for m in self.modality_order
        ]
        return torch.stack(reps, dim=1)  # [B, 3, D]

    def classify(
        self,
        h: torch.Tensor,
        mask: torch.Tensor,
        sigma: torch.Tensor | None = None,
        use_uncertainty: bool = True,
        use_attention: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if use_attention:
            if sigma is None:
                sigma = torch.ones_like(mask) * 1e-6
            if self.attention_sigma_norm != "none":
                valid_f = (mask > 0.5).float()
                denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
                if self.attention_sigma_norm == "geomean":
                    log_s = torch.log(sigma.clamp_min(1e-8))
                    ref = torch.exp((log_s * valid_f).sum(dim=1, keepdim=True) / denom)
                else:
                    ref = (sigma * valid_f).sum(dim=1, keepdim=True) / denom
                sigma = sigma / ref.clamp_min(1e-8)
            z, attn = self.fusion(h, sigma, mask, use_uncertainty=use_uncertainty)
        else:
            valid = (mask > 0.5).unsqueeze(-1).float()
            z = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
            attn = None
        if self.fusion_mode == "attn_concat":
            valid_f = (mask > 0.5).unsqueeze(-1).float()
            concat = (h * valid_f).reshape(h.shape[0], -1)
            c = self.concat_proj(concat)
            z = torch.cat([z, c], dim=-1)
        logits = self.classifier(z)
        return logits, attn

    def forward(
        self,
        stage: str,
        x: dict[str, dict[str, torch.Tensor]] | None = None,
        mask: torch.Tensor | None = None,
        h: torch.Tensor | None = None,
        sigma: torch.Tensor | None = None,
        use_uncertainty: bool = True,
        use_attention: bool = True,
    ):
        if stage == "encode":
            return self.encode(x)
        if stage == "classify":
            return self.classify(
                h, mask, sigma=sigma, use_uncertainty=use_uncertainty, use_attention=use_attention
            )
        raise ValueError(f"Unknown stage: {stage}")


class MLMUQModel(nn.Module):
    """Full-network mean-field variational MLMUQ."""

    QUANTILE_Z = 0.9944578832097531  # Phi^{-1}(0.84)

    def __init__(
        self,
        base: MLMUQBase,
        num_classes: int = 5,
        init_sigma: float = 0.05,
        use_uncertainty_weighting: bool = True,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        self.num_classes = num_classes
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.use_attention = use_attention

        self.param_specs: list[tuple[str, tuple[int, ...], int]] = []
        flat_parts = []
        for name, p in base.named_parameters():
            shape = tuple(p.shape)
            numel = p.numel()
            self.param_specs.append((name, shape, numel))
            flat_parts.append(p.detach().reshape(-1).clone())
        flat = torch.cat(flat_parts) if flat_parts else torch.empty(0)
        self.num_params = int(flat.numel())

        self.mu = nn.Parameter(flat.clone())
        self.log_sigma = nn.Parameter(torch.full_like(flat, math.log(init_sigma)))

        # Data-dependent prior over the full network: initialised N(0, I).
        self.register_buffer("prior_mu", torch.zeros_like(flat))
        self.register_buffer("prior_sigma", torch.ones_like(flat))

    # ------------------------------------------------------------------ utils
    def sigma(self) -> torch.Tensor:
        return torch.exp(self.log_sigma.clamp(min=-10.0, max=2.0))

    def unpack(self, theta: torch.Tensor) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        offset = 0
        for name, shape, numel in self.param_specs:
            out[name] = theta[offset : offset + numel].view(shape)
            offset += numel
        return out

    def sample_thetas(self, num_samples: int) -> torch.Tensor:
        sigma = self.sigma()
        eps = torch.randn(num_samples, self.num_params, device=self.mu.device, dtype=self.mu.dtype)
        return self.mu.unsqueeze(0) + sigma.unsqueeze(0) * eps

    def kl_sum(self) -> torch.Tensor:
        sigma = self.sigma()
        prior_sigma = self.prior_sigma.clamp_min(1e-8)
        kl = (
            torch.log(prior_sigma / sigma)
            + (sigma.pow(2) + (self.mu - self.prior_mu).pow(2)) / (2.0 * prior_sigma.pow(2))
            - 0.5
        )
        return kl.sum()

    @torch.no_grad()
    def update_data_dependent_prior(
        self, prior_reg: float = 0.01, scale_mode: str = "additive"
    ) -> None:
        """Quantile-based moment matching for the full-network prior.

        For q_p = N(mu_p, sigma_p^2):
          median = mu_p
          IQR/2  = Phi^{-1}(0.84) * sigma_p
          location <- (1 - lambda) * median

        scale_mode == "additive" (plan formula):
          scale <- (1 - lambda) * IQR/2 + lambda, floored at 1e-3.
        scale_mode == "shrink_floor" (drift-free variant):
          scale <- max((1 - lambda) * IQR/2, 1e-3).

        Note: the additive form keeps prior scale slightly above the posterior
        scale when sigma is small, so repeated KL updates gradually inflate
        posterior sigma over long training; the shrink_floor variant removes
        that drift by only shrinking the quantile-based scale toward zero.
        """
        sigma = self.sigma().detach()
        median = self.mu.detach()
        iqr_half = self.QUANTILE_Z * sigma
        new_loc = (1.0 - prior_reg) * median
        if scale_mode == "shrink_floor":
            new_scale = ((1.0 - prior_reg) * iqr_half).clamp_min(1e-3)
        else:
            new_scale = ((1.0 - prior_reg) * iqr_half + prior_reg).clamp_min(1e-3)
        self.prior_mu.copy_(new_loc)
        self.prior_sigma.copy_(new_scale)

    # ---------------------------------------------------------------- forwards
    def _call_base(self, theta: torch.Tensor, kwargs: dict):
        return functional_call(self.base, self.unpack(theta), (), kwargs)

    def encode_deterministic(
        self, theta: torch.Tensor, x: dict[str, dict[str, torch.Tensor]], training: bool
    ) -> torch.Tensor:
        self.base.train(training)
        return self._call_base(theta, {"stage": "encode", "x": x})

    def forward_deterministic(
        self,
        theta: torch.Tensor,
        x: dict[str, dict[str, torch.Tensor]],
        mask: torch.Tensor,
        training: bool = True,
        sigma: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Single deterministic pass (used for inner-loop adaptation)."""
        h = self.encode_deterministic(theta, x, training=training)
        if sigma is None:
            sigma = torch.ones_like(mask)
        self.base.train(training)
        logits, attn = self._call_base(
            theta,
            {
                "stage": "classify",
                "h": h,
                "mask": mask,
                "sigma": sigma,
                "use_uncertainty": self.use_uncertainty_weighting,
                "use_attention": self.use_attention,
            },
        )
        return logits, attn

    def forward_mc(
        self,
        x: dict[str, dict[str, torch.Tensor]],
        mask: torch.Tensor,
        num_samples: int,
        training: bool = False,
        use_uncertainty_weighting: bool | None = None,
        use_attention: bool | None = None,
        return_attn: bool = False,
    ):
        """Monte-Carlo posterior forward.

        Returns logits [S,B,C], sigma [B,3], attention mean [B,H,3,3] or None.
        """
        use_unc = (
            self.use_uncertainty_weighting
            if use_uncertainty_weighting is None
            else use_uncertainty_weighting
        )
        use_att = self.use_attention if use_attention is None else use_attention
        thetas = self.sample_thetas(num_samples)

        self.base.train(training)
        hs = []
        for s in range(num_samples):
            hs.append(self._call_base(thetas[s], {"stage": "encode", "x": x}))
        hs_stack = torch.stack(hs, dim=0)  # [S, B, 3, D]
        h_mean = hs_stack.mean(dim=0)
        d = hs_stack.shape[-1]
        sigma2 = (hs_stack - h_mean.unsqueeze(0)).pow(2).sum(dim=-1).mean(dim=0) / float(d)
        sigma = torch.sqrt(sigma2.clamp_min(0.0)) + 1e-6  # [B, 3]
        sigma_for_attn = sigma.detach()

        logits_list = []
        attn_list = []
        self.base.train(training)
        for s in range(num_samples):
            logits_s, attn_s = self._call_base(
                thetas[s],
                {
                    "stage": "classify",
                    "h": hs_stack[s],
                    "mask": mask,
                    "sigma": sigma_for_attn,
                    "use_uncertainty": use_unc,
                    "use_attention": use_att,
                },
            )
            logits_list.append(logits_s)
            if return_attn and attn_s is not None:
                attn_list.append(attn_s)

        logits = torch.stack(logits_list, dim=0)  # [S, B, C]
        attn_mean = None
        if return_attn and attn_list:
            attn_mean = torch.stack(attn_list, dim=0).mean(dim=0)
        return logits, sigma, attn_mean

    # ------------------------------------------------------------- inference
    @torch.no_grad()
    def predict_details(
        self,
        x: dict[str, dict[str, torch.Tensor]],
        mask: torch.Tensor,
        num_samples: int = 30,
        return_attn: bool = True,
        prior_adjust: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits, sigma, attn = self.forward_mc(
            x,
            mask,
            num_samples=num_samples,
            training=False,
            return_attn=return_attn,
        )
        probs = torch.softmax(logits, dim=-1)  # [S, B, C]
        if prior_adjust is not None:
            # prior_adjust: [B, C] natural class prior for each sample's dataset
            probs = probs * prior_adjust.unsqueeze(0)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mean_probs = probs.mean(dim=0)
        eps = 1e-12
        log_probs = torch.log(probs.clamp_min(eps))
        ent_per_sample = -(probs * log_probs).sum(dim=-1)  # [S, B]
        aleatoric = ent_per_sample.mean(dim=0)
        predictive_entropy = -(mean_probs * torch.log(mean_probs.clamp_min(eps))).sum(dim=-1)
        epistemic = (predictive_entropy - aleatoric).clamp_min(0.0)
        preds = mean_probs.argmax(dim=-1)
        out = {
            "mean_probs": mean_probs,
            "probs_samples": probs,
            "preds": preds,
            "epistemic": epistemic,
            "aleatoric": aleatoric,
            "total_uncertainty": predictive_entropy,
            "sigma_modality": sigma,  # [B, 3] MC representation dispersion
            "sigma_modality_mean": sigma.mean(dim=0),  # [3]
        }
        if attn is not None:
            # Attn [B, H, M_query, M_key] -> average over heads: [B, 3, 3]
            out["attention"] = attn.mean(dim=1)
            out["attention_mean"] = out["attention"].mean(dim=0)
        return out

    @torch.no_grad()
    def deterministic_predict(
        self,
        x: dict[str, dict[str, torch.Tensor]],
        mask: torch.Tensor,
        theta: torch.Tensor | None = None,
        training: bool = False,
    ) -> dict[str, torch.Tensor]:
        if theta is None:
            theta = self.mu.detach()
        logits, attn = self.forward_deterministic(theta, x, mask, training=training)
        probs = torch.softmax(logits, dim=-1)
        return {"probs": probs, "preds": probs.argmax(dim=-1), "logits": logits, "attention": attn}
