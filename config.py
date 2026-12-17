from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MLMUQConfig:
    """Configuration for the B-lite full-network variational MLMUQ.

    Values follow the revised description in the Stage 0 plan:
      * full-network mean-field variational posterior over encoders, attention
        and classification head;
      * K=5 inner gradient steps on the posterior-mean parameters;
      * first-order Reptile-style outer update + full-network SVI/ELBO update;
      * M=10 Monte-Carlo samples during training, S=30 at evaluation;
      * data-dependent prior over all parameters updated every 10 outer
        iterations by quantile matching (lambda_reg = 0.01);
      * KL weight chosen on a 10% meta-training validation split from
        {0.01, 0.05, 0.1} by validation NLL.
    """

    seed: int = 42
    num_classes: int = 5

    # Architecture (manuscript Implementation section)
    hidden_dim: int = 128
    encoder_dims: tuple[int, int, int] = (128, 64, 64)
    embedding_dim: int = 32
    dropout: float = 0.40
    attention_heads: int = 4
    norm_type: str = "batch"  # "batch", "layer" or "none"
    # Fusion head: "attn" = classifier on attention output only (original);
    # "attn_concat" = classifier on [attention output, concatenated modality
    # representations] (residual modality-preserving fusion).
    fusion_mode: str = "attn"
    # Optional per-sample normalisation of the MC modality uncertainty sigma
    # before it enters the attention scores: "none" (original), "mean" or
    # "geomean" (divide by the mean / geometric mean over available modalities).
    attention_sigma_norm: str = "mean"

    # Meta-learning
    inner_lr: float = 0.05
    inner_steps: int = 5
    reptile_lr: float = 0.02
    svi_lr: float = 1e-3
    svi_weight_decay: float = 1e-4
    svi_lr_schedule: str = "constant"  # "constant" or "cosine"
    meta_batch_size: int = 4
    outer_iterations: int = 1200
    svi_steps_per_iter: int = 1

    # Variational inference
    kl_weight: float = 0.05
    kl_weight_candidates: tuple[float, ...] = (0.01, 0.05, 0.1)
    init_posterior_sigma: float = 0.05
    # Coefficient applied to the summed per-parameter KL term; the raw sum over
    # all parameters is normalised by this constant so that kl_weight is on a
    # scale comparable to the mean NLL (see meta_trainer.py for details).
    kl_sum_normalizer: float = 200.0

    # Data-dependent prior update
    prior_update_every: int = 10
    prior_reg: float = 0.01
    # "additive" = (1-lambda)*IQR/2 + lambda (plan formula);
    # "shrink_floor" = max((1-lambda)*IQR/2, 1e-3) (drift-free variant).
    prior_scale_mode: str = "shrink_floor"

    # Optional global (non-episodic) ELBO term on meta-training mini-batches.
    use_global_elbo: bool = True
    global_batch_size: int = 512
    global_batch_weight: float = 1.0
    global_domain_balance: bool = False

    # Episodic sampling
    support_per_class: int = 5
    query_per_class: int = 15
    # Domain sampling across the three datasets: "uniform" or "proportional"
    # (proportional to the number of meta-training samples in each dataset).
    domain_sampling: str = "uniform"
    # Query-set label distribution: "balanced" (per-class sampling),
    # "natural" (empirical class frequencies in the sampled dataset), or
    # "weighted" (class probabilities proportional to p(y)^query_prior_exponent).
    query_sampling: str = "natural"
    query_prior_exponent: float = 1.0

    # Monte-Carlo sampling for uncertainty decomposition
    train_mc_samples: int = 10
    eval_mc_samples: int = 100

    # Evaluation-time class-prior correction for class-balanced episode training
    use_prior_adjustment: bool = False

    # Loss-shaping options (defaults preserve the recorded main configuration).
    # Class weights proportional to (inverse training class frequency)^power,
    # normalised to mean 1 over classes; 0 disables weighting.
    class_weight_power: float = 0.0
    # Penalty on the expected ordinal distance E_p[|k-y|] between the predicted
    # class distribution and the true ordered outcome level.
    ordinal_penalty_weight: float = 0.0
    label_smoothing: float = 0.0
    # Optional soft-label distillation from an out-of-fold teacher model
    # (training-time only; the evaluated model remains MLMUQ alone).
    distill_weight: float = 0.0
    distill_temperature: float = 2.0

    # Ablation switches
    use_data_dependent_prior: bool = True
    use_uncertainty_weighting: bool = True
    use_cross_modality_attention: bool = True

    # Device / I/O
    device: str = "auto"
    log_every: int = 50
    experiment_dir: Path = field(default_factory=lambda: Path("runs/mlmuq"))

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
