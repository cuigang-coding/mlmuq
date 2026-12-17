from __future__ import annotations

"""Cohort-relative uncertainty-conditioned guidance heuristic.

No reinforcement-learning parameters, reward functions, or policy optimization
are used: the retrospective datasets contain no observed intervention
assignments, costs, or counterfactual outcomes.  Because the absolute scale of
decomposed uncertainty differs across cohorts, the deterministic heuristic
uses quantile thresholds computed from the unlabelled pooled prediction cohort:

    q_low  = tertile 1/3 of total uncertainty (epistemic + aleatoric)
    q_high = tertile 2/3 of total uncertainty
    e_high = tertile 2/3 of epistemic uncertainty

  * total <= q_low                          -> minimal support
  * total >  q_high and epistemic >= e_high -> information-gathering actions
  * total >  q_high and epistemic <  e_high -> expectation-management actions
  * otherwise                               -> moderate / blended support

These suggestions are not validated interventions and make no causal claim
about employment outcomes.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HeuristicConfig:
    total_low_quantile: float = 1.0 / 3.0
    total_high_quantile: float = 2.0 / 3.0
    epistemic_high_quantile: float = 2.0 / 3.0


ACTIONS = {
    "minimal_support": "Minimal support: no additional diagnostic action is prioritised.",
    "information_gathering": (
        "Information-gathering actions: diagnostic skills assessment, portfolio "
        "review, informational interviews."
    ),
    "expectation_management": (
        "Expectation-management actions: counselling on labour-market volatility, "
        "diversified job search, backup career pathways."
    ),
    "moderate_support": (
        "Moderate/blended support: monitor profile and combine light information "
        "gathering with expectation management."
    ),
}


def guidance_action(
    epistemic: np.ndarray,
    aleatoric: np.ndarray,
    cfg: HeuristicConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (action_labels, total_uncertainty, epistemic_uncertainty).

    Thresholds are cohort-relative quantiles computed from the supplied
    (unlabelled) predictions, so every action branch is populated whenever the
    cohort has non-degenerate uncertainty values.
    """
    if cfg is None:
        cfg = HeuristicConfig()
    epi = np.asarray(epistemic, dtype=np.float64)
    ale = np.asarray(aleatoric, dtype=np.float64)
    total = epi + ale
    q_low = float(np.quantile(total, cfg.total_low_quantile))
    q_high = float(np.quantile(total, cfg.total_high_quantile))
    e_high = float(np.quantile(epi, cfg.epistemic_high_quantile))
    labels = np.full(total.shape, "moderate_support", dtype=object)
    labels[total <= q_low] = "minimal_support"
    high_total = total > q_high
    labels[high_total & (epi >= e_high)] = "information_gathering"
    labels[high_total & (epi < e_high)] = "expectation_management"
    return labels, total, epi
