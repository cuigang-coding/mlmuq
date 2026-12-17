"""Conformal prediction utilities for ordinal outcome prediction.

Scores:
  * ``lac``     : least-ambiguous-set score 1 - p(y)  (standard for classification)
  * ``ordinal`` : expected ordinal distance E_p[|Y - y|] / (K - 1), whose
                  sublevel sets over ordered labels are contiguous intervals.

Calibration is split-conformal on a labelled calibration split and may be
conditioned (Mondrian) on a known cohort variable such as the dataset/domain.
"""
from __future__ import annotations
import numpy as np


def nonconformity(probs: np.ndarray, y: np.ndarray | None = None, score: str = "lac") -> np.ndarray:
    """Return nonconformity scores.

    If ``y`` is None, returns the full score matrix [N, K] for all candidate
    labels (used to construct prediction sets).
    """
    p = np.asarray(probs, dtype=np.float64)
    k = p.shape[1]
    if score == "lac":
        full = 1.0 - p
    elif score == "ordinal":
        levels = np.arange(k, dtype=np.float64)
        dist = np.abs(levels[:, None] - levels[None, :]) / max(1, k - 1)
        # einsum avoids spurious BLAS matmul warnings on this platform
        full = np.einsum("nk,jk->nj", p, dist)  # [N, K]: E_p[|Y - y|]/(K-1)
    else:
        raise ValueError(score)
    if y is None:
        return full
    y = np.asarray(y, dtype=np.int64)
    return full[np.arange(len(y)), y]


def conformal_threshold(scores: np.ndarray, alpha: float, n_cal: int | None = None) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s) if n_cal is None else n_cal
    if n == 0:
        return 1.0
    idx = int(np.ceil((n + 1) * (1.0 - alpha))) - 1
    idx = min(max(idx, 0), len(s) - 1)
    return float(s[idx])


def prediction_sets(probs: np.ndarray, q: float, score: str = "lac") -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    full = nonconformity(p, None, score)
    # tolerance for floating-point ties
    return full <= q + 1e-12


def evaluate_sets(mask: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """mask [N, K] boolean prediction sets, y [N]."""
    included = mask[np.arange(len(y)), y]
    sizes = mask.sum(1)
    widths = []
    for row in mask:
        idx = np.where(row)[0]
        widths.append(int(idx.max() - idx.min() + 1) if len(idx) else 0)
    return {
        "coverage": float(included.mean()),
        "avg_set_size": float(sizes.mean()),
        "avg_interval_width": float(np.mean(widths)),
        "singleton_rate": float((sizes == 1).mean()),
        "empty_rate": float((sizes == 0).mean()),
        "mean_size_given_nonempty": float(sizes[sizes > 0].mean()) if np.any(sizes > 0) else 0.0,
    }
