from __future__ import annotations

"""Evaluation metrics and paired statistical tests for MLMUQ experiments.

Metric definitions
------------------
Accuracy      : fraction of correctly classified outcomes.
Macro F1      : unweighted mean of per-class F1 over the five outcome levels.
NLL           : mean negative log-likelihood of the true class.
Brier         : multi-class Brier score, mean over samples of
                sum_c (p_c - 1[y = c])^2 (lower is better).
ECE           : top-label expected calibration error, 15 equal-width
                confidence bins: sum_b (n_b/N) |acc_b - conf_b|.
UCE           : entropy-based uncertainty calibration error: 15 equal-width
                bins of normalised predictive entropy H(p)/log(K); compares
                the mean normalised entropy with the empirical error rate in
                each bin, sum_b (n_b/N) |H_b/logK - err_b|.
"""

import numpy as np
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


EPS = 1e-12


def _safe_log(x: np.ndarray) -> np.ndarray:
    return np.log(np.clip(x, EPS, 1.0))


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> float:
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )


def nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    p = probs[np.arange(len(y_true)), y_true]
    return float(-np.mean(_safe_log(p)))


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    n, k = probs.shape
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def _calibration_bins(values: np.ndarray, n_bins: int = 15):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(values, edges[1:-1]), 0, n_bins - 1)
    return idx, n_bins


def ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    bins, nb = _calibration_bins(conf, n_bins)
    total = len(y_true)
    err = 0.0
    for b in range(nb):
        mask = bins == b
        if not np.any(mask):
            continue
        err += (mask.sum() / total) * abs(correct[mask].mean() - conf[mask].mean())
    return float(err)


def uce(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Entropy-based uncertainty calibration error."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    k = probs.shape[1]
    entropy = -np.sum(probs * _safe_log(probs), axis=1) / np.log(k)
    pred = probs.argmax(axis=1)
    err_ind = (pred != y_true).astype(np.float64)
    bins, nb = _calibration_bins(entropy, n_bins)
    total = len(y_true)
    out = 0.0
    for b in range(nb):
        mask = bins == b
        if not np.any(mask):
            continue
        out += (mask.sum() / total) * abs(entropy[mask].mean() - err_ind[mask].mean())
    return float(out)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    preds = probs.argmax(axis=1)
    return {
        "accuracy": accuracy(y_true, preds) * 100.0,
        "macro_f1": macro_f1(y_true, preds, num_classes=probs.shape[1]),
        "nll": nll(y_true, probs),
        "brier": brier_score(y_true, probs),
        "ece": ece(y_true, probs),
        "uce": uce(y_true, probs),
    }


def per_class_report(y_true: np.ndarray, probs: np.ndarray, num_classes: int = 5) -> dict:
    preds = np.asarray(probs).argmax(axis=1)
    p, r, f, s = precision_recall_fscore_support(
        y_true, preds, labels=list(range(num_classes)), zero_division=0
    )
    cm = confusion_matrix(y_true, preds, labels=list(range(num_classes)))
    return {
        "precision": [float(x) for x in p],
        "recall": [float(x) for x in r],
        "f1": [float(x) for x in f],
        "support": [int(x) for x in s],
        "confusion_matrix": cm.tolist(),
    }


def mean_sd_ci(values, confidence: float = 0.95) -> dict[str, float]:
    """Mean, sample SD and t-based confidence interval across repeated runs."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    mean = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
    if n > 1:
        tcrit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
        half = tcrit * sd / np.sqrt(n)
    else:
        half = 0.0
    return {
        "mean": mean,
        "sd": sd,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "n": n,
    }


# ---------------------------------------------------------------------------
# Paired significance tests
# ---------------------------------------------------------------------------
def mcnemar_paired(
    y_true_list: list[np.ndarray],
    pred_a_list: list[np.ndarray],
    pred_b_list: list[np.ndarray],
) -> dict[str, float]:
    """McNemar test for paired accuracy over repeated runs on identical test splits.

    Discordant counts are pooled across seeds; the exact binomial test is used.
    Effect size is the discordant-pair log odds ratio (b/c) and the
    difference in accuracy (A - B) in percentage points.
    """
    b_total = 0
    c_total = 0
    acc_a = []
    acc_b = []
    for y, pa, pb in zip(y_true_list, pred_a_list, pred_b_list):
        ca = pa == y
        cb = pb == y
        b_total += int(np.sum(ca & ~cb))
        c_total += int(np.sum(~ca & cb))
        acc_a.append(float(np.mean(ca)))
        acc_b.append(float(np.mean(cb)))
    n_disc = b_total + c_total
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(b_total, n_disc, 0.5).pvalue)
    # Haldane-Anscombe corrected odds ratio for interpretability.
    odds_ratio = float(((b_total + 0.5) / (c_total + 0.5)))
    return {
        "mcnemar_b": b_total,
        "mcnemar_c": c_total,
        "mcnemar_p": p_val,
        "mcnemar_odds_ratio": odds_ratio,
        "accuracy_diff_pp": float((np.mean(acc_a) - np.mean(acc_b)) * 100.0),
    }


def wilcoxon_paired(values_a, values_b) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test across paired runs + Cohen's d_z."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    diff = a - b
    if np.allclose(diff, 0.0):
        p_val = 1.0
        w_stat = 0.0
    else:
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        p_val = float(res.pvalue)
        w_stat = float(res.statistic)
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    dz = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
    return {
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": p_val,
        "mean_diff": float(np.mean(diff)),
        "cohens_dz": dz,
    }


def holm_correction(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()
