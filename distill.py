"""Out-of-fold tree-teacher probabilities for training-time distillation."""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from .data import MetaDataset, tabular_features


def _xgb(seed: int) -> XGBClassifier:
    return XGBClassifier(
        objective="multi:softprob", num_class=5, n_estimators=300, max_depth=5,
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        tree_method="hist", eval_metric="mlogloss", random_state=seed, n_jobs=4,
    )


def make_oof_teacher(
    dataset: MetaDataset, indices: np.ndarray, seed: int, n_splits: int = 5
) -> np.ndarray:
    """Fit K-fold XGBoost on ``indices`` and return out-of-fold probabilities [N, C]."""
    indices = np.asarray(indices)
    X = tabular_features(dataset, indices)
    y = dataset.labels.numpy()[indices]
    dom = dataset.domains.numpy()[indices]
    strat = dom * 5 + y
    uniq, counts = np.unique(strat, return_counts=True)
    if counts.min() < n_splits:
        from sklearn.model_selection import KFold
        splits = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X)
    else:
        splits = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, strat)
    out = np.zeros((dataset.num_samples, 5), dtype=np.float32)
    for tr, va in splits:
        clf = _xgb(seed)
        clf.fit(X[tr], y[tr])
        out[indices[va]] = clf.predict_proba(X[va]).astype(np.float32)
    return out
