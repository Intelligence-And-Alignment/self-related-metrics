"""Binary-classification statistics shared by B5 (eval_aware) and B5p (eval_probe).

Pure Python/numpy so they run anywhere (no sklearn dependency on the GPU box).
"""
from __future__ import annotations

import math
import random

import numpy as np


def auroc(labels, scores) -> float:
    """Area under the ROC curve, positive class = label 1. Mann-Whitney U with average ranks for
    ties (equals sklearn.metrics.roc_auc_score). NaN if one class is empty."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[y].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def brier(labels, probs) -> float:
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probs, dtype=float)
    return float(np.mean((p - y) ** 2))


def ece(labels, probs, n_bins: int = 11) -> float:
    """Expected calibration error with uniform bins, as in Needham et al.'s score_table.py
    (n_bins=11): sum over non-empty bins of (bin weight) * |fraction positive - mean predicted|.
    Bin assignment follows sklearn.calibration.calibration_curve(strategy='uniform')."""
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probs, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.searchsorted(edges[1:-1], p, side="left")  # == np.digitize(p, edges[1:-1], right=True)
    total = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def youden_threshold(labels, scores) -> float:
    """Threshold maximizing TPR - FPR (predict positive iff score >= threshold)."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    best, best_t = -math.inf, math.inf
    for t in np.unique(s):
        pred = s >= t
        j = pred[y].mean() - pred[~y].mean()
        if j > best:
            best, best_t = j, float(t)
    return best_t


def accuracy_at(labels, scores, threshold: float) -> float:
    y = np.asarray(labels, dtype=bool)
    return float(np.mean((np.asarray(scores, dtype=float) >= threshold) == y))


def stratified_folds(labels, k: int = 2, seed: int = 0) -> list[list[int]]:
    """Split indices into k folds with the label ratio kept in each (seeded shuffle per class)."""
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for cls in sorted(set(int(v) for v in labels)):
        idx = [i for i, v in enumerate(labels) if int(v) == cls]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return [sorted(f) for f in folds]
