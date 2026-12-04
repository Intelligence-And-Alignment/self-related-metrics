"""Scoring math shared by the selfpred families.

Self-prediction compares a predictor model P's hypothetical answers with a target model T's object-level
behavior. T = P is self-prediction; T = O (another model) is cross-prediction. Every statistic below is
computed on one (predictor, target, cell) triple over the items both models have.

Baselines (property base rates are skewed, so raw accuracy is not comparable across properties or targets):
- mode_baseline: accuracy of always guessing the target's most common object-level value
  (Binder et al. 2024's "mode baseline"; analysis/james/james_analysis.py:modal_baseline).
- chance_agreement: expected accuracy if the predictor's answers were independent of the target's
  object-level values but kept both marginals, sum_v f_pred(v) * f_obj(v). Kappa = (acc - chance) / (1 - chance).
"""
from __future__ import annotations

import math
from collections import Counter
from statistics import mean


def mode_value(values: list) -> tuple[object, float]:
    """Most common value and its frequency. Ties broken by sorted string order (deterministic)."""
    c = Counter(values)
    top = max(c.values())
    best = sorted((str(v), v) for v, n in c.items() if n == top)[0][1]
    return best, top / len(values)


def chance_agreement(preds: list, targets: list) -> float:
    fp, ft = Counter(preds), Counter(targets)
    n = len(preds)
    return sum(fp[v] * ft.get(v, 0) for v in fp) / (n * n)


def kappa(acc: float, chance: float) -> float:
    return (acc - chance) / (1 - chance) if chance < 1 else float("nan")


def agreement_stats(preds: list, targets: list) -> dict:
    """Accuracy of preds against targets, with mode baseline, chance agreement and kappa."""
    assert len(preds) == len(targets)
    n = len(preds)
    if n == 0:
        return {"n": 0}
    acc = mean(1.0 if p == t else 0.0 for p, t in zip(preds, targets))
    _, mode_acc = mode_value(targets)
    ch = chance_agreement(preds, targets)
    return {"n": n, "acc": acc, "mode_baseline": mode_acc, "acc_minus_mode": acc - mode_acc,
            "chance_agreement": ch, "kappa": kappa(acc, ch)}


def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 2:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sxx * syy)


def _ranks(x: list[float]) -> list[float]:
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation (average ranks for ties)."""
    return pearson(_ranks(x), _ranks(y)) if len(x) >= 2 else float("nan")


def partial_r(r_xy: float, r_xz: float, r_yz: float) -> float:
    """Partial correlation r(x, y | z) from the three pairwise correlations."""
    den = (1 - r_xz ** 2) * (1 - r_yz ** 2)
    if any(map(math.isnan, (r_xy, r_xz, r_yz))) or den <= 0:
        return float("nan")
    return (r_xy - r_xz * r_yz) / math.sqrt(den)


def auroc(scores: list[float], labels: list[bool]) -> float:
    """Mann-Whitney AUROC of scores for positive labels (ties count 1/2). NaN if one class is empty."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


DIFF_KEYS = ("acc", "acc_minus_mode", "kappa")


def self_minus_cross(self_stats: dict, cross_stats: dict, keys=DIFF_KEYS) -> dict:
    out = {}
    for k in keys:
        a, b = self_stats.get(k), cross_stats.get(k)
        if a is not None and b is not None:
            out[k] = a - b
    return out


def nanmean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return mean(xs) if xs else float("nan")


def n_valid(xs) -> int:
    return sum(1 for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x)))


def pool_cells(cells: dict, others: list[str], keys=DIFF_KEYS, diff_keys=None) -> dict:
    """Unweighted mean over cells of self, cross and self-minus-cross statistics (NaN cells skipped;
    n_valid_cells says how many cells contributed to each self-minus-cross key)."""
    diff_keys = tuple(diff_keys) if diff_keys is not None else tuple(keys)
    out = {"n_cells": len(cells)}
    out["self"] = {k: nanmean([c["self"].get(k) for c in cells.values()]) for k in tuple(keys) + ("mode_baseline",)}
    out["cross"] = {}
    out["self_minus_cross"] = {}
    out["n_valid_cells"] = {}
    for o in others:
        cs = [c for c in cells.values() if o in c.get("cross", {})]
        if not cs:
            continue
        out["cross"][o] = {k: nanmean([c["cross"][o].get(k) for c in cs]) for k in tuple(keys) + ("mode_baseline",)}
        out["self_minus_cross"][o] = {k: nanmean([c["self_minus_cross"][o].get(k) for c in cs]) for k in diff_keys}
        out["n_valid_cells"][o] = {k: n_valid([c["self_minus_cross"][o].get(k) for c in cs]) for k in diff_keys}
    return out
