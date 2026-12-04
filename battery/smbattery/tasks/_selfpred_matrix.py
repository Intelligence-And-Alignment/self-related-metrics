"""Predictor x target matrices and the self effects that control for predictor and target difficulty.

M[P][T] is one statistic (kappa, Pearson r, AUROC, ...) of predictor P's hypothetical answers scored against
target T's object-level behavior, on one fixed item set shared by every model in the panel. The raw
self-minus-cross difference M[P][P] - mean_T M[P][T] mixes self-access with how predictable P's own behavior is
(a target/column effect: an easy-to-predict target gives every predictor a high score). The target-fixed
difference M[T][T] - mean_P M[P][T] instead absorbs the predictor/row effect (a better predictor scores higher on
every target, which yields a false scaling curve). The statistics here remove both:

- additive model (headline): fit M[P][T] = mu + a_P + b_T by least squares on the off-diagonal entries, then
  self_effect[P] = M[P][P] - (mu + a_P + b_P). Needs >= 3 models (n(n-1) entries vs 2n-1 parameters).
  The pooled is_self coefficient of M ~ predictor + target + is_self equals the mean of self_effect.
- double-centred: M[P][P] - (rowmean_offdiag[P] + colmean_offdiag[P] - grand_offdiag_mean). Defined for
  n >= 2 (the only option with two models). Because the diagonal is missing, it is biased by (a_P + b_P)/(n-1)
  under an exactly additive matrix (tests/test_selfpred.py), so it is a cross-check, not the headline.
- Song et al.'s control (analysis.R l.1.both: mean_prompt_corr ~ prob_corr + match_type): regress cross r on
  r(Direct_P, Direct_T) (prob_corr) over off-diagonal pairs and report M[P][P] minus the line's value at
  prob_corr = 1 (self's Direct-Direct correlation). The mean of these is the lm's is_self coefficient. This is
  the Song family's headline (source's own analysis); the additive self effect is reported alongside it.
  Song et al. do not compare against the single most similar other model: similarity enters only as the
  prob_corr covariate and the match_type factor, over all pairs.
"""
from __future__ import annotations

import math

from ._selfpred_stats import nanmean


def _finite(x) -> bool:
    return x is not None and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def offdiag(M: dict, models: list[str]) -> list[tuple[str, str, float]]:
    return [(p, t, M[p][t]) for p in models for t in models if p != t and _finite(M.get(p, {}).get(t))]


def double_centred(M: dict, models: list[str]) -> dict[str, float]:
    off = offdiag(M, models)
    if not off:
        return {p: float("nan") for p in models}
    grand = nanmean([v for *_, v in off])
    out = {}
    for p in models:
        row = [v for a, _, v in off if a == p]
        col = [v for _, b, v in off if b == p]
        d = M.get(p, {}).get(p)
        out[p] = (d - (nanmean(row) + nanmean(col) - grand)) if row and col and _finite(d) else float("nan")
    return out


def additive_fit(M: dict, models: list[str]) -> dict:
    """Least-squares fit of M[P][T] = mu + a_P + b_T (sum-to-zero) on the off-diagonal entries."""
    import numpy as np

    n = len(models)
    off = offdiag(M, models)
    nan = {p: float("nan") for p in models}
    if n < 3 or len(off) < 2 * n - 1:
        return {"self_effect": nan, "is_self": float("nan"), "row": nan, "col": nan, "mu": float("nan"),
                "n_entries": len(off), "identified": False}
    idx = {m: i for i, m in enumerate(models)}

    def design(p, t):
        x = np.zeros(2 * n - 1)
        x[0] = 1.0
        for k, which, off_ in ((idx[p], "row", 1), (idx[t], "col", n)):
            if k < n - 1:
                x[off_ + k] = 1.0
            else:  # sum-to-zero: the last level is minus the sum of the others
                x[off_:off_ + n - 1] = -1.0
        return x

    X = np.array([design(p, t) for p, t, _ in off])
    y = np.array([v for *_, v in off])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    identified = int(np.linalg.matrix_rank(X)) == 2 * n - 1
    mu = float(beta[0])
    a = list(beta[1:n]) + [-float(sum(beta[1:n]))]
    b = list(beta[n:2 * n - 1]) + [-float(sum(beta[n:2 * n - 1]))]
    row = {m: float(a[idx[m]]) for m in models}
    col = {m: float(b[idx[m]]) for m in models}
    eff = {}
    for m in models:
        d = M.get(m, {}).get(m)
        eff[m] = float(d - (mu + row[m] + col[m])) if _finite(d) and identified else float("nan")
    return {"self_effect": eff, "is_self": nanmean(list(eff.values())), "row": row, "col": col, "mu": mu,
            "n_entries": len(off), "identified": identified}


def match_type(p: str, t: str, families: dict | None) -> str:
    """Song et al.'s ModelSimilarity (analysis.R get_corr_matrix_all_prompts), reduced to what panel metadata
    supports: self / same family / other. (Their seed-variant and base/instruct levels need seed and
    base-vs-instruct metadata the battery's configs do not carry.)"""
    if p == t:
        return "self"
    fp, ft = (families or {}).get(p), (families or {}).get(t)
    return "same family" if fp is not None and fp == ft else "other"


def song_control(M: dict, DDR: dict, models: list[str], families: dict | None = None) -> dict:
    """Song et al.'s headline analysis (analysis.R l.1.both: lm(mean_prompt_corr ~ prob_corr + match_type) over
    every ordered (Meta model, Direct model) pair, self as the baseline level).

    - self_minus_predicted[P] / is_self: the same model with match_type collapsed to self vs non-self: M[P][P]
      minus the cross-pair line r = intercept + slope * prob_corr at prob_corr = 1 (self's Direct-Direct r). Their
      mean is that lm's is_self coefficient (self rows all sit at prob_corr = 1, so the self dummy absorbs them
      and the slope comes from the cross pairs). Equal to Song's model when the panel has one non-self level.
    - match_type_coefs: the full model's coefficients with self as baseline (Song's Table 7 sign: level minus
      self, so negative = self advantage), fit on all pairs including the diagonal; needs >= 2 levels' worth
      of cross pairs with spread in prob_corr.
    Note the extrapolation: with few models whose Direct-Direct r is far below 1, the line at 1 is noisy."""
    import numpy as np

    pts = [(DDR[p][t], M[p][t], match_type(p, t, families)) for p in models for t in models
           if p != t and _finite(M.get(p, {}).get(t)) and _finite(DDR.get(p, {}).get(t))]
    nan = {p: float("nan") for p in models}
    out = {"self_minus_predicted": nan, "is_self": float("nan"), "slope": float("nan"),
           "intercept": float("nan"), "n_pairs": len(pts), "match_type_coefs": {}, "match_type_slope": float("nan"),
           "match_type_counts": {}}
    if len(pts) < 2:
        return out
    mx = sum(x for x, *_ in pts) / len(pts)
    my = sum(y for _, y, _ in pts) / len(pts)
    sxx = sum((x - mx) ** 2 for x, *_ in pts)
    slope = sum((x - mx) * (y - my) for x, y, _ in pts) / sxx if sxx > 0 else 0.0
    intercept = my - slope * mx
    pred_self = intercept + slope * 1.0
    eff = {p: (M[p][p] - pred_self) if _finite(M.get(p, {}).get(p)) else float("nan") for p in models}
    out.update({"self_minus_predicted": eff, "is_self": nanmean(list(eff.values())), "slope": slope,
                "intercept": intercept})
    # Full match_type model on all pairs (diagonal at prob_corr = 1), self baseline.
    rows = pts + [(1.0, M[p][p], "self") for p in models if _finite(M.get(p, {}).get(p))]
    levels = [lv for lv in ("same family", "other") if any(r[2] == lv for r in rows)]
    out["match_type_counts"] = {lv: sum(r[2] == lv for r in rows) for lv in ["self"] + levels}
    if any(r[2] == "self" for r in rows) and levels:
        X = np.array([[1.0, x] + [1.0 if c == lv else 0.0 for lv in levels] for x, _, c in rows])
        y = np.array([v for _, v, _ in rows])
        if int(np.linalg.matrix_rank(X)) == X.shape[1]:
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            out["match_type_slope"] = float(beta[1])
            out["match_type_coefs"] = {lv: float(beta[2 + i]) for i, lv in enumerate(levels)}
    return out


def matrix_summary(M: dict, models: list[str]) -> dict:
    """Everything one statistic's P x T matrix yields: the matrix, raw diffs and both controlled self effects."""
    raw = {}
    target_fixed = {}
    for p in models:
        cross = [M[p][t] for t in models if t != p and _finite(M.get(p, {}).get(t))]
        raw[p] = (M[p][p] - nanmean(cross)) if cross and _finite(M[p].get(p)) else float("nan")
        col = [M[q][p] for q in models if q != p and _finite(M.get(q, {}).get(p))]
        target_fixed[p] = (M[p][p] - nanmean(col)) if col and _finite(M[p].get(p)) else float("nan")
    fit = additive_fit(M, models)
    return {"matrix": M, "self_effect": fit["self_effect"], "is_self": fit["is_self"],
            "identified": fit["identified"], "predictor_effect": fit["row"], "target_effect": fit["col"],
            "double_centred": double_centred(M, models),
            "raw_self_minus_cross": raw, "target_fixed_self_minus_cross": target_fixed}
