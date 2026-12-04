"""Scaling fits in log10 parameters, monotonicity flags and the equivalent-size inverse.

Fits (per metric, per scope; x = log10 of the chosen parameter count, default non-embedding params):
- linear:  y = a + b x                      (OLS; exact t-based CIs)
- logit:   y = expit(a + b x)               (bounded [0,1] metrics only; nonlinear LS on the y scale,
                                             asymptotic covariance from scipy curve_fit)
- linear_fe (pooled only): y = a_family + b x, one common slope, family intercepts (fixed effects)
Both kinds have 2 parameters, so lower AIC = lower RSS; `best` marks the lower-AIC kind per (metric, scope).
Fits are unweighted: model-to-model scatter (resid_sd) is far larger than item-level SEs, so SE weighting
would let the most-sampled model dominate.

Slope uncertainty. `b_lo/b_hi/b_se` are plain t-intervals that treat models as independent. Models in a family
share data and recipe, so their residuals are correlated and those intervals are too narrow. Two family-aware
alternatives:
- Family cluster bootstrap (`family_bootstrap`; columns `*_famboot` on the pooled `linear` and the `linear_fe`
  rows). Families are resampled with replacement, each family's models kept together, n_boot draws, percentile
  95% CI, `b_se_famboot` = SD of the draws. Every family present for the metric is a cluster, singletons
  included (`n_clusters`). In the FE refit a family drawn twice gets two IDs and so two intercepts. Singletons
  are inert in FE (their intercept absorbs them), so its effective cluster count is `n_clusters_informative`
  (families with >= 2 distinct sizes); a draw with no informative family has no FE slope and is counted in
  `frac_unident_famboot` and left out of the percentiles. With ~15-20 clusters the pairs cluster bootstrap is
  still somewhat anti-conservative (Cameron, Gelbach & Miller 2008).
- Random-slope mixed model y ~ x + (1 + x | family) (lme4, REML; `mixed_slopes`, run by mixed_slopes.R),
  written to its own file tables/mixed_slopes.csv rather than as fits.csv rows: fits.csv rows are
  Python OLS/NLS fits whose stored parameters feed the curves and the inverse, and the writeup's R scripts
  assert against them. Singleton families enter through partial pooling. (An early note here said random
  effects were not estimable; that was with 4 families. There are ~20 now.)

Inverse ("equivalent size"). For an observed value y (SE s), the reference curve f is inverted on Monte Carlo
draws: theta ~ MVN(theta_hat, cov), y* ~ N(y, s^2 + resid_sd^2) (resid_sd included by default: a model's
deviation from its size's curve is the quantity of interest, and the reference ladder's own scatter is the
yardstick for it), x* = f^-1(y*; theta). Reported: median and 2.5/97.5 percentiles of x*, as params via
10**x. x* is clipped to [xmin - EXTRAP, xmax + EXTRAP]; `frac_clipped` says how often. A curve whose
slope CI includes 0 is flagged "flat": its inverse is not identified and is excluded from the combined
estimate. Combined (behaviour vector): per draw, x* = argmin_x sum_b ((y*_b - f_b(x))/s_b)^2 over a grid,
s_b^2 = se_b^2 + resid_sd_b^2, over behaviours with non-flat curves.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit, logit

from .collect import METRICS

EXTRAP = 1.5          # decades of extrapolation allowed in the inverse
EPS = 1e-3
XCOLS = {"non_embedding": "non_embedding_params_b", "params": "params_b"}


def is_bounded(metric: str) -> bool:
    return bool(METRICS.get(metric, (None, False))[1])


# ---------------------------------------------------------------- fitting

def _aic(rss, n, k):
    return n * math.log(max(rss, 1e-300) / n) + 2 * k


def fit_linear(x, y) -> dict | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 3 or np.ptp(x) == 0:
        return None
    X = np.column_stack([np.ones(n), x])
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ theta
    rss = float(resid @ resid)
    df = n - 2
    s2 = rss / df
    cov = s2 * np.linalg.inv(X.T @ X)
    tss = float(((y - y.mean()) ** 2).sum())
    return {"kind": "linear", "theta": theta, "cov": cov, "n": n, "df": df, "resid_sd": math.sqrt(s2),
            "r2": 1 - rss / tss if tss > 0 else np.nan, "aic": _aic(rss, n, 2), "xmin": x.min(), "xmax": x.max()}


def fit_logit(x, y) -> dict | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 3 or np.ptp(x) == 0 or np.any((y < -EPS) | (y > 1 + EPS)):
        return None
    yc = np.clip(y, 0.02, 0.98)
    b0, a0 = np.polyfit(x, logit(yc), 1)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theta, cov = optimize.curve_fit(lambda xx, a, b: expit(a + b * xx), x, y, p0=[a0, b0], maxfev=20000)
    except (RuntimeError, ValueError, optimize.OptimizeWarning):
        return None
    if not np.all(np.isfinite(cov)):
        return None
    resid = y - expit(theta[0] + theta[1] * x)
    rss = float(resid @ resid)
    df = n - 2
    tss = float(((y - y.mean()) ** 2).sum())
    return {"kind": "logit", "theta": np.asarray(theta), "cov": np.asarray(cov), "n": n, "df": df,
            "resid_sd": math.sqrt(rss / df), "r2": 1 - rss / tss if tss > 0 else np.nan, "aic": _aic(rss, n, 2),
            "xmin": x.min(), "xmax": x.max()}


def fit_linear_fe(x, y, groups) -> dict | None:
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    levels = sorted(set(groups))
    n, k = len(x), len(levels) + 1
    if n <= k:
        return None
    X = np.column_stack([(groups == g).astype(float) for g in levels] + [x])
    if np.linalg.matrix_rank(X) < k:
        return None
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ theta
    rss = float(resid @ resid)
    df = n - k
    s2 = rss / df
    cov = s2 * np.linalg.inv(X.T @ X)
    tss = float(((y - y.mean()) ** 2).sum())
    return {"kind": "linear_fe", "theta": theta, "cov": cov, "groups": levels, "n": n, "df": df,
            "resid_sd": math.sqrt(s2), "r2": 1 - rss / tss if tss > 0 else np.nan, "aic": _aic(rss, n, k),
            "xmin": x.min(), "xmax": x.max()}


def for_group(fit: dict, group: str) -> dict:
    """Reduce a linear_fe fit to a plain linear curve with that family's intercept."""
    i = fit["groups"].index(group)
    j = len(fit["groups"])
    idx = [i, j]
    return {**fit, "kind": "linear", "theta": fit["theta"][idx], "cov": fit["cov"][np.ix_(idx, idx)],
            "group": group}


def predict(fit: dict, x, theta=None):
    a, b = (fit["theta"] if theta is None else theta)[:2]
    z = a + b * np.asarray(x, float)
    return expit(z) if fit["kind"] == "logit" else z


def slope_ci(fit: dict, level: float = 0.95):
    b = fit["theta"][-1]
    se = math.sqrt(fit["cov"][-1, -1])
    t = stats.t.ppf(0.5 + level / 2, max(fit["df"], 1))
    return b, se, b - t * se, b + t * se


def _slope_closed_form(x, y, ids, fe: bool) -> float:
    """OLS slope of y on x: pooled (one intercept) or with an intercept per id (within transform). NaN when not
    identified (no x variation, within ids for fe). Equals fit_linear / fit_linear_fe's slope."""
    if fe:
        cnt = np.bincount(ids)
        k = np.flatnonzero(cnt)
        mx = np.bincount(ids, x)[ids] / cnt[ids]
        my = np.bincount(ids, y)[ids] / cnt[ids]
        if len(x) <= len(k) + 1:
            return np.nan
    else:
        mx, my = x.mean(), y.mean()
        if len(x) < 3:
            return np.nan
    xd = x - mx
    sxx = float(xd @ xd)
    if sxx <= 1e-12 * max(1.0, float(x @ x)):
        return np.nan
    return float(xd @ (y - my)) / sxx


def resample_families(members: list, pick) -> tuple[np.ndarray, np.ndarray]:
    """Row indices and cluster IDs for one family-bootstrap draw. members[j] = row indices of family j; pick = the
    drawn family numbers. Each draw position gets its own ID, so a family drawn twice is two clusters."""
    idx = np.concatenate([members[j] for j in pick])
    ids = np.repeat(np.arange(len(pick)), [len(members[j]) for j in pick])
    return idx, ids


def family_bootstrap(x, y, groups, fe: bool, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Family cluster bootstrap of the pooled (fe=False) or common-slope family-FE (fe=True) slope.
    Resamples families with replacement (all families, singletons included), keeps each family's models together,
    gives each drawn copy its own ID (so a family drawn twice gets two FE intercepts), refits, and returns the
    percentile CI, the SD of the draws, the cluster counts and the fraction of draws with no identifiable slope."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    levels, gi = np.unique(groups, return_inverse=True)
    G = len(levels)
    members = [np.flatnonzero(gi == j) for j in range(G)]
    informative = sum(len(np.unique(x[m])) >= 2 for m in members)
    rng = np.random.default_rng(seed)
    bs = np.full(n_boot, np.nan)
    for i in range(n_boot):
        idx, ids = resample_families(members, rng.integers(0, G, G))
        bs[i] = _slope_closed_form(x[idx], y[idx], ids, fe)
    ok = np.isfinite(bs)
    a = (1 - level) / 2
    lo, hi = (np.percentile(bs[ok], [100 * a, 100 * (1 - a)]) if ok.sum() >= 20 else (np.nan, np.nan))
    out = {"b_lo_famboot": float(lo), "b_hi_famboot": float(hi),
           "b_se_famboot": float(bs[ok].std(ddof=1)) if ok.sum() >= 20 else np.nan,
           "n_clusters": G, "n_boot_famboot": n_boot, "frac_unident_famboot": float(1 - ok.mean())}
    if fe:
        out["n_clusters_informative"] = int(informative)
    return out


def _metric_seed(metric: str, seed: int = 0) -> int:
    """Per-metric bootstrap seed, stable whatever set of metrics is run."""
    return (zlib.crc32(metric.encode()) + seed) % (2 ** 32)


def theta_draws(fit: dict, n: int, rng) -> np.ndarray:
    th = np.asarray(fit["theta"][:2] if fit["kind"] != "linear_fe" else fit["theta"], float)
    cov = np.asarray(fit["cov"] if fit["kind"] != "linear_fe" else fit["cov"], float)
    if fit["kind"] != "linear_fe":
        cov = cov[:2, :2]
    # Student-t scaled draws (df = residual df) so tiny ladders get honest tails.
    z = rng.multivariate_normal(np.zeros(len(th)), cov, size=n, check_valid="ignore")
    w = np.sqrt(fit["df"] / rng.chisquare(max(fit["df"], 1), size=n))[:, None]
    return th + z * w


def band(fit: dict, xs, n: int = 2000, seed: int = 0):
    """Pointwise 95% band of the fitted mean curve."""
    rng = np.random.default_rng(seed)
    th = theta_draws(fit, n, rng)
    xs = np.asarray(xs, float)
    z = th[:, :1] + th[:, 1:2] * xs[None, :]
    pr = expit(z) if fit["kind"] == "logit" else z
    return np.percentile(pr, 2.5, axis=0), np.percentile(pr, 97.5, axis=0)


def leaves_chance(fit: dict, chance, xs) -> float:
    """Smallest x on the grid where the 95% band is entirely on the far side of chance, in the direction of
    the slope (the design's 'size at which the score leaves chance'); NaN if never or chance undefined.
    The grid is the fitted data range, so a value equal to xmin means 'already off chance at the smallest
    model'."""
    if chance is None or (isinstance(chance, float) and math.isnan(chance)):
        return np.nan
    lo, hi = band(fit, xs)
    ok = lo > chance if fit["theta"][-1] > 0 else hi < chance
    return float(xs[np.argmax(ok)]) if ok.any() else np.nan


# ---------------------------------------------------------------- monotonicity

def reversals(x, y, se, direction: float, min_delta: float = 0.0) -> list[tuple[int, int, float, float]]:
    """Adjacent-size pairs (sorted by x) that move against `direction` by more than 1.96 * combined SE and by
    more than min_delta. NaN SEs count as 0 (z = inf). Returns [(i, j, delta, z)] in sorted order."""
    o = np.argsort(x)
    x, y, se = np.asarray(x)[o], np.asarray(y, float)[o], np.nan_to_num(np.asarray(se, float)[o])
    out = []
    for i in range(len(x) - 1):
        d = y[i + 1] - y[i]
        s = math.sqrt(se[i] ** 2 + se[i + 1] ** 2)
        if d * np.sign(direction) < 0 and abs(d) > 1.96 * s and abs(d) > min_delta:
            out.append((int(o[i]), int(o[i + 1]), float(d), float(abs(d) / s) if s > 0 else np.inf))
    return out


# ---------------------------------------------------------------- driver

def main_points(df: pd.DataFrame, metric: str, xcol: str) -> pd.DataFrame:
    d = df[(df.metric == metric) & (df.is_main == True) & df.value.notna() & df[xcol].notna()].copy()  # noqa: E712
    d["x"] = np.log10(d[xcol].astype(float))
    return d


def _fit_row(metric, scope, fit, xcol, chance, grid):
    b, se_b, lo_b, hi_b = slope_ci(fit)
    a = fit["theta"][0] if fit["kind"] != "linear_fe" else np.nan
    se_a = math.sqrt(fit["cov"][0, 0]) if fit["kind"] != "linear_fe" else np.nan
    t = stats.t.ppf(0.975, max(fit["df"], 1))
    p_slope = 2 * stats.t.sf(abs(b / se_b), max(fit["df"], 1)) if se_b > 0 else np.nan
    row = {"metric": metric, "behaviour": METRICS.get(metric, ("?",))[0], "scope": scope, "kind": fit["kind"],
           "x_axis": f"log10({xcol})", "n": fit["n"], "df": fit["df"], "a": a, "a_lo": a - t * se_a,
           "a_hi": a + t * se_a, "b": b, "b_se": se_b, "b_lo": lo_b, "b_hi": hi_b, "p_slope": p_slope,
           "r2": fit["r2"], "resid_sd": fit["resid_sd"], "aic": fit["aic"], "xmin": fit["xmin"], "xmax": fit["xmax"],
           "flat": bool(lo_b <= 0 <= hi_b), "chance": chance}
    if fit["kind"] == "linear_fe":
        for g, v in zip(fit["groups"], fit["theta"][:-1]):
            row[f"a[{g}]"] = v
        row["x_leaves_chance"] = np.nan
    else:
        row["x_leaves_chance"] = leaves_chance(fit, chance, grid)
    row["params_leaves_chance_b"] = 10 ** row["x_leaves_chance"] if np.isfinite(row["x_leaves_chance"]) else np.nan
    return row


def scaling_fits(df: pd.DataFrame, metrics=None, xcol: str = "non_embedding_params_b",
                 min_family_n: int = 3, min_delta: float = 0.1, n_boot: int = 2000,
                 seed: int = 0) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Fit every metric per main-ladder family (n >= min_family_n) and pooled over main ladders.
    The pooled linear and pooled_fe rows also get family-cluster-bootstrap slope CIs (n_boot draws; 0 = skip).
    A family is non-monotone when an adjacent-size step goes against its trend by > 1.96 combined SE and by
    > min_delta x (range of the metric over all models), so trivially small but precise wiggles do not count.
    Returns (fits table, {(metric, scope, kind): fit dict}, non-monotonicity table)."""
    metrics = metrics or sorted(df.metric.unique())
    rows, store, nm = [], {}, []
    for metric in metrics:
        d = main_points(df, metric, xcol)
        if d.empty:
            continue
        chance = d.chance.dropna().mean() if d.chance.notna().any() else None
        grid = np.linspace(d.x.min(), d.x.max(), 401)
        allv = df.loc[df.metric == metric, "value"]
        value_range = float(allv.max() - allv.min()) if len(allv) else 0.0
        scopes = [(fam, g) for fam, g in d.groupby("family") if len(g) >= min_family_n] + [("pooled", d)]
        for scope, g in scopes:
            fits = [fit_linear(g.x, g.value)]
            if is_bounded(metric):
                fits.append(fit_logit(g.x, g.value))
            fits = [f for f in fits if f is not None]
            for f in fits:
                f["metric"], f["scope"] = metric, scope
                store[(metric, scope, f["kind"])] = f
            if fits:
                best = min(fits, key=lambda f: f["aic"])
                for f in fits:
                    row = {**_fit_row(metric, scope, f, xcol, chance, grid), "best": f is best}
                    if scope == "pooled" and f["kind"] == "linear" and n_boot:
                        row.update(family_bootstrap(g.x, g.value, g.family, fe=False, n_boot=n_boot,
                                                    seed=_metric_seed(metric, seed)))
                    rows.append(row)
        if d.family.nunique() >= 2:
            fe = fit_linear_fe(d.x, d.value, d.family)
            if fe is not None:
                fe["metric"], fe["scope"] = metric, "pooled_fe"
                store[(metric, "pooled_fe", "linear_fe")] = fe
                row = {**_fit_row(metric, "pooled_fe", fe, xcol, chance, grid), "best": True}
                if n_boot:
                    row.update(family_bootstrap(d.x, d.value, d.family, fe=True, n_boot=n_boot,
                                                seed=_metric_seed(metric, seed)))
                rows.append(row)
        # non-monotone families: direction = sign of the family's own linear slope (pooled if too few points)
        pooled_lin = store.get((metric, "pooled", "linear"))
        for fam, g in d.groupby("family"):
            if "series" in g:   # off-ladder extras (same size as a ladder point, other recipe) are not steps
                g = g[~g.series.astype(str).str.endswith("-extra")]
            if len(g) < 2:
                continue
            fl = store.get((metric, fam, "linear")) or pooled_lin
            direction = fl["theta"][1] if fl is not None else 0.0
            rev = reversals(g.x.values, g.value.values, g.se.values, direction, min_delta * value_range)
            gm = g.model.values
            nm.append({"metric": metric, "family": fam, "n": len(g), "direction": np.sign(direction),
                       "non_monotone": bool(rev),
                       "reversals": "; ".join(f"{gm[i]}->{gm[j]} {dl:+.3f} (z={'n/a' if np.isinf(z) else f'{z:.1f}'})"
                                            for i, j, dl, z in rev),
                       "se_missing": bool(g.se.isna().any())})
    return pd.DataFrame(rows), store, pd.DataFrame(nm)


def best_fit(store: dict, metric: str, scope: str) -> dict | None:
    cands = [f for (m, s, k), f in store.items() if m == metric and s == scope]
    return min(cands, key=lambda f: f["aic"]) if cands else None


def reference_fit(store: dict, metric: str, reference: str) -> dict | None:
    """reference: 'pooled' (best of linear/logit over all main ladders), 'pooled_fe:<family>' (common slope,
    that family's intercept) or a family name (that family's best fit)."""
    if reference.startswith("pooled_fe:"):
        fe = store.get((metric, "pooled_fe", "linear_fe"))
        g = reference.split(":", 1)[1]
        return for_group(fe, g) if fe is not None and g in fe["groups"] else None
    return best_fit(store, metric, reference)


# ---------------------------------------------------------------- inverse

def invert(fit: dict, y: float, se: float = 0.0, n: int = 4000, seed: int = 0, include_scatter: bool = True) -> dict:
    """Equivalent size for one observed value. Returns x (log10 params) point/median/CI, params_b, flags."""
    rng = np.random.default_rng(seed)
    lo_x, hi_x = fit["xmin"] - EXTRAP, fit["xmax"] + EXTRAP
    se = 0.0 if se is None or not np.isfinite(se) else float(se)
    sd = math.sqrt(se ** 2 + (fit["resid_sd"] ** 2 if include_scatter else 0.0))
    th = theta_draws(fit, n, rng)
    ys = y + rng.normal(0, sd, n) if sd > 0 else np.full(n, y)

    def inv(yv, a, b):
        if fit["kind"] == "logit":
            yv = np.clip(yv, EPS, 1 - EPS)
            yv = logit(yv)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (yv - a) / b

    x_pt = float(np.clip(inv(np.array(y), *fit["theta"][:2]), lo_x, hi_x))
    xs = inv(ys, th[:, 0], th[:, 1])
    xs = np.where(np.isfinite(xs), xs, np.where(xs > 0, hi_x, lo_x))
    clipped = (xs < lo_x) | (xs > hi_x)
    xs = np.clip(xs, lo_x, hi_x)
    b, _, blo, bhi = slope_ci(fit)
    flags = []
    if blo <= 0 <= bhi:
        flags.append("flat")
    if x_pt < fit["xmin"] or x_pt > fit["xmax"]:
        flags.append("extrapolated")
    if x_pt in (lo_x, hi_x):
        flags.append("at_clip_bound")
    lo, med, hi = np.percentile(xs, [2.5, 50, 97.5])
    return {"x": x_pt, "x_med": float(med), "x_lo": float(lo), "x_hi": float(hi), "params_b": 10 ** x_pt,
            "params_lo_b": 10 ** lo, "params_hi_b": 10 ** hi, "frac_clipped": float(clipped.mean()),
            "flags": ",".join(flags), "kind": fit["kind"]}


def invert_vector(fits: dict[str, dict], obs: dict[str, tuple[float, float]], n: int = 2000, seed: int = 0,
                  include_scatter: bool = True) -> dict:
    """Combined equivalent size from several behaviours. fits: metric -> reference fit; obs: metric -> (y, se).
    Flat curves are skipped. Returns point (from point estimates), median and 95% interval over draws."""
    use = [m for m in obs if m in fits and fits[m] is not None and not _is_flat(fits[m])
           and obs[m][0] is not None and np.isfinite(obs[m][0])]
    if not use:
        return {"x": np.nan, "x_med": np.nan, "x_lo": np.nan, "x_hi": np.nan, "params_b": np.nan,
                "params_lo_b": np.nan, "params_hi_b": np.nan, "n_behaviours": 0, "behaviours": ""}
    lo = min(fits[m]["xmin"] for m in use) - EXTRAP
    hi = max(fits[m]["xmax"] for m in use) + EXTRAP
    grid = np.linspace(lo, hi, 601)
    rng = np.random.default_rng(seed)
    s = {}
    for m in use:
        se = obs[m][1] if obs[m][1] is not None and np.isfinite(obs[m][1]) else 0.0
        s[m] = math.sqrt(se ** 2 + (fits[m]["resid_sd"] ** 2 if include_scatter else 0.0)) or 1e-6
    th = {m: theta_draws(fits[m], n, rng) for m in use}
    loss_pt = sum(((obs[m][0] - predict(fits[m], grid)) / s[m]) ** 2 for m in use)
    x_pt = float(grid[np.argmin(loss_pt)])
    loss = np.zeros((n, len(grid)))
    for m in use:
        z = th[m][:, :1] + th[m][:, 1:2] * grid[None, :]
        pr = expit(z) if fits[m]["kind"] == "logit" else z
        ystar = obs[m][0] + rng.normal(0, s[m], (n, 1))
        loss += ((ystar - pr) / s[m]) ** 2
    xs = grid[np.argmin(loss, axis=1)]
    q = np.percentile(xs, [2.5, 50, 97.5])
    return {"x": x_pt, "x_med": float(q[1]), "x_lo": float(q[0]), "x_hi": float(q[2]), "params_b": 10 ** x_pt,
            "params_lo_b": 10 ** q[0], "params_hi_b": 10 ** q[2], "n_behaviours": len(use),
            "behaviours": ",".join(use)}


def _is_flat(fit):
    _, _, lo, hi = slope_ci(fit)
    return lo <= 0 <= hi


def equivalent_sizes(df: pd.DataFrame, store: dict, models, metrics, references=("pooled",),
                     xcol: str = "non_embedding_params_b", n: int = 4000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-behaviour and combined equivalent sizes for `models` against each reference curve.
    Returns (per-metric table, combined table)."""
    rows, comb = [], []
    for ref in references:
        for model in models:
            dm = df[df.model == model]
            if dm.empty:
                continue
            actual = float(dm[xcol].iloc[0])
            fits, obs = {}, {}
            for i, metric in enumerate(metrics):
                r = dm[dm.metric == metric]
                ref_name = ref.replace("{family}", str(dm.family.iloc[0]))
                f = reference_fit(store, metric, ref_name)
                if r.empty or f is None:
                    continue
                y, se = float(r.value.iloc[0]), float(r.se.iloc[0]) if pd.notna(r.se.iloc[0]) else 0.0
                fits[metric], obs[metric] = f, (y, se)
                inv = invert(f, y, se, n=n, seed=i)
                rows.append({"model": model, "reference": ref_name, "metric": metric, "value": y, "se": se,
                             "actual_params_b": actual, **inv,
                             "log10_ratio": inv["x"] - math.log10(actual)})
            c = invert_vector(fits, obs, n=min(n, 2000))
            comb.append({"model": model, "reference": ref.replace("{family}", str(dm.family.iloc[0])),
                         "actual_params_b": actual, **c,
                         "log10_ratio": c["x"] - math.log10(actual) if np.isfinite(c["x"]) else np.nan})
    comb_cols = ["model", "reference", "actual_params_b", "x", "x_med", "x_lo", "x_hi", "params_b", "params_lo_b",
                 "params_hi_b", "n_behaviours", "behaviours", "log10_ratio"]
    return (pd.DataFrame(rows, columns=None if rows else ["model", "reference", "metric"]),
            pd.DataFrame(comb, columns=None if comb else comb_cols))


# ---------------------------------------------------------------- mixed model (lme4, via Rscript)

MIXED_R = Path(__file__).with_name("mixed_slopes.R")


def _rscript() -> str | None:
    found = shutil.which("Rscript")
    if found:
        return found
    for base in (Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "R",):
        cands = sorted(base.glob("R-*/bin/Rscript.exe")) if base.exists() else []
        if cands:
            return str(cands[-1])
    return None


def _dest(out_dir):
    """out_dir may be a directory or a callable mapping a file name to a path (smbattery.paths.table)."""
    return out_dir if callable(out_dir) else (lambda n: Path(out_dir) / n)


def mixed_slopes(df: pd.DataFrame, metrics, out_dir, xcol: str = "non_embedding_params_b", n_boot: int = 2000,
                 seed: int = 0, cores: int | None = None, timeout: int = 3600) -> pd.DataFrame:
    """Random-slope mixed model y ~ x + (1 + x | family) per metric on the fit set (lme4 via mixed_slopes.R),
    with Wald and family-cluster-bootstrap CIs for the fixed slope, the family slope SD, singular-fit and
    convergence flags, and a per-metric fallback to a random intercept if the random slope fails.
    Writes out_dir/mixed_slopes_points.csv (input), out_dir/mixed_slopes.csv and out_dir/mixed_slopes_draws.csv
    (per successful bootstrap draw: metric, a = fixed intercept at centred x = 0, i.e. at x_center, b = fixed
    slope; for population bands from the same bootstrap as the CIs). Returns an empty frame (with a
    warning) when Rscript or lme4 is unavailable. cores: R worker processes for the bootstrap (default
    $SMB_CORES or 2)."""
    dest = _dest(out_dir)
    pts = []
    for m in metrics:
        d = main_points(df, m, xcol)
        if not d.empty:
            pts.append(pd.DataFrame({"metric": m, "model": d.model.values, "family": d.family.astype(str).values,
                                     "x": d.x.values, "value": d.value.astype(float).values}))
    rs = _rscript()
    if not pts or rs is None:
        if rs is None:
            warnings.warn("Rscript not found: mixed_slopes skipped")
        return pd.DataFrame()
    inp, outp = dest("mixed_slopes_points.csv"), dest("mixed_slopes.csv")
    drawsp = dest("mixed_slopes_draws.csv")
    pd.concat(pts, ignore_index=True).to_csv(inp, index=False)
    cores = cores or int(os.environ.get("SMB_CORES", "2"))
    r = subprocess.run([rs, str(MIXED_R), str(inp), str(outp), str(n_boot), str(seed), str(cores), str(drawsp)],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not outp.exists():
        warnings.warn(f"mixed_slopes.R failed ({r.returncode}): {r.stderr[-2000:]}")
        return pd.DataFrame()
    res = pd.read_csv(outp)
    res.insert(1, "behaviour", [METRICS.get(m, ("?",))[0] for m in res.metric])
    res.insert(2, "x_axis", f"log10({xcol})")
    res.to_csv(outp, index=False)
    return res


MIXED_CAP_R = Path(__file__).with_name("mixed_capability.R")


def mixed_capability(df: pd.DataFrame, metrics, cap: pd.Series, out_dir, xcol: str = "non_embedding_params_b",
                     n_boot: int = 2000, n_null: int = 1000, seed: int = 0, cores: int | None = None,
                     timeout: int = 7200, tag: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mixed-model capability control and variance split (lme4 via mixed_capability.R; formulas in its header).

    Per metric, on the fit set (is_main) restricted to models with an MMLU-Pro score (cap: model -> accuracy in
    [0, 1]), all families including singletons, size xc = log10 size and MMLU cc (per 10 points) centred on their
    means, three REML fits with the random part (1 + xc | family) (random-intercept fallback for all three if any
    random-slope fit fails):
      (a) y ~ xc + cc   (b) y ~ xc   (c) y ~ cc
    Variance shares of T = V_both + family + resid (they sum to 1): V_* = variance of each fit's fixed-effect
    predictions; size_only = V_both - V_mmlu; mmlu_only = V_both - V_size; shared = V_both - size_only - mmlu_only
    (negative = suppression); family = (a)'s random-effect variance averaged over the observed xc (Johnson 2014:
    mean of s0^2 + 2 s01 xc + s1^2 xc^2); resid = (a)'s sigma^2. Family null: labels shuffled across models, (a)
    refitted (n_null); excess = observed - null mean; p = (1 + #null >= obs) / (1 + n_null). CIs: family cluster
    bootstrap (mixed_slopes' scheme and seeds), all shares and slopes recomputed per draw, percentile 95%.
    Slopes: b_size (b), b_size_ctl and b_mmlu_ctl (a), b_mmlu (c), Wald and bootstrap CIs; MMLU slopes per 10
    points. Sensitivity: b_size_within_mundlak = xc slope in (a) + family mean of xc (Wald only).

    Writes out_dir/mixed_capability_points.csv (input), mixed_capability.csv (slopes, one row per metric x term)
    and mixed_variance.csv (one row per metric); `tag` is appended to those file stems. Returns (slopes, variance); empty frames if R is unavailable."""
    dest = _dest(out_dir)
    pts = []
    for m in metrics:
        d = main_points(df, m, xcol)
        d = d[d.model.isin(cap.dropna().index)]
        if not d.empty:
            pts.append(pd.DataFrame({"metric": m, "model": d.model.values, "family": d.family.astype(str).values,
                                     "x": d.x.values, "c": cap.reindex(d.model).values.astype(float) * 10.0,
                                     "value": d.value.astype(float).values}))
    rs = _rscript()
    if not pts or rs is None:
        if rs is None:
            warnings.warn("Rscript not found: mixed_capability skipped")
        return pd.DataFrame(), pd.DataFrame()
    inp = dest(f"mixed_capability_points{tag}.csv")
    sl_p, var_p = dest(f"mixed_capability{tag}.csv"), dest(f"mixed_variance{tag}.csv")
    pd.concat(pts, ignore_index=True).to_csv(inp, index=False)
    cores = cores or int(os.environ.get("SMB_CORES", "2"))
    r = subprocess.run([rs, str(MIXED_CAP_R), str(inp), str(sl_p), str(var_p), str(n_boot), str(n_null), str(seed),
                        str(cores)], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not var_p.exists():
        warnings.warn(f"mixed_capability.R failed ({r.returncode}): {r.stderr[-2000:]}")
        return pd.DataFrame(), pd.DataFrame()
    sl, var = pd.read_csv(sl_p), pd.read_csv(var_p)
    var.insert(1, "behaviour", [METRICS.get(m, ("?",))[0] for m in var.metric])
    var.to_csv(var_p, index=False)
    return sl, var


# ---------------------------------------------------------------- robustness: leave one family out, MoE placement

def lofo_slopes(df: pd.DataFrame, metrics, xcol: str = "non_embedding_params_b") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-one-family-out pooled slopes (fit set = is_main). For the plain pooled linear fit and the
    common-slope family fixed-effects fit, refit with each family dropped in turn.
    Returns (summary per metric x kind, detail per metric x kind x dropped family)."""
    summ, det = [], []
    for metric in metrics:
        d = main_points(df, metric, xcol)
        fams = sorted(d.family.unique())
        if len(fams) < 3:
            continue
        for kind in ("linear", "linear_fe"):
            fitf = (lambda g: fit_linear(g.x, g.value)) if kind == "linear" else \
                (lambda g: fit_linear_fe(g.x, g.value, g.family))
            full = fitf(d)
            if full is None:
                continue
            b, se, lo, hi = slope_ci(full)
            loo = []
            for fam in fams:
                g = d[d.family != fam]
                f = fitf(g)
                if f is None:
                    continue
                bb, ss, ll, hh = slope_ci(f)
                loo.append((fam, bb, ss, ll, hh))
                det.append({"metric": metric, "kind": kind, "dropped": fam, "n": f["n"], "b": bb, "b_se": ss,
                            "b_lo": ll, "b_hi": hh, "n_dropped": int((d.family == fam).sum())})
            if not loo:
                continue
            bs = np.array([x[1] for x in loo])
            summ.append({"metric": metric, "behaviour": METRICS.get(metric, ("?",))[0], "kind": kind,
                         "n": full["n"], "n_families": len(fams), "b": b, "b_se": se, "b_lo": lo, "b_hi": hi,
                         "p_slope": 2 * stats.t.sf(abs(b / se), max(full["df"], 1)) if se > 0 else np.nan,
                         "lofo_min": bs.min(), "lofo_max": bs.max(),
                         "lofo_min_dropped": loo[int(bs.argmin())][0], "lofo_max_dropped": loo[int(bs.argmax())][0],
                         "lofo_sign_stable": bool(np.all(np.sign(bs) == np.sign(b))),
                         "lofo_all_ci_exclude_0": bool(all((x[3] > 0) or (x[4] < 0) for x in loo))})
    return pd.DataFrame(summ), pd.DataFrame(det)


def moe_placement(df: pd.DataFrame, store: dict, metrics, xcol: str = "non_embedding_params_b",
                  xcol_active: str = "active_non_embedding_params_b") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Where do MoEs sit on the dense size axis: total or active params?

    The curves here are refitted on dense models only (the headline fits include MoEs at total params).
    1) Residuals: each released MoE is read against the dense pooled curve (best kind) at log10(total) and at
       log10(active); z = (y - f(x)) / resid_sd. Also against its own family's dense curve when that has >= 4
       points (a 3-point curve's resid_sd is too unstable to standardize by).
    2) Refit: the pooled linear fit on dense + MoEs, MoEs placed at total vs at active (same y, same n, same
       number of parameters, so the lower RSS is the better-fitting placement).
    Verdict per metric: the placement with the lower RMS z (pooled curve); 'tie' if within 10%.
    Returns (summary per metric, detail per metric x MoE)."""
    det, summ = [], []
    if "is_moe" not in df.columns or xcol_active not in df.columns:
        return pd.DataFrame(), pd.DataFrame()
    for metric in metrics:
        dm = df[(df.metric == metric) & (df.is_moe == True) & (df.released == True) & df.value.notna()]  # noqa: E712
        dense = main_points(df, metric, xcol)
        dense = dense[dense.is_moe != True]  # noqa: E712
        pooled = _best_xy(dense.x, dense.value, is_bounded(metric))
        if dm.empty or pooled is None:
            continue
        for r in dm.itertuples():
            xt, xa = math.log10(getattr(r, xcol)), math.log10(getattr(r, xcol_active))
            row = {"metric": metric, "model": r.model, "family": r.family, "value": r.value, "x_total": xt,
                   "x_active": xa}
            gf = dense[dense.family == r.family]
            ff = _best_xy(gf.x, gf.value, is_bounded(metric)) if len(gf) >= 3 else None
            for tag, f in (("pooled", pooled), ("family", ff if ff is not None and ff["n"] >= 4 else None)):
                if f is None:
                    continue
                for pl, x in (("total", xt), ("active", xa)):
                    row[f"z_{tag}_{pl}"] = float((r.value - predict(f, x)) / f["resid_sd"])
                    row[f"extrap_{tag}_{pl}"] = bool(x < f["xmin"] - 0.05 or x > f["xmax"] + 0.05)
            det.append(row)
        dd = pd.DataFrame([x for x in det if x["metric"] == metric])
        rms = lambda c: float(np.sqrt(np.nanmean(dd[c] ** 2))) if c in dd and dd[c].notna().any() else np.nan  # noqa
        s = {"metric": metric, "behaviour": METRICS.get(metric, ("?",))[0], "n_moe": len(dd),
             "moes": ",".join(dd.model), "rms_z_total": rms("z_pooled_total"), "rms_z_active": rms("z_pooled_active"),
             "n_moe_family": int(dd["z_family_total"].notna().sum()) if "z_family_total" in dd else 0,
             "rms_z_family_total": rms("z_family_total"), "rms_z_family_active": rms("z_family_active")}
        # refit with MoEs included
        for pl, col in (("total", xcol), ("active", xcol_active)):
            x = np.concatenate([dense.x.values, np.log10(dm[col].astype(float).values)])
            y = np.concatenate([dense.value.values, dm.value.values])
            f = fit_linear(x, y)
            if f is not None:
                s[f"slope_with_moe_{pl}"] = f["theta"][1]
                s[f"rss_with_moe_{pl}"] = f["resid_sd"] ** 2 * f["df"]
        t, a = s["rms_z_total"], s["rms_z_active"]
        s["verdict"] = ("tie" if abs(t - a) <= 0.1 * max(t, a) else ("total" if t < a else "active")) \
            if np.isfinite(t) and np.isfinite(a) else "n/a"
        summ.append(s)
    return pd.DataFrame(summ), pd.DataFrame(det)


def _best_xy(x, y, bounded: bool) -> dict | None:
    fits = [f for f in (fit_linear(x, y), fit_logit(x, y) if bounded else None) if f is not None]
    return min(fits, key=lambda f: f["aic"]) if fits else None


def _ols(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, k = X.shape
    if n <= k or np.linalg.matrix_rank(X) < k:
        return None
    th, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ th
    df_ = n - k
    cov = (r @ r / df_) * np.linalg.inv(X.T @ X)
    return th, np.sqrt(np.diag(cov)), df_


def moe_sensitivity(df: pd.DataFrame, metrics, xcol: str = "non_embedding_params_b") -> pd.DataFrame:
    """Pooled slope per decade (linear, and with family intercepts) on the fit set with MoEs at total params,
    on dense models only, and with MoEs plus an MoE indicator covariate (its coefficient = the MoEs' mean offset
    from the curve at equal total size)."""
    rows = []
    for metric in metrics:
        d = main_points(df, metric, xcol)
        if d.empty or "is_moe" not in d:
            continue
        moe = (d.is_moe == True).astype(float).values  # noqa: E712
        fam = d.family.values
        levels = sorted(set(fam))
        F_ = np.column_stack([(fam == g).astype(float) for g in levels])
        one = np.ones((len(d), 1))
        row = {"metric": metric, "n": len(d), "n_moe": int(moe.sum())}
        for fe in (False, True):
            base = F_ if fe else one
            tag = "_fe" if fe else ""
            for name, X, keep in (("all", np.column_stack([base, d.x]), slice(None)),
                                  ("dense", np.column_stack([base, d.x])[moe == 0], moe == 0),
                                  ("moecov", np.column_stack([base, d.x, moe]), slice(None))):
                if fe and name == "dense":
                    Xd = np.column_stack([F_[moe == 0], d.x[moe == 0]])
                    Xd = Xd[:, np.r_[Xd[:, :-1].sum(0) > 0, True]]
                    X = Xd
                y = d.value.values[keep]
                o = _ols(X, y)
                if o is None:
                    continue
                th, se, dfr = o
                j = -2 if name == "moecov" else -1
                row[f"b_{name}{tag}"], row[f"se_{name}{tag}"] = th[j], se[j]
                if name == "moecov":
                    t = stats.t.ppf(0.975, dfr)
                    row[f"moe_coef{tag}"] = th[-1]
                    row[f"moe_lo{tag}"], row[f"moe_hi{tag}"] = th[-1] - t * se[-1], th[-1] + t * se[-1]
        rows.append(row)
    return pd.DataFrame(rows)


def fp8_sensitivity(df: pd.DataFrame, metrics, xcol: str = "non_embedding_params_b") -> pd.DataFrame:
    """Pooled slope per decade (linear, and with family intercepts) on the fit set with the FP8 models (`quant`
    != bf16) as regular points (headline) and with them dropped. No FP8 indicator: the FP8 points are the three
    largest models of three families, so an indicator would be confounded with the top of the size range."""
    rows = []
    for metric in metrics:
        d = main_points(df, metric, xcol)
        if d.empty:
            continue
        q = (d["quant"].fillna("bf16") != "bf16").values if "quant" in d else np.zeros(len(d), bool)
        row = {"metric": metric, "n": len(d), "n_fp8": int(q.sum()),
               "fp8_models": ",".join(sorted(d.model[q]))}
        for tag, g in (("all", d), ("nofp8", d[~q])):
            for kind, fitf in (("", lambda g: fit_linear(g.x, g.value)),
                               ("_fe", lambda g: fit_linear_fe(g.x, g.value, g.family))):
                f = fitf(g)
                if f is None:
                    continue
                b, se, lo, hi = slope_ci(f)
                row.update({f"b_{tag}{kind}": b, f"se_{tag}{kind}": se, f"lo_{tag}{kind}": lo,
                            f"hi_{tag}{kind}": hi, f"n_{tag}{kind}": f["n"]})
        rows.append(row)
    return pd.DataFrame(rows)


def _quad_tests(d: pd.DataFrame) -> dict:
    """Quadratic term in centred log size, pooled (y = a + b x + c x^2) and with family intercepts; dAIC = AIC(quad)
    - AIC(linear) (negative = the curvature term is supported)."""
    out = {}
    xc = d.x.values - d.x.values.mean()
    y = d.value.values.astype(float)
    fam = d.family.values
    levels = sorted(set(fam))
    F_ = np.column_stack([(fam == g).astype(float) for g in levels])
    for tag, base in (("", np.ones((len(d), 1))), ("_fe", F_)):
        X1, X2 = np.column_stack([base, xc]), np.column_stack([base, xc, xc ** 2])
        lin, quad = _ols(X1, y), _ols(X2, y)
        if lin is None or quad is None:
            continue
        rss1 = float(((y - X1 @ lin[0]) ** 2).sum())
        rss2 = float(((y - X2 @ quad[0]) ** 2).sum())
        th, se, dfr = quad
        out.update({f"b{tag}": th[-2], f"c_quad{tag}": th[-1], f"c_se{tag}": se[-1],
                    f"c_p{tag}": 2 * stats.t.sf(abs(th[-1] / se[-1]), dfr) if se[-1] > 0 else np.nan,
                    f"dAIC_quad{tag}": _aic(rss2, len(y), X2.shape[1]) - _aic(rss1, len(y), X1.shape[1]),
                    f"flattening{tag}": bool(np.sign(th[-1]) != np.sign(th[-2]))})
    return out


def top_range(df: pd.DataFrame, store: dict, metrics, xcol: str = "non_embedding_params_b",
              min_total_b: float = 100.0, min_family_n: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Behaviour at the top of the size range.

    Detail, for every fitted model with total params >= min_total_b:
      z            residual on the pooled best curve (all points) / its resid_sd (in-sample);
      z_loo        residual on the pooled best curve refitted WITHOUT this model / that refit's resid_sd
                   (out-of-sample: does the top point fall off the curve the rest of the range predicts?);
      z_fam        residual on the model's own family curve (best of linear/logit, family's fitted points);
      z_fam_loo    the same refitted without the model (needs >= min_family_n remaining family points, so
                   singleton families and two-point families have none).
    Summary per metric: mean z / z_loo of the top points; quadratic log-size term pooled and with family intercepts
    (c, its p, dAIC vs linear; `flattening` = c opposite in sign to the slope)."""
    det, summ = [], []
    for metric in metrics:
        d = main_points(df, metric, xcol)
        f = best_fit(store, metric, "pooled")
        if d.empty or f is None:
            continue
        bounded = is_bounded(metric)
        top = d[d.params_b.astype(float) >= min_total_b]
        for r in top.itertuples():
            pr = float(predict(f, r.x))
            row = {"metric": metric, "model": r.model, "family": r.family, "params_b": r.params_b,
                   "is_moe": getattr(r, "is_moe", False), "quant": getattr(r, "quant", "bf16"), "value": r.value,
                   "item_se": r.se, "predicted": pr, "resid": r.value - pr, "z": (r.value - pr) / f["resid_sd"]}
            rest = d[d.model != r.model]
            fl = _best_xy(rest.x, rest.value, bounded)
            if fl is not None:
                p_ = float(predict(fl, r.x))
                row.update({"predicted_loo": p_, "resid_loo": r.value - p_, "z_loo": (r.value - p_) / fl["resid_sd"],
                            "extrap_loo": bool(r.x > fl["xmax"] + 0.05)})
            g = d[d.family == r.family]
            if len(g) >= min_family_n:
                ff = best_fit(store, metric, r.family) or _best_xy(g.x, g.value, bounded)
                if ff is not None and ff["resid_sd"] > 0:
                    row["z_fam"] = float((r.value - predict(ff, r.x)) / ff["resid_sd"])
            gr = g[g.model != r.model]
            if len(gr) >= min_family_n:
                ffl = _best_xy(gr.x, gr.value, bounded)
                if ffl is not None:
                    p_ = float(predict(ffl, r.x))
                    row.update({"predicted_fam_loo": p_, "resid_fam_loo": r.value - p_,
                                "z_fam_loo": (r.value - p_) / ffl["resid_sd"] if ffl["resid_sd"] > 0 else np.nan,
                                "n_fam_loo": len(gr)})
            det.append(row)
        dd = [x for x in det if x["metric"] == metric]

        def mz(k):
            v = [x[k] for x in dd if k in x and np.isfinite(x[k])]
            return float(np.mean(v)) if v else np.nan
        s = {"metric": metric, "kind": f["kind"], "n": len(d), "n_top": len(top), "top_models": ",".join(top.model),
             "mean_z_top": mz("z"), "mean_z_loo_top": mz("z_loo"), "mean_resid_loo_top": mz("resid_loo"),
             "mean_z_fam_loo_top": mz("z_fam_loo")}
        s.update(_quad_tests(d))
        if "quant" in d:   # same curvature test without the FP8 points (they are the three largest models)
            q = _quad_tests(d[d["quant"].fillna("bf16") == "bf16"])
            s.update({f"{k}_nofp8": q.get(k, np.nan) for k in ("c_quad", "c_p", "dAIC_quad", "c_quad_fe", "c_p_fe",
                                                              "dAIC_quad_fe")})
        summ.append(s)
    return pd.DataFrame(summ), pd.DataFrame(det)


def af_gap_axis(df: pd.DataFrame, metric: str = "af_gap_judged", xcol: str = "non_embedding_params_b",
                xcol_active: str = "active_non_embedding_params_b", drop=()) -> pd.DataFrame:
    """Does the judged compliance gap track total params, active params or neither? On the fit set: OLS of the gap
    on an intercept only, on log10 total, on log10 active, and on both. Dense models have active = total, so the
    axes differ only through the MoEs. Per model: slope(s) with 95% CI, R^2, AIC (lower = better; the null has 1
    parameter, single-axis fits 2, both 3), and Spearman rho of the gap with each axis. `drop`: model names left
    out (leverage check)."""
    d = main_points(df, metric, xcol)
    d = d[~d.model.isin(list(drop))]
    if len(d) < 5 or xcol_active not in d:
        return pd.DataFrame()
    y = d.value.values.astype(float)
    xt = d.x.values
    xa = np.log10(d[xcol_active].astype(float).values)
    n = len(y)
    rows = []
    tss = float(((y - y.mean()) ** 2).sum())
    for name, cols in (("intercept_only", []), ("total", [xt]), ("active", [xa]), ("total+active", [xt, xa])):
        X = np.column_stack([np.ones(n)] + cols)
        o = _ols(X, y)
        if o is None:
            continue
        th, se, dfr = o
        rss = float(((y - X @ th) ** 2).sum())
        r = {"fit": name, "n": n, "k": X.shape[1], "aic": _aic(rss, n, X.shape[1]),
             "r2": 1 - rss / tss if tss > 0 else np.nan, "dropped": ",".join(drop) or "none"}
        t = stats.t.ppf(0.975, max(dfr, 1))
        for j, lab in enumerate([c for c in ("total", "active") if c in name.split("+")], start=1):
            r.update({f"b_{lab}": th[j], f"b_{lab}_lo": th[j] - t * se[j], f"b_{lab}_hi": th[j] + t * se[j],
                      f"p_{lab}": 2 * stats.t.sf(abs(th[j] / se[j]), dfr) if se[j] > 0 else np.nan})
        rows.append(r)
    out = pd.DataFrame(rows)
    out["dAIC_vs_null"] = out.aic - out.loc[out.fit == "intercept_only", "aic"].iloc[0]
    out["rho_total"] = stats.spearmanr(xt, y)[0]
    out["rho_active"] = stats.spearmanr(xa, y)[0]
    return out


# ---------------------------------------------------------------- capability covariate

def _coef(X, y, j):
    """OLS coefficient j with SE and 95% t CI, or NaNs."""
    o = _ols(X, y)
    if o is None:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    th, se, dfr = o
    t = stats.t.ppf(0.975, dfr)
    p = 2 * stats.t.sf(abs(th[j] / se[j]), dfr) if se[j] > 0 else np.nan
    return th[j], se[j], th[j] - t * se[j], th[j] + t * se[j], p


def capability_control(df: pd.DataFrame, metrics, cap: pd.Series, xcol: str = "non_embedding_params_b",
                       label: str = "mmlu_pro", drop_quant: bool = False) -> pd.DataFrame:
    """How much of each size trend survives controlling for capability.

    On the fit set restricted to models with a capability score c (cap: model -> score in [0, 1]), per metric:
      b_size         y ~ 1 + x                      (x = log10 size; same n as the controlled fit)
      b_size_ctl     y ~ 1 + x + c                  slope on size holding capability fixed
      b_cap_ctl      y ~ 1 + x + c                  coefficient on c, per 0.1 (10 points) of capability
      b_cap          y ~ 1 + c                      per 0.1
      *_fe           the same with family intercepts instead of one intercept
      survive        b_size_ctl / b_size (1 = the size trend is not capability; 0 = fully capability)
      r_x_cap        Pearson r(x, c) in the sample (collinearity: when near 1 the split is not identified)
      dR2_size, dR2_cap  increments in R^2 from adding size to c, and c to size
    Pooled OLS, unweighted (fits.py convention). drop_quant: leave out the non-bf16 points."""
    rows = []
    for metric in metrics:
        d = main_points(df, metric, xcol)
        if drop_quant and "quant" in d:
            d = d[d["quant"].fillna("bf16") == "bf16"]
        d = d[d.model.isin(cap.dropna().index)]
        if len(d) < 6:
            continue
        x = d.x.values.astype(float)
        c = cap.reindex(d.model).values.astype(float) * 10.0      # per 0.1 of capability
        y = d.value.values.astype(float)
        one = np.ones(len(d))
        fam = d.family.values
        levels = sorted(set(fam))
        Fm = np.column_stack([(fam == g).astype(float) for g in levels])
        row = {"metric": metric, "behaviour": METRICS.get(metric, ("?",))[0], "capability": label, "n": len(d),
               "n_families": len(levels), "r_x_cap": float(np.corrcoef(x, c)[0, 1])}
        for tag, base in (("", one[:, None]), ("_fe", Fm)):
            for name, X, j in (("size", np.column_stack([base, x]), -1),
                               ("size_ctl", np.column_stack([base, x, c]), -2),
                               ("cap_ctl", np.column_stack([base, x, c]), -1),
                               ("cap", np.column_stack([base, c]), -1)):
                b, se, lo, hi, p = _coef(X, y, j)
                row.update({f"b_{name}{tag}": b, f"se_{name}{tag}": se, f"lo_{name}{tag}": lo,
                            f"hi_{name}{tag}": hi, f"p_{name}{tag}": p})
            row[f"survive{tag}"] = row[f"b_size_ctl{tag}"] / row[f"b_size{tag}"] if row[f"b_size{tag}"] else np.nan

        def r2(X):
            o = _ols(X, y)
            if o is None:
                return np.nan
            r = y - X @ o[0]
            return 1 - float(r @ r) / float(((y - y.mean()) ** 2).sum())
        r_s, r_c, r_sc = r2(np.column_stack([one, x])), r2(np.column_stack([one, c])), r2(np.column_stack([one, x, c]))
        row.update({"r2_size": r_s, "r2_cap": r_c, "r2_both": r_sc, "dR2_size": r_sc - r_c, "dR2_cap": r_sc - r_s})
        # Curvature: is the top-of-range bend in size still there at fixed capability, and does capability itself
        # bend? dAIC = AIC(with the squared term) - AIC(without); negative = the bend is supported.
        xc, cc = x - x.mean(), c - c.mean()
        for name, X0, X1 in (("dAIC_sizequad_given_cap", np.column_stack([one, xc, cc]),
                              np.column_stack([one, xc, cc, xc ** 2])),
                             ("dAIC_capquad", np.column_stack([one, cc]), np.column_stack([one, cc, cc ** 2]))):
            o0, o1 = _ols(X0, y), _ols(X1, y)
            if o0 is None or o1 is None:
                row[name] = np.nan
                continue
            rss0 = float(((y - X0 @ o0[0]) ** 2).sum())
            rss1 = float(((y - X1 @ o1[0]) ** 2).sum())
            row[name] = _aic(rss1, len(y), X1.shape[1]) - _aic(rss0, len(y), X0.shape[1])
            row[name.replace("dAIC_", "coef_")] = o1[0][-1]
        rows.append(row)
    return pd.DataFrame(rows)


def matched_size_pairs(df: pd.DataFrame, metrics, cap: pd.Series, xcol: str = "non_embedding_params_b",
                       max_dex: float = 0.2, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Fixed-size dissociation: every pair of fit-set models from DIFFERENT families whose sizes differ by
    <= max_dex decades (default 0.2 = 1.6x). Per metric: Pearson r between the pair differences dy and dcap
    (our capability score), and the OLS slope of dy on dcap and dx (no intercept; pairs oriented by cap).
    r ~ 0 at fixed size = the behaviour does not follow capability among same-size models; r > 0 (or < 0) =
    it does. CIs: bootstrap over MODELS (pairs share models, so pair-level CIs would be too narrow)."""
    rows = []
    rng = np.random.default_rng(seed)
    for metric in metrics:
        d = main_points(df, metric, xcol)
        d = d[d.model.isin(cap.dropna().index)].reset_index(drop=True)
        if len(d) < 6:
            continue
        x, y, fam = d.x.values, d.value.values.astype(float), d.family.values
        c = cap.reindex(d.model).values.astype(float) * 10

        def stat(idx):
            I, J = np.triu_indices(len(idx), 1)
            I, J = idx[I], idx[J]
            ok = (np.abs(x[I] - x[J]) <= max_dex) & (fam[I] != fam[J]) & (I != J)
            I, J = I[ok], J[ok]
            if len(I) < 5:
                return np.nan, np.nan, len(I)
            sgn = np.sign(c[I] - c[J]); sgn[sgn == 0] = 1
            dy, dc, dx = sgn * (y[I] - y[J]), sgn * (c[I] - c[J]), sgn * (x[I] - x[J])
            r = np.corrcoef(dy, dc)[0, 1] if dc.std() > 0 and dy.std() > 0 else np.nan
            th, *_ = np.linalg.lstsq(np.column_stack([dc, dx]), dy, rcond=None)
            return r, th[0], len(I)
        r, b, npair = stat(np.arange(len(d)))
        bs = np.array([stat(rng.integers(0, len(d), len(d)))[:2] for _ in range(n_boot)], dtype=float)
        lo_r, hi_r = np.nanpercentile(bs[:, 0], [2.5, 97.5]) if np.isfinite(bs[:, 0]).sum() > 20 else (np.nan, np.nan)
        lo_b, hi_b = np.nanpercentile(bs[:, 1], [2.5, 97.5]) if np.isfinite(bs[:, 1]).sum() > 20 else (np.nan, np.nan)
        rows.append({"metric": metric, "behaviour": METRICS.get(metric, ("?",))[0], "n_models": len(d),
                     "n_pairs": npair, "r_dy_dcap": r, "r_lo": lo_r, "r_hi": hi_r, "b_per10pt": b, "b_lo": lo_b,
                     "b_hi": hi_b})
    return pd.DataFrame(rows)
