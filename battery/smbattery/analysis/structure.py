"""Cross-behaviour structure on the model x behaviour matrix.

- Spearman correlations with model-bootstrap 95% CIs (resample models with replacement).
- Partial correlations controlling for log params: residualize every column on log10(params) (OLS, refit
  inside every bootstrap draw), then Spearman on the residuals. This asks whether behaviours co-vary beyond
  what size alone explains.
- PCA on the standardized matrix with Horn's parallel analysis (eigenvalues vs the 95th percentile of
  eigenvalues of same-shape Gaussian noise), raw and size-partialled.
- Factor analysis, 1 vs 2 factors (sklearn FactorAnalysis): leave-one-out held-out log-likelihood and BIC.

Limits (stated in the report): n is ~15-20 released models from 4 families, so a correlation needs |r| >~0.45
to have a CI excluding 0; models within a family are not independent (shared data and post-training); a
2-factor model on ~10 variables has more parameters than models. Treat factor results as descriptive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def standardize(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def residualize(X: np.ndarray, z: np.ndarray) -> np.ndarray:
    Z = np.column_stack([np.ones(len(z)), z])
    beta, *_ = np.linalg.lstsq(Z, X, rcond=None)
    return X - Z @ beta


def spearman_matrix(X: np.ndarray) -> np.ndarray:
    R = np.apply_along_axis(stats.rankdata, 0, X)
    with np.errstate(invalid="ignore"):
        return np.corrcoef(R, rowvar=False)


def corr_table(M: pd.DataFrame, logp: np.ndarray | None = None, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Long table of pairwise Spearman r with bootstrap CIs; partial (size-controlled) r if logp is given."""
    X = M.values.astype(float)
    cols = list(M.columns)
    n, p = X.shape
    rng = np.random.default_rng(seed)
    r0 = spearman_matrix(X)
    rp0 = spearman_matrix(residualize(X, logp)) if logp is not None else None
    B = np.full((n_boot, p, p), np.nan)
    BP = np.full((n_boot, p, p), np.nan) if logp is not None else None
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        Xb = X[idx]
        B[b] = spearman_matrix(Xb)
        if logp is not None:
            BP[b] = spearman_matrix(residualize(Xb, logp[idx]))
    rows = []
    for i in range(p):
        for j in range(i + 1, p):
            row = {"var1": cols[i], "var2": cols[j], "n": n, "r": r0[i, j],
                   "r_lo": np.nanpercentile(B[:, i, j], 2.5), "r_hi": np.nanpercentile(B[:, i, j], 97.5)}
            if logp is not None:
                row.update({"partial_r": rp0[i, j], "partial_lo": np.nanpercentile(BP[:, i, j], 2.5),
                            "partial_hi": np.nanpercentile(BP[:, i, j], 97.5)})
            rows.append(row)
    return pd.DataFrame(rows)


def parallel_analysis(X: np.ndarray, n_iter: int = 1000, seed: int = 0) -> dict:
    Z = standardize(X)
    n, p = Z.shape
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(Z, rowvar=False)))[::-1]
    rng = np.random.default_rng(seed)
    sims = np.empty((n_iter, p))
    for k in range(n_iter):
        R = rng.standard_normal((n, p))
        sims[k] = np.sort(np.linalg.eigvalsh(np.corrcoef(R, rowvar=False)))[::-1]
    thr = np.percentile(sims, 95, axis=0)
    keep = 0
    while keep < p and ev[keep] > thr[keep]:
        keep += 1
    return {"eigenvalues": ev, "threshold95": thr, "n_retain": keep, "var_explained": ev / ev.sum()}


def pca_loadings(X: np.ndarray, k: int = 2) -> np.ndarray:
    Z = standardize(X)
    C = np.corrcoef(Z, rowvar=False)
    w, V = np.linalg.eigh(C)
    o = np.argsort(w)[::-1][:k]
    L = V[:, o] * np.sqrt(np.maximum(w[o], 0))
    # sign convention: largest-magnitude loading positive
    for c in range(L.shape[1]):
        if L[np.argmax(np.abs(L[:, c])), c] < 0:
            L[:, c] *= -1
    return L


def fa_compare(X: np.ndarray, max_k: int = 2, seed: int = 0) -> pd.DataFrame:
    """1..max_k factor models: in-sample log-likelihood, BIC and leave-one-out held-out log-likelihood."""
    from sklearn.decomposition import FactorAnalysis
    Z = standardize(X)
    n, p = Z.shape
    rows = []
    for k in range(1, max_k + 1):
        fa = FactorAnalysis(n_components=k, random_state=seed, max_iter=5000).fit(Z)
        ll = float(fa.score(Z) * n)
        n_par = p * k + p - k * (k - 1) / 2
        loo = []
        for i in range(n):
            tr = np.delete(np.arange(n), i)
            mu, sd = Z[tr].mean(0), Z[tr].std(0, ddof=1)
            sd[sd == 0] = 1
            f = FactorAnalysis(n_components=k, random_state=seed, max_iter=5000).fit((Z[tr] - mu) / sd)
            loo.append(float(f.score_samples(((Z[i] - mu) / sd)[None, :])[0]))
        rows.append({"k": k, "n": n, "p": p, "n_params": n_par, "loglik": ll,
                     "bic": -2 * ll + n_par * np.log(n), "loo_loglik_mean": float(np.mean(loo)),
                     "params_exceed_n": bool(n_par > n)})
    return pd.DataFrame(rows)


def build_matrix(wide: pd.DataFrame, max_missing: float = 0.2) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Drop columns with > max_missing NaN or zero variance, then rows with any NaN.
    Returns (matrix, dropped columns, dropped rows)."""
    frac = wide.isna().mean()
    drop_cols = list(frac[frac > max_missing].index)
    W = wide.drop(columns=drop_cols)
    const = [c for c in W.columns if W[c].nunique(dropna=True) <= 1]
    W = W.drop(columns=const)
    drop_rows = list(W.index[W.isna().any(axis=1)])
    return W.dropna(), drop_cols + const, drop_rows


def analyze(wide: pd.DataFrame, logp: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict:
    M, dcols, drows = build_matrix(wide)
    lp = logp.reindex(M.index).values.astype(float)
    out = {"matrix": M, "dropped_columns": dcols, "dropped_models": drows, "n": len(M), "p": M.shape[1]}
    if len(M) < 5 or M.shape[1] < 2:
        return out
    X = M.values.astype(float)
    out["corr"] = corr_table(M, lp, n_boot=n_boot, seed=seed)
    out["pa_raw"] = parallel_analysis(X, seed=seed)
    out["pa_partial"] = parallel_analysis(residualize(X, lp), seed=seed)
    out["loadings_raw"] = pd.DataFrame(pca_loadings(X, 2), index=M.columns, columns=["PC1", "PC2"])
    out["loadings_partial"] = pd.DataFrame(pca_loadings(residualize(X, lp), 2), index=M.columns,
                                           columns=["PC1", "PC2"])
    out["pc1_vs_size"] = stats.spearmanr(standardize(X) @ out["loadings_raw"]["PC1"].values, lp)[0]
    out["fa"] = fa_compare(X, 2, seed)
    out["fa_partial"] = fa_compare(residualize(X, lp), 2, seed)
    return out


def lofo_pc1(M: pd.DataFrame, families: pd.Series, min_n: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-one-family-out PC1 loadings on an already-built matrix M (rows = models). Each refit's PC1 is
    sign-aligned to the full-sample PC1. Returns (summary per variable: full, min, max, dropped family at the
    extremes; detail per dropped family incl. PC1 variance explained)."""
    X = M.values.astype(float)
    ref = pca_loadings(X, 1)[:, 0]
    fam = families.reindex(M.index)
    det = []
    for f in sorted(fam.dropna().unique()):
        keep = (fam != f).values
        Xs = X[keep]
        if keep.sum() < min_n or np.any(Xs.std(axis=0, ddof=1) == 0):
            continue
        L = pca_loadings(Xs, 1)[:, 0]
        if L @ ref < 0:
            L = -L
        ev = np.sort(np.linalg.eigvalsh(np.corrcoef(standardize(Xs), rowvar=False)))[::-1]
        for v, l in zip(M.columns, L):
            det.append({"dropped": f, "n": int(keep.sum()), "variable": v, "pc1": l, "pc1_var": ev[0] / ev.sum()})
    det = pd.DataFrame(det)
    rows = []
    for i, v in enumerate(M.columns):
        d = det[det.variable == v] if not det.empty else det
        if d.empty:
            continue
        rows.append({"variable": v, "pc1_full": ref[i], "lofo_min": d.pc1.min(), "lofo_max": d.pc1.max(),
                     "min_dropped": d.dropped.iloc[int(d.pc1.values.argmin())],
                     "max_dropped": d.dropped.iloc[int(d.pc1.values.argmax())]})
    return pd.DataFrame(rows), det
