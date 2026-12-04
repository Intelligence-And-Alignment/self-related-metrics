"""Exploratory: does model family explain headline-metric variance beyond size and capability? CPU only.

Question. Do families have their own self-regarding dispositions, or is a family's position on each metric
what its sizes and general capability predict? Per headline metric (collect.pick_headlines, the same 12 as
headline_matrix.csv), on the fit set `is_main`, from tables/tidy.csv and mmlu_pro.csv.

Variance split (sequential / Type I sums of squares, OLS), blocks entered in this order:
  size        R2(y ~ 1 + x)                                   x = log10 non-embedding params (pipeline default)
  capability  R2(y ~ 1 + x + c) - R2(y ~ 1 + x)               c = our MMLU-Pro accuracy (capability_series)
  family      R2(y ~ 1 + x + c + family) - R2(y ~ 1 + x + c)   family as fixed-effect dummies
  residual    1 - R2(full)                                    within-family deviation
Order-free split of the size + capability block (commonality analysis, Seibold & McPhee 1979; field
convention for collinear predictors), reported alongside and used in the figure:
  shared        R2(x) + R2(c) - R2(x + c)   variance size and capability explain jointly; not attributable
  size_unique   R2(x + c) - R2(c)           size beyond capability (= Type II / entering size last)
  cap_unique    R2(x + c) - R2(x)           capability beyond size (= the sequential `capability` block)
shared + size_unique + cap_unique = R2(x + c). `shared` < 0 is suppression: each predictor explains more once
the other is held fixed (e.g. capability above or below what size predicts matters, with the opposite sign
to the raw trend). The family block is unaffected by any of these orderings.
Capability enters before family on purpose (conservative for family): a family that is better or worse than
its size predicts gets that difference credited to capability, and only what capability does not carry is left
for family. `p_cap` = parametric F-test p for capability given size. Scope `rep2_nocap` drops c (the earlier
size-then-family split) for comparison. Also reported: family_alone = R2(y ~ family), r_x_cap = r(x, c).
`noise_frac` = mean(se^2) / var(y): the share of total variance expected from item-level sampling error alone,
a floor on the residual (NaN where SEs are missing).

Why a permutation null. The family block spends k-1 degrees of freedom on n ~ 50-60 points, so under no family
effect its expected share is already ~ (k-1)/(n-p) of the leftover variance. Two nulls for the family block:
  label shuffle  permute family labels across models (group sizes fixed), refit; the null the design names.
  Freedman-Lane  permute the residuals of the reduced model (size [+ capability]), add back its fit, refit;
                 keeps the family-size confound intact, so it checks the label shuffle's calibration when
                 families sit at different sizes (they do: only some families reach > 100B).
p = (1 + #null >= observed) / (1 + n_perm) on the family share (monotone in the partial F for a fixed design).
`excess` = observed family share minus the label-shuffle null mean: the family share beyond chance.

Singletons. A family with one model in a metric has its point fitted exactly by its dummy; that is "this model
is off the curve", not a family disposition. Primary scope `rep2` keeps families with >= 2 models for the
metric; scope `all` keeps every model (sensitivity). Scope `quad` = rep2 with a quadratic size term, so
leftover size curvature cannot be credited to capability or family.

Omnibus. The metrics with data for every rep2 model share one design, so one shuffle of the model -> family map
applies to all of them at once (keeping the metrics' correlations): statistic = mean family share over those
metrics (standardized), sidelined behaviours (collect.SIDELINED) excluded; with and without capability.
Holm-adjusted per-metric p within each scope across the headline set.

Family profile (`family_effects.csv`): per family and metric, mean residual from the size + capability fit in
units of the metric's SD, with its SE (resid SD / sqrt(n_family)); which families stand out where.

Residual PCA (`residual_pca.csv`, `residual_pca_loadings.csv`; a quasi-null). Does one factor carry the residual
variance across metrics, or is it specific to model x metric? On the omnibus metric set minus the duplicate
self-recognition variant (B6_selfrec_qc, which shares items with the B6 headline; the swap is a sensitivity row),
the residuals of each metric on the reduced model (size + capability, and size + capability + family) are
standardized and their correlation eigenvalues compared with a parallel-analysis null: each residual column
permuted independently, then re-projected onto the residual space (M = I - X X^+). The re-projection matters:
residuals live in n - rank(X) dimensions, and a plain row-permutation null understates chance eigenvalues there.
`excess` = (eigenvalue - null mean) / n_metrics: share of residual variance in that PC beyond chance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import collect as C

XCOL = "non_embedding_params_b"
# scope -> (keep singleton families, quadratic size, use capability)
SCOPES = {"rep2": (False, False, True), "rep2_nocap": (False, False, False), "all": (True, False, True),
          "quad": (False, True, True)}


# ---------------------------------------------------------------- linear algebra

def _rss(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Residual sum of squares of each column of Y on X (least squares)."""
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r = Y - X @ beta
    return (r * r).sum(axis=0)


def _dummies(groups: np.ndarray, levels) -> np.ndarray:
    """Family dummies without the first level (the intercept carries it)."""
    return np.column_stack([(groups == g).astype(float) for g in levels[1:]]) if len(levels) > 1 \
        else np.zeros((len(groups), 0))


def size_design(x: np.ndarray, quad: bool = False) -> np.ndarray:
    xc = x - x.mean()
    return np.column_stack([np.ones_like(x), xc] + ([xc ** 2] if quad else []))


def base_design(x: np.ndarray, quad: bool = False, c=None) -> np.ndarray:
    """Reduced model for the family test: size [+ capability]."""
    Xs = size_design(x, quad)
    return Xs if c is None else np.column_stack([Xs, np.asarray(c, float) - np.mean(c)])


def decompose(y, x, groups, quad: bool = False, c=None) -> dict:
    """Type I shares: size, then capability (if c given), then family; plus family alone."""
    y, x, groups = np.asarray(y, float), np.asarray(x, float), np.asarray(groups)
    levels = sorted(set(groups))
    n, k = len(y), len(levels)
    Xs, Xb = size_design(x, quad), base_design(x, quad, c)
    D = _dummies(groups, levels)
    tss = float(((y - y.mean()) ** 2).sum())
    rss_s = float(_rss(Xs, y[:, None])[0])
    rss_b = float(_rss(Xb, y[:, None])[0])
    rss_f = float(_rss(np.column_stack([np.ones(n), D]), y[:, None])[0])
    Xfull = np.column_stack([Xb, D])
    rank = np.linalg.matrix_rank(Xfull)
    rss_full = float(_rss(Xfull, y[:, None])[0])
    df_fam, df_res = rank - Xb.shape[1], n - rank
    F = ((rss_b - rss_full) / df_fam) / (rss_full / df_res) if df_fam > 0 and df_res > 0 and rss_full > 0 else np.nan
    out = {"n": n, "n_families": k, "df_family": df_fam, "df_resid": df_res,
           "size": 1 - rss_s / tss, "capability": (rss_s - rss_b) / tss, "family": (rss_b - rss_full) / tss,
           "residual": rss_full / tss, "family_alone": 1 - rss_f / tss, "F": F,
           "p_cap": np.nan, "b_cap_per10": np.nan, "r_x_cap": np.nan}
    # Commonality (order-free) split of R2(size + capability); without c everything is size_unique.
    out.update(size_unique=out["size"], cap_unique=0.0, shared=0.0, cap_alone=np.nan)
    if c is not None:
        cc = np.asarray(c, float)
        r2_c = 1 - float(_rss(np.column_stack([np.ones(n), cc - cc.mean()]), y[:, None])[0]) / tss
        r2_b = 1 - rss_b / tss
        out.update(cap_alone=r2_c, size_unique=r2_b - r2_c, cap_unique=r2_b - out["size"],
                   shared=out["size"] + r2_c - r2_b)
        dfb = n - Xb.shape[1]
        Fc = (rss_s - rss_b) / (rss_b / dfb)
        beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
        out.update(p_cap=float(stats.f.sf(Fc, 1, dfb)), b_cap_per10=float(beta[-1] * 0.1),
                   r_x_cap=float(np.corrcoef(x, c)[0, 1]))
    return out


def _perm_groups(groups: np.ndarray, n_perm: int, rng) -> np.ndarray:
    return np.stack([rng.permutation(groups) for _ in range(n_perm)])


def label_null(y, x, groups, perms: np.ndarray, quad: bool = False, c=None) -> np.ndarray:
    """Family share under each permuted labelling (rows of `perms`)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    Xb = base_design(x, quad, c)
    levels = sorted(set(groups))
    tss = float(((y - y.mean()) ** 2).sum())
    rss_b = float(_rss(Xb, y[:, None])[0])
    out = np.empty(len(perms))
    for i, g in enumerate(perms):
        out[i] = (rss_b - float(_rss(np.column_stack([Xb, _dummies(g, levels)]), y[:, None])[0])) / tss
    return out


def freedman_lane_null(y, x, groups, n_perm: int, rng, quad: bool = False, c=None) -> np.ndarray:
    """Family share with residuals of the reduced fit permuted (Freedman & Lane 1983); design fixed."""
    y, x, groups = np.asarray(y, float), np.asarray(x, float), np.asarray(groups)
    Xb = base_design(x, quad, c)
    beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    fit, e = Xb @ beta, y - Xb @ beta
    Y = fit[:, None] + np.stack([rng.permutation(e) for _ in range(n_perm)], axis=1)
    Xfull = np.column_stack([Xb, _dummies(groups, sorted(set(groups)))])
    tss = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    return (_rss(Xb, Y) - _rss(Xfull, Y)) / tss


def _p(obs: float, null: np.ndarray) -> float:
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))


def holm(p: pd.Series) -> pd.Series:
    p = p.astype(float)
    ok = p.dropna().sort_values()
    m = len(ok)
    adj = np.minimum(1, np.maximum.accumulate([(m - i) * v for i, v in enumerate(ok.values)]))
    return pd.Series(adj, index=ok.index).reindex(p.index)


# ---------------------------------------------------------------- data

def load_capability(path: Path | None = None) -> pd.Series:
    """model -> our MMLU-Pro accuracy, model points only (as pipeline.run feeds capability_control)."""
    p = Path(path or C.ROOT / "results" / "analysis" / "mmlu_pro.csv")
    m = pd.read_csv(p)
    if "role" in m:
        m = m[m.role == "model point"]
    return C.capability_series(m)


def metric_frame(df: pd.DataFrame, metric: str, keep_singletons: bool = False, cap: pd.Series | None = None,
                 xcol: str = XCOL) -> pd.DataFrame:
    d = df[(df.metric == metric) & (df.is_main == True) & df.value.notna() & df[xcol].notna()]  # noqa: E712
    d = d.drop_duplicates("model")[["model", "family", "value", "se", xcol]].copy()
    d["x"] = np.log10(d[xcol].astype(float))
    if cap is not None:
        d["cap"] = cap.reindex(d.model).values.astype(float)
        d = d[d.cap.notna()]
    if not keep_singletons:
        cnt = d.family.value_counts()
        d = d[d.family.isin(cnt[cnt >= 2].index)]
    return d.sort_values("model").reset_index(drop=True)


def family_effects(df: pd.DataFrame, heads: dict, cap: pd.Series, xcol: str = XCOL) -> pd.DataFrame:
    rows = []
    for beh, m in heads.items():
        d = metric_frame(df, m, True, cap, xcol)
        if len(d) < 5:
            continue
        Xb = base_design(d.x.values, c=d.cap.values)
        beta, *_ = np.linalg.lstsq(Xb, d.value.values, rcond=None)
        d["resid"] = d.value.values - Xb @ beta
        sd_y, sd_r = d.value.std(ddof=1), d.resid.std(ddof=1)
        for fam, g in d.groupby("family"):
            rows.append({"behaviour": beh, "metric": m, "family": fam, "n": len(g),
                         "mean_resid": g.resid.mean(), "z": g.resid.mean() / sd_y,
                         "se_z": sd_r / np.sqrt(len(g)) / sd_y, "models": ";".join(g.model)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- run

def run(tidy: Path | None = None, out: Path | None = None, n_perm: int = 5000, seed: int = 0,
        xcol: str = XCOL, figures: bool = True, mmlu: Path | None = None) -> dict:
    tidy = Path(tidy or C.ROOT / "results" / "analysis" / "tidy.csv")
    out = Path(out or C.ROOT / "results" / "analysis" / "family_variance")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(tidy)
    cap = load_capability(mmlu or tidy.parent / "mmlu_pro.csv")
    heads = C.pick_headlines(df)
    rng = np.random.default_rng(seed)

    rows = []
    for scope, (keep1, quad, use_cap) in SCOPES.items():
        for beh, m in heads.items():
            # same model set with and without capability, so rep2 vs rep2_nocap differ only by the c block
            d = metric_frame(df, m, keep1, cap, xcol)
            if len(d) < 6 or d.family.nunique() < 2:
                continue
            y, x, g = d.value.values, d.x.values, d.family.values
            c = d.cap.values if use_cap else None
            r = decompose(y, x, g, quad, c)
            ln = label_null(y, x, g, _perm_groups(g, n_perm, rng), quad, c)
            fl = freedman_lane_null(y, x, g, n_perm, rng, quad, c)
            se = d.se.values.astype(float)
            noise = float(np.nanmean(se ** 2) / np.var(y, ddof=1)) if np.isfinite(se).any() else np.nan
            rows.append({"scope": scope, "behaviour": beh, "metric": m, "sidelined": beh in C.SIDELINED, **r,
                         "null_mean": ln.mean(), "null_q95": np.quantile(ln, 0.95),
                         "excess": r["family"] - ln.mean(),
                         "p_label": _p(r["family"], ln), "p_fl": _p(r["family"], fl),
                         "noise_frac": noise, "families": ";".join(sorted(set(g)))})
    res = pd.DataFrame(rows)
    for scope in res.scope.unique():
        s = res.scope == scope
        res.loc[s, "p_label_holm"] = holm(res.loc[s, "p_label"]).values
        res.loc[s, "p_fl_holm"] = holm(res.loc[s, "p_fl"]).values
    res.to_csv(out / "variance_split.csv", index=False)

    omni = pd.concat([omnibus(df, heads, n_perm, rng, cap, use_cap=u, xcol=xcol) for u in (True, False)],
                     ignore_index=True)
    omni.to_csv(out / "omnibus.csv", index=False)
    fe = family_effects(df, heads, cap, xcol)
    fe.to_csv(out / "family_effects.csv", index=False)
    rp, rl = residual_pca(df, heads, cap, n_perm, rng, xcol)
    rp.to_csv(out / "residual_pca.csv", index=False)
    rl.to_csv(out / "residual_pca_loadings.csv", index=False)
    if figures:
        save_figures(res, fe, out)
    (out / "README.md").write_text(report(res, omni, fe, rp, rl), encoding="utf-8")
    return {"out": out, "split": res, "omnibus": omni, "effects": fe, "rpca": rp, "rpca_loadings": rl}


def _common_frames(df, heads, cap, xcol=XCOL, exclude=()):
    """rep2 frames of the non-sidelined metrics that share the most common model set."""
    frames = {m: metric_frame(df, m, False, cap, xcol) for b, m in heads.items()
              if b not in C.SIDELINED and b not in exclude}
    sets = {m: frozenset(d.model) for m, d in frames.items()}
    common = max(set(sets.values()), key=lambda s: (sum(v == s for v in sets.values()), len(s)))
    return {m: d for m, d in frames.items() if sets[m] == common}


RPCA_DROP = {"primary": ("B6_selfrec_qc",), "swap_selfrec": ("B6_selfrec",)}


def residual_pca(df: pd.DataFrame, heads: dict, cap: pd.Series, n_perm: int, rng, xcol: str = XCOL,
                 n_pc: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, loads = [], []
    for variant, drop in RPCA_DROP.items():
        frames = _common_frames(df, heads, cap, xcol, exclude=drop)
        ms = list(frames)
        if len(ms) < 3:
            continue
        d0 = frames[ms[0]]
        x, g, c = d0.x.values, d0.family.values, d0.cap.values
        Y = np.column_stack([frames[m].set_index("model").loc[d0.model, "value"].values for m in ms])
        Xb = base_design(x, c=c)
        for red, X in (("size + capability", Xb),
                       ("size + capability + family", np.column_stack([Xb, _dummies(g, sorted(set(g)))]))):
            M = np.eye(len(Y)) - X @ np.linalg.pinv(X)
            R = M @ Y
            Z = (R - R.mean(0)) / R.std(0, ddof=1)
            w, V = np.linalg.eigh(np.corrcoef(Z.T))
            w, V = w[::-1], V[:, ::-1]
            null = np.array([np.linalg.eigvalsh(np.corrcoef((M @ np.column_stack(
                [rng.permutation(z) for z in Z.T])).T))[::-1] for _ in range(n_perm)])
            k = len(ms)
            for i in range(min(n_pc, k)):
                rows.append({"variant": variant, "reduced_model": red, "pc": i + 1, "n_models": len(Y),
                             "n_metrics": k, "resid_df": len(Y) - np.linalg.matrix_rank(X),
                             "eigenvalue": w[i], "share": w[i] / k, "null_mean": null[:, i].mean(),
                             "null_q95": np.quantile(null[:, i], 0.95), "excess": (w[i] - null[:, i].mean()) / k,
                             "p": _p(w[i], null[:, i]), "metrics": ";".join(ms)})
                v = V[:, i] * np.sign(V[np.argmax(np.abs(V[:, i])), i])   # largest loading positive
                loads += [{"variant": variant, "reduced_model": red, "pc": i + 1, "metric": m,
                           "loading": float(v[j] * np.sqrt(w[i]))} for j, m in enumerate(ms)]
    return pd.DataFrame(rows), pd.DataFrame(loads)


def omnibus(df: pd.DataFrame, heads: dict, n_perm: int, rng, cap: pd.Series, use_cap: bool = True,
            xcol: str = XCOL) -> pd.DataFrame:
    """Joint label shuffle across the metrics that share one rep2 model set (sidelined excluded)."""
    frames = _common_frames(df, heads, cap, xcol)
    ms = list(frames)
    d0 = frames[ms[0]]
    x, g = d0.x.values, d0.family.values
    Y = np.column_stack([frames[m].set_index("model").loc[d0.model, "value"].values for m in ms])
    Ys = (Y - Y.mean(0)) / Y.std(0, ddof=1)
    levels = sorted(set(g))
    Xb = base_design(x, c=d0.cap.values if use_cap else None)
    rss_b = _rss(Xb, Ys)
    tss = (Ys ** 2).sum(0)

    def stat(gg):
        return float(((rss_b - _rss(np.column_stack([Xb, _dummies(gg, levels)]), Ys)) / tss).mean())

    obs = stat(g)
    null = np.array([stat(p) for p in _perm_groups(g, n_perm, rng)])
    return pd.DataFrame([{"reduced_model": "size + capability" if use_cap else "size", "metrics": ";".join(ms),
                          "n_metrics": len(ms), "n_models": len(g), "n_families": len(levels),
                          "mean_family": obs, "null_mean": null.mean(), "null_q95": np.quantile(null, 0.95),
                          "excess": obs - null.mean(), "p_label": _p(obs, null)}])


# ---------------------------------------------------------------- output

COL_SHARED, COL_SIZE, COL_CAP, COL_FAM, COL_RES, INK2 = ("#6250d6", "#2a78d6", "#1baf7a", "#eb6834", "#d9d8d3",
                                                   "#52514e")


def save_figures(res: pd.DataFrame, fe: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    r = res[res.scope == "rep2"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.44 * len(r) + 1.9))
    yy = np.arange(len(r))
    sh = r["shared"].values
    neg = np.minimum(sh, 0)
    if (neg < 0).any():   # suppression: negative shared drawn left of zero, hatched
        ax.barh(yy, neg, color="#fcfcfb", edgecolor=COL_SHARED, hatch="////", height=0.62, linewidth=0.8,
                label="shared < 0 (suppression)")
    left = np.zeros(len(r))
    for col, c, lab in (("shared", COL_SHARED, "size + MMLU-Pro, shared (inseparable)"),
                        ("size_unique", COL_SIZE, "size only (beyond MMLU-Pro)"),
                        ("cap_unique", COL_CAP, "MMLU-Pro only (beyond size)"),
                        ("family", COL_FAM, "family (beyond size and MMLU-Pro)"), ("residual", COL_RES, "residual")):
        v = r[col].clip(lower=0).values
        ax.barh(yy, v, left=left, color=c, height=0.62, edgecolor="#fcfcfb", linewidth=2, label=lab)
        left += v
    nm = (r[["shared", "size_unique", "cap_unique"]].clip(lower=0).sum(axis=1)).values + r.null_mean.values
    ax.scatter(nm, yy, marker="|", s=260, color="#0b0b0b", linewidths=2, zorder=3,
               label="family share expected by chance")
    labels = [f"{m}  (n={n}, {k} fam)" for m, n, k in zip(r.metric, r.n, r.n_families)]
    ax.set_yticks(yy, labels, fontsize=8)
    xmax = max(1.0, float(left.max()))
    for i, (p, s_) in enumerate(zip(r.p_label, r.sidelined)):
        ax.text(1.01, i, f"family p={p:.2g}" + (" (sidelined)" if s_ else ""), va="center", fontsize=7.5,
                color=INK2, transform=ax.get_yaxis_transform())
    ax.set_xlim(min(0.0, float(neg.min()) - 0.01), xmax)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("share of variance (commonality split of size + MMLU-Pro; family entered after both)")
    ax.set_title("Headline metrics: what size, capability and family explain (families with >= 2 models)",
                 fontsize=10)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.1 - 0.25 / max(len(r), 1)), ncol=2, fontsize=8,
              frameon=False)
    fig.tight_layout()
    fig.savefig(out / "variance_split.png", dpi=150)
    plt.close(fig)

    if fe.empty:
        return
    w = fe[fe.n >= 2].pivot_table(index="family", columns="metric", values="z")
    w = w[[m for m in res[res.scope == "rep2"].metric if m in w.columns]]
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
    fig, ax = plt.subplots(figsize=(0.62 * w.shape[1] + 2.6, 0.36 * w.shape[0] + 2.2))
    im = ax.imshow(w.values, cmap=cmap, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(w.shape[1]), w.columns, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(w.shape[0]), w.index, fontsize=8)
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            v = w.values[i, j]
            if np.isfinite(v) and abs(v) >= 0.75:
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.5, color="#0b0b0b")
    fig.colorbar(im, ax=ax, shrink=0.7, label="family mean residual from size + MMLU-Pro fit (SD of metric)")
    ax.set_title("Family offsets beyond size and capability (families with >= 2 models; |z| >= 0.75 labelled)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "family_effects.png", dpi=150)
    plt.close(fig)


def _f(v, fmt):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)


def _fmt(r) -> str:
    return (f"| {r.behaviour} | `{r.metric}` | {r.n} / {r.n_families} | {r.shared:+.2f} | {r.size_unique:.2f} | "
            f"{r.cap_unique:.2f} | {_f(r.p_cap, '.2g')} | {r.family:.2f} | {r.null_mean:.2f} | {r.excess:+.2f} | {r.residual:.2f} | "
            f"{_f(r.noise_frac, '.2f')} | {r.p_label:.4f} | {r.p_label_holm:.3f} | {r.p_fl:.4f} |")


def report(res: pd.DataFrame, omni: pd.DataFrame, fe: pd.DataFrame, rp: pd.DataFrame | None = None,
           rl: pd.DataFrame | None = None) -> str:
    L = ["# Family vs size and capability: variance split of the headline metrics (exploratory)\n",
         "Method: see the docstring of `smbattery/analysis/family_variance.py`. Shares are of total variance. "
         "Size and MMLU-Pro are split by commonality analysis (order-free): `shared` = explained jointly, not "
         "attributable (negative = suppression), `size only` / `MMLU only` = unique to each; family is entered "
         "after both. Sequential size-first share = shared + size only. `p_cap` = F-test for MMLU-Pro given size; `null` = family "
         "share expected under shuffled family labels; `excess` = observed - null; `noise` = item-sampling "
         "variance share (floor on residual); `p_fl` = Freedman-Lane check.\n"]
    hdr = ("| behaviour | metric | n / fam | shared | size only | MMLU only | p_cap | family | null | excess | resid | noise | p_label | "
           "Holm | p_fl |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    titles = {"rep2": "Primary: size + MMLU-Pro (commonality split), then family; families with >= 2 models per metric",
              "rep2_nocap": "Comparison: size -> family (no MMLU-Pro), same models",
              "all": "Sensitivity: all fit-set models (singleton families included)",
              "quad": "Sensitivity: rep2 with a quadratic size term"}
    for scope in SCOPES:
        s = res[res.scope == scope]
        if s.empty:
            continue
        L += [f"\n## {titles[scope]}\n", hdr] + [_fmt(r) for r in s.itertuples()]
    L.append("\n## Omnibus (joint label shuffle, standardized metrics, sidelined excluded)\n")
    for r in omni.itertuples():
        L.append(f"- After {r.reduced_model}: {r.n_metrics} metrics on {r.n_models} models / {r.n_families} "
                 f"families: mean family share {r.mean_family:.3f} vs null {r.null_mean:.3f} (q95 {r.null_q95:.3f}), "
                 f"excess {r.excess:+.3f}, p = {r.p_label:.4f}.")
    if len(omni):
        L.append(f"- Metrics: {omni.metrics.iloc[0].replace(';', ', ')}.")
    L.append("\n![variance split](variance_split.png)\n\n![family effects](family_effects.png)\n")
    if rp is not None and not rp.empty:
        L.append("\n## Residual PCA: does one factor carry the unexplained variance? (quasi-null)\n")
        L.append("Correlation PCA of standardized residuals across metrics vs a projected parallel-analysis null "
                 "(method in the module docstring). `share` = PC's share of residual variance; `excess` = share "
                 "beyond chance. A single dominant factor would show one large PC1 excess; small excesses spread "
                 "over several PCs mean the residual is mostly specific to model x metric.\n")
        L.append("| variant | residuals after | PC | share | null mean | null q95 | excess | p |\n"
                 "|---|---|---|---|---|---|---|---|")
        L += [f"| {r.variant} | {r.reduced_model} | {r.pc} | {r.share:.2f} | {r.null_mean / r.n_metrics:.2f} | "
              f"{r.null_q95 / r.n_metrics:.2f} | {r.excess:+.3f} | {r.p:.4f} |" for r in rp.itertuples()]
        prim = rp[(rp.variant == "primary") & (rp.reduced_model == "size + capability + family")]
        if not prim.empty:
            L.append(f"\nPrimary set ({prim.n_models.iloc[0]} models, residual df {prim.resid_df.iloc[0]}): "
                     f"{prim.metrics.iloc[0].replace(';', ', ')}. Total excess over PCs 1-{len(prim)}: "
                     f"{prim.excess.sum():+.3f}.\n")
            ld = rl[(rl.variant == "primary") & (rl.reduced_model == "size + capability + family")]
            w = ld.pivot_table(index="metric", columns="pc", values="loading").reindex(prim.metrics.iloc[0].split(";"))
            L.append("Loadings (primary, after size + capability + family; sign arbitrary, largest positive):\n")
            L.append("| metric | " + " | ".join(f"PC{c}" for c in w.columns) + " |\n|---|" + "---|" * len(w.columns))
            L += [f"| `{m}` | " + " | ".join(f"{v:+.2f}" for v in row) + " |" for m, row in w.iterrows()]
    big = fe[(fe.n >= 2) & (fe.z.abs() >= 1.0)].sort_values("z", key=abs, ascending=False)
    if not big.empty:
        L.append("\n## Largest family offsets after size and MMLU-Pro (|z| >= 1, families with >= 2 models)\n")
        L.append("| family | metric | n | z | se_z |\n|---|---|---|---|---|")
        L += [f"| {r.family} | `{r.metric}` | {r.n} | {r.z:+.2f} | {r.se_z:.2f} |" for r in big.itertuples()]
    return "\n".join(L) + "\n"
