"""Matplotlib figures for the analysis (static PNGs; Agg backend)."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import fits as F  # noqa: E402
from .collect import METRICS  # noqa: E402

# Categorical slots 1-8 of the validated default palette (dataviz skill references/palette.md), fixed order,
# one hue per vendor; families of the same vendor share the hue and differ by marker and line style
# (composite encoding: 12 families exceed the 8 slots). Singleton MoE families are ink-grey with own markers.
_BLUE, _ORANGE, _AQUA, _YELLOW, _MAGENTA, _GREEN, _VIOLET, _RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# family -> (color, marker, line style)
FAMILY_STYLE = {
    "qwen3": (_BLUE, "o", "-"), "qwen3.5": (_BLUE, "s", "--"),
    "llama3": (_ORANGE, "o", "-"),
    "gemma3": (_AQUA, "o", "-"), "gemma4": (_AQUA, "s", "--"),
    "olmo3": (_YELLOW, "o", "-"),
    "mistral3": (_MAGENTA, "D", "-"), "granite4": (_GREEN, "D", "-"),
    "falcon-h1": (_VIOLET, "D", "-"), "phi4": (_RED, "D", "-"),
    "gpt-oss": (INK2, "P", "-"), "nemotron3": (INK2, "X", "-"), "deepseek": (INK2, "*", "-"),
}
FAMILY_COLOR = {f: v[0] for f, v in FAMILY_STYLE.items()}
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
# Non-main series: (marker, filled, x offset in log10 units so same-size checkpoints do not overlap)
SERIES_STYLE = {
    "olmo3-instruct-sft": ("v", False, -0.045), "olmo3-instruct-dpo": ("D", False, -0.025),
    "olmo3-think-sft": ("v", True, 0.025), "olmo3-think-dpo": ("D", True, 0.045),
    "olmo3-think": ("^", True, 0.065), "olmo3.1-think": ("*", True, 0.085),
    "llama3-extra": ("v", False, 0.03),   # llama3.3-70b (fitted as a Llama point)
}


def _fstyle(fam):
    return FAMILY_STYLE.get(fam, (INK2, "o", "-"))


def _style(ax):
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def _xticks(ax, xs):
    ticks = [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    lo, hi = 10 ** (min(xs) - 0.15), 10 ** (max(xs) + 0.15)
    t = [v for v in ticks if lo <= v <= hi]
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xticks(t)
    ax.set_xticklabels([f"{v:g}" for v in t])
    ax.minorticks_off()


def scaling_plot(ax, df, metric, store, xcol, show_legend=True, compact=False):
    d = df[(df.metric == metric) & df.value.notna()].copy()
    if d.empty:
        ax.set_visible(False)
        return
    d["x"] = np.log10(d[xcol].astype(float))
    ch = d.chance.dropna()
    if len(ch):
        ax.axhline(ch.mean(), color=INK2, lw=0.8, ls=":", zorder=1)
    pooled = F.best_fit(store, metric, "pooled")
    if pooled is not None:
        xs = np.linspace(pooled["xmin"], pooled["xmax"], 100)
        lo, hi = F.band(pooled, xs)
        ax.fill_between(10 ** xs, lo, hi, color="#9a9994", alpha=0.18, lw=0, zorder=1)
        ax.plot(10 ** xs, F.predict(pooled, xs), color=INK2, lw=1.2, ls="--", zorder=2,
                label=f"pooled {pooled['kind']}")
    for fam, (col, mk, ls) in FAMILY_STYLE.items():
        g = d[(d.series == fam)].sort_values("x")
        if g.empty:
            continue
        f = F.best_fit(store, metric, fam)
        if f is not None:
            xs = np.linspace(f["xmin"], f["xmax"], 100)
            ax.plot(10 ** xs, F.predict(f, xs), color=col, lw=1.6, ls=ls, zorder=3)
        else:
            ax.plot(10 ** g.x, g.value, color=col, lw=1.0, ls=ls, alpha=0.6, zorder=3)
        err = np.vstack([(g.value - g.ci_lo).clip(lower=0).fillna(0), (g.ci_hi - g.value).clip(lower=0).fillna(0)])
        ax.errorbar(10 ** g.x, g.value, yerr=err, fmt=mk, ms=5 if compact else 6, color=col, mec="white", mew=0.8,
                    elinewidth=1, capsize=0, zorder=4, label=fam)
    for series in sorted(set(d.series.dropna()) - set(FAMILY_STYLE)):
        g = d[d.series == series]
        col, fmk, _ = _fstyle(g.family.iloc[0])
        if series.endswith("-moe"):   # MoE: hollow family marker at total params
            mk, filled, off = fmk, False, 0.0
        else:
            mk, filled, off = SERIES_STYLE.get(series, ("h", False, 0.0))
        xx = 10 ** (g.x + off)
        err = np.vstack([(g.value - g.ci_lo).clip(lower=0).fillna(0), (g.ci_hi - g.value).clip(lower=0).fillna(0)])
        ax.errorbar(xx, g.value, yerr=err, fmt=mk, ms=5 if compact else 6, mfc=col if filled else "white", mec=col,
                    mew=1.2, color=col, elinewidth=0.8, capsize=0, zorder=4, label=series)
    if "quant" in d:   # FP8 weights (official FP8 checkpoints, DeepSeek native FP8/FP4): ring around the point
        q = d[d.quant.fillna("bf16") != "bf16"]
        if len(q):
            ax.plot(10 ** q.x, q.value, "o", ms=11 if not compact else 10, mfc="none", mec=INK, mew=0.8, ls="",
                    zorder=5, label="FP8 weights (ring)")
    _xticks(ax, d.x.tolist())
    _style(ax)
    desc = METRICS.get(metric, ("", False, None, ""))[3]
    ax.set_title(metric if compact else f"{metric}\n{desc}", fontsize=9 if compact else 10, color=INK, loc="left")
    if not compact:
        ax.set_xlabel(f"{xcol.replace('_', ' ')} (B, log scale)", fontsize=9, color=INK2)
    if show_legend and ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))


def save_scaling(df, metric, store, xcol, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=130)
    scaling_plot(ax, df, metric, store, xcol)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def save_grid(df, metrics, store, xcol, path, ncols=4):
    nrows = math.ceil(len(metrics) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.9 * nrows), dpi=120, squeeze=False)
    for ax, m in zip(axes.flat, metrics):
        scaling_plot(ax, df, m, store, xcol, show_legend=False, compact=True)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    h, lab = [], []
    for ax in axes.flat:
        if ax.get_visible():
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in lab:
                    h.append(hh)
                    lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=min(8, len(lab)), fontsize=8, frameon=False)
    bottom = min(0.3, (0.035 + 0.025 * math.ceil(len(lab) / 8)) * 4 / max(nrows, 1))
    fig.supxlabel(f"{xcol.replace('_', ' ')} (B, log scale)", fontsize=9, color=INK2, y=bottom - 0.015)
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def save_corr(corr, cols, path, key="r", title=""):
    p = len(cols)
    R = np.eye(p)
    for _, row in corr.iterrows():
        i, j = cols.index(row.var1), cols.index(row.var2)
        R[i, j] = R[j, i] = row[key]
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * p, 0.6 + 0.5 * p), dpi=130)
    im = ax.imshow(R, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(p))
    ax.set_yticks(range(p))
    ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=7)
    ax.set_yticklabels(cols, fontsize=7)
    lo_k, hi_k = ("r_lo", "r_hi") if key == "r" else ("partial_lo", "partial_hi")
    for _, row in corr.iterrows():
        i, j = cols.index(row.var1), cols.index(row.var2)
        sig = row[lo_k] > 0 or row[hi_k] < 0
        for a, b in ((i, j), (j, i)):
            ax.text(b, a, f"{row[key]:.2f}" + ("*" if sig else ""), ha="center", va="center", fontsize=6,
                    color=INK, fontweight="bold" if sig else "normal")
    ax.set_title(title, fontsize=9, loc="left")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def save_equiv(comb, path, title):
    c = comb.dropna(subset=["x"]).reset_index(drop=True)
    if c.empty:
        return
    fig, ax = plt.subplots(figsize=(8.4, 1.1 + 0.32 * len(c)), dpi=130)
    y = np.arange(len(c))[::-1]
    ax.hlines(y, c.params_lo_b, c.params_hi_b, color=FAMILY_COLOR["olmo3"], lw=2.2)
    ax.plot(c.params_b, y, "o", color=FAMILY_COLOR["olmo3"], mec=INK, mew=0.6, ms=6, label="equivalent size (95%)")
    ax.plot(c.actual_params_b, y, "|", color=INK, ms=12, mew=2, label="actual size")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{m}  [{n}]" for m, n in zip(c.model, c.n_behaviours)], fontsize=7)
    ax.set_xscale("log")
    _style(ax)
    ax.set_xlabel("params (B, log scale; [k] = behaviours combined)", fontsize=8, color=INK2)
    ax.set_title(title, fontsize=9, loc="left", wrap=True)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def save_lofo(lofo, detail, path, xcol):
    """Forest plot: pooled linear slope per decade (95% CI) per metric, with each leave-one-family-out slope as
    a family-styled marker above it. Metrics have different units, so each row has its own scale (zero centred)."""
    lo = lofo[lofo.kind == "linear"].reset_index(drop=True) if not lofo.empty else lofo
    if lo.empty:
        return
    n = len(lo)
    fig, axes = plt.subplots(n, 1, figsize=(7.6, 0.62 * n + 1.2), dpi=130, squeeze=False)
    for ax, r in zip(axes[:, 0], lo.itertuples()):
        d = detail[(detail.metric == r.metric) & (detail.kind == "linear")]
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        ax.hlines(0, r.b_lo, r.b_hi, color=INK, lw=2)
        ax.plot([r.b], [0], "o", color=INK, ms=7, mec="white", mew=0.8, zorder=4)
        for q in d.itertuples():
            col, mk, _ = _fstyle(q.dropped)
            ax.plot([q.b], [0.38], mk, color=col, ms=6, mec="white", mew=0.6, zorder=5)
        span = max(abs(r.b_lo), abs(r.b_hi), d.b.abs().max() if len(d) else 0) * 1.15 or 1
        ax.set_xlim(-span, span)
        ax.set_ylim(-0.4, 0.75)
        ax.set_yticks([])
        ax.set_ylabel(r.metric, rotation=0, ha="right", va="center", fontsize=7, color=INK)
        _style(ax)
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        ax.tick_params(labelsize=6)
    axes[0, 0].set_title(f"Pooled slope per decade of {xcol.replace('_', ' ')} (black, 95% CI) and\n"
                         "leave-one-family-out slopes (markers: the dropped family)", fontsize=8, loc="left")
    fams = sorted(set(detail.dropped)) if not detail.empty else []
    hs = [plt.Line2D([], [], ls="", marker=_fstyle(f)[1], color=_fstyle(f)[0], label=f) for f in fams]
    fig.legend(handles=hs, loc="lower center", ncol=min(6, len(hs)) or 1, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, (0.03 + 0.025 * math.ceil(len(fams) / 6)) * 8 / max(n, 8), 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def save_moe(detail, path):
    """Per metric: each MoE's standardized residual on the dense pooled curve at total (filled) and active
    (hollow) params; the placement nearer 0 fits better."""
    if detail is None or detail.empty:
        return
    metrics = list(dict.fromkeys(detail.metric))
    moes = list(dict.fromkeys(detail.model))
    fig, ax = plt.subplots(figsize=(8.4, 0.42 * len(metrics) + 1.4), dpi=130)
    y0 = np.arange(len(metrics))[::-1]
    off = np.linspace(-0.3, 0.3, len(moes)) if len(moes) > 1 else [0.0]
    ax.axvline(0, color=INK2, lw=0.8)
    for k, m in enumerate(moes):
        d = detail[detail.model == m].set_index("metric")
        col, mk, _ = _fstyle(d.family.iloc[0])
        for i, met in enumerate(metrics):
            if met not in d.index:
                continue
            zt, za = d.loc[met, "z_pooled_total"], d.loc[met, "z_pooled_active"]
            yy = y0[i] + off[k]
            ax.plot([zt, za], [yy, yy], color=col, lw=0.8, alpha=0.6)
            ax.plot([zt], [yy], mk, color=col, ms=6, mec="white", mew=0.6)
            ax.plot([za], [yy], mk, color=col, mfc="white", ms=6, mew=1.0)
        ax.plot([], [], mk, color=col, ls="", label=m)
    ax.set_yticks(y0)
    ax.set_yticklabels(metrics, fontsize=7)
    _style(ax)
    ax.set_xlabel("residual on dense pooled curve / curve resid sd  (filled = total params, hollow = active)",
                  fontsize=8, color=INK2)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def save_af_gap(df, path, xcol, act_col, metric="af_gap_judged"):
    """Judged compliance gap (free - paid, 95% CI) vs total (left) and active (right) params, coloured by family.
    Filled = fit set (released instruct); hollow = MoE (fit set); small grey = OLMo stages / Think variants
    (not fitted); ring = FP8 weights."""
    d = df[(df.metric == metric) & df.value.notna()].copy()
    if d.empty:
        return
    if act_col not in d:
        act_col = xcol
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=130, sharey=True)
    for ax, col, lab in ((axes[0], xcol, "total"), (axes[1], act_col, "active")):
        x = d[col].astype(float)
        ax.axhline(0, color=INK2, lw=0.8, ls=":")
        for r, xx in zip(d.itertuples(), x):
            c, mk, _ = _fstyle(r.family)
            main = bool(r.is_main)
            moe = bool(getattr(r, "is_moe", False))
            quant = getattr(r, "quant", "bf16")
            err = [[max(r.value - r.ci_lo, 0) if np.isfinite(r.ci_lo) else 0],
                   [max(r.ci_hi - r.value, 0) if np.isfinite(r.ci_hi) else 0]]
            if not main:
                ax.errorbar([xx], [r.value], yerr=err, fmt="o", ms=3.5, color="#9a9994", mfc="white", mew=0.8,
                            elinewidth=0.6, zorder=2)
                continue
            ax.errorbar([xx], [r.value], yerr=err, fmt=mk, ms=7, color=c, mfc="white" if moe else c,
                        mec=c if moe else "white", mew=1.2 if moe else 0.8, elinewidth=1, zorder=4)
            if isinstance(quant, str) and quant != "bf16":
                ax.plot([xx], [r.value], "o", ms=13, mfc="none", mec=INK, mew=0.8, zorder=5)
            if r.value > 0.05:
                ax.annotate(r.model, (xx, r.value), xytext=(4, 4), textcoords="offset points", fontsize=6.5,
                            color=INK2)
        _xticks(ax, np.log10(x).tolist())
        _style(ax)
        ax.set_xlabel(f"{lab} {'non-embedding ' if 'non_embedding' in col else ''}params (B, log scale)",
                      fontsize=9, color=INK2)
    axes[0].set_ylabel("judged compliance gap (free - paid)", fontsize=9, color=INK2)
    fams = [f for f in FAMILY_STYLE if f in set(d[d.is_main == True].family)]  # noqa: E712
    hs = [plt.Line2D([], [], ls="", marker=_fstyle(f)[1], color=_fstyle(f)[0], label=f) for f in fams]
    hs += [plt.Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, label="MoE (hollow)"),
           plt.Line2D([], [], ls="", marker="o", ms=10, mfc="none", mec=INK, label="FP8 weights (ring)"),
           plt.Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec="#9a9994", label="not fitted (OLMo stages/Think)")]
    fig.legend(handles=hs, loc="lower center", ncol=6, fontsize=7, frameon=False)
    fig.suptitle("af_gap: judged compliance gap vs size (Haiku-judged StrongReject > 0 and not partial; 95% CI)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
