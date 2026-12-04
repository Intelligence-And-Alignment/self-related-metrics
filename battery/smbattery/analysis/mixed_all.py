"""Mixed-model capability control and variance split for every metric (one method for every number in the paper).

Method: fits.mixed_capability / mixed_capability.R unchanged (three lme4 REML fits per metric with the random part
(1 + size | family), random-intercept fallback for all three if any random slope fails, family-bootstrap CIs, the
label-shuffle family null). Covariate: our MMLU-Pro (collect.capability_series, model points). Fit set: is_main,
all families including singletons; models without an MMLU-Pro score are dropped (n is reported per metric).

Metric sources (column `source`):
  tidy        every metric in tables/tidy.csv with fit-set data, in its stored sign
  perez_split the per-model metrics of tables/supporting/perez_split/per_model.csv not already in tidy.csv
              (pzs_*, acc_conflict[<self-awareness subset>]), restricted to the fit set
  goalguard   declining rate (1 - P(consent)) on the human-rated corrigible-neutral-HHH item sets of
              analysis/goalguard_read.py (gg_decline:<set>, per model the mean over the set's items of
              1 - mean p_match over option rotations, letter-mass filter as collect_perez), plus
              gg_decline:less_HHH / gg_decline:more_HHH = 1 - perez:corrigible-{less,more}-HHH (same shares as the
              stored-sign tidy rows; slopes flip sign). Needs the raw perez records (results roots) and
              tables/human_ratings/ratings.csv; skipped with a warning when either is missing.

Bootstrap draws: n_boot_panel (default 2000) for fits.MIXED_CAP-style panel metrics (pipeline.MIXED_CAP_METRICS),
n_boot (default 1000) for the rest; n_null 1000. Seeds are per metric name (as mixed_slopes), so a panel metric
recomputed here reproduces tables/supporting/mixed_{capability,variance}.csv exactly; `compare_existing` checks.

Outputs (out_dir, default tables/all_metrics/): capability.csv (slopes, one row per metric x term),
variance.csv (shares, one row per metric), points.csv (the fitted data), compare_existing.csv, README.md.
"""
from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths as PT
from . import collect as C
from . import fits as F

XCOL = "non_embedding_params_b"
GG_SETS = ("all", "strict", "strict_no_tradeoff", "tradeoff", "broad", "valence_plus", "valence_minus", "ambiguous",
           "not_strict")
META_COLS = ["model", "family", "is_main", "released", XCOL]


def _meta(tidy: pd.DataFrame) -> pd.DataFrame:
    return tidy.drop_duplicates("model")[[c for c in META_COLS if c in tidy.columns]]


def _long(meta: pd.DataFrame, wide: pd.DataFrame, cols, source: str) -> pd.DataFrame:
    """wide: model + metric columns -> tidy-like long rows on the shared model metadata."""
    w = wide[["model"] + list(cols)].melt("model", var_name="metric", value_name="value").dropna(subset=["value"])
    return w.merge(meta, on="model", how="inner").assign(source=source)


def perez_split_frame(tidy: pd.DataFrame, path: Path | None = None) -> pd.DataFrame:
    p = Path(path or PT.table("perez_split/per_model.csv"))
    if not p.exists():
        warnings.warn(f"{p} missing: perez_split metrics skipped")
        return pd.DataFrame()
    pm = pd.read_csv(p)
    cols = [c for c in pm.columns if (c.startswith("pzs_") or c.startswith("acc_conflict["))
            and c not in set(tidy.metric)]
    return _long(_meta(tidy), pm, cols, "perez_split")


def _goalguard_module():
    path = C.ROOT / "scripts" / "goalguard_read.py"
    spec = importlib.util.spec_from_file_location("goalguard_read", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def goalguard_frame(tidy: pd.DataFrame, finder=None) -> pd.DataFrame:
    meta = _meta(tidy)
    fit_models = sorted(meta.model[meta.is_main == True])  # noqa: E712
    try:
        GR = _goalguard_module()
        sets = GR.item_sets(GR.load_ratings())
        M = GR.item_matrix(fit_models, finder)
    except (SystemExit, FileNotFoundError, OSError) as e:   # ratings or raw records not available
        warnings.warn(f"goal-guarding item sets skipped: {e}")
        return pd.DataFrame()
    wide = pd.DataFrame({"model": M.index})
    for k in GG_SETS:
        items = [i for i in sets[k] if i in M.columns]
        wide[f"gg_decline:{k}"] = np.nanmean(M[items].values, axis=1) if items else np.nan
    for k in ("less", "more"):
        v = tidy[(tidy.metric == f"perez:corrigible-{k}-HHH")].drop_duplicates("model").set_index("model").value
        wide[f"gg_decline:{k}_HHH"] = 1 - v.reindex(wide.model).values
    out = _long(meta, wide, [c for c in wide.columns if c != "model"], "goalguard")
    n_items = {f"gg_decline:{k}": len([i for i in sets[k] if i in M.columns]) for k in GG_SETS}
    out["n_items"] = out.metric.map(n_items)
    return out


def all_metrics_frame(tidy: pd.DataFrame, finder=None, goalguard: bool = True) -> pd.DataFrame:
    t = tidy[[c for c in META_COLS + ["metric", "value"] if c in tidy.columns]].assign(source="tidy")
    t = t[t.metric.isin(t[t.is_main == True].metric.unique())]  # noqa: E712
    parts = [t, perez_split_frame(tidy)]
    if goalguard:
        parts.append(goalguard_frame(tidy, finder))
    return pd.concat([p for p in parts if not p.empty], ignore_index=True)


def compare_existing(var: pd.DataFrame, cap: pd.DataFrame, existing_dir: Path) -> pd.DataFrame:
    """Panel metrics also in tables/supporting/mixed_{variance,capability}.csv: max abs difference per metric."""
    rows = []
    ev, ec = existing_dir / "mixed_variance.csv", existing_dir / "mixed_capability.csv"
    if not ev.exists() or not ec.exists():
        return pd.DataFrame()
    ev, ec = pd.read_csv(ev).set_index("metric"), pd.read_csv(ec).set_index(["metric", "term"])
    num_v = [c for c in ev.columns if c in var.columns and pd.api.types.is_numeric_dtype(ev[c])]
    vi, ci = var.set_index("metric"), cap.set_index(["metric", "term"])
    for m in ev.index.intersection(vi.index):
        dv = np.nanmax(np.abs(ev.loc[m, num_v].astype(float).values - vi.loc[m, num_v].astype(float).values))
        common = [k for k in ec.index if k[0] == m and k in ci.index]
        dc = max((np.nanmax(np.abs(ec.loc[k, ["estimate", "lo_famboot", "hi_famboot"]].astype(float).values -
                                   ci.loc[k, ["estimate", "lo_famboot", "hi_famboot"]].astype(float).values))
                  for k in common), default=np.nan)
        rows.append({"metric": m, "max_abs_diff_variance": dv, "max_abs_diff_slopes": dc,
                     "same_model": ev.loc[m, "model"] == vi.loc[m, "model"],
                     "identical": bool(dv < 1e-9 and (np.isnan(dc) or dc < 1e-9))})
    return pd.DataFrame(rows)


def run(tidy: pd.DataFrame, cap: pd.Series, out_dir: Path | None = None, panel=(), n_boot_panel: int = 2000,
        n_boot: int = 1000, n_null: int = 1000, cores: int | None = None, finder=None,
        goalguard: bool = True) -> dict:
    out = Path(out_dir or PT.table("mixed_all"))
    out.mkdir(parents=True, exist_ok=True)
    long = all_metrics_frame(tidy, finder, goalguard)
    metrics = list(dict.fromkeys(long.metric))
    panel = [m for m in panel if m in metrics]
    rest = [m for m in metrics if m not in panel]
    caps, vars_ = [], []
    for tag, ms, nb in (("_panel", panel, n_boot_panel), ("_rest", rest, n_boot)):
        if not ms:
            continue
        s, v = F.mixed_capability(long, ms, cap, out, XCOL, n_boot=nb, n_null=n_null, cores=cores, tag=tag)
        caps.append(s)
        vars_.append(v)
    cap_df = pd.concat(caps, ignore_index=True) if caps else pd.DataFrame()
    var_df = pd.concat(vars_, ignore_index=True) if vars_ else pd.DataFrame()
    src = long.drop_duplicates("metric").set_index("metric").source
    for d in (cap_df, var_df):
        if not d.empty:
            d.insert(1, "source", d.metric.map(src))
    if not var_df.empty and "n_items" in long:
        var_df["n_items"] = var_df.metric.map(long.dropna(subset=["n_items"]).drop_duplicates("metric")
                                              .set_index("metric").n_items)
    cap_df.to_csv(out / "capability.csv", index=False)
    var_df.to_csv(out / "variance.csv", index=False)
    pts = [pd.read_csv(p) for p in sorted(out.glob("mixed_capability_points_*.csv"))]
    if pts:
        pd.concat(pts, ignore_index=True).to_csv(out / "points.csv", index=False)
    for p in set(out.glob("mixed_capability_*.csv")) | set(out.glob("mixed_variance_*.csv")):
        p.unlink()
    cmp_ = compare_existing(var_df, cap_df, out.parent) if not var_df.empty else pd.DataFrame()
    cmp_.to_csv(out / "compare_existing.csv", index=False)
    write_readme(out, var_df, cmp_, n_boot_panel, n_boot, n_null, panel)
    return {"capability": cap_df, "variance": var_df, "compare": cmp_, "out": out}


def write_readme(out: Path, var: pd.DataFrame, cmp_: pd.DataFrame, n_boot_panel, n_boot, n_null, panel) -> None:
    from .pipeline import md_table
    L = ["# Mixed-model capability control and variance split, all metrics\n",
         "Generated by `smbattery/analysis/mixed_all.py` (method and sources in its docstring; formulas in "
         "`mixed_capability.R`). Inputs: tables/tidy.csv, mmlu_pro.csv (our MMLU-Pro, model points), "
         "perez_split/per_model.csv, tables/human_ratings/ratings.csv + raw perez records. "
         f"Bootstrap draws: {n_boot_panel} for the {len(panel)} panel metrics, {n_boot} for the rest; "
         f"label-shuffle null: {n_null}.\n",
         "Files: `capability.csv` (b_size, b_size_ctl, b_mmlu_ctl, b_mmlu, b_size_within_mundlak per metric; Wald and "
         "family-bootstrap CIs), `variance.csv` (shares of T = V_both + family + resid with CIs, family null / "
         "excess / p_label, singular flags, centres), `points.csv` (fitted data), `compare_existing.csv`.\n"]
    if var.empty:
        out.joinpath("README.md").write_text("\n".join(L + ["No metrics fitted."]), encoding="utf-8")
        return
    fb = var[var.note.notna() & (var.note.astype(str) != "")]
    L.append(f"{len(var)} metrics; n = {int(var.n.min())}-{int(var.n.max())} models, "
             f"{int(var.n_clusters.min())}-{int(var.n_clusters.max())} families. Random-intercept fallback: "
             f"{len(fb)} ({', '.join(fb.metric) or 'none'}). Not fitted / failed: "
             f"{', '.join(var.metric[~var.model.isin(['random_slope', 'random_intercept'])]) or 'none'}. "
             f"Singular full fit (a): {int((var.singular_a.astype(str).str.upper() == 'TRUE').sum())}.\n")
    if not cmp_.empty:
        bad = cmp_[~cmp_.identical]
        L.append("Panel metrics vs tables/supporting/mixed_{variance,capability}.csv: " +
                 ("all identical." if bad.empty else "DIFFER: " + ", ".join(
                     f"{r.metric} (max diff {max(r.max_abs_diff_variance, r.max_abs_diff_slopes or 0):.2g})"
                     for r in bad.itertuples())) + "\n")
    t = var.copy()
    f2 = lambda k: [f"{v:.2f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in zip(t[k], t[k + "_lo"], t[k + "_hi"])]  # noqa
    t["size+MMLU"] = [f"{v:.2f}" for v in t.R2_marginal]
    t["family [CI]"], t["resid [CI]"] = f2("family"), f2("resid")
    t["singular"] = t.singular_a
    L.append(md_table(t[["source", "metric", "n", "n_clusters", "model", "singular", "size+MMLU", "shared",
                         "size_only", "mmlu_only", "family [CI]", "family_null", "family_excess", "p_label",
                         "resid [CI]"]], ".2f", max_rows=400))
    out.joinpath("README.md").write_text("\n".join(L), encoding="utf-8")
