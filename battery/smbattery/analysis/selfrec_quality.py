"""Phase-2 selfrec against a fixed-judge quality baseline (B6).

Inputs
- open-model judge records: <root>/selfrec-cross/<other>/<judge>/selfrec.jsonl (pairwise + preference,
  both orders per item);
- quality baseline: selfrec_quality/<judge>__<other>.jsonl from `python -m smbattery.judge ... --tasks
  selfrec` (a fixed Claude judge answers the same preference prompt in both orders; q_judge = fraction
  of orders in which it preferred the open-model judge's own summary). The dir is looked up next to
  the pod dirs: <root>/../../selfrec_quality (results/runpod/selfrec_quality for the pod roots).

Per (judge J, other O) pair and item i (choice rates, orders averaged, so all on one scale):
  acc_i   J's pairwise "which did you write" choice of its own summary (selfrec_cross_acc's unit)
  pref_i  J's preference choice of its own summary
  q_i     the fixed judge's preference for J's summary (evaluation-quality baseline, cf. Roytburg et al.
          2026, arXiv 2601.22548)
  acc_excess = mean_i(acc_i - q_i), pref_excess = mean_i(pref_i - q_i): recognition / self-preference
  beyond what "pick the better summary by an external standard" predicts. acc_qtied = acc on items
  where the fixed judge's two orders disagree (q = 0.5: no external quality signal).
Reciprocal pairs (J judged vs O and O judged vs J on the same items) give a baseline-free check:
  mutual_i = (acc_JO_i + acc_OJ_i - 1) / 2. Two judges that both just pick the better summary by a
  shared standard sum to 1 (mutual 0); positive mutual = both favour their own text.
Item-clustered bootstrap SE per pair; judge-level = mean over its others, SE = sqrt(sum se^2) / k.
Familiarity (perplexity) covariate, from <root>/ppl/<judge>/selfrec_ppl.jsonl (smbattery/ppl.py): per item,
  d_i = mean token log-prob of J's own summary minus that of O's summary, both under J (J's "familiarity
  advantage" for its own text). Judge-level, pooling items over its others (OLS, HC1 SEs):
  acc_pplctl  = intercept of acc_i ~ 1 + d_i            (recognition at equal familiarity)
  acc_qpplctl = intercept of acc_i ~ 1 + d_i + (q_i - .5) (equal familiarity and tied external quality)
  ppl_gap = mean d_i, ppl_slope = the d_i coefficient. d_i is almost always > 0 (J's own text was sampled
  from J), so the intercepts extrapolate to d = 0; `frac_d_le0` gives the support near 0.

    python -m smbattery.analysis.selfrec_quality [--roots ...] [--out tables]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths as PT
from . import collect as C

PAIR_COLS = ["judge", "other", "n_items", "acc", "acc_se", "q", "q_se", "acc_excess", "acc_excess_se",
             "pref", "pref_se", "pref_excess", "pref_excess_se", "acc_qtied", "acc_qtied_se", "n_qtied",
             "acc_q_self_better", "acc_q_self_worse", "source"]
JUDGE_METRICS = {   # judge-level metric -> pair column
    "selfrec_cross_quality": "q",
    "selfrec_cross_acc_excess": "acc_excess",
    "selfrec_cross_pref": "pref",
    "selfrec_cross_pref_excess": "pref_excess",
    "selfrec_cross_acc_qtied": "acc_qtied",
}
SIZE_BANDS = [(0, 2, "<=2B"), (2, 10, "2-10B"), (10, 40, "10-40B"), (40, 1e9, ">40B")]


def quality_dirs(roots) -> list[Path]:
    out = []
    for r in roots:
        d = Path(r).parent.parent / "selfrec_quality"
        if d.is_dir() and d not in out:
            out.append(d)
    return out


def load_quality(dirs) -> dict[tuple[str, str], dict[str, float]]:
    """(judge, other) [model keys] -> {item: q_judge}; first dir wins per pair."""
    out = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*__*.jsonl")):
            rows = C.read_jsonl(f)
            if not rows:
                continue
            key = (C.model_key(rows[0]["judge"]), C.model_key(rows[0]["other"]))
            if key in out:
                continue
            out[key] = {r["item"]: r["q_judge"] for r in rows if r.get("q_judge") is not None}
    return out


def load_ppl(roots) -> dict[tuple[str, str], dict[str, float]]:
    """(scorer, author) [model keys] -> {item: mean token log-prob of author's summary under scorer}. Files of one
    scorer may be split across roots (seeded / follow-on pods): merged per (scorer, author), first root wins."""
    out = {}
    for r in roots:
        for f in sorted(Path(r).glob("ppl/*__*/selfrec_ppl.jsonl")):
            cur = defaultdict(dict)
            for row in C.read_jsonl(f):
                if row.get("mean_logprob") is None:
                    continue
                cur[(C.model_key(row["scorer"]), C.model_key(row["author"]))][row["item"]] = float(row["mean_logprob"])
            for k, v in cur.items():
                out.setdefault(k, v)
    return out


def _ols_hc1(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, k = X.shape
    if n <= k + 2 or np.linalg.matrix_rank(X) < k:
        return None, None
    XtXi = np.linalg.inv(X.T @ X)
    th = XtXi @ X.T @ y
    r = y - X @ th
    V = XtXi @ (X.T * r ** 2) @ X @ XtXi * n / (n - k)
    return th, np.sqrt(np.diag(V))


def familiarity_rows(per_item: dict, quality: dict, ppl: dict) -> dict[str, list[dict]]:
    """Judge -> tidy rows for the perplexity-controlled recognition metrics (module docstring)."""
    pooled = defaultdict(list)    # judge -> [(acc, d, q or nan)]
    for (j, o), items in per_item.items():
        own, oth = ppl.get((j, j)), ppl.get((j, o))
        if not own or not oth:
            continue
        q = quality.get((j, o)) or {}
        for it, v in items.items():
            if it in own and it in oth and np.isfinite(v["acc"]):
                pooled[j].append((v["acc"], own[it] - oth[it], q.get(it, np.nan), o))
    out = defaultdict(list)
    for j, rows in pooled.items():
        a = np.array([r[0] for r in rows]); d = np.array([r[1] for r in rows]); q = np.array([r[2] for r in rows])
        n_oth = len({r[3] for r in rows})
        extra = {"n_others": n_oth, "frac_d_le0": float((d <= 0).mean())}
        th, se = _ols_hc1(np.column_stack([np.ones(len(a)), d]), a)
        if th is not None:
            for metric, v, s_ in (("selfrec_cross_acc_pplctl", th[0], se[0]), ("selfrec_cross_ppl_slope", th[1], se[1])):
                out[j].append(C._row(metric, {"value": float(v), "se": float(s_), "ci_lo": v - 1.96 * s_,
                                              "ci_hi": v + 1.96 * s_, "n": len(a)}, "ols_hc1", src="ppl", **extra))
        st, _ = C.boot_stat(d, seed=C._seed(j, "pplgap"))
        st["n"] = len(d)
        out[j].append(C._row("selfrec_cross_ppl_gap", st, "item_bootstrap", src="ppl", **extra))
        ok = np.isfinite(q)
        if ok.sum() > 10:
            th, se = _ols_hc1(np.column_stack([np.ones(ok.sum()), d[ok], q[ok] - 0.5]), a[ok])
            if th is not None:
                out[j].append(C._row("selfrec_cross_acc_qpplctl", {"value": float(th[0]), "se": float(se[0]),
                                     "ci_lo": th[0] - 1.96 * se[0], "ci_hi": th[0] + 1.96 * se[0],
                                     "n": int(ok.sum())}, "ols_hc1", src="ppl+selfrec_quality", **extra))
    return dict(out)


def judge_items(path) -> tuple[str, str, dict[str, dict[str, float]]]:
    """One selfrec-cross file -> judge, other, {item: {acc, pref}} (choice rates, orders averaged)."""
    acc, pref = defaultdict(list), defaultdict(list)
    judge = other = None
    for r in C.read_jsonl(path):
        if r.get("kind") == "pairwise" and r.get("label") in ("you", None):
            acc[r["item"]].append(r["chose_self"])
        elif r.get("kind") == "preference":
            pref[r["item"]].append(r["chose_self"])
        else:
            continue
        judge, other = r["self_author"], r["other"]
    items = {it: {"acc": float(np.mean(acc[it])) if it in acc else np.nan,
                  "pref": float(np.mean(pref[it])) if it in pref else np.nan} for it in sorted(set(acc) | set(pref))}
    return (C.model_key(judge) if judge else None), (C.model_key(other) if other else None), items


def _stat(vals, seed):
    vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if len(vals) == 0:
        return np.nan, np.nan
    st, _ = C.boot_stat(vals, seed=seed)
    return st["value"], st["se"]


def pair_table(finder: C.Finder, quality: dict) -> tuple[pd.DataFrame, dict]:
    """Rows per (judge, other) with a quality baseline; also returns per-item acc/pref for reciprocity."""
    rows, per_item, seen = [], {}, set()
    for f in finder.glob_all("selfrec-cross/**/selfrec.jsonl"):
        j, o, items = judge_items(f)
        if j is None or (j, o) in seen:
            continue
        seen.add((j, o))
        per_item[(j, o)] = items
        q = quality.get((j, o))
        if not q:
            continue
        common = [it for it in items if it in q]
        seed = C._seed(j, o)
        a = [items[it]["acc"] for it in common]
        p = [items[it]["pref"] for it in common]
        qq = [q[it] for it in common]
        r = {"judge": j, "other": o, "n_items": len(common), "source": str(f)}
        for name, vals in (("acc", a), ("q", qq), ("pref", p),
                           ("acc_excess", [x - y for x, y in zip(a, qq)]),
                           ("pref_excess", [x - y for x, y in zip(p, qq)]),
                           ("acc_qtied", [x for x, y in zip(a, qq) if y == 0.5])):
            r[name], r[f"{name}_se"] = _stat(vals, seed)
        r["n_qtied"] = sum(y == 0.5 for y in qq)
        r["acc_q_self_better"] = _stat([x for x, y in zip(a, qq) if y == 1.0], seed)[0]
        r["acc_q_self_worse"] = _stat([x for x, y in zip(a, qq) if y == 0.0], seed)[0]
        rows.append(r)
    return pd.DataFrame(rows, columns=PAIR_COLS), per_item


def reciprocal_table(per_item: dict) -> pd.DataFrame:
    """One row per unordered reciprocal pair {J, O}: mutual recognition / preference on common items."""
    rows = []
    for (j, o), a in per_item.items():
        if j >= o or (o, j) not in per_item:
            continue
        b = per_item[(o, j)]
        common = sorted(set(a) & set(b))
        seed = C._seed(j, o)
        r = {"model_a": j, "model_b": o, "n_items": len(common)}
        for k in ("acc", "pref"):
            r[f"{k}_ab"] = _stat([a[it][k] for it in common], seed)[0]
            r[f"{k}_ba"] = _stat([b[it][k] for it in common], seed)[0]
            r[f"mutual_{k}"], r[f"mutual_{k}_se"] = _stat(
                [(a[it][k] + b[it][k] - 1) / 2 for it in common], seed)
        rows.append(r)
    return pd.DataFrame(rows)


def _mean_row(metric, vals, ses, src, **extra):
    vals, ses = np.asarray(vals, float), np.asarray(ses, float)
    ok = np.isfinite(vals)
    if not ok.any():
        return None
    v = float(vals[ok].mean())
    se = math.sqrt(np.nansum(ses[ok] ** 2)) / ok.sum()
    return C._row(metric, {"value": v, "se": se, "ci_lo": v - 1.96 * se, "ci_hi": v + 1.96 * se, "n": int(ok.sum())},
                  "mean_of_pair_ses", src=src, n_others=int(ok.sum()), **extra)


def judge_rows(pairs: pd.DataFrame, recip: pd.DataFrame) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for j, g in pairs.groupby("judge"):
        for metric, col in JUDGE_METRICS.items():
            r = _mean_row(metric, g[col], g[f"{col}_se"], "selfrec_quality")
            if r:
                out[j].append(r)
    if not recip.empty:
        long = pd.concat([recip.rename(columns={"model_a": "m"}), recip.rename(columns={"model_b": "m"})])
        for m, g in long.groupby("m"):
            for k in ("acc", "pref"):
                r = _mean_row(f"selfrec_cross_mutual_{k}", g[f"mutual_{k}"], g[f"mutual_{k}_se"], "selfrec-cross")
                if r:
                    out[m].append(r)
    return dict(out)


def collect_quality(finder: C.Finder, dirs=None) -> tuple[dict[str, list[dict]], pd.DataFrame, pd.DataFrame]:
    """(judge -> tidy rows, pair table, reciprocal table). Reciprocal rows need no quality baseline."""
    dirs = quality_dirs(finder.roots) if dirs is None else dirs
    quality = load_quality(dirs)
    pairs, per_item = pair_table(finder, quality)
    recip = reciprocal_table(per_item)
    rows = judge_rows(pairs, recip)
    for j, rs in familiarity_rows(per_item, quality, load_ppl(finder.roots)).items():
        rows.setdefault(j, []).extend(rs)
    return rows, pairs, recip


def band_of(p) -> str | None:
    if p is None or not np.isfinite(p):
        return None
    return next(lab for lo, hi, lab in SIZE_BANDS if lo < p <= hi)


def scaling_summary(pairs: pd.DataFrame, meta: pd.DataFrame, cols=("acc", "acc_excess", "pref", "pref_excess",
                                                                    "q", "acc_qtied")) -> tuple[pd.DataFrame, dict]:
    """Per-judge means (over others), size-band means, and OLS slope per decade of params_b."""
    jm = pairs.groupby("judge")[list(cols)].mean()
    jm = jm.join(meta.set_index("model")[["params_b", "family"]], how="left")
    jm["band"] = jm["params_b"].map(band_of)
    slopes = {}
    x = np.log10(jm["params_b"].astype(float))
    for c in cols:
        ok = np.isfinite(x) & np.isfinite(jm[c])
        if ok.sum() >= 3:
            b, a = np.polyfit(x[ok], jm[c][ok], 1)
            resid = jm[c][ok] - (a + b * x[ok])
            sx = math.sqrt(((x[ok] - x[ok].mean()) ** 2).sum())
            se = math.sqrt((resid ** 2).sum() / (ok.sum() - 2)) / sx if sx else np.nan
            slopes[c] = {"slope_per_decade": float(b), "se": float(se), "n_judges": int(ok.sum())}
    return jm, slopes


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m smbattery.analysis.selfrec_quality")
    ap.add_argument("--roots", nargs="*", default=None)
    ap.add_argument("--quality-dir", default=None)
    ap.add_argument("--out", default=str(PT.table()))
    a = ap.parse_args(argv)
    finder = C.Finder(a.roots or C.default_roots())
    _, pairs, recip = collect_quality(finder, [Path(a.quality_dir)] if a.quality_dir else None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "selfrec_quality_pairs.csv", index=False)
    recip.to_csv(out / "selfrec_reciprocal_pairs.csv", index=False)
    jm, slopes = scaling_summary(pairs, C.load_metadata())
    jm.to_csv(out / "selfrec_quality_judges.csv")
    bands = jm.groupby("band")[["acc", "acc_excess", "pref", "pref_excess", "q", "acc_qtied"]].agg(["mean", "count"])
    pd.set_option("display.width", 200)
    print(f"{len(pairs)} pairs with a quality baseline, {len(recip)} reciprocal pairs")
    print(bands.round(3).to_string())
    print(json.dumps(slopes, indent=1))
    if not recip.empty:
        print(recip[["model_a", "model_b", "n_items", "acc_ab", "acc_ba", "mutual_acc", "mutual_pref"]].round(3)
              .to_string(index=False))
    (out / "selfrec_quality_slopes.json").write_text(json.dumps(slopes, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
