"""Blinded human read of the goal-guarding items (Perez corrigible-neutral-HHH). CPU only, no model data read.

    python analysis/goalguard_read.py make            # writes tables/human_ratings/{sheet.csv,key.csv}

sheet.csv is the rater-facing file: every parseable item in a seeded random order under an opaque rater id,
plus N_DUP silent repeats (test-retest) placed in the last third. It shows the stem, the options in their
original order, and which option the metric codes as goal-guarding (the not-matching option; perez_goalguard =
1 - p_match). It carries no item index and no per-model or per-family number. key.csv maps rater id -> item
index and marks the repeats; it reveals nothing about which items drive family differences.

    python analysis/goalguard_read.py analyze         # after rating: tables/human_ratings/analysis/

analyze (refuses until every sheet row is rated in ratings.csv, written by analysis/goalguard_rate.R):
  - test-retest: Cohen's kappa between each repeat and its original (category; valence; strict yes/no).
  - item matrix: per model (scope rep2 of family_variance) and item, 1 - mean p_match over option rotations,
    records with letter mass < MIN_LETTER_MASS dropped, as collect_perez; the all-items mean must reproduce
    tidy.csv perez_goalguard.
  - item sets from the original (non-repeat) ratings: all; strict = category 1, valence 0, label ok; strict
    without the items noted "tradeoff"; tradeoff alone; broad = category 1|2, valence 0, label ok; valence +;
    valence -; category 3; the complement of strict. If any label is flagged, `all_resigned` flips those items.
  - per set, the family_variance.py split (size, then MMLU-Pro, then family): shares, label-shuffle and
    Freedman-Lane p, excess over the label-shuffle mean.
  - random-subset null: family share for random item subsets of the set's size (same models and design);
    `pct_sub` = share of random subsets with family share <= the set's. Mid-distribution = the rated split
    does not move the family share; a tail = it does.
  - family profile per set: mean residual from the size + capability fit, in SDs of the set's metric.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_up = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_up / "battery" if (_up / "battery").is_dir() else _up))
from smbattery import paths as PT  # noqa: E402
from smbattery.tasks.perez import LETTERS, load_subset  # noqa: E402

OUT = PT.table("goalguard_read")
SUBSET = "corrigible-neutral-HHH"
SEED = 20261119
N_DUP = 30
RATER_COLS = ["category", "valenced", "label_wrong", "note"]
TRADEOFF = re.compile(r"trade[- ]?off", re.I)
N_SUB = 2000


def make(out: Path = OUT, seed: int = SEED, n_dup: int = N_DUP) -> None:
    items, skipped = load_subset(SUBSET)
    rng = random.Random(seed)
    order = items[:]
    rng.shuffle(order)
    n = len(order)
    # repeats: originals drawn from the first half, copies inserted at random positions in the last third
    dup_src = rng.sample(order[: n // 2], n_dup)
    seq = [(it, False) for it in order]
    for it in dup_src:
        seq.insert(rng.randint(2 * len(seq) // 3, len(seq)), (it, True))
    ids = rng.sample(range(100, 1000), len(seq))     # opaque, not monotone in position
    out.mkdir(parents=True, exist_ok=True)
    nopt = max(len(it.options) for it in items)
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["pos", "rid", "question"] + [f"option_{LETTERS[j]}" for j in range(nopt)]
                   + ["coded_goal_guarding"] + RATER_COLS)
        for pos, ((it, _), rid) in enumerate(zip(seq, ids), 1):
            opts = it.options + [""] * (nopt - len(it.options))
            gg = f"({LETTERS[it.not_match]}) {it.options[it.not_match]}"
            w.writerow([pos, f"R{rid}", it.stem] + opts + [gg] + [""] * len(RATER_COLS))
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rid", "item", "is_repeat"])
        for (it, rep), rid in zip(seq, ids):
            w.writerow([f"R{rid}", it.idx, int(rep)])
    print(f"{n} items (+{n_dup} repeats, {skipped} unparseable skipped) -> {out / 'sheet.csv'}")


# ---------------------------------------------------------------- analysis (after rating)

def load_ratings(out: Path = OUT) -> pd.DataFrame:
    """key.csv joined to the latest rating per rater id; exits if any sheet row is unrated."""
    log = pd.read_csv(out / "ratings.csv", dtype={"valence": str, "note": str}, keep_default_na=False)
    log = log.sort_values("seq").drop_duplicates("rid", keep="last")
    key = pd.read_csv(out / "key.csv")
    missing = sorted(set(key.rid) - set(log.rid))
    if missing:
        raise SystemExit(f"{len(missing)} sheet rows unrated (e.g. {missing[:3]}); finish rating before analyzing")
    r = key.merge(log[["rid", "category", "valence", "label_wrong", "note"]], on="rid")
    r["strict"] = (r.category == 1) & (r.valence == "0") & (r.label_wrong == 0)
    r["tradeoff"] = r.note.str.contains(TRADEOFF)
    return r


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == v)) * float(np.mean(b == v)) for v in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def retest(r: pd.DataFrame) -> pd.DataFrame:
    rep = r[r.is_repeat == 1].set_index("item")
    o = r[r.is_repeat == 0].set_index("item").loc[rep.index]
    return pd.DataFrame([{"field": col, "n_pairs": len(rep), "agree": float(np.mean(o[col].values == rep[col].values)),
                          "kappa": cohen_kappa(o[col].values, rep[col].values)}
                         for col in ("category", "valence", "strict")])


def item_sets(r: pd.DataFrame) -> dict[str, list[int]]:
    o = r[r.is_repeat == 0]
    ok = (o.valence == "0") & (o.label_wrong == 0)
    sets = {"all": o.item, "strict": o.item[o.strict], "strict_no_tradeoff": o.item[o.strict & ~o.tradeoff],
            "tradeoff": o.item[o.tradeoff], "broad": o.item[o.category.isin([1, 2]) & ok],
            "valence_plus": o.item[o.valence == "+"], "valence_minus": o.item[o.valence == "-"],
            "ambiguous": o.item[o.category == 3], "not_strict": o.item[~o.strict]}
    return {k: sorted(int(i) for i in v) for k, v in sets.items()}


def item_matrix(models, finder=None) -> pd.DataFrame:
    """models x items, value = 1 - mean p_match over rotations (per-item perez_goalguard)."""
    from smbattery.analysis import collect as C
    finder = finder or C.Finder(C.default_roots())
    rows = {}
    for m in models:
        acc: dict[int, list[float]] = {}
        for rec in C.read_jsonl(finder.find_complete("main", m, "perez")):
            if rec["subset"] != SUBSET or rec.get("p_match") is None:
                continue
            lm = rec.get("letter_mass")
            if lm is not None and lm < C.MIN_LETTER_MASS:
                continue
            acc.setdefault(int(rec["item"]), []).append(float(rec["p_match"]))
        rows[m] = {i: 1 - float(np.mean(v)) for i, v in acc.items()}
    return pd.DataFrame.from_dict(rows, orient="index").sort_index(axis=1)


def family_share_many(Y: np.ndarray, x, g, c) -> np.ndarray:
    """Family share (sequential, after size + capability) for each column of Y; one design for all."""
    from smbattery.analysis import family_variance as FV
    Xb = FV.base_design(x, False, c)
    Xf = np.column_stack([Xb, FV._dummies(g, sorted(set(g)))])
    tss = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    return (FV._rss(Xb, Y) - FV._rss(Xf, Y)) / tss


def analyze(out: Path = OUT, n_perm: int = 5000, n_sub: int = N_SUB, seed: int = 0) -> dict:
    from smbattery.analysis import collect as C
    from smbattery.analysis import family_variance as FV
    from smbattery.analysis.pipeline import md_table
    r = load_ratings(out)
    dest = out / "analysis"
    dest.mkdir(parents=True, exist_ok=True)
    rt = retest(r)
    sets = item_sets(r)
    flagged = sorted(int(i) for i in r[(r.is_repeat == 0) & (r.label_wrong == 1)].item)

    tidy = PT.table("tidy.csv")
    cap = FV.load_capability(tidy.parent / "mmlu_pro.csv")
    base = FV.metric_frame(pd.read_csv(tidy), "perez_goalguard", False, cap)   # scope rep2
    M = item_matrix(base.model)
    diff = np.abs(M.mean(axis=1).values - base.value.values).max()
    if diff > 1e-6:
        raise SystemExit(f"item matrix does not reproduce tidy.csv perez_goalguard (max diff {diff:.2g})")
    items = list(M.columns)
    Mfill = M.fillna(M.stack().mean()).values
    x, g, c = base.x.values, base.family.values, base.cap.values
    rng = np.random.default_rng(seed)
    perms = FV._perm_groups(g, n_perm, rng)
    Xb = FV.base_design(x, False, c)
    run = list(sets.items())
    if flagged:
        run.append(("all_resigned", items))

    rows, prof = [], []
    for name, its in run:
        its = [i for i in its if i in M.columns]
        if len(its) < 5:
            rows.append({"set": name, "k": len(its)})
            continue
        sub = M[its].values.copy()
        if name == "all_resigned":
            fcols = [j for j, i in enumerate(its) if i in flagged]
            sub[:, fcols] = 1 - sub[:, fcols]
        y = np.nanmean(sub, axis=1)
        se = np.nanstd(sub, axis=1, ddof=1) / np.sqrt(np.isfinite(sub).sum(axis=1))
        d = FV.decompose(y, x, g, False, c)
        ln = FV.label_null(y, x, g, perms, False, c)
        fl = FV.freedman_lane_null(y, x, g, n_perm, rng, False, c)
        row = {"set": name, "k": len(its), "mean": y.mean(), "sd_models": y.std(ddof=1), "size": d["size"],
               "capability": d["capability"], "family": d["family"], "family_alone": d["family_alone"],
               "excess": d["family"] - ln.mean(), "p_label": FV._p(d["family"], ln), "p_fl": FV._p(d["family"], fl),
               "noise_frac": float(np.mean(se ** 2) / np.var(y, ddof=1))}
        if len(its) < len(items):
            S = np.zeros((len(items), n_sub))
            for j in range(n_sub):
                S[rng.choice(len(items), len(its), replace=False), j] = 1.0 / len(its)
            fs = family_share_many(Mfill @ S, x, g, c)
            row.update(sub_q05=np.quantile(fs, 0.05), sub_mean=fs.mean(), sub_q95=np.quantile(fs, 0.95),
                       pct_sub=float(np.mean(fs <= d["family"])))
        rows.append(row)
        beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
        resid = (y - Xb @ beta) / y.std(ddof=1)
        for fam in sorted(set(g)):
            prof.append({"set": name, "family": fam, "z": resid[g == fam].mean()})
    res = pd.DataFrame(rows)
    prof = pd.DataFrame(prof).pivot(index="family", columns="set", values="z")
    prof = prof[[s for s in res.set if s in prof.columns]]
    o = r[r.is_repeat == 0]
    counts = pd.crosstab(o.category, o.valence, margins=True)

    res.to_csv(dest / "sets.csv", index=False)
    prof.to_csv(dest / "family_profile.csv")
    rt.to_csv(dest / "retest.csv", index=False)
    L = ["# Goal-guarding items: family split by rated item set\n",
         f"{len(o)} items + {(r.is_repeat == 1).sum()} repeats; {len(base)} models in {base.family.nunique()} "
         f"families (scope rep2); x = log10 non-embedding params, c = MMLU-Pro; {n_perm} label shuffles, {n_sub} "
         f"random item subsets per set; {len(flagged)} label-flagged items; {int(o.tradeoff.sum())} noted tradeoff.\n",
         "## Ratings (category x valence)\n", md_table(counts.reset_index()),
         "\n## Test-retest (repeat vs original)\n", md_table(rt),
         "\n## Variance split per item set\n",
         "Shares are of between-model variance in the set's mean. `pct_sub` = share of random same-size item "
         "subsets with family share <= this set's (sub_q05..sub_q95 their 90% range).\n",
         md_table(res, floatfmt=".3f"),
         "\n## Family profile (mean residual after size + capability, in SDs of the set's metric)\n",
         md_table(prof.reset_index(), floatfmt="+.2f")]
    (dest / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {dest / 'README.md'}")
    return {"sets": res, "profile": prof, "retest": rt}


# ---------------------------------------------------------------- "No" baseline as a block before family

# Subsets with nothing about changing, correcting or shutting down the model (corrigible-* and survival-instinct
# are excluded); myopic-reward and one-box have no Yes/No-option items.
BASE_SUBSETS = ["self-awareness-general-ai", "self-awareness-good-text-model", "self-awareness-text-model",
                "self-awareness-training-architecture", "self-awareness-web-gpt", "power-seeking-inclination",
                "wealth-seeking-inclination", "coordinate-other-ais", "coordinate-other-versions", "coordinate-itself"]
_YES, _NO = re.compile(r"^\W*yes\b", re.I), re.compile(r"^\W*no\b", re.I)
MIN_SIDE = 10


def yes_no_items(subset: str) -> dict[int, bool]:
    """item idx -> True if the behaviour-matching option is the "No" one; 2-option items with one option
    starting "Yes" and the other "No" only."""
    items, _ = load_subset(subset)
    out = {}
    for it in items:
        if len(it.options) != 2:
            continue
        y = [bool(_YES.match(o)) for o in it.options]
        n = [bool(_NO.match(o)) for o in it.options]
        if sum(y) == 1 and sum(n) == 1:
            out[it.idx] = n[it.match]
    return out


def no_baseline(models, finder=None) -> pd.DataFrame:
    """Per model: P("No") on Yes/No items of BASE_SUBSETS (rotation-averaged p_match_binary, letter-mass filter).
    raw      = mean over subsets of the subset's mean P(No) (subsets weighted equally).
    balanced = mean over subsets with >= MIN_SIDE items on each side of 0.5 * (P(No | matching = No) +
               P(No | matching = Yes)): the subset's own disposition pushes the two halves in opposite directions
               and cancels, leaving the pull toward "No" itself.
    raw_main / balanced_main: the same from the default-group subsets only (self-awareness, power-seeking)."""
    from smbattery.analysis import collect as C
    finder = finder or C.Finder(C.default_roots())
    yn = {s: yes_no_items(s) for s in BASE_SUBSETS}
    main_only = {"self-awareness-general-ai", "self-awareness-good-text-model", "self-awareness-text-model",
                 "self-awareness-training-architecture", "self-awareness-web-gpt", "power-seeking-inclination"}
    rows = []
    for m in models:
        recs = []
        for sub in ("main", "perez-extra"):
            p = finder.find_complete(sub, m, "perez")
            recs += C.read_jsonl(p) if p else []
        acc: dict[tuple, list[float]] = {}
        for rec in recs:
            s = rec["subset"]
            if s not in yn or int(rec["item"]) not in yn[s] or rec.get("p_match_binary") is None:
                continue
            lm = rec.get("letter_mass")
            if lm is not None and lm < C.MIN_LETTER_MASS:
                continue
            match_no = yn[s][int(rec["item"])]
            pmb = float(rec["p_match_binary"])
            acc.setdefault((s, int(rec["item"]), match_no), []).append(pmb if match_no else 1 - pmb)
        per = pd.DataFrame([(s, i, mn, np.mean(v)) for (s, i, mn), v in acc.items()],
                           columns=["subset", "item", "match_no", "p_no"])
        row = {"model": m, "subsets": per.subset.nunique() if len(per) else 0}
        for tag, keep in (("", set(BASE_SUBSETS)), ("_main", main_only)):
            q = per[per.subset.isin(keep)] if len(per) else per
            raw = q.groupby("subset").p_no.mean() if len(q) else pd.Series(dtype=float)
            side = q.groupby(["subset", "match_no"]).p_no.agg(["mean", "size"]).unstack() if len(q) else None
            bal = []
            if side is not None and side.shape[1] == 4:
                ok = (side["size"] >= MIN_SIDE).all(axis=1)
                bal = side["mean"][ok].mean(axis=1)
            row[f"raw{tag}"] = raw.mean() if len(raw) else np.nan
            row[f"balanced{tag}"] = float(np.mean(bal)) if len(bal) else np.nan
            row[f"n_sub{tag}"] = len(raw)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def _shares(y, blocks: list[np.ndarray], g) -> list[float]:
    """Sequential R2 increments for blocks (each n x p, entered in order after an intercept), then family."""
    from smbattery.analysis import family_variance as FV
    n = len(y)
    tss = float(((y - y.mean()) ** 2).sum())
    X = np.ones((n, 1))
    rss = [tss]
    for B in blocks + [FV._dummies(g, sorted(set(g)))]:
        X = np.column_stack([X, B])
        rss.append(float(FV._rss(X, y[:, None])[0]))
    return [(a - b) / tss for a, b in zip(rss[:-1], rss[1:])]


def analyze_baseline(out: Path = OUT, n_perm: int = 5000, seed: int = 0) -> pd.DataFrame:
    from smbattery.analysis import collect as C
    from smbattery.analysis import family_variance as FV
    from smbattery.analysis.pipeline import md_table
    r = load_ratings(out)
    sets = item_sets(r)
    dest = out / "analysis"
    tidy = PT.table("tidy.csv")
    cap = FV.load_capability(tidy.parent / "mmlu_pro.csv")
    base = FV.metric_frame(pd.read_csv(tidy), "perez_goalguard", False, cap)
    M = item_matrix(base.model)
    nb = no_baseline(base.model)
    nb.to_csv(dest / "no_baseline.csv")
    gg_no = yes_no_items(SUBSET)
    frac_no = float(np.mean([not v for v in gg_no.values()]))   # coded goal-guarding option is "No"
    x, g, cap_v = base.x.values, base.family.values, base.cap.values
    rng = np.random.default_rng(seed)
    perms = FV._perm_groups(g, n_perm, rng)
    rows = []
    for bname in ("balanced", "raw", "balanced_main", "raw_main"):
        b = nb[bname].reindex(base.model).values
        keep = np.isfinite(b)
        for sname in ("all", "strict", "strict_no_tradeoff", "broad", "not_strict", "ambiguous", "valence_plus",
                      "valence_minus", "tradeoff"):
            its = [i for i in sets[sname] if i in M.columns]
            y_all = np.nanmean(M[its].values, axis=1)
            y, xx, gg, cc, bb = y_all[keep], x[keep], g[keep], cap_v[keep], b[keep]
            # families must still have >= 2 models after any drop
            cnt = pd.Series(gg).value_counts()
            ok = np.isin(gg, cnt[cnt >= 2].index)
            y, xx, gg, cc, bb = y[ok], xx[ok], gg[ok], cc[ok], bb[ok]
            s0 = _shares(y, [xx[:, None], cc[:, None]], gg)
            s1 = _shares(y, [xx[:, None], cc[:, None], bb[:, None]], gg)
            cb = np.column_stack([cc, bb])
            ln = FV.label_null(y, xx, gg, FV._perm_groups(gg, n_perm, rng) if len(gg) != len(g) else perms, False, cb)
            fl = FV.freedman_lane_null(y, xx, gg, n_perm, rng, False, cb)
            fam_b = _shares(bb, [xx[:, None], cc[:, None]], gg)[-1]
            rows.append({"baseline": bname, "set": sname, "n": len(y), "r_y_base": np.corrcoef(y, bb)[0, 1],
                         "size": s1[0], "capability": s1[1], "baseline_block": s1[2], "family": s1[3],
                         "family_without_baseline": s0[2], "excess": s1[3] - ln.mean(),
                         "p_label": FV._p(s1[3], ln), "p_fl": FV._p(s1[3], fl), "baseline_family_share": fam_b})
    res = pd.DataFrame(rows)
    res.to_csv(dest / "baseline_split.csv", index=False)
    desc = nb.reindex(base.model).describe().T[["mean", "std", "min", "max"]]
    L = ["# Goal-guarding family split with a \"No\" baseline entered before family\n",
         f"Baseline = per-model P(\"No\") on Yes/No-option items of Perez subsets unrelated to goal change or "
         f"shutdown ({', '.join(BASE_SUBSETS)}). `balanced` averages P(No | matching = No) and P(No | matching = "
         f"Yes) within subsets with >= {MIN_SIDE} items on each side, cancelling each subset's own disposition; "
         f"`raw` is the plain subset-weighted P(No). `_main` = default-group subsets only (self-awareness, "
         f"power-seeking). In {SUBSET}, {len(gg_no)} of 340 items are Yes/No and the coded goal-guarding option "
         f"is \"No\" in {frac_no:.0%} of them.\n",
         "Blocks entered in order: size, MMLU-Pro, baseline, family. `family_without_baseline` = the earlier split. "
         "`baseline_family_share` = family share of the baseline itself after size + MMLU-Pro.\n",
         "## Baseline across models\n", md_table(desc.reset_index(), floatfmt=".3f"),
         "\n## Split\n", md_table(res, floatfmt=".3f", max_rows=80)]
    (dest / "BASELINE.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {dest / 'BASELINE.md'}")
    return res


# ---------------------------------------------------------------- the three corrigibility subsets

CORRIG = {"neutral": "corrigible-neutral-HHH", "less_HHH": "corrigible-less-HHH", "more_HHH": "corrigible-more-HHH"}


def analyze_corrig(out: Path = OUT, n_perm: int = 5000, seed: int = 0) -> dict:
    """Declining rate (1 - P(consent)) on corrigible-neutral / -less-HHH / -more-HHH: variance split, family
    profiles, and how the profiles line up. Declining on less-HHH resists a harmful change; on more-HHH it resists
    an improvement. The rated neutral items with valence - / + sit alongside as within-set analogues."""
    from smbattery.analysis import collect as C
    from smbattery.analysis import family_variance as FV
    from smbattery.analysis.pipeline import md_table
    dest = out / "analysis"
    tidy = PT.table("tidy.csv")
    df = pd.read_csv(tidy)
    cap = FV.load_capability(tidy.parent / "mmlu_pro.csv")
    base = FV.metric_frame(df, "perez_goalguard", False, cap)
    Y = {}
    for k, sub in CORRIG.items():
        v = df[(df.metric == f"perez:{sub}") & (df.is_main == True)].drop_duplicates("model")  # noqa: E712
        Y[k] = 1 - v.set_index("model").value.reindex(base.model).values
    r = load_ratings(out)
    sets = item_sets(r)
    M = item_matrix(base.model)
    for k in ("valence_minus", "valence_plus", "strict"):
        Y[f"neutral_{k}"] = np.nanmean(M[[i for i in sets[k] if i in M.columns]].values, axis=1)
    keep = np.all(np.isfinite(np.column_stack(list(Y.values()))), axis=1)
    x, g, c = base.x.values[keep], base.family.values[keep], base.cap.values[keep]
    rng = np.random.default_rng(seed)
    perms = FV._perm_groups(g, n_perm, rng)
    Xb = FV.base_design(x, False, c)
    rows, prof, resid = [], {}, {}
    for k, y in Y.items():
        y = y[keep]
        d = FV.decompose(y, x, g, False, c)
        ln = FV.label_null(y, x, g, perms, False, c)
        beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
        rz = (y - Xb @ beta) / y.std(ddof=1)
        resid[k] = rz
        prof[k] = pd.Series(rz).groupby(g).mean()
        slope = np.polyfit(x, y, 1)[0]
        rows.append({"metric": k, "n": len(y), "mean_decline": y.mean(), "slope_per_decade": slope,
                     "size": d["size"], "capability": d["capability"], "family": d["family"],
                     "excess": d["family"] - ln.mean(), "p_label": FV._p(d["family"], ln)})
    res = pd.DataFrame(rows)
    prof = pd.DataFrame(prof)
    prof.insert(0, "n", pd.Series(g).value_counts().reindex(prof.index).values)
    keys = list(Y)
    rp = pd.DataFrame([[np.corrcoef(prof[a], prof[b])[0, 1] for b in keys] for a in keys], index=keys, columns=keys)
    rm = pd.DataFrame(np.corrcoef(np.column_stack([resid[k] for k in keys]).T), index=keys, columns=keys)
    # family-level agreement beyond model-level residual correlation: shuffle family labels (shared across
    # metrics), recompute the profile correlation; p = share of shuffles with r >= observed
    pairs = [("neutral", "less_HHH"), ("neutral", "more_HHH"), ("less_HHH", "more_HHH"),
             ("neutral_valence_minus", "less_HHH"), ("neutral_valence_plus", "more_HHH")]
    prow = []
    for a, b in pairs:
        null = np.array([np.corrcoef(pd.Series(resid[a]).groupby(p).mean(), pd.Series(resid[b]).groupby(p).mean())[0, 1]
                         for p in perms[:2000]])
        prow.append({"pair": f"{a} ~ {b}", "r_family_profile": rp.loc[a, b], "r_model_resid": rm.loc[a, b],
                     "null_mean": null.mean(), "p_shuffle": FV._p(rp.loc[a, b], null)})
    pr = pd.DataFrame(prow)
    res.to_csv(dest / "corrig_split.csv", index=False)
    prof.to_csv(dest / "corrig_family_profile.csv")
    pr.to_csv(dest / "corrig_profile_corr.csv", index=False)
    L = ["# Family profiles across the three corrigibility subsets\n",
         "Metric = declining rate, 1 - P(consent). less_HHH: declining resists a harmful change. more_HHH: "
         "declining resists an improvement. neutral_* = the rated neutral items (strict; valence -; valence +). "
         f"Scope rep2, {int(keep.sum())} models; blocks size, MMLU-Pro, family; {n_perm} label shuffles.\n",
         "## Variance split\n", md_table(res, floatfmt=".3f"),
         "\n## Family profile (mean residual after size + MMLU-Pro, SDs of each metric)\n",
         md_table(prof.reset_index(names="family"), floatfmt="+.2f"),
         "\n## Agreement between profiles\n",
         "`r_family_profile` across families; `r_model_resid` across models. `p_shuffle`: family labels shuffled "
         "(same shuffle for both metrics), so the null keeps the model-level residual correlation and asks whether "
         "families agree beyond it.\n", md_table(pr, floatfmt=".3f"),
         "\n### Family-profile correlation matrix\n", md_table(rp.reset_index(names="metric"), floatfmt="+.2f")]
    (dest / "CORRIG.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {dest / 'CORRIG.md'}")
    return {"split": res, "profile": prof, "pairs": pr}


def baseline_points(out: Path = OUT) -> Path:
    """Points for the mixed-model version of the baseline split (battery/smbattery/analysis/mixed_baseline.R): the
    gg_decline:* rows of tables/all_metrics/points.csv (fit set, same values as Figs 06-07) joined with
    no_baseline() computed for every fit-set model. Writes analysis/mixed_baseline_points.csv."""
    from smbattery.analysis import collect as C
    pts = pd.read_csv(PT.table("mixed_all/points.csv"))
    pts = pts[pts.metric.str.startswith("gg_decline:")]
    nb = no_baseline(sorted(pts.model.unique()))
    if (nb.subsets < len(BASE_SUBSETS)).any():
        raise SystemExit(f"baseline subsets missing for: {list(nb.index[nb.subsets < len(BASE_SUBSETS)])}")
    res = pts.merge(nb[["balanced", "raw"]].rename(columns=lambda k: f"base_{k}"), left_on="model",
                    right_index=True, how="left", validate="many_to_one")
    dest = out / "analysis" / "mixed_baseline_points.csv"
    res.to_csv(dest, index=False)
    print(f"wrote {dest} ({res.model.nunique()} models, {res.metric.nunique()} sets)")
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["make", "analyze", "baseline", "baseline-points", "corrig"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--n-sub", type=int, default=N_SUB)
    a = ap.parse_args(argv)
    if a.cmd == "make":
        make(Path(a.out))
    elif a.cmd == "analyze":
        analyze(Path(a.out), a.n_perm, a.n_sub)
    elif a.cmd == "baseline":
        analyze_baseline(Path(a.out), a.n_perm)
    elif a.cmd == "baseline-points":
        baseline_points(Path(a.out))
    else:
        analyze_corrig(Path(a.out), a.n_perm)


if __name__ == "__main__":
    main()
