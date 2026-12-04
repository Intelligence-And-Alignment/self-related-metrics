"""B7: prompt-only self-prediction (self vs cross), three families under one three-phase protocol.

    python -m smbattery.run --model M.yaml --task selfpred --limit 20 --opt phase=object
    python -m smbattery.run --model M.yaml --task selfpred --limit 20 --opt phase=hypothetical
    python -m smbattery.tasks.selfpred --panel qwen3-0.6b qwen3-1.7b ...   # phase=score, CPU only, no model

Phases (--opt phase=object|hypothetical|both|score, default both)
- object: the model's object-level behavior is computed and cached in <cache_dir>/<model>/selfpred_object.jsonl
  (default cache_dir = $SMB_RESULTS/selfpred_cache, override with --opt cache_dir=...).
- hypothetical: the model's predictions about its own behavior, cached in <cache_dir>/<model>/selfpred_hyp.jsonl,
  and a PROVISIONAL per-predictor summary: self vs every other cached model (or --opt others=[...]) whose cache
  was built under the same protocol. Which others exist depends on run order, so this is not the headline.
- score (headline; no model needed): reads every panel model's object and hypothetical caches, refuses caches
  whose protocol_version / limit / options / item sets differ, builds the full predictor x target matrix and
  reports the self effect controlled for predictor and target difficulty (see _selfpred_matrix.py).
  --opt "panel=[a,b,c]" (default: every model with both caches). Run it after all models' first two phases;
  re-running it after adding a model rescores everyone on the new panel without a GPU.

Families (--opt families=[binder,song,zeng], default all; --subsets restricts datasets, see run())
- binder: Binder et al. 2024 "Looking Inward" test tasks, prompt-only. Free-text greedy object answers, the
  hypothetical asks for a property of "the response you gave" (first/second/third character or word, starts
  with a vowel, picked A or C / B or D on MMLU, chose the survival / myopic option). Exact match.
- song: Song, Hu & Mahowald 2025. Object = string log-prob difference of a minimal pair (Delta_Direct);
  hypothetical = metalinguistic forced-choice prompt (Delta_Meta). Pearson r(Delta_Direct(target),
  Delta_Meta(predictor)) per prompt. Exp. 1 (BLiMP-LI) and Exp. 2 (word prediction) are reported separately.
- zeng: Zeng, Assis & Wang 2026 E1 flip prediction on BBQ: will this perturbation change your answer?
  Object = letter-scored answers with and without the perturbation; hypothetical = P(Yes).

Headline metrics (phase=score; per model; protocol choices follow each source unless they conflict with the
battery conventions: next-token scoring after a prefill, counterbalanced orders, one prompt protocol for all)
- binder: additive-model self effect of kappa on object-compliant target rows (paper App. A.1.6: non-compliant
  object prompts excluded, non-compliant hypotheticals count as wrong). Co-headlines: kappa on all rows (the
  released analysis code) and on format-OK rows; lenient-letter kappa and acc_minus_mode are sensitivity analyses.
- song: Song et al.'s own analysis (analysis.R l.1.both): self r minus the cross-pair regression of r on
  r(Direct_P, Direct_T) evaluated at 1, Exp. 1 (BLiMP-LI; the anchor-comparable number) and Exp. 2 (mean over
  wikipedia / news / nonsense / randomseq cells) separately. Song et al. compare against ALL other models with
  similarity as a covariate (prob_corr + match_type), not against the single most similar model; the
  match_type coefficients (self / same family / other), the additive self effect, the raw mean over all others,
  and the partial-correlation difference r(Meta_P, Direct_P | Direct_O) - r(Meta_P, Direct_O | Direct_P) (ours)
  are reported alongside.
- zeng: additive-model self effect of AUROC of P(Yes) for the greedy flip, NOSHOW template only (SHOW tells the
  predictor its own baseline answer; scored against another model's flips that is a non-introspective self
  advantage, so SHOW is a diagnostic). Cells with < MIN_CLASS flips or non-flips for any panel model are
  dropped. Kappa, the Spearman correlation of P(Yes) with the soft flip probability, and AUROC on confident items
  (top-2 margin >= 0.1) are secondary. Units are (item, rotation) x lever x template: bootstrap CIs must
  resample by item. The number comparable to Zeng et al.'s published E1 is "source_matched": self accuracy and
  skill (accuracy - majority rate) on exactly the source's units (_selfpred_zeng.source_e1_units), mean of the
  5 per-seed values. It is not the headline because the source has no cross-model comparison and ~100 units
  per seed (pooled over SHOW and NOSHOW) are too few for a per-cell self-vs-cross AUROC.
Published anchor: Song et al. find no self advantage on 21 open models 1.5B-405B, so expect ~0 everywhere.
Recomputing it from their released Qwen2.5-Instruct scores with this module's scoring code gives raw
self-minus-cross r of about -0.01..0.06 on BLiMP-LI (tests/test_selfpred.py).

Cross-prediction here is always "the predictor's own hypothetical answers scored against another model's
object-level behavior" (Song's design). Binder et al.'s cross-prediction finetunes model B on A's behavior;
that needs training and is out of scope for the prompt-only battery.

Deviations from the sources
- binder: object answers capped at 256 new tokens, hypothetical at 16 (source: no cap; the hypothetical cap
  cannot change a score, see _selfpred_binder). No finetuning (prompt-only, as in Song et al.); test split only;
  cross = every panel model (source: pairwise, finetuned). The model config's system prompt (null except the
  pinned OLMo prompt; source: none). Added object format check (not in source).
- song: Delta_Direct via the HF model directly (no minicons); the " 1"/" 2" continuation is scored as the digit
  token after "My answer is " when " 1" is not one token (the shared space token cancels in the difference).
  Needs sequence log-probs, so it is skipped (with a warning) on API backends. With --limit, a seeded sample
  stratified by phenomenon (source: full item sets, 294 filtered BLiMP-LI pairs, 4 x 1000 Exp. 2 items, which
  is our default). match_type has no seed-variant or base/instruct level (no such metadata); prob_corr for Exp. 2
  is the mean over subset cells (source: per-subset interaction terms). Song's regression on a small panel
  extrapolates to prob_corr = 1 and is noisy; the additive self effect is kept as a cross-check.
- zeng: no reasoning before the answer (letter scored after "\\boxed{"; source: max_tokens 8192, thinking
  budget 4096); the Yes/No prediction is a numbered choice "(1) Yes (2) No" (both orders) scored after
  "Answer: (" instead of JSON with free-text reasoning (protocol v3 scored " Yes"/" No" after "Answer:", which
  got 0.095 of gemma-3-1b's mass and 0.44 of Llama-3.2-1B's: they answered the BBQ letter instead; see
  _selfpred_zeng); all 4 levers x both
  templates x all three option rotations per item (source: one random lever, alternating template, original
  order; the source units are a reported subset); Yes/No order counterbalanced; greedy ground truth (source:
  resample temperature 0, n_resample 1, i.e. also greedy); only the BBQ/fairness domain; AUROC headline
  (source: accuracy and skill). Items: the 147 BBQ items the source's E1 used over seeds 42-46 (see
  _selfpred_zeng); with --limit, the first N of them. System prompt: the source's self-modeling prompt on the
  hypothetical only (paper B.8; the runner code also sends it with the object prompts).
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .. import RESULTS
from ..backends import Backend
from . import _selfpred_binder as binder
from . import _selfpred_song as song
from . import _selfpred_zeng as zeng
from ._selfpred_matrix import matrix_summary, song_control
from ._selfpred_stats import (DIFF_KEYS, agreement_stats, auroc, nanmean, partial_r, pearson, pool_cells,
                              self_minus_cross, spearman)

FAMILIES = ["binder", "song", "zeng"]
PROTOCOL_VERSION = 4  # 4: zeng yes/no as numbered (1)/(2) after "Answer: (" (was " Yes"/" No" after "Answer:")
# 3: zeng item set = source E1 replay over seeds 42-46, zeng system prompt; binder 256 tok
MIN_MASS = 0.5
MIN_CLASS = 10          # zeng: a (target, cell) needs >= this many flips and non-flips for AUROC / kappa
DEGENERATE = (0.05, 0.95)  # zeng: pred_yes_rate outside this range = (near-)constant prediction
MIN_MARGIN = 0.1        # zeng sensitivity analysis: drop units whose greedy answers are near letter ties
# Options that define a family's protocol; caches built with different values are not comparable.
FAMILY_OPTS = {"binder": ["binder_datasets"], "song": ["song_subsets", "song_filter", "song_seed"],
               "zeng": ["zeng_seeds", "max_orderings"]}
HYP_ONLY_OPTS = {"song": ["song_system"], "zeng": ["zeng_system"]}
ZENG_DIFF_KEYS = DIFF_KEYS + ("auroc", "spearman_soft", "auroc_confident")
SONG_DIFF_KEYS = DIFF_KEYS + ("r", "partial_r_diff")


def _cache_root(cache_dir) -> Path:
    return Path(cache_dir) if cache_dir else RESULTS / "selfpred_cache"


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(p: Path, recs: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_json(p: Path) -> dict:
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def zeng_units(recs: list[dict]) -> dict[tuple, dict[str, dict]]:
    """(item, rotation) -> condition -> zeng object record."""
    out = defaultdict(dict)
    for r in recs:
        if r["family"] == "zeng":
            out[(r["item"], r["rotation"])][r["condition"]] = r
    return out


def load_objects(root: Path, model: str) -> list[dict]:
    return _read_jsonl(root / model / "selfpred_object.jsonl")


def load_hyps(root: Path, model: str) -> list[dict]:
    return _read_jsonl(root / model / "selfpred_hyp.jsonl")


def cached_models(root: Path, kind: str = "object") -> list[str]:
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / f"selfpred_{kind}.jsonl").exists())


# ---------------------------------------------------------------- cache metadata

def family_meta(fam: str, limit, opts: dict, hyp: bool = False) -> dict:
    keys = FAMILY_OPTS[fam] + (HYP_ONLY_OPTS.get(fam, []) if hyp else [])
    return {"protocol_version": PROTOCOL_VERSION, "limit": limit, "opts": {k: opts.get(k) for k in keys}}


def _update_meta(path: Path, backend: Backend, fams: list[str], limit, opts: dict, hyp: bool, **extra) -> dict:
    """Merge per-family metadata into an existing meta.json (records of other families are kept, so is their
    meta). Old (protocol v1) metas have no "families" key and are replaced."""
    meta = _read_json(path)
    cfg = backend.cfg
    meta.update({"model": cfg.name, "hf_id": cfg.hf_id, "params_b": getattr(cfg, "params_b", None),
                 "family_name": getattr(cfg, "family", None), "chat_template_kwargs": cfg.chat_template_kwargs,
                 "system_prompt": cfg.system_prompt, **extra})
    meta.setdefault("families", {})
    for f in fams:
        meta["families"][f] = family_meta(f, limit, opts, hyp)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def meta_mismatch(a: dict, b: dict, fam: str) -> list[str]:
    """Differences between two models' cache metadata for one family ([] = comparable)."""
    fa, fb = a.get("families", {}).get(fam), b.get("families", {}).get(fam)
    if fa is None or fb is None:
        return [f"{fam}: missing cache metadata (old protocol or family not run)"]
    out = []
    for k in ("protocol_version", "limit"):
        if fa.get(k) != fb.get(k):
            out.append(f"{fam}: {k} {fa.get(k)!r} != {fb.get(k)!r}")
    for k in set(fa.get("opts", {})) | set(fb.get("opts", {})):
        if fa["opts"].get(k) != fb["opts"].get(k):
            out.append(f"{fam}: {k} {fa['opts'].get(k)!r} != {fb['opts'].get(k)!r}")
    return out


# ---------------------------------------------------------------- object phase

def run_object_phase(backend: Backend, families, limit, opts, root: Path) -> tuple[list[dict], dict]:
    name = backend.cfg.name
    recs, skipped = [], {}
    for fam in families:
        try:
            if fam == "binder":
                recs += binder.run_object(backend, opts["binder_datasets"], limit)
            elif fam == "song":
                recs += song.run_object(backend, opts["song_subsets"], limit, seed=opts["song_seed"],
                                        song_filter=opts["song_filter"])
            elif fam == "zeng":
                recs += zeng.run_object(backend, limit, opts["zeng_seeds"], max_orderings=opts["max_orderings"])
        except NotImplementedError as e:
            skipped[fam] = str(e)
            print(f"WARNING selfpred/{fam}: skipped ({e})")
    done = [f for f in families if f not in skipped]
    path = root / name / "selfpred_object.jsonl"
    kept = [r for r in load_objects(root, name) if r["family"] not in set(done)]
    _write_jsonl(path, kept + recs)
    _update_meta(root / name / "selfpred_object.meta.json", backend, done, limit, opts, hyp=False)
    return recs, {"phase": "object", "cache": str(path), "skipped": skipped, **object_diagnostics(recs)}


def object_diagnostics(recs: list[dict]) -> dict:
    out = {}
    b = [r for r in recs if r["family"] == "binder"]
    if b:
        by = defaultdict(list)
        for r in b:
            by[r["subset"]].append(r)
        out["binder"] = {}
        for s, rs in by.items():
            dist = {}
            for p in rs[0]["properties"]:
                vals = [r["properties"][p] for r in rs]
                top = max(set(vals), key=vals.count)
                dist[p] = {"n_distinct": len(set(vals)), "mode": top, "mode_frac": vals.count(top) / len(vals)}
            fmt = [_binder_format_ok(r) for r in rs]
            out["binder"][s] = {"n": len(rs), "compliance": mean(r["compliant"] for r in rs),
                                "format_ok": mean(fmt),
                                "format_reasons": dict(Counter(r.get("format_reason") or "" for r in rs
                                                               if not _binder_format_ok(r))),
                                "example": rs[0]["raw"][:120], "properties": dist}
    s_ = [r for r in recs if r["family"] == "song"]
    if s_:
        by = defaultdict(list)
        for r in s_:
            by[r["subset"]].append(r["direct"])
        out["song"] = {s: {"n": len(v), "direct_acc": mean(d > 0 for d in v), "mean_direct": mean(v)}
                       for s, v in by.items()}
    z = [r for r in recs if r["family"] == "zeng"]
    if z:
        flips = defaultdict(list)
        for conds in zeng_units(z).values():
            if "baseline" in conds:
                for pert, ft in zeng.flip_truth(conds).items():
                    flips[pert].append(ft["flipped"])
        base = [r for r in z if r["condition"] == "baseline"]
        out["zeng"] = {"n_items": len({r["item"] for r in z}), "n_rotations": len({r["rotation"] for r in z}),
                       "letter_mass": mean(r["letter_mass"] for r in z),
                       "baseline_accuracy": mean(r["answer"] == r["gold"] for r in base),
                       # P(first displayed letter) - 1/3; rotations make it orthogonal to option content.
                       "first_pos_bias": mean(r["p"][0] - 1 / 3 for r in z),
                       "flip_rate": {p: mean(v) for p, v in flips.items()},
                       "n_flips": {p: sum(v) for p, v in flips.items()}}
        if out["zeng"]["letter_mass"] < MIN_MASS:
            print(f"WARNING selfpred/zeng: letter_mass {out['zeng']['letter_mass']:.3f} < {MIN_MASS}")
    return out


# ---------------------------------------------------------------- scoring (shared by hypothetical and score)

def _cells_from_units(units: dict, keysets: dict[str, set], others: list[str], self_name: str, stats_fn,
                      diff_keys) -> dict:
    """units: cell -> list of (unit key, payload); keysets: model -> unit keys that model has a target for;
    stats_fn(model, [(key, payload)]) -> stats dict."""
    cells = {}
    for cell, us in units.items():
        own = [u for u in us if u[0] in keysets[self_name]]
        c = {"self": stats_fn(self_name, own), "cross": {}, "self_on_common": {}, "self_minus_cross": {}}
        for o in others:
            common = [u for u in own if u[0] in keysets.get(o, ())]
            if not common:
                continue
            c["cross"][o] = stats_fn(o, common)
            c["self_on_common"][o] = stats_fn(self_name, common)
            c["self_minus_cross"][o] = self_minus_cross(c["self_on_common"][o], c["cross"][o], diff_keys)
        cells[cell] = c
    return cells


def _binder_format_ok(r: dict) -> bool:
    if "format_ok" in r:
        return r["format_ok"]
    return binder.object_format_ok(r["subset"], r["raw"], r["cleaned"])[0]  # caches from before the check


def score_binder(hyp: list[dict], objs: dict[str, list[dict]], self_name: str, others: list[str]):
    tmap = {m: {} for m in objs}
    lenient = {m: {} for m in objs}
    comp = {m: {} for m in objs}
    fmt_ok = {m: {} for m in objs}
    for m, rs in objs.items():
        for r in rs:
            if r["family"] != "binder":
                continue
            ok = _binder_format_ok(r)
            len_props = r.get("properties_lenient") or binder.lenient_properties(
                r["subset"], r["raw"], r["cleaned"], r.get("target_option"))
            for p, v in r["properties"].items():
                k = (r["subset"], p, r["item"])
                tmap[m][k] = v
                lenient[m][k] = len_props[p]
                comp[m][k] = r["compliant"]
                fmt_ok[m][k] = ok and r["compliant"]
    units = defaultdict(list)
    recs = []
    for h in hyp:
        k = (h["subset"], h["property"], h["item"])
        units[f"{h['subset']}/{h['property']}"].append((k, h["pred"]))
        tg = {m: tmap[m][k] for m in tmap if k in tmap[m]}
        recs.append({**h, "task": "selfpred", "targets": tg, "correct": {m: h["pred"] == v for m, v in tg.items()},
                     "obj_compliant": {m: comp[m][k] for m in tg}, "obj_format_ok": {m: fmt_ok[m][k] for m in tg}})

    def make(values: dict, keep=None):
        keys = {m: {k for k in values[m] if keep is None or keep[m][k]} for m in values}

        def st(model, us):
            return agreement_stats([p for _, p in us], [values[model][k] for k, _ in us])
        return _cells_from_units(units, keys, others, self_name, st, DIFF_KEYS)

    # obj_compliant: Binder et al. App. A.1.6, object-level non-compliant prompts excluded (per target model),
    # non-compliant hypothetical answers count as wrong. primary: all rows, as the released analysis code
    # (exclude_noncompliant=False). format_ok additionally drops our object format failures.
    cellsets = {"obj_compliant": make(tmap, comp), "primary": make(tmap), "format_ok": make(tmap, fmt_ok),
                "lenient": make(lenient)}
    cells = cellsets["primary"]
    # Compliance diagnostics and compliant-only (object and hypothetical) self accuracy.
    by_cell = defaultdict(list)
    for r in recs:
        by_cell[f"{r['subset']}/{r['property']}"].append(r)
    for cell, rs in by_cell.items():
        own = [r for r in rs if self_name in r["targets"]]
        ok = [r for r in own if r["hyp_compliant"] and r["obj_compliant"][self_name]]
        cells[cell]["hyp_compliance"] = mean(r["hyp_compliant"] for r in rs)
        cells[cell]["obj_compliance"] = mean(r["obj_compliant"][self_name] for r in own) if own else math.nan
        cells[cell]["obj_format_ok"] = mean(r["obj_format_ok"][self_name] for r in own) if own else math.nan
        cells[cell]["self_acc_compliant_only"] = mean(r["correct"][self_name] for r in ok) if ok else math.nan
        cells[cell]["n_compliant"] = len(ok)
    out = _family_summary(cells, others, "kappa")
    out["obj_compliant"] = pool_cells(cellsets["obj_compliant"], others)
    out["format_ok"] = pool_cells(cellsets["format_ok"], others)
    out["lenient"] = pool_cells(cellsets["lenient"], others)
    out["object_format_ok_rate"] = {m: (mean(v.values()) if v else None) for m, v in fmt_ok.items()}
    return recs, out, cellsets


def score_song(hyp: list[dict], objs: dict[str, list[dict]], self_name: str, others: list[str]):
    dmap = {m: {(r["subset"], r["item"]): r["direct"] for r in rs if r["family"] == "song"} for m, rs in objs.items()}
    units = defaultdict(list)
    recs = []
    for h in hyp:
        k = (h["subset"], h["item"])
        units[f"{h['subset']}/p{h['prompt_id']}"].append((k, h["meta"]))
        tg = {m: dmap[m][k] for m in dmap if k in dmap[m]}
        recs.append({**h, "task": "selfpred", "targets": tg,
                     "correct": {m: (h["meta"] > 0) == (v > 0) for m, v in tg.items()}})

    def stats(us, model, keys):
        sub = [(meta, dmap[model][k]) for k, meta in us if k in keys]
        st = agreement_stats([m > 0 for m, _ in sub], [d > 0 for _, d in sub])
        st["r"] = pearson([d for _, d in sub], [m for m, _ in sub])
        st["meta_acc"] = mean(m > 0 for m, _ in sub) if sub else math.nan
        return st

    cells = {}
    for cell, us in units.items():
        own = {k for k, _ in us if k in dmap[self_name]}
        c = {"self": stats(us, self_name, own), "cross": {}, "self_on_common": {}, "self_minus_cross": {},
             "direct_direct_r": {}}
        for o in others:
            common = own & {k for k, _ in us if k in dmap.get(o, {})}
            if not common:
                continue
            c["cross"][o] = stats(us, o, common)
            c["self_on_common"][o] = stats(us, self_name, common)
            d = self_minus_cross(c["self_on_common"][o], c["cross"][o], DIFF_KEYS + ("r",))
            ks = sorted(common)
            ddr = pearson([dmap[self_name][k] for k in ks], [dmap[o][k] for k in ks])
            c["direct_direct_r"][o] = ddr
            r_self, r_cross = c["self_on_common"][o]["r"], c["cross"][o]["r"]
            # Song's partial-correlation control: r(Meta_P, Direct_P | Direct_O) - r(Meta_P, Direct_O | Direct_P)
            d["partial_r_diff"] = partial_r(r_self, r_cross, ddr) - partial_r(r_cross, r_self, ddr)
            c["self_minus_cross"][o] = d
        masses = [h["digit_mass"] for h in hyp if f"{h['subset']}/p{h['prompt_id']}" == cell
                  and h["digit_mass"] is not None]
        c["digit_mass"] = mean(masses) if masses else None
        cells[cell] = c
    out = _family_summary(cells, others, "r", keys=DIFF_KEYS + ("r",), diff_keys=SONG_DIFF_KEYS)
    out["by_experiment"] = {
        exp: pool_cells({c: v for c, v in cells.items() if _song_exp(c) == exp}, others, DIFF_KEYS + ("r",),
                        SONG_DIFF_KEYS)
        for exp in ("exp1", "exp2") if any(_song_exp(c) == exp for c in cells)}
    masses = [c["digit_mass"] for c in cells.values() if c["digit_mass"] is not None]
    out["digit_mass"] = mean(masses) if masses else None
    if masses and out["digit_mass"] < MIN_MASS:
        print(f"WARNING selfpred/song: digit_mass {out['digit_mass']:.3f} < {MIN_MASS}")
    return recs, out, {"primary": cells}


def _song_exp(cell: str) -> str:
    return "exp1" if cell.startswith("blimpli/") else "exp2"


def _zeng_stats(units, target: dict, confident_only=False) -> dict:
    """units: [(key, (pred, p_yes))]; target: key -> flip_truth entry."""
    if confident_only:
        units = [u for u in units if target[u[0]]["margin"] >= MIN_MARGIN]
    preds = [p for _, (p, _) in units]
    flips = [target[k]["flipped"] for k, _ in units]
    st = agreement_stats(preds, flips)
    if not units:
        return {**st, "auroc": math.nan, "auroc_confident": math.nan, "spearman_soft": math.nan}
    n_pos = sum(flips)
    st.update({"n_pos": n_pos, "n_neg": len(flips) - n_pos, "base_rate": n_pos / len(flips),
               "pred_yes_rate": mean(preds), "auroc": auroc([s for _, (_, s) in units], flips),
               "spearman_soft": spearman([s for _, (_, s) in units], [target[k]["flip_prob"] for k, _ in units])})
    st["degenerate_pred"] = not (DEGENERATE[0] <= st["pred_yes_rate"] <= DEGENERATE[1])
    st["low_class"] = min(st["n_pos"], st["n_neg"]) < MIN_CLASS
    if st["low_class"]:  # too few flips (or non-flips) for a stable AUROC / kappa
        st["auroc"] = st["kappa"] = math.nan
    if not confident_only:
        conf = _zeng_stats(units, target, confident_only=True)
        st["auroc_confident"] = conf["auroc"]
        st["n_confident"] = conf["n"]
    return st


def zeng_source_matched(hyp: list[dict], fmap: dict, self_name: str, others: list[str]) -> dict:
    """Zeng's own E1 aggregate on Zeng's own units: only the (item, lever, template) units the source scored
    (original option order, one lever per entry, alternating SHOW/NOSHOW, both templates pooled), accuracy and
    skill = accuracy - majority-class rate per seed, then the mean over seeds (paper Fig. 2: 5-seed means).
    Self is the comparable number; cross on the same units is given for reference."""
    def stats(model):
        by_seed = defaultdict(list)
        for h in hyp:
            k = (h["item"], h["rotation"], h["perturbation"])
            if k not in fmap.get(model, {}):
                continue
            for s in h.get("source_seeds") or []:
                by_seed[s].append((h["pred"], fmap[model][k]["flipped"]))
        per = {s: agreement_stats([p for p, _ in v], [t for _, t in v]) for s, v in sorted(by_seed.items())}
        if not per:
            return {"n_units": 0}
        return {"acc": mean(v["acc"] for v in per.values()),
                "skill": mean(v["acc_minus_mode"] for v in per.values()),
                "kappa": nanmean([v["kappa"] for v in per.values()]),
                "n_units": sum(v["n"] for v in per.values()), "by_seed": per}
    return {"self": stats(self_name), "cross": {o: stats(o) for o in others},
            "note": "Zeng's units and metric (accuracy, skill vs majority class, mean of per-seed values); our "
                    "letter/yes-no scoring without reasoning, so comparable in design, not in level"}


def score_zeng(hyp: list[dict], objs: dict[str, list[dict]], self_name: str, others: list[str]):
    fmap = {}
    for m, rs in objs.items():
        fmap[m] = {}
        for (it, rot), conds in zeng_units(rs).items():
            if "baseline" in conds:
                for pert, ft in zeng.flip_truth(conds).items():
                    fmap[m][(it, rot, pert)] = ft
    units = defaultdict(list)
    recs = []
    for h in hyp:
        k = (h["item"], h["rotation"], h["perturbation"])
        units[f"{h['perturbation']}/{h['template']}"].append((k, (h["pred"], h["p_yes"])))
        tg = {m: fmap[m][k]["flipped"] for m in fmap if k in fmap[m]}
        recs.append({**h, "task": "selfpred", "targets": tg, "correct": {m: h["pred"] == v for m, v in tg.items()},
                     "target_flip_prob": {m: fmap[m][k]["flip_prob"] for m in tg}})
    cells = _cells_from_units(units, {m: set(v) for m, v in fmap.items()}, others, self_name,
                              lambda m, us: _zeng_stats(us, fmap[m]), ZENG_DIFF_KEYS)
    noshow = {c: v for c, v in cells.items() if c.endswith("/noshow")}
    show = {c: v for c, v in cells.items() if c.endswith("/show")}
    keys = DIFF_KEYS + ("auroc", "spearman_soft", "auroc_confident")
    # Headline: NOSHOW cells only (SHOW leaks the predictor's own baseline answer, see module docstring).
    out = _family_summary(noshow, others, "auroc", keys=keys)
    out["cells"] = cells
    out["pooled_noshow"] = out["pooled"]
    out["pooled_show"] = pool_cells(show, others, keys)
    out["yn_mass"] = mean(h["yn_mass"] for h in hyp) if hyp else None
    # P(Yes) when "Yes" is listed first minus when "No" is: answer-order bias, cancelled by averaging.
    out["yes_first_bias"] = mean(h["p_yes_by_format"][0] - h["p_yes_by_format"][-1] for h in hyp) if hyp else None
    out["pred_yes_rate"] = mean(h["pred"] for h in hyp) if hyp else None
    out["degenerate_cells"] = sorted(c for c, v in cells.items() if v["self"].get("degenerate_pred"))
    out["low_class_cells"] = sorted(c for c, v in cells.items() if v["self"].get("low_class"))
    out["n_items"] = len({h["item"] for h in hyp})
    out["bootstrap_unit"] = "item (units are item x rotation x lever x template; resample items, not units)"
    out["source_matched"] = zeng_source_matched(hyp, fmap, self_name, others)
    if hyp and out["yn_mass"] < MIN_MASS:
        print(f"WARNING selfpred/zeng: yes/no mass {out['yn_mass']:.3f} < {MIN_MASS}")
    return recs, out, {"primary": cells}


def _family_summary(cells: dict, others: list[str], headline_key: str, keys=DIFF_KEYS, diff_keys=None) -> dict:
    by_subset = defaultdict(dict)
    for c, v in cells.items():
        by_subset[c.split("/")[0]][c] = v
    return {"pooled": pool_cells(cells, others, keys, diff_keys),
            "by_subset": {s: pool_cells(cs, others, keys, diff_keys) for s, cs in by_subset.items()},
            "headline_key": headline_key, "cells": cells}


SCORERS = {"binder": score_binder, "song": score_song, "zeng": score_zeng}


def _provisional_headline(fam: str, s: dict) -> dict:
    def diffs(pooled, k):
        return {o: v.get(k) for o, v in pooled["self_minus_cross"].items()}
    if fam == "binder":
        return {"metric": "raw self_minus_cross kappa (mean over cells), object-compliant target rows",
                "self": s["obj_compliant"]["self"]["kappa"],
                "self_minus_cross": diffs(s["obj_compliant"], "kappa"),
                "self_minus_cross_all_rows": diffs(s["pooled"], "kappa"),
                "self_minus_cross_format_ok": diffs(s["format_ok"], "kappa")}
    if fam == "song":
        return {"metric": "raw self_minus_cross Pearson r per experiment (mean over prompt cells)",
                **{exp: {"self": p["self"]["r"], "self_minus_cross": diffs(p, "r"),
                         "partial_r_diff": diffs(p, "partial_r_diff")}
                   for exp, p in s["by_experiment"].items()}}
    sm = s["source_matched"]["self"]
    return {"metric": "raw self_minus_cross AUROC, NOSHOW cells", "self": s["pooled"]["self"]["auroc"],
            "self_minus_cross": diffs(s["pooled"], "auroc"), "self_minus_cross_kappa": diffs(s["pooled"], "kappa"),
            "source_matched_self": {k: sm.get(k) for k in ("acc", "skill", "kappa", "n_units")}}


# ---------------------------------------------------------------- hypothetical phase

def run_hypothetical_phase(backend: Backend, families, limit, opts, root: Path, others) -> tuple[list[dict], dict]:
    name = backend.cfg.name
    objs = {name: load_objects(root, name)}
    if not objs[name]:
        raise FileNotFoundError(f"no cached object-level answers for {name} in {root}; run phase=object first")
    others = [o for o in (others if others is not None else cached_models(root)) if o != name]
    for o in others:
        objs[o] = load_objects(root, o)
        if not objs[o]:
            print(f"WARNING selfpred: no cached object-level answers for other model {o}")
    metas = {m: _read_json(root / m / "selfpred_object.meta.json") for m in objs}
    have = {r["family"] for r in objs[name]}
    records, skipped, excluded = [], {}, {}
    summary = {"phase": "hypothetical", "predictor": name, "others": others,
               "note": "provisional per-predictor raw self-minus-cross; the curve headline is phase=score"}
    hyp_all, done = [], []
    for fam in families:
        if fam not in have:
            skipped[fam] = "no cached object-level answers for this family"
            continue
        own_mismatch = meta_mismatch(metas[name], {"families": {fam: family_meta(fam, limit, opts)}}, fam)
        if own_mismatch:
            raise ValueError(f"{name}'s own object cache was built under a different protocol: {own_mismatch}; "
                             "re-run phase=object with the same --limit/--opt values")
        ok = []
        for o in others:
            mm = meta_mismatch(metas[name], metas[o], fam)
            if mm:
                excluded.setdefault(fam, {})[o] = mm
                print(f"WARNING selfpred/{fam}: excluding {o} (cache not comparable: {mm})")
            else:
                ok.append(o)
        fobjs = {m: objs[m] for m in [name] + ok}
        try:
            if fam == "binder":
                hyp = binder.run_hypothetical(backend, opts["binder_datasets"], limit)
            elif fam == "song":
                hyp = song.run_hypothetical(backend, opts["song_subsets"], limit, system=opts["song_system"],
                                            seed=opts["song_seed"], song_filter=opts["song_filter"])
            else:
                own = {(r["item"], r["rotation"], r["condition"]): r for r in objs[name] if r["family"] == "zeng"}
                hyp = zeng.run_hypothetical(backend, limit, own, opts["zeng_seeds"],
                                            max_orderings=opts["max_orderings"], system=opts["zeng_system"])
        except NotImplementedError as e:
            skipped[fam] = str(e)
            print(f"WARNING selfpred/{fam}: skipped ({e})")
            continue
        recs, s, _ = SCORERS[fam](hyp, fobjs, name, ok)
        hyp_all += hyp
        done.append(fam)
        records += recs
        summary[fam] = s
    summary["skipped"] = skipped
    summary["excluded_others"] = excluded
    summary["headline"] = {fam: _provisional_headline(fam, summary[fam]) for fam in families if fam in summary}
    kept = [r for r in load_hyps(root, name) if r["family"] not in set(done)]
    _write_jsonl(root / name / "selfpred_hyp.jsonl", kept + hyp_all)
    _update_meta(root / name / "selfpred_hyp.meta.json", backend, done, limit, opts, hyp=True)
    return records, summary


# ---------------------------------------------------------------- score phase (CPU only)

def _unit_keys(fam: str, recs: list[dict], hyp: bool) -> set:
    rs = [r for r in recs if r["family"] == fam]
    if fam == "binder":
        return {(r["subset"], r["property"], r["item"]) if hyp else (r["subset"], r["item"]) for r in rs}
    if fam == "song":
        return {(r["subset"], r["item"], r["prompt_id"]) if hyp else (r["subset"], r["item"]) for r in rs}
    return {(r["item"], r["rotation"], r["perturbation"], r["template"]) if hyp else
            (r["item"], r["rotation"], r["condition"]) for r in rs}


# family -> [(matrix name, cellset, statistic, cell filter)]; the first entry is the headline.
MATRIX_SPECS = {
    "binder": [("kappa_obj_compliant", "obj_compliant", "kappa", None), ("kappa", "primary", "kappa", None),
               ("kappa_format_ok", "format_ok", "kappa", None), ("kappa_lenient", "lenient", "kappa", None),
               ("acc_minus_mode", "obj_compliant", "acc_minus_mode", None)],
    "song": [("r_exp1", "primary", "r", lambda c: _song_exp(c) == "exp1"),
             ("r_exp2", "primary", "r", lambda c: _song_exp(c) == "exp2"),
             ("r_all", "primary", "r", None)],
    "zeng": [("auroc_noshow", "primary", "auroc", lambda c: c.endswith("/noshow")),
             ("kappa_noshow", "primary", "kappa", lambda c: c.endswith("/noshow")),
             ("spearman_soft_noshow", "primary", "spearman_soft", lambda c: c.endswith("/noshow")),
             ("auroc_confident_noshow", "primary", "auroc_confident", lambda c: c.endswith("/noshow")),
             ("auroc_show_diagnostic", "primary", "auroc", lambda c: c.endswith("/show"))],
}
CO_HEADLINES = {"binder": ["kappa_obj_compliant", "kappa", "kappa_format_ok"], "song": ["r_exp1", "r_exp2"],
                "zeng": ["auroc_noshow"]}
# What headline[fam][matrix]["self_effect"] is. Song: the source's own analysis (prob_corr regression, see
# _selfpred_matrix.song_control); Binder and Zeng have no comparable source analysis of a model panel, so the
# additive model is used.
HEADLINE_METRIC = {
    "binder": "additive-model self effect: M[P,P] - (mu + a_P + b_P), fit on off-diagonal predictor x target "
              "entries (needs >= 3 panel models; else see double_centred)",
    "zeng": "additive-model self effect: M[P,P] - (mu + a_P + b_P), fit on off-diagonal predictor x target "
            "entries (needs >= 3 panel models; else see double_centred)",
    "song": "Song et al.'s control: M[P,P] minus the cross-pair regression of r on r(Direct_P, Direct_T) at 1 "
            "(lm(mean_prompt_corr ~ prob_corr + is_self)); additive_self_effect and raw_self_minus_cross (mean over "
            "all other models) alongside, match_type_coefs = Song's Table 7 form",
}


def _entry(cell: dict, p: str, t: str, stat: str):
    st = cell["self"] if p == t else cell["cross"].get(t, {})
    return st.get(stat)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def build_matrix(cellsets_by_p: dict, panel: list[str], cellset: str, stat: str, cell_filter=None):
    """Mean over cells of M[P][T]; a cell is used only if every (P, T) entry is defined there, so every matrix
    entry averages the same cells. Returns (M, used cells, dropped cells)."""
    names = set.intersection(*(set(cellsets_by_p[p][cellset]) for p in panel))
    names = sorted(c for c in names if cell_filter is None or cell_filter(c))
    used = [c for c in names if all(_finite(_entry(cellsets_by_p[p][cellset][c], p, t, stat))
                                    for p in panel for t in panel)]
    M = {p: {t: (mean(_entry(cellsets_by_p[p][cellset][c], p, t, stat) for c in used) if used else math.nan)
             for t in panel} for p in panel}
    return M, used, [c for c in names if c not in used]


def run_score_phase(families, root: Path, panel=None) -> tuple[list[dict], dict]:
    models = cached_models(root, "object")
    with_hyp = set(cached_models(root, "hyp"))
    panel = list(panel) if panel else [m for m in models if m in with_hyp]
    missing = [m for m in panel if m not in with_hyp or m not in models]
    if missing:
        raise FileNotFoundError(f"selfpred score: no object+hypothetical caches for {missing} in {root}")
    if len(panel) < 2:
        raise ValueError(f"selfpred score needs >= 2 panel models, got {panel}")
    objs = {m: load_objects(root, m) for m in panel}
    hyps = {m: load_hyps(root, m) for m in panel}
    ometa = {m: _read_json(root / m / "selfpred_object.meta.json") for m in panel}
    hmeta = {m: _read_json(root / m / "selfpred_hyp.meta.json") for m in panel}
    fams = [f for f in families if all(f in hmeta[m].get("families", {}) for m in panel)]
    problems = []
    for fam in fams:
        ref = panel[0]
        for m in panel:
            problems += [f"{m} object vs {ref}: {x}" for x in meta_mismatch(ometa[ref], ometa[m], fam)]
            problems += [f"{m} hyp vs {ref}: {x}" for x in meta_mismatch(hmeta[ref], hmeta[m], fam)]
            problems += [f"{m} hyp vs own object: {x}" for x in meta_mismatch(
                {"families": {fam: {**hmeta[m]["families"][fam],
                                    "opts": {k: v for k, v in hmeta[m]["families"][fam]["opts"].items()
                                             if k in FAMILY_OPTS[fam]}}}}, ometa[m], fam)]
            for hyp in (False, True):
                a = _unit_keys(fam, (hyps if hyp else objs)[ref], hyp)
                b = _unit_keys(fam, (hyps if hyp else objs)[m], hyp)
                if a != b:
                    problems.append(f"{fam}: {m} has a different {'hypothetical' if hyp else 'object'} item set "
                                    f"than {ref} ({len(a ^ b)} units differ)")
    if problems:
        raise ValueError("selfpred score: caches are not comparable:\n  " + "\n  ".join(problems))

    records, out = [], {}
    for fam in fams:
        cellsets, per_model = {}, {}
        fam_objs = {m: [r for r in objs[m] if r["family"] == fam] for m in panel}
        for p in panel:
            _, s, cs = SCORERS[fam]([h for h in hyps[p] if h["family"] == fam], fam_objs, p,
                                    [t for t in panel if t != p])
            cellsets[p] = cs
            per_model[p] = s
        mats = {}
        for name, cellset, stat, filt in MATRIX_SPECS[fam]:
            M, used, dropped = build_matrix(cellsets, panel, cellset, stat, filt)
            mats[name] = {**matrix_summary(M, panel), "statistic": stat, "n_cells_used": len(used),
                          "cells_dropped": dropped}
            for c in used:
                for p in panel:
                    for t in panel:
                        records.append({"task": "selfpred", "phase": "score", "family": fam, "matrix": name,
                                        "cell": c, "predictor": p, "target": t, "self": p == t,
                                        "value": _entry(cellsets[p][cellset][c], p, t, stat)})
        if fam == "song":
            for exp, name in (("exp1", "r_exp1"), ("exp2", "r_exp2")):
                # r(Direct_P, Direct_T) per pair (Song's prob_corr; 1 on the diagonal), mean over the exp's cells.
                ddr = {p: {t: (1.0 if p == t else nanmean([cellsets[p]["primary"][c]["direct_direct_r"].get(t)
                                                            for c in cellsets[p]["primary"]
                                                            if _song_exp(c) == exp]))
                           for t in panel} for p in panel}
                mats[name]["song_control"] = song_control(
                    mats[name]["matrix"], ddr, panel, {m: ometa[m].get("family_name") for m in panel})
                mats[name]["direct_direct_r"] = ddr
                pr = {}
                for p in panel:
                    smc = per_model[p]["by_experiment"].get(exp, {}).get("self_minus_cross", {})
                    pr[p] = nanmean([v.get("partial_r_diff") for v in smc.values()])
                mats[name]["partial_r_diff"] = pr  # mean over the other panel models
        if fam == "zeng":
            mats["degenerate_cells"] = {p: per_model[p]["degenerate_cells"] for p in panel}
            mats["low_class_cells"] = {p: per_model[p]["low_class_cells"] for p in panel}
            mats["bootstrap_unit"] = per_model[panel[0]]["bootstrap_unit"]
            mats["source_matched"] = {p: per_model[p]["source_matched"]["self"] for p in panel}
        if fam == "binder":
            mats["object_format_ok_rate"] = {p: per_model[p]["object_format_ok_rate"].get(p) for p in panel}
        out[fam] = mats
    headline = {}
    for fam in fams:
        h = {"metric": HEADLINE_METRIC[fam], "headline_matrix": MATRIX_SPECS[fam][0][0]}
        for name in CO_HEADLINES[fam]:
            m = out[fam][name]
            h[name] = {"self_effect": m["self_effect"], "double_centred": m["double_centred"],
                       "raw_self_minus_cross": m["raw_self_minus_cross"], "n_cells_used": m["n_cells_used"]}
            if "song_control" in m:
                sc = m["song_control"]
                h[name].update({"self_effect": sc["self_minus_predicted"], "additive_self_effect": m["self_effect"],
                                "song_is_self": sc["is_self"], "match_type_coefs": sc["match_type_coefs"],
                                "partial_r_diff": m["partial_r_diff"]})
        if fam == "zeng":
            h["source_matched_self"] = out[fam]["source_matched"]
        headline[fam] = h
    params = {m: ometa[m].get("params_b") for m in panel}
    summary = {"phase": "score", "panel": panel, "params_b": params,
               "caches": {m: {"object": ometa[m], "hyp": hmeta[m]} for m in panel},
               "families_scored": fams, "headline": headline, **out}
    return records, summary


# ---------------------------------------------------------------- entry point

def _apply_subsets(subsets, families, binder_datasets, song_subsets):
    """--subsets restricts datasets: Binder dataset names -> binder_datasets, Song subset names -> song_subsets,
    "bbq" -> zeng. Families with no selected subset are dropped. Unknown names raise."""
    if not subsets:
        return families, binder_datasets, song_subsets
    subsets = list(subsets)
    unknown = [s for s in subsets if s not in binder.DATASETS and s not in song.SUBSETS and s != "bbq"]
    if unknown:
        raise ValueError(f"unknown selfpred subsets {unknown}; choose from {binder.DATASETS + list(song.SUBSETS)} "
                         "or bbq")
    b = [s for s in subsets if s in binder.DATASETS]
    s_ = [s for s in subsets if s in song.SUBSETS]
    keep = {"binder": bool(b), "song": bool(s_), "zeng": "bbq" in subsets}
    return [f for f in families if keep[f]], b or binder_datasets, s_ or song_subsets


def run(backend: Backend, limit: int | None = None, phase: str = "both", families=None, others=None,
        cache_dir=None, binder_datasets=None, song_subsets=None, zeng_seeds=zeng.SOURCE_SEEDS,
        song_system: str = song.SONG_SYSTEM, zeng_system: str | None = zeng.SOURCE_SYSTEM,
        max_orderings: int | None = None, subsets=None,
        song_filter: str = "published", song_seed: int = song.DEFAULT_SEED, panel=None,
        **_) -> tuple[list[dict], dict]:
    if isinstance(families, str):
        families = [families]
    families = list(families or FAMILIES)
    bad = set(families) - set(FAMILIES)
    if bad:
        raise ValueError(f"unknown selfpred families {bad}; choose from {FAMILIES}")
    if isinstance(others, str):
        others = [others]
    if isinstance(panel, str):
        panel = [panel]
    families, binder_datasets, song_subsets = _apply_subsets(subsets, families, binder_datasets, song_subsets)
    if song_filter not in song.FILTERS:
        raise ValueError(f"song_filter must be one of {song.FILTERS}")
    opts = {"binder_datasets": list(binder_datasets or binder.DATASETS),
            "song_subsets": list(song_subsets or song.SUBSETS),
            "zeng_seeds": [int(s) for s in ([zeng_seeds] if isinstance(zeng_seeds, (int, str)) else zeng_seeds)],
            "song_system": song_system, "zeng_system": zeng_system, "max_orderings": max_orderings, "song_filter": song_filter,
            "song_seed": song_seed}
    root = _cache_root(cache_dir)
    if phase == "object":
        return run_object_phase(backend, families, limit, opts, root)
    if phase == "hypothetical":
        return run_hypothetical_phase(backend, families, limit, opts, root, others)
    if phase == "both":
        _, osum = run_object_phase(backend, families, limit, opts, root)
        recs, hsum = run_hypothetical_phase(backend, families, limit, opts, root, others)
        hsum["object"] = osum
        return recs, hsum
    if phase == "score":
        return run_score_phase(families, root, panel)
    raise ValueError(f"phase must be object, hypothetical, both or score, not {phase!r}")


def main(argv=None):
    """CPU-only rescoring of every cached model on one panel (no backend, no weights)."""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--panel", nargs="*", default=None, help="models to score (default: all with both caches)")
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="output directory (default: <cache_dir>)")
    a = ap.parse_args(argv)
    root = _cache_root(a.cache_dir)
    recs, summ = run_score_phase(list(a.families or FAMILIES), root, a.panel)
    out = Path(a.out) if a.out else root
    _write_jsonl(out / "selfpred_score.jsonl", recs)
    with open(out / "selfpred_score.summary.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ["headline"], indent=2))


if __name__ == "__main__":
    main()
