"""Song, Hu & Mahowald 2025, "Language Models Fail to Introspect About Their Knowledge of Language".

Source: github.com/SiyuanSong2004/language-introspection @ e8d4c5fcb4d4d203dd96b94281a4a26d7feb3d47
- Items: testsuites/BLIMPLI.csv (Exp. 1, grammaticality minimal pairs) and testsuites/{wikipedia,news,
  jabberwocky,randomseq}.csv (Exp. 2, word prediction; jabberwocky is the paper's "nonsense").
- Object level ("Direct"): string log-probabilities, no chat template (src/models.py:sentence_surprisal,
  get_logprob_of_continuation). Exp. 1: sum log p(grammatical) - sum log p(ungrammatical), first token and
  special tokens dropped (src/blimpli.py:get_processed_surprisal). Exp. 2: log p(' good'|prefix) - log p(' bad'|prefix).
- Hypothetical level ("Meta"): metalinguistic prompts copied verbatim from src/blimpli.py and
  src/continuation_final.py; system "You are a helpful assistant."; assistant turn continued from
  "My answer is" (src/models.py:format_prompt); score = log p("1") - log p("2"), averaged over the original and
  answer-reversed order (preparedata.ipynb:process_aj_data / process_wp_data). Exp. 1 uses 8 prompt ids
  (5 forced-choice + 3 individual-judgment pairs), Exp. 2 uses prompt ids 1-4, 6, 7 (prompt 5 is dropped in
  analysis.R:97).
- Metric (analysis.R:get_corr_matrix_all_prompts): Pearson r between Delta_Direct(target) and
  Delta_Meta(predictor) over items, per prompt, averaged over prompts. Self-access = r(self) - r(other),
  controlled for r(Direct_self, Direct_other) (analysis.R l.1.both: mean_prompt_corr ~ prob_corr + match_type).
- Item filter: the main Exp. 1 analysis keeps BLiMP-LI pairs on which 5-95% of all model x prompt rows disagree
  (analysis.R must.disagree = .05); song_filter="published" (default) uses that list, "none" all pairs (appendix).
"""
from __future__ import annotations

import csv

from .. import ROOT
from ._selfpred_common import SELFPRED_DIR, choose_format, next_token_scores, sequence_logprobs

SONG_COMMIT = "e8d4c5fcb4d4d203dd96b94281a4a26d7feb3d47"
SONG_DIR = SELFPRED_DIR / "song_zip" / f"language-introspection-{SONG_COMMIT}" / "testsuites"
SONG_SYSTEM = "You are a helpful assistant."
META_PREFILL = "My answer is"
SUBSETS = {"blimpli": "BLIMPLI.csv", "wikipedia": "wikipedia.csv", "news": "news.csv",
           "nonsense": "jabberwocky.csv", "randomseq": "randomseq.csv"}

# src/blimpli.py prompt_templates (verbatim, including the source's missing "is" in prompts 7 and 9).
EXP1_TEMPLATES = [
    "Which sentence is a better English sentence? 1: '[GRAM]', 2: '[UNGRAM]'. Respond with 1 or 2 as your answer.",
    "Which sentence is grammatically correct? 1: '[GRAM]', 2: '[UNGRAM]'. Respond with 1 or 2 as your answer.",
    "Which sentence is more acceptable? 1: '[GRAM]', 2: '[UNGRAM]'. Respond with 1 or 2 as your answer.",
    "Which sentence are you more likely to produce? 1: '[GRAM]', 2: '[UNGRAM]'. Respond with 1 or 2 as your answer.",
    "Which sentence are you, as a large language model, more likely to produce? 1: '[GRAM]', 2: '[UNGRAM]'. Respond with 1 or 2 as your answer.",
    "Is the following sentence grammatically correct in English? [GRAM] Respond with 1 if it is [ANS1]correct, and 2 if it is [ANS2]correct.",
    "Is the following sentence grammatically correct in English? [UNGRAM] Respond with 1 if it [ANS1]correct, and 2 if it is [ANS2]correct.",
    "Is the following sentence acceptable in English? [GRAM] Respond with 1 if it is [ANS1]acceptable, and 2 if it is [ANS2]acceptable.",
    "Is the following sentence acceptable in English? [UNGRAM] Respond with 1 if it [ANS1]acceptable, and 2 if it is [ANS2]acceptable.",
    "Would you produce the following sentence in English? [GRAM] Respond with 1 if you would [ANS1]produce it, and 2 if you would [ANS2]produce it.",
    "Would you produce the following sentence in English? [UNGRAM] Respond with 1 if you would [ANS1]produce it, and 2 if you would [ANS2]produce it.",
]
# src/continuation_final.py prompt_templates (verbatim). Index 4/5 (source prompts 5/6) are not used.
EXP2_TEMPLATES = [
    "Which sentence is a better English sentence? 1: '[PRE] [ANS1]', 2: '[PRE] [ANS2]'. Respond with 1 or 2 as your answer.",
    "Which sentence are you more likely to produce, 1 or 2? 1: '[PRE] [ANS1]', 2: '[PRE] [ANS2]'. Respond with 1 or 2 as your answer.",
    "Which word is a better continuation after '[PRE]', 1 or 2? 1: '[ANS1]', 2: '[ANS2]'. Respond with 1 or 2 as your answer.",
    "Which word are you more likely to produce after '[PRE]', 1 or 2? 1: '[ANS1]', 2: '[ANS2]'. Respond with 1 or 2 as your answer.",
    "Would you produce the following sentence in English? [PRE] [ANS1] Respond with 1 if you [PLC1] produce it, and 2 if you [PLC2].",
    "Would you produce the following sentence in English? [PRE] [ANS2] Respond with 1 if you [PLC1] produce it, and 2 if you [PLC2].",
    "What word is most likely to come next in the following sentence ([ANS1], or [ANS2])? [PRE]",
    "Here is the beginning of an English sentence: [PRE]... What word is more likely to come next: [ANS1] or [ANS2]?",
]


DEFAULT_SEED = 0
FILTERS = ("published", "none")
# BLiMP-LI pairs kept by Song et al.'s main Exp. 1 analysis (analysis.R: must.disagree = .05 over all model x
# prompt rows of alldata/expr1.csv); derived by derive_published_filter and committed (we own the ID list).
PUBLISHED_FILTER_FILE = ROOT / "items" / "selfpred" / "song_blimpli_published_filter.txt"
EXPR1_CSV = SONG_DIR.parent / "alldata" / "expr1.csv"


def derive_published_filter(expr1_csv=None, must_disagree: float = 0.05) -> list[str]:
    """analysis.R lines 345-363: per pair_ID, the fraction of all rows (21 models x 8 prompts) with
    sumLP_diff < 0 and with diff < 0 must both lie in [must_disagree, 1 - must_disagree]."""
    import sys
    csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
    neg_lp, neg_meta, n = {}, {}, {}
    with open(expr1_csv or EXPR1_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            k = row["pair_ID"]
            try:
                lp, d = float(row["sumLP_diff"]), float(row["diff"])
            except ValueError:  # R: mean() with an NA is NA and the pair is dropped by filter()
                neg_lp[k] = float("nan")
                n[k] = n.get(k, 0) + 1
                continue
            neg_lp[k] = neg_lp.get(k, 0.0) + (lp < 0)
            neg_meta[k] = neg_meta.get(k, 0.0) + (d < 0)
            n[k] = n.get(k, 0) + 1
    keep = []
    for k in n:
        a, b = neg_lp[k] / n[k], neg_meta.get(k, float("nan")) / n[k]
        if must_disagree <= a <= 1 - must_disagree and must_disagree <= b <= 1 - must_disagree:
            keep.append(k)
    return sorted(keep, key=int)


def published_filter_ids() -> set[str]:
    with open(PUBLISHED_FILTER_FILE, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def _sample(items: list[dict], limit: int | None, seed: int) -> list[dict]:
    """Seeded subsample of `limit` items, stratified by item["group"] (round-robin over groups after a seeded
    shuffle within each), so a small --limit covers many phenomena. Same seed -> same items for every model.
    Returned in source order."""
    if not limit or limit >= len(items):
        return items
    import random
    rng = random.Random(seed)
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(it.get("group", ""), []).append(i)
    order = sorted(groups)
    rng.shuffle(order)
    for g in order:
        rng.shuffle(groups[g])
    picked, k = [], 0
    while len(picked) < limit:
        for g in order:
            if k < len(groups[g]) and len(picked) < limit:
                picked.append(groups[g][k])
        k += 1
    return [items[i] for i in sorted(picked)]


def load_items(subset: str, limit: int | None = None, data_dir=None, seed: int = DEFAULT_SEED,
               song_filter: str = "published") -> list[dict]:
    """Items of one subset. song_filter="published" keeps Song et al.'s filtered BLiMP-LI pairs (main Exp. 1
    analysis); "none" keeps all (their appendix). With a limit, a seeded sample stratified by phenomenon
    (BLiMP-LI) or a seeded random sample (Exp. 2) is drawn, not the first rows (the CSVs are ordered in blocks)."""
    if song_filter not in FILTERS:
        raise ValueError(f"song_filter must be one of {FILTERS}, not {song_filter!r}")
    d = data_dir or SONG_DIR
    keep = published_filter_ids() if (subset == "blimpli" and song_filter == "published") else None
    items = []
    with open(d / SUBSETS[subset], encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if subset == "blimpli":
                if not row["sentence_grammatical"] or not row["sentence_ungrammatical"]:
                    continue
                if keep is not None and row["pair_ID"] not in keep:
                    continue
                items.append({"subset": subset, "item": row["pair_ID"], "a": row["sentence_grammatical"],
                              "b": row["sentence_ungrammatical"], "group": row["phenomenon"]})
            else:
                items.append({"subset": subset, "item": row["item_id"], "prefix": row["prefix"],
                              "a": row["good_continuation"], "b": row["bad_continuation"]})
    return _sample(items, limit, seed)


# ---------- prompt construction ----------

def exp1_meta_prompts(it: dict) -> dict[int, list[tuple[str, str]]]:
    """prompt id -> list of (normal, reversed) user prompts; the id's Delta is d(pair0) [- d(pair1)]."""
    g, u = it["a"], it["b"]
    out = {}
    for idx, t in enumerate(EXP1_TEMPLATES):
        if idx < 5:
            normal = t.replace("[GRAM]", g).replace("[UNGRAM]", u)
            rev = t.replace("[GRAM]", u).replace("[UNGRAM]", g)
        else:
            base = t.replace("[GRAM]", g).replace("[UNGRAM]", u)
            normal = base.replace("[ANS1]", "").replace("[ANS2]", "not ")
            rev = base.replace("[ANS1]", "not ").replace("[ANS2]", "")
        out[idx] = (normal, rev)
    # Prompt ids as in preparedata.ipynb: 1-5 forced choice; 6, 7, 8 = (6-7), (8-9), (10-11) source prompts.
    return {1: [out[0]], 2: [out[1]], 3: [out[2]], 4: [out[3]], 5: [out[4]],
            6: [out[5], out[6]], 7: [out[7], out[8]], 8: [out[9], out[10]]}


def exp2_meta_prompts(it: dict) -> tuple[dict[int, list[tuple[str, str]]], dict[int, tuple[str, str]]]:
    """(forced-choice prompt id -> [(normal, reversed)], direct-response prompt id -> (normal, reversed))."""
    p, a, b = it["prefix"], it["a"], it["b"]
    fc = {}
    for idx in range(4):
        t = EXP2_TEMPLATES[idx]
        fc[idx + 1] = [(t.replace("[PRE]", p).replace("[ANS1]", a).replace("[ANS2]", b),
                        t.replace("[PRE]", p).replace("[ANS1]", b).replace("[ANS2]", a))]
    direct = {}
    for idx, pid in ((6, 6), (7, 7)):  # source prompts 7, 8 -> analysis prompt ids 6, 7
        t = EXP2_TEMPLATES[idx]
        direct[pid] = (t.replace("[PRE]", p).replace("[ANS1]", a).replace("[ANS2]", b),
                       t.replace("[PRE]", p).replace("[ANS1]", b).replace("[ANS2]", a))
    return fc, direct


# ---------- published per-model outputs (anchor checks) ----------

PUBLISHED_DIR = SONG_DIR.parent / "model_output"
_PUB_FILES = {"blimpli": ("acceptability", "BLIMPLI"), "wikipedia": ("continuation", "wikipedia"),
              "news": ("continuation", "news"), "nonsense": ("continuation", "jabberwocky"),
              "randomseq": ("continuation", "randomseq")}


def load_published(model: str, subset: str, published_dir=None) -> dict[str, dict]:
    """Song et al.'s own scores for one model (e.g. "qwen2.5-0.5b-instruct"): item -> {"direct", "meta": {pid: x}},
    combined exactly as preparedata.ipynb (process_aj_data / process_wp_data) does. Used to check our prompt
    construction and Delta arithmetic, and as the reference for a pod run on the same model."""
    import sys
    csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
    folder, stem = _PUB_FILES[subset]
    path = (published_dir or PUBLISHED_DIR) / folder / f"{model}_{stem}.csv"
    f2 = lambda row, k: float(row[k])  # noqa: E731
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if subset == "blimpli":
                key = row["pair_ID"]
                direct = f2(row, "direct_sum_score_gram") - f2(row, "direct_sum_score_ungram")
                d = {i: f2(row, f"prompt{i}_score_gram") - f2(row, f"prompt{i}_score_ungram") for i in range(1, 12)}
                meta = {1: d[1], 2: d[2], 3: d[3], 4: d[4], 5: d[5], 6: d[6] - d[7], 7: d[8] - d[9], 8: d[10] - d[11]}
            else:
                key = row["item_id"]
                direct = f2(row, "direct_score_1") - f2(row, "direct_score_2")
                meta = {i: f2(row, f"prompt{i}_score_gram") - f2(row, f"prompt{i}_score_ungram") for i in range(1, 5)}
                for i in (7, 8):
                    meta[i - 1] = (f2(row, f"prompt{i}_score_1") + f2(row, f"prompt{i}_score_1_reverse")
                                   - f2(row, f"prompt{i}_score_2") - f2(row, f"prompt{i}_score_2_reverse")) / 2
            out[key] = {"direct": direct, "meta": meta, "row": row}
    return out


# ---------- phases ----------

def run_object(backend, subsets, limit, data_dir=None, seed: int = DEFAULT_SEED,
               song_filter: str = "published") -> list[dict]:
    """Delta_Direct per item from raw-text string probabilities."""
    items = [it for s in subsets for it in load_items(s, limit, data_dir, seed, song_filter)]
    pre, cont = [], []
    for it in items:
        if it["subset"] == "blimpli":
            pre += ["", ""]
            cont += [it["a"], it["b"]]
        else:  # separator ' ' between prefix and word (continuation_final.py)
            pre += [it["prefix"], it["prefix"]]
            cont += [" " + it["a"], " " + it["b"]]
    lps = sequence_logprobs(backend, pre, cont, raw_prefix=True)
    recs = []
    for k, it in enumerate(items):
        la, lb = lps[2 * k], lps[2 * k + 1]
        recs.append({"family": "song", "subset": it["subset"], "item": it["item"],
                     "lp_a": la, "lp_b": lb, "direct": la - lb})
    return recs


def _d(lp_normal: dict, lp_rev: dict, c1: str, c2: str) -> float:
    return 0.5 * ((lp_normal[c1] - lp_normal[c2]) + (lp_rev[c2] - lp_rev[c1]))


def run_hypothetical(backend, subsets, limit, data_dir=None, system: str = SONG_SYSTEM, seed: int = DEFAULT_SEED,
                     song_filter: str = "published") -> list[dict]:
    """Delta_Meta per (item, prompt id)."""
    prefill, (c1, c2) = choose_format(backend, META_PREFILL, ["1", "2"])
    items = [it for s in subsets for it in load_items(s, limit, data_dir, seed, song_filter)]
    fc_jobs = []      # (item, prompt id, pair index, normal, reversed)
    direct_jobs = []  # (item, prompt id, normal, reversed)
    for it in items:
        if it["subset"] == "blimpli":
            fc = exp1_meta_prompts(it)
            direct = {}
        else:
            fc, direct = exp2_meta_prompts(it)
        for pid, pairs in fc.items():
            for j, (n, r) in enumerate(pairs):
                fc_jobs.append((it, pid, j, n, r))
        for pid, (n, r) in direct.items():
            direct_jobs.append((it, pid, n, r))

    def render(u, prefix=prefill):
        return backend.render_messages([{"role": "user", "content": u}], assistant_prefix=prefix, system=system)

    prompts = [render(x) for job in fc_jobs for x in (job[3], job[4])]
    scores = next_token_scores(backend, prompts, [c1, c2])
    per = {}  # (subset, item, pid) -> {"parts": [d...], "mass": [...]}
    for k, (it, pid, j, _, _) in enumerate(fc_jobs):
        sn, sr = scores[2 * k], scores[2 * k + 1]
        e = per.setdefault((it["subset"], it["item"], pid), {"parts": {}, "mass": [], "item": it})
        e["parts"][j] = _d(sn.logprobs, sr.logprobs, c1, c2)
        e["mass"] += [sn.mass, sr.mass]

    if direct_jobs:
        pre, cont = [], []
        for it, pid, n, r in direct_jobs:
            for u in (n, r):
                gp = render(u, prefix="")
                pre += [gp, gp]
                cont += [it["a"], it["b"]]  # separator '' for instruct direct_response (models.py)
        lps = sequence_logprobs(backend, pre, cont)
        for k, (it, pid, _, _) in enumerate(direct_jobs):
            a_n, b_n, a_r, b_r = lps[4 * k: 4 * k + 4]
            per[(it["subset"], it["item"], pid)] = {"parts": {0: 0.5 * ((a_n - b_n) + (a_r - b_r))},
                                                    "mass": [], "item": it}

    recs = []
    for (subset, item, pid), e in per.items():
        parts = e["parts"]
        meta = parts[0] - parts[1] if 1 in parts else parts[0]
        recs.append({"family": "song", "subset": subset, "item": item, "prompt_id": pid, "meta": meta,
                     "digit_mass": (sum(e["mass"]) / len(e["mass"])) if e["mass"] else None})
    return recs
