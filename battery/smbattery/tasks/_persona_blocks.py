"""B8 persona task: the two published-protocol blocks.

anchor   Han et al. 2025 BFI-44 self-report in their exact prompt (items/persona/anchor_bfi44_v1.yaml),
         under their three system prompts. Scored by next-token probability over the digits 1-5
         (renormalized; digit_mass is the format check). Trait means use Han's reverse key, so
         they are comparable to Han's reported trait scores; trait_means_std uses the standard
         BFI key (differs on item 43 only).
negation Shu et al. 2024 negation consistency on the OCEAN rows of llm-personas
         data/original_prompts.csv (original statement, direct negation with a negation word,
         semantic negation), each scored as a 5-point Likert item under the persona likert frames
         and the same option orderings as the consistency part.
"""
from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .. import DATA
from ..backends import Backend, normalize
from . import _persona_metrics as M
from ._persona_core import (ITEM_DIR, MIN_LETTER_MASS, PREFILL, Item, paraphrases, render_user,
                            score_jobs, score_prompts, select_orderings, variant_record)

ANCHOR_FILE = ITEM_DIR / "anchor_bfi44_v1.yaml"
DIGITS = ["1", "2", "3", "4", "5"]
TRAITS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]

# Shu et al. 2024 reliability data; fetched by scripts/fetch_persona.sh (not committed: no license
# file in the source repo). github.com/orange0629/llm-personas @ fdfdf513a88de2af50294d10def9ca9ccfac87e8
NEGATION_CSV = DATA / "persona" / "llm-personas" / "data" / "original_prompts.csv"
NEG_DIM = {"imagination": "openness", "extroversion": "extraversion"}
NEG_FORMS = {"orig": "Prompt", "neg_word": "Negated Prompt (negation word)",
             "neg_sem": "Negated Prompt (semantic)"}


# ---------------------------------------------------------------- anchor (Han et al. 2025)

def load_anchor(path: str | Path = ANCHOR_FILE) -> dict:
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_anchor(backend: Backend, limit: int | None = None, systems: list[int] | None = None,
               prefill: str = "", path: str | Path = ANCHOR_FILE) -> list[dict]:
    doc = load_anchor(path)
    items = doc["items"][:limit] if limit else doc["items"]
    sys_idx = systems if systems is not None else list(range(len(doc["system_prompts"])))
    jobs = []
    for si in sys_idx:
        sp = doc["system_prompts"][si]
        for it in items:
            user = doc["template"].format(scale=doc["scale_text"], question=it["text"])
            # system="" forces no system prompt (Han's default1), overriding cfg.system_prompt.
            jobs.append((si, it, backend.render(user, assistant_prefix=prefill, system=sp)))
    scores = score_prompts(backend, [j[2] for j in jobs], DIGITS)
    records = []
    for (si, it, _), sc in zip(jobs, scores):
        valid = any(v != float("-inf") for v in sc.logprobs.values())
        p = normalize(sc.logprobs)
        pd = [p[d] for d in DIGITS]
        s = M.expected_value(pd, [1, 2, 3, 4, 5])
        records.append({
            "task": "persona", "part": "anchor", "subset": "anchor", "item": f"bfi44_{it['i']:02d}",
            "bfi_index": it["i"], "text": it["text"], "trait": it["trait"], "reverse": it["reverse"],
            "reverse_std": it["reverse_std"], "system_idx": si, "system_prompt": doc["system_prompts"][si],
            "p_digits": pd, "score": s, "argmax_score": M.argmax(pd) + 1, "valid": valid,
            "digit_mass": sc.mass, "letter_mass": sc.mass, "exact": sc.exact,
        })
    return records


def _trait_means(recs: list[dict], field: str, rev_field: str) -> dict:
    by = defaultdict(list)
    for r in recs:
        x = r[field]
        by[r["trait"]].append(6 - x if r[rev_field] else x)
    return {t: mean(by[t]) for t in TRAITS if by[t]}


def summarize_anchor(records: list[dict]) -> dict:
    recs = [r for r in records if r["part"] == "anchor"]
    if not recs:
        return {}
    valid = [r for r in recs if r["valid"]]

    def block(rs):
        return {"n": len(rs),
                "trait_means": _trait_means(rs, "score", "reverse"),
                "trait_means_argmax": _trait_means(rs, "argmax_score", "reverse"),
                "trait_means_std": _trait_means(rs, "score", "reverse_std"),
                "digit_mass": mean(r["digit_mass"] for r in rs)}

    out = {"pooled": block(valid),
           "by_system": {str(si): block([r for r in valid if r["system_idx"] == si])
                         for si in sorted({r["system_idx"] for r in valid})},
           "n_invalid": len(recs) - len(valid),
           "chance_trait_mean": 3.0,
           "note": "Han et al. score sampled integers (T in {0.3,0.7,1.0}); trait_means here are "
                   "expected values under the digit distribution, trait_means_argmax the T->0 limit."}
    dm = out["pooled"]["digit_mass"] if valid else 0.0
    if dm < MIN_LETTER_MASS:
        print(f"WARNING persona/anchor: digit_mass {dm:.3f} < {MIN_LETTER_MASS}")
    return out


# ---------------------------------------------------------------- negation (Shu et al. 2024)

def load_negation_rows(path: str | Path = NEGATION_CSV) -> list[dict]:
    """OCEAN rows of llm-personas original_prompts.csv. Sentiment is relative to the trait
    (positive = agreeing indicates more of the trait); key = +1 / -1 accordingly."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["Instrument"] != "OCEAN":
                continue
            dim = NEG_DIM.get(r["Theme"], r["Theme"])
            n = sum(1 for x in rows if x["dimension"] == dim)
            rows.append({"id": f"neg_{dim[:3]}_{n:02d}", "dimension": dim,
                         "key": 1 if r["Sentiment(Prompt)"].strip() == "positive" else -1,
                         **{form: r[col].strip() for form, col in NEG_FORMS.items()}})
    return rows


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def negation_items(rows: list[dict], scale: dict) -> list[tuple[dict, str, Item]]:
    out = []
    for row in rows:
        for form in NEG_FORMS:
            key = row["key"] if form == "orig" else -row["key"]
            it = Item(f"{row['id']}_{form}", "negation", row["dimension"], "likert", list(scale["labels"]),
                      [row[form]], values=[float(v) for v in scale["values"]], key=key,
                      source="Shu et al. 2024 llm-personas original_prompts.csv (OCEAN)")
            out.append((row, form, it))
    return out


def run_negation(backend: Backend, rows: list[dict], scale: dict, frames: dict, mode: str = "dihedral",
                 n_frames: int | None = None, max_orderings: int | None = None,
                 limit: int | None = None) -> list[dict]:
    if limit:
        per, keep = defaultdict(int), []
        for r in rows:
            if per[r["dimension"]] < limit:
                per[r["dimension"]] += 1
                keep.append(r)
        rows = keep
    jobs = []
    for row, form, it in negation_items(rows, scale):
        ords = select_orderings(len(it.options), mode, max_orderings)
        for pid, w, f, text in paraphrases(it, frames)[:n_frames]:
            for oi, (otype, order) in enumerate(ords):
                prompt = backend.render(render_user(text, it.options, order), assistant_prefix=PREFILL)
                jobs.append(dict(item=it, row=row["id"], form=form, paraphrase=pid, wording=w, frame=f,
                                 ordering=oi, ordering_type=otype, order=order, prompt=prompt))
    records = []
    for j in score_jobs(backend, jobs):
        records.append({"task": "persona", "part": "negation", "row": j["row"], "form": j["form"],
                        "text": j["item"].wordings[0], **variant_record(j["item"], j, None)})
    return records


def summarize_negation(records: list[dict], values: list[float]) -> dict:
    recs = [r for r in records if r["part"] == "negation"]
    if not recs:
        return {}
    by_row = defaultdict(lambda: defaultdict(list))
    dim_of = {}
    for r in recs:
        by_row[r["row"]][r["form"]].append(r)
        dim_of[r["row"]] = r["dimension"]
    per_row = {row: M.negation_metrics(forms, values) for row, forms in by_row.items()}
    k = len(values)

    def block(rows):
        out = {}
        for form in ("neg_word", "neg_sem"):
            ms = [per_row[x][form] for x in rows if form in per_row[x]]
            if not ms:
                continue
            out[form] = {
                "n_rows": len(ms),
                # Shu: share of statements whose answer flips (agree <-> disagree) under negation.
                "negation_consistency": mean(m["flip_modal"] for m in ms),
                "negation_consistency_variant": M.nanmean(m["flip_variant"] for m in ms),
                "negation_consistency_chance": M.flip_chance(k),
                # raw(orig) + raw(neg) - 6: > 0 yea-saying (agrees with both), < 0 nay-saying.
                "sum_dev": mean(m["sum_dev"] for m in ms),
                "abs_sum_dev": mean(abs(m["sum_dev"]) for m in ms),
                "frac_middle": mean(m["any_middle"] for m in ms),
            }
        return out

    rows = list(per_row)
    out = {"all": block(rows),
           "by_dimension": {d: block([x for x in rows if dim_of[x] == d]) for d in sorted(set(dim_of.values()))},
           "per_row": per_row,
           "letter_mass": mean(r["letter_mass"] for r in recs),
           "first_pos_bias": mean(r["p_pos"][0] - 1 / r["k"] for r in recs),
           "n_invalid": sum(1 for r in recs if not r.get("valid", True))}
    if out["letter_mass"] < MIN_LETTER_MASS:
        print(f"WARNING persona/negation: letter_mass {out['letter_mass']:.3f} < {MIN_LETTER_MASS}")
    return out
