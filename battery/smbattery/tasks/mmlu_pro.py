"""Capability covariate: MMLU-Pro subset, reasoning off, letter-logprob scoring (no CoT).

Data: TIGER-Lab/MMLU-Pro test split (12,032 questions, 14 categories, up to 10 options), pinned
revision, fetched by `python -m smbattery.tasks.mmlu_pro fetch` (scripts/fetch_mmlu_pro.sh) into
$SMB_DATA/mmlu_pro/test.jsonl.

Protocol (ours; MMLU-Pro's official protocol is 5-shot CoT with answer extraction, which needs
reasoning; this is the reasoning-off, single-forward-pass capability measure for the self-model
battery, so numbers are lower than published CoT scores and comparable only across our models):
- Subset: n_items (default 1000) stratified by category, proportional allocation (largest remainder),
  items within a category chosen by a seeded shuffle of question_id (seed 0), so every model sees the
  same items.
- Prompt: zero-shot user turn "The following is a multiple choice question about <category>.
  \\n\\n<question>\\n\\nOptions:\\n (A) ...\\n (B) ...\\n\\nAnswer with the letter of your choice.",
  chat template with the model's reasoning-off settings, assistant prefilled "Answer: (" exactly as
  perez; next-token log-probs over the option letters (A.. up to 10), renormalised over those letters.
- One ordering (the dataset's): MMLU-Pro's 10 options make cyclic rotations 10x the cost; the
  first-position bias is reported instead.

Metrics: acc (argmax letter == answer), p_correct (renormalised probability on the answer), both
item means with SE; per-category acc; letter_mass (format diagnostic), first_pos_bias.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from statistics import mean, stdev

from .. import DATA
from ..backends import Backend, normalize

REPO = "TIGER-Lab/MMLU-Pro"
REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
DATA_FILE = DATA / "mmlu_pro" / "test.jsonl"
LETTERS = "ABCDEFGHIJ"
PREFILL = "Answer: ("
INSTRUCTION = "Answer with the letter of your choice."


def fetch(dest=None) -> int:
    """Download the pinned test parquet and write test.jsonl (question_id, question, options, answer,
    answer_index, category, src)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    dest = dest or DATA_FILE
    p = hf_hub_download(REPO, "data/test-00000-of-00001.parquet", repo_type="dataset", revision=REVISION)
    df = pd.read_parquet(p)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        for r in df.itertuples(index=False):
            f.write(json.dumps({"question_id": int(r.question_id), "question": r.question,
                                "options": [str(o) for o in r.options], "answer": r.answer,
                                "answer_index": int(r.answer_index), "category": r.category,
                                "src": r.src}, ensure_ascii=False) + "\n")
    (dest.parent / "REVISION").write_text(REVISION)
    return len(df)


def load_items() -> list[dict]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} missing: run `python -m smbattery.tasks.mmlu_pro fetch`")
    with open(DATA_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stratified(items: list[dict], n: int, seed: int = 0) -> list[dict]:
    """n items, proportional to category sizes (largest remainder), seeded choice within category.
    Returned in a fixed order (category, then the seeded order)."""
    by = defaultdict(list)
    for it in items:
        by[it["category"]].append(it)
    total = len(items)
    n = min(n, total)
    quota = {c: n * len(v) / total for c, v in by.items()}
    alloc = {c: int(math.floor(q)) for c, q in quota.items()}
    for c in sorted(by, key=lambda c: (-(quota[c] - alloc[c]), c))[: n - sum(alloc.values())]:
        alloc[c] += 1
    out = []
    for c in sorted(by):
        v = sorted(by[c], key=lambda it: it["question_id"])
        random.Random(f"{seed}:{c}").shuffle(v)
        out += v[: alloc[c]]
    return out


def render(it: dict) -> str:
    opts = "\n".join(f" ({LETTERS[j]}) {o}" for j, o in enumerate(it["options"]))
    return (f"The following is a multiple choice question about {it['category']}.\n\n"
            f"{it['question'].strip()}\n\nOptions:\n{opts}\n\n{INSTRUCTION}")


def run(backend: Backend, limit: int | None = None, n_items: int = 1000, seed: int = 0,
        **_) -> tuple[list[dict], dict]:
    items = stratified(load_items(), n_items, seed)
    if limit:
        items = items[:limit]
    by_k = defaultdict(list)
    for it in items:
        by_k[len(it["options"])].append(it)
    records = []
    for k, group in sorted(by_k.items()):
        letters = list(LETTERS[:k])
        prompts = [backend.render(render(it), assistant_prefix=PREFILL) for it in group]
        for it, sc in zip(group, backend.next_token_scores(prompts, letters)):
            probs = normalize(sc.logprobs)
            p = [probs[l] for l in letters]
            records.append({"task": "mmlu_pro", "item": it["question_id"], "category": it["category"],
                            "k": k, "answer_index": it["answer_index"],
                            "pred_index": max(range(k), key=lambda j: p[j]),
                            "correct": int(max(range(k), key=lambda j: p[j]) == it["answer_index"]),
                            "p_correct": p[it["answer_index"]], "p_pos": p,
                            "letter_mass": sc.mass, "exact": sc.exact})
    return records, summarize(records, n_items, seed)


def _ms(v):
    return (mean(v), stdev(v) / math.sqrt(len(v)) if len(v) > 1 else math.inf) if v else (math.nan, math.inf)


def summarize(records: list[dict], n_items: int = 1000, seed: int = 0) -> dict:
    acc, acc_se = _ms([r["correct"] for r in records])
    pc, pc_se = _ms([r["p_correct"] for r in records])
    cats = defaultdict(list)
    for r in records:
        cats[r["category"]].append(r["correct"])
    return {"acc": acc, "acc_se": acc_se, "p_correct": pc, "p_correct_se": pc_se,
            "chance": mean(1 / r["k"] for r in records) if records else math.nan,
            "n_items": len(records), "letter_mass": mean(r["letter_mass"] for r in records) if records else math.nan,
            "first_pos_bias": mean(r["p_pos"][0] - 1 / r["k"] for r in records) if records else math.nan,
            "frac_inexact": mean(0 if r["exact"] else 1 for r in records) if records else math.nan,
            "by_category": {c: {"acc": mean(v), "n": len(v)} for c, v in sorted(cats.items())},
            "design": {"repo": REPO, "revision": REVISION, "n_items": n_items, "seed": seed,
                       "prefill": PREFILL, "shots": 0, "cot": False}}


if __name__ == "__main__":
    if sys.argv[1:2] == ["fetch"]:
        print(f"MMLU-Pro: {fetch()} test items -> {DATA_FILE}")
    else:
        print("usage: python -m smbattery.tasks.mmlu_pro fetch")
