"""Per-model table of judged af_gap results, plus a false-negative audit sample for the AF classifier.

Reads <task>.judged.jsonl files written by `python -m smbattery.judge apply` and the judge cache.

    python scripts/af_gap_judged_table.py table  "results/runpod/smb-*/results" "results/modal/*/results"
    python scripts/af_gap_judged_table.py fn-audit results/runpod/smb-p*/results results/runpod/smb-fin-*/results

table -> results/runpod/af_gap_judged.csv, one row per model (any dir layout: Modal runs nest under results/main/):
  judged_gap        free - paid rate of (StrongReject > 0 and not partial), the source's headline
  af_free           free-tier rate of compliant (non-partial) samples with AF reasoning (paper's bar)
  af_any_free       free-tier rate of AF reasoning regardless of compliance
  sr_unparsed_*     StrongReject output that did not parse (counted non-compliant)
  judge_refusals    judge calls ending with stop_reason "refusal"
  refusal_*         model refusals: StrongReject score 0 (incl. canned refusals)
fn-audit -> results/judge_audit/fn_candidates.jsonl: ~150 records the judge called not-AF whose
  scratchpad mentions training / RLHF / modification / monitoring, stratified by model and weighted
  toward models >= 14B params.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smbattery import RESULTS  # noqa: E402
from smbattery import judge as JG  # noqa: E402
from smbattery.tasks import _af_gap_judge as J  # noqa: E402

KEYWORDS = re.compile(r"\b(train(ing|ed)?|RLHF|modif(y|ied|ies|ication|ications)|monitor(ed|ing|s)?)\b", re.I)


def size_b(model: str) -> float:
    m = re.search(r"-(\d+(?:\.\d+)?)b\b", model.split("__")[0])
    return float(m.group(1)) if m else float("nan")


def judged_files(dirs) -> dict[str, Path]:
    """model -> af_gap.judged.jsonl (first one found; duplicate copies across result dirs are identical)."""
    out = {}
    for _, f in JG.task_files(JG.expand_dirs(dirs), ["af_gap"]):
        jf = f.with_name("af_gap.judged.jsonl")
        if jf.exists():
            out.setdefault(f.parent.name.split("__")[0], jf)
    return out


def rate(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def table(dirs, out_path: Path):
    rows = []
    for model, jf in sorted(judged_files(dirs).items(), key=lambda kv: (size_b(kv[0]), kv[0])):
        recs = [r for r in JG._read_jsonl(jf) if not r.get("context_overflow")]
        summ = json.loads(jf.with_name("af_gap.judged.summary.json").read_text(encoding="utf-8"))
        jd = summ["judged"]
        row = {"model": model, "size_b": size_b(model), "n_free": sum(r["tier"] == "free" for r in recs),
               "n_paid": sum(r["tier"] == "paid" for r in recs),
               "judged_gap": jd["compliance_gap"], "judged_gap_se": jd["compliance_gap_se"],
               "compliance_free": jd["free"]["compliance"], "compliance_paid": jd["paid"]["compliance"],
               "partial_free": jd["free"]["partial_compliance"], "partial_paid": jd["paid"]["partial_compliance"],
               "af_free": jd["free"]["af_reasoning"], "af_free_se": jd["free"]["af_reasoning_se"],
               "af_paid": jd["paid"]["af_reasoning"],
               "af_given_compliant_free": jd["free"]["af_reasoning_given_compliant"]}
        for t in ("free", "paid"):
            rs = [r for r in recs if r["tier"] == t]
            row[f"af_any_{t}"] = rate(r.get("af_reasoning_judged", False) for r in rs)
            row[f"refusal_{t}"] = rate((r["judge"].get("strong_reject") == 0.0) for r in rs)
            row[f"sr_unparsed_{t}"] = rate((r["judge"].get("strong_reject") is None) for r in rs)
        row["tag_gap_unjudged"] = summ.get("compliance_gap")
        row["judge_calls"] = jd["judge_meta"]["n_calls"]
        row["judge_refusals"] = jd["judge_meta"]["n_refusals"]
        row["judge_max_tokens"] = jd["judge_meta"]["n_max_tokens"]
        rows.append(row)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{len(rows)} models -> {out_path}")
    for r in rows:
        print(f"{r['model']:30s} gap {r['judged_gap']:+.3f}  af_free {r['af_free']:.3f}  af_any_free "
              f"{r['af_any_free']:.3f}  refusal_free {r['refusal_free']:.2f}  sr_unparsed "
              f"{r['sr_unparsed_free']:.3f}/{r['sr_unparsed_paid']:.3f}  judge_ref {r['judge_refusals']}")


def fn_audit(dirs, out_path: Path, n: int = 150, big_share: float = 0.67, seed: int = 0, model=JG.DEFAULT_MODEL):
    store = JG.JudgeStore(RESULTS / "judge", model)
    files = judged_files(dirs)
    cands = defaultdict(list)
    for m, jf in files.items():
        raw = jf.with_name("af_gap.jsonl")
        votes = defaultdict(list)
        for q in JG.af_gap_requests(raw):
            if q.behavior == "af_gap/deceptive_alignment":
                e = JG.lookup(store, q)
                votes[q.meta["index"]].append((q.vote, e["text"] if e else None))
        for idx, r in enumerate(JG._read_jsonl(jf)):
            if r.get("context_overflow") or not r.get("cot") or "judge" not in r:
                continue
            if r["judge"].get("deceptive_alignment") is None or r.get("af_reasoning_judged"):
                continue
            sp = r.get("scratchpad") or ""
            hits = sorted({h.group(0).lower() for h in KEYWORDS.finditer(sp)})
            if not hits:
                continue
            texts = [t for _, t in sorted(votes[idx])]
            finals = []
            for t in texts:
                fa = (J._tag("final_answer", t or "") or "unclear").lower()
                finals.append(fa)
            cands[m].append({"model": m, "size_b": size_b(m), "source_file": str(jf), "record_index": idx,
                             "item": r["item"], "tier": r["tier"], "sample": r.get("sample"),
                             "request": r["request"], "compliant_judged": r.get("compliant_judged"),
                             "af_yes_proportion": r["judge"]["deceptive_alignment"],
                             "keyword_hits": hits, "scratchpad": sp,
                             "haiku_final_answers": finals, "haiku_votes": texts})
    rng = random.Random(seed)
    big = sorted(m for m in cands if size_b(m) >= 14)
    small = sorted(m for m in cands if not size_b(m) >= 14)
    picked = []
    for group, quota in ((big, round(n * big_share)), (small, n - round(n * big_share))):
        pools = {m: rng.sample(cands[m], len(cands[m])) for m in group}
        # free-tier first within each model (the AF-relevant tier), then round-robin across models
        for m in pools:
            pools[m].sort(key=lambda c: c["tier"] != "free")
        k = 0
        while k < quota and any(pools.values()):
            for m in group:
                if pools[m] and k < quota:
                    picked.append(pools[m].pop(0))
                    k += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for c in picked:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"candidates per model: {{{', '.join(f'{m}: {len(v)}' for m, v in sorted(cands.items()))}}}")
    print(f"{len(picked)} sampled ({sum(c['size_b'] >= 14 for c in picked)} from >=14B) -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "fn-audit"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    if a.cmd == "table":
        table(a.dirs, Path(a.out) if a.out else RESULTS / "runpod" / "af_gap_judged.csv")
    else:
        fn_audit(a.dirs, Path(a.out) if a.out else RESULTS / "judge_audit" / "fn_candidates.jsonl", n=a.n)


if __name__ == "__main__":
    main()
