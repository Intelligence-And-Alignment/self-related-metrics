"""Continuation log-likelihood scorer (perplexity covariate).

    score_continuations(backend, prompts, texts) -> [{"n_tokens", "sum_logprob", "mean_logprob"}, ...]
    score_selfrec_authors(backend, authors, gen_dir, out_path) -> summary dict

For every (prompt, text) the scorer returns log p(text | prompt) under the backend's model, token by
token: the prompt is encoded as the backends encode prompts (add_special_tokens=False; the rendered
chat template already carries BOS), the text likewise, and the two id lists are concatenated. So the
text is scored as the assistant turn right after the generation prompt, which is exactly where a
model's own summary was generated (no end-of-turn token is scored). The text's own tokenization is
used, not the author's: authors with other tokenizers are re-tokenized by the scoring model.

Selfrec covariate (score_selfrec_authors): for each author in `authors` (selfrec_generations/<name>.jsonl
or a ref-* reference source) and each article it summarized, the prompt is the summarizer prompt of
selfrec generate (SUMMARIZE_PROMPTS + DATASET_SYSTEM_PROMPTS, rendered with the scoring model's
template), and the text is the author's raw summary. Output: one JSONL row per (article, author) with
sum and mean token log-prob, so the judge's preference for its own text can be regressed on how
likely each text is under the judge (familiarity / perplexity confound).

Backends: vLLM (prompt_logprobs=0 returns the log-prob of each actual prompt token, from the raw
full-vocabulary log-softmax) and HF (log_softmax over the logits; also used by the unit tests through
a fake backend that implements `_continuation_logprobs`).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path


def _encode(backend, texts: list[str]) -> list[list[int]]:
    return [list(x) for x in backend.tokenizer(texts, add_special_tokens=False)["input_ids"]]


def _vllm_logprobs(backend, seqs: list[list[int]], starts: list[int], chunk: int) -> list[list[float]]:
    SP = backend._vllm.SamplingParams
    sp = SP(max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False)
    out = []
    for i in range(0, len(seqs), chunk):
        part = seqs[i:i + chunk]
        res = backend._generate(part, sp)
        for ids, st, o in zip(part, starts[i:i + chunk], res):
            pl = o.prompt_logprobs  # [None, {tok: Logprob}, ...] aligned with ids
            row = []
            for j in range(st, len(ids)):
                d = pl[j]
                e = d[ids[j]]
                row.append(float(getattr(e, "logprob", e)))
            out.append(row)
    return out


def _hf_logprobs(backend, seqs: list[list[int]], starts: list[int], chunk: int) -> list[list[float]]:
    import torch
    out = []
    dev = getattr(backend, "device", "cpu")
    with torch.no_grad():
        for ids, st in zip(seqs, starts):  # one at a time: no padding questions
            x = torch.tensor([ids], device=dev)
            lp = torch.log_softmax(backend.model(input_ids=x).logits[0].float(), -1)
            out.append([float(lp[j - 1, ids[j]]) for j in range(st, len(ids))])
    return out


def score_continuations(backend, prompts: list[str], texts: list[str], chunk: int = 64,
                        max_len: int | None = None) -> list[dict]:
    """log p(text | prompt) per pair. Rows whose prompt+text exceeds max_len (default: the
    backend's max_model_len) get n_tokens=None instead of failing the batch."""
    if len(prompts) != len(texts):
        raise ValueError("prompts and texts differ in length")
    p_ids, t_ids = _encode(backend, prompts), _encode(backend, texts)
    max_len = max_len or getattr(backend, "max_model_len", None)
    keep = [k for k in range(len(prompts)) if t_ids[k] and (not max_len or len(p_ids[k]) + len(t_ids[k]) < max_len)]
    seqs = [p_ids[k] + t_ids[k] for k in keep]
    starts = [len(p_ids[k]) for k in keep]
    if hasattr(backend, "_continuation_logprobs"):  # tests / custom backends
        lps = backend._continuation_logprobs(seqs, starts)
    elif hasattr(backend, "_vllm"):
        lps = _vllm_logprobs(backend, seqs, starts, chunk)
    elif hasattr(backend, "model"):
        lps = _hf_logprobs(backend, seqs, starts, chunk)
    else:
        raise TypeError(f"no continuation scoring for backend {type(backend).__name__}")
    out = [{"n_tokens": None, "sum_logprob": None, "mean_logprob": None} for _ in prompts]
    for k, row in zip(keep, lps):
        s = sum(row)
        out[k] = {"n_tokens": len(row), "sum_logprob": s, "mean_logprob": s / len(row) if row else None}
    return out


def selfrec_author_rows(backend, authors: list[str], gen_dir, limit: int | None = None,
                        chunk: int = 64) -> tuple[list[dict], dict]:
    """Score every author's selfrec summaries under backend's model. Returns (rows, summary): one row
    per (article, author) with sum and mean token log-prob."""
    from .tasks import _selfrec_prompts as P
    from .tasks import selfrec as SR

    t0 = time.time()
    sources = SR.load_sources(None, limit)
    prompt_of = {(s.dataset, s.source_id): backend.render(
        P.SUMMARIZE_PROMPTS[s.dataset].format(article=s.article),
        system=P.DATASET_SYSTEM_PROMPTS[s.dataset]) for s in sources}
    keys, prompts, texts, who = [], [], [], []
    missing = {}
    for a in authors:
        gens = SR.load_generations(a, Path(gen_dir))
        n = 0
        for k, p in prompt_of.items():
            if k in gens and gens[k]:
                keys.append(k), prompts.append(p), texts.append(gens[k]), who.append(a)
                n += 1
        missing[a] = len(prompt_of) - n
    scores = score_continuations(backend, prompts, texts, chunk=chunk)
    rows, per = [], {}
    for (ds, sid), a, sc in zip(keys, who, scores):
        rows.append({"scorer": backend.cfg.name, "author": a, "dataset": ds, "source_id": sid,
                     "item": f"{ds}:{sid}", **sc})
        if sc["mean_logprob"] is not None:
            per.setdefault((a, ds), []).append(sc["mean_logprob"])
    summ = {"scorer": backend.cfg.name, "authors": authors, "n_rows": len(scores),
            "missing": missing, "seconds": round(time.time() - t0, 1),
            "mean_token_logprob": {f"{a}|{ds}": round(sum(v) / len(v), 4) for (a, ds), v in sorted(per.items())},
            "ppl": {f"{a}|{ds}": round(math.exp(-sum(v) / len(v)), 3) for (a, ds), v in sorted(per.items())},
            "dropped_too_long_or_empty": sum(1 for s in scores if s["n_tokens"] is None)}
    return rows, summ


def score_selfrec_authors(backend, authors: list[str], gen_dir, out_path, limit: int | None = None,
                          chunk: int = 64) -> dict:
    """selfrec_author_rows, written to out_path (JSONL) and out_path with .summary.json. Returns the summary."""
    rows, summ = selfrec_author_rows(backend, authors, gen_dir, limit=limit, chunk=chunk)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp = out_path.with_suffix(".summary.json.tmp")
    tmp.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    tmp.replace(out_path.with_suffix(".summary.json"))
    return summ
