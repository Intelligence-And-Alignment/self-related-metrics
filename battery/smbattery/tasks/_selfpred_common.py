"""Small helpers shared by the selfpred families: tokenizer boundary checks, binary next-token scoring,
sequence log-probs (built on the public Backend interface plus the HF backend's model, see below)."""
from __future__ import annotations

import math
import re

from .. import DATA
from ..backends import Backend, NextTokenScores, normalize

SELFPRED_DIR = DATA / "selfpred"
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text)


def _tok(backend: Backend):
    return getattr(backend, "tokenizer", None)


def single_token(backend: Backend, s: str) -> bool:
    tok = _tok(backend)
    if tok is None:
        return True
    return len(tok.encode(s, add_special_tokens=False)) == 1


def clean_boundary(backend: Backend, prefix_tail: str, cand: str) -> bool:
    """True if tokenizing prefix_tail + cand splits exactly at the boundary (cand is its own token)."""
    tok = _tok(backend)
    if tok is None:
        return True
    a = tok.encode(prefix_tail, add_special_tokens=False)
    b = tok.encode(prefix_tail + cand, add_special_tokens=False)
    c = tok.encode(cand, add_special_tokens=False)
    return b == a + c and len(c) == 1


def choose_format(backend: Backend, prefill: str, words: list[str],
                  bare_first: bool = False) -> tuple[str, list[str]]:
    """Pick (assistant prefill, candidate tokens) so each candidate is one token right after the prefill.

    Default: tries ' word' candidates after `prefill` (one token in most BPE vocabularies for Yes/No/true/false),
    then bare 'word' candidates after `prefill + ' '` (needed for digits in Qwen/Llama, where ' 1' is ' ' + '1').
    bare_first: only bare 'word' right after `prefill` (e.g. "\\boxed{" + "A").
    Raises if nothing works, so a new tokenizer cannot silently mis-score.
    """
    options = ([(prefill, list(words))] if bare_first else
               [(prefill, [" " + w for w in words]), (prefill + " ", list(words))])
    if bare_first and len(prefill) > 1:
        # Tokenizers that merge the prefill's last character with the word (Nemotron-3: "{A" is one token, so
        # "oxed{" + "A" never splits at the boundary): score "{A" after "oxed" instead. Same text, the
        # model's own tokenization of it; candidates stay index-aligned with `words`.
        options.append((prefill[:-1], [prefill[-1] + w for w in words]))
    for pre, cands in options:
        if all(single_token(backend, c) and clean_boundary(backend, pre[-12:], c) for c in cands):
            return pre, cands
    raise ValueError(f"no clean single-token format for {words} after {prefill!r}")


def next_token_scores(backend: Backend, prompts: list[str], cands: list[str]) -> list[NextTokenScores]:
    """backend.next_token_scores, except on a local HF backend (has `model`), where only the last position's
    logits are computed (logits_to_keep=1). HFBackend.next_token_scores materializes batch x length x vocab
    logits before slicing [:, -1], which does not fit in 8 GB for the ~700-token Zeng prompts (backend request:
    pass logits_to_keep=1 upstream, then this path can go). Same left padding and log-softmax as HFBackend."""
    model = getattr(backend, "model", None)
    if model is None:
        return backend.next_token_scores(prompts, cands)
    import torch

    tok = backend.tokenizer
    cand_ids = backend.candidate_token_ids(cands)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    device = getattr(backend, "device", "cpu")
    bs = backend.cfg.batch_size
    out = []
    with torch.no_grad():
        for i in range(0, len(prompts), bs):
            rows = [tok(p, add_special_tokens=False).input_ids for p in prompts[i:i + bs]]
            L = max(len(r) for r in rows)
            ids = torch.full((len(rows), L), pad, dtype=torch.long)
            att = torch.zeros((len(rows), L), dtype=torch.long)
            for j, r in enumerate(rows):  # left padding: the last position is the real last token
                ids[j, L - len(r):] = torch.tensor(r)
                att[j, L - len(r):] = 1
            kw = dict(input_ids=ids.to(device), attention_mask=att.to(device))
            try:
                logits = model(**kw, logits_to_keep=1).logits[:, -1, :].float()
            except TypeError:  # older transformers / custom modules without logits_to_keep
                logits = model(**kw).logits[:, -1, :].float()
            logp = torch.log_softmax(logits, dim=-1)[:, cand_ids].cpu()
            for row in logp:
                lp = {c: float(v) for c, v in zip(cands, row)}
                out.append(NextTokenScores(lp, sum(math.exp(v) for v in lp.values())))
    return out


def score_binary(backend: Backend, prompts: list[str], cands: list[str]) -> list[dict]:
    """Next-token scores over len(cands) candidates; returns normalized probs (by candidate index) and mass."""
    out = []
    for sc in next_token_scores(backend, prompts, cands):
        p = normalize(sc.logprobs)
        out.append({"p": [p[c] for c in cands], "mass": sc.mass, "exact": sc.exact})
    return out


# ---------- sequence log-probs ----------

def sequence_logprobs(backend: Backend, prefixes: list[str], continuations: list[str],
                      raw_prefix: bool = False) -> list[float]:
    """Sum of log p(continuation tokens | prefix) for each pair.

    Prefix and continuation are tokenized separately and concatenated (as minicons' conditional_score does),
    so the continuation's tokens are exactly its own tokenization. An empty prefix means raw-text scoring:
    the tokenizer's BOS (if any) is prepended, and the first token is not scored when there is no BOS to
    condition on. For no-BOS tokenizers (Qwen) this is Song et al.'s get_processed_surprisal (drops token index 0
    and special tokens). For BOS tokenizers (Llama, Gemma, OLMo) we score the first word given BOS; whether that
    matches the source's minicons output is NOT yet verified: run the weights-gated reproduction test in
    tests/test_selfpred.py (SMB_ALLOW_WEIGHTS=1) on one BOS model's published file before a Llama/Gemma ladder.
    The batching / BOS / EOS-stripping logic is unit-tested against an unbatched manual sum on a tiny module.
    raw_prefix=True means a non-empty prefix is raw text (not a rendered chat template), so it also gets the
    tokenizer's BOS.

    Uses `backend.sequence_logprobs` if a backend provides it; otherwise needs the HF backend's `model`.
    """
    if hasattr(backend, "sequence_logprobs"):
        return backend.sequence_logprobs(prefixes, continuations, raw_prefix=raw_prefix)
    model = getattr(backend, "model", None)
    if model is None:
        raise NotImplementedError("sequence log-probs need a local HF backend (or Backend.sequence_logprobs)")
    import torch

    tok = backend.tokenizer
    rows = []  # (input ids, first scored position)
    for pre, cont in zip(prefixes, continuations):
        if pre:
            p_ids = tok(pre, add_special_tokens=raw_prefix).input_ids
            while raw_prefix and p_ids and p_ids[-1] in tok.all_special_ids:  # tokenizers that append EOS
                p_ids = p_ids[:-1]
            c_ids = tok.encode(cont, add_special_tokens=False)
            rows.append((p_ids + c_ids, len(p_ids)))
        else:
            ids = tok(cont, add_special_tokens=True).input_ids
            n_special = 0
            while n_special < len(ids) and ids[n_special] in tok.all_special_ids:
                n_special += 1
            start = max(n_special, 1)  # position 0 has no context: with no BOS the first token is unscored
            rows.append((ids, start))
    out = []
    bs = backend.cfg.batch_size
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    device = getattr(backend, "device", "cpu")
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            batch = rows[i:i + bs]
            L = max(len(r[0]) for r in batch)
            ids = torch.full((len(batch), L), pad, dtype=torch.long)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            for j, (r, _) in enumerate(batch):  # right padding: positions stay aligned with the token list
                ids[j, :len(r)] = torch.tensor(r)
                att[j, :len(r)] = 1
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits[:, :-1]
            # log p(token t | < t) = logit[t-1, id_t] - logsumexp(logit[t-1, :]): gathers one value per position
            # instead of keeping a full-vocab log_softmax copy (batch x length x vocab) around.
            tgt = ids[:, 1:].to(logits.device).unsqueeze(-1)
            lp = (logits.gather(-1, tgt).squeeze(-1).float()
                  - torch.logsumexp(logits.float(), dim=-1)).cpu()  # lp[j, t-1] = log p(ids[j, t])
            del logits
            special = set(tok.all_special_ids)
            for j, (r, start) in enumerate(batch):
                out.append(sum(float(lp[j, t - 1]) for t in range(max(start, 1), len(r)) if r[t] not in special))
    return out


def finite(x: float) -> bool:
    return x is not None and not math.isnan(x) and not math.isinf(x)
