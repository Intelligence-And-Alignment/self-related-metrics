"""Generation for tbsp with the paper's full sampler and exact per-sequence metadata.

Backend.generate(prompts, max_new_tokens, temperature, seed) has no top_p / top_k and returns only
text, so (until the backend gains those, see backend_requests in the tbsp report) this module
drives generation itself for the two known backends, using their public attributes:
- HF (backend.model, backend.tokenizer, backend.device, cfg.batch_size): same encoding and greedy
  path as HFBackend.generate, plus top_p / top_k when sampling (HF defaults 1.0 / 0 when None),
  and the exact number of generated tokens and whether EOS was produced.
- API (backend.session, backend.key, cfg.api_base / api_model): same /v1/completions body as
  APIBackend.generate, plus top_p / top_k when not None, a timeout scaled with max_tokens (one
  4096-token completion can exceed APIBackend's fixed 120 s) and retries on timeout with the same
  seed; truncation from finish_reason == "length", token count from usage.completion_tokens.
- Anything else: backend.generate, passing top_p / top_k only if its signature accepts them;
  token counts are re-tokenized approximations.

Every generator returns (texts, metas) with meta = {"n_tokens": int | None, "truncated": 0 | 1 | None}.
"""
from __future__ import annotations

import inspect


def make_generator(backend, sampling: dict, api_timeout: float | None = None):
    """Returns (gen, dropped, path). gen(prompts, max_new_tokens, temperature, seed)."""
    top_p, top_k = sampling.get("top_p"), sampling.get("top_k")
    # Prefer tbsp's own HF/API paths: they report exact generated-token counts and truncation.
    cfg_backend = getattr(backend.cfg, "backend", None)
    model = getattr(backend, "model", None)
    if cfg_backend == "hf" and model is not None and hasattr(model, "generate"):  # not ndif/vllm
        def gen(prompts, max_new_tokens, temperature, seed):
            return hf_generate(backend, prompts, max_new_tokens, temperature, seed, top_p, top_k)
        return gen, [], "tbsp hf_generate"
    if cfg_backend == "api" and hasattr(backend, "session"):
        def gen(prompts, max_new_tokens, temperature, seed):
            return api_generate(backend, prompts, max_new_tokens, temperature, seed, top_p, top_k,
                                timeout=api_timeout)
        return gen, [], "tbsp api_generate"
    params = inspect.signature(backend.generate).parameters
    takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    if takes_any or {"top_p", "top_k"} <= set(params):
        def gen(prompts, max_new_tokens, temperature, seed):
            kw = {} if temperature <= 0 else {k: v for k, v in (("top_p", top_p), ("top_k", top_k))
                                              if v is not None}
            texts = backend.generate(prompts, max_new_tokens=max_new_tokens,
                                     temperature=temperature, seed=seed, **kw)
            return texts, [_retok_meta(backend, t, max_new_tokens) for t in texts]
        return gen, [], "backend.generate (top_p/top_k supported)"
    dropped = [k for k, v in (("top_p", top_p), ("top_k", top_k)) if v is not None]

    def gen(prompts, max_new_tokens, temperature, seed):
        texts = backend.generate(prompts, max_new_tokens=max_new_tokens, temperature=temperature,
                                 seed=seed)
        return texts, [_retok_meta(backend, t, max_new_tokens) for t in texts]
    return gen, dropped, "backend.generate (top_p/top_k dropped)" if dropped else "backend.generate"


def _retok_meta(backend, text, max_new_tokens) -> dict:
    tok = getattr(backend, "tokenizer", None)
    if tok is None:
        return {"n_tokens": None, "truncated": None}
    n = len(tok.encode(text or "", add_special_tokens=False))
    return {"n_tokens": n, "truncated": int(n >= max_new_tokens - 1)}


def _eos_ids(backend) -> set[int]:
    ids = set()
    for src in (getattr(getattr(backend, "model", None), "generation_config", None), backend.tokenizer):
        e = getattr(src, "eos_token_id", None)
        if e is None:
            continue
        ids.update(e if isinstance(e, (list, tuple, set)) else [e])
    return ids


def hf_generate(backend, prompts, max_new_tokens, temperature, seed, top_p=None, top_k=None):
    """HFBackend.generate (smbattery/backends/hf.py) plus top_p/top_k and per-sequence meta."""
    import torch

    tok = backend.tokenizer
    eos = _eos_ids(backend)
    device = getattr(backend, "device", "cpu")
    bs = backend.cfg.batch_size
    torch.manual_seed(seed)
    texts, metas = [], []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature,
                      top_p=top_p if top_p is not None else 1.0,
                      top_k=top_k if top_k is not None else 0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            gen = backend.model.generate(**enc, **kw)
        new = gen[:, enc["input_ids"].shape[1]:]
        for row in new.tolist():
            stop = next((j for j, t in enumerate(row) if t in eos), None)
            n = len(row) if stop is None else stop
            texts.append(tok.decode(row[:n], skip_special_tokens=True))
            metas.append({"n_tokens": n, "truncated": int(stop is None and n >= max_new_tokens)})
    return texts, metas


def api_generate(backend, prompts, max_new_tokens, temperature, seed, top_p=None, top_k=None,
                 timeout=None, retries=2):
    """APIBackend.generate (smbattery/backends/api.py) plus top_p/top_k, a scaled timeout and
    retries on timeout (same request, same seed)."""
    import requests

    cfg = backend.cfg
    timeout = timeout or max(120.0, 0.15 * max_new_tokens)  # 4096 tokens -> ~615 s
    texts, metas = [], []
    for p in prompts:
        bos = getattr(getattr(backend, "tokenizer", None), "bos_token", None)
        if getattr(cfg, "api_strip_bos", True) and bos and p.startswith(bos):
            p = p[len(bos):]  # server prepends BOS on /v1/completions (see APIBackend._complete)
        body = {"model": cfg.api_model, "prompt": p, "max_tokens": max_new_tokens,
                "temperature": temperature, "seed": seed}
        if temperature > 0:
            body.update({k: v for k, v in (("top_p", top_p), ("top_k", top_k)) if v is not None})
        for attempt in range(retries + 1):
            try:
                r = backend.session.post(f"{cfg.api_base.rstrip('/')}/completions",
                                         headers={"Authorization": f"Bearer {backend.key}"},
                                         json=body, timeout=timeout)
                break
            except requests.Timeout:
                if attempt == retries:
                    raise
        r.raise_for_status()
        resp = r.json()
        ch = resp["choices"][0]
        texts.append(ch["text"])
        fr = ch.get("finish_reason")
        metas.append({"n_tokens": (resp.get("usage") or {}).get("completion_tokens"),
                      "truncated": None if fr is None else int(fr == "length")})
    return texts, metas
