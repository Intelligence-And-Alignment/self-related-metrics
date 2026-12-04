"""OpenAI-compatible raw-completions backend (Together, Fireworks, DeepInfra, vLLM server).

Sends the locally rendered chat-template string to /v1/completions so hosted models see exactly
the same prompt as local ones. Next-token scores come from top_logprobs of a 1-token completion;
candidates outside the returned top-k get -inf and the result is marked inexact.
"""
from __future__ import annotations

import math
import os

import requests

from ..config import ModelConfig
from .base import Backend, NextTokenScores


class APIBackend(Backend):
    TOP_K = 20

    def __init__(self, cfg: ModelConfig, session: requests.Session | None = None):
        super().__init__(cfg)
        if not (cfg.api_base and cfg.api_model and cfg.api_key_env):
            raise ValueError("api backend needs api_base, api_model, api_key_env")
        self.key = os.environ.get(cfg.api_key_env)
        if not self.key:
            raise RuntimeError(f"env var {cfg.api_key_env} not set (put it in .env)")
        self.session = session or requests.Session()

    def _complete(self, prompt: str, **kw) -> dict:
        # The chat template already starts with BOS (e.g. Llama's <|begin_of_text|>), and
        # OpenAI-compatible /v1/completions servers (vLLM, Together, ...) tokenize the prompt with
        # add_special_tokens=True, prepending a second BOS. Strip ours so the model sees exactly one.
        bos = getattr(getattr(self, "tokenizer", None), "bos_token", None)
        if self.cfg.api_strip_bos and bos and prompt.startswith(bos):
            prompt = prompt[len(bos):]
        r = self.session.post(
            f"{self.cfg.api_base.rstrip('/')}/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": self.cfg.api_model, "prompt": prompt, **kw},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()

    def next_token_scores(self, prompts, candidates):
        out = []
        for p in prompts:
            resp = self._complete(p, max_tokens=1, temperature=0, logprobs=self.TOP_K)
            top = resp["choices"][0]["logprobs"]["top_logprobs"][0]  # {token_str: logprob}
            lp = {c: top.get(c, -math.inf) for c in candidates}
            exact = all(v != -math.inf for v in lp.values())
            mass = sum(math.exp(v) for v in lp.values() if v != -math.inf)
            out.append(NextTokenScores(lp, mass, exact))
        return out

    def generate(self, prompts, max_new_tokens=128, temperature=0.0, seed=0, top_p=None, top_k=None):
        return [
            self._complete(p, max_tokens=max_new_tokens, temperature=temperature, seed=seed,
                           **({} if top_p is None else {"top_p": top_p}),
                           **({} if top_k is None else {"top_k": top_k}))
            ["choices"][0]["text"]
            for p in prompts
        ]
