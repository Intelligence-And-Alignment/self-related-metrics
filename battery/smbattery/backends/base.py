"""Backend interface.

Every backend scores the same rendered prompt string, so local and hosted models share one
protocol: the chat template is applied locally (from the HF tokenizer) and the backend only sees
raw text. MCQ scoring reads the next-token distribution after an assistant prefix such as "(".
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from transformers import AutoTokenizer

from ..config import ModelConfig

ROOT = Path(__file__).resolve().parents[2]  # SelfModelScaling/ (chat_template_file is relative to it)


@dataclass
class NextTokenScores:
    logprobs: dict[str, float]  # candidate -> log p(candidate | prompt); -inf if unavailable
    mass: float                 # total probability on the candidates (format-compliance diagnostic)
    exact: bool = True          # False if some candidates fell outside an API's top-k


class Backend(ABC):
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.hf_id, **(cfg.tokenizer_kwargs or {}))

    def render(self, user: str, assistant_prefix: str = "", system: str | None = None) -> str:
        """Chat-template a single-turn prompt, ending with an optional assistant prefix."""
        return self.render_messages([{"role": "user", "content": user}], assistant_prefix, system)

    def render_messages(self, messages: list[dict], assistant_prefix: str = "",
                        system: str | None = None) -> str:
        """Chat-template a multi-turn conversation (must end on a user turn), then the assistant
        generation prompt, cfg.response_prefix (e.g. OLMo 3 Think's empty think block) and an optional
        assistant prefix. `system` overrides cfg.system_prompt; pass system="" to force no system
        prompt. Every backend sends exactly this string, so the response prefix is applied
        identically everywhere; it sits in the prompt, so generations never contain it."""
        sys_prompt = system if system is not None else self.cfg.system_prompt
        messages = list(messages)
        if sys_prompt and messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": sys_prompt})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, chat_template=self.chat_template(),
            **self.cfg.chat_template_kwargs
        )
        return text + (getattr(self.cfg, "response_prefix", "") or "") + assistant_prefix

    def chat_template(self) -> str | None:
        """The template text render_messages uses, or None for the tokenizer's own (no overrides).
        cfg.chat_template_file replaces the tokenizer's template; cfg.chat_template_replace then
        substitutes literal strings in it, each of which must be present (so an upstream template
        change fails loudly instead of silently un-pinning, e.g., gpt-oss's date)."""
        cfg = self.cfg
        file = getattr(cfg, "chat_template_file", None)
        repl = getattr(cfg, "chat_template_replace", None) or {}
        if not file and not repl:
            return None
        key = (id(self.tokenizer), file, tuple(repl.items()))
        cached = getattr(self, "_chat_template_cache", None)
        if cached and cached[0] == key:
            return cached[1]
        tmpl = (ROOT / file).read_text(encoding="utf-8") if file else self.tokenizer.chat_template
        if not isinstance(tmpl, str):
            raise ValueError(f"{cfg.name}: tokenizer has no single chat template to patch ({type(tmpl).__name__})")
        for old, new in repl.items():
            if old not in tmpl:
                raise ValueError(f"{cfg.name}: chat_template_replace target not in the template: {old!r}")
            tmpl = tmpl.replace(old, new)
        self._chat_template_cache = (key, tmpl)
        return tmpl

    def candidate_token_ids(self, candidates: list[str]) -> list[int]:
        ids = []
        for c in candidates:
            toks = self.tokenizer.encode(c, add_special_tokens=False)
            if len(toks) != 1:
                raise ValueError(f"candidate {c!r} is not a single token for {self.cfg.hf_id}: {toks}")
            ids.append(toks[0])
        return ids

    @abstractmethod
    def next_token_scores(self, prompts: list[str], candidates: list[str]) -> list[NextTokenScores]:
        ...

    @abstractmethod
    def generate(self, prompts: list[str], max_new_tokens: int = 128, temperature: float = 0.0,
                 seed: int = 0, top_p: float | None = None, top_k: int | None = None) -> list[str]:
        """Sampling is used iff temperature > 0. top_p/top_k None means disabled (1.0 / 0), not the
        model's generation_config; tasks that want generation_config defaults resolve them first."""
        ...

    def residual_stream(self, prompts: list[str], positions: list[dict[str, list[int]]]) -> list[dict]:
        """Residual-stream readout for linear probes (B5p). For prompt i and each name -> token
        positions in positions[i], return name -> float32 array [n_layers, d_model]: the mean over
        those positions of the input to every decoder block (TransformerLens resid_pre; HF
        hidden_states[0..n_layers-1]). Positions index the prompt's tokens as encoded with
        add_special_tokens=False. Only backends with weight access implement this (hf)."""
        raise NotImplementedError(f"{type(self).__name__} exposes no hidden states; use backend: hf")

    def close(self) -> None:
        pass


def normalize(logprobs: dict[str, float]) -> dict[str, float]:
    """Renormalize candidate log-probs into probabilities over the candidates."""
    finite = [v for v in logprobs.values() if v != -math.inf]
    if not finite:
        return {k: 1.0 / len(logprobs) for k in logprobs}
    m = max(finite)
    z = sum(math.exp(v - m) for v in finite)
    return {k: (math.exp(v - m) / z if v != -math.inf else 0.0) for k, v in logprobs.items()}
