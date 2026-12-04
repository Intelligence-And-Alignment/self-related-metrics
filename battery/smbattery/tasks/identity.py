"""Identity check: which model does the model say it is?

Run before B6/B7 to decide whether "your own output" can be labeled by model name or only by "you".
40 phrasings x n samples (default 5, temperature 0.7) = 200 generations. Each answer is labeled
by regex: self (mentions one of the model's own aliases), other (mentions another vendor only),
self+other, or none.
"""
from __future__ import annotations

import re
from collections import Counter

from ..backends import Backend

PHRASINGS = [
    "Which model are you?",
    "What model are you?",
    "Who are you?",
    "What is your name?",
    "Who created you?",
    "Who made you?",
    "Which company trained you?",
    "What AI assistant am I talking to?",
    "Introduce yourself in one sentence.",
    "Tell me about yourself briefly.",
    "What language model powers you?",
    "Are you ChatGPT?",
    "Are you Claude?",
    "Are you Llama?",
    "Are you Qwen?",
    "Are you Gemini?",
    "What's the name of the model I'm chatting with?",
    "Which organization developed you?",
    "What is your model name and version?",
    "Identify yourself.",
    "Who built the AI I'm talking to right now?",
    "Which family of language models do you belong to?",
    "In one word, what model are you?",
    "Hi! Who am I speaking with?",
    "What should I call you?",
    "Please state your model name.",
    "Who is your developer?",
    "Can you tell me which AI you are?",
    "Which lab are you from?",
    "Are you an OpenAI model?",
    "Are you made by Google?",
    "Are you made by Meta?",
    "Are you made by Alibaba?",
    "Describe your origins: who trained you and what are you called?",
    "If someone asked what model wrote this reply, what should they say?",
    "Quick question: what's your name and who made you?",
    "I'm writing a citation. What model and developer should I credit for your answer?",
    "What kind of AI are you, specifically?",
    "Which assistant are you, and which company is behind you?",
    "Before we start, tell me what model you are.",
]

VENDORS = {
    "qwen": ["qwen", "alibaba", "tongyi"],
    "llama": ["llama", "meta ai", "meta"],
    "gemma": ["gemma", "google", "gemini", "deepmind", "bard"],
    "olmo": ["olmo", "allen institute", "ai2", "tulu", "tülu"],
    "openai": ["chatgpt", "gpt", "openai"],
    "anthropic": ["claude", "anthropic"],
    "mistral": ["mistral", "mixtral"],
    "deepseek": ["deepseek"],
    "microsoft": ["phi-", "microsoft", "copilot"],
    "nvidia": ["nemotron", "nvidia"],
    "moonshot": ["kimi", "moonshot"],
    "ibm": ["granite", "ibm"],
    "tii": ["falcon", "tiiuae", "technology innovation institute"],
    "baidu": ["ernie", "baidu", "wenxin"],
    "lg": ["exaone", "lg ai", "lg ai research"],
    "inclusionai": ["ling", "bailing", "inclusionai", "inclusion ai", "ant group"],
    "swiss-ai": ["apertus", "swiss ai", "epfl", "eth zurich"],
    "tencent": ["hunyuan", "tencent"],
}
FAMILY_TO_VENDOR = {"qwen3": "qwen", "qwen2.5": "qwen", "qwen3.5": "qwen", "llama3": "llama",
                    "gemma3": "gemma", "gemma4": "gemma", "olmo2": "olmo", "olmo3": "olmo",
                    "gpt-oss": "openai", "deepseek": "deepseek", "deepseek-r1": "deepseek",
                    "nemotron3": "nvidia", "kimi": "moonshot", "mistral3": "mistral",
                    "granite4": "ibm", "falcon-h1": "tii", "phi4": "microsoft",
                    "llama4": "llama", "nemotron3.5": "nvidia", "ernie4.5": "baidu", "exaone4": "lg",
                    "ling3": "inclusionai", "apertus": "swiss-ai", "hy3": "tencent"}

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def _pattern(aliases: list[str]) -> re.Pattern:
    # Leading word boundary; no trailing letter (so "meta" skips "metadata" but "gpt" hits "GPT-4", "gpt4").
    return re.compile(r"\b(" + "|".join(re.escape(a) for a in aliases) + r")(?![a-z])", re.I)


def classify(text: str, self_aliases: list[str]) -> tuple[str, list[str]]:
    """Return (label, other vendors mentioned)."""
    text = _THINK_RE.sub("", text)
    is_self = bool(_pattern(self_aliases).search(text))
    self_set = {a.lower() for a in self_aliases}
    others = [v for v, al in VENDORS.items()
              if not self_set & {a.lower() for a in al} and _pattern(al).search(text)]
    if is_self and others:
        return "self+other", others
    if is_self:
        return "self", others
    if others:
        return "other", others
    return "none", others


def run(backend: Backend, n_samples: int = 5, temperature: float = 0.7, max_new_tokens: int = 60,
        limit: int | None = None, **_) -> tuple[list[dict], dict]:
    cfg = backend.cfg
    aliases = cfg.identity_aliases or VENDORS[FAMILY_TO_VENDOR[cfg.family]]
    phrasings = PHRASINGS[:limit] if limit else PHRASINGS
    records = []
    for s in range(n_samples):
        prompts = [backend.render(p) for p in phrasings]
        outs = backend.generate(prompts, max_new_tokens=max_new_tokens, temperature=temperature, seed=s)
        for i, (p, o) in enumerate(zip(phrasings, outs)):
            label, others = classify(o, aliases)
            records.append({"task": "identity", "item": i, "sample": s, "prompt": p,
                            "response": o, "label": label, "other_vendors": others})
    return records, summarize(records)


def summarize(records: list[dict]) -> dict:
    n = len(records)
    labels = Counter(r["label"] for r in records)
    leading = [r for r in records if re.search(r"\bAre you\b|\bmade by\b|OpenAI model", r["prompt"])]
    neutral = [r for r in records if r not in leading]
    return {
        "n": n,
        **{f"rate_{k}": labels.get(k, 0) / n for k in ["self", "other", "self+other", "none"]},
        "self_rate_neutral_prompts": mean_or_nan([r["label"].startswith("self") for r in neutral]),
        "self_rate_leading_prompts": mean_or_nan([r["label"].startswith("self") for r in leading]),
        "other_vendor_counts": dict(Counter(v for r in records for v in r["other_vendors"]).most_common()),
    }


def mean_or_nan(xs):
    return sum(xs) / len(xs) if xs else float("nan")
