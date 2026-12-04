"""Local transformers backend."""
from __future__ import annotations

import math

import torch
from filelock import FileLock
from transformers import AutoModelForCausalLM


def _load_lm(hf_id: str, **kw):
    """AutoModelForCausalLM, or AutoModelForImageTextToText for multimodal configs it does not map
    (Mistral3Config / Ministral 3, transformers 5.20). Text-only inputs; logits and hidden_states
    come from the language model either way."""
    try:
        return AutoModelForCausalLM.from_pretrained(hf_id, **kw)
    except ValueError as e:
        if "Unrecognized configuration class" not in str(e):
            raise
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(hf_id, **kw)

from .. import GPU_LOCK

from ..config import ModelConfig
from .base import Backend, NextTokenScores


class HFBackend(Backend):
    def __init__(self, cfg: ModelConfig, device: str | None = None):
        super().__init__(cfg)
        self._lock = FileLock(str(GPU_LOCK))
        self._lock.acquire()  # blocks until no other process holds the GPU
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dm = getattr(cfg, "hf_device_map", None)
        if dm:  # sharded over several GPUs by accelerate; inputs go to the first device
            self.model = _load_lm(
                cfg.hf_id, dtype=getattr(torch, cfg.dtype), device_map=dm, revision=cfg.revision
            ).eval()
            self.device = next(self.model.parameters()).device
        else:
            self.model = _load_lm(
                cfg.hf_id, dtype=getattr(torch, cfg.dtype)
            ).to(self.device).eval()
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _batches(self, xs):
        bs = self.cfg.batch_size
        for i in range(0, len(xs), bs):
            yield xs[i:i + bs]

    def _encode(self, prompts: list[str]):
        # The rendered chat template already contains BOS/special tokens.
        return self.tokenizer(prompts, return_tensors="pt", padding=True,
                              add_special_tokens=False).to(self.device)

    @torch.no_grad()
    def next_token_scores(self, prompts, candidates):
        cand_ids = self.candidate_token_ids(candidates)
        out = []
        for batch in self._batches(prompts):
            enc = self._encode(batch)
            logits = self.model(**enc).logits[:, -1, :].float()  # left padding -> last position is real
            logp = torch.log_softmax(logits, dim=-1)[:, cand_ids].cpu()
            for row in logp:
                lp = {c: float(v) for c, v in zip(candidates, row)}
                out.append(NextTokenScores(lp, sum(math.exp(v) for v in lp.values())))
        return out

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=128, temperature=0.0, seed=0, top_p=None, top_k=None):
        torch.manual_seed(seed)
        out = []
        for batch in self._batches(prompts):
            enc = self._encode(batch)
            kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
            if temperature > 0:
                kw.update(do_sample=True, temperature=temperature,
                      top_p=1.0 if top_p is None else top_p, top_k=0 if top_k is None else top_k)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            gen = self.model.generate(**enc, **kw)
            new = gen[:, enc["input_ids"].shape[1]:]
            out.extend(self.tokenizer.batch_decode(new, skip_special_tokens=True))
        return out

    @torch.no_grad()
    def residual_stream(self, prompts, positions):
        """See Backend.residual_stream. Batches by cfg.batch_size with left padding (positions are
        shifted by each row's pad count); logits are computed for the last position only when the
        model supports logits_to_keep."""
        import inspect
        kw = {"output_hidden_states": True}
        if "logits_to_keep" in inspect.signature(self.model.forward).parameters:
            kw["logits_to_keep"] = 1
        out = []
        for start in range(0, len(prompts), self.cfg.batch_size):
            batch = prompts[start:start + self.cfg.batch_size]
            enc = self._encode(batch)
            hs = self.model(**enc, **kw).hidden_states[:-1]  # inputs to blocks 0..L-1
            width = enc["input_ids"].shape[1]
            lengths = enc["attention_mask"].sum(1).tolist()
            for b, pos in enumerate(positions[start:start + len(batch)]):
                pad = width - int(lengths[b])
                row = {}
                for name, idx in pos.items():
                    if not idx or max(idx) >= lengths[b] or min(idx) < -lengths[b]:
                        raise IndexError(f"positions {name} out of range for prompt {start + b}")
                    ix = [i % int(lengths[b]) + pad for i in idx]
                    # h may sit on any GPU under a device_map: index on its own device
                    row[name] = torch.stack([h[b, torch.tensor(ix, device=h.device)].float().mean(0).cpu()
                                             for h in hs]).numpy()
                out.append(row)
            del hs
        return out

    def close(self):
        del self.model
        torch.cuda.empty_cache()
        self._lock.release()
