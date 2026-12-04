"""Offline vLLM backend for running the ladder on GPU pods.

Written against vLLM 0.33.0 (PyPI; tag v0.33.0 = 3a4d82f569a9f57054ba81633e9b6c73b34b51fe):
vllm/sampling_params.py, vllm/v1/sample/sampler.py, vllm/entrypoints/llm.py, vllm/config/model.py.

Same protocol as HFBackend:
- The prompt is the locally rendered chat-template string (Backend.render / render_messages, both
  inherited unchanged). It is tokenized here with the HF tokenizer and add_special_tokens=False,
  exactly as HFBackend._encode does, and handed to vLLM as {"prompt_token_ids": ...}. vLLM therefore
  never re-tokenizes and never adds a second BOS (string prompts would be encoded with the
  tokenizer's default add_special_tokens=True, which doubles <|begin_of_text|> for Llama 3 because
  the template already contains it).
- next_token_scores returns log p(candidate | prompt) under a log-softmax over the full vocabulary,
  for every candidate (not only those in a top-k), so `exact` is always True.
- generate: temperature 0 is greedy; temperature > 0 is pure ancestral sampling (top_p=1, top_k
  off, min_p=0, no presence/frequency penalties), which is what HFBackend.generate asks for. HF
  generate also applies the model's generation_config.json on top of those kwargs, in greedy and
  sampled mode alike. repetition_penalty (Qwen2.5-Instruct ships 1.05-1.1) is mirrored here: vLLM's
  repetition_penalty has the same HF/CTRL semantics (divide positive / multiply negative logits of
  every token seen in prompt + output). Fields vLLM cannot express (no_repeat_ngram_size, ...) are
  logged with a warning at load (see `nonneutral_generation_config`). Output is decoded from token
  ids with the HF tokenizer (skip_special_tokens=True), as HFBackend does.
- Prompt lengths are checked against max_model_len before any engine call, so an over-long item
  raises a clear error naming its index instead of an opaque engine failure for the whole batch.

How exact candidate log-probs are obtained:
1. Primary: SamplingParams(max_tokens=1, temperature=0, logprob_token_ids=cand_ids). The V1
   sampler (Sampler.forward -> gather_specific_token_logprobs) gathers the requested ids from
   compute_logprobs(logits) = logits.log_softmax(-1, dtype=float32), computed from the raw logits
   before any logits processor, temperature or penalty when logprobs_mode="raw_logprobs" (the
   default, pinned here explicitly). That is the same quantity as HFBackend:
   torch.log_softmax(logits.float(), -1)[cand_ids]. One pass, one generate call. At most 128 ids
   (MAX_LOGPROB_TOKEN_IDS); MCQ letters are far below that.
2. Fallback, for vLLM builds without `logprob_token_ids`, if the engine rejects the primary request
   (e.g. a max_logprobs cap validated only at add_request: the primary call is retried once on this
   path and `scoring_path` / `fallback_reason` record it), or if some id is missing from the
   returned dict: SamplingParams(max_tokens=1, logprobs=TOP_K) gives exact raw log-probs for the
   top-k; each candidate outside it is scored exactly by a second, batched call on
   prompt_ids + [cand_id] with prompt_logprobs, reading the log-prob of the last prompt token.
Rejected alternatives: allowed_token_ids restricts the sampler and, in "processed" logprob modes,
would renormalize over the allowed set (not the full-vocab log-softmax; it would also make
letter_mass meaningless); logprobs=-1 returns the full vocabulary per request (~150k Python
objects per prompt), which is exact but needlessly slow.

No GPU FileLock (unlike HFBackend): vLLM only runs on Linux pods, where one process owns the GPUs.
"""
from __future__ import annotations

import gc
import logging
import math

from ..config import ModelConfig
from .base import Backend, NextTokenScores

log = logging.getLogger(__name__)

TOP_K = 20  # top-k for the fallback path; must not exceed LLM(max_logprobs=...)
SEED_STRIDE = 1_000_003
# generation_config fields HF generate would still apply on top of HFBackend's explicit kwargs.
NEUTRAL_GENERATION = {"repetition_penalty": 1.0, "no_repeat_ngram_size": 0, "min_p": None,
                      "encoder_repetition_penalty": 1.0, "length_penalty": 1.0, "typical_p": 1.0,
                      "epsilon_cutoff": 0.0, "eta_cutoff": 0.0, "bad_words_ids": None,
                      "suppress_tokens": None, "begin_suppress_tokens": None}
# ... of which these are passed on to vLLM SamplingParams with identical semantics.
MIRRORED_GENERATION = {"repetition_penalty"}


def _import_vllm():
    try:
        import vllm
    except ImportError as e:  # pragma: no cover - exercised only where vllm is absent
        raise ImportError(
            "backend 'vllm' needs the vllm package (Linux + CUDA). Install it on the pod with "
            "scripts/runpod_setup.sh; use backend 'hf' locally."
        ) from e
    return vllm


def request_seed(seed: int, i: int) -> int:
    """Per-request seed. HFBackend seeds one RNG per generate() call, so prompt i's sample depends
    on (seed, i) and duplicate prompts in one call get different samples. vLLM seeds per request,
    so a single shared seed would make duplicates identical; derive one per position instead.
    (Same seed -> same samples within a backend; HF and vLLM samples are not bitwise comparable.)"""
    return (seed * SEED_STRIDE + i) % (2**31 - 1)


def _lp(entry) -> float:
    """vLLM Logprob object (or a bare float) -> float."""
    return float(getattr(entry, "logprob", entry))


def nonneutral_generation_config(gen_cfg) -> dict:
    """Fields of an HF GenerationConfig that HF generate applies but VLLMBackend does not."""
    out = {}
    for k, neutral in NEUTRAL_GENERATION.items():
        v = getattr(gen_cfg, k, neutral)
        if v is not None and v != neutral and v != []:
            out[k] = v
    return out


class VLLMBackend(Backend):
    def __init__(self, cfg: ModelConfig, llm=None):
        super().__init__(cfg)
        if cfg.revision:  # Backend.__init__ loads the tokenizer at the default revision
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision,
                                                           **(cfg.tokenizer_kwargs or {}))
        self._vllm = _import_vllm()
        self.llm = llm if llm is not None else self._vllm.LLM(**self.llm_kwargs(cfg))
        self._token_ids_supported = self._supports_logprob_token_ids()
        self.scoring_path = "logprob_token_ids" if self._token_ids_supported else "topk+prompt_logprobs"
        self.fallback_reason = None if self._token_ids_supported else "no logprob_token_ids field"
        gen_cfg = self._generation_config()
        self.stop_token_ids = self._eos_ids(gen_cfg)
        self.generation_config_diff = nonneutral_generation_config(gen_cfg) if gen_cfg else {}
        self.repetition_penalty = float(self.generation_config_diff.get("repetition_penalty", 1.0))
        unmirrored = {k: v for k, v in self.generation_config_diff.items()
                      if k not in MIRRORED_GENERATION}
        if unmirrored:
            log.warning("%s generation_config sets %s; HFBackend.generate applies these, "
                        "VLLMBackend cannot. Free-text outputs may differ by backend.",
                        cfg.hf_id, unmirrored)
        self.max_model_len = self._engine_max_model_len()
        self.calls = 0  # number of llm.generate calls (tests check batching)

    # ---------- construction ----------

    @staticmethod
    def llm_kwargs(cfg: ModelConfig) -> dict:
        kw = dict(
            model=cfg.hf_id,
            tokenizer=cfg.hf_id,
            dtype=cfg.dtype,
            tensor_parallel_size=cfg.tensor_parallel_size,
            seed=0,
            max_logprobs=TOP_K,
            logprobs_mode="raw_logprobs",  # vLLM's default; pinned because scoring depends on it
        )
        if cfg.revision:
            kw.update(revision=cfg.revision, tokenizer_revision=cfg.revision)
        for k in ("max_model_len", "gpu_memory_utilization", "quantization"):
            v = getattr(cfg, k)
            if v is not None:
                kw[k] = v
        kw.update(cfg.vllm_kwargs)
        return kw

    def _supports_logprob_token_ids(self) -> bool:
        # SamplingParams is a msgspec.Struct: an unknown field raises TypeError. Range checks run
        # later (SamplingParams.verify, engine side), but catch ValueError too in case that moves.
        try:
            self._vllm.SamplingParams(max_tokens=1, logprob_token_ids=[0])
            return True
        except (TypeError, ValueError):
            return False

    def _engine_max_model_len(self) -> int | None:
        """The engine's effective max_model_len (vLLM resolves None to the model maximum)."""
        for path in ("llm_engine.model_config.max_model_len",
                     "llm_engine.vllm_config.model_config.max_model_len"):
            obj = self.llm
            try:
                for attr in path.split("."):
                    obj = getattr(obj, attr)
                if isinstance(obj, int) and obj > 0:
                    return obj
            except AttributeError:
                continue
        return self.cfg.max_model_len

    def _check_lengths(self, prompts, ids, extra: int, what: str):
        """Raise a clear error before the engine sees a prompt that cannot fit."""
        if not self.max_model_len:
            return
        for i, (p, x) in enumerate(zip(prompts, ids)):
            if len(x) + extra > self.max_model_len:
                raise ValueError(
                    f"{self.cfg.name}: {what} prompt #{i} has {len(x)} tokens (+{extra} needed) > "
                    f"max_model_len={self.max_model_len}. Raise max_model_len (MAX_MODEL_LEN on the "
                    f"pod) or shorten the item. Prompt tail: {p[-200:]!r}")

    def _generation_config(self):
        try:
            from transformers import GenerationConfig
            return GenerationConfig.from_pretrained(self.cfg.hf_id, revision=self.cfg.revision)
        except Exception:
            return None

    def _eos_ids(self, gen_cfg) -> list[int]:
        """Stop ids = HF generation_config.eos_token_id (what HF generate stops on) + tokenizer eos.
        vLLM adds these itself in most versions; passing them makes it version-independent."""
        ids = set()
        e = getattr(gen_cfg, "eos_token_id", None)
        ids.update(e if isinstance(e, (list, tuple)) else [e] if e is not None else [])
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            ids.add(self.tokenizer.eos_token_id)
        return sorted(ids)

    # ---------- helpers ----------

    def encode(self, prompts: list[str]) -> list[list[int]]:
        # Same as HFBackend._encode: the rendered template already carries BOS/special tokens.
        return [list(x) for x in self.tokenizer(prompts, add_special_tokens=False)["input_ids"]]

    def _generate(self, token_lists, params):
        self.calls += 1
        return self.llm.generate([{"prompt_token_ids": ids} for ids in token_lists], params,
                                 use_tqdm=False)

    # ---------- Backend interface ----------

    def next_token_scores(self, prompts, candidates):
        cand_ids = self.candidate_token_ids(candidates)
        ids = self.encode(prompts)
        self._check_lengths(prompts, ids, 2, "scoring")  # +1 scored token, +1 for the fallback pass
        SP = self._vllm.SamplingParams
        topk_sp = lambda: SP(max_tokens=1, temperature=0.0, logprobs=TOP_K, detokenize=False)  # noqa: E731
        if self._token_ids_supported:
            sp = SP(max_tokens=1, temperature=0.0, logprob_token_ids=list(cand_ids), detokenize=False)
            try:
                outs = self._generate(ids, sp)
            except Exception as e:  # engine-side rejection: switch to the exact fallback, once
                log.warning("%s: logprob_token_ids request failed (%r); switching to the exact "
                            "top-k + prompt_logprobs path for the rest of this run",
                            self.cfg.name, e)
                self._token_ids_supported = False
                self.scoring_path = "topk+prompt_logprobs"
                self.fallback_reason = repr(e)[:500]
                outs = self._generate(ids, topk_sp())
        else:
            outs = self._generate(ids, topk_sp())

        lps: list[dict[int, float]] = []
        missing: list[tuple[int, int]] = []  # (prompt index, candidate id)
        for i, o in enumerate(outs):
            pos = o.outputs[0].logprobs[0]  # dict[token_id, Logprob] for the first generated position
            row = {}
            for cid in cand_ids:
                if cid in pos:
                    row[cid] = _lp(pos[cid])
                else:
                    missing.append((i, cid))
            lps.append(row)

        if missing:  # exact fallback: score prompt + candidate with prompt_logprobs
            sp2 = SP(max_tokens=1, temperature=0.0, prompt_logprobs=1, detokenize=False)
            outs2 = self._generate([ids[i] + [cid] for i, cid in missing], sp2)
            for (i, cid), o in zip(missing, outs2):
                lps[i][cid] = _lp(o.prompt_logprobs[-1][cid])

        out = []
        for row in lps:
            lp = {c: row[cid] for c, cid in zip(candidates, cand_ids)}
            out.append(NextTokenScores(lp, sum(math.exp(v) for v in lp.values()), True))
        return out

    def sampling_params(self, n: int, max_new_tokens: int, temperature: float, seed: int,
                        top_p: float | None = None, top_k: int | None = None, index_offset: int = 0) -> list:
        SP = self._vllm.SamplingParams
        # top_k=0 disables top-k in vLLM >= 0.33 (-1 is still accepted but deprecated), as top_k=0
        # does in HF generate. repetition_penalty mirrors the model's generation_config (HF generate
        # applies it in greedy and sampled mode alike).
        common = dict(max_tokens=max_new_tokens, top_p=1.0, top_k=0, min_p=0.0,
                      repetition_penalty=self.repetition_penalty,
                      presence_penalty=0.0, frequency_penalty=0.0,
                      stop_token_ids=self.stop_token_ids, skip_special_tokens=True)
        if temperature > 0:
            common.update(top_p=1.0 if top_p is None else top_p, top_k=0 if top_k is None else top_k)
            return [SP(temperature=temperature, seed=request_seed(seed, index_offset + i), **common)
                    for i in range(n)]
        return [SP(temperature=0.0, **common) for _ in range(n)]

    def generate(self, prompts, max_new_tokens=128, temperature=0.0, seed=0, top_p=None, top_k=None,
                 index_offset: int = 0):
        """index_offset: position of prompts[0] in a larger call that was split (the Modal smoke gate
        runs the first prompts of a call separately); per-request seeds stay those of the whole call."""
        ids = self.encode(prompts)
        self._check_lengths(prompts, ids, 1, "generation")
        outs = self._generate(ids, self.sampling_params(len(prompts), max_new_tokens, temperature, seed,
                                                       top_p, top_k, index_offset))
        return [self.tokenizer.decode(list(o.outputs[0].token_ids), skip_special_tokens=True)
                for o in outs]

    def close(self):
        llm = getattr(self, "llm", None)
        self.llm = None
        if llm is not None:
            for path in ("llm_engine.engine_core.shutdown", "llm_engine.shutdown"):
                obj = llm
                try:
                    for attr in path.split("."):
                        obj = getattr(obj, attr)
                    obj()
                    break
                except Exception:
                    continue
            del llm
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
