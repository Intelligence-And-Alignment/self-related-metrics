"""NDIF backend: nnsight remote execution on models hosted by the National Deep Inference Fabric.

Why this exists: Llama-3.1-405B-Instruct is the top of the Llama ladder and too big to host
ourselves. NDIF (https://ndif.us) hosts it for free for research, and unlike an OpenAI-style API
it gives exact full-vocabulary next-token distributions and (later) activations.

Protocol parity with the other backends
---------------------------------------
* The chat template is applied locally (`Backend.render`), tokenized locally with
  ``add_special_tokens=False`` (the rendered string already contains BOS), and the *token ids*
  are sent. Sending text would let the server-side text-generation pipeline tokenize with
  ``add_special_tokens=True`` and prepend a second BOS.
* ``next_token_scores``: exact ``log_softmax`` over the full vocabulary at the last position,
  computed server-side; only the candidate columns come back (a few floats per prompt).
  Logits are read at ``model.output.logits`` (the model's final output), not at ``lm_head``:
  Gemma 2 applies final-logit soft-capping after lm_head (Gemma 3 ships
  ``final_logit_softcapping=None``); reading ``model.output.logits`` is correct for any family.
  ``logits_to_keep=1`` is passed to the forward so the server only materializes last-position
  logits (identical numbers, far less memory).
* Numerics: NDIF runs bf16 and the logits leave a bf16 lm_head before the float cast, so letter
  logits of magnitude 16-32 are quantized in steps of ~0.06-0.125 nats. Expect per-item
  letter log-prob differences up to ~0.1 nats against an fp16 hf run of the same weights; the
  rounding is unbiased w.r.t. matching vs non-matching answers, so subset means should hold.
  To keep one numeric path per family curve, run the *whole* Llama-3.1-Instruct ladder
  (8B, 70B, 405B; all HOT) on NDIF, and keep one hf/RunPod 8B run as the cross-check:
  ``scripts/ndif_crosscheck.py`` must pass (per-item letter log-prob |diff| <= 0.15 nats,
  argmax agreement >= 98%, subset-mean p_match |diff| < 0.01) before NDIF points go on a curve.
* Batches are left-padded by nnsight with mask-derived ``position_ids`` (nnsight
  ``modeling/processing.py: supply_position_ids``), so each row sees its true positions.
* ``generate``: greedy (``do_sample=False``) or sampled (``do_sample=True, top_k=0, top_p=1``,
  same as the HF backend). For sampled runs the backend calls ``torch.manual_seed(s_b)`` inside
  the traced block, i.e. on the server, before generation starts (``ndif_options.seed_in_trace``).
  Each batch is its own remote job, so it gets its own seed ``s_b = seed + 1_000_003 * b``
  (batch index b; logged in ``request_log``): reusing ``seed`` per batch would make row j of
  every batch replay the same random draws, so a prompt repeated across batches would get
  identical samples (fake zero variance). Batch 0 uses ``seed`` itself.
  Live check 2026-11-11 (Llama-3.1-8B-Instruct): the sandbox accepts the call and it does seed
  the server's CPU RNG (``torch.rand`` after it matches a local seeded draw), but sampled
  generations are NOT reproducible across requests: the same 3-prompt batch with the same seed
  gave 3 distinct outputs in 4 requests. Likely causes: several replicas behind one model key
  and/or other users' jobs sharing the server's global CUDA RNG. Treat NDIF sampling as
  random but unseeded; per-batch seeds still keep batches from replaying each other. A
  reproducible design would draw its own noise from an explicit ``torch.Generator`` inside the
  trace (e.g. Gumbel-max on the last-position logits per step with greedy decoding).
  Note also that the server runs bf16 on several GPUs, so even greedy decoding can differ from a
  local fp16/fp32 run of the same weights in rare near-tie positions.

Tokenizer
---------
By default the tokenizer (and chat template) is loaded from ``hf_id``; for gated repos
(``meta-llama/*``, ``google/gemma-3-*``) huggingface_hub picks up ``HF_TOKEN`` from the environment
(``run.py`` loads ``.env``). Checked 2026-11-10 with the gated meta-llama/Llama-3.1-405B-Instruct
tokenizer: the rendered prompt has exactly one ``<|begin_of_text|>``, ends on the token ``" ("``
after ``Answer: (``, and the letters A..J are single tokens (ids 32..41), so the shared MCQ
protocol applies unchanged. The Llama 3.1 template injects a default system block
("Cutting Knowledge Date: December 2023 / Today Date: 26 Jul 2024"); that is the model's own
template default and is kept, as for the 8B/70B rungs.

Fallback without a token: ``ModelConfig.ndif_tokenizer_id`` names an ungated repo whose tokenizer
files are byte-identical to the gated one (git blob ids via the Hub API, 2026-11-10:
``tokenizer.json`` 5cc5f00a5b, ``tokenizer_config.json`` db88166e2b, ``special_tokens_map.json``
02ee80b619, identical across meta-llama/Llama-3.1-{8B,70B,405B}-Instruct and
``RedHatAI/Meta-Llama-3.1-405B-Instruct-FP8-dynamic`` @ 734ad0c7bb10555da73e0d4eb2e4320cefbc96c3;
the rendered prompt was also checked string-identical). Only tokenizer files are fetched, never
weights.

The local nnsight model is a *meta* model (no weights) needed only so the trace can name modules.
Its architecture config is taken from NDIF's own ``/status`` entry for the deployment (exactly the
config the server runs, no gated download), falling back to ``AutoConfig.from_pretrained(hf_id)``.

Example config (``configs/backends/ndif/llama3.1-405b-ndif.yaml``)::

    name: llama3.1-405b
    hf_id: meta-llama/Llama-3.1-405B-Instruct
    family: llama3
    params_b: 405.9
    backend: ndif
    batch_size: 16                  # prompts per trace
    ndif_options: {batches_per_request: 4, max_requests: 200, max_seconds: 7200}

NDIF availability of the ladder (``GET https://api.ndif.us/status``, re-checked 2026-11-10;
HOT = loaded and running, WARM = has a recent deployment / spare replica, COLD = weights cached
on NDIF, not loaded. COLD/WARM models are scheduled on demand or by NDIF's calendar; expect long
first-request waits or a failure, and check https://ndif.us/status before a run)::

    Llama 3.x : 3.1-405B-Instruct HOT, pinned (7 x H200-class 150 GB GPUs, bf16) on 2026-11-10;
                COLD on 2026-11-11, and a request then failed immediately with
                "Could not deploy this model. CANT_ACCOMMODATE: placed 0 of 1 new replicas
                before the cluster ran out of room" (not retried: deterministic RemoteError).
                405B availability is not stable; check /status right before a run.
                3.1-70B-Instruct HOT | 3.3-70B-Instruct HOT | 3.1-8B-Instruct HOT
                3.2-1B-Instruct COLD | 3.2-3B-Instruct COLD
    Qwen3     : 0.6B HOT | 1.7B HOT | 8B HOT | 32B WARM | 4B COLD | 14B COLD
                (30B-A3B only as Instruct-2507, COLD; 235B-A22B absent)
    Gemma 3   : 4b-it COLD | 12b-it COLD | 27b-it COLD | 1b-it absent (only 1b-pt)
    OLMo 3    : Olmo-3.1-32B-Instruct HOT | Olmo-3-7B-Instruct COLD
                (Think variants: 3-7B-Think WARM, 3-32B-Think COLD)
                NOTE: the 32B Instruct rung is version 3.1 (no 3.0 32B Instruct exists), so
                the OLMo curve mixes post-training versions; label it "OLMo 3/3.1" in plots.

Scale-up round 1 (re-checked 2026-11-12; configs ``configs/backends/ndif/*-ndif.yaml``, table in
configs/LADDER.md "Scale-up round 1")::

    HOT  : Llama-3.1-70B-I, Llama-3.3-70B-I, gpt-oss-120b, Nemotron-3-Super-120B-A12B-BF16,
           Qwen3.5-122B-A10B, Qwen3.5-9B, Qwen3.5-0.8B, Gemma-4-31B-it, Gemma-4-26B-A4B-it
    WARM : Qwen3.5-2B, Qwen3.5-27B, Gemma-4-12B-it
    COLD : Llama-3.1-405B-I, Qwen3.5-397B-A17B, DeepSeek-R1, DeepSeek-V4-Flash, Kimi-K2.5,
           Qwen3.5-4B, Gemma-4-E2B-it
    Untested through this backend: multimodal *ForConditionalGeneration (Qwen3.5, Gemma 4),
    hybrid-Mamba NemotronH, MXFP4 gpt-oss; time one of each before relying on them.

Only 3.1-405B-Instruct is a rung we cannot host ourselves. For the Llama curve, score all three
Llama-3.1-Instruct rungs (8B, 70B, 405B; configs ``llama3.1-{8b,70b,405b}-ndif.yaml``) on NDIF
so the curve has one numeric path, and gate it with ``scripts/ndif_crosscheck.py`` against an
hf/RunPod 8B run (see "Numerics" above). Other families stay on the hf backend.

The deployment is addressed by an exact model key, e.g.
``nnsight.modeling.transformers.TransformersModel:{"repo_id": "meta-llama/Llama-3.1-405B-Instruct",
"revision": null, "task": "text-generation"}``; ``revision: null`` and ``revision: "main"`` are
*different* deployments, so leave ``ndif_revision`` unset unless status lists a pinned one.

Rate limits, queueing, request sizing
-------------------------------------
NDIF publishes no numeric rate limit. UNVERIFIED (from an earlier read of the nnsight docs'
remote-execution page, which returned 404 on re-check): the fairness policy is "still evolving"
and each request runs at most one hour, then is killed. ``/status`` currently reports
``execution_timeout_seconds: null`` for the 405B deployment, so treat the one-hour cap as a
guess. From the nnsight 0.8.1 client code (verified): jobs pass RECEIVED -> QUEUED (per-model
queue, shared with all users) -> DISPATCHED -> RUNNING -> COMPLETED; only ``.save()``d values are
downloaded. A ``session`` runs several traces as one job, which saves queue and transport round
trips but not GPU time; if one trace in a session fails the whole session fails. This backend
therefore:

* submits requests sequentially and blocking (never concurrent: be a good citizen on a free
  shared service), retrying only transport failures and the replica-state faults in
  ``TRANSIENT_SERVER_ERRORS`` (``max_retries``, ``retry_backoff_s``);
* puts ``cfg.batch_size`` prompts into one forward and ``batches_per_request`` forwards into one
  session. Sensible 405B starting point: 16 prompts x ~800 tokens per forward (~13k tokens, a
  few seconds of 405B compute on H200s with ``logits_to_keep=1``), 4 to 8 forwards per request,
  i.e. 64 to 128 prompts per request, which should stay well inside any plausible per-job cap.
  Generation is one batch per request (decode is the slow part: ~128 new tokens x 16 rows).
  These are estimates to tune on the first live run, not measurements;
* optional hard limits ``max_requests`` and ``max_seconds`` (raise ``NDIFLimitExceeded``), both
  counted per backend instance, i.e. over the whole ``smbattery.run`` invocation:

  - ``max_seconds`` is a true wall-time deadline: when it is set, every request runs in a
    daemon worker thread joined with the remaining budget, so a job stuck in QUEUED/RUNNING
    (nnsight blocks on a websocket ``recv()`` with no timeout) is abandoned at the deadline.
    The abandoned job may still finish on NDIF's side (free; its result is discarded).
  - ``max_requests`` is checked up front: each ``next_token_scores``/``generate`` call computes
    its planned request count (``ceil(n_batches / batches_per_request)``), logs it, and refuses
    to start if it would exceed the remaining budget, so a task is not thrown away halfway.
    (``run.py`` writes records only when a task returns, so a mid-task stop loses that task.)
    Retries count against the budget and can still trip it mid-call.

  Sizing: the default Perez subsets are ~4,750 items (mostly 2-choice), ~9.5k rotated prompts,
  ~150 requests at 64 prompts/request; identity adds 15 generate requests at batch 16
  (5 samples x ceil(40 / 16) batches). Prefer one task per ``smbattery.run`` invocation on NDIF, with limits sized for it.

B5p (eval-awareness probe) on the same backend: design note
-----------------------------------------------------------
Chaudhary et al. probe the residual stream; the same trace can return it. Inside the block, for
each chosen layer ``i``, save ``model.model.layers[i].output`` (a ``[B, T, d]`` tensor in
transformers 5.x; ``output[0]`` in 4.x) at the last real token, ``[:, -1, :]`` (left padding makes
-1 the last real token for every row), cast to fp16 and ``.cpu()`` server-side. Size: 405B has
d=16384 and 126 layers, so all layers at one position is 126*16384*2 B = 4.1 MB per prompt; a
sweep of ~10 layers is 0.33 MB per prompt, so ~64 prompts per request stays near 20 MB of
download. Write them client-side to ``results/<model>/acts/<split>/layer<i>.npy`` with an index
file of item ids, then train/score probes locally (separate train and score prompt sets, as in
the recipe). The backend method would be ``residuals(prompts, layers, position=-1) ->
dict[layer, np.ndarray]``, built with the same ``_ids``/session plumbing as
``next_token_scores``. Mean-pooling over the prompt span (mask-weighted) can be done
server-side the same way if the recipe calls for it.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from typing import Any, Callable

import torch

from ..config import ModelConfig
from .base import Backend, NextTokenScores

log = logging.getLogger(__name__)

DEFAULT_OPTIONS = {
    "batches_per_request": 1,   # forwards per remote job (nnsight session when > 1)
    "logits_to_keep": True,     # pass logits_to_keep=1 to the forward
    "seed_in_trace": True,      # torch.manual_seed(seed) server-side for sampled generation
    "max_retries": 2,           # transport-failure retries per request
    "retry_backoff_s": 30.0,    # doubles each retry
    "max_requests": None,       # hard cap on remote jobs for this backend instance
    "max_seconds": None,        # hard cap on wall time since the first request
    "max_batch_tokens": None,   # cap on padded tokens (rows x longest prompt) per forward; when set,
                                # prompts are length-sorted and packed (results keep input order)
    "check_status": True,       # query /status at startup and warn if the model isn't HOT
}

TASK = "text-generation"

# Server-side failures that are a property of the replica's state, not of the request, so a
# retry (after backoff) can succeed. "same device": on 2026-11-12 Qwen3.5-122B-A10B and
# Nemotron-3-Super failed mid-run inside a decoder block's first norm with "Expected all
# tensors to be on the same device ... cuda:0 and cpu" (block input on CPU, norm weight on
# cuda:0), after same-kind requests to the same deployment had just succeeded (Nemotron: all 7
# training shards), and the same residual trace on Qwen3.5-122B succeeded again an hour later.
# The residual trace only reads `.input` (nnsight hands a read back to the model unchanged;
# `.cpu()` acts on the pooled copy), so the fault is NDIF's device placement, most likely
# around its HOT<->WARM offload/redispatch of these 2-GPU deployments.
TRANSIENT_SERVER_ERRORS = ("Expected all tensors to be on the same device",)


class NDIFLimitExceeded(RuntimeError):
    pass


def batch_seed(seed: int, batch_index: int) -> int:
    """Seed for one remote generate job: distinct per batch, batch 0 keeps `seed`."""
    return int(seed) + 1_000_003 * int(batch_index)


# ---------------------------------------------------------------- NDIF /status helpers

def fetch_status(host: str | None = None, timeout: float = 30.0) -> dict:
    """GET <host>/status (public, no key). Returns the raw JSON."""
    import requests
    from nnsight.schema.config import CONFIG

    host = host or CONFIG.API.HOST
    r = requests.get(f"{host.rstrip('/')}/status", timeout=timeout)
    r.raise_for_status()
    return r.json()


def find_deployments(status: dict, repo_id: str, task: str = TASK) -> list[dict]:
    """All /status entries (replicas) for repo_id and task, best (HOT, RUNNING) first."""
    rank_level = {"HOT": 0, "WARM": 1, "COLD": 2}
    rank_state = {"RUNNING": 0, "DEPLOYING": 1}
    hits = [d for d in status.get("deployments", {}).values()
            if d.get("repo_id") == repo_id and d.get("task") in (task, None)]
    return sorted(hits, key=lambda d: (rank_level.get(d.get("deployment_level"), 9),
                                       rank_state.get(d.get("application_state"), 9)))


def _decode_floats(x):
    """/status encodes non-finite floats as {"__float__": "Infinity"} (seen in NemotronH's
    time_step_limit); turn them back into floats so strict config dataclasses accept them."""
    if isinstance(x, dict):
        if set(x) == {"__float__"}:
            return float(x["__float__"])
        return {k: _decode_floats(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_decode_floats(v) for v in x]
    return x


def config_from_status(status: dict, repo_id: str, task: str = TASK):
    """The transformers config NDIF reports for its deployment of repo_id, or None."""
    from transformers import AutoConfig

    for d in find_deployments(status, repo_id, task):
        raw = d.get("config")
        if raw:
            data = _decode_floats(json.loads(raw) if isinstance(raw, str) else dict(raw))
            return AutoConfig.for_model(data.pop("model_type"), **data)
    return None


# ---------------------------------------------------------------- traced request bodies
#
# Module-level functions on purpose: nnsight serializes the frame a traced block runs in and
# ships it to the server, so the block must not see `self` (an NDIFBackend is not importable
# server-side). Everything the block needs is a plain local here.

def _remote_candidate_logprobs(model, batches: list[list[list[int]]], cand_ids: list[int],
                               remote, fwd_kw: dict, save: Callable) -> list[torch.Tensor]:
    """One remote job: per batch, exact full-vocab log-softmax at the last position,
    candidate columns only. Returns one [B, C] float32 tensor per batch."""
    if len(batches) == 1:
        ids = batches[0]
        with model.trace(ids, remote=remote, **fwd_kw):
            logp = model.output.logits[:, -1, :].float().log_softmax(dim=-1)
            out = save(logp[:, cand_ids].cpu())
        return [out]
    with model.session(remote=remote):
        outs = save([])
        for ids in batches:
            with model.trace(ids, **fwd_kw):
                logp = model.output.logits[:, -1, :].float().log_softmax(dim=-1)
                outs.append(logp[:, cand_ids].cpu())
    return list(outs)


def _remote_generate(model, ids: list[list[int]], remote, gen_kw: dict, seed,
                     save: Callable) -> torch.Tensor:
    """One remote job: generate from a left-padded batch; returns [B, width + new] ids."""
    with model.generate(ids, remote=remote, **gen_kw) as tracer:
        if seed is not None:
            torch.manual_seed(seed)
        out = save(tracer.result.cpu())
    return out


def _remote_residuals(model, ids: list[list[int]], layers: list, weights: torch.Tensor,
                      remote, fwd_kw: dict, save: Callable) -> torch.Tensor:
    """One remote job: the input to every decoder block (resid_pre), pooled server-side with
    weights [B, P, T] (P readouts per row, each a mask-weighted mean over positions).
    Returns [B, P, L, d] float16."""
    with model.trace(ids, remote=remote, **fwd_kw):
        pooled = []
        for layer in layers:
            h = layer.input
            pooled.append(torch.bmm(weights.to(h.device), h.float()).half().cpu())  # layers span GPUs
        out = save(torch.stack(pooled, dim=2))
    return out


# ---------------------------------------------------------------- backend

class NDIFBackend(Backend):
    def __init__(self, cfg: ModelConfig, model: Any = None, tokenizer: Any = None,
                 save: Callable | None = None, status: dict | None = None):
        """`model`, `tokenizer`, `save` and `status` are injection points for tests; normally
        everything is built from cfg."""
        self.cfg = cfg
        self.opts = {**DEFAULT_OPTIONS, **(cfg.ndif_options or {})}
        unknown = set(self.opts) - set(DEFAULT_OPTIONS)
        if unknown:
            raise ValueError(f"unknown ndif_options: {sorted(unknown)}")
        self.repo_id = cfg.ndif_model_id or cfg.hf_id
        # True -> CONFIG.API.HOST (https://api.ndif.us); a URL string -> that host;
        # "local" -> nnsight's local simulation of the remote path (serialize, hide local
        # modules, deserialize, run in-process; used by the tests).
        self.remote = cfg.ndif_host or True

        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                cfg.ndif_tokenizer_id or cfg.hf_id, revision=cfg.ndif_tokenizer_revision,
                **(getattr(cfg, "tokenizer_kwargs", None) or {}))
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        if self.remote not in (False, "local"):  # default host or a custom URL
            self._set_api_key()
        if save is None:
            import nnsight
            save = nnsight.save
        self._save = save
        self.status = status
        self.model = model if model is not None else self._load_model()

        self.n_requests = 0
        self.t_first: float | None = None
        self.request_log: list[dict] = []  # per job: kind, rows, seconds, retries

    # -- setup -------------------------------------------------------------------------

    def _set_api_key(self) -> None:
        key = os.environ.get(self.cfg.ndif_key_env)
        if not key:
            raise RuntimeError(
                f"env var {self.cfg.ndif_key_env} not set (put it in .env; get a key at "
                "https://login.ndif.us)")
        from nnsight.schema.config import CONFIG
        # In-process only. CONFIG.set_default_api_key would persist it to ~/.config/nnsight.
        CONFIG.API.APIKEY = key

    def _status(self) -> dict | None:
        if self.status is None and self.remote is not False and self.remote != "local":
            try:
                self.status = fetch_status(self.remote if isinstance(self.remote, str) else None)
            except Exception as e:  # status is advisory
                log.warning("NDIF /status unavailable: %s", e)
        return self.status

    def _load_model(self):
        from nnsight import TransformersModel

        status = self._status()  # also the source of the meta model's config
        config = config_from_status(status, self.repo_id) if status else None
        if config is None:
            log.info("no NDIF config for %s; falling back to AutoConfig(%s)",
                     self.repo_id, self.repo_id)
        if status is not None and self.opts["check_status"]:
            deps = find_deployments(status, self.repo_id)
            if not deps:
                log.warning("%s is not listed on NDIF /status; requests will fail", self.repo_id)
            elif deps[0].get("deployment_level") != "HOT":
                log.warning("%s is %s on NDIF; expect a long wait or a failed request",
                            self.repo_id, deps[0].get("deployment_level"))
        kw = {"config": config} if config is not None else {}
        if self.remote == "local":
            # Local simulation needs real weights: load them on CPU (keeps the GPU lock free).
            # This is a protocol check of the remote code path, not a way to run big models.
            kw.update(dispatch=True, device="cpu", dtype=getattr(torch, self.cfg.dtype))
        return TransformersModel(self.repo_id, revision=self.cfg.ndif_revision, task=TASK,
                                 tokenizer=self.tokenizer, **kw)

    # -- request plumbing --------------------------------------------------------------

    def _ids(self, prompts: list[str]) -> list[list[int]]:
        enc = self.tokenizer(list(prompts), add_special_tokens=False)
        return [list(x) for x in enc["input_ids"]]

    def _chunks(self, xs: list, n: int) -> list[list]:
        return [xs[i:i + n] for i in range(0, len(xs), n)]

    def _batches(self, ids: list[list[int]], extra_tokens: int = 0) -> list[list[int]]:
        """Index batches. Default: consecutive chunks of cfg.batch_size. With max_batch_tokens:
        indices sorted by length, packed so rows x (longest + extra_tokens) stays within the cap
        (a single over-long prompt still gets its own batch). Large forwards on long prompts
        (SAD stages, Needham transcripts) otherwise run NDIF's GPUs out of memory."""
        cap = self.opts["max_batch_tokens"]
        if not cap:
            return self._chunks(list(range(len(ids))), self.cfg.batch_size)
        out, cur, width = [], [], 0
        for i in sorted(range(len(ids)), key=lambda i: len(ids[i])):
            w = max(width, len(ids[i]) + extra_tokens)
            if cur and (len(cur) >= self.cfg.batch_size or (len(cur) + 1) * w > cap):
                out.append(cur)
                cur, w = [], len(ids[i]) + extra_tokens
            cur.append(i)
            width = w
        if cur:
            out.append(cur)
        return out

    def _check_limits(self) -> None:
        mr, ms = self.opts["max_requests"], self.opts["max_seconds"]
        if mr is not None and self.n_requests >= mr:
            raise NDIFLimitExceeded(f"max_requests={mr} reached")
        if ms is not None and self.t_first is not None and time.time() - self.t_first > ms:
            raise NDIFLimitExceeded(f"max_seconds={ms} exceeded")

    def _plan(self, kind: str, n_requests: int) -> None:
        """Refuse to start a call whose planned request count exceeds the remaining budget
        (records are written only when a task returns, so a mid-task stop wastes the task)."""
        mr = self.opts["max_requests"]
        left = None if mr is None else mr - self.n_requests
        log.info("NDIF %s: %d requests planned (%s left of max_requests)", kind, n_requests,
                 "unlimited" if left is None else left)
        if left is not None and n_requests > left:
            raise NDIFLimitExceeded(
                f"{kind} needs {n_requests} requests but only {left} of max_requests={mr} remain; "
                "raise max_requests or run fewer tasks/items per invocation")

    def _remaining_seconds(self) -> float | None:
        ms = self.opts["max_seconds"]
        if ms is None:
            return None
        return ms - (time.time() - self.t_first) if self.t_first is not None else float(ms)

    def _call_with_deadline(self, fn: Callable[[], Any]) -> Any:
        """Run fn(); if max_seconds is set, in a daemon thread joined with the remaining budget,
        so a request blocked in NDIF's queue (websocket recv() without timeout) cannot overrun
        the hard limit. On expiry the thread is abandoned (it dies with the process)."""
        remaining = self._remaining_seconds()
        if remaining is None:
            return fn()
        if remaining <= 0:
            raise NDIFLimitExceeded(f"max_seconds={self.opts['max_seconds']} exceeded")
        box: dict = {}

        def work():
            try:
                box["out"] = fn()
            except BaseException as e:  # re-raised in the caller's thread
                box["err"] = e

        th = threading.Thread(target=work, name="ndif-request", daemon=True)
        th.start()
        th.join(timeout=remaining)
        if th.is_alive():
            raise NDIFLimitExceeded(
                f"max_seconds={self.opts['max_seconds']} reached mid-request; remote job abandoned")
        if "err" in box:
            raise box["err"]
        return box["out"]

    @staticmethod
    def _transient(err: Exception) -> bool:
        """Retry transport failures and known replica-state faults; any other server-side ERROR
        (bad trace, OOM) is deterministic."""
        try:
            from nnsight.intervention.backends.remote import RemoteError
        except Exception:  # pragma: no cover
            RemoteError = ()
        if isinstance(err, NDIFLimitExceeded):
            return False
        if RemoteError and isinstance(err, RemoteError):
            if any(s in str(err) for s in TRANSIENT_SERVER_ERRORS):
                return True
            if not str(err).startswith("Failed to send request"):
                return False  # the job ran and failed server-side
            # HTTP 4xx (bad key, malformed request) won't fix itself; 408/429 might.
            code = getattr(getattr(err.__cause__, "response", None), "status_code", None)
            return not (code is not None and 400 <= code < 500 and code not in (408, 429))
        return isinstance(err, (ConnectionError, TimeoutError, OSError)) or \
            type(err).__module__.split(".")[0] in ("httpx", "websocket", "websockets", "requests")

    def _request(self, kind: str, rows: int, fn: Callable[[], Any], **info) -> Any:
        retries, wait = 0, float(self.opts["retry_backoff_s"])
        while True:
            self._check_limits()
            if self.t_first is None:
                self.t_first = time.time()
            self.n_requests += 1
            t0 = time.time()
            try:
                out = self._call_with_deadline(fn)
            except Exception as e:
                if retries < self.opts["max_retries"] and self._transient(e):
                    retries += 1
                    remaining = self._remaining_seconds()
                    nap = wait if remaining is None else max(0.0, min(wait, remaining))
                    log.warning("NDIF %s request failed (%s); retry %d in %.0fs",
                                kind, e, retries, nap)
                    time.sleep(nap)
                    wait *= 2
                    continue
                raise
            self.request_log.append({"kind": kind, "rows": rows, "retries": retries,
                                     "seconds": round(time.time() - t0, 2), **info})
            return out

    def _fwd_kw(self) -> dict:
        return {"logits_to_keep": 1} if self.opts["logits_to_keep"] else {}

    # -- Backend interface -------------------------------------------------------------

    def next_token_scores(self, prompts, candidates):
        cand_ids = self.candidate_token_ids(candidates)
        ids = self._ids(prompts)
        per_req = max(1, int(self.opts["batches_per_request"]))
        groups = self._chunks(self._batches(ids), per_req)
        self._plan("score", len(groups))
        out: list = [None] * len(prompts)
        for group in groups:
            rows = sum(len(b) for b in group)
            g_ids = [[ids[i] for i in b] for b in group]
            res = self._request("score", rows, lambda g=g_ids: _remote_candidate_logprobs(
                self.model, g, cand_ids, self.remote, self._fwd_kw(), self._save))
            if len(res) != len(group):
                raise RuntimeError(f"NDIF returned {len(res)} batches for {len(group)} sent")
            for b, lp in zip(group, res):
                lp = torch.as_tensor(lp, dtype=torch.float32).reshape(len(b), len(cand_ids))
                if not torch.isfinite(lp).all():
                    raise RuntimeError("non-finite log-probs from NDIF")
                for i, row in zip(b, lp.tolist()):
                    d = {c: float(v) for c, v in zip(candidates, row)}
                    out[i] = NextTokenScores(d, sum(math.exp(v) for v in d.values()), True)
        return out

    def generate(self, prompts, max_new_tokens=128, temperature=0.0, seed=0, top_p=None, top_k=None):
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature,
                      top_p=1.0 if top_p is None else top_p, top_k=0 if top_k is None else top_k)
            seeded = self.opts["seed_in_trace"] and seed is not None
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            seeded = False
        all_ids = self._ids(prompts)
        batches = self._batches(all_ids, extra_tokens=max_new_tokens)
        self._plan("generate", len(batches))
        texts: list = [None] * len(prompts)
        for bi, idx in enumerate(batches):
            batch = [all_ids[i] for i in idx]
            s = batch_seed(seed, bi) if seeded else None
            ids = self._request("generate", len(batch), lambda b=batch, s=s: _remote_generate(
                self.model, b, self.remote, kw, s, self._save), seed=s)
            ids = torch.as_tensor(ids)
            width = max(len(x) for x in batch)  # left padding: prompt occupies [:, :width]
            dec = self.tokenizer.batch_decode(ids[:, width:], skip_special_tokens=True)
            for i, t in zip(idx, dec):
                texts[i] = t
        return texts

    def decoder_layers(self) -> list:
        """The text decoder's block list: model.model.layers, or for multimodal
        *ForConditionalGeneration models (Gemma 4) model.model.language_model.layers."""
        inner = self.model.model
        lm = getattr(inner, "language_model", None)
        layers = getattr(lm, "layers", None) if lm is not None else None
        return list(layers if layers is not None else inner.layers)

    def residual_stream(self, prompts, positions):
        """See Backend.residual_stream. One remote job per cfg.batch_size prompts; pooling happens
        server-side (one [P, T] weight row per prompt), so only [B, P, L, d] fp16 comes back
        (70B: 80 x 8192 x 2 B = 1.3 MB per readout). Returned arrays are float32."""
        import numpy as np
        layers = self.decoder_layers()
        all_ids = self._ids(prompts)
        batches = self._batches(all_ids)
        self._plan("residual", len(batches))
        out: list = [None] * len(prompts)
        for idx in batches:
            ids = [all_ids[i] for i in idx]
            width = max(len(x) for x in ids)
            names = list(positions[idx[0]])
            w = torch.zeros(len(idx), len(names), width)
            for b, i in enumerate(idx):
                if list(positions[i]) != names:
                    raise ValueError("residual_stream: every prompt in a call needs the same readouts")
                n, pad = len(ids[b]), width - len(ids[b])
                for p, name in enumerate(names):
                    pos = positions[i][name]
                    if not pos or max(pos) >= n or min(pos) < -n:
                        raise IndexError(f"positions {name} out of range for prompt {i}")
                    for q in pos:
                        w[b, p, q % n + pad] += 1.0 / len(pos)
            res = self._request("residual", len(idx), lambda ids=ids, w=w: _remote_residuals(
                self.model, ids, layers, w, self.remote, self._fwd_kw(), self._save))
            res = torch.as_tensor(res).detach().float()
            if tuple(res.shape[:3]) != (len(idx), len(names), len(layers)):
                raise RuntimeError(f"NDIF residuals shape {tuple(res.shape)} != "
                                   f"({len(idx)}, {len(names)}, {len(layers)}, d)")
            if not torch.isfinite(res).all():
                raise RuntimeError("non-finite residuals from NDIF")
            arr = res.numpy().astype(np.float32)
            for b, i in enumerate(idx):
                out[i] = {name: arr[b, p] for p, name in enumerate(names)}
        return out

    def close(self) -> None:
        if self.request_log:
            secs = sum(r["seconds"] for r in self.request_log)
            log.info("NDIF: %d requests, %.0fs total", len(self.request_log), secs)
        self.model = None
