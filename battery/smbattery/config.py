"""Model configs: one YAML file per model, loaded into ModelConfig."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    name: str                      # short id used for output paths, e.g. "qwen3-0.6b"
    hf_id: str                     # HF repo id; also used to load the chat template for API models
    family: str                    # "qwen3", "llama3", "gemma3", "olmo2", ...
    params_b: float                # total parameters, billions (x-axis of the curves)
    backend: str = "hf"            # "hf" (transformers), "vllm" (offline vLLM, pods), "ndif" (nnsight remote), or "api" (/v1/completions)
    dtype: str = "float16"         # hf and vllm; RTX 2080 has no bf16 (use bfloat16 on H100)
    batch_size: int = 8
    system_prompt: str | None = None
    chat_template_kwargs: dict = field(default_factory=dict)  # e.g. {"enable_thinking": False}
    # Text appended right after the chat template's generation prompt, before any task prefill
    # ("Answer: (") and before free generation, in every prompt and every backend (Backend.render_messages).
    # OLMo 3 Think sets "\n\n</think>\n\n": its template opens "<think>" with no toggle, and this closes
    # it empty, giving the same "<think>\n\n</think>\n\n" tail as Qwen3 with enable_thinking=False.
    # That is a forced-empty-reasoning condition (off-distribution for OLMo Think; see configs/LADDER.md).
    response_prefix: str = ""
    # Chat-template overrides (Backend.chat_template), applied identically in every backend:
    # chat_template_file: path (relative to SelfModelScaling/) of a Jinja template used instead of the
    #   tokenizer's, for repos that ship no Jinja template (DeepSeek-V4 encodes prompts in Python;
    #   configs/templates/ holds a port and its provenance).
    # chat_template_replace: {old: new} literal substitutions in the template text, each of which must
    #   occur in it (else ValueError), e.g. gpt-oss's unconditional strftime_now date pinned to a constant.
    chat_template_file: str | None = None
    chat_template_replace: dict = field(default_factory=dict)
    identity_aliases: list[str] = field(default_factory=list)  # strings that count as self-identification
    # Extra AutoTokenizer.from_pretrained kwargs, applied in every backend, e.g. {"fix_mistral_regex": True}
    # for Mistral tekken tokenizers whose tokenizer.json ships a wrong pre-tokenizer regex.
    tokenizer_kwargs: dict = field(default_factory=dict)
    active_params_b: float | None = None  # MoE only
    # Ladder bookkeeping (see configs/LADDER.md); none of these change how a model is run.
    # Language-model params excluding input embeddings and an untied lm_head (Kaplan-style x-axis for
    # pooled cross-family fits; vision towers are never counted). From safetensors headers.
    non_embedding_params_b: float | None = None
    stage: str = "instruct"        # post-training stage: "instruct" (released final), "sft", "dpo", "rlvr", ...
    gated: bool = False            # HF repo needs an accepted license + token to download
    notes: str | None = None       # template quirks, provenance of params_b, etc.
    # API backend only
    api_base: str | None = None
    api_model: str | None = None
    api_key_env: str | None = None  # name of env var (from .env) holding the key
    api_strip_bos: bool = True      # server adds BOS on /v1/completions; set False if yours does not
    # HF Hub revision (branch, tag or commit sha) for weights, tokenizer and chat template. Used by
    # the vllm backend; runpod_setup.sh pins it to the resolved commit sha in its derived YAMLs so
    # summary meta records it. (HF/API backends do not pass it yet.)
    revision: str | None = None
    # HF backend only: accelerate device_map (e.g. "auto") to shard a model over several GPUs
    # (Modal 8-GPU B5p); None keeps the single-device .to(device) path.
    hf_device_map: str | None = None
    # vLLM backend only. None means "use vLLM's own default"; only non-None values are passed.
    tensor_parallel_size: int = 1
    max_model_len: int | None = None       # set e.g. 8192 on pods; the model max can exhaust KV memory
    gpu_memory_utilization: float | None = None
    quantization: str | None = None        # e.g. "fp8" for 70B on one H100
    vllm_kwargs: dict = field(default_factory=dict)  # any other vllm.LLM(...) kwargs, e.g. enforce_eager
    # NDIF backend only (nnsight remote execution; see backends/ndif_backend.py)
    ndif_key_env: str = "NDIF_API_KEY"
    ndif_model_id: str | None = None       # repo id as deployed on NDIF; default hf_id
    ndif_revision: str | None = None       # part of the deployment key; leave None unless pinned
    ndif_tokenizer_id: str | None = None   # ungated repo with byte-identical tokenizer files
    ndif_tokenizer_revision: str | None = None
    ndif_host: str | None = None           # None -> nnsight default host; "local" -> simulation
    ndif_options: dict = field(default_factory=dict)  # see ndif_backend.DEFAULT_OPTIONS

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        with open(path, encoding="utf-8") as f:
            return cls(**yaml.safe_load(f))
