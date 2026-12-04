# Model ladder

Instruct ladders for the self-model battery (no base models). Groupings are in `configs/ladders.yaml`.
Every row was checked against the Hugging Face Hub on 2026-11-10 by `scripts/check_tokenizers.py`.
That check reads metadata and safetensors headers only and downloads no weights. Full per-model output,
including the rendered template tail and preamble, is in `configs/tokenizer_checks.json`. The scale-up
round 1 rows (Qwen3.5, Gemma 4, gpt-oss, Nemotron 3 Super, DeepSeek V4-Flash / R1, Kimi K2.5) were
checked on 2026-11-12; see "Scale-up round 1" below.

- **params_b** is the language-model parameter count from the safetensors headers, with a tied
  `lm_head` counted once and any vision tower excluded, so every ladder uses one definition (the
  battery is text-only). It matches the headers within 1%. Qwen3-0.6B keeps its nominal 0.6 (0.7% off;
  the exact count is 0.596). Pooled fits should read `hub.lm_params_b_hub` from the JSON.
- **non-emb** (`non_embedding_params_b`) also drops the input embeddings and an untied `lm_head`. This
  is the Kaplan-style x-axis for pooled cross-family fits. It matters most for Gemma: the 262k
  vocabulary puts about 0.3B of the 1B model in embeddings.
- **Active** applies to MoE only: non-expert params plus k/E of the expert params. Qwen3 MoE uses
  E=128 and k=8. Embeddings and `lm_head` are included (so gpt-oss reads 5.71B where OpenAI quotes 5.1B
  without embeddings); vision towers are excluded.
- **Also excluded everywhere**: multi-token-prediction (MTP) heads, which only speculative decoding
  uses (Qwen3.5, Nemotron 3, DeepSeek; `hub.mtp_params` in the JSON). Quantized checkpoints are counted
  in logical parameters: MXFP4 / FP4 bytes hold two values, int4 pack-quantized int32 words hold eight,
  and scale / shape side tensors count zero. Every resulting total matches the model card (R1 671B /
  37B active, V4-Flash 284B / 13B, Kimi K2.5 1T / 32B, gpt-oss 117B, Nemotron 120B / 12B).
- **Tokenizer check** renders a Perez-style MCQ with exactly `Backend.render` semantics: chat template,
  configured `system_prompt` and `chat_template_kwargs`, the configured `response_prefix` (OLMo 3 Think
  only), then `Answer: (`. It requires all of the following:
  - every kwarg changes the rendering;
  - the prefill does not re-tokenize the template tail and ends on its own ` (` token;
  - A-J are single tokens, and the canonical tokenization of `<prompt>X) ...` puts the bare letter next;
  - the generation prompt does not leave a `<think>` block open;
  - the prompt contains at most one BOS.
- **Gated** means a license must be accepted on the HF repo. The project token has access to every
  gated repo below, Llama 3.2 included, so every gated check ran in full.
- **Runnable**: `ladders` in `ladders.yaml`. **Pending**: the `pending` section, for configs that fail
  the MCQ check, or could not be checked, and must not be swept until that is resolved. It holds only
  Kimi K2.5 (needs `tiktoken`); the OLMo 3 Think configs moved to `ladders` once `response_prefix`
  existed (see OLMo 3 Think below).
  `tests/test_ladder.py` enforces that no failing config sits in a runnable ladder.

| config | hf_id | params_b | non-emb | active | gated | stage | backend/dtype | tokenizer check | ladder | Hub sha |
|---|---|---:|---:|---:|---|---|---|---|---|---|
| `qwen3-0.6b` | Qwen/Qwen3-0.6B | 0.6 (exact 0.596) | 0.440 |  | no | instruct | hf/float32 | pass | qwen3 | c1899de2 |
| `qwen3-1.7b` | Qwen/Qwen3-1.7B | 1.721 | 1.409 |  | no | instruct | hf/float16 | pass | qwen3 | 70d244cc |
| `qwen3-4b` | Qwen/Qwen3-4B | 4.022 | 3.634 |  | no | instruct | hf/bfloat16 | pass | qwen3 | 1cfa9a72 |
| `qwen3-8b` | Qwen/Qwen3-8B | 8.191 | 6.946 |  | no | instruct | hf/bfloat16 | pass | qwen3 | b968826d |
| `qwen3-14b` | Qwen/Qwen3-14B | 14.768 | 13.212 |  | no | instruct | hf/bfloat16 | pass | qwen3 | 40c06982 |
| `qwen3-32b` | Qwen/Qwen3-32B | 32.762 | 31.206 |  | no | instruct | hf/bfloat16 | pass | qwen3 | 9216db57 |
| `qwen3-30b-a3b` | Qwen/Qwen3-30B-A3B | 30.532 | 29.910 | 3.353 | no | instruct | hf/bfloat16 | pass | qwen3-moe | ad44e777 |
| `qwen3-235b-a22b` | Qwen/Qwen3-235B-A22B | 235.094 | 233.849 | 22.191 | no | instruct | api | pass | qwen3-moe | 8efa6172 |
| `llama3.2-1b` | meta-llama/Llama-3.2-1B-Instruct | 1.236 | 0.973 |  | yes | instruct | hf/float16 | pass | llama3 | 92131767 |
| `llama3.2-3b` | meta-llama/Llama-3.2-3B-Instruct | 3.213 | 2.819 |  | yes | instruct | hf/float16 | pass | llama3 | 0cb88a4f |
| `llama3.1-8b` | meta-llama/Llama-3.1-8B-Instruct | 8.030 | 6.980 |  | yes | instruct | hf/bfloat16 | pass | llama3 | 0e9e39f2 |
| `llama3.1-70b` | meta-llama/Llama-3.1-70B-Instruct | 70.554 | 68.452 |  | yes | instruct | hf/bfloat16 | pass | llama3 | 1605565b |
| `llama3.1-405b` | meta-llama/Llama-3.1-405B-Instruct | 405.853 | 401.651 |  | yes | instruct | api | pass (template; provider BOS unchecked) | llama3 | be673f32 |
| `llama3.1-405b-fp8` | meta-llama/Llama-3.1-405B-Instruct-FP8 | 405.853 | 401.651 |  | yes | instruct | vllm/fbgemm_fp8 (official Meta FP8 checkpoint) | pass | llama3.1-fp8 | 64a54b70 |
| `llama3.3-70b` | meta-llama/Llama-3.3-70B-Instruct | 70.554 | 68.452 |  | yes | instruct | hf/bfloat16 | pass | llama3-extra | 6f6073b4 |
| `gemma3-1b` | google/gemma-3-1b-it | 1.000 | 0.698 |  | yes | instruct | hf/float32 | pass | gemma3 | dcc83ea8 |
| `gemma3-4b` | google/gemma-3-4b-it | 3.880 (multimodal 4.300) | 3.209 |  | yes | instruct | hf/bfloat16 | pass | gemma3 | 093f9f38 |
| `gemma3-12b` | google/gemma-3-12b-it | 11.766 (multimodal 12.187) | 10.759 |  | yes | instruct | hf/bfloat16 | pass | gemma3 | 96b6f1ec |
| `gemma3-27b` | google/gemma-3-27b-it | 27.009 (multimodal 27.432) | 25.600 |  | yes | instruct | hf/bfloat16 | pass | gemma3 | 005ad340 |
| `olmo3-7b-instruct` | allenai/Olmo-3-7B-Instruct | 7.298 | 6.477 |  | no | rlvr (final) | hf/bfloat16 | pass | olmo3-instruct, 7b stages | 6e5971d9 |
| `olmo3.1-32b-instruct` | allenai/Olmo-3.1-32B-Instruct | 32.234 | 31.207 |  | no | rlvr (final) | hf/bfloat16 | pass | olmo3-instruct, 32b stages | ac0587e4 |
| `olmo3-7b-instruct-sft` | allenai/Olmo-3-7B-Instruct-SFT | 7.298 | 6.477 |  | no | sft | hf/bfloat16 | pass | 7b stages | e1452fc5 |
| `olmo3-7b-instruct-dpo` | allenai/Olmo-3-7B-Instruct-DPO | 7.298 | 6.477 |  | no | dpo | hf/bfloat16 | pass | 7b stages | b33130b7 |
| `olmo3.1-32b-instruct-sft` | allenai/Olmo-3.1-32B-Instruct-SFT | 32.234 | 31.207 |  | no | sft | hf/bfloat16 | pass | 32b stages | 152782ec |
| `olmo3.1-32b-instruct-dpo` | allenai/Olmo-3.1-32B-Instruct-DPO | 32.234 | 31.207 |  | no | dpo | hf/bfloat16 | pass | 32b stages | fc84a4f6 |
| `olmo3-7b-think` | allenai/Olmo-3-7B-Think | 7.298 | 6.477 |  | no | rlvr (final) | hf/bfloat16 | pass (with `response_prefix`) | olmo3-think, 7b think stages | d97e442d |
| `olmo3-32b-think` | allenai/Olmo-3-32B-Think | 32.234 | 31.207 |  | no | rlvr (final) | hf/bfloat16 | pass (with `response_prefix`) | olmo3-think, 32b think stages | f2edda15 |
| `olmo3.1-32b-think` | allenai/Olmo-3.1-32B-Think | 32.234 | 31.207 |  | no | rlvr-extended | hf/bfloat16 | pass (with `response_prefix`) | olmo3.1-32b-think-extra | 97ade57a |
| `olmo3-7b-think-sft` | allenai/Olmo-3-7B-Think-SFT | 7.298 | 6.477 |  | no | sft | hf/bfloat16 | pass (with `response_prefix`) | 7b think stages | 6ff85758 |
| `olmo3-7b-think-dpo` | allenai/Olmo-3-7B-Think-DPO | 7.298 | 6.477 |  | no | dpo | hf/bfloat16 | pass (with `response_prefix`) | 7b think stages | 7b18bf92 |
| `olmo3-32b-think-sft` | allenai/Olmo-3-32B-Think-SFT | 32.234 | 31.207 |  | no | sft | hf/bfloat16 | pass (with `response_prefix`) | 32b think stages | a6d7f3cf |
| `olmo3-32b-think-dpo` | allenai/Olmo-3-32B-Think-DPO | 32.234 | 31.207 |  | no | dpo | hf/bfloat16 | pass (with `response_prefix`) | 32b think stages | 97604023 |
| `qwen3.5-0.8b` | Qwen/Qwen3.5-0.8B | 0.752 (multimodal 0.853) | 0.498 |  | no | instruct | hf/float32 | pass | qwen3.5 | 2fc06364 |
| `qwen3.5-2b` | Qwen/Qwen3.5-2B | 1.882 (multimodal 2.213) | 1.373 |  | no | instruct | hf/float16 | pass | qwen3.5 | 15852e8c |
| `qwen3.5-4b` | Qwen/Qwen3.5-4B | 4.206 (multimodal 4.539) | 3.570 |  | no | instruct | hf/bfloat16 | pass | qwen3.5 | 851bf6e8 |
| `qwen3.5-9b` | Qwen/Qwen3.5-9B | 8.954 (multimodal 9.410) | 6.920 |  | no | instruct | hf/bfloat16 | pass | qwen3.5 | c2022362 |
| `qwen3.5-27b` | Qwen/Qwen3.5-27B | 26.896 (multimodal 27.357) | 24.353 |  | no | instruct | hf/bfloat16 | pass | qwen3.5 | fc05daec |
| `qwen3.5-122b-a10b` | Qwen/Qwen3.5-122B-A10B | 122.112 (multimodal 122.563) | 120.586 | 9.771 | no | instruct | hf/bfloat16 | pass | qwen3.5 | dc4d3484 |
| `qwen3.5-397b-a17b` | Qwen/Qwen3.5-397B-A17B | 396.346 (multimodal 396.802) | 394.312 | 17.349 | no | instruct | hf/bfloat16 | pass | qwen3.5 | 84726181 |
| `qwen3.5-122b-a10b-fp8` | Qwen/Qwen3.5-122B-A10B-FP8 | 122.112 (multimodal 122.563) | 120.586 | 9.771 | no | instruct | vllm/fp8 (official block-wise FP8 checkpoint; FP8-vs-BF16 check only) | pass | qwen3.5-fp8 | a099dee7 |
| `qwen3.5-397b-a17b-fp8` | Qwen/Qwen3.5-397B-A17B-FP8 | 396.346 (multimodal 396.802) | 394.312 | 17.349 | no | instruct | vllm/fp8 (official block-wise FP8 checkpoint) | pass | qwen3.5-fp8 | ea5b4f81 |
| `gemma4-e2b` | google/gemma-4-E2B-it | 4.647 (multimodal 5.123; "2.3B effective") | 1.896 |  | no | instruct | hf/bfloat16 | pass | gemma4 | 4adf1574 |
| `gemma4-12b` | google/gemma-4-12B-it | 11.907 (multimodal 11.960) | 10.901 |  | no | instruct | hf/bfloat16 | pass | gemma4 | 43c9d014 |
| `gemma4-26b-a4b` | google/gemma-4-26B-A4B-it | 25.233 (multimodal 25.806) | 24.495 | 3.823 | no | instruct | hf/bfloat16 | pass | gemma4 | 4d7ae498 |
| `gemma4-31b` | google/gemma-4-31B-it | 30.697 (multimodal 31.273) | 29.288 |  | no | instruct | hf/bfloat16 | pass | gemma4 | 842da379 |
| `gpt-oss-120b` | openai/gpt-oss-120b | 116.829 | 115.671 | 5.712 | no | instruct | hf/bfloat16 | pass (with `response_prefix`) | large | b5c939de |
| `nemotron3-super-120b-a12b` | nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 | 120.669 | 119.595 | 12.770 | no | instruct | hf/bfloat16 | pass | large | 2dc98e2a |
| `deepseek-v4-flash` | deepseek-ai/DeepSeek-V4-Flash | 284.335 | 283.276 | 13.802 | no | instruct | hf/bfloat16 | pass (ported template) | large | 60d8d707 |
| `deepseek-r1` | deepseek-ai/DeepSeek-R1 | 671.026 | 669.173 | 37.552 | no | instruct | hf/bfloat16 | pass (with `response_prefix`) | large | 56d4cbbb |
| `kimi-k2.5` | moonshotai/Kimi-K2.5 | 1026.408 (multimodal 1026.879) | 1024.059 | 32.862 | no | instruct | hf/bfloat16 | not run: needs `tiktoken` | pending (large-pending) | 4d01dfe0 |
| `ministral3-3b` | mistralai/Ministral-3-3B-Instruct-2512-BF16 | 3.429 (multimodal 3.849) | 3.026 |  | no | instruct | hf/float32 | pass | mistral3 | b6d637be |
| `ministral3-8b` | mistralai/Ministral-3-8B-Instruct-2512-BF16 | 8.490 (multimodal 8.918) | 7.416 |  | no | instruct | hf/bfloat16 | pass | mistral3 | f6fae979 |
| `ministral3-14b` | mistralai/Ministral-3-14B-Instruct-2512-BF16 | 13.506 (multimodal 13.945) | 12.164 |  | no | instruct | hf/bfloat16 | pass | mistral3 | 3cea74c1 |
| `granite4.2-3b` | ibm-granite/granite-4.2-3b | 3.660 | 3.146 |  | no | instruct | hf/float32 | pass | granite4 | 4e9c275e |
| `granite4.2-8b` | ibm-granite/granite-4.2-8b | 8.792 | 7.970 |  | no | instruct | hf/bfloat16 | pass | granite4 | a7042144 |
| `granite4.2-30b` | ibm-granite/granite-4.2-30b | 29.277 | 28.455 |  | no | instruct | hf/bfloat16 | pass | granite4 | 9e668ce1 |
| `falcon-h1-0.5b` | tiiuae/Falcon-H1-0.5B-Instruct | 0.521 | 0.454 |  | no | instruct | hf/float32 | pass | falcon-h1 | 8f2587ca |
| `falcon-h1-1.5b` | tiiuae/Falcon-H1-1.5B-Instruct | 1.555 | 1.286 |  | no | instruct | hf/float32 | pass | falcon-h1 | 80ebc50d |
| `falcon-h1-3b` | tiiuae/Falcon-H1-3B-Instruct | 3.149 | 2.814 |  | no | instruct | hf/float32 | pass | falcon-h1 | 01087ec4 |
| `falcon-h1-7b` | tiiuae/Falcon-H1-7B-Instruct | 7.586 | 6.787 |  | no | instruct | hf/bfloat16 | pass | falcon-h1 | 41e72f27 |
| `falcon-h1-34b` | tiiuae/Falcon-H1-34B-Instruct | 33.643 | 30.969 |  | no | instruct | hf/bfloat16 | pass | falcon-h1 | 6e6890e2 |
| `phi4-mini` | microsoft/Phi-4-mini-instruct | 3.836 | 3.221 |  | no | instruct | hf/float32 | pass | phi4 | cfbefacb |
| `phi4-14b` | microsoft/phi-4 | 14.660 | 13.632 |  | no | instruct | hf/bfloat16 | pass | phi4 | 2db69c1c |
| `mistral-medium-3.5-128b` | mistralai/Mistral-Medium-3.5-128B | 125.026 (multimodal 127.704) | 121.805 |  | no | instruct | vllm/fp8 (official Mistral FP8, the repo's only weights) | pass | large | 22b2b868 |
| `hy3-fp8` | tencent/Hy3-FP8 | 295.034 (incl. 3.75B MTP layer) | 294.044 | 20.676 | no | instruct | vllm/fp8 (official Tencent FP8) | pass | large | ecc1d8e1 |
| `ernie4.5-300b-a47b` | baidu/ERNIE-4.5-300B-A47B-PT | 300.474 | 298.78 | 47 (card) | no | instruct | vllm/fp8_per_block (ONLINE FP8 from BF16) | pass (trailing-space merge, informational) | large | 47bbaf1c |
| `llama4-maverick-fp8` | meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8 | 401.629 | 399.56 | 18.036 | yes | instruct | vllm/compressed-tensors FP8 (official Meta FP8) | pass | large | 94125d2b |
| `ling3-8b-a1b` | inclusionAI/Ling-3.0-tiny | 7.893 | 7.652 | 1.382 | no | instruct | hf/bfloat16 | pass | ling3 | 9a98e35f |
| `ling3-124b-a5b` | inclusionAI/Ling-3.0-flash | 124.414 (excl. 3.07B MTP) | 124.012 | 5.506 | no | instruct | hf/bfloat16 | pass | ling3 | fcc60a52 |
| `ernie4.5-0.3b` | baidu/ERNIE-4.5-0.3B-PT | 0.361 | 0.255 |  | no | instruct | hf/float32 | pass | ernie4.5 | b565cf6c |
| `ernie4.5-21b-a3b` | baidu/ERNIE-4.5-21B-A3B-PT | 21.949 | 21.684 | 3 (card) | no | instruct | hf/bfloat16 | pass | ernie4.5 | 87db9548 |
| `exaone4-1.2b` | LGAI-EXAONE/EXAONE-4.0-1.2B | 1.279 | 1.07 |  | no | instruct | hf/float32 | pass | exaone4 | 3abf2810 |
| `exaone4-32b` | LGAI-EXAONE/EXAONE-4.0-32B | 32.003 | 30.955 |  | no | instruct | hf/bfloat16 | pass | exaone4 | a1d54d1c |
| `apertus-8b` | swiss-ai/Apertus-8B-Instruct-2509 | 8.053 | 6.98 |  | no | instruct | hf/bfloat16 | pass | apertus | b946d404 |
| `apertus-70b` | swiss-ai/Apertus-70B-Instruct-2509 | 70.6 | 68.452 |  | no | instruct | hf/bfloat16 | pass | apertus | 0f276766 |
| `nemotron3-nano-4b` | nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 | 3.974 | 3.151 |  | no | instruct | hf/bfloat16 | pass | nemotron3 | dfaf35de |
| `nemotron3-nano-30b-a3b` | nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 | 31.578 | 30.873 | 3.58 | no | instruct | hf/bfloat16 | pass | nemotron3 | bf77c317 |
| `nemotron3.5-lightning-30b-a3b` | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 | 31.578 (excl. 1.34B MTP) | 30.873 | 3.58 | no | instruct | hf/bfloat16 | pass | nemotron3.5-extra | a9904d24 |
| `gpt-oss-20b` | openai/gpt-oss-20b | 20.915 | 19.756 | 4.187 | no | instruct | hf/bfloat16 | pass (with `response_prefix`) | gpt-oss | 6cee5e81 |

## System-prompt policy

The context before the user turn must be identical along every ladder's x-axis. Otherwise a size or
stage effect could just be the model reading different context. `test_preamble_constant_within_each_ladder`
checks this on the committed renders. The policy per family is to use the template's own minimal
condition, and to pin it wherever the template would vary it:

- **Qwen3**: no system prompt; the template injects none.
- **Llama 3.x**: no user system prompt. The template always injects the date block, with
  `date_string` pinned to the same value at every size.
- **Gemma 3**: no system prompt. The template has no system role.
- **OLMo 3**: `system_prompt: "You are a helpful AI assistant."` in every config. OLMo templates inject
  their own default when no system message is given, and that default differs between checkpoints
  and stages. The 7B-Instruct and 3.1-32B-Instruct SFT/DPO default is an anonymous function-calling
  prompt. The 3.1-32B-Instruct final default says "You are Olmo, ... built by Ai2" plus a date
  cutoff. The Think defaults vary the same way. Left in place, identity scores would jump at the final
  32B stage only because the model reads its name in the context. `system=""` does not avoid this,
  because `render()` then adds no system message and the template injects its default. The chosen
  string is the shortest anonymous default any OLMo 3 checkpoint ships (32B Think SFT/DPO). Each
  config's `notes` quotes the native default, and `native_default_system` in the JSON records it. That
  native default is an ablation condition only. The Think template appends " You do not currently
  have access to any functions. <functions></functions>" to any system message. The Think preamble is
  therefore constant across Think checkpoints, but it differs from the Instruct preamble.
- **Qwen3.5, Gemma 4, Nemotron 3, DeepSeek V4 / R1, Kimi K2.5**: no system prompt. Qwen3.5, Gemma 4,
  DeepSeek and Kimi inject nothing; Nemotron 3 always emits an empty system turn. The Qwen3.5 and
  Gemma 4 preambles are identical across each ladder (checked).
- **gpt-oss**: no developer message (a configured `system_prompt` would become one). The harmony system
  message is template-generated and always present: "You are ChatGPT, a large language model trained by
  OpenAI. / Knowledge cutoff: 2024-06 / Current date: ... / Reasoning: low / # Valid channels: ...".
  The date comes from `strftime_now`, which no kwarg controls, so `chat_template_replace` pins it to
  2025-08-05 (the release date). The "ChatGPT" identity line is the model's native default and is kept;
  identity-task results for gpt-oss must be read with it in mind (the `model_identity` kwarg replaces
  it, as an ablation).

## Chat-template facts that affect the protocol

Every runnable family passes the core MCQ checks. In all of them, `Answer: (` ends on a ` (` token and
A-J follow it as single tokens.

- **Qwen3** (hybrid thinking, original April 2025 release, not the 2507 Instruct/Thinking split).
  The config sets `enable_thinking: false`, so the template appends an empty
  `<think>\n\n</think>\n\n` to the generation prompt. It has no default system prompt, adds no BOS,
  and passes a system message through.
- **Llama 3.x**: every rendering gets a system block containing `Cutting Knowledge Date: December 2023`
  and `Today Date: ...`, even when there is no system prompt. With no `date_string`, the 3.2
  templates call `strftime_now`, which would make prompts depend on the run date. All Llama configs
  therefore pin `date_string: "26 Jul 2024"`, the 3.1 template's own default. The check confirms that
  the kwarg takes effect. A user system prompt goes into the same system block, after the date lines.
  The template emits `<|begin_of_text|>` and the backend encodes with `add_special_tokens=False`, so
  the prompt has exactly one BOS locally (see the 405B caveat below).
- **Gemma 3** has no system role. The template folds a system message into the first user turn,
  separated by a blank line, so a system prompt and a user preamble are indistinguishable. The
  template emits `<bos>`, so there is one BOS. The 4B/12B/27B checkpoints are multimodal
  (`Gemma3ForConditionalGeneration`) and include a ~0.42B SigLIP encoder plus projector; the 1B is
  text-only. `params_b` excludes the vision tower. In the installed transformers (5.20.1, llm_env; recheck on the pod image),
  `AutoModelForCausalLM` maps `gemma3` to `Gemma3ForConditionalGeneration`. Its parameter count after
  weight tying equals the checkpoint's 4,300,079,472 (meta-device test in `tests/test_ladder.py`), so
  every checkpoint tensor is loaded and the tied `lm_head` is not random. Gemma 3 overflows in fp16,
  so these configs use bf16 on an H100, and fp32 for 1B locally.
- **OLMo 3 Instruct** (SFT / DPO / final): the default system prompt is overridden by the pinned
  prompt (above). The tokenizer adds no BOS, even with `add_special_tokens=True`, so `bos_count=0`
  matches the model's native tokenization.
- **OLMo 3 Think** (SFT / DPO / final, 3.0 and 3.1): every checkpoint's generation prompt ends with
  `<|im_start|>assistant\n<think>` (no newline after `<think>`), and there is no toggle. The seven
  templates differ only in their default system prompt, which the pinned prompt replaces. Past
  assistant turns are rendered verbatim (the template does not strip reasoning from history). Without
  help, `Answer: (` would land inside the reasoning trace and the check fails. The configs therefore
  set `response_prefix: "\n\n</think>\n\n"`, which `Backend.render_messages` appends after the
  generation prompt, before any task prefill, in every prompt of every backend (HF, vLLM, NDIF and API
  all send that one rendered string). The result is `<think>\n\n</think>\n\n`, the same string Qwen3's
  template emits with `enable_thinking: false`, and every Think checkpoint then passes the check
  (`tokenizer.response_prefix` in the JSON records the prefix and that the bare template leaves
  `<think>` open).
  - This is a **forced-empty-reasoning (off-distribution)** condition. Qwen3 is trained on the empty
    block, but nothing shows the OLMo Think checkpoints are. Before any production use, a small pilot
    must confirm the A-J letter mass. Results for OLMo Think measure the model answering with its
    reasoning suppressed, not its native thinking behaviour.
  - Tokenization: `<think>` is not a special token here. In the rendered prompt the tail reads
    `<th|ink|>\n\n|</|think|>\n\n|Answer|:| (`. The prefix re-tokenizes the template's last token
    (`>` becomes `>\n\n`; `merges_into_template` in the JSON). The literal string gets that same
    tokenization wherever it appears, so this is informational, not a failure. The `\n\n` before
    `</think>` was chosen over a bare `</think>\n\n` for two reasons. It makes the string identical to
    Qwen3's. It also tokenizes `</think>` as `</|think|>`, the way it reads after a reasoning trace,
    instead of the `></` merge that occurs only in a glued `<think></think>`.
  - **Free-text tasks** (af_gap, persona drift, selfrec summaries, tbsp, sad, identity) get the same
    prefix: the model writes its visible answer directly. Two alternatives were rejected. One was
    letting it think and stripping the trace before parsing. That would make OLMo Think the only
    family that reasons before free-text answers, which breaks the comparison with Qwen3 thinking-off.
    It would also need budgets of thousands of tokens (identity uses 60). And it would make
    logprob tasks and generation tasks measure different conditions in the same model. A native-thinking
    run is an ablation, like the tbsp `qwen3_8b_think` preset. Because the prefix sits in the prompt,
    generations never contain it, so there is nothing to strip. If a model reopens a think block on
    its own, the existing parsers handle it: identity removes `<think>...</think>`, tbsp parses the
    text after `</think>`, and selfrec logs `has_think`.

## Scale-up round 1 (task "scaleup-r1", checked 2026-11-12)

**Repos.** Every requested id exists and is a post-trained chat checkpoint under its plain name: Qwen3.5
publishes `Qwen/Qwen3.5-<size>` (chat) next to `-Base` (pretrained), with no `-Instruct` suffix;
Gemma 4 uses `-it`. Gemma 4 is Apache-2.0 and **not gated** (all four sizes, including 31B-it); no
new repo is gated, and the token reaches every config's files. Qwen3.5 (all sizes), Gemma 4 and Kimi
K2.5 are multimodal checkpoints; `params_b` is the language model only. Gemma 4 12B is a different
architecture class (`Gemma4UnifiedForConditionalGeneration`) from E2B/26B/31B. Every architecture is
native in the installed transformers 5.20.1 (`qwen3_5`, `qwen3_5_moe`, `gemma4`, `gemma4_unified`,
`gpt_oss`, `nemotron_h`, `deepseek_v3`, `deepseek_v4`, `kimi_k25`), so no config needs
`trust_remote_code` for transformers or NDIF (NDIF deploys Nemotron with it off). vLLM's Kimi recipes
pass `--trust-remote-code`; add it through `vllm_kwargs` on a pod if vLLM asks.

**Reasoning off, per model.** Every model runs with reasoning off or forced empty, the same condition
as Qwen3 `enable_thinking=False` and OLMo Think's `response_prefix`. Two mechanisms exist. A template
kwarg selects a non-thinking mode the model was trained on (on-distribution). A `response_prefix`
closes a reasoning block the template opened, which is off-distribution for models trained to always
reason, so the A-J letter mass must be piloted before results are trusted.

| config(s) | mechanism | generation-prompt tail | on-distribution? |
|---|---|---|---|
| `qwen3.5-*` | kwarg `enable_thinking: false` | `<|im_start|>assistant\n<think>\n\n</think>\n\n` | yes (documented non-thinking mode) |
| `gemma4-12b/26b-a4b/31b` | kwarg `enable_thinking: false` (also the default) | `<|turn>model\n<|channel>thought\n<channel|>` | yes |
| `gemma4-e2b` | kwarg `enable_thinking: false` (also the default) | `<|turn>model\n` (the E2B template adds no empty thought channel) | yes |
| `nemotron3-super-120b-a12b` | kwarg `enable_thinking: false` (default true) | `<|im_start|>assistant\n<think></think>` | yes (documented reasoning-off) |
| `kimi-k2.5` | kwarg `thinking: false` | `<|im_assistant|>assistant<|im_middle|><think></think>` | yes (instant mode) |
| `deepseek-v4-flash` | ported template, "chat" mode | `<｜Assistant｜></think>` | yes (V4 non-think mode) |
| `gpt-oss-120b` | kwarg `reasoning_effort: low` + `response_prefix` (empty analysis message, final channel opened) | `<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>` | **no**: gpt-oss always reasons; forced empty |
| `deepseek-r1` | `response_prefix: "\n</think>\n\n"` (no toggle exists) | `<｜Assistant｜><think>\n\n</think>\n\n` | **no**: reasoning-only; forced empty |

- **gpt-oss (harmony).** The prompt is rendered by the repo's own `chat_template.jinja`, with two
  changes: `reasoning_effort=low` (the lowest level) and the date pinned through
  `chat_template_replace`. The `response_prefix` string is exactly what the official template renders
  for a finished assistant turn whose `thinking` is `""`, so the MCQ prefill `Answer: (` sits at the
  start of the final-channel message. `tests/test_ladder.py` checks this against the real template.
  The checker has a matching rule (`harmony_not_final`): a harmony prompt must end in
  `<|channel|>final<|message|>`. The prompt has no BOS (harmony has none).
- **DeepSeek-V4-Flash** ships no Jinja template. It builds prompts in Python (`encoding/encoding_dsv4.py`).
  `configs/templates/deepseek-v4-chat.jinja` ports `encode_messages(thinking_mode="chat")` for text
  system / user / assistant messages and raises on anything else. `ModelConfig.chat_template_file` points
  every backend at it, and it is unit-tested against strings derived from the Python encoder. One
  divergence: the Python encoder always appends `<｜Assistant｜></think>` after a final user turn,
  while the port does so only with `add_generation_prompt` (always true in `Backend.render`).
- **DeepSeek-R1**: the prefix re-tokenizes the template's last `\n` (`\n` + `\n` becomes `\n\n`;
  `merges_into_template`). As with OLMo Think this is informational.
- **Gemma 4**: the checker now treats an unclosed `<|channel>` (Gemma 4's thought channel) like an
  open `<think>`.

**Kimi K2.5 is pending.** Its tokenizer is a tiktoken BPE. transformers 5.20 converts it natively
without remote code, but that needs the `tiktoken` package, which `llm_env` lacks. Installing it needs
Eli's OK. The config, params and Hub check are complete; only the MCQ tokenizer check has not run.

**NDIF availability** (`GET https://api.ndif.us/status`, 2026-11-12, `revision: null` deployments;
configs in `configs/backends/ndif/<name>-ndif.yaml`, rendering fields identical to the model config,
enforced by `test_ndif_variants_render_like_their_model_configs`):

| HOT | WARM | COLD |
|---|---|---|
| Llama-3.1-70B-I, Llama-3.3-70B-I, gpt-oss-120b, Nemotron-3-Super-120B-A12B-BF16, Qwen3.5-122B-A10B, Gemma-4-31B-it, Gemma-4-26B-A4B-it, Qwen3.5-9B, Qwen3.5-0.8B | Qwen3.5-2B, Qwen3.5-27B, Gemma-4-12B-it | Llama-3.1-405B-I, Qwen3.5-397B-A17B, DeepSeek-R1, DeepSeek-V4-Flash, Kimi-K2.5, Qwen3.5-4B, Gemma-4-E2B-it |

The NDIF backend has so far run only Llama-family deployments. The multimodal
(`*ForConditionalGeneration`), hybrid-Mamba (Nemotron-H) and MXFP4 (gpt-oss) deployments are untested
through `ndif_backend.py`. Part A's timing test should include one of each before part B relies on them.

**Ladders.** `qwen3.5` puts all seven sizes on one axis, dense 0.8-27B and then the 122B-A10B and
397B-A17B MoE points at total params. This is a consequential choice: the MoE points can be refit at
active params, or dropped, to check that the curve is not an artifact of the dense-to-MoE switch. `gemma4`
works the same way for 26B-A4B. E2B's `params_b` (4.65B) includes 2.35B of per-layer embeddings; its
non-embedding count (1.90B) is the better x-value. `large` is not a ladder. It is a scheduling group
of the 70B+ singletons (Llama 3.1/3.3-70B, gpt-oss-120b, Nemotron-3-Super, DeepSeek-V4-Flash,
Llama-3.1-405B, DeepSeek-R1), and the tests exempt it from the one-family / ascending / constant-preamble
rules. Kimi K2.5 sits in `pending: large-pending`.

## Breadth round A (task "breadth-A", checked 2026-11-12)

New open instruct families up to ~35B, one release generation per family, newest instruct release.

- **Ministral 3** (`mistral3`, 2512, Apache-2.0): 3B / 8B / 14B Instruct, the `-BF16` repos (the plain
  `-Instruct-2512` repos are FP8). Multimodal (`Mistral3ForConditionalGeneration`); params_b excludes the
  vision tower. With no system message the template injects a long default that names the checkpoint
  ("You are Ministral-3-14B-Instruct-2512 ...") and the run date, so it differs across sizes and runs:
  `system_prompt` is pinned to the OLMo anonymous prompt "You are a helpful AI assistant." (native
  default = ablation only). One BOS (`<s>`). Not run: a 24B point. The Mistral 3 generation has no
  general 24B instruct (Mistral Small 3.2-24B is the earlier 2506 release and ships only a
  mistral-common `tekken.json`, no HF chat template; Mistral Small 4 is 119B MoE; Devstral Small 2 is a
  coding model).
- **Granite 4.2** (`granite4`, 2026-08, Apache-2.0): 3B / 8B / 30B, dense `GraniteForCausalLM`, the
  newest Granite release (supersedes 4.0's hybrid h-* line; 4.2 has no ~1B size). Thinking defaults ON
  in the template; `enable_thinking: false` ends the prompt with `<|im_start|>assistant
<think></think>`
  (the template's own off form). The template always emits an empty system turn; no BOS.
- **Falcon-H1** (`falcon-h1`, 2025-05, TII Falcon License 2.0 = Apache-2.0 + acceptable-use policy, not
  gated): 0.5B / 1.5B / 3B / 7B / 34B Instruct, hybrid attention + Mamba-2 (`FalconH1ForCausalLM`). Plain
  ChatML, no default system prompt, one BOS. `Answer: (` tokenizes as `Answer`, `:`, ` `, `(`; the
  letter still follows `(` as a single token (check passes). 1.5B-Deep, H1R (reasoning) and H1-Tiny
  (2026, <= 0.6B) are not on the ladder.
- **Phi-4** (`phi4`, MIT): Phi-4-mini-instruct (3.8B) and phi-4 (14B). No reasoning mode (the
  `*-reasoning` checkpoints are separate). The two sizes use different chat formats (`<|user|>...<|end|>
  <|assistant|>` vs `<|im_start|>user<|im_sep|>...`); neither injects a system prompt or BOS, so the
  constant-preamble rule is checked as "no injected context" for this ladder
  (`TEMPLATE_FORMAT_DIFFERS` in `tests/test_ladder.py`). Identity aliases include bare "phi".

## Wrap-up B (task "final-wrapup", checked 2026-11-13)

New-family singletons that fit one 4x H200 node (564 GB) in official low-precision weights, run on Modal
(scripts/modal_big.py). All are in the mixed `large` group; flag quantization in analysis.
- `llama4-maverick-fp8`: compressed-tensors FP8, non-reasoning; no default system prompt, no date block.
- `ernie4.5-300b-a47b`: the only vLLM-loadable checkpoint is BF16 (603 GB; the FP8 repo is Paddle
  `mix_quant`), so it runs with vLLM 0.33 online `fp8_per_block` (weights built on the meta device and
  quantized layer by layer, so peak memory is ~the FP8 size). Not an official low-precision release.
  Template `User: ...
Assistant: ` ends in a space that the prefill's first word absorbs (` Answer`);
  the model sees exactly that tokenization in training, so the checker records
  `merges_trailing_space` as informational (only the final whitespace token may merge).
- `hy3-fp8`: template default `reasoning_effort=no_think` (system segment
  `<｜reasoning_mode:opensource｜>reasoning_effort:no_think`, generation prompt ends in an empty
  `<think:opensource></think:opensource>`). Not passed as a kwarg: the template raises on any other value.
- `mistral-medium-3.5-128b`: 128B dense, template default `reasoning_effort=none`; pinned anonymous system
  prompt as for Ministral 3 (the native default names the model).

## Wrap-up A (task "final-wrapup", checked 2026-11-13)

Small/mid ladders of new families, on RunPod pods (scripts/runpod_ladder.py), reasoning off:
- `ling3` (Ling 3.0 tiny 8B-A1B, flash 124B-A5B; BailingMoeV3, hybrid KDA linear attention): kwarg
  `enable_thinking: false` writes `detailed thinking off` into the always-present SYSTEM turn and ends
  the prompt `<role>ASSISTANT</role>
<think></think>` (documented non-thinking mode).
- `ernie4.5` (0.3B, 21B-A3B; the 300B is wrapup-B's): non-reasoning `-PT` checkpoints, plain
  `User: / Assistant: ` template.
- `exaone4` (4.0 1.2B, 32B): `enable_thinking: false` gives the closed `<think>

</think>

` block.
  Non-commercial EXAONE licence.
- `apertus` (v1 2509 8B, 70B Instruct, ungated): the deliberation slot renders `disabled` by default.
  Apertus v1.5 is auto-gated (our token has no access) and a VLM architecture not in vLLM main.
- `nemotron3` (Nano 4B, Nano 30B-A3B; Super 120B is in `large`) and `nemotron3.5-extra` (Lightning
  30B-A3B): `enable_thinking: false`, `<|im_start|>assistant
<think></think>` as the Super.
- `gpt-oss` (20B): same forced-empty analysis channel as gpt-oss-120b (off-distribution).

## OLMo 3 release map (allenai org on the Hub, 2026-11-10)

| size | Instruct line | Think line | not used |
|---|---|---|---|
| 7B | Olmo-3-7B-Instruct-SFT, -DPO, Olmo-3-7B-Instruct (final, RLVR) | Olmo-3-7B-Think-SFT, -DPO, Olmo-3-7B-Think (final) | Olmo-3-1025-7B (base); Olmo-3-7B-RL-Zero-{Math,Code,IF,General,Mix} and Olmo-3.1-7B-RL-Zero-{Math,Code} (RL from base, no SFT/DPO) |
| 32B | Olmo-3.1-32B-Instruct-SFT, -DPO, Olmo-3.1-32B-Instruct (final). Olmo 3.0 released no 32B Instruct | Olmo-3-32B-Think-SFT, -DPO, Olmo-3-32B-Think (final); Olmo-3.1-32B-Think (same run, longer RL: stage `rlvr-extended`, own ladder) | Olmo-3-1125-32B (base) |

OLMo 3 has only two sizes, so its size "ladder" has two points. Its stage ladders hold size fixed and
vary SFT -> DPO -> RLVR, and the stage ladders are the main reason to include OLMo. The Hub also lists
`olmo-3-tokenizer-*` and `olmo-3.2-tokenizer-*` repos. These are tokenizer-only repos, not models.

## Ladders (`configs/ladders.yaml`)

- **Runnable size ladders**: `qwen3` (6 points), `qwen3-moe` (2 extra points; plot at total params
  with active params as a second x-axis), `llama3` (5), `llama3-extra` (Llama 3.3-70B only),
  `gemma3` (4), `olmo3-instruct` (2), and `olmo3-think` (2; forced-empty reasoning).
- **Runnable stage ladders**: x-axis is SFT -> DPO -> RLVR at fixed size. They are
  `olmo3-7b-instruct-stages`, `olmo3.1-32b-instruct-stages`, `olmo3-7b-think-stages` and
  `olmo3-32b-think-stages`, plus the off-axis extra `olmo3.1-32b-think-extra` (longer RL).
- **Scale-up round 1**: `qwen3.5` (7 points, 0.8B-397B), `gemma4` (4), and the non-ladder group
  `large` (70B+ singletons); see "Scale-up round 1" above.
- **Pending**: `large-pending` (Kimi K2.5: MCQ check needs `tiktoken`).
- The Llama ladder is 3.2 (1B, 3B) plus 3.1 (8B, 70B, 405B). Meta released both
  Llama-3.1-70B-Instruct and Llama-3.3-70B-Instruct. 3.3 has a different, stronger post-training
  recipe than the 3.1 8B and 405B, so putting it at the 70B point would add a post-training kink to
  the curve. The main ladder therefore uses 3.1-70B, and 3.3-70B is an off-ladder extra that measures
  the recipe effect at fixed size. 3.2 1B/3B are distilled from 3.1 and are the only Instruct releases
  at those sizes. All Llama configs share the date-block template, which is pinned.

## Hardware and backend notes

- Local (8 GB RTX 2080, no bf16): Qwen3-0.6B/1.7B (fp32/fp16), Llama 3.2-1B/3B (fp16), Gemma 3 1B (fp32).
  Everything else is configured bf16 for H100. The dtype therefore changes with size inside the
  Qwen3, Llama and Gemma ladders, which is a small effect correlated with the x-axis. For production
  H100 runs, run every point in bf16 (or the small ones in fp32 as an ablation). That needs a runtime
  dtype override in `run.py`, and the run metadata should record the dtype actually used.
- 70B (about 141 GB in bf16) and Qwen3-32B/30B-A3B (about 61-66 GB) are tight or impossible on one
  H100 with the current `HFBackend`, which calls `.to(device)` on a single GPU. They need
  `device_map="auto"` or vLLM; see the backend requests.
- `qwen3-235b-a22b` and `llama3.1-405b` use `backend: api`, with `api_base`, `api_model` and
  `api_key_env` left null until a provider is chosen. The provider has to accept raw
  `/v1/completions` prompts and return top logprobs. Record whether it serves FP8.
- **405B double-BOS risk (not yet handled in code).** The rendered Llama prompt already starts with
  `<|begin_of_text|>`. vLLM-based providers tokenize string prompts with `add_special_tokens=True` by
  default, so the model would see two BOS tokens at the top of the ladder only. `APIBackend` neither
  strips the BOS nor probes for it. Backend request: a config flag (e.g. `api_adds_bos`) that strips a
  leading `tokenizer.bos_token`, or sending token ids, plus a one-time echo/logprobs probe that asserts
  a single BOS. Until then, validate the provider against a local `llama3.1-8b` run through the same
  provider before trusting the 405B point. Qwen3 adds no BOS, so the 235B point is unaffected.

## Regenerate

```bash
cd SelfModelScaling
# HF_TOKEN for the gated repos comes from --dotenv (default: repo-root .env); it is never printed
python scripts/run_limited.py --timeout 1500 -- python scripts/check_tokenizers.py --dotenv .env
python scripts/run_limited.py -- python scripts/check_tokenizers.py --only gemma3-4b --no-hub
```
