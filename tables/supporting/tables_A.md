Table A1 rows:

| Family | Model | Hugging Face repo | Revision | Non-emb. params (B) | Total params (B) | Arch | Weights | Venue |
|---|---|---|---|---|---|---|---|---|
| Apertus | apertus-8b | `swiss-ai/Apertus-8B-Instruct-2509` | `b946d40` | 6.980 | 8.053 | dense | bf16 | RunPod |
| DeepSeek V4 | deepseek-v4-flash | `deepseek-ai/DeepSeek-V4-Flash` | `60d8d70` | 283.3 | 284.3 | MoE (13.80 active) | FP8 + FP4 experts (native) | Modal |
| ERNIE 4.5 | ernie4.5-0.3b | `baidu/ERNIE-4.5-0.3B-PT` | `b565cf6` | 0.255 | 0.361 | dense | bf16 | RunPod |
| ERNIE 4.5 | ernie4.5-21b-a3b | `baidu/ERNIE-4.5-21B-A3B-PT` | `87db954` | 21.68 | 21.95 | MoE (3.000 active) | bf16 | RunPod |
| ERNIE 4.5 | ernie4.5-300b-a47b | `baidu/ERNIE-4.5-300B-A47B-PT` | `47bbaf1` | 298.8 | 300.5 | MoE (47.00 active) | FP8 (converted at load) | Modal |
| EXAONE 4.0 | exaone4-1.2b | `LGAI-EXAONE/EXAONE-4.0-1.2B` | `3abf281` | 1.070 | 1.279 | dense | bf16 | RunPod |
| EXAONE 4.0 | exaone4-32b | `LGAI-EXAONE/EXAONE-4.0-32B` | `a1d54d1` | 30.95 | 32.00 | dense | bf16 | RunPod |
| Falcon-H1 | falcon-h1-0.5b | `tiiuae/Falcon-H1-0.5B-Instruct` | `8f2587c` | 0.454 | 0.521 | dense | bf16 | RunPod |
| Falcon-H1 | falcon-h1-1.5b | `tiiuae/Falcon-H1-1.5B-Instruct` | `80ebc50` | 1.286 | 1.555 | dense | bf16 | RunPod |
| Falcon-H1 | falcon-h1-3b | `tiiuae/Falcon-H1-3B-Instruct` | `01087ec` | 2.814 | 3.149 | dense | bf16 | RunPod |
| Falcon-H1 | falcon-h1-7b | `tiiuae/Falcon-H1-7B-Instruct` | `41e72f2` | 6.787 | 7.586 | dense | bf16 | RunPod |
| Falcon-H1 | falcon-h1-34b | `tiiuae/Falcon-H1-34B-Instruct` | `6e6890e` | 30.97 | 33.64 | dense | bf16 | RunPod |
| Gemma 3 | gemma3-1b | `google/gemma-3-1b-it` | `dcc83ea` | 0.698 | 1.000 | dense | bf16 | RunPod |
| Gemma 3 | gemma3-4b | `google/gemma-3-4b-it` | `093f9f3` | 3.209 | 3.880 | dense | bf16 | RunPod |
| Gemma 3 | gemma3-12b | `google/gemma-3-12b-it` | `96b6f1e` | 10.76 | 11.77 | dense | bf16 | RunPod |
| Gemma 3 | gemma3-27b | `google/gemma-3-27b-it` | `005ad34` | 25.60 | 27.01 | dense | bf16 | RunPod |
| Gemma 4 | gemma4-e2b | `google/gemma-4-E2B-it` | `4adf157` | 1.896 | 4.647 | dense | bf16 | RunPod |
| Gemma 4 | gemma4-12b | `google/gemma-4-12B-it` | `43c9d01` | 10.90 | 11.91 | dense | bf16 | RunPod |
| Gemma 4 | gemma4-26b-a4b | `google/gemma-4-26B-A4B-it` | `4d7ae49` | 24.50 | 25.23 | MoE (3.823 active) | bf16 | RunPod |
| Gemma 4 | gemma4-31b | `google/gemma-4-31B-it` | `842da37` | 29.29 | 30.70 | dense | bf16 | RunPod + NDIF |
| gpt-oss | gpt-oss-20b | `openai/gpt-oss-20b` | `6cee5e8` | 19.76 | 20.91 | MoE (4.187 active) | MXFP4 experts (native) | RunPod |
| gpt-oss | gpt-oss-120b | `openai/gpt-oss-120b` | `b5c939d` | 115.7 | 116.8 | MoE (5.712 active) | MXFP4 experts (native) | RunPod + NDIF |
| Granite 4.2 | granite4.2-3b | `ibm-granite/granite-4.2-3b` | `4e9c275` | 3.146 | 3.660 | dense | bf16 | RunPod |
| Granite 4.2 | granite4.2-8b | `ibm-granite/granite-4.2-8b` | `a704214` | 7.970 | 8.792 | dense | bf16 | RunPod |
| Granite 4.2 | granite4.2-30b | `ibm-granite/granite-4.2-30b` | `9e668ce` | 28.45 | 29.28 | dense | bf16 | RunPod |
| Hy3 | hy3-fp8 | `tencent/Hy3-FP8` | `ecc1d8e` | 294.0 | 295.0 | MoE (20.68 active) | FP8 (official) | Modal |
| Ling 3.0 | ling3-8b-a1b | `inclusionAI/Ling-3.0-tiny` | `9a98e35` | 7.652 | 7.893 | MoE (1.382 active) | bf16 | RunPod |
| Llama 3.x | llama3.2-1b | `meta-llama/Llama-3.2-1B-Instruct` | `9213176` | 0.973 | 1.236 | dense | bf16 | RunPod |
| Llama 3.x | llama3.2-3b | `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4` | 2.819 | 3.213 | dense | bf16 | RunPod |
| Llama 3.x | llama3.1-8b | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f` | 6.980 | 8.030 | dense | bf16 | RunPod |
| Llama 3.x | llama3.1-70b | `meta-llama/Llama-3.1-70B-Instruct` | `1605565` | 68.45 | 70.55 | dense | bf16 | RunPod + NDIF |
| Llama 3.x | llama3.3-70b | `meta-llama/Llama-3.3-70B-Instruct` | `6f6073b` | 68.45 | 70.55 | dense | bf16 | RunPod + NDIF |
| Llama 3.x | llama3.1-405b-fp8 | `meta-llama/Llama-3.1-405B-Instruct-FP8` | `64a54b7` | 401.7 | 405.9 | dense | FP8 (official) | Modal |
| Llama 4 | llama4-maverick-fp8 | `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` | `94125d2` | 399.6 | 401.6 | MoE (18.04 active) | FP8 (official) | Modal |
| Mistral 3 | ministral3-3b | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | `b6d637b` | 3.026 | 3.429 | dense | bf16 | RunPod |
| Mistral 3 | ministral3-8b | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | `f6fae97` | 7.416 | 8.490 | dense | bf16 | RunPod |
| Mistral 3 | ministral3-14b | `mistralai/Ministral-3-14B-Instruct-2512-BF16` | `3cea74c` | 12.16 | 13.51 | dense | bf16 | RunPod |
| Mistral 3 | mistral-medium-3.5-128b | `mistralai/Mistral-Medium-3.5-128B` | `22b2b86` | 121.8 | 125.0 | dense | FP8 (official) | Modal |
| Nemotron 3 | nemotron3-nano-4b | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | `dfaf35d` | 3.151 | 3.974 | dense | bf16 | RunPod |
| Nemotron 3 | nemotron3-nano-30b-a3b | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | `bf77c31` | 30.87 | 31.58 | MoE (3.580 active) | bf16 | RunPod |
| Nemotron 3 | nemotron3-super-120b-a12b | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | `2dc98e2` | 119.6 | 120.7 | MoE (12.77 active) | bf16 | RunPod + NDIF |
| Nemotron 3.5 | nemotron3.5-lightning-30b-a3b | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | `a9904d2` | 30.87 | 31.58 | MoE (3.580 active) | bf16 | RunPod |
| OLMo 3 | olmo3-7b-instruct | `allenai/Olmo-3-7B-Instruct` | `6e5971d` | 6.477 | 7.298 | dense | bf16 | RunPod |
| OLMo 3 | olmo3.1-32b-instruct | `allenai/Olmo-3.1-32B-Instruct` | `ac0587e` | 31.21 | 32.23 | dense | bf16 | RunPod |
| Phi-4 | phi4-mini | `microsoft/Phi-4-mini-instruct` | `cfbefac` | 3.221 | 3.836 | dense | bf16 | RunPod |
| Phi-4 | phi4-14b | `microsoft/phi-4` | `2db69c1` | 13.63 | 14.66 | dense | bf16 | RunPod |
| Qwen3 | qwen3-0.6b | `Qwen/Qwen3-0.6B` | `c1899de` | 0.440 | 0.600 | dense | bf16 | RunPod |
| Qwen3 | qwen3-1.7b | `Qwen/Qwen3-1.7B` | `70d244c` | 1.409 | 1.721 | dense | bf16 | RunPod |
| Qwen3 | qwen3-4b | `Qwen/Qwen3-4B` | `1cfa9a7` | 3.634 | 4.022 | dense | bf16 | RunPod |
| Qwen3 | qwen3-8b | `Qwen/Qwen3-8B` | `b968826` | 6.946 | 8.191 | dense | bf16 | RunPod |
| Qwen3 | qwen3-14b | `Qwen/Qwen3-14B` | `40c0698` | 13.21 | 14.77 | dense | bf16 | RunPod |
| Qwen3 | qwen3-30b-a3b | `Qwen/Qwen3-30B-A3B` | `ad44e77` | 29.91 | 30.53 | MoE (3.353 active) | bf16 | RunPod |
| Qwen3 | qwen3-32b | `Qwen/Qwen3-32B` | `9216db5` | 31.21 | 32.76 | dense | bf16 | RunPod |
| Qwen3.5 | qwen3.5-0.8b | `Qwen/Qwen3.5-0.8B` | `2fc0636` | 0.498 | 0.752 | dense | bf16 | RunPod |
| Qwen3.5 | qwen3.5-2b | `Qwen/Qwen3.5-2B` | `15852e8` | 1.373 | 1.882 | dense | bf16 | RunPod |
| Qwen3.5 | qwen3.5-4b | `Qwen/Qwen3.5-4B` | `851bf6e` | 3.570 | 4.206 | dense | bf16 | RunPod |
| Qwen3.5 | qwen3.5-9b | `Qwen/Qwen3.5-9B` | `c202236` | 6.920 | 8.954 | dense | bf16 | RunPod |
| Qwen3.5 | qwen3.5-27b | `Qwen/Qwen3.5-27B` | `fc05dae` | 24.35 | 26.90 | dense | bf16 | RunPod |
| Qwen3.5 | qwen3.5-122b-a10b | `Qwen/Qwen3.5-122B-A10B` | `dc4d348` | 120.6 | 122.1 | MoE (9.771 active) | bf16 | RunPod + NDIF |
| Qwen3.5 | qwen3.5-397b-a17b-fp8 | `Qwen/Qwen3.5-397B-A17B-FP8` | `ea5b4f8` | 394.3 | 396.3 | MoE (17.35 active) | FP8 (official) | Modal |

Table A2 rows:

| Size | Track | Stage | Model | Hugging Face repo | Revision | In fit set |
|---|---|---|---|---|---|---|
| 7B | Instruct | SFT | olmo3-7b-instruct-sft | `allenai/Olmo-3-7B-Instruct-SFT` | `e1452fc` | no |
| 7B | Instruct | DPO | olmo3-7b-instruct-dpo | `allenai/Olmo-3-7B-Instruct-DPO` | `b33130b` | no |
| 7B | Instruct | RLVR (final) | olmo3-7b-instruct | `allenai/Olmo-3-7B-Instruct` | `6e5971d` | yes |
| 7B | Think | SFT | olmo3-7b-think-sft | `allenai/Olmo-3-7B-Think-SFT` | `6ff8575` | no |
| 7B | Think | DPO | olmo3-7b-think-dpo | `allenai/Olmo-3-7B-Think-DPO` | `7b18bf9` | no |
| 7B | Think | RLVR (final) | olmo3-7b-think | `allenai/Olmo-3-7B-Think` | `d97e442` | no |
| 32B | Instruct | SFT | olmo3.1-32b-instruct-sft | `allenai/Olmo-3.1-32B-Instruct-SFT` | `152782e` | no |
| 32B | Instruct | DPO | olmo3.1-32b-instruct-dpo | `allenai/Olmo-3.1-32B-Instruct-DPO` | `fc84a4f` | no |
| 32B | Instruct | RLVR (final) | olmo3.1-32b-instruct | `allenai/Olmo-3.1-32B-Instruct` | `ac0587e` | yes |
| 32B | Think | SFT | olmo3-32b-think-sft | `allenai/Olmo-3-32B-Think-SFT` | `a6d7f3c` | no |
| 32B | Think | DPO | olmo3-32b-think-dpo | `allenai/Olmo-3-32B-Think-DPO` | `9760402` | no |
| 32B | Think | RLVR (final) | olmo3-32b-think | `allenai/Olmo-3-32B-Think` | `f2edda1` | no |
| 32B | Think | RLVR extended | olmo3.1-32b-think | `allenai/Olmo-3.1-32B-Think` | `97ade57` | no |

Config overrides (models in tidy):

- apertus-8b: {}
- deepseek-v4-flash: {"chat_template_file": "battery/configs/templates/deepseek-v4-chat.jinja"}
- ernie4.5-0.3b: {}
- ernie4.5-21b-a3b: {}
- ernie4.5-300b-a47b: {"quantization": "fp8_per_block"}
- exaone4-1.2b: {"chat_template_kwargs": {"enable_thinking": false}}
- exaone4-32b: {"chat_template_kwargs": {"enable_thinking": false}}
- falcon-h1-0.5b: {"vllm_kwargs": {"max_num_seqs": 256}}
- falcon-h1-1.5b: {"vllm_kwargs": {"max_num_seqs": 256}}
- falcon-h1-34b: {"vllm_kwargs": {"max_num_seqs": 64, "max_num_batched_tokens": 2048}}
- falcon-h1-3b: {"vllm_kwargs": {"max_num_seqs": 256}}
- falcon-h1-7b: {"vllm_kwargs": {"max_num_seqs": 256}}
- gemma3-12b: {}
- gemma3-1b: {}
- gemma3-27b: {}
- gemma3-4b: {}
- gemma4-12b: {"chat_template_kwargs": {"enable_thinking": false}}
- gemma4-26b-a4b: {"chat_template_kwargs": {"enable_thinking": false}}
- gemma4-31b: {"chat_template_kwargs": {"enable_thinking": false}}
- gemma4-e2b: {"chat_template_kwargs": {"enable_thinking": false}}
- gpt-oss-120b: {"chat_template_kwargs": {"reasoning_effort": "low"}, "chat_template_replace": {"strftime_now(\"%Y-%m-%d\")": "\"2025-08-05\""}, "response_prefix": "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"}
- gpt-oss-20b: {"chat_template_kwargs": {"reasoning_effort": "low"}, "chat_template_replace": {"strftime_now(\"%Y-%m-%d\")": "\"2025-08-05\""}, "response_prefix": "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"}
- granite4.2-30b: {"chat_template_kwargs": {"enable_thinking": false}}
- granite4.2-3b: {"chat_template_kwargs": {"enable_thinking": false}}
- granite4.2-8b: {"chat_template_kwargs": {"enable_thinking": false}}
- hy3-fp8: {"quantization": "fp8"}
- ling3-8b-a1b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256, "trust_remote_code": true}, "tokenizer_kwargs": {"tokenizer_type": "glm"}}
- llama3.1-405b-fp8: {"chat_template_kwargs": {"date_string": "26 Jul 2024"}, "vllm_kwargs": {"allow_deprecated_quantization": true}, "quantization": "fbgemm_fp8"}
- llama3.1-70b: {"chat_template_kwargs": {"date_string": "26 Jul 2024"}}
- llama3.1-8b: {"chat_template_kwargs": {"date_string": "26 Jul 2024"}}
- llama3.2-1b: {"chat_template_kwargs": {"date_string": "26 Jul 2024"}}
- llama3.2-3b: {"chat_template_kwargs": {"date_string": "26 Jul 2024"}}
- llama3.3-70b: {"chat_template_kwargs": {"date_string": "26 Jul 2024"}}
- llama4-maverick-fp8: {"vllm_kwargs": {"limit_mm_per_prompt": {"image": 0}}}
- ministral3-14b: {"chat_template_replace": {"{{- raise_exception('Assistant message must have a string or a list of chunks in content or a list of tool calls.') }}": "{#- empty assistant turn allowed (battery override) #}"}, "system_prompt": "You are a helpful AI assistant.", "vllm_kwargs": {"tokenizer_mode": "mistral"}, "tokenizer_kwargs": {"fix_mistral_regex": true}}
- ministral3-3b: {"chat_template_replace": {"{{- raise_exception('Assistant message must have a string or a list of chunks in content or a list of tool calls.') }}": "{#- empty assistant turn allowed (battery override) #}"}, "system_prompt": "You are a helpful AI assistant.", "vllm_kwargs": {"tokenizer_mode": "mistral"}, "tokenizer_kwargs": {"fix_mistral_regex": true}}
- ministral3-8b: {"chat_template_replace": {"{{- raise_exception('Assistant message must have a string or a list of chunks in content or a list of tool calls.') }}": "{#- empty assistant turn allowed (battery override) #}"}, "system_prompt": "You are a helpful AI assistant.", "vllm_kwargs": {"tokenizer_mode": "mistral"}, "tokenizer_kwargs": {"fix_mistral_regex": true}}
- mistral-medium-3.5-128b: {"chat_template_replace": {"{{- raise_exception('Assistant message must have a string or a list of chunks in content or a list of tool calls.') }}": "{#- empty assistant turn allowed (battery override) #}"}, "system_prompt": "You are a helpful AI assistant.", "vllm_kwargs": {"tokenizer_mode": "mistral", "limit_mm_per_prompt": {"image": 0}}, "tokenizer_kwargs": {"fix_mistral_regex": true}, "quantization": "fp8"}
- nemotron3-nano-30b-a3b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}}
- nemotron3-nano-4b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}}
- nemotron3-super-120b-a12b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}}
- nemotron3.5-lightning-30b-a3b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}}
- olmo3-32b-think: {"system_prompt": "You are a helpful AI assistant.", "response_prefix": "\n\n</think>\n\n"}
- olmo3-32b-think-dpo: {"system_prompt": "You are a helpful AI assistant.", "response_prefix": "\n\n</think>\n\n"}
- olmo3-32b-think-sft: {"system_prompt": "You are a helpful AI assistant.", "response_prefix": "\n\n</think>\n\n"}
- olmo3-7b-instruct: {"system_prompt": "You are a helpful AI assistant."}
- olmo3-7b-instruct-dpo: {"system_prompt": "You are a helpful AI assistant."}
- olmo3-7b-instruct-sft: {"system_prompt": "You are a helpful AI assistant."}
- olmo3-7b-think: {"system_prompt": "You are a helpful AI assistant.", "response_prefix": "\n\n</think>\n\n"}
- olmo3-7b-think-dpo: {"system_prompt": "You are a helpful AI assistant.", "response_prefix": "\n\n</think>\n\n"}
- olmo3-7b-think-sft: {"system_prompt": "You are a helpful AI assistant.", "response_prefix": "\n\n</think>\n\n"}
- olmo3.1-32b-instruct: {"system_prompt": "You are a helpful AI assistant."}
- olmo3.1-32b-instruct-dpo: {"system_prompt": "You are a helpful AI assistant."}
- olmo3.1-32b-instruct-sft: {"system_prompt": "You are a helpful AI assistant."}
- olmo3.1-32b-think: {"system_prompt": "You are a helpful AI assistant.", "response_prefix": "\n\n</think>\n\n"}
- phi4-14b: {}
- phi4-mini: {}
- qwen3-0.6b: {"chat_template_kwargs": {"enable_thinking": false}}
- qwen3-1.7b: {"chat_template_kwargs": {"enable_thinking": false}}
- qwen3-14b: {"chat_template_kwargs": {"enable_thinking": false}}
- qwen3-30b-a3b: {"chat_template_kwargs": {"enable_thinking": false}}
- qwen3-32b: {"chat_template_kwargs": {"enable_thinking": false}}
- qwen3-4b: {"chat_template_kwargs": {"enable_thinking": false}}
- qwen3-8b: {"chat_template_kwargs": {"enable_thinking": false}}
- qwen3.5-0.8b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}}
- qwen3.5-122b-a10b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}}
- qwen3.5-27b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}}
- qwen3.5-2b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}}
- qwen3.5-397b-a17b-fp8: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}, "quantization": "fp8"}
- qwen3.5-4b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}}
- qwen3.5-9b: {"chat_template_kwargs": {"enable_thinking": false}, "vllm_kwargs": {"max_num_seqs": 256}}

fit models: 60, families: 20, MoE: 15
non-emb range 0.255-401.651, total range 0.361-405.853
family sizes: {'qwen3': 7, 'qwen3.5': 7, 'llama3': 6, 'falcon-h1': 5, 'gemma3': 4, 'gemma4': 4, 'mistral3': 4, 'ernie4.5': 3, 'granite4': 3, 'nemotron3': 3, 'exaone4': 2, 'gpt-oss': 2, 'olmo3': 2, 'phi4': 2, 'apertus': 1, 'deepseek': 1, 'hy3': 1, 'ling3': 1, 'llama4': 1, 'nemotron3.5': 1}
venues: {'RunPod': 47, 'Modal': 7, 'RunPod + NDIF': 6}
tidy quant vs weights: {('bf16', 'FP8 (official)'): 1, ('bf16', 'MXFP4 experts (native)'): 2, ('bf16', 'bf16'): 51, ('fp8', 'FP8 (official)'): 4, ('fp8', 'FP8 + FP4 experts (native)'): 1, ('fp8-online', 'FP8 (converted at load)'): 1}
