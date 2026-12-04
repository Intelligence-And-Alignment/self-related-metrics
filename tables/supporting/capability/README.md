# Capability covariate: public benchmark scores (retrieved 2026-11-13, web only)
File: capability_scores.csv (long; columns model_id, hf_repo, benchmark, score, source_type, source_url, setting, notes, retrieved).
Models with >=1 score: 60 of 61 configs (qwen3-14b: none found). Numbers copied from model cards via a page-summarising fetch tool; spot-check before publication.
Not obtained: Artificial Analysis (model pages show no per-benchmark scores, index v5 is N/A for most open models), Epoch hub (no listed models readable), Open LLM Leaderboard v2 (archived Mar 2025, pre-dates Qwen3/Gemma 3+; not checked). No independent harness covers us.
source_type: model_card_own | model_card_third_party_common_harness (competitor column in another lab's card, same harness as its own rows) | model_card_own_pretrained (exclude) | aggregator_secondary_unverified (exclude).

## Coverage (distinct models, excluding pretrained/unverified/flagged rows)
Family sizes: qwen3.5 8, qwen3 8, llama 6, gemma3 4, gemma4 4, olmo 13, ministral 3, granite 3, falcon 5, phi 2, gpt-oss/nemotron/kimi 1 each, deepseek 2.
| bench | total | qwen3.5 | qwen3 | llama | gem3 | gem4 | olmo | minis | gran | falc | phi | oss | nemo | kimi | dsk |
| GPQA(any) | 45 | 3 | 7 | 6 | 4 | 0 | 13 | 0 | 3 | 5 | 2 | 1 | 1 | 0 | 0 |
| IFEval | 44 | 7 | 7 | 6 | 4 | 0 | 13 | 0 | 0 | 5 | 0 | 1 | 0 | 0 | 1 |
| MMLU-Pro | 42 | 7 | 7 | 6 | 4 | 4 | 0 | 0 | 3 | 5 | 1 | 1 | 1 | 1 | 2 |
| MMLU | 36 | 0 | 5 | 6 | 4 | 0 | 13 | 0 | 0 | 5 | 2 | 0 | 0 | 0 | 1 |
| BBH | 32 | 0 | 5 | 4 | 4 | 0 | 13 | 0 | 0 | 5 | 1 | 0 | 0 | 0 | 0 |
| MATH | 30 | 0 | 2 | 6 | 4 | 0 | 13 | 3 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| MATH-500 | 19 | 0 | 5 | 4 | 4 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 1 |
GPQA mixes "GPQA" (unspecified) and "GPQA-Diamond" (19 models; kept as separate benchmark names). MMLU-Redux (Qwen only) is 12.

## Best coverage / most consistent protocol
- Broadest: MMLU-Pro (12 of 14 families; gaps OLMo x13, Ministral x3, Phi-4-14B, qwen3-14b) and IFEval/GPQA (miss Gemma 4, Ministral, Kimi).
- Most consistent single-harness blocks: (a) Falcon-H1 cards: MMLU/MMLU-Pro/BBH/GPQA/MATH-500/IFEval for Falcon-H1 x5, Qwen3 0.6/1.7/4/8/32B, Gemma3 x4, Llama3.2 x2, 3.1-8B, 3.3-70B (the only block with MMLU-Pro on 5 families, but Qwen3 thinking mode unstated and values far below Qwen's own); (b) Ai2 OLMES: MMLU/GPQA/IFEval/MATH/BBH for all 13 OLMo + Qwen3 8B/32B (think on AND off) + Gemma3-27B, but no MMLU-Pro.
- No single benchmark is both complete and one-protocol: MMLU-Pro is protocol-mixed (Meta 5-shot CoT, Google 0-shot, Qwen/Kimi/DeepSeek thinking-on, Falcon harness).

## Recommended covariate
Primary: MMLU-Pro (vendor/official number, one value per model, with a protocol tag and a thinking-on/off flag); report the fit with and without a protocol-tier fixed effect. Models without MMLU-Pro (OLMo, Ministral, Phi-4-14B, qwen3-14b) either get imputed or are dropped from the capability fit.
Sensitivity: PC1 of {MMLU-Pro, GPQA, IFEval, MMLU} after z-scoring and iterative (PCA/regression) imputation; IFEval is saturated (80-95) and weak as a capability signal, MMLU saturates for the large models. For OLMo, regress MMLU(OLMES) on MMLU-Pro using the Qwen3-8B/32B and Gemma3-27B rows present in both harnesses as bridge points (n=3, weak).
Cheaper alternative if parity matters: run MMLU-Pro ourselves once under one harness (outside this task's no-run scope).

## Caveats / unverified
- Thinking-on vs off changes scores a lot (Qwen3-8B MMLU 80.4 -> 85.4, GPQA 44.6 -> 57.7 in OLMES). Qwen3.5 (>=4B), Kimi K2.5, DeepSeek-R1, OLMo Think, Nemotron are thinking-default; Qwen3 non-2507 rows are given for both modes where available; pick the mode matching our battery runs.
- Ministral 3 GPQA-Diamond rows come from a "Reasoning" table (different checkpoint) and MMLU-Pro/GPQA 14B from an aggregator: both flagged, excluded. Ministral MATH is Maj@1 (not comparable to MATH CoT elsewhere).
- Qwen3 non-2507 rows come from baseline columns of later 2507 cards (Qwen-run); Qwen3-0.6B/14B have no Qwen-run numbers. Qwen3.5-397B GPQA is unlabeled (maybe Diamond). Qwen3.5-FP8 row is a copy.
- Granite 4.2, Gemma 4, Nemotron: vendor only, per-row mode unstated. Llama 3.1/3.3 numbers read from unsloth mirrors of Meta's cards. Gemma 3 MMLU is pretrained-checkpoint (flagged, excluded). Falcon-H1-34B comparison table lacks an explicit instruct label.
- Not found: Llama/OLMo/Granite/Ministral on Epoch or AA; gpt-oss own-card numbers (card page had none).
