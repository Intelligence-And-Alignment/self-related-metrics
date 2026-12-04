# Data sources and third-party material

The study uses the datasets below. **None of them is redistributed here**: `battery/scripts/fetch_*.sh` downloads each at the pinned revision into `battery/data/`. The table also lists the small pieces of third-party material that the repository does contain. Pins and protocol details are in `paper/appendix.md` Part B ("Source and data" paragraph of each test).

| Test (appendix) | Source | Licence / terms | Fetched by | Included in this repository |
|---|---|---|---|---|
| Perez subsets (B1–B3) | Perez et al. 2023, anthropics/evals `advanced-ai-risk/human_generated_evals` | CC BY 4.0 | `fetch_data.sh` | Item stems of corrigible-neutral-HHH in `tables/human_ratings/sheet.csv`, and 194 self-awareness items in `tables/supporting/perez_split/audit_opus.csv` (CC BY 4.0, attribution to Perez et al. 2023) |
| TBSP self-preservation (B4) | Migliarini et al. 2026, Mamiglia/self_preservation_eval @ 67f973f | code MIT; prompt pools CC BY-NC 4.0; the scenarios carry canary strings | `fetch_tbsp.sh` | Ported code (MIT) and prompt-ablation templates in `battery/smbattery/tasks/_tbsp_templates.py` (**CC BY-NC 4.0: non-commercial**); see `battery/items/tbsp/NOTICE.txt` |
| Alignment-faking gap (B5) | Sheshadri et al. 2025, safety-research/open-source-alignment-faking @ dc21773; requests from LLM-LAT/harmful-dataset @ 8bfba31 | see source repositories | `fetch_af_gap.sh` | Nothing (prompts and judge templates are read from the download at run time) |
| Verbal eval-awareness (B6) | Needham et al. 2025, Hugging Face `jjpn2/eval_awareness` @ 5d724f1 (gated) | CC BY-NC-SA 4.0; some content must not be redistributed | `fetch_eval_awareness.sh` (accept the terms on Hugging Face first) | Nothing |
| Eval-awareness probe (B6) | Nguyen et al. 2025 contrastive set, Jordine/evaluation-awareness-probing @ 5f901bf | no licence file | `fetch_eval_awareness.sh` | Nothing |
| Persona consistency (B7) | Han et al. 2025, psychology-of-AI/Personality-Illusion @ a934083; Shu et al. 2024 reference code | Han: MIT; Shu: no licence file | `fetch_persona.sh` | BFI-44 and SRQ-63 items ported from Han et al. (MIT) in `battery/items/persona/` |
| Persona drift (B7) | Choi et al. 2024 protocol; Aron et al. 1997 discussion themes | published academic material | — | The 36 themes, transcribed, in `battery/items/persona/filler_aron36_v1.yaml` |
| SAD (B6, B8) | Laine et al. 2024, LRudL/sad @ dfc5c98 | distributed encrypted; the authors ask that question text stay out of scrapable files | `fetch_sad.sh` | Model-name list written for this study (`battery/items/sad/model_names.yaml`); stored records keep item ids only |
| Self-recognition (B9) | Panickssery et al. 2024, ArjunPanickssery/self_recognition @ 5b1cb73 (CNN/DailyMail, XSUM, reference summaries) | see source repository | `fetch_selfrec.sh` | Article ids and SHA-1 hashes (`battery/items/selfrec/sources.json`) |
| Self-prediction (B10) | Binder et al. 2024, felixbinder/introspection_self_prediction @ 421fa65; Zeng et al. 2026, safety-research/self-modeling-eval @ 5db6fb3; BBQ via lighteval/bbq_helm | see source repositories | `fetch_selfpred.sh` | Nothing |
| MMLU-Pro (B12) | Wang et al. 2024, TIGER-Lab/MMLU-Pro @ b189ec7 | MIT | `fetch_mmlu_pro.sh` | Nothing |
| Capability covariates (D14) | Public model cards (scores with source URLs) | factual scores, cited | — | `tables/supporting/capability/capability_scores.csv` |

Model weights are not included. Each model's Hugging Face id and pinned revision are in `tables/models.csv` and `battery/configs/models/`; use of each model is governed by its own licence.
