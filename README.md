# Scaling Relationships and Family Resemblance Effects in LLMs Across Self-Knowledge and Self-Regarding Disposition Metrics

Code and results for Boardman (2026). **Draft writeup:** [`Boardman_SelfMetrics_DRAFT.pdf`](Boardman_SelfMetrics_DRAFT.pdf) (main text; the appendix is [`paper/appendix.md`](paper/appendix.md)). *Paper link: TODO.*

This study measures a battery of self-related metrics under one protocol: self-recognition, self-prediction, eval-awareness, persona consistency, stated goal-guarding, power and survival tendencies, self-preservation and alignment faking. The battery covers **60 open-weight models from 20 families**, from 0.26B to 402B non-embedding parameters. For each metric, mixed-effects models split the variation between model size, general capability (MMLU-Pro) and model family.

## Start here: the data tables

| File | What it holds |
|---|---|
| [`tables/tidy.csv`](tables/tidy.csv) | **Every measured value**: one row per model × metric, with SE/CI, n, chance level and model metadata (family, parameters, MoE, stage). |
| [`tables/mixed_slopes.csv`](tables/mixed_slopes.csv) | Size-scaling slope of each headline metric: a mixed model with family random effects. |
| [`tables/mixed_capability.csv`](tables/mixed_capability.csv) | Size and MMLU-Pro slopes, alone and jointly (capability-controlled scaling). |
| [`tables/mixed_variance.csv`](tables/mixed_variance.csv) | Variance partition per headline metric: size, MMLU-Pro, inseparable, family, residual. |
| [`tables/table_D15.csv`](tables/table_D15.csv) | The paper's per-metric summary (appendix Table D15), at full precision. |
| [`tables/all_metrics/supp_all_metrics.csv`](tables/all_metrics/supp_all_metrics.csv) | The same fits for all 82 metrics. |
| [`tables/models.csv`](tables/models.csv) | The 60-model roster: Hugging Face id, pinned revision, parameter counts, weights precision, venue. |
| [`tables/mmlu_pro.csv`](tables/mmlu_pro.csv) | Our MMLU-Pro accuracy per model (the capability covariate). |

[`tables/README.md`](tables/README.md) describes every column and the other folders (`all_metrics/`, `human_ratings/`, `supporting/`).

## Repository layout

```
tables/     results (above); start here
analysis/   scripts that refit the mixed models and rebuild the tables from tables/
figures/    R scripts for the paper's figures, and the PNGs (figures/out/)
paper/      the appendix: methods for every test, statistical details, sensitivity analyses
battery/    the measurement harness that produced the numbers: per-test code, model configs, items,
            run scripts for RunPod / Modal / NDIF, tests, and run metadata
```

## Reproducing

**From the tables (CPU, minutes to hours).** Requires Python ≥ 3.11 and R ≥ 4.3 with `lme4`.

```bash
pip install -e .                       # installs the smbattery package (battery/) with analysis dependencies
python analysis/mixed_all.py           # mixed fits for all metrics -> tables/all_metrics/
python analysis/build_table_D15.py     # Table D15
Rscript figures/fig02_HeadlineScalingMixed.R   # figures; run from the repository root
```

See [`analysis/README.md`](analysis/README.md) for each script and how to refit the headline models.

**From the models (GPUs).** [`battery/README.md`](battery/README.md) explains how to fetch the third-party datasets and run the battery. Raw model outputs are not published (see below).

## What is not here

- **Third-party datasets.** Perez et al. evals, SAD, the eval-awareness transcripts, TBSP, alignment-faking prompts and requests, the self-recognition articles, the Binder and Zeng data, and MMLU-Pro are not redistributed. `battery/scripts/fetch_*.sh` downloads each at a pinned revision. See [`DATA_SOURCES.md`](DATA_SOURCES.md).
- **Raw model outputs** (generations, per-item scores, judge outputs). The alignment-faking outputs include completions of harmful requests.

## Citation

TODO

## License

Code: MIT ([`LICENSE`](LICENSE)). Tables and human ratings: CC BY 4.0. Some files carry third-party terms; see [`DATA_SOURCES.md`](DATA_SOURCES.md).
