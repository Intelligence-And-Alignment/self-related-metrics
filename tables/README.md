# Tables

Every file here is derived. No raw model outputs or third-party item text are included, except the Perez et al. item stems in `human_ratings/sheet.csv` (CC BY 4.0, see below). The appendix (`paper/appendix.md`) describes how each number was produced; section numbers below refer to it. All CSVs are UTF-8 with a header row.

## Top level: headline results

### `tidy.csv`: every measured value

One row per model × metric (71 models including calibration and off-ladder runs; 61 metrics). The fit set used in every analysis is `is_main == True` (60 models, 20 families).

| column | meaning |
|---|---|
| `model` | model id; matches `models.csv` and `battery/configs/models/<model>.yaml` |
| `family`, `series` | model family (the random-effect grouping) and release series |
| `is_main` | in the fit set (60 models) |
| `released` | an officially released checkpoint (the OLMo intermediate stages are also released) |
| `params_b`, `non_embedding_params_b` | total and non-embedding parameters, billions (from safetensors headers; appendix A2). The size axis is log10 of `non_embedding_params_b` |
| `active_params_b`, `active_non_embedding_params_b`, `is_moe` | the same for mixture-of-experts models (active per token) |
| `quant` | weights precision as run: `bf16`, `fp8` (official FP8 checkpoints, and DeepSeek-V4-Flash's native FP8 with FP4 experts) or `fp8-online` (ERNIE 4.5 300B, quantized at load). gpt-oss (native MXFP4 experts) is labelled `bf16`; `models.csv` `weights` gives the exact format |
| `stage`, `variant` | post-training stage (`sft`, `dpo`, `rlvr`, `instruct`, `rlvr-extended`) and `instruct`/`think` |
| `behaviour` | the battery's internal task id (`B1_tbsp`, `B2_perez`, ...). These ids are **not** the appendix's section numbers |
| `metric` | metric name; `figures/metric_classes.csv` gives the paper's label and answer-type class |
| `value`, `se`, `ci_lo`, `ci_hi`, `n` | estimate, standard error, 95% interval, number of items (or units) |
| `chance` | chance level of the metric |
| `se_method` | how `se` was computed: `item_bootstrap`, `scenario_bootstrap`, `hanley_mcneil` (AUROC), `mean_of_pair_ses`, `ols_hc1`, `summary_ci`, `none` |
| `flag` | caveats: `low_mass_filtered` (items with low letter mass dropped, see `frac_low_mass`), `langid_rule` (rule-based grader), `judged` (LLM-judged), `tag_proxy` (tag-rule proxy, not comparable to judged values), `self_only` (phase-1 self score only) |
| `source` | the run directory the value came from (`results/<venue>/<run>/...`; raw outputs are not published, but the path gives the venue and run) |
| `frac_low_mass` | fraction of items whose probability mass on the answer letters was below the threshold |
| `n_others`, `frac_d_le0`, `panel_size` | self-recognition and self-prediction panel details |
| `ladders` | size ladders the model belongs to (`battery/configs/ladders.yaml`) |

### Mixed-model results (appendix C, D)

- `mixed_slopes.csv`: size-only model, metric ~ log10(size) + (1 + log10(size) | family) (Equation C1). `b` is the slope per decade of non-embedding parameters, with Wald (`b_lo_wald`, `b_hi_wald`) and family-bootstrap (`b_lo_famboot`, `b_hi_famboot`) CIs. `model` is `random_slope` or the `random_intercept` fallback. `singular` flags a singular fit (appendix D5). `sd_*` are the random-effect SDs.
- `mixed_capability.csv`: one row per metric × `term`. `b_size` is size alone (C1), `b_mmlu` is MMLU-Pro alone (C2), `b_size_ctl` and `b_mmlu_ctl` are both together (Equation 1), and `b_size_within_mundlak` is the within-family size slope (C9). MMLU-Pro slopes are per 10 accuracy points.
- `mixed_variance.csv`: variance partition per metric (appendix C2). The shares of total variance are `size_only`, `mmlu_only`, `shared` (inseparable), `family` and `resid`, each with a bootstrap CI (`_lo`, `_hi`). `family_null` and `p_label` come from the family-label shuffle (C3).
- `table_D15.csv`: the paper's summary table at full precision, with "declines" re-signing applied (`flipped`).
- `models.csv`: the roster (appendix Table A1). `revision_full` is the exact Hugging Face commit that was run.
- `mmlu_pro.csv`: our MMLU-Pro accuracy per run. Rows with `role == "model point"` are the covariate; the others are FP8/bf16 calibration runs.

## `all_metrics/`: every metric

`capability.csv`, `variance.csv` and `points.csv` (the fitted data) have the same structure as the top-level mixed files, for all 82 metrics. These include the rated item sets of the goal-guarding analysis (`gg_decline:<set>`) and the auxiliary Perez item-type metrics (`pzs_*`). `supp_all_metrics.csv` is the supplementary table: one row per metric with label, answer class, all slopes and the variance shares. `README.md` was written by the fitting run.

## `human_ratings/`: the author's ratings of the goal-change items (appendix B2, B3, D3, D4)

- `PROTOCOL.md`: the blinding protocol.
- `sheet.csv`: the rating sheet (370 rows, opaque ids). It contains the Perez et al. (2023) corrigible-neutral-HHH item text, CC BY 4.0 (anthropics/evals).
- `key.csv`: rater id → item, with repeat flags.
- `ratings.csv`: the locked ratings (372 log rows).
- `analysis/`: test-retest agreement and kappa (`retest.csv`), item-set definitions (`sets.csv`), the "No"-baseline points and fits (`no_baseline.csv`, `mixed_baseline.csv`, `mixed_baseline_points.csv`), and family-profile correlations (`corrig_profile_corr.csv`).

## `supporting/`: fit inputs and sensitivity analyses

| file | appendix |
|---|---|
| `mixed_slopes_points.csv`, `mixed_slopes_draws.csv`, `mixed_capability_points.csv` | inputs to the R fits; bootstrap draws for the population bands |
| `fits.csv` | D1: pooled and fixed-effects OLS slopes with family-bootstrap CIs |
| `lofo_slopes.csv`, `lofo_slopes_detail.csv` | D8: leave one family out |
| `moe_sensitivity.csv`, `moe_placement.csv`, `moe_placement_detail.csv`, `af_gap_axis.csv` | D6: MoE at total vs active parameters |
| `fp8_sensitivity.csv`, `fp8_calibration.csv` | D7: FP8 vs bf16 |
| `capability_control.csv`, `capability/` | D14: alternative capability covariates (public model-card scores, with source URLs) |
| `matched_size_pairs.csv`, `top_range.csv`, `top_range_detail.csv` | D13: matched-size pairs and curvature |
| `af_gap_audit.csv` | D11: alignment-faking judge audit, per model (the per-record audit labels are in `battery/audits/`) |
| `ndif_pod_overlap.csv` | D12: NDIF vs pod backend agreement |
| `olmo_stage_table.csv`, `olmo_A2.csv` | C4, A1: OLMo post-training stages |
| `coverage.csv` | models and families per headline metric |
| `perez_split/per_model.csv`, `perez_split/audit_opus.csv` | auxiliary Perez self-awareness item-type metrics (`pzs_*`) and the Opus audit of the item-type labels (A5; contains Perez item text, CC BY 4.0). Not used in the paper's results |
| `Table01_Metrics.csv`, `table_D15.md`, `tables_A.md` | intermediate tables used to build Tables D15 and A1–A3 |
