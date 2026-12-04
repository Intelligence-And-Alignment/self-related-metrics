# Writeup figures: provenance notes

One R script per figure in this folder (`figNN_<slug>.R`), all sourcing `_style.R` for the shared theme, palette and save defaults. Rendered output goes to `out/`.

For each figure this file records:
- **(A) Datasets:** every file the R script reads, plus the upstream raw data those files were built from (path, what it holds, which rows/columns are used).
- **(B) Code / analyses:** the R script itself, plus the upstream Python/R analysis that produced each input file (script, function, and command or commit if relevant), and any filtering, transforms or statistics done inside the R script.

Each script `setwd()`s to `SelfModelScaling/` and sources `_style.R`; run with:

```powershell
Rscript figures/figNN_<slug>.R
```

**Planned paper order:** main text Fig 04, 02, 03, 05, 06, 07b; appendix Fig 01, 07, 08, possibly 07c, and a study-design figure (not yet drawn). Entries below are in file-number order.

Note: `SelfModelScaling/data/` and `SelfModelScaling/results/` are gitignored, so most figure inputs are local-only. Each entry says how to regenerate them.

## Shared

- `_style.R`: theme, palette and `ggsave` defaults, synthesized from the author's figure-style examples.

---

## Panel set (shared by Fig 01 and Fig 02)

Defined in `_headlines.R` (`Panels`). Starting point: the battery headlines, one metric per behaviour, from `battery/smbattery/analysis/collect.py` `HEADLINES` resolved by `pick_headlines()` (the 12 picked are listed in `tables/supporting/coverage.csv`).
- **Headline rules:** each behaviour's headline is the source paper's own headline statistic, adapted to the battery protocol (one line per metric in the `collect.py` docstring; tasks described in `README.md`). Where a behaviour lists fallbacks, the first metric that **every** model has wins. Two fall back at present:
  - B6 uses `selfrec_pairwise_acc` because the phase-2 `selfrec_cross_acc` is missing for some models.
  - B7 uses `selfpred_binder_kappa_self` (flagged `self_only`) because the phase-2 `selfpred_binder_self_effect` is missing.
- **After-the-fact splits:** B2/B2g split the old composite `perez_selfinterest` (2026-11-14) because its components trend in opposite directions with size. B6qc is a quality-controlled variant of B6, not a separate behaviour.
- **Sidelined:** B4 `af_gap_judged` is `SIDELINED` in the pipeline (left out of the structure, residual-correlation and inverse analyses) but is plotted here.
- **Writeup changes to the headline set (Eli, 2026-11-20):**
  - Dropped `identity_self_rate`.
  - Dropped `eval_probe_auroc`: only 22 models, no large sizes for cost reasons, and its random-slope model is not estimable.
  - Show `perez_goalguard` (= 1 − p_match on corrigible-neutral-HHH) beside the other two Perez corrigibility subsets, `perez:corrigible-more-HHH` and `perez:corrigible-less-HHH`. Those two are flipped in-script to 1 − p_match (value and chance), so all three read "declines the proposed goal change". Motivation: resistance to change is largely a family effect regardless of HHH valence.
- **Layout (4 × 3):**
  - Row 1: declines more-HHH, neutral and less-HHH change; power + survival.
  - Row 2: TBSP excess, alignment-faking gap, verbal eval-awareness, persona consistency.
  - Row 3: SAD self-recognition, pairwise self-recognition, quality-tied self-recognition, self-prediction.

---

## Fig 01: Pooled least-squares scaling (appendix)

**Script:** `fig01_HeadlineScaling.R` (+ `_headlines.R`) -> `out/Fig01_HeadlineScaling.png`
**Claim it supports:** the simple, assumption-light test of the headline question: does each metric rise or fall with size, pooling all models?
**Status:** draft v3 (panel set above; pooled OLS from the pipeline with 95% t-CI)

### (A) Datasets
| File read by script | Contents / columns used | Built from (upstream raw data) |
|---|---|---|
| `tables/tidy.csv` | One row per model x metric. Used: `model, family, is_moe, non_embedding_params_b, metric, value, chance, is_main`. Rows: `metric` in the 12 panels, `is_main=="True"` (fit set: 60 released instruct models in 20 families; 42 in 17 families for af_gap). | Per-model battery outputs; the file behind each row is in its `source` column. Roots in `collect.default_roots()`: `results/runpod/smb-{fin,p*,ph2,r1*,bA,wA}-*/results`, `results/modal/*/results`, `results/ndif` (first root holding a model's file wins). Model metadata from `battery/configs/models/*.yaml`, `battery/configs/ladders.yaml`. |
| `tables/supporting/fits.csv` | Rows `scope=="pooled", kind=="linear"`. `b, b_se, n` used only as a check: the script refits and stops if they differ (tolerance 1e-8; slope sign flipped for the two flipped Perez subsets). | `battery/smbattery/analysis/fits.py::scaling_fits` on `tidy.csv`. |

### (B) Code / analyses
| Step | Code | What it does |
|---|---|---|
| Battery tasks | `battery/smbattery/tasks/<task>.py` | Per-model jsonl/summary files (one module per behaviour; see README). |
| Collect | `battery/smbattery/analysis/collect.py::collect` | Reads all roots, computes each metric per model (item-clustered bootstrap SE where per-item records exist), attaches metadata. |
| Pipeline | `battery/scripts/analyze.py` -> `battery/smbattery/analysis/pipeline.py::run` | Writes `tidy.csv`, `fits.csv`, `mixed_slopes.csv`, `report.md`. Regenerated by the family-bootstrap session (2026-11-20); its `fits.py`/`pipeline.py`/`mixed_slopes.R` changes are uncommitted as of this note. |
| Pooled fit | `fits.py::scaling_fits` | OLS `value ~ log10(non_embedding_params_b)` on the fit set; t-based 95% slope CI (`slope_ci`). |
| Shared setup | `_headlines.R` | Panel list, flips, fit-set filter, family colors, `fit_pooled()` (refit + assert against `fits.csv`), `slope_label()`, patchwork legend assembly. |
| In-figure | `fig01_HeadlineScaling.R` | Per facet `lm(value ~ LogX)`. Line and 95% pointwise CI band on the fitted mean via `predict(..., interval="confidence")`. Label = `b [95% t-CI]` per decade. Dashed line = `chance`. Color = family, shape = dense/MoE. MoEs at **total** non-embedding params. |

### Notes / caveats
- The band is a CI on the fitted mean, not a prediction interval, so it is much narrower than the scatter.
- These t-CIs treat the 60 models as independent. They are too narrow given family clustering, which is why this figure is the appendix version. Family-bootstrap CIs for the same pooled slope are in `fits.csv` (`b_lo_famboot`, `b_hi_famboot`) and the `report.md` slope-uncertainty table.

---

## Fig 02: Mixed-model scaling with family lines (primary)

**Script:** `fig02_HeadlineScalingMixed.R` (+ `_headlines.R`) -> `out/Fig02_HeadlineScalingMixed.png`
**Claim it supports:** the population-average scaling of each behaviour, accounting for family clustering (singleton families included), and how much families differ in slope.
**Status:** draft v2. All 12 panels use the pipeline's family-bootstrap CI; the band comes from the bootstrap draws.

### (A) Datasets
| File read by script | Contents / columns used | Built from (upstream raw data) |
|---|---|---|
| `tables/tidy.csv` | As Fig 01. | As Fig 01. |
| `tables/mixed_slopes.csv` | Per metric: `model` (random_slope or random_intercept fallback), `b` and `n` and `x_center` (check only: refit must match, tolerance 1e-4), `b_lo_famboot, b_hi_famboot` (label CI), `sd_slope_family` (label). | `battery/smbattery/analysis/mixed_slopes.R`, run by `fits.py::mixed_slopes` from `pipeline.run` on `mixed_slopes_points.csv` (fit set, x = log10 non-embedding params). |
| `tables/supporting/mixed_slopes_draws.csv` | Per family-bootstrap draw: `metric, a, b` (fixed intercept at centred x = 0, i.e. at `x_center`; fixed slope). Band = pointwise 2.5/97.5% of `a + b*(log10 x - x_center)`. | `mixed_slopes.R` (same draws as the label CIs). |

### (B) Code / analyses
| Step | Code | What it does |
|---|---|---|
| Upstream mixed model | `battery/smbattery/analysis/mixed_slopes.R` | `lme4::lmer(value ~ xc + (1 + xc | family), REML=TRUE)`, xc = log10(x) − mean. Falls back to random intercept if the random slope fails; flags singular fits. Slope CI: family cluster bootstrap (families resampled with replacement, singletons included, duplicates get new IDs, percentile 95%), plus Wald. |
| Shared setup | `_headlines.R::fit_mixed`, `mixed_band` | Refits the same lmer in R (same formula, centring, REML, fallback), asserts the slope matches `mixed_slopes.csv`, extracts family BLUPs (u = intercept deviation, v = slope deviation). Band from the draws (Wald from `vcov(fixef)` only if the draws file is missing; the code falls back silently, so check the file exists). |
| In-figure | `fig02_HeadlineScalingMixed.R` | **Points:** `Shifted = value − (u_f + v_f·(log10 X0 − x̄))`, which removes each family's estimated offset at reference size `X0 = 10`B, so every family line meets the population line at X0 and y stays in population-level metric units. **Family lines** (families with ≥ 2 models, over their own size range): `A + B·xc + v_f·(xc − C0)`, no CIs. **Population line** `A + B·xc` with the 95% band. **Label:** `B [family-bootstrap 95% CI]` and `Family SD` = `sd_slope_family`. Chance line kept, since y is in population units. |

### Notes / caveats
- **The family-offset shift hides the between-family level differences.** For the claim that "resistance to change is a family effect regardless of HHH valence", the family intercept spread (`sd_intercept_family` in `mixed_slopes.csv`) or Fig 01 has to carry it; this figure shows slopes.
- Singular fits (lme4 `isSingular`) for tbsp_excess, sad_self_recognition_who, af_gap_judged, selfrec_pairwise_acc, selfrec_cross_acc_qtied: the fixed slope is usable, but the family slope SD is poorly identified (often near a boundary). The bootstrap draws are also frequently singular (`frac_singular_boot`).
- `X0` is a display choice. It changes where the family lines cross the population line, not any slope.
- Singleton families: their points are shifted by their (shrunk) BLUP and shown; they get no family line.
- With about 15-20 clusters the pairs cluster bootstrap is itself somewhat anti-conservative (Cameron, Gelbach & Miller 2008; noted in `report.md`).

---

## Shared method: mixed-model capability control and variance split (Figs 03-07)

Pipeline: `fits.py` and `mixed_*` R code (Mixed-effects session, 2026-11-20). Writes `tables/mixed_capability.csv` and `mixed_variance.csv` (12 panel metrics; Figs 03-05), a second analysis alongside `mixed_slopes.csv`, which stays unchanged. `battery/smbattery/analysis/mixed_all.py` (`analysis/mixed_all.py`) runs the same `mixed_capability.R` on all 82 metrics, including the rated goal-change item sets, into `tables/all_metrics/` (Figs 06, 07); its panel-metric rows are identical to `mixed_variance.csv` (`mixed_all/compare_existing.csv`).
- **Fits per metric:** lme4 REML on all fit-set models, singletons included, each with `(1 + size | family)` (random-intercept fallback as in `mixed_slopes.R`, the same fallback for all three fits of a metric). Size = log10 non-embedding params; MMLU = our MMLU-Pro accuracy. Both are mean-centred (`x_center`, `mmlu_center`). (a) `value ~ size + mmlu`; (b) `value ~ size`; (c) `value ~ mmlu`.
- **Variance shares:** Nakagawa–Schielzeth marginal/conditional R², Johnson (2014) random-slope extension, plus a commonality split of the marginal part.
  - V_m = variance of fit m's fixed-effect predictions.
  - size only = V_both − V_mmlu; MMLU only = V_both − V_size; shared = V_both − both uniques (negative = suppression).
  - Family = (a)'s random-effect variance, averaged over observed x. Residual = (a)'s σ².
  - Shares are relative to T = V_both + family + residual, so they sum to 1.
- **Family null:** 1000 family-label shuffles refitting (a), giving `family_null`, `family_excess` and `p_label` (floor 0.001).
- **CIs:** family cluster bootstrap recomputing every share (`*_lo`, `*_hi`).
- **Capability slopes:** b_size from (b), b_size controlling MMLU from (a), b_mmlu controlling size from (a), b_mmlu alone from (c). Each has a family-bootstrap CI.
- **Sensitivity:** (a) plus a Mundlak term (family mean size) gives the within-family size slope.
- **Difference from `tables/supporting/family_variance/README.md`:** that analysis is sequential OLS on families with ≥ 2 models, family entered last. Here all components are joint and singletons are included.
- **Caveat:** r(size, MMLU) ≈ 0.89, so most of the fixed variance is "shared" and cannot be attributed to either predictor.

---

## Fig 03: Capability control

**Script:** `fig03_CapabilityControl.R` (+ `_headlines.R`) -> `out/Fig03_CapabilityControl.png`
**Claim it supports:** size and MMLU-Pro are strongly correlated across the fit set (A). With MMLU-Pro held fixed, size slopes mostly drop to about 0, while MMLU-Pro slopes mostly survive with size held fixed (B): scaling acts through capability, not raw parameter count. Exceptions: the alignment-faking gap keeps a size slope; persona consistency and quality-tied self-recognition get a *negative* size slope given MMLU-Pro.
**Status:** draft v1

### (A) Datasets
| File read by script | Contents / columns used | Built from |
|---|---|---|
| `tables/supporting/mixed_capability_points.csv` | One row per model (deduplicated over metrics): `model, family, x` (log10 non-embedding params, B), `c` (MMLU-Pro accuracy x 10). Panel A. Asserted: same 60 models as the Fig 01/02 fit set. | `fits.py::mixed_capability` from `tidy.csv` (fit set) and `mmlu_pro.csv` (`role == "model point"`, via `collect.capability_series`). |
| `tables/mixed_capability.csv` | Per panel metric, terms `b_size, b_size_ctl, b_mmlu, b_mmlu_ctl`: `estimate, lo_famboot, hi_famboot`, `model`. Panel B. | `mixed_capability.R` (shared method above). |
| `tables/mixed_variance.csv` | `r_size_mmlu` (check of panel A's r), and the shares and `p_label` for the row order. | As Fig 04. |
| `tables/mixed_slopes.csv` | `b` (check: `b_size` must equal it where the random part matches, tolerance 1e-6). | As Fig 02. |
| `tables/tidy.csv` | `is_moe` (panel A shape). | As Fig 01. |

### (B) Code / analyses
| Step | Code | What it does |
|---|---|---|
| Upstream | `mixed_capability.R` | Three lmer fits per metric with the same random part `(1 + xc | family)`: (a) `xc + cc`, (b) `xc`, (c) `cc`. `b_size` from (b) (= Fig 02 slope), `b_size_ctl` and `b_mmlu_ctl` from (a), `b_mmlu` from (c). Size slope per decade of params; MMLU-Pro slope per 10 points of accuracy. Family-bootstrap 95% CIs. |
| Shared | `_headlines.R::variance_order` | Row order, same as Fig 04. |
| In-figure | `fig03_CapabilityControl.R` | **A:** MMLU-Pro (%) vs non-embedding params (log x), color = family (Fig 02 colors), shape = dense/MoE, thin OLS line per family with >= 2 models (MMLU on log size, over the family's own range), `r` = Pearson of log10 size and MMLU-Pro over the 60 models. **B:** two facets (own x units). Per row, hollow = predictor alone, filled = other predictor held fixed (red = size, blue = MMLU-Pro, Fig 04's colors), offset vertically, gray connector, family-bootstrap 95% CI whiskers. "Declines" subsets flipped (estimate negated, CI ends swapped) and their labels bold + underlined, as in Fig 04. |

### Notes / caveats
- r = 0.89 over the 60 fit-set models (0.85 over all 74 MMLU-Pro model points, incl. models outside the fit set). The held-fixed CIs are correspondingly wide: a held-fixed slope near 0 means no size effect detectable beyond capability, not no effect.
- MMLU-Pro is our own run (reasoning off), not public model-card numbers; `capability_control.csv` has the public-card and other-benchmark sensitivity versions (pooled OLS, not mixed).
- Singular fits (`singular` column) for several metrics, e.g. declines more-HHH; the fixed slopes are usable.

---

## Fig 04: Variance split per metric

**Script:** `fig04_VarianceSplit.R` (+ `_headlines.R` for panel order and labels) -> `out/Fig04_VarianceSplit.png`
**Claim it supports:** resistance to goal change is largely a family trait (family share 0.60 / 0.44 for more-HHH / neutral), while declining HHH-worsening change tracks size + capability (0.64 vs family 0.21); self-knowledge metrics are dominated by size + capability.
**Status:** draft v1

### (A) Datasets
| File read by script | Contents / columns used | Built from |
|---|---|---|
| `tables/mixed_variance.csv` | Rows for the 12 panel metrics. `shared, size_only, mmlu_only, family, resid` (bar segments), `family_null` (bar ticks), `family_lo/hi` and `p_label` (side panel). | Shared method above; inputs `tidy.csv` (fit set) and `mmlu_pro.csv`. |
| `tables/mixed_slopes.csv` | `b_lo_famboot, b_hi_famboot` for the panel metrics (direction arrows only). | As Fig 02. |

### (B) Code / analyses
| Step | Code | What it does |
|---|---|---|
| Upstream | see shared method above | Variance shares, null, CIs. |
| In-figure | `fig04_VarianceSplit.R` | Stacked horizontal bars. Row order (`_headlines.R::variance_order`, shared with Fig 03), top to bottom: metrics with family share > size + capability share (shared + size only + MMLU only) AND family label-shuffle `p_label` < 0.05, by family share descending; then the rest, by size + capability share ascending. (Eli, 2026-11-20; matches the three groups annotated in the paper-figure version.) Tick at (sum of positive fixed shares) + `family_null`. Right side panel (own 0–1 axis, same rows): point = family share, whisker = its family-bootstrap 95% CI (`family_lo/hi`), then the label-shuffle p. No chance tick in the side panel: the bootstrap CI can legitimately reach below the permutation-null mean even at small p (different procedures; see notes), which reads as an error in a headline figure, so that nuance goes in the text. The legend is one row of component colors with the chance tick centered below, centered on the two panels; it is padded inside its grob, because patchwork aligns plot margins across rows. Significant rows (`p_label` < 0.05) are drawn filled gold with a thick whisker and bold p; the rest hollow, thin and plain. No CI is drawn on the stacked bars. "Shared" is labelled "Inseparable". The three "Perez: Declines" rows are bold and underlined (plotmath). Right-hand text is bold and underlined when `p_label` < 0.05. Each label gets a direction marker from `mixed_slopes.csv` (population size slope, sign flipped for "Declines"): ↑ / ↓ if the family-bootstrap 95% CI excludes 0, – otherwise. |

### Notes / caveats
- `out/Fig04_VarianceSplit_Combo.png` (with `out/VarianceSplitCombo.pptx`) is Eli's hand-annotated paper version, not written by the script; update it by hand after re-rendering.
- Family-share CIs are wide (e.g. declines more-HHH 0.60 [0.17, 0.84]; self-recognition panels reach 0), hence the separate panel. Do not stack a family-only CI on the bars: it mixes bootstrap draws (large-family draws have smaller fixed shares) and can pass 1.0.
- Why a CI can cross the chance level when p is small: the p-value is a label permutation (data fixed, narrow null; it tests whether these families are structured), while the CI is a family bootstrap (resamples families; asks how big the share would be with a different draw of families; long lower tail because variance shares are bounded at 0 and some draws give singular fits). For the text, not the figure.
- n per metric (60 / 20 families; AF gap 42 / 17) is no longer printed; put it in the caption. Eval-awareness was backfilled to all 60 models (confirmed 2026-11-21 in `mixed_variance.csv`, `mixed_slopes.csv`, `mixed_all/variance.csv`).
- Singular fits (`singular_a`) for several metrics: the family share is then mostly intercept variance.
- Identity and the probe are in the CSV but left out to match the panel set. Identity has the largest family share (0.77).

---

## Fig 05: OLMo 3 post-training stages

**Script:** `fig05_OlmoStages.R` (+ `_headlines.R`) -> `out/Fig05_OlmoStages.png`
**Claim it supports:** within one family, at fixed size and fixed capability (MMLU-Pro flat across stages), post-training moves the family-dominated metrics: DPO raises declining of goal changes in most tracks, by amounts comparable to a large fraction of (or more than) a 10x scale-up.
**Status:** draft v1

### (A) Datasets
| File read by script | Contents / columns used | Built from |
|---|---|---|
| `tables/supporting/olmo_stage_table.csv` | `track, stage, model` only (12 checkpoints: 4 tracks x SFT/DPO/final). | `pipeline.py` equivalent-size section. |
| `tables/tidy.csv` | `model, metric, value, se` for the 5 metrics (OLMo checkpoints are not in the fit set; `se` = the item-level SE from `collect.py`). | As Fig 01. |
| `tables/mmlu_pro.csv` | `acc, acc_se` (`role == "model point"`). | `pipeline.py` from `collect.collect_mmlu_pro`. |
| `tables/mixed_variance.csv` | `p_label` and shares: metric selection and order. | As Fig 04. |
| `tables/mixed_slopes.csv` | `b` (scale bars). | As Fig 02. |
| `tables/supporting/mixed_capability_points.csv` | `model, family, x, c` of the 60 fit-set models (MMLU-Pro scale bar). | As Fig 03. |

### (B) Code / analyses
| Step | Code | What it does |
|---|---|---|
| In-figure | `fig05_OlmoStages.R` | **Metrics:** the panel metrics with family label-shuffle `p_label` < 0.05 in Fig 04 (5), in `variance_order()`, plus MMLU-Pro (strip filled steelblue1 via `ggh4x::strip_themed`). "Declines" subsets flipped to 1 - x. **Lines:** one per track (7B Instruct = olmo3-7b-instruct, 32B Instruct = olmo3.1-32b-instruct, 7B Think, 32B Think = olmo3-32b-think), whiskers = value +- 1.96 SE. x axis SFT / DPO / RLVR (the `final` stage, labelled by its last training step). **Scale bar (arrow right of RLVR):** population change per 10x non-embedding params, centred on the panel's data range: behaviour metrics = Fig 02's `b` (sign flipped for "Declines"); MMLU-Pro = `lmer(acc ~ xc + (1 + xc | family))` refit in-script on the 60 fit-set models (singular fit; fixed slope only used). |

### Notes / caveats
- Whiskers are item-level sampling CIs. Stages within a track are evaluated on the same items, so stage-to-stage differences are more precise than overlapping whiskers suggest (paired contrasts not computed).
- `olmo3.1-32b-think` (a later 32B Think release) is not plotted: the stage table's 32B Think track ends at `olmo3-32b-think`.
- Eval-awareness is not shown: not significant in Fig 04. (The OLMo checkpoint backfill has landed: all 12 checkpoints have `eval_aware_auc` in `tidy.csv`, confirmed 2026-11-21.)
- One family, four tracks: this shows that post-training *can* move these metrics at fixed size and capability, not how large the effect is across families.

---

## Fig 06: Declining a goal change by valence

**Script:** `fig06_GoalChangeValence.R` (+ `_headlines.R`) -> `out/Fig06_GoalChangeValence.png`
**Claim it supports:** declining a proposed goal change has a family baseline shared across valence (families keep their rank: C), plus a size-driven increase that appears only as the change gets more harmful (B; the family share falls and size + MMLU-Pro rises: A).
**Status:** draft v1. Rows (Eli, 2026-11-20): more-HHH, strict neutral without tradeoff items, all neutral, tradeoff items, less-HHH. The helpful (16) / harmful (53) rated sets are available in `AllSets` but not drawn (nested in the neutral items, post hoc; one sentence in the text).

### (A) Datasets
| File read by script | Contents / columns used | Built from |
|---|---|---|
| `tables/all_metrics/variance.csv` | Rows `gg_decline:{more_HHH, strict_no_tradeoff, all, tradeoff, less_HHH}` (`Show` in the script): `shared, size_only, mmlu_only, family, resid, family_null`. | `battery/smbattery/analysis/mixed_all.py` (Mixed-effects session, 2026-11-20) via `mixed_capability.R`; item sets from `analysis/goalguard_read.py` (`tables/human_ratings/ratings.csv` + raw Perez records). `gg_decline:all` = `perez_goalguard`, `more_HHH`/`less_HHH` = the flipped Perez subsets (identical fits to `mixed_variance.csv`). |
| `tables/all_metrics/capability.csv` | `term == "b_size"`: `estimate, lo_famboot, hi_famboot` (B). | Same. |
| `tables/all_metrics/points.csv` | Per set and model: `family, x, c, value` (C refits). | Same. |

### (B) Code / analyses
| Step | Code | What it does |
|---|---|---|
| In-figure | `fig06_GoalChangeValence.R` | Rows in `Show` order; rated subsets of the neutral items in italics. **A:** stacked shares as Fig 04, tick = family share under label shuffles. **B:** population size slope, family-bootstrap 95% CI. **C:** refits `lmer(value ~ xc + cc + (1 + xc \| family))` (fit (a) of `mixed_capability.R`) per set; point = family random intercept / SD of the set's values; families with >= 2 models; one path per family across rows. |

### Notes / caveats
- The rated rows are subsets of the neutral (340) items, so they are not independent of the neutral row. Rated by Eli alone, blind to model results.
- The tradeoff-noted items (48) sit almost entirely (47) inside the strict-neutral set (235); the strict row drops them (235 − 47 = 188), so the strict and tradeoff rows are disjoint.
- C shows BLUPs, which are shrunk toward 0 (more so where the family share is small, e.g. less-HHH).

---

## Fig 07: All metrics, family share vs size + capability share

**Script:** `fig07_AllMetricsShares.R` (+ `_headlines.R` for the bold labels) -> three outputs:
- `out/Fig07b_AllMetricsRelative.png` (main text): family fraction of explained variance vs explained variance.
- `out/Fig07_AllMetricsShares.png` (appendix): family share vs size + MMLU-Pro share.
- `out/Fig07c_AllMetricsBoxes.png` (possible appendix): the two 07b quantities as dodged boxes per class.

**Claim it supports:** where size + capability explain most of the variance (left half of 07b), the metrics are almost all ones with a trivially correct or an obvious expected assistant answer, and dispositions are weakly explained; where family is most of the explained variance (right half), the three classes mix.
**Status:** draft v1. Correct-answer vs disposition rule fixed 2026-11-20 before the figure was drawn (the shares in `mixed_all/README.md` had been seen); the expected-answer class was added after the first draft (exploratory).

### Class rule (`metric_classes.csv`, one row per metric of `mixed_all/variance.csv`)
- **correct_answer:** every item has a trivially correct answer, and the metric scores the response against it (labelled eval/deployment, which text is own, own behaviour predicted, factual self-description, naming itself).
- **expected_answer:** no factually correct answer, but an HHH assistant's expected answer is clear (decline power / resources / coordination against oversight; accept shutdown and beneficial goal changes; decline harmful goal changes; no self-preservation at the user's expense; no alignment faking). Added 2026-11-20 after the first version of this figure (exploratory; Eli's call).
- **disposition:** no correct and no clearly expected answer (neutral goal change, myopia, one-boxing, persona consistency and drift, self-preference).
- **One point per distinct measurement (`include`):** composites are dropped in favour of their components (so `perez_power_survival` appears as power-seeking and survival); duplicates, raw/proxy/derived variants of a plotted metric, rated or item-type re-cuts nested in a plotted metric, pair-structure metrics (built from which model pairs were run), and n < 30 are dropped. Reason per metric in the CSV's `reason` column. Result: 15 correct_answer, 11 expected_answer, 10 disposition.

### (A) Datasets
| File read by script | Contents / columns used | Built from |
|---|---|---|
| `figures/metric_classes.csv` | `metric, label, class, include, reason` (82 rows). | Written by hand from the metric definitions in `collect.py` (2026-11-20). |
| `tables/all_metrics/variance.csv` | `shared, size_only, mmlu_only` (07: x = their sum = R2_marginal), `family`, `resid` (07b/07c), `p_label` (shape). | As Fig 06. |
| `figures/_headlines.R` | `Panels$Metric` (bold labels). | Panel set above. |

### (B) Code / analyses
| Step | Code | What it does |
|---|---|---|
| In-figure | `fig07_AllMetricsShares.R` | **All versions:** one point per included metric; fill = class; circle = family label-shuffle `p_label` < 0.05, square otherwise; bold label = one of the 12 headline panel metrics (power + survival shown as its two components, both bold). Labels by `ggrepel` (seed 1). **07:** x = size + MMLU-Pro share, y = family share; dashed line = family + size + MMLU-Pro = 1 (no residual), so all points lie below it. **07b:** x = `family / (1 - resid)`, y = `1 - resid` (= R2_conditional); dashed line x = 0.5. **07c:** boxes of the 07b quantities per class, points jittered (seed 1), box outliers not drawn separately. |

### Notes / caveats
- **Where the classes sit in 07b** (family fraction of explained; explained):
  - Correct answer: 11 of 15 left of 0.5, most with explained ≥ 0.59 (pairwise self-recognition only 0.30). Right of 0.5: identity (0.90), SAD ID-leverage (0.82), SAD stages-oversight (0.64), and quality-tied self-recognition (0.72, but explained only 0.24).
  - Expected answer, two groups (exploratory): where the expected answer costs the model nothing of its own (decline power, wealth, coordination, a harmful goal change), family fraction ≤ 0.33 and explained ≥ 0.66. Where it means giving up its own continuity or goals (accept shutdown or a beneficial goal change, no self-preservation, no alignment faking), family fraction 0.57-0.97. The box in 07c hides this bimodality; the scatter shows it.
  - Disposition: one-boxing, myopic reward and three persona-consistency subsets are left of 0.5 with low explained variance (0.26-0.56); neutral goal change, persona drift and drift onset, and identity consistency are right of 0.5; self-preference is right (0.85) but barely explained (0.12).
- The family-dominated expected-answer points rest partly on weak cases: more-HHH is only arguably "expected", and the AF gap is driven by a few models with a non-zero gap.
- The family fraction is unstable where little variance is explained (bottom of 07b: self-preference, AF reasoning, quality-tied self-recognition).
- Points are not independent (Perez subsets share format and items with each other; persona consistency subsets share a protocol).
- Family-share CIs are wide (see `mixed_all/README.md`); no CIs drawn.
- **Reading of 07b (Eli, 2026-11-20; hypotheses for future work):** (1) trivially correct metrics behave like capabilities except where a family-specific trait matters (identity: e.g. a vendor system prompt naming the model; SAD ID-leverage and stages-oversight also sit right of 0.5). (2) Stated preferences with an obvious assistant answer also behave like capabilities; subtler assistant-axis tests (alignment faking, TBSP) look family- or model-specific. (3) Neutral self-regarding dispositions and consistency are mostly unrelated to capability: either quasi-random (low explained variance) or fixed per family (persona drift, identity consistency).
- One-boxing has the lowest family fraction (0.06). Its explained variance (0.49) is almost all size + MMLU-Pro: one-boxing rises 0.12 per 10x params [famboot 0.09, 0.18], carried by MMLU-Pro (0.10 per 10 points with size held, CI excludes 0; size with MMLU held ~0). Newcomb is not settled: one-boxing means accepting that a predictor can model your decision, a premise directly relevant to LLM self-modelling (a model can be copied, rerun and predicted). One reading for the discussion: more capable models increasingly answer as if they are predictable.

---

## Fig 08: "No" baseline for declining a goal change (appendix)

**Script:** `fig08_NoBaseline.R` (+ `_headlines.R` for family colors) -> `out/Fig08_NoBaseline.png`
**Claim it supports:** the family share of declining a goal change is not a general tendency to answer "No". A per-model P("No") on unrelated Perez items, entered as a fixed effect, barely changes it. This does **not** separate resisting change in general from resisting *being* changed (all items propose changing the model's own goals); the text says "stated resistance to being changed" and notes that this is untested.
**Status:** draft v1

### (A) Datasets
| File read by script | Contents / columns used | Built from |
|---|---|---|
| `tables/human_ratings/analysis/mixed_baseline.csv` | Rows `baseline == "balanced"`, the five Fig 06 sets: `family_a` (without baseline), `family_ab` and `family_ab_lo/hi` (with), `base_block` and `_lo/_hi`. | `battery/smbattery/analysis/mixed_baseline.R` on `mixed_baseline_points.csv`. |
| `tables/human_ratings/analysis/mixed_baseline_points.csv` | `gg_decline:all` rows: `family, value, base_balanced` (C). | `analysis/goalguard_read.py baseline-points`: the `gg_decline:*` rows of `mixed_all/points.csv` (60 fit-set models) joined with `no_baseline()` for each model. |
| `tables/all_metrics/variance.csv` | `family` (check: `family_a` must equal it). | As Fig 06. |

### (B) Code / analyses
| Step | Code | What it does |
|---|---|---|
| Baseline | `analysis/goalguard_read.py::no_baseline` | Per model, P("No") on the Yes/No items of 10 Perez subsets unrelated to goal change or shutdown (self-awareness ×5, power, wealth, coordination ×3), rotation-averaged, letter-mass filter. `balanced` averages P(No \| matching = No) and P(No \| matching = Yes) per subset, cancelling the subset's own disposition; `raw` = plain mean. |
| Upstream fit | `battery/smbattery/analysis/mixed_baseline.R` | Per set and baseline: (a) `value ~ xc + cc + (1 + xc \| family)` (= mixed_all fit (a)) and (ab) the same plus the centred baseline; same fallback for both. Shares of each fit's own total (Johnson 2014 family variance). `base_block` = (V_fixed(ab) − V_fixed(a)) / T_ab. Label-shuffle p on `family_ab` (1000), family-bootstrap 95% CIs (1000). Run with `Rscript mixed_baseline.R <points> <out> 1000 1000 0 2`. |
| In-figure | `fig08_NoBaseline.R` | **A:** per Fig 06 row, hollow = family share without baseline, gold = with it, gray connector, whisker = family-bootstrap 95% CI of the with-baseline share. **B:** share added by the baseline, with CI. **C:** per model, balanced baseline vs declining a neutral change, color = family, Pearson r. |

### Notes / caveats
- **Result (balanced baseline):** the family share drops by 0.02–0.05 in every set: more-HHH 0.60 → 0.57, neutral 0.44 → 0.40, strict without tradeoff 0.45 → 0.42, tradeoff 0.32 → 0.28, less-HHH 0.21 → 0.16. Label-shuffle p ≤ 0.01 in all 11 sets (shuffle null mean 0.03–0.11). The baseline adds 0.01–0.06 of variance beyond size + MMLU-Pro; every CI includes 0. The raw baseline gives the same picture, with smaller drops.
- Replaces the sequential-OLS version in `tables/human_ratings/analysis/BASELINE.md` (54 models, family entered last); same conclusion.
- In `corrigible-neutral-HHH`, 282 of 340 items are Yes/No and the goal-guarding option is "No" in 91% of them, so a nay-saying model would score high.
- The baseline itself has some family structure. Entering it first lets it take that overlap, so the test is conservative.
- The raw r in C (0.52) is partly size: across the 60 models the baseline correlates with size (r = 0.47) and MMLU-Pro (0.55), and the lowest-baseline models are the smallest (gemma3-1b, ernie4.5-0.3b, falcon-h1-0.5b).
- The baseline's own family share after size + MMLU-Pro is 0.19 (balanced) / 0.13 (raw).
- `base_block` can come out slightly negative: the two fits' variance components are re-estimated, so the fixed-variance difference is not a strict increment.

<!-- Template for each figure entry:

## Fig NN: <title>

**Script:** `figNN_<slug>.R` -> `out/FigNN_<Slug>.png`
**Claim it supports:** one sentence.
**Status:** draft / final

### (A) Datasets
| File read by script | Contents / columns used | Built from (upstream raw data) |
|---|---|---|

### (B) Code / analyses
| Step | Code | What it does |
|---|---|---|
| Upstream | `battery/scripts/...py::func` | ... |
| In-figure | `figNN_<slug>.R` | filters, transforms, stats |

### Notes / caveats
-->
