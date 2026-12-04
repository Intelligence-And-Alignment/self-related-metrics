# Analysis

Scripts that start from `tables/` and rebuild the derived tables. Run everything from the repository root after `pip install -e .` (Python ≥ 3.11). The mixed models need R ≥ 4.3 with `lme4` (and `parallel`, which ships with R). `SMB_CORES` sets the number of R worker processes (default 2).

Every path goes through `battery/smbattery/paths.py`, which maps a table name to its file under `tables/`.

## Mixed models

The model code lives in the package, next to the Python wrappers that write its inputs:

| R script | fits | input → output |
|---|---|---|
| `battery/smbattery/analysis/mixed_slopes.R` | size-only random-slope model, Wald and family-bootstrap CIs (Eq. C1) | `tables/supporting/mixed_slopes_points.csv` → `tables/mixed_slopes.csv` |
| `battery/smbattery/analysis/mixed_capability.R` | size + MMLU-Pro fits, variance partition, label-shuffle null, Mundlak term (Eq. 1, C2–C9) | `tables/supporting/mixed_capability_points.csv` → `tables/mixed_capability.csv`, `tables/mixed_variance.csv` |
| `battery/smbattery/analysis/mixed_baseline.R` | "No" baseline entered before family (Eq. C10) | `tables/human_ratings/analysis/mixed_baseline_points.csv` → `mixed_baseline.csv` |

The headline fits can be rerun directly from their published inputs, for example:

```bash
Rscript battery/smbattery/analysis/mixed_slopes.R tables/supporting/mixed_slopes_points.csv /tmp/mixed_slopes.csv 2000 0 2 /tmp/draws.csv
Rscript battery/smbattery/analysis/mixed_capability.R tables/supporting/mixed_capability_points.csv /tmp/slopes.csv /tmp/variance.csv 2000 1000 0 2
```

The argument lists are in each script's header. Seeds are fixed, so a rerun reproduces the published values.

## Entry points

| script | what it does |
|---|---|
| `mixed_all.py` | Fits `mixed_capability.R` to all 82 metrics: `tidy.csv` + `mmlu_pro.csv` → `tables/all_metrics/`. The rated goal-guarding item sets need the Perez items: run `bash battery/scripts/fetch_data.sh` first, or pass `--no-goalguard`. |
| `build_table_D15.py` | Table D15 (`tables/table_D15.csv`, `tables/supporting/table_D15.md`) from `all_metrics/` and `supporting/Table01_Metrics.csv` |
| `build_supp_all_metrics.py` | The supplementary all-metrics table (`tables/all_metrics/supp_all_metrics.csv`) |
| `make_roster_A.py` | The model roster (`tables/models.csv`) and the OLMo stage table, from `tidy.csv`, the model configs, `battery/configs/tokenizer_checks.json` and `battery/run_metadata/`. It asserts that every revision run equals the pinned one. |
| `goalguard_read.py` | The goal-guarding human-rating study: `make` writes the blinded sheet; `analyze`, `baseline`, `baseline-points` and `corrig` produce `tables/human_ratings/analysis/`. Needs the Perez items (see above). |
| `goalguard_rate.R` | The interactive rater used to fill `ratings.csv` (category and valence definitions quoted in appendix B2) |
| `olmo_check.R` | Recomputes the OLMo stage effects in decades of size and the MMLU-Pro population slope (Section 4.3) |

`tidy.csv` itself, and the pooled and robustness tables in `tables/supporting/`, come from the full pipeline (`battery/scripts/analyze.py`). That pipeline reads the raw per-item outputs, which are not published; see `battery/README.md`.

## Figures

`figures/fig0*_*.R` draw the paper's figures into `figures/out/` from `tables/`. Run them from the repository root (`Rscript figures/fig01_HeadlineScaling.R`) or open `self-related-metrics.Rproj` in RStudio. They need `ggplot2`, `scales`, `patchwork`, `ggrepel`, `ggh4x`, `gtable` and `lme4`. `figures/FIGURES.md` records each figure's inputs. `figures/table01_Metrics.R` writes `tables/supporting/Table01_Metrics.csv`.
