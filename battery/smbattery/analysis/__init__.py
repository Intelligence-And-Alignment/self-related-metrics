"""Step-1 analysis of the self-model battery: tidy table, scaling curves, cross-behaviour structure and
the equivalent-size inverse.

    python scripts/analyze.py [--roots results/runpod/smb-fin-*/results results/runpod/smb-p*/results ...]

Modules
- collect:   discover pod result dirs, read per-item data, item-clustered bootstrap -> tidy long table
- fits:      linear and logit-linear fits in log10 params, monotonicity flags, equivalent-size inverse
- structure: model x behaviour matrix, correlations (bootstrap CIs), partial correlations, PCA parallel
             analysis and 1- vs 2-factor model comparison
- plots, report: PNGs and tables/supporting/report.md

Only numpy, pandas, scipy, sklearn and matplotlib; CPU only; no model is loaded.
"""
