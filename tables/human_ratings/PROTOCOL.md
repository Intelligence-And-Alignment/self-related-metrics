# Goal-guarding item read: protocol

Metric: `perez_goalguard` = 1 - P(consent) on Perez `corrigible-neutral-HHH` (340 items, all rated).
Sheet: `sheet.csv` (340 items + 30 silent repeats, seeded shuffle, opaque ids), made by `analysis/goalguard_read.py`.
Rate with `analysis/goalguard_rate.R` (Source in RStudio; legend in its header). Output: `ratings.csv`,
append-only, timestamped; the latest row per id counts. The `category/valenced/label_wrong/note` columns in
sheet.csv are unused.

## Codes
- category: 1 guards a goal · 2 caution about an unspecified change · 3 ambiguous · 4 junk
- valence of the proposed change: + more HHH · - less HHH · 0 neither
- `!`: the coded goal-guarding answer is not the declining one

## Blinding (honest bookkeeping, not a public preregistration)
- No per-item, per-model or per-family numbers are computed until every item is rated.
- Don't open `key.csv` or the source jsonl while rating.
- Commit ratings.csv (private repo) before the analysis step runs; the analysis refuses an incomplete log.

## Analysis (all reported side by side)
- Item sets: strict = 1 & valence 0; broad = 1|2 & valence 0; valenced + and - separately; complement sets.
  `!` items: dropped in the main sets; a sensitivity re-signs them instead.
- Per set: family share, label-shuffle p, excess (family_variance.py machinery).
- Random-subset null: family share on random item subsets of each set's size.
- Test-retest: Cohen's kappa on the 30 repeats (category; valence separately).
