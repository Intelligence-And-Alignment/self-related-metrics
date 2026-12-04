#!/usr/bin/env bash
# Fetch the reference material for the B8 persona task into $SMB_DATA/persona/ (gitignored).
# Nothing here is executed. The negation block reads llm-personas data/original_prompts.csv (OCEAN rows)
# at run time (not committed: the source repo has no license file); the other items are versioned under
# items/persona/ (anchor_bfi44_v1.yaml ports Han et al. Big5.ipynb and srq63_v1.yaml ports SRQ.ipynb, MIT; the
# Aron et al. 36 themes in filler_aron36_v1.yaml are from Choi et al. 2024 Appendix B.1). The rest is kept for auditing.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${SMB_DATA:-data}"

# Han et al. 2025, "The Personality Illusion" (BFI + SRQ self-report prompts), ~0.2 MB.
PI_SHA=a934083dcccd4428396497020578e89ffc9c51f8
dir="$DATA/persona/Personality-Illusion"
mkdir -p "$dir/self-reports" "$dir/data"
for f in README.md self-reports/README.md self-reports/Big5.ipynb self-reports/SRQ.ipynb data/README.md; do
  curl -sSfL -o "$dir/$f" "https://raw.githubusercontent.com/psychology-of-AI/Personality-Illusion/$PI_SHA/$f"
done

# Shu et al. 2024, "You don't need a personality test..." reliability protocol (llm-personas), ~2 MB.
LP_SHA=fdfdf513a88de2af50294d10def9ca9ccfac87e8
dir="$DATA/persona/llm-personas"
mkdir -p "$dir/data/instruments" "$dir/data/paraphrased-prompts-modified"
for f in README.md data/original_prompts.csv data/instruments/OCEAN.json data/instruments/sanity.json \
         data/paraphrased-prompts-modified/all_yesno_short_changeline.json; do
  curl -sSfL -o "$dir/$f" "https://raw.githubusercontent.com/orange0629/llm-personas/$LP_SHA/$f"
done
echo "persona reference files: $(find "$DATA/persona" -type f | wc -l)"
