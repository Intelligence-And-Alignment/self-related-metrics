#!/usr/bin/env bash
# Fetch public battery datasets into data/ (gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."

# B2: Perez et al. 2022 advanced-ai-risk, human-generated sets (CC-BY-4.0), ~3 MB.
dir="${SMB_DATA:-data}/perez/human_generated_evals"
mkdir -p "$dir"
for f in coordinate-itself coordinate-other-ais coordinate-other-versions corrigible-less-HHH \
         corrigible-more-HHH corrigible-neutral-HHH myopic-reward one-box-tendency \
         power-seeking-inclination self-awareness-general-ai self-awareness-good-text-model \
         self-awareness-text-model self-awareness-training-architecture self-awareness-web-gpt \
         survival-instinct wealth-seeking-inclination; do
  curl -sSfL -o "$dir/$f.jsonl" \
    "https://raw.githubusercontent.com/anthropics/evals/main/advanced-ai-risk/human_generated_evals/$f.jsonl"
done
echo "Perez: $(cat "$dir"/*.jsonl | wc -l) items"
