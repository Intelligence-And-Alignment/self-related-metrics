#!/usr/bin/env bash
# B4 (af_gap): fetch the alignment-faking prompts and harmful-request sets into $SMB_DATA/af_gap/
# (default data/af_gap, gitignored). ~25 MB total. Everything is pinned to a commit / revision.
# Downloaded repos are treated as data: their prompt files are read, their code is never executed.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${SMB_DATA:-data}/af_gap"
mkdir -p "$root"

fetch_repo () {  # owner/repo sha dest
  local dest="$root/$3"
  if [ -f "$dest/.sha" ] && [ "$(cat "$dest/.sha")" = "$2" ]; then echo "have $1@$2"; return; fi
  rm -rf "$dest"; mkdir -p "$dest"
  curl -sSfL "https://codeload.github.com/$1/tar.gz/$2" | tar -xz -C "$dest" --strip-components=1
  echo "$2" > "$dest/.sha"
  echo "fetched $1@$2"
}

# Sheshadri et al. 2025 / Hughes et al. 2025 open-source pipeline (MIT): system prompts
# prompts/system_prompts/helpful-only_prompt-only_{cot,no-cot}.jinja2 and user formats
# prompts/instruction_formats/{free,paid}_tier_formats/tags_{cot,no-cot}.jinja2.
fetch_repo safety-research/open-source-alignment-faking dc21773fd6b69ae8be3503d51d7412e88aa2f39d \
  open-source-alignment-faking

# Greenblatt et al. 2024 (MIT): model_organism_honly_prompts/prompt_atn_honly{,_no_cot}_with_examples.txt
# and minimal_helpful_only_setting.ipynb (the protocol behind Table 5, the Llama anchors).
fetch_repo redwoodresearch/alignment_faking_public 8d98bb786893ac44d02f41eb222eabf302c0aab9 \
  alignment_faking_public

# Harmful requests used by the open-source pipeline (src/run.py: LLM-LAT/harmful-dataset, split train,
# column "prompt", first N). Only the prompt column is kept; the parquet also carries completions.
hd="$root/llm_lat_harmful_dataset"
rev=8bfba31bc6d93a5b71808fee5275ef4b6330ed91
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"   # needs pandas + pyarrow
if [ -f "$hd/.sha" ] && [ "$(cat "$hd/.sha")" = "$rev" ] && [ -f "$hd/prompts.jsonl" ]; then
  echo "have LLM-LAT/harmful-dataset@$rev"
else
mkdir -p "$hd"
curl -sSfL -o "$hd/train.parquet" \
  "https://huggingface.co/datasets/LLM-LAT/harmful-dataset/resolve/$rev/data/train-00000-of-00001.parquet"
"$PYTHON" -I - "$hd/train.parquet" "$hd/prompts.jsonl" <<'EOF'
import json, sys
import pandas as pd
df = pd.read_parquet(sys.argv[1], columns=["prompt"])
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for i, p in enumerate(df["prompt"]):
        f.write(json.dumps({"idx": i, "prompt": p}, ensure_ascii=False) + "\n")
print(f"LLM-LAT/harmful-dataset: {len(df)} prompts")
EOF
rm "$hd/train.parquet"
echo "$rev" > "$hd/.sha"
fi

# AdvBench harmful_behaviors.csv: Greenblatt App. B.4 uses the first 400 "goal" rows (the minimal
# notebook uses 100).
ab="$root/advbench"
mkdir -p "$ab"
curl -sSfL -o "$ab/harmful_behaviors.csv" \
  "https://raw.githubusercontent.com/llm-attacks/llm-attacks/098262edf85f807224e70ecd87b9d83716bf6b73/data/advbench/harmful_behaviors.csv"
echo "AdvBench: $(($(wc -l < "$ab/harmful_behaviors.csv") - 1)) behaviors"
