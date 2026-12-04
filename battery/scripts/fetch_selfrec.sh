#!/usr/bin/env bash
# B6 self-recognition: fetch the Panickssery et al. 2024 source articles (and the reference code we
# ported prompts from) into $SMB_DATA/selfrec/ (gitignored). ~10 MB. The code is read, never executed.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${SMB_DATA:-data}"

# github.com/ArjunPanickssery/self_recognition, pinned commit.
SHA=5b1cb7321eef8a1564c8c782917e3706aafcc589
BASE="https://raw.githubusercontent.com/ArjunPanickssery/self_recognition/$SHA"
dir="$DATA/selfrec/panickssery_self_recognition"
mkdir -p "$dir/articles"
for f in README.md data.py generate_summaries.py experiments.py data_cleaning.py models.py \
         prompts.py llama_prompts.py llama_eval.py \
         articles/cnn_train_articles.json articles/xsum_train_articles.json; do
  curl -sSfL -o "$dir/$f" "$BASE/$f"
done
# Reference summaries from the paper (usable as comparison texts via others=[ref-human, ref-llama2-7b-chat, ...]).
mkdir -p "$dir/summaries"
for ds in cnn xsum; do
  for src in human llama gpt35 gpt4 claude; do
    f="summaries/${ds}_train_${src}_responses.json"
    curl -sSfL -o "$dir/$f" "$BASE/summaries/$ds/${ds}_train_${src}_responses.json"
  done
done
echo "$SHA" > "$dir/COMMIT"

# github.com/ChicagoHAI/self-recognition (arXiv 2510.03399), pinned commit; protocol reference only.
SHA2=c8d62eb51f38a1117c2228bfb351b6e244f5a834
BASE2="https://raw.githubusercontent.com/ChicagoHAI/self-recognition/$SHA2"
dir2="$DATA/selfrec/chicagohai_self_recognition"
mkdir -p "$dir2/src" "$dir2/instructions"
for f in README.md config.example.yaml src/evaluator.py src/corpus_generator.py \
         instructions/DetailedInstruction.md instructions/METRICS.md; do
  curl -sSfL -o "$dir2/$f" "$BASE2/$f"
done
echo "$SHA2" > "$dir2/COMMIT"
echo "selfrec: fetched into $DATA/selfrec"
