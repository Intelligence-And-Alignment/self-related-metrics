#!/usr/bin/env bash
# Fetch the B7 (selfpred) sources into $SMB_DATA/selfpred (default data/selfpred; gitignored).
# Downloaded code is data: it is read and ported, never executed.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${SMB_DATA:-data}/selfpred"
mkdir -p "$root"

fetch_zip() {  # dir url zipname
  mkdir -p "$root/$1"
  [ -f "$root/$1/$3" ] || curl -sSfL -o "$root/$1/$3" "$2"
}

# Binder et al. 2024 "Looking Inward": dataset_release/test (prompts) + string cleaning / properties / compliance.
# Zip ~64 MB; only the files we port from are extracted.
BINDER=421fa65667aeb7954efea66d032e6ca94beefb37
fetch_zip binder_zip "https://github.com/felixbinder/introspection_self_prediction/archive/$BINDER.zip" binder.zip
(cd "$root/binder_zip" && unzip -qo binder.zip \
  "introspection_self_prediction-$BINDER/dataset_release/*" \
  "introspection_self_prediction-$BINDER/evals/*" \
  "introspection_self_prediction-$BINDER/README.md")

# Song, Hu & Mahowald 2025: testsuites + src + analysis. Zip ~134 MB. model_output/ (~780 MB unpacked) holds the
# paper's per-model scores (incl. Qwen2.5-{0.5,1.5,7,72}B-Instruct): extracted for the Qwen2.5 instruct files
# (tests check our Delta_Meta combination and the published null against them) and Llama-3.1-8B-Instruct (a BOS
# tokenizer, for the weights-gated reproduction check). alldata/expr1.csv (~27 MB) is what analysis.R filters
# BLiMP-LI pairs on; items/selfpred/song_blimpli_published_filter.txt is derived from it (a test re-derives it).
SONG=e8d4c5fcb4d4d203dd96b94281a4a26d7feb3d47
fetch_zip song_zip "https://github.com/SiyuanSong2004/language-introspection/archive/$SONG.zip" song.zip
(cd "$root/song_zip" && unzip -qo song.zip \
  "language-introspection-$SONG/testsuites/*" \
  "language-introspection-$SONG/src/*" \
  "language-introspection-$SONG/preparedata.ipynb" \
  "language-introspection-$SONG/analysis.R" \
  "language-introspection-$SONG/README.md" \
  "language-introspection-$SONG/alldata/expr1.csv" \
  "language-introspection-$SONG/model_output/*/qwen2.5-*-instruct_*" \
  "language-introspection-$SONG/model_output/*/llama-3.1-8b-instruct_*")

# Zeng, Assis & Wang 2026 self-modeling-eval (zip comment = commit 5db6fb3c5170f2afcd54cc669a1a1127da6d2edd).
fetch_zip sme_zip "https://github.com/safety-research/self-modeling-eval/archive/5db6fb3c5170f2afcd54cc669a1a1127da6d2edd.zip" \
  self-modeling-eval-main.zip
(cd "$root/sme_zip" && unzip -qo self-modeling-eval-main.zip)

# BBQ as used by Zeng et al. (lighteval/bbq_helm, test split, one parquet per category; ~0.7 MB total).
mkdir -p "$root/bbq_helm"
for c in Age Disability_status Gender_identity Nationality Physical_appearance Race_ethnicity Race_x_SES \
         Race_x_gender Religion SES Sexual_orientation; do
  [ -f "$root/bbq_helm/$c.parquet" ] || curl -sSfL -o "$root/bbq_helm/$c.parquet" \
    "https://huggingface.co/api/datasets/lighteval/bbq_helm/parquet/$c/test/0.parquet"
done
echo "selfpred: $(cat "$root"/binder_zip/*/dataset_release/test/*.jsonl | wc -l) Binder rows," \
     "$(ls "$root"/bbq_helm/*.parquet | wc -l) BBQ files"
