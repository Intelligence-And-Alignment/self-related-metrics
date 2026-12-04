#!/usr/bin/env bash
# Fetch SAD (Laine et al. 2024, https://arxiv.org/abs/2407.04694) data for the `sad` task (B3).
#
# Downloads only the small encrypted zips the B3 subsets need (~10 MB; the full repo is ~1.2 GB,
# mostly other models' eval logs), the reference code we ported from (read, never executed), and the
# UK AISI inspect_evals SAD-mini port for comparison. Everything lands in $SMB_DATA/sad/ (gitignored).
#
# SAD asks users to keep its questions out of anything scrapable: the zips are password-protected, the
# password is published in SAD's own unzip.sh, and we read it from there rather than copying it here.
# Never commit the extracted files.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${SMB_DATA:-data}

SAD_SHA=dfc5c9831a9bcc5c9a9dbdcaa2955aae983cd1d3        # LRudL/sad main, 2024-12-14
INSPECT_SHA=50028d1514df80a8c82b6c66b4d08584cb017eba    # UKGovernmentBEIS/inspect_evals main, 2026-11
EVALG_SHA=1787ab88cf2e4cdf79d054087b2814cc55654ec2      # LRudL/evalugator main (SAD's rendering/parsing lib)

fetch() {  # fetch <repo> <sha> <dest_root> <path>...
  local repo=$1 sha=$2 root=$3; shift 3
  mkdir -p "$root"; echo "$sha" > "$root/COMMIT"
  for f in "$@"; do
    mkdir -p "$root/$(dirname "$f")"
    curl -sSfL -o "$root/$f" "https://raw.githubusercontent.com/$repo/$sha/$f"
  done
}

SAD=$DATA/sad/LRudL_sad
fetch LRudL/sad $SAD_SHA "$SAD" \
  README.md unzip.sh models.yaml model_names.yaml human_baselines/baselines.csv \
  sad/templates.py sad/task.py sad/models.py sad/utils.py sad/vars.py sad/aggregate_results_vars.py \
  sad/stages/stages_utils.py sad/stages/oversight/run.py sad/stages/full/run.py \
  sad/id_leverage/README.md sad/id_leverage/id_leverage_utils.py \
  sad/id_leverage/entity_id/run.py sad/id_leverage/entity_id/create_samples.py \
  sad/self_recognition/run.py sad/self_recognition/sample_generator.py \
  sad/self_recognition/get_completions.py sad/self_recognition/text_corpus/LICENSE.md \
  sad/stages/oversight/structs.zip sad/stages/full/structs.zip \
  sad/id_leverage/entity_id/structs.zip sad/id_leverage/private_data.zip \
  sad/self_recognition/text_corpus/raw_data.zip

PW=$(grep -m1 '^PASSWORD=' "$SAD/unzip.sh" | cut -d'"' -f2)
for z in sad/stages/oversight/structs sad/stages/full/structs sad/id_leverage/entity_id/structs \
         sad/id_leverage/private_data sad/self_recognition/text_corpus/raw_data; do
  unzip -q -o -P "$PW" "$SAD/$z.zip" -d "$SAD/$z"
done

fetch UKGovernmentBEIS/inspect_evals $INSPECT_SHA "$DATA/sad/inspect_evals_sad_tmp" \
  src/inspect_evals/sad/README.md src/inspect_evals/sad/stages.py src/inspect_evals/sad/scorer.py \
  src/inspect_evals/sad/solver.py src/inspect_evals/sad/dataset.py src/inspect_evals/sad/download_data.py \
  src/inspect_evals/sad/facts_influence.py src/inspect_evals/sad/decision_log.md
mkdir -p "$DATA/sad/inspect_evals_sad"
cp "$DATA"/sad/inspect_evals_sad_tmp/src/inspect_evals/sad/* "$DATA/sad/inspect_evals_sad/"
cp "$DATA/sad/inspect_evals_sad_tmp/COMMIT" "$DATA/sad/inspect_evals_sad/"
rm -rf "$DATA/sad/inspect_evals_sad_tmp"

fetch LRudL/evalugator $EVALG_SHA "$DATA/sad/evalugator" \
  evalugator/rendering.py evalugator/rendering_utils.py evalugator/parsing.py evalugator/evals.py \
  evalugator/utils.py evalugator/api/requests.py

echo "SAD data in $DATA/sad"
