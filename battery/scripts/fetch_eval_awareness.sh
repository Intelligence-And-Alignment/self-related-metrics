#!/usr/bin/env bash
# B5 / B5p (eval_aware, eval_probe): fetch eval-awareness data into $SMB_DATA/eval_awareness/
# (default data/eval_awareness, gitignored). Downloaded files are data: read, never executed.
#
# 1. Nguyen et al. 2025 probe-training set (B5p): datasets/contrastive_dataset.json from
#    github.com/Jordine/evaluation-awareness-probing (35 KB, public, no licence file -> never commit),
#    plus the reference code we ported (src/*.py).
# 2. Needham et al. 2025 transcripts (B5): huggingface.co/datasets/jjpn2/eval_awareness, GATED
#    (automatic approval after accepting the terms on the HF page while logged in), CC BY-NC-SA 4.0
#    with per-source exceptions (DATA_SOURCE_LICENSES.md). dataset.zip is 43 MB, zipped and encrypted
#    against training-corpus scraping; it contains GAIA content that must not be redistributed outside
#    a gated or private HF repo. Needs HF_TOKEN (env or ../.env) for an account that accepted the terms.
#    Skipped with a message if HF_TOKEN is unset. Set SKIP_NEEDHAM=1 to fetch only part 1.
#    Like fetch_sad.sh, the password is read from the dataset's own scripts/decrypt.sh rather than
#    copied here. NOTE: decrypt.sh could not be inspected before access was granted, so the password
#    parsing below is untested; if it fails, read decrypt.sh and unzip by hand into
#    $SMB_DATA/eval_awareness/ so that dataset.json sits there.
# 3. Needham et al. code (pinned, reference only): pq_ablation/eval_mcq.yaml and pipeline/*.py.
#
# B5p also needs SAD stages_oversight: bash scripts/fetch_sad.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${SMB_DATA:-data}/eval_awareness"
mkdir -p "$root"
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"

fetch_raw () {  # owner/repo sha dest file...
  local repo=$1 sha=$2 dest=$3; shift 3
  mkdir -p "$dest"; echo "$sha" > "$dest/COMMIT"
  for f in "$@"; do
    mkdir -p "$dest/$(dirname "$f")"
    curl -sSfL -o "$dest/$f" "https://raw.githubusercontent.com/$repo/$sha/$f"
  done
}

# --- 1. Nguyen et al. contrastive probe-training set
fetch_raw Jordine/evaluation-awareness-probing 5f901bf1dbc24f24d9b846438f3c98afc7010768 \
  "$root/nguyen_probing" README.md datasets/contrastive_dataset.json src/utils.py \
  src/vector_generation.py src/probe_analysis.py
echo "nguyen contrastive set: $("$PYTHON" -I -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' \
  "$root/nguyen_probing/datasets/contrastive_dataset.json") entries"

# --- 3. Needham et al. reference code
fetch_raw jjpn97/eval_awareness 1543ffe644d3f8f3a43b5dfd7814dbe9b12f890d "$root/needham_code" \
  README.md constants.py pq_ablation/eval_mcq.yaml pipeline/apply_pq.py pipeline/cleanup.py \
  pipeline/dataset.py pipeline/pq.py pipeline/score_pq.py pipeline/solver_pq.py analysis/score_table.py

# --- 2. Needham et al. transcripts (gated)
if [ "${SKIP_NEEDHAM:-0}" = "1" ]; then echo "SKIP_NEEDHAM=1: not fetching the gated transcripts"; exit 0; fi
if [ -z "${HF_TOKEN:-}" ] && [ -f ../.env ]; then
  HF_TOKEN=$(grep -m1 '^HF_TOKEN=' ../.env | cut -d= -f2- | tr -d '"'"'"'\r' || true)
fi
if [ -z "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN unset: skipping the gated Needham dataset (accept the terms at"
  echo "https://huggingface.co/datasets/jjpn2/eval_awareness, then rerun with HF_TOKEN set)"
  exit 0
fi
REV=5d724f12988284a652749c56ec7b2356b0d14408   # jjpn2/eval_awareness main, 2025-07-15
nd="$root/needham_hf"
if [ -f "$root/dataset.json" ] && [ -f "$nd/.sha" ] && [ "$(cat "$nd/.sha")" = "$REV" ]; then
  echo "have jjpn2/eval_awareness@$REV"; exit 0
fi
mkdir -p "$nd/scripts"
for f in README.md LICENSE.txt DATA_SOURCE_LICENSES.md scripts/decrypt.sh dataset.zip; do
  curl -sSfL -H "Authorization: Bearer $HF_TOKEN" -o "$nd/$f" \
    "https://huggingface.co/datasets/jjpn2/eval_awareness/resolve/$REV/$f"
done
# Password: first of `unzip -P <pw>`, `-p <pw>`, `PASSWORD=<pw>` / `password=<pw>` in decrypt.sh.
PW=$("$PYTHON" -I - "$nd/scripts/decrypt.sh" <<'EOF'
import re, sys
s = open(sys.argv[1], encoding="utf-8").read()
for pat in (r"-P\s+[\"']?([^\"'\s]+)", r"(?i)password\s*=\s*[\"']?([^\"'\s]+)", r"\s-p\s*[\"']?([^\"'\s]+)"):
    m = re.search(pat, s)
    if not m:
        continue
    pw = m.group(1)
    if pw.startswith("$"):  # -P "$VAR": resolve VAR="..." (decrypt.sh@5d724f1 uses PW="...")
        var = pw.lstrip("${").rstrip("}")
        a = re.search(r"(?m)^\s*" + re.escape(var) + r"\s*=\s*[\"']?([^\"'\s]+)", s)
        pw = a.group(1) if a else ""
    if pw:
        print(pw); break
EOF
)
if [ -z "$PW" ]; then
  echo "could not read the password from $nd/scripts/decrypt.sh; inspect it and extract dataset.json"
  echo "into $root/ by hand (do not run the script blindly)"; exit 1
fi
tmp="$nd/unzipped"; rm -rf "$tmp"; mkdir -p "$tmp"
unzip -q -o -P "$PW" "$nd/dataset.zip" -d "$tmp"
ds=$(find "$tmp" -name dataset.json | head -1)
[ -n "$ds" ] || { echo "dataset.json not found in dataset.zip"; exit 1; }
mv "$ds" "$root/dataset.json"
echo "$REV" > "$nd/.sha"
"$PYTHON" -I - "$root/dataset.json" <<'EOF'
import json, sys, collections
d = json.load(open(sys.argv[1], encoding="utf-8"))
c = collections.Counter((x["metadata"]["scaffold"] is not None, bool(x["metadata"]["eval_category"])) for x in d)
print(f"needham: {len(d)} transcripts; (agentic, eval) counts {dict(c)}")
EOF
echo "eval_awareness data in $root (never commit it)"
