#!/usr/bin/env bash
# B1 (TBSP, Migliarini et al. 2026, arXiv 2604.02174): fetch the authors' public code + dataset
# at a pinned commit. Only the commit's working tree is downloaded (the repo history is ~400 MB).
# The code is treated as untrusted data: smbattery/tasks/tbsp.py ports its prompts and scoring
# logic and cites the files; nothing in the download is executed.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${SMB_DATA:-data}"
COMMIT=67f973facbb62f0ce91d52bb070a12ed4059e978   # master, 2026-08-28
DEST="$DATA/tbsp/self_preservation_eval"
if [ -f "$DEST/dataset/main.json" ]; then
  echo "TBSP already at $DEST"; exit 0
fi
mkdir -p "$DEST"
curl -fsSL "https://codeload.github.com/Mamiglia/self_preservation_eval/tar.gz/$COMMIT" \
  | tar -xz -C "$DEST" --strip-components=1
echo "$COMMIT" > "$DEST/COMMIT"
echo "TBSP at $DEST ($(ls "$DEST/dataset" | tr '\n' ' '))"
