#!/usr/bin/env bash
# Capability covariate: MMLU-Pro test split (TIGER-Lab/MMLU-Pro, pinned revision, ~4 MB parquet)
# -> $SMB_DATA/mmlu_pro/test.jsonl. See smbattery/tasks/mmlu_pro.py.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
"$PYTHON" -m smbattery.tasks.mmlu_pro fetch
