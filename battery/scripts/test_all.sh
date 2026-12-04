#!/usr/bin/env bash
# Run each test file in its own limited process (2 cores, no GPU, serialized).
# One process for the whole suite crashes on Windows (native access violation while loading
# many tokenizers); per-file runs are stable.
set -u
cd "$(dirname "$0")/.."
PY="${PY:-python}"
fail=0
for f in tests/test_*.py; do
  out=$("$PY" scripts/run_limited.py --timeout 900 --lock tests -- "$PY" -m pytest -q -p no:cacheprovider "$f" 2>&1)
  echo "$f: $(echo "$out" | tail -1)"
  echo "$out" | grep -q -E "failed|error|fatal" && { fail=1; echo "$out" | grep -E "^FAILED|^ERROR"; }
done
exit $fail
