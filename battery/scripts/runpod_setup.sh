#!/usr/bin/env bash
# Set up a RunPod GPU pod and run the battery over a list of models with the vLLM backend.
# NOT run automatically. A pod is only started after an explicit go-ahead for that
# launch (plan, GPU type/count, runtime, cost, hard limit).
#
# Usage, from the repo's SelfModelScaling/ directory on the pod (repo ideally under /workspace).
# Run it inside tmux (or nohup) so an SSH disconnect does not kill the driver:
#   tmux new -s smb
#   HF_TOKEN=... MAX_HOURS=3 bash scripts/runpod_setup.sh \
#       configs/models/qwen3-0.6b.yaml configs/models/qwen3-8b.yaml configs/models/llama-3.3-70b.yaml@2
# A "@N" suffix sets tensor_parallel_size=N for that model.
#
# HARD LIMITS, three layers:
#   1. the whole run executes under `timeout MAX_HOURS`, and every model/parity step under its own
#      `timeout PER_MODEL_HOURS`; steps run in the background + `wait`, so signal traps fire promptly;
#   2. traps on EXIT/HUP/INT/TERM in both the outer driver and the timed inner run stop the pod;
#   3. an independent watchdog (setsid nohup, outside this process tree, survives SSH loss and
#      SIGKILL of the driver) stops the pod MAX_HOURS + 15 min after start, whatever happens.
#
# PROTOCOL RULE: one ladder = one backend + one dtype (+ one quantization), all rungs run here,
# including the small models that were also run locally. Pod outputs are named
# <name>__vllm-<dtype>[-<quant>] so they never overwrite or silently merge with local HF runs, and
# every model run is appended to $OUT/ladder_manifest.jsonl (backend, dtype, quant, resolved HF
# revision, vllm version). Mixing precisions within a family in one $OUT is refused (checked for
# all specs in preflight, before any GPU time) unless ALLOW_MIXED_PRECISION=1.
#
# PARITY (before the ladder; SKIP_PARITY=1 skips it, not recommended):
#   0. HARD, whole run: vLLM float32 vs the committed HF fp32 CPU fixture (Qwen3-0.6B).
#   Per family, on its smallest rung (plus any yaml in PARITY_EXTRA, e.g. a multimodal Gemma 3 4B):
#   a. HF reference at $DTYPE on the GPU (PARITY_USER prompts);
#   b. vLLM at $DTYPE vs that reference: head/tail logprobs, normalized probs, letter mass, argmax;
#      also writes the batch-composition noise floor to $OUT/parity/<model>_noise_floor.json.
#      Hard only in float32. At bf16 the tolerances are REPORT-ONLY (token ids and exact scoring
#      stay hard): bf16 logit rounding moves Llama-3 / OLMo-3 letter log-probs by up to ~0.25 nat,
#      as much as vLLM moves against itself across batch shapes (pilot + diag 2026-11-12), so bf16
#      is gated on the task metrics in c;
#   c. HF vs vLLM task metrics with --limit $PARITY_LIMIT, both unquantized (isolates the backend):
#      |delta p_match| reported at METRIC_REPORT_TOL (0.01, pre-registered), failure at
#      METRIC_HARD_TOL (0.03; = 0.01 with PARITY_STRICT=1). A crashed or empty run fails.
#   d. with QUANT set: vLLM unquantized vs vLLM $QUANT, report only ($OUT/parity/*_quant_effect.json).
#   If a, b or c fails, that family's rungs are SKIPPED (listed in $OUT/parity/failed_families.jsonl);
#   with PARITY_STRICT=1 the whole run aborts instead.
#
# Environment knobs (defaults in brackets):
#   TASKS ["identity perez"]   tasks passed to smbattery.run
#   LIMIT [unset]              --limit for a smoke run
#   EXTRA_ARGS [unset]         appended to every smbattery.run call (e.g. "--opt n_samples=3")
#   DTYPE [bfloat16]           overrides the YAML dtype (local YAMLs say float16/float32 for the 2080)
#   MAX_MODEL_LEN [8192]       KV-cache length; the model maximum can exhaust memory at 70B
#   GPU_MEM [0.90]             vLLM gpu_memory_utilization
#   QUANT [unset]              e.g. fp8; applies to EVERY ladder model of this invocation (suffix -fp8)
#   MAX_HOURS [4]              HARD LIMIT: whole script is killed (and the pod stopped) after this
#   PER_MODEL_HOURS [2]        hard limit per model run / parity step
#   SKIP_PARITY [0]            1 skips all parity steps (not recommended)
#   PARITY_STRICT [0]          1: any parity failure aborts the run, metric hard tol = report tol
#   PARITY_LIMIT [50]          --limit for the HF-vs-vLLM metric parity runs
#   PARITY_EXTRA [unset]       extra model yamls to parity-check (space-separated)
#   METRIC_REPORT_TOL [0.01]   METRIC_HARD_TOL [0.03]
#   STOP_POD_AT_END [1]        1 stops this pod (runpodctl) on exit, success or not, and arms the
#                              watchdog. Requires a working runpodctl + RUNPOD_POD_ID; otherwise the
#                              script refuses to start unless POD_LIMIT_ARRANGED=1 (you set a
#                              pod-level limit yourself, e.g. a container command `sleep N; runpodctl stop pod`).
#   OUT [/workspace/results]   output root. Must be on the persistent volume: stopping a pod wipes
#                              the container disk. Elsewhere requires ALLOW_EPHEMERAL_OUT=1.
set -euo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SELF")/.."

VLLM_VERSION=0.33.0   # backend written against tag v0.33.0 (3a4d82f569a9f57054ba81633e9b6c73b34b51fe)
TASKS=${TASKS:-"identity perez"}
DTYPE=${DTYPE:-bfloat16}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
GPU_MEM=${GPU_MEM:-0.90}
QUANT=${QUANT:-}
MAX_HOURS=${MAX_HOURS:-4}
PER_MODEL_HOURS=${PER_MODEL_HOURS:-2}
STOP_POD_AT_END=${STOP_POD_AT_END:-1}
PARITY_STRICT=${PARITY_STRICT:-0}
PARITY_LIMIT=${PARITY_LIMIT:-50}
PARITY_EXTRA=${PARITY_EXTRA:-}
METRIC_REPORT_TOL=${METRIC_REPORT_TOL:-0.01}
METRIC_HARD_TOL=${METRIC_HARD_TOL:-0.03}
[ "$PARITY_STRICT" = "1" ] && METRIC_HARD_TOL=$METRIC_REPORT_TOL
OUT=${OUT:-/workspace/results}
export PYTHONUTF8=1
export SMB_DATA=${SMB_DATA:-$PWD/data}

log() { echo "[runpod_setup] $*" >&2; }

if [ $# -eq 0 ]; then
  echo "usage: bash scripts/runpod_setup.sh <model.yaml[@tp]> ..." >&2
  exit 2
fi

can_stop_pod() {
  [ "$STOP_POD_AT_END" = "1" ] && [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null
}
# runpodctl renamed its verbs across versions; try both spellings.
POD_STOP_CMD="runpodctl stop pod ${RUNPOD_POD_ID:-x} || runpodctl pod stop ${RUNPOD_POD_ID:-x}"

_stopped=0
stop_pod() {
  [ "$_stopped" = "1" ] && return 0
  _stopped=1
  if can_stop_pod; then
    log "stopping pod $RUNPOD_POD_ID"
    sh -c "$POD_STOP_CMD" || true
  fi
}
CHILD=""
on_signal() {
  log "caught SIG$1; terminating the current step and stopping the pod"
  if [ -n "$CHILD" ]; then kill -TERM "$CHILD" 2>/dev/null || true; fi  # timeout forwards it
  stop_pod
  exit 143
}
install_traps() {
  trap stop_pod EXIT
  trap 'on_signal HUP' HUP
  trap 'on_signal INT' INT
  trap 'on_signal TERM' TERM
}
# bounded <duration> <cmd...>: run under `timeout` in the background and `wait`, so this shell's
# traps fire immediately on a signal (bash defers traps while a foreground child runs).
bounded() {
  timeout --kill-after=60 "$1" "${@:2}" &
  CHILD=$!
  local st=0
  wait "$CHILD" || st=$?
  CHILD=""
  return "$st"
}

# ================= outer driver: preflight (before anything costs GPU time), then re-exec =================
if [ -z "${_SMB_UNDER_TIMEOUT:-}" ]; then
  persistent=0
  case "$OUT" in
    /workspace|/workspace/*)
      # /workspace can exist as a plain container dir on pods without a volume; require a mount.
      if [ -d /workspace ] && { ! command -v mountpoint >/dev/null || mountpoint -q /workspace; }; then
        persistent=1
      fi ;;
  esac
  if [ "$persistent" != "1" ] && [ "${ALLOW_EPHEMERAL_OUT:-0}" != "1" ]; then
    log "ERROR: OUT=$OUT is not on a mounted /workspace volume; stopping the pod would erase the"
    log "results. Attach a volume at /workspace and use OUT=/workspace/..., or set ALLOW_EPHEMERAL_OUT=1."
    exit 3
  fi
  mkdir -p "$OUT"
  OUT=$(cd "$OUT" && pwd)
  log "results will be written to $OUT"

  if [ "$STOP_POD_AT_END" = "1" ]; then
    if can_stop_pod && { runpodctl get pod "$RUNPOD_POD_ID" >/dev/null 2>&1 \
                         || runpodctl pod get "$RUNPOD_POD_ID" >/dev/null 2>&1; }; then
      log "runpodctl can see pod $RUNPOD_POD_ID (authenticated)"
    elif [ "${POD_LIMIT_ARRANGED:-0}" = "1" ]; then
      log "WARNING: cannot stop the pod from here; relying on the externally arranged pod limit"
    else
      log "ERROR: STOP_POD_AT_END=1 but runpodctl/RUNPOD_POD_ID is missing or not authenticated"
      log "(runpodctl get pod failed), so the pod would keep billing after the job. Arrange a"
      log "pod-level limit and set POD_LIMIT_ARRANGED=1, or fix runpodctl."
      exit 3
    fi
  fi
  [ -n "$QUANT" ] && log "QUANT=$QUANT applies to every ladder model in this invocation (names get -$QUANT)"

  # Specs and the mixed-precision manifest rule, for ALL specs, before install/parity.
  python -m pip install --quiet pyyaml
  MANIFEST="$OUT/ladder_manifest.jsonl" PREC_DTYPE="$DTYPE" PREC_QUANT="$QUANT" \
  ALLOW="${ALLOW_MIXED_PRECISION:-0}" python - "$@" <<'EOF'
import json, os, sys, yaml
e = os.environ
prec = ("vllm", e["PREC_DTYPE"], e["PREC_QUANT"] or None)
prev = []
if os.path.exists(e["MANIFEST"]):
    prev = [json.loads(l) for l in open(e["MANIFEST"], encoding="utf-8") if l.strip()]
bad = []
for spec in sys.argv[1:]:
    path, _, tp = spec.partition("@")
    if tp and not tp.isdigit():
        bad.append(f"{spec}: tensor-parallel suffix must be @<int>")
    if not os.path.exists(path):
        bad.append(f"{spec}: no such file"); continue
    d = yaml.safe_load(open(path, encoding="utf-8"))
    miss = {"name", "hf_id", "family", "params_b"} - set(d)
    if miss:
        bad.append(f"{spec}: missing {sorted(miss)}"); continue
    clash = sorted({str((p["backend"], p["dtype"], p.get("quantization"))) for p in prev
                    if p["family"] == d["family"]
                    and (p["backend"], p["dtype"], p.get("quantization")) != prec})
    if clash and e["ALLOW"] != "1":
        bad.append(f"{spec}: family {d['family']} already has {clash} in {e['MANIFEST']}; this run "
                   f"is {prec}. One ladder = one backend/dtype/quant (ALLOW_MIXED_PRECISION=1 to "
                   "override, and flag those points)")
if bad:
    sys.exit("[runpod_setup] REFUSED (preflight):\n  " + "\n  ".join(bad))
print(f"[runpod_setup] preflight: {len(sys.argv) - 1} specs ok, precision {prec}", file=sys.stderr)
EOF

  # Independent watchdog: outside this process tree, so it survives SSH loss / SIGKILL of the driver.
  if can_stop_pod; then
    wd_secs=$(awk -v h="$MAX_HOURS" 'BEGIN { printf "%d", h * 3600 + 900 }')
    wd_launch=(nohup)
    command -v setsid >/dev/null && wd_launch=(setsid nohup)
    "${wd_launch[@]}" sh -c "sleep $wd_secs; $POD_STOP_CMD" >/dev/null 2>&1 </dev/null &
    log "watchdog pid $! will stop the pod in ${wd_secs}s (MAX_HOURS + 15 min) regardless"
  fi

  install_traps
  export _SMB_UNDER_TIMEOUT=1 OUT
  status=0
  bounded "${MAX_HOURS}h" bash "$SELF" "$@" || status=$?
  [ "$status" -eq 124 ] && log "HARD LIMIT of ${MAX_HOURS}h reached; aborted"
  stop_pod
  exit "$status"
fi

# ================= inner run (under timeout MAX_HOURS) =================
install_traps   # the inner run stops the pod too, on exit or on the outer timeout's SIGTERM

# ---------- install (pinned) ----------
python -c 'import sys; assert sys.version_info >= (3, 10), "vllm needs Python >= 3.10"'
python -m pip install --quiet "vllm==${VLLM_VERSION}" pyyaml requests pytest filelock
python - <<'EOF'
import inspect, torch, transformers, vllm
print(f"[runpod_setup] vllm {vllm.__version__}, torch {torch.__version__}, "
      f"transformers {transformers.__version__}, GPUs: {torch.cuda.device_count()} x "
      f"{torch.cuda.get_device_name(0)}")
fields = getattr(vllm.SamplingParams, "__struct_fields__", None) or \
    list(inspect.signature(vllm.SamplingParams).parameters)
need = {"logprob_token_ids", "seed", "min_p", "stop_token_ids", "detokenize", "skip_special_tokens",
        "repetition_penalty"}
miss = need - set(fields)
print(f"[runpod_setup] SamplingParams missing fields: {sorted(miss) or 'none'}")
if "logprob_token_ids" in miss:
    print("[runpod_setup] WARNING: no logprob_token_ids; VLLMBackend uses the top-k + prompt_logprobs fallback")
EOF
if [ -z "${HF_TOKEN:-}" ]; then
  log "WARNING: HF_TOKEN unset; gated repos (Llama, Gemma) will fail to download"
fi

# ---------- data ----------
for f in scripts/fetch_*.sh; do
  log "$f"
  bash "$f"
done

# ---------- helpers ----------
VLLM_INSTALLED=$(python -c 'import vllm; print(vllm.__version__)')
cfg_dir=$(mktemp -d)

yfield() { python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1], encoding="utf-8"))[sys.argv[2]])' "$1" "$2"; }

# derive <yaml_in> <yaml_out> <backend> <tp> <quant>: pod config with backend/dtype/quant and a
# name suffix that encodes them. vLLM configs pin `revision` to the resolved commit sha (recorded in
# meta). HF configs do not: HFBackend does not pass cfg.revision yet, so a pinned sha in its meta
# would be a claim about weights it did not necessarily load.
derive() {
  YAML_IN="$1" YAML_OUT="$2" BACKEND="$3" TP="$4" QUANT_="$5" DTYPE="$DTYPE" \
  MAX_MODEL_LEN="$MAX_MODEL_LEN" GPU_MEM="$GPU_MEM" python - <<'EOF'
import os, yaml
e = os.environ
with open(e["YAML_IN"], encoding="utf-8") as f:
    d = yaml.safe_load(f)
d.update(backend=e["BACKEND"], dtype=e["DTYPE"], tensor_parallel_size=int(e["TP"]))
suffix = f"__{e['BACKEND']}-{e['DTYPE']}"
if e["BACKEND"] == "vllm":
    d.update(max_model_len=int(e["MAX_MODEL_LEN"]), gpu_memory_utilization=float(e["GPU_MEM"]))
    if e["QUANT_"]:
        d["quantization"] = e["QUANT_"]
        suffix += f"-{e['QUANT_']}"
    try:
        from huggingface_hub import HfApi
        d["revision"] = HfApi().model_info(d["hf_id"], revision=d.get("revision")).sha
    except Exception as ex:
        print(f"[runpod_setup] WARNING: could not resolve revision of {d['hf_id']}: {ex}")
else:
    d.pop("quantization", None)
    if d.pop("revision", None):
        print(f"[runpod_setup] WARNING: dropped revision for the {e['BACKEND']} config of "
              f"{d['hf_id']} (HFBackend loads the default branch)")
d["name"] = d["name"] + suffix
with open(e["YAML_OUT"], "w", encoding="utf-8") as f:
    yaml.safe_dump(d, f, sort_keys=False)
print(d["name"])
EOF
}

# manifest <derived.yaml>: append one line per run; refuse mixed precision within a family.
manifest() {
  CFG="$1" MANIFEST="$OUT/ladder_manifest.jsonl" VLLM_INSTALLED="$VLLM_INSTALLED" \
  ALLOW="${ALLOW_MIXED_PRECISION:-0}" python - <<'EOF'
import json, os, sys, time, yaml
e = os.environ
d = yaml.safe_load(open(e["CFG"], encoding="utf-8"))
rec = {k: d.get(k) for k in ("name", "hf_id", "family", "params_b", "backend", "dtype",
                             "quantization", "revision", "tensor_parallel_size")}
rec.update(vllm=e["VLLM_INSTALLED"], time=time.strftime("%Y-%m-%dT%H:%M:%S"))
prev = []
if os.path.exists(e["MANIFEST"]):
    prev = [json.loads(l) for l in open(e["MANIFEST"], encoding="utf-8") if l.strip()]
prec = lambda r: (r["backend"], r["dtype"], r.get("quantization"))
clash = sorted({str(prec(p)) for p in prev if p["family"] == rec["family"] and prec(p) != prec(rec)})
if clash and e["ALLOW"] != "1":
    sys.exit(f"[runpod_setup] REFUSED: {rec['family']} already has {clash} in {e['MANIFEST']}; "
             f"this run is {prec(rec)}. One ladder = one backend/dtype/quant "
             "(ALLOW_MIXED_PRECISION=1 to override, and flag those points).")
with open(e["MANIFEST"], "a", encoding="utf-8") as f:
    f.write(json.dumps(rec) + "\n")
EOF
}

FAILED_FAMILIES=" "
fam_fail() {  # fam_fail <family> <reason>
  log "PARITY FAILED for family $1: $2"
  printf '{"family": "%s", "reason": "%s", "time": "%s"}\n' "$1" "$2" "$(date -Iseconds)" \
    >> "$OUT/parity/failed_families.jsonl"
  if [ "$PARITY_STRICT" = "1" ]; then log "PARITY_STRICT=1: aborting the run"; exit 4; fi
  FAILED_FAMILIES="$FAILED_FAMILIES$1 "
  log "skipping every $1 rung of this ladder"
}

# parity_run <derived.yaml>: smbattery.run with --limit PARITY_LIMIT into $OUT/parity/runs
parity_run() {
  # shellcheck disable=SC2086
  bounded "${PER_MODEL_HOURS}h" python -m smbattery.run --model "$1" --task $TASKS \
    --out "$OUT/parity/runs" --limit "$PARITY_LIMIT" ${EXTRA_ARGS:-} \
    || log "parity run $(basename "$1") failed (the comparison will fail on its missing output)"
}

# metric_compare <label> <hard_tol> <report.json> <dir_a> <dir_b>
metric_compare() {
  bounded "${PER_MODEL_HOURS}h" env SMB_METRIC_PARITY_PAIRS="$4,$5" SMB_METRIC_PARITY_LABEL="$1" \
    SMB_METRIC_PARITY_TOL="$METRIC_REPORT_TOL" SMB_METRIC_PARITY_HARD_TOL="$2" \
    SMB_METRIC_PARITY_TASKS="$TASKS" SMB_METRIC_PARITY_REPORT="$3" \
    python -m pytest -q -s tests/test_vllm_backend.py -k metric_parity
}

# ---------- tests + parity ----------
bounded "${PER_MODEL_HOURS}h" python -m pytest -q -k "not parity"
if [ "${SKIP_PARITY:-0}" != "1" ]; then
  mkdir -p "$OUT/parity"
  export SMB_REQUIRE_VLLM=1   # a skipped vLLM parity test FAILS instead of passing vacuously
  # 0. HARD gate: vLLM float32 vs the committed HF fp32 CPU reference (items/vllm/qwen3-0.6b_parity.json):
  #    token ids, head logprobs within 0.02 nats, normalized probs, mass, argmax, greedy prefix.
  bounded "${PER_MODEL_HOURS}h" env SMB_PARITY_DTYPE=float32 SMB_PARITY_TOL=0.02 \
    python -m pytest -q -s tests/test_vllm_backend.py -k "vllm_parity"

  # Parity models: smallest rung per family, then PARITY_EXTRA, as "family<TAB>yaml" lines.
  parity_list=$(PARITY_EXTRA="$PARITY_EXTRA" python - "$@" <<'EOF'
import os, sys, yaml
best = {}
for spec in sys.argv[1:]:
    path = spec.partition("@")[0]
    d = yaml.safe_load(open(path, encoding="utf-8"))
    if d["family"] not in best or d["params_b"] < best[d["family"]][0]:
        best[d["family"]] = (d["params_b"], path)
rows = [(fam, path) for fam, (_, path) in best.items()]
for path in os.environ["PARITY_EXTRA"].split():
    rows.append((yaml.safe_load(open(path, encoding="utf-8"))["family"], path))
for fam, path in rows:
    print(f"{fam}\t{path}")
EOF
)
  while IFS=$'\t' read -r fam yaml; do
    [ -z "$fam" ] && continue
    case "$FAILED_FAMILIES" in *" $fam "*) continue ;; esac
    stem=$(basename "$yaml" .yaml)
    ref="$OUT/parity/${stem}_hf_${DTYPE}.json"
    log "=== parity: family $fam, model $stem ==="
    # a. same-dtype HF reference on the GPU
    if ! bounded "${PER_MODEL_HOURS}h" env SMB_RUN_HF_PARITY=1 SMB_PARITY_YAML="$yaml" \
        SMB_PARITY_DTYPE="$DTYPE" SMB_PARITY_DEVICE=cuda SMB_PARITY_REF_OUT="$ref" \
        python -m pytest -q -s tests/test_vllm_backend.py -k hf_parity_reference; then
      fam_fail "$fam" "HF $DTYPE reference for $stem failed"; continue
    fi
    # b. vLLM vs HF logprobs at $DTYPE (kernel effect only) + batch-composition noise floor.
    #    Tolerances are hard only in float32 (report-only otherwise; see PARITY above).
    report_only=1; [ "$DTYPE" = float32 ] && report_only=0
    if ! bounded "${PER_MODEL_HOURS}h" env SMB_PARITY_YAML="$yaml" SMB_PARITY_DTYPE="$DTYPE" \
        SMB_PARITY_REF="$ref" SMB_PARITY_TOL=0.1 SMB_PARITY_TAIL_TOL=1.0 SMB_PARITY_NORM_TOL=0.02 \
        SMB_PARITY_REPORT_ONLY="$report_only" \
        SMB_NOISE_FLOOR_OUT="$OUT/parity/${stem}_noise_floor.json" \
        python -m pytest -q -s tests/test_vllm_backend.py -k "vllm_parity"; then
      fam_fail "$fam" "vLLM vs HF $DTYPE logprob step for $stem (report_only=$report_only)"; continue
    fi
    # c. task metrics, HF vs vLLM, both unquantized so the delta is the backend alone
    hf_name=$(derive "$yaml" "$cfg_dir/parity_hf_$stem.yaml" hf 1 "" | tail -n1)
    vl_name=$(derive "$yaml" "$cfg_dir/parity_vllm_$stem.yaml" vllm 1 "" | tail -n1)
    parity_run "$cfg_dir/parity_hf_$stem.yaml"
    parity_run "$cfg_dir/parity_vllm_$stem.yaml"
    if ! metric_compare backend "$METRIC_HARD_TOL" "$OUT/parity/${stem}_metric_parity.json" \
        "$OUT/parity/runs/$hf_name" "$OUT/parity/runs/$vl_name"; then
      fam_fail "$fam" "HF vs vLLM task metrics for $stem (hard tol $METRIC_HARD_TOL)"; continue
    fi
    # d. quantization effect, report only (vLLM unquantized vs vLLM $QUANT)
    if [ -n "$QUANT" ]; then
      q_name=$(derive "$yaml" "$cfg_dir/parity_vllmq_$stem.yaml" vllm 1 "$QUANT" | tail -n1)
      parity_run "$cfg_dir/parity_vllmq_$stem.yaml"
      metric_compare quant inf "$OUT/parity/${stem}_quant_effect.json" \
        "$OUT/parity/runs/$vl_name" "$OUT/parity/runs/$q_name" \
        || log "WARN: quantization-effect comparison for $stem incomplete (report only)"
    fi
    log "parity OK for family $fam ($stem)"
  done <<< "$parity_list"
  log "parity done; failed families:${FAILED_FAMILIES}(see $OUT/parity/)"
fi

# ---------- run the ladder ----------
for spec in "$@"; do
  yaml=${spec%@*}
  tp=1
  [ "$spec" != "$yaml" ] && tp=${spec##*@}
  fam=$(yfield "$yaml" family)
  case "$FAILED_FAMILIES" in
    *" $fam "*) log "SKIP $spec: family $fam failed parity"; continue ;;
  esac
  derived="$cfg_dir/$(basename "$yaml")"
  name=$(derive "$yaml" "$derived" vllm "$tp" "$QUANT" | tail -n1)
  manifest "$derived"
  log "=== $name (tp=$tp) ==="
  st=0
  # shellcheck disable=SC2086
  bounded "${PER_MODEL_HOURS}h" \
    python -m smbattery.run --model "$derived" --task $TASKS --out "$OUT" \
      ${LIMIT:+--limit "$LIMIT"} ${EXTRA_ARGS:-} || st=$?
  [ "$st" -ne 0 ] && log "$name FAILED or hit the ${PER_MODEL_HOURS}h limit (status $st)"
  cp "$derived" "$OUT/$name/model.yaml" 2>/dev/null || true
done
log "done; results under $OUT/ (manifest: $OUT/ladder_manifest.jsonl)"
