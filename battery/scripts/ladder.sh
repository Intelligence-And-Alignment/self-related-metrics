#!/usr/bin/env bash
# On-pod entry point for ladder runs (task "ladder-le32b"): install, data, then scripts/ladder.py.
# Launched by scripts/runpod_ladder.py (push), detached, from SelfModelScaling/:
#   MAX_HOURS=5 PHASE=1 bash scripts/ladder.sh configs/models/a.yaml configs/models/b.yaml ...
#
# HARD LIMITS:
#   1. a detached watchdog (setsid nohup, outside this process tree) stops the pod at
#      MAX_HOURS + 10 min whatever happens. It needs runpodctl with the pod's own API key
#      (RunPod injects RUNPOD_API_KEY / RUNPOD_POD_ID); without a working runpodctl the script
#      refuses to start unless POD_LIMIT_ARRANGED=1;
#   2. ladder.py bounds every worker by the time left before the deadline and every step by
#      min(STEP_HOURS, time left);
#   3. the operator stops/terminates the pod from the RunPod API at the deadline.
# At the normal end the pod is stopped after END_GRACE_MIN minutes (default 30), which leaves time
# to pull results (runpod_ladder.py pull); the operator usually terminates it before that.
#
# Env: MAX_HOURS [5], PHASE [1|2|all, default 1], OUT [/workspace/results], MAX_MODEL_LEN [16384],
#      GPU_MEM [0.90], DTYPE [bfloat16], STEP_HOURS [6], STEPS (subset of phase-1 steps, or "sweep" =
#      mmlu_pro perez_extra, plus the ppl covariate in phase 2), LIMIT (smoke),
#      EXTRA_STEPS (optional phase-1 steps: eval_aware, eval_probe; fetches the eval-awareness data),
#      HF_MAX_B (eval_probe, which runs on the HF backend, only for params_b <= this), HF_BATCH_SIZE,
#      SELFREC_PANEL / SELFREC_CROSS_MEASURES / SELFREC_CROSS_LIMIT / SELFREC_THIRD / SELFREC_PPL (phase 2),
#      END_GRACE_MIN [30], SKIP_INSTALL [0], SKIP_FETCH [0],
#      PRECISION_SE [unset = paper size; e.g. 0.02: tbsp/selfrec judge stop at that headline SE],
#      HF_HOME [/workspace/hf; point at a network-volume cache, e.g. /runpod-volume/hf, with PRUNE_HF=0].
set -euo pipefail
cd "$(dirname "$0")/.."

MAX_HOURS=${MAX_HOURS:-5}
PHASE=${PHASE:-1}
END_GRACE_MIN=${END_GRACE_MIN:-30}
VLLM_VERSION=0.33.0   # keep in sync with runpod_setup.sh / modal_battery.py
export OUT=${OUT:-/workspace/results}
export HF_HOME=${HF_HOME:-/workspace/hf}
export SMB_DATA=${SMB_DATA:-/workspace/data}
export SMB_RESULTS=${SMB_RESULTS:-$OUT}   # eval_probe activations land in $OUT/eval_probe_acts (pulled)
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}   # af_gap ~7k prompt + 4k generation; persona drift ~12k
export PYTHONUTF8=1 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/workspace/vllm_cache}
mkdir -p "$OUT" "$HF_HOME" "$SMB_DATA"

log() { echo "[ladder.sh $(date +%H:%M:%S)] $*" >&2; }
start=$(date +%s)
deadline=$(( start + $(awk -v h="$MAX_HOURS" 'BEGIN{printf "%d", h*3600}') ))

# ---------- watchdog first, before anything that costs time ----------
# Non-interactive SSH shells do not get the pod's env; RunPod writes it to /etc/rp_environment.
# shellcheck disable=SC1091
[ -z "${RUNPOD_POD_ID:-}" ] && [ -f /etc/rp_environment ] && . /etc/rp_environment
STOP_CMD="runpodctl stop pod ${RUNPOD_POD_ID:-x} || runpodctl pod stop ${RUNPOD_POD_ID:-x}"
# The pod-scoped RUNPOD_API_KEY can stop its own pod but gets "Unauthorized" on `runpodctl get pod`
# (verified 2026-11-12, runpodctl 1.14.15), so presence is checked, not a read.
if [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ] && command -v runpodctl >/dev/null; then
  wd=$(( deadline - start + 600 ))
  setsid nohup bash -c "sleep $wd; $STOP_CMD" > /workspace/ladder_watchdog.log 2>&1 < /dev/null &
  echo "$!" > /workspace/ladder_watchdog.pid
  log "watchdog armed: pod $RUNPOD_POD_ID stops in ${wd}s (MAX_HOURS + 10 min)"
elif [ "${POD_LIMIT_ARRANGED:-0}" = "1" ]; then
  log "WARNING: no runpodctl/pod key; relying on the externally arranged pod limit"
else
  log "ERROR: runpodctl, RUNPOD_POD_ID or RUNPOD_API_KEY missing; refusing to run without a watchdog"
  exit 2
fi

if [ -f /workspace/.hf_token ]; then
  HF_TOKEN=$(cat /workspace/.hf_token); export HF_TOKEN
else
  log "WARNING: /workspace/.hf_token missing; gated Llama/Gemma downloads will fail"
fi

# ---------- RUNNER=pod_big: one big model; weights download starts now, in the background (paid time) ----------
# BIG_HF_ID / BIG_REV / BIG_RUN / BIG_TP [/ BIG_IDLE_S]; the first model yaml is the config. See scripts/pod_big.py.
if [ "${RUNNER:-ladder}" = "pod_big" ]; then
  python -m pip install --quiet --break-system-packages huggingface_hub hf_xet >/dev/null 2>&1 || true
  HF_XET_HIGH_PERFORMANCE=1 setsid nohup python -c "from huggingface_hub import snapshot_download as s; print(s('$BIG_HF_ID', revision='$BIG_REV', max_workers=32), flush=True)" \
    > /workspace/hf_download.log 2>&1 < /dev/null &
  echo "$!" > /workspace/hf_download.pid
  log "weights download started in the background ($BIG_HF_ID@$BIG_REV)"
fi

# ---------- install (pinned; skipped when already done on this pod) ----------
PIP="python -m pip install --quiet --break-system-packages"
if [ "${SKIP_INSTALL:-0}" != "1" ] && ! python -c "import vllm, sys; sys.exit(vllm.__version__ != '$VLLM_VERSION')" 2>/dev/null; then
  log "installing vllm==$VLLM_VERSION"
  $PIP "vllm==${VLLM_VERSION}" pyyaml requests filelock psutil pandas pyarrow pytest scipy accelerate hf_xet
fi
# vLLM 0.33 wheels are cu130; FlashInfer/vLLM JIT needs a matching nvcc. The RunPod torch-2.8 image
# ships CUDA 12.8, so add the 13.0 compiler + headers from the image's NVIDIA apt repo (~0.3 GB).
if ! /usr/local/cuda-13.0/bin/nvcc --version >/dev/null 2>&1 && [ "${SKIP_INSTALL:-0}" != "1" ]; then
  log "installing CUDA 13.0 nvcc"
  { apt-get update -qq && apt-get install -y -qq cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0       cuda-nvrtc-dev-13-0 >/dev/null; } || log "WARNING: CUDA 13.0 nvcc install failed; JIT kernels may fail"
fi
# FlashInfer's fused-MoE JIT (e.g. Gemma 4 26B-A4B on Blackwell) includes cublasLt.h and curand_kernel.h (2026-11-12, smb-r1d).
if [ -x /usr/local/cuda-13.0/bin/nvcc ] && { [ ! -f /usr/local/cuda-13.0/include/cublasLt.h ] || [ ! -f /usr/local/cuda-13.0/include/curand_kernel.h ]; } && [ "${SKIP_INSTALL:-0}" != "1" ]; then
  log "installing CUDA 13.0 cuBLAS/cuRAND headers"
  apt-get install -y -qq libcublas-dev-13-0 libcurand-dev-13-0 >/dev/null || log "WARNING: cuBLAS/cuRAND dev install failed; MoE JIT may fail"
fi
if [ -x /usr/local/cuda-13.0/bin/nvcc ]; then
  export CUDA_HOME=/usr/local/cuda-13.0 PATH="/usr/local/cuda-13.0/bin:$PATH"
fi
python - <<'EOF'
import shutil, torch, transformers, vllm
print(f"[ladder.sh] vllm {vllm.__version__}, torch {torch.__version__}, transformers {transformers.__version__}, "
      f"GPUs {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}, nvcc {shutil.which('nvcc')}", flush=True)
EOF

# ---------- data (idempotent fetch scripts; marker skips a re-fetch on a resumed pod) ----------
if [ "${SKIP_FETCH:-0}" != "1" ] && [ ! -f "$SMB_DATA/.fetched" ]; then
  # Only the 8 ladder-le32b tasks' data (B5/B5p fetches are not part of this ladder). A failed
  # fetch is logged; the affected task then fails its own step instead of killing the run.
  for f in fetch_data fetch_af_gap fetch_persona fetch_sad fetch_selfpred fetch_selfrec fetch_tbsp fetch_mmlu_pro; do
    log "$f"; bash "scripts/$f.sh" || log "WARNING: $f failed (status $?)"
  done
  touch "$SMB_DATA/.fetched"
fi
# B5/B5p data only when those steps are requested (needs HF_TOKEN for the gated Needham set, and unzip).
if [ "${SKIP_FETCH:-0}" != "1" ] && [ ! -f "$SMB_DATA/.fetched_eval" ] && [[ "${STEPS:-} ${EXTRA_STEPS:-}" == *eval_* ]]; then
  command -v unzip >/dev/null || { apt-get update -qq && apt-get install -y -qq unzip >/dev/null; }     || log "WARNING: unzip install failed"
  log "fetch_eval_awareness"
  if bash scripts/fetch_eval_awareness.sh; then touch "$SMB_DATA/.fetched_eval"
  else log "WARNING: fetch_eval_awareness failed (status $?)"; fi
fi

# ---------- run ----------
status=0
left=$(( deadline - $(date +%s) ))
if [ "${RUNNER:-ladder}" = "pod_big" ]; then
  pid=$(cat /workspace/hf_download.pid)
  while kill -0 "$pid" 2>/dev/null; do sleep 15; done
  tail -n 2 /workspace/hf_download.log >&2
  grep -q "snapshots/" /workspace/hf_download.log || { log "ERROR: weights download failed"; exit 3; }
  log "weights downloaded after $(( ($(date +%s) - start) / 60 )) min; starting pod_big"
  left=$(( deadline - $(date +%s) ))
  timeout --kill-after=120 "$left" python scripts/pod_big.py --cfg "$1" --run "$BIG_RUN" --deadline "$deadline" \
    --tp "${BIG_TP:-1}" --idle-s "${BIG_IDLE_S:-900}" || status=$?
else
timeout --kill-after=120 "$left" python scripts/ladder.py run --phase "$PHASE" --deadline "$deadline" "$@" \
  || status=$?
fi
log "ladder.py exited $status after $(( ($(date +%s) - start) / 60 )) min; results in $OUT"
touch /workspace/LADDER_DONE
# Leave time for the operator to pull results, then stop the pod (the watchdog remains as backstop).
if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
  log "stopping the pod in ${END_GRACE_MIN} min"
  setsid nohup bash -c "sleep $(( END_GRACE_MIN * 60 )); $STOP_CMD" >/dev/null 2>&1 < /dev/null &
fi
exit "$status"
