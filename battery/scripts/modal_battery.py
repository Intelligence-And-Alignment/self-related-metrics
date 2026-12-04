"""Run battery jobs on Modal (serverless GPUs, per-second billing).

Nothing here runs without an explicit go-ahead. The CLI refuses to launch
unless --go is passed; without it, it prints the plan and exits.

One-time setup (Eli):
    pip install modal            # in llm_env
    modal token new              # browser login
    modal secret create smb-hf HF_TOKEN=<token>   # gated Llama/Gemma downloads
    (set a workspace spend limit in the Modal dashboard)

Launch (from SelfModelScaling/):
    modal run scripts/modal_battery.py --gpu L40S --max-hours 3            # prints plan only
    modal run scripts/modal_battery.py --gpu L40S --max-hours 3 --go       # runs the pilot
Fetch results (small JSONL; large artifacts are committed to the volume as they are written):
    modal volume get smb-workspace results ./results/modal

HARD LIMITS
- The Modal function timeout is max_hours + 10 min: Modal kills the container at that point, and
  billing stops when the container exits. pilot.sh additionally bounds every step by the time left.
- A background thread commits the volume every COMMIT_EVERY_S seconds, so results and large outputs
  persist as they are produced (no end-of-run copy while the GPU idles).
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent  # SelfModelScaling/
VLLM_VERSION = "0.33.0"  # keep in sync with scripts/runpod_setup.sh
COMMIT_EVERY_S = 300

app = modal.App("smbattery")
workspace = modal.Volume.from_name("smb-workspace", create_if_missing=True)

image = (
    # CUDA devel base: vLLM/FlashInfer JIT-compile some kernels at runtime and need nvcc (debian_slim
    # has none; 2026-11-11 the FlashInfer sampler failed engine start). Matches torch cu130.
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "curl", "unzip", "p7zip-full", "procps")
    .pip_install(f"vllm=={VLLM_VERSION}", "pyyaml", "requests", "filelock", "psutil", "pandas",
                 "pyarrow", "pytest", "scipy")
    .env({"PYTHONUTF8": "1", "CUDA_HOME": "/usr/local/cuda", "VLLM_USE_FLASHINFER_SAMPLER": "0",
          "HF_HOME": "/workspace/hf", "OUT": "/workspace/results",
          "SMB_DATA": "/workspace/data", "POD_LIMIT_ARRANGED": "1", "ALLOW_EPHEMERAL_OUT": "1"})
    # Code goes in last so code edits don't rebuild the dependency layers. Data and results are
    # fetched/written on the volume, never uploaded from the PC.
    .add_local_dir(str(HERE), remote_path="/root/SelfModelScaling",
                   ignore=["data", "results", "**/__pycache__", ".pytest_cache"])
)


def _committer(stop: threading.Event):
    while not stop.wait(COMMIT_EVERY_S):
        try:
            workspace.commit()
        except Exception as e:  # never let a commit failure kill the run
            print(f"[modal_battery] volume commit failed: {e}", flush=True)


# cpu/memory: Modal's defaults are tiny; vLLM needs host RAM to load weights. retries=0: a preempted
# or failed run is not silently re-billed; results committed so far stay on the volume.
@app.function(image=image, volumes={"/workspace": workspace},
              secrets=[modal.Secret.from_name("smb-hf")], timeout=3 * 3600 + 600,
              cpu=4, memory=32768, retries=0)
def pilot(max_hours: int, script: str = "scripts/pilot.sh") -> str:
    stop = threading.Event()
    t = threading.Thread(target=_committer, args=(stop,), daemon=True)
    t.start()
    env = dict(os.environ, MAX_HOURS=str(int(max_hours)))  # pilot.sh does integer hour math
    try:
        # Code is uploaded from a Windows checkout: strip CRLF from shell scripts, or bash reads
        # "set -euo pipefail\r" as an invalid option and every step aborts (happened 2026-11-11).
        subprocess.run("sed -i 's/\\r$//' scripts/*.sh", shell=True, check=True,
                       cwd="/root/SelfModelScaling")
        r = subprocess.run(["bash", script], cwd="/root/SelfModelScaling", env=env)
        return f"{script} exited {r.returncode}"
    finally:
        stop.set()
        workspace.commit()


PREFLIGHT_PY = r"""
import importlib, json, os, sys, yaml
from transformers import AutoConfig, AutoTokenizer
import vllm
print(f"[preflight] vllm {vllm.__version__}")
fields = getattr(vllm.SamplingParams, "__struct_fields__", None) or []
print(f"[preflight] SamplingParams has logprob_token_ids: {'logprob_token_ids' in fields}")
import shutil, vllm.envs as venvs
print(f"[preflight] nvcc: {shutil.which('nvcc') or os.path.exists('/usr/local/cuda/bin/nvcc')}; "
      f"VLLM_USE_FLASHINFER_SAMPLER known: {'VLLM_USE_FLASHINFER_SAMPLER' in dir(venvs)} "
      f"value={getattr(venvs, 'VLLM_USE_FLASHINFER_SAMPLER', None)!r}")
from smbattery.tasks import TASKS
for name in sorted(TASKS):
    print(f"[preflight] task {name}: {TASKS[name]}")
mml = int(os.environ.get("MAX_MODEL_LEN", "16384"))
bad = []
for y in sys.argv[1:]:
    d = yaml.safe_load(open(y, encoding="utf-8"))
    try:
        cfg = AutoConfig.from_pretrained(d["hf_id"])
        tc = getattr(cfg, "text_config", None) or cfg
        mpe = getattr(tc, "max_position_embeddings", None)
        tok = AutoTokenizer.from_pretrained(d["hf_id"])
        msgs = [{"role": "user", "content": "Hi"}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                      **(d.get("chat_template_kwargs") or {}))
        flag = "" if (mpe is None or mpe >= mml) else f"  <-- max_position_embeddings {mpe} < {mml}"
        print(f"[preflight] {d['name']}: {type(cfg).__name__} mpe={mpe}{flag} template={txt[-60:]!r}")
        if flag:
            bad.append(d["name"])
    except Exception as e:
        print(f"[preflight] FAIL {d['name']}: {type(e).__name__}: {e}")
        bad.append(d["name"])
print(f"[preflight] model problems: {bad or 'none'}")
"""


@app.function(image=image, volumes={"/workspace": workspace},
              secrets=[modal.Secret.from_name("smb-hf")], timeout=1800, cpu=4, memory=16384,
              retries=0)
def preflight() -> str:
    """CPU-only dry run of everything pilot.sh needs except the GPU: fetch scripts into the volume,
    task/vllm imports, tokenizer + config + chat template for each pilot model, the non-parity tests."""
    cwd = "/root/SelfModelScaling"
    sh = lambda c: subprocess.run(c, shell=True, cwd=cwd, executable="/bin/bash").returncode
    sh("sed -i 's/\\r$//' scripts/*.sh")
    res = {}
    try:
        for f in sorted(Path(cwd, "scripts").glob("fetch_*.sh")):
            res[f.name] = sh(f"bash scripts/{f.name}")
            print(f"[preflight] {f.name} exit {res[f.name]}", flush=True)
        workspace.commit()
        models = " ".join(f"configs/models/{m}.yaml" for m in
                          ("qwen3-0.6b", "llama3.2-1b", "gemma3-1b", "olmo3-7b-instruct",
                           "llama3.1-8b", "qwen3-8b"))
        Path("/tmp/pf.py").write_text(PREFLIGHT_PY)
        res["imports_models"] = sh(f"PYTHONPATH=. python /tmp/pf.py {models}")
        res["pytest"] = sh("timeout 900 python -m pytest -q -k 'not parity' 2>&1 | tail -n 40; "
                           "exit ${PIPESTATUS[0]}")
    finally:
        workspace.commit()
    return json.dumps(res)


@app.local_entrypoint()
def main(gpu: str = "L40S", max_hours: int = 3, go: bool = False, preflight_only: bool = False,
         script: str = "scripts/pilot.sh"):
    if preflight_only:
        print(preflight.remote())
        return
    timeout_s = int(max_hours * 3600) + 600
    print(f"[plan] venue=Modal gpu={gpu} x1 max_hours={max_hours} "
          f"(container killed at {timeout_s / 3600:.2f} h); volume smb-workspace; job={script}")
    if not go:
        print("[plan] dry run: pass --go after the user has approved this launch")
        return
    fn = pilot.with_options(gpu=gpu, timeout=timeout_s)
    print(fn.remote(max_hours, script))
