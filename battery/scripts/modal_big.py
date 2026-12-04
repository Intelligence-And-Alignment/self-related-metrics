"""Large-model battery on Modal: weights downloaded off-GPU, one GPU container, one engine load,
hot-fixable steps. Template for every model too big for a single pod GPU (Qwen3.5-397B, Llama-405B,
Kimi-K2.5, DeepSeek, Mistral Large 3); everything model-specific comes from configs/models/<name>.yaml.

This file is both the Modal app (deploy it) and the local controller (run it with python):

    modal deploy scripts/modal_big.py                       # (re)deploy the app; costs nothing idle
    python scripts/modal_big.py push-code                   # SelfModelScaling code -> Volume smb-code
    python scripts/modal_big.py download --cfg configs/models/X.yaml       # CPU: weights + data
    python scripts/modal_big.py put-gens --run R --files a.jsonl b.jsonl   # phase-2 authors' texts
    python scripts/modal_big.py serve --cfg ... --run R --gpu H200:8 --tp 8 --hours 3.4   # GPU, billing!
    python scripts/modal_big.py enqueue --run R --op step --key perez --env PRECISION_SE=0.02
    python scripts/modal_big.py status --run R [--follow]
    python scripts/modal_big.py abort --run R --key perez   # stop the running step at its next call
    python scripts/modal_big.py stop --run R                # clean exit after the current command
    python scripts/modal_big.py pull --run R --dest results/modal/<model>
    modal app stop smb-big                                  # emergency stop of everything

Volumes: smb-weights (HF cache, HF_HOME=/weights/hf), smb-workspace (data + results:
/workspace/data-big, /workspace/big/<run>/results), smb-code (the code, synced per command).
Live channel: modal.Queue "smb-big-q" (partition = run) for commands, modal.Dict "smb-big-status"
for events and heartbeats.

HARD LIMITS
- serve takes an absolute deadline (epoch s). A watchdog thread os._exit()s the container at the
  deadline whatever the main thread is doing, and Modal's own timeout (= hours + 5 min) backs it up.
  A preempted container that Modal reschedules sees the same deadline, so a reschedule cannot extend
  the total. retries=0.
- The server exits by itself after IDLE_S seconds with no command (default 20 min), so a forgotten
  container stops billing.
- Every step has a SIGALRM budget (when the function runs in the main thread) and the gate.
Billing: GPU per second plus CPU and memory: cpu=(request, limit) and memory=(request, limit) bound
the worst case. Check with `modal billing report` afterwards.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent  # SelfModelScaling/
APP = "smb-big"
VLLM_VERSION = "0.33.0"  # keep in sync with ladder.sh / modal_battery.py
CODE_DIRS = ("smbattery", "scripts", "configs", "items", "tests")
COMMIT_EVERY_S = 120

app = modal.App(APP)
weights = modal.Volume.from_name("smb-weights", create_if_missing=True)
workspace = modal.Volume.from_name("smb-workspace", create_if_missing=True)
code_vol = modal.Volume.from_name("smb-code", create_if_missing=True)
QNAME, DNAME = "smb-big-q", "smb-big-status"

image = (
    # CUDA devel base: vLLM/FlashInfer JIT-compile kernels at runtime and need nvcc + cuBLAS/cuRAND
    # headers (all in the devel image). Matches torch cu130.
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "curl", "unzip", "p7zip-full", "procps")
    .pip_install(f"vllm=={VLLM_VERSION}", "pyyaml", "requests", "filelock", "psutil", "pandas",
                 "pyarrow", "pytest", "scipy", "accelerate", "hf_xet")
    .env({"PYTHONUTF8": "1", "CUDA_HOME": "/usr/local/cuda", "VLLM_USE_FLASHINFER_SAMPLER": "0",
          "HF_HOME": "/weights/hf", "HF_XET_CACHE": "/tmp/xet", "HF_XET_HIGH_PERFORMANCE": "1",
          "SMB_DATA": "/workspace/data-big", "VLLM_CACHE_ROOT": "/tmp/vllm_cache",
          "TOKENIZERS_PARALLELISM": "false"})
)
hf_secret = modal.Secret.from_name("smb-hf")
LIVE = Path("/root/live")


# ================================================================ container helpers

def _status():
    return modal.Dict.from_name(DNAME, create_if_missing=True)


def _poster(run: str):
    d = _status()
    lock = threading.Lock()

    def post(rec: dict):
        rec = {"t": round(time.time(), 1), **rec}
        print(f"[bigrun] {json.dumps(rec)[:4000]}", flush=True)
        with lock:
            try:
                ev = d.get(f"{run}:events", []) or []
                ev.append(rec)
                d[f"{run}:events"] = ev[-500:]
            except Exception as e:
                print(f"[bigrun] status post failed: {e}", flush=True)
    return post


def _sync_code() -> None:
    """Volume smb-code -> /root/live (fresh copy of the pushed tree); CRLF stripped from .sh."""
    try:
        code_vol.reload()
    except Exception as e:
        print(f"[modal_big] code volume reload failed: {e}", flush=True)
    src = Path("/code/SelfModelScaling")
    if LIVE.exists():
        shutil.rmtree(LIVE)
    shutil.copytree(src, LIVE)
    for f in LIVE.rglob("*.sh"):
        f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
    if str(LIVE) not in sys.path:
        sys.path.insert(0, str(LIVE))


def _reload_modules():
    """Drop every smbattery module so the next import reads the synced code."""
    import importlib
    for m in [m for m in sys.modules if m == "smbattery" or m.startswith("smbattery.")]:
        del sys.modules[m]
    importlib.invalidate_caches()
    import smbattery.bigrun as br
    return br


def _committer(stop: threading.Event):
    while not stop.wait(COMMIT_EVERY_S):
        try:
            workspace.commit()
        except Exception as e:
            print(f"[modal_big] workspace commit failed: {e}", flush=True)


def _watchdog(deadline: float, post):
    def run():
        while time.time() < deadline:
            time.sleep(min(30, max(1, deadline - time.time())))
        post({"event": "watchdog_deadline", "msg": "deadline reached; exiting container"})
        try:
            workspace.commit()
        except Exception:
            pass
        os._exit(3)
    threading.Thread(target=run, daemon=True).start()


# ================================================================ download (CPU)

ARCH_CHECK = r"""
import json, sys, torch, transformers
from transformers import AutoConfig, AutoModelForCausalLM
path = sys.argv[1]
cfg = AutoConfig.from_pretrained(path)
rep = {"transformers": transformers.__version__, "config": type(cfg).__name__,
       "architectures": getattr(cfg, "architectures", None)}
try:
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg)
    rep["auto_causal_lm"] = type(m).__name__
    keys = set(m.state_dict())
    idx = json.load(open(f"{path}/model.safetensors.index.json"))["weight_map"]
    ck = set(idx)
    rep["n_model_keys"], rep["n_ckpt_keys"] = len(keys), len(ck)
    rep["model_key_examples"] = sorted(keys)[:3]
    rep["ckpt_key_examples"] = sorted(k for k in ck if "layers.0." in k)[:3]
    rep["direct_overlap"] = len(keys & ck)
except Exception as e:
    rep["auto_causal_lm_error"] = f"{type(e).__name__}: {e}"[:800]
print("ARCH " + json.dumps(rep))
"""


@app.function(image=image, volumes={"/weights": weights, "/workspace": workspace, "/code": code_vol},
              secrets=[hf_secret], cpu=8, memory=32768, timeout=4 * 3600, retries=0)
def download(hf_id: str, name: str, revision: str | None = None, fetch_data: bool = True,
             data_steps: str = "fetch_data fetch_af_gap fetch_persona fetch_sad fetch_selfpred "
                               "fetch_selfrec fetch_tbsp fetch_eval_awareness",
             ignore_patterns: list[str] | None = None) -> dict:
    from huggingface_hub import HfApi, snapshot_download
    post = _poster(f"dl:{name}")
    t0 = time.time()
    sha = HfApi().model_info(hf_id, revision=revision).sha
    post({"event": "download_start", "hf_id": hf_id, "sha": sha})
    stop = threading.Event()

    def commit_loop():
        while not stop.wait(300):
            try:
                weights.commit()
            except Exception as e:
                print(f"weights commit: {e}", flush=True)
    threading.Thread(target=commit_loop, daemon=True).start()
    data_proc = None
    if fetch_data:
        _sync_code()
        cmd = " ; ".join(f"echo '== {s}'; bash scripts/{s}.sh || echo 'FAILED {s}'" for s in data_steps.split())
        data_proc = subprocess.Popen(["bash", "-c", cmd], cwd=LIVE, stdout=open("/tmp/fetch.log", "w"),
                                     stderr=subprocess.STDOUT, env=dict(os.environ))
    # Whole repo: offline loads (HF_HUB_OFFLINE in serve) refuse a snapshot with files missing
    # (huggingface_hub IncompleteSnapshotError), even README/LICENSE.
    path = snapshot_download(hf_id, revision=sha, max_workers=32, ignore_patterns=ignore_patterns)
    stop.set()
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    dl_s = round(time.time() - t0, 1)
    post({"event": "weights_done", "gb": round(size / 1e9, 1), "seconds": dl_s})
    arch = subprocess.run([sys.executable, "-c", ARCH_CHECK, path], capture_output=True, text=True,
                          timeout=1800)
    arch_line = next((l[5:] for l in arch.stdout.splitlines() if l.startswith("ARCH ")), arch.stderr[-1500:])
    data_log = ""
    if data_proc is not None:
        data_proc.wait(timeout=3600)
        data_log = Path("/tmp/fetch.log").read_text(errors="replace")[-4000:]
        workspace.commit()
    man = {"name": name, "hf_id": hf_id, "revision": sha, "path": path, "bytes": size,
           "download_s": dl_s, "arch_check": arch_line, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path("/weights/manifests").mkdir(parents=True, exist_ok=True)
    Path(f"/weights/manifests/{name}.json").write_text(json.dumps(man, indent=2))
    weights.commit()
    post({"event": "download_done", **{k: man[k] for k in ("bytes", "download_s", "revision")},
          "arch_check": arch_line[:1500], "data_failures": [l for l in data_log.splitlines() if "FAILED" in l]})
    return {**man, "data_log_tail": data_log[-1500:]}


# ================================================================ serve (GPU)

@app.function(image=image, volumes={"/weights": weights, "/workspace": workspace, "/code": code_vol},
              secrets=[hf_secret], gpu="H200:8", cpu=(16, 24), memory=(131072, 393216),
              timeout=int(3.4 * 3600) + 300, retries=0)
def serve(src_yaml: str, run: str, deadline: float, tp: int = 8, idle_s: int = 1200,
          env: dict | None = None) -> str:
    import queue
    import threading as th
    post = _poster(run)
    state = None
    # Single-owner guard: only the call the controller recorded last may run this run's queue, so a
    # cancelled-but-still-pending older spawn that gets scheduled later exits at once (no double billing).
    # The controller records the call id right after spawn, so a warm container can start first:
    # re-read the owner for up to 60 s before refusing.
    me = modal.current_function_call_id()
    for _ in range(12):
        owner = _status().get(f"{run}:call")
        if not owner or owner == me:
            break
        time.sleep(5)
    if owner and me != owner:
        post({"event": "refused", "msg": f"call {me} is not the owner {owner} of run {run}"})
        return "not owner"
    if time.time() > deadline - 300:
        post({"event": "refused", "msg": "deadline already (nearly) passed; a reschedule after preemption?"})
        return "past deadline"
    _watchdog(deadline, post)
    os.environ.update({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1", **(env or {})})
    out = Path(f"/workspace/big/{run}/results")
    out.mkdir(parents=True, exist_ok=True)
    os.environ["OUT"] = str(out)
    os.environ["SMB_RESULTS"] = str(out)
    stop = th.Event()
    th.Thread(target=_committer, args=(stop,), daemon=True).start()
    d = _status()
    get_flag = lambda k: d.get(f"{run}:{k}")  # noqa: E731
    q = modal.Queue.from_name(QNAME, create_if_missing=True)
    can_alarm = th.current_thread() is th.main_thread()
    name = Path(src_yaml).stem
    try:
        man = json.loads(Path(f"/weights/manifests/{name}.json").read_text())
        revision = man["revision"]
    except Exception:
        revision = None
    post({"event": "container_start", "gpu_used_mib": None, "can_alarm": can_alarm, "revision": revision,
          "deadline": deadline})
    if tp == 0:  # GPU fallback list with different counts: TP = GPUs actually placed
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        tp = len([l for l in r.stdout.splitlines() if l.startswith("GPU ")])
        post({"event": "tp_auto", "tp": tp, "gpus": r.stdout.strip()[:400]})
    _sync_code()
    br = _reload_modules()
    state = br.State(src_yaml, run, out, deadline, tp, post, get_flag, can_alarm, revision)
    try:
        br.load(state)
        last = time.time()
        while time.time() < deadline - 60:
            d[f"{run}:hb"] = {"t": time.time(), "busy": False}
            try:
                cmd = q.get(timeout=30, partition=run)
            except queue.Empty:
                cmd = None
            if cmd is None:
                if time.time() - last > idle_s:
                    post({"event": "idle_exit", "idle_s": idle_s})
                    break
                continue
            post({"event": "cmd", "cmd": {k: v for k, v in cmd.items() if k != "code"}})
            if cmd.get("op") == "stop":
                break
            d[f"{run}:hb"] = {"t": time.time(), "busy": True, "cmd": cmd.get("op"), "key": cmd.get("key")}
            _sync_code()
            br = _reload_modules()
            br.rebind(state)
            br.handle(state, cmd)
            try:
                workspace.commit()
            except Exception as e:
                print(f"commit: {e}", flush=True)
            last = time.time()
    except BaseException as e:
        import traceback
        post({"event": "server_error", "error": f"{type(e).__name__}: {e}"[:1500],
              "tb": traceback.format_exc()[-3000:]})
    finally:
        try:
            if state is not None and state.backend is not None:
                state.backend.close()
        except Exception:
            pass
        stop.set()
        try:
            workspace.commit()
        except Exception:
            pass
        post({"event": "container_exit", "timings": state.timings if state else None})
    return json.dumps(state.timings if state else {})


# GPU fallback list (with_options takes only one GPU type): first type that schedules wins. The
# timeout is sized from the most expensive type (B200:8 ~$54/h worst case incl. cpu/mem limits).
FALLBACK_HOURS = 2.65


@app.function(image=image, volumes={"/weights": weights, "/workspace": workspace, "/code": code_vol},
              secrets=[hf_secret], gpu=["H200:8", "B200:8"], cpu=(16, 24), memory=(131072, 393216),
              timeout=int(FALLBACK_HOURS * 3600) + 300, retries=0)
def serve_h200_b200(src_yaml: str, run: str, deadline: float, tp: int = 8, idle_s: int = 1200,
                    env: dict | None = None) -> str:
    return serve.local(src_yaml, run, deadline, tp, idle_s, env)


# FP8 checkpoints (~400 GB): any of these fits; TP from the GPUs placed (--tp 0). Worst-case price is
# H100:8 ($31.6/h GPU + cpu/mem limits ~$4.2/h = ~$35.8/h), so the timeout is sized from it.
FP8_HOURS = 3.6


@app.function(image=image, volumes={"/weights": weights, "/workspace": workspace, "/code": code_vol},
              secrets=[hf_secret], gpu=["H100:8", "H200:4"], cpu=(16, 24), memory=(131072, 393216),
              timeout=int(FP8_HOURS * 3600) + 300, retries=0)
def serve_fp8(src_yaml: str, run: str, deadline: float, tp: int = 0, idle_s: int = 1200,
              env: dict | None = None) -> str:
    return serve.local(src_yaml, run, deadline, tp, idle_s, env)


# ================================================================ local controller

def _py_files() -> list[tuple[Path, str]]:
    out = []
    for d in CODE_DIRS:
        for p in (HERE / d).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts:
                out.append((p, f"/SelfModelScaling/{p.relative_to(HERE).as_posix()}"))
    for f in ("pytest.ini", "README.md"):
        if (HERE / f).exists():
            out.append((HERE / f, f"/SelfModelScaling/{f}"))
    return out


def cli(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("push-code")
    p = sub.add_parser("download")
    p.add_argument("--cfg", required=True)
    p.add_argument("--no-data", action="store_true")
    p.add_argument("--ignore", nargs="*", default=None, help="snapshot ignore_patterns, e.g. 'original/*'")
    p.add_argument("--wait", action="store_true")
    p = sub.add_parser("serve")
    p.add_argument("--cfg", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--gpu", default="H200:8")
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--cpu", type=float, nargs=2, default=(16, 24))
    p.add_argument("--mem-gib", type=int, nargs=2, default=(128, 384))
    p.add_argument("--idle-s", type=int, default=1200)
    p.add_argument("--env", nargs="*", default=[], help="KEY=VALUE for the container (GPU_MEM, MAX_MODEL_LEN)")
    p.add_argument("--go", action="store_true", help="actually launch (billing starts)")
    p = sub.add_parser("enqueue")
    p.add_argument("--run", required=True)
    p.add_argument("--op", required=True)
    p.add_argument("--key", nargs="*", default=[None], help="one command per key (op step)")
    p.add_argument("--env", nargs="*", default=[])
    p.add_argument("--json", default="{}", help="extra command fields as JSON")
    p.add_argument("--code-file", default=None, help="op exec: file whose text is run")
    for c in ("status", "stop", "abort", "clear"):
        p = sub.add_parser(c)
        p.add_argument("--run", required=True)
        p.add_argument("--key", default="*")
        p.add_argument("--follow", action="store_true")
        p.add_argument("--new-only", action="store_true", help="with --follow: skip events already posted")
        p.add_argument("--n", type=int, default=15)
    p = sub.add_parser("put-gens")
    p.add_argument("--run", required=True)
    p.add_argument("--files", nargs="+", required=True)
    p = sub.add_parser("pull")
    p.add_argument("--run", required=True)
    p.add_argument("--dest", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "push-code":
        files = _py_files()
        with code_vol.batch_upload(force=True) as b:
            for src, dst in files:
                b.put_file(str(src), dst)
        print(f"pushed {len(files)} files to smb-code")
        return 0
    if a.cmd == "download":
        import yaml
        d = yaml.safe_load(Path(a.cfg).read_text(encoding="utf-8"))
        fn = modal.Function.from_name(APP, "download")
        call = fn.spawn(d["hf_id"], d["name"], d.get("revision"), not a.no_data, ignore_patterns=a.ignore)
        print(f"download spawned: {call.object_id}")
        if a.wait:
            print(json.dumps(call.get(), indent=2))
        return 0
    if a.cmd == "serve":
        hours = a.hours
        deadline = time.time() + hours * 3600
        env = dict(kv.split("=", 1) for kv in a.env)
        n_gpu = int(a.gpu.split(",")[0].split(":")[1]) if ":" in a.gpu else 1
        print(f"[plan] run={a.run} gpu={a.gpu} tp={a.tp} cpu={a.cpu} mem={a.mem_gib} GiB hours={hours} "
              f"deadline={time.strftime('%H:%M:%S', time.localtime(deadline))} env={env} ({n_gpu} GPUs)")
        if not a.go:
            print("[plan] dry run; pass --go to launch (billing starts)")
            return 0
        # "H200:8,B200:8": Modal GPU fallback list, first type that schedules wins. Size --hours from
        # the most expensive type in the list so the cap holds whichever is placed.
        if a.gpu == "H100:8,H200:4":
            if hours > FP8_HOURS:
                raise SystemExit(f"--hours {hours} > FP8_HOURS {FP8_HOURS}")
            call = modal.Function.from_name(APP, "serve_fp8").spawn(
                a.cfg.replace("\\", "/"), a.run, deadline, 0, a.idle_s, env)
            _status()[f"{a.run}:call"] = call.object_id
            print(f"serve_fp8 (H100:8 or H200:4) spawned: {call.object_id}")
            return 0
        if a.gpu == "H200:8,B200:8":
            if hours > FALLBACK_HOURS:
                raise SystemExit(f"--hours {hours} > FALLBACK_HOURS {FALLBACK_HOURS} (the function timeout)")
            call = modal.Function.from_name(APP, "serve_h200_b200").spawn(
                a.cfg.replace("\\", "/"), a.run, deadline, a.tp, a.idle_s, env)
            _status()[f"{a.run}:call"] = call.object_id
            print(f"serve (H200:8 or B200:8) spawned: {call.object_id}")
            return 0
        # Function.with_options takes a single GPU string only: fallback lists need a deployed function
        # (serve_fp8, serve_h200_b200 above).
        if "," in a.gpu:
            raise SystemExit(f"--gpu {a.gpu}: no deployed function for this fallback list")
        gpu = a.gpu
        fn =modal.Function.from_name(APP, "serve").with_options(
            gpu=gpu, cpu=tuple(a.cpu), memory=(a.mem_gib[0] * 1024, a.mem_gib[1] * 1024),
            timeout=int(hours * 3600) + 300)
        call = fn.spawn(a.cfg.replace("\\", "/"), a.run, deadline, a.tp, a.idle_s, env)
        _status()[f"{a.run}:call"] = call.object_id
        print(f"serve spawned: {call.object_id}")
        return 0
    q = modal.Queue.from_name(QNAME, create_if_missing=True)
    d = _status()
    if a.cmd == "enqueue":
        env = dict(kv.split("=", 1) for kv in a.env)
        extra = json.loads(a.json)
        for k in a.key:
            c = {"op": a.op, **({"key": k} if k else {}), **({"env": env} if env else {}), **extra}
            if a.code_file:
                c["code"] = Path(a.code_file).read_text(encoding="utf-8")
            q.put(c, partition=a.run)
            print(f"queued {json.dumps({x: y for x, y in c.items() if x != 'code'})}")
        return 0
    if a.cmd == "stop":
        q.put({"op": "stop"}, partition=a.run)
        print("stop queued")
        return 0
    if a.cmd == "abort":
        d[f"{a.run}:abort"] = a.key
        print(f"abort flag set: {a.key}")
        return 0
    if a.cmd == "clear":
        d[f"{a.run}:abort"] = None
        q.clear(partition=a.run)
        print("abort flag and queue cleared")
        return 0
    if a.cmd == "status":
        seen = len(d.get(f"{a.run}:events", []) or []) if a.new_only else 0
        while True:
            ev = d.get(f"{a.run}:events", []) or []
            hb = d.get(f"{a.run}:hb")
            new = ev[seen:] if a.follow else ev[-a.n:]
            for e in new:
                print(json.dumps(e)[:1500])
            seen = len(ev)
            if not a.follow:
                print(f"heartbeat: {hb}; queue length {q.len(partition=a.run)}")
                return 0
            time.sleep(20)
    if a.cmd == "put-gens":
        with workspace.batch_upload(force=True) as b:
            for f in a.files:
                b.put_file(f, f"/big/{a.run}/results/selfrec_generations/{Path(f).name}")
        print(f"uploaded {len(a.files)} generation files")
        return 0
    if a.cmd == "pull":
        dest = Path(a.dest)
        dest.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "smb-workspace",
                            f"big/{a.run}/results", str(dest)])
        return r.returncode
    return 1


if __name__ == "__main__":
    sys.exit(cli())
