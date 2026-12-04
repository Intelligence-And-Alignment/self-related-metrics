"""Local launcher for ladder pods on RunPod (task "ladder-le32b"). Pod create/stop/delete go through
the RunPod MCP tools (no RunPod API key on this PC); this script does everything over SSH.

    python scripts/runpod_ladder.py body --name smb-ladder-a --gpu pro6000 --all --volume-gb 150
        -> ordered create-pod attempts (COMMUNITY across the class's GPU preference list, then
           SECURE across it), each with its $/h and the JSON body for MCP create-pod
    python scripts/runpod_ladder.py body --name smb-ladder-a --gpu "NVIDIA L40S" --cloud SECURE
        -> one body (no secrets in it; startSsh uses the registered key)
    python scripts/runpod_ladder.py push   --host IP --port P --max-hours 5 --phase 1 configs/models/llama3.1-8b.yaml ...
        [--env K=V]... [--upload LOCAL=REMOTE]...   (repeat the flag for each value)
        -> uploads `git archive HEAD` of SelfModelScaling/ and the HF token (from .env, over ssh stdin,
           never printed), then starts scripts/ladder.sh detached (log: /workspace/ladder.log)
    python scripts/runpod_ladder.py status --host IP --port P
    python scripts/runpod_ladder.py pull   --host IP --port P --dest results/runpod/<tag>
        -> streams /workspace/results + logs into the local dest (tar over ssh); safe to repeat
    python scripts/runpod_ladder.py plan --hours-per-b 0.08 --base-hours 0.6 --cap 8   [models...]
        -> packs models into pods by GPU class with an hour estimate per model

Creating a pod, community first. Pods are created with the MCP create-pod tool, so the retry loop
is the operator's (an agent's), not this script's:
  1. `body --gpu <class> --all` lists the attempts in order. Optionally prune it with one read per
     cloud: list-gpu-types include=AVAILABILITY product=POD cloud=COMMUNITY minCudaVersion=13.0
     (then cloud=SECURE), skipping GPUs whose availability is NONE.
  2. create-pod with the first attempt's body; on a capacity refusal (no instances / not enough
     free GPUs / no host matching the CUDA floor), take the next attempt. Any other error (image,
     auth, quota, schema) stops the loop: fix it rather than walking the list.
  3. Record the price of the attempt that succeeded in the run ledger. A fallback to SECURE or a
     pricier GPU must still fit the task budget; otherwise stop and ask.
  Community hosts have no SLA: same watchdog and step limits, and `pull` often (copy-off rule).

Shared HF cache: decided against (2026-11-12). Phase-1 download+load took 80-1000 s per model
(about 1.8 GPU-h, ~$3 for all 26 loads, ~2% of phase-1 cost); only phase 2 downloads again. A
network volume pins every pod to its data center while CUDA >= 13 capacity is the binding
constraint (phase 1 found no community capacity at all); a global volume has no data center but
RunPod's own probe read ~60-120 MB/s, slower than the HF CDN. If a ladder does run inside one data
center, mount a volume there and push with --env HF_HOME=<mount>/hf PRUNE_HF=0 (ladder.sh and
ladder.py honour both; prune_hf_cache only deletes with PRUNE_HF=1, the default).

Pod settings: CUDA-13 devel image, gpu.minCudaVersion 13.0 (cu130 vLLM 0.33 does
not run on 12.x hosts), persistent /workspace volume (stopping keeps results), 22/tcp for SSH.
The hard limit is the watchdog in ladder.sh (runpodctl stop at MAX_HOURS + 10 min).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # SelfModelScaling/
REPO = HERE.parent
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"  # sshd + runpodctl; the cu1300 *cluster* image failed docker create on 2 hosts (2026-11-12). vLLM wheels bring cu130 torch; host must be CUDA >= 13.0
KEY = Path.home() / ".ssh" / "runpod_ed25519"
REMOTE = "/workspace/repo/SelfModelScaling"

# GPU classes for packing: (catalog id, $/h community, VRAM GB); list-gpu-types 2026-11-12
GPUS = {
    "pro6000": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 1.69, 96),
    "l40s": ("NVIDIA L40S", 0.79, 48),
    "6000ada": ("NVIDIA RTX 6000 Ada Generation", 0.74, 48),
    "h100": ("NVIDIA H100 80GB HBM3", 2.69, 80),
}

CLOUDS = ("COMMUNITY", "SECURE")  # community first: cheaper, but scarce on CUDA >= 13 hosts
# Per GPU class, catalog ids in preference order (fast Ada/Blackwell first, then cheaper but slower
# Ampere, then a bigger card as last resort) with ($/h community, $/h secure) from list-gpu-types
# 2026-11-12 (None = not offered on that cloud). "l40s" = <= 9B models (48 GB); "pro6000" = 14B-32B
# (>= 94 GB: 80 GB cards leave too little KV cache for 32B bf16 at 16k context).
GPU_PREFS = {
    "l40s": [("NVIDIA L40S", 0.79, 1.09), ("NVIDIA RTX 6000 Ada Generation", 0.74, 0.99),
             ("NVIDIA L40", 0.69, 0.82), ("NVIDIA RTX PRO 5000 Blackwell", 0.82, 0.96),
             ("NVIDIA RTX A6000", 0.33, 0.59), ("NVIDIA A40", 0.35, 0.59),
             ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 1.69, 2.49)],
    "pro6000": [("NVIDIA RTX PRO 6000 Blackwell Server Edition", 1.69, 2.49),
                ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 1.69, 2.59),
                ("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", 1.64, None),
                ("NVIDIA H100 NVL", 2.59, 3.19), ("NVIDIA H200", 3.59, 5.29)],
}


# ---------------------------------------------------------------- create-pod body

def pod_body(name: str, gpu_id: str, volume_gb: int = 150, disk_gb: int = 60,
             cloud: str = "SECURE", gpu_count: int = 1) -> dict:
    if cloud not in CLOUDS:
        raise ValueError(f"cloud {cloud!r} not in {CLOUDS}")
    return {
        "name": name,
        "image": IMAGE,
        "cloud": cloud,
        "gpu": {"id": gpu_id, "count": gpu_count, "minCudaVersion": "13.0"},
        "disk": disk_gb,
        "mounts": {"persistent": {"size": volume_gb, "path": "/workspace"}},
        "ports": ["22/tcp"],
        "startSsh": True,
        "env": {"PYTHONUTF8": "1"},
    }


def pod_bodies(name: str, gpu: str, volume_gb: int = 150, disk_gb: int = 60,
               clouds=CLOUDS, gpu_count: int = 1) -> list[dict]:
    """Ordered create-pod attempts, cloud-major: every GPU of the class's preference list on
    COMMUNITY, then the same list on SECURE. gpu = a class in GPU_PREFS or one catalog id. Each
    entry: {"attempt", "cloud", "gpu", "usd_per_h", "body"}; GPUs not offered on a cloud are skipped."""
    prefs = GPU_PREFS.get(gpu) or [(gpu, None, None)]
    out = []
    for cloud in clouds:
        for gid, p_comm, p_sec in prefs:
            price = p_comm if cloud == "COMMUNITY" else p_sec
            if price is None and gpu in GPU_PREFS:
                continue
            out.append({"attempt": len(out) + 1, "cloud": cloud, "gpu": gid, "usd_per_h": price,
                        "body": pod_body(name, gid, volume_gb, disk_gb, cloud, gpu_count)})
    return out


# ---------------------------------------------------------------- ssh helpers

def ssh_cmd(host: str, port: int, remote: str | None = None) -> list[str]:
    cmd = ["ssh", "-i", str(KEY), "-p", str(port), "-o", "StrictHostKeyChecking=accept-new",
           "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", f"root@{host}"]
    return cmd + ([remote] if remote else [])


def ssh(host, port, remote: str, stdin: bytes | None = None, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(ssh_cmd(host, port, remote), input=stdin, capture_output=True, check=check)


def read_env_value(key: str, path: Path = REPO / ".env") -> str | None:
    """Value of KEY in .env (never printed)."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(f"{key}="):
            return line.split("=", 1)[1].strip().strip("\"'")
    return None


def code_bundle() -> bytes:
    """`git archive HEAD SelfModelScaling` (committed code only, so a run is tied to a commit)."""
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "SelfModelScaling/smbattery",
                            "SelfModelScaling/scripts", "SelfModelScaling/configs", "SelfModelScaling/items"],
                           cwd=REPO, capture_output=True, text=True).stdout.strip()
    if dirty:
        print(f"WARNING: uncommitted changes are NOT shipped:\n{dirty}", file=sys.stderr)
    return subprocess.run(["git", "archive", "--format=tar.gz", "HEAD", "SelfModelScaling"], cwd=REPO,
                          capture_output=True, check=True).stdout


def launch_cmd(models: list[str], max_hours: float, phase: str, extra_env: dict[str, str]) -> str:
    env = {"MAX_HOURS": str(max_hours), "PHASE": phase, **extra_env}
    assign = " ".join(f"{k}={_q(v)}" for k, v in env.items())
    # `;` not `&&` before the launch: `a && b &` would background the whole list in a subshell that
    # keeps the ssh channel open (the push then hangs until the run ends).
    return (f"cd {REMOTE} || exit 1; sed -i 's/\\r$//' scripts/*.sh || exit 1; "
            f"{assign} setsid nohup bash scripts/ladder.sh {' '.join(_q(m) for m in models)} "
            f"> /workspace/ladder.log 2>&1 < /dev/null & echo started")


def _q(s: str) -> str:
    return "'" + str(s).replace("'", "'\\''") + "'"


def push(host, port, models, max_hours, phase, extra_env, upload_dirs=()):
    bundle = code_bundle()
    ssh(host, port, "mkdir -p /workspace/repo && cat > /workspace/code.tgz && "
                    "tar xzf /workspace/code.tgz -C /workspace/repo", stdin=bundle)
    tok = read_env_value("HF_TOKEN")
    if tok:
        ssh(host, port, "umask 077 && cat > /workspace/.hf_token", stdin=tok.encode())
    else:
        print("WARNING: no HF_TOKEN in .env; gated models will fail", file=sys.stderr)
    for local, remote in upload_dirs:  # phase 2: earlier pods' generations / caches
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            t.add(local, arcname=".")
        ssh(host, port, f"mkdir -p {_q(remote)} && tar xzf - -C {_q(remote)}", stdin=buf.getvalue())
    r = ssh(host, port, launch_cmd(models, max_hours, phase, extra_env))
    print(r.stdout.decode().strip())


PULL_PATHS = ["results", "ladder.log", "ladder_watchdog.log", "LADDER_DONE"]


def pull(host, port, dest: Path) -> int:
    """Stream /workspace/{results,logs} into dest (overwrites; partial files of running steps included)."""
    dest.mkdir(parents=True, exist_ok=True)
    remote = ("cd /workspace && tar czf - --ignore-failed-read "
              + " ".join(PULL_PATHS) + " 2>/dev/null")
    p = subprocess.Popen(ssh_cmd(host, port, remote), stdout=subprocess.PIPE)
    n = 0
    with tarfile.open(fileobj=p.stdout, mode="r|gz") as t:
        for m in t:
            if not (m.isfile() or m.isdir()):
                continue
            t.extract(m, dest, filter="data")
            n += m.isfile()
    p.wait()
    return n


def status(host, port) -> str:
    r = ssh(host, port, "tail -n 15 /workspace/ladder.log; echo ---; "
                        "tail -n 12 /workspace/results/ladder_progress.jsonl 2>/dev/null; "
                        "ls /workspace/LADDER_DONE 2>/dev/null; nvidia-smi --query-gpu=utilization.gpu,"
                        "memory.used --format=csv,noheader", check=False)
    return r.stdout.decode(errors="replace")


# ---------------------------------------------------------------- packing

def est_hours(params_b: float, base: float, per_b: float) -> float:
    return base + per_b * params_b


def gpu_class(params_b: float) -> str:
    """bf16 weights + 16k KV: <= 8B fits 48 GB cards; 14B-32B (and 30B MoE) need the 96 GB card."""
    return "l40s" if params_b <= 9 else "pro6000"


def pack(models: list[tuple[str, float]], base: float, per_b: float, cap: float) -> list[dict]:
    """First-fit decreasing into pods of at most `cap` estimated hours, per GPU class."""
    pods = []
    for cls in sorted({gpu_class(p) for _, p in models}):
        items = sorted(((n, est_hours(p, base, per_b)) for n, p in models if gpu_class(p) == cls),
                       key=lambda x: -x[1])
        bins: list[dict] = []
        for n, h in items:
            b = next((b for b in bins if b["hours"] + h <= cap), None)
            if b is None:
                b = {"gpu": cls, "models": [], "hours": 0.0}
                bins.append(b)
            b["models"].append(n)
            b["hours"] += h
        pods += bins
    for b in pods:
        b["hours"] = round(b["hours"], 2)
        b["cost"] = round(b["hours"] * GPUS[b["gpu"]][1], 2)
    return pods


def ladder_models(max_b: float = 33.0) -> list[tuple[str, float]]:
    import yaml
    lad = yaml.safe_load((HERE / "configs" / "ladders.yaml").read_text(encoding="utf-8"))["ladders"]
    out = {}
    for paths in lad.values():
        for p in paths:
            d = yaml.safe_load((HERE / p).read_text(encoding="utf-8"))
            if d.get("backend") != "api" and d["params_b"] <= max_b:
                out[p] = d["params_b"]
    return sorted(out.items(), key=lambda x: x[1])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("body")
    b.add_argument("--name", required=True)
    b.add_argument("--gpu", required=True, help="catalog id, or a GPU_PREFS class with --all")
    b.add_argument("--cloud", choices=CLOUDS, default="COMMUNITY")
    b.add_argument("--all", action="store_true",
                   help="ordered attempt list: community then secure, GPU preference order")
    b.add_argument("--volume-gb", type=int, default=150)
    b.add_argument("--disk-gb", type=int, default=60)
    b.add_argument("--gpu-count", type=int, default=1,
                   help="GPUs per pod (70B bf16: 2x H200 with model.yaml@2 for tensor parallel)")
    for c in ("push", "pull", "status"):
        s = sub.add_parser(c)
        s.add_argument("--host", required=True)
        s.add_argument("--port", type=int, required=True)
        if c == "push":
            s.add_argument("--max-hours", type=float, required=True)
            s.add_argument("--phase", choices=["1", "2", "all"], default="1")
            # One value per flag (repeat the flag): nargs="*" here swallowed the model yamls that
            # follow, e.g. `--upload a=b configs/models/x.yaml` (2026-11-12).
            s.add_argument("--env", action="append", default=[], metavar="K=V",
                           help="extra ladder.sh env (repeatable)")
            s.add_argument("--upload", action="append", default=[], metavar="LOCAL=REMOTE",
                           help="directory to upload first, phase 2 inputs (repeatable)")
            s.add_argument("models", nargs="+")
        if c == "pull":
            s.add_argument("--dest", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--base-hours", type=float, default=0.6)
    pl.add_argument("--hours-per-b", type=float, default=0.08)
    pl.add_argument("--cap", type=float, default=8.0)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)

    if a.cmd == "body":
        if a.all:
            print(json.dumps(pod_bodies(a.name, a.gpu, a.volume_gb, a.disk_gb, gpu_count=a.gpu_count), indent=2))
        else:
            print(json.dumps(pod_body(a.name, a.gpu, a.volume_gb, a.disk_gb, a.cloud, a.gpu_count), indent=2))
    elif a.cmd == "push":
        env = dict(kv.split("=", 1) for kv in a.env)
        ups = [tuple(u.split("=", 1)) for u in a.upload]
        push(a.host, a.port, a.models, a.max_hours, a.phase, env, ups)
    elif a.cmd == "pull":
        print(f"pulled {pull(a.host, a.port, Path(a.dest))} files into {a.dest}")
    elif a.cmd == "status":
        print(status(a.host, a.port))
    elif a.cmd == "plan":
        pods = pack(ladder_models(), a.base_hours, a.hours_per_b, a.cap)
        for i, p in enumerate(pods):
            p["attempts"] = [(x["cloud"], x["gpu"], x["usd_per_h"]) for x in pod_bodies(f"pod{i}", p["gpu"])]
            print(json.dumps(p))
        print(f"total {sum(p['hours'] for p in pods):.1f} GPU-h, ${sum(p['cost'] for p in pods):.2f}, "
              f"{len(pods)} pods")


if __name__ == "__main__":
    sys.exit(main())
