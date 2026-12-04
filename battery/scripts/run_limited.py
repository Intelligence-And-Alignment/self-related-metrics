"""Run a command under the local resource limits (2 of 16 logical cores, no GPU, one at a time).

    python scripts/run_limited.py [--timeout S] -- <cmd...>

- Waits for a machine-wide lock so only one limited job runs at a time. `--lock NAME` uses a separate
  named lock instead, for light jobs (unit tests) that should not queue behind a long, I/O-bound job
  such as an NDIF step, which holds the default lock for hours but uses almost no CPU.
- Pins itself (and so the child, which inherits it) to 2 logical cores at below-normal priority.
- Hides the GPU (CUDA_VISIBLE_DEVICES="-1") and caps BLAS/tokenizer threads at 1.
- Kills the child after --timeout seconds (default 600).
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import psutil
from filelock import FileLock

LOCK = Path(tempfile.gettempdir()) / "smbattery_cpu.lock"
DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--lock", default="", help="named lock (default: the shared CPU lock)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1",
               PYTHONUTF8="1")
    env.setdefault("SMB_DATA", str(DATA))
    me = psutil.Process()
    me.cpu_affinity(list(range(min(a.cores, psutil.cpu_count()))))
    me.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    lock = LOCK.with_name(f"smbattery_cpu_{a.lock}.lock") if a.lock else LOCK
    with FileLock(str(lock)):
        p = subprocess.Popen(cmd, env=env)
        try:
            sys.exit(p.wait(timeout=a.timeout))
        except subprocess.TimeoutExpired:
            for c in psutil.Process(p.pid).children(recursive=True):
                c.kill()
            p.kill()
            print(f"run_limited: killed after {a.timeout}s", file=sys.stderr)
            sys.exit(124)


if __name__ == "__main__":
    main()
