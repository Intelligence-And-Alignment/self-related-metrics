"""Run battery tasks on one model.

    python -m smbattery.run --model configs/models/qwen3-0.6b.yaml --task identity perez [--limit 20]

Writes results/<model>/<task>.jsonl (one scored record per line) and <task>.summary.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from pathlib import Path

from dataclasses import asdict

import yaml

from . import RESULTS
from .backends import make_backend
from .config import ModelConfig
from .tasks import TASKS


def load_dotenv(path: Path) -> None:
    import os
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def run_task(backend, cfg: ModelConfig, name: str, out_dir: Path, opts: dict, args_meta: dict,
             limit: int | None = None, subsets=None, max_orderings: int | None = None,
             verbose: bool = True) -> tuple[int, float]:
    """Run one task on a loaded backend and write <out_dir>/<name>.jsonl, then <name>.summary.json
    (the summary is written last, so its existence means the task finished). Returns
    (n_records, seconds). Also used by scripts/ladder.py, which keeps one backend across tasks."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_log = len(getattr(backend, "request_log", None) or [])
    records, summary = TASKS[name].run(
        backend, limit=limit, subsets=subsets, max_orderings=max_orderings, **opts)
    with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({"model": cfg.name, **r}, ensure_ascii=False) + "\n")
    meta = {"model": asdict(cfg), "task": name, "args": args_meta,
            "seconds": round(time.time() - t0, 1), "host": platform.node(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if getattr(backend, "request_log", None) is not None:  # remote backends (NDIF)
        meta["request_log"] = backend.request_log[n_log:]
    tmp = out_dir / f"{name}.summary.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summary}, f, indent=2)
    tmp.replace(out_dir / f"{name}.summary.json")
    if verbose:
        print(f"[{cfg.name}] {name}: {len(records)} records in {meta['seconds']}s")
        print(json.dumps(summary, indent=2))
    return len(records), meta["seconds"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", nargs="+", required=True, choices=sorted(TASKS))
    ap.add_argument("--limit", type=int, default=None, help="items per subset (debugging)")
    ap.add_argument("--subsets", nargs="*", default=None, help="perez subsets (default: B2 set)")
    ap.add_argument("--max-orderings", type=int, default=None)
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--opt", nargs="*", default=[], metavar="KEY=VALUE",
                    help="extra task options; values parsed as YAML (e.g. n_samples=3 judge=null)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    cfg = ModelConfig.from_yaml(args.model)
    out_dir = Path(args.out) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = make_backend(cfg)
    opts = {k: yaml.safe_load(v) for k, v in (o.split("=", 1) for o in args.opt)}
    try:
        for name in args.task:
            run_task(backend, cfg, name, out_dir, dict(opts), vars(args), limit=args.limit,
                     subsets=args.subsets, max_orderings=args.max_orderings)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
