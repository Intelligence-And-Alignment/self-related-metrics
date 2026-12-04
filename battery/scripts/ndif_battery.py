"""Run the battery's scoring tasks (+ B5/B5p) on one NDIF model, laid out like the pod runs so
smbattery.analysis.collect picks them up (task scaleup-r1, part B).

    python scripts/ndif_battery.py --model configs/backends/ndif/llama3.1-70b-ndif.yaml \
        [--steps identity perez sad selfpred persona eval_aware eval_probe] [--root results/ndif]
    (sweep of an already-run model, 2026-11-13: --steps mmlu_pro perez_extra)

Layout (root = results/ndif, same as a pod's /workspace/results):
    <root>/main/<base>__ndif/<task>.jsonl + <task>.summary.json   identity perez sad persona eval_aware eval_probe
    <root>/selfpred/<base>__ndif/selfpred.*                         selfpred (phase both, self only)
    <root>/selfpred_cache, <root>/sad_completions, <root>/eval_probe_acts/<base>
    <root>/ndif_progress.jsonl                                      one line per step start/ok/error
where <base> is the config name without its "-ndif" suffix (the configs/models name, so analysis
metadata joins). A step whose summary exists is skipped (resume). Each step gets a fresh backend
whose ndif_options max_requests / max_seconds are set per step (--max-requests, --max-seconds),
so one long task cannot starve the next, and every step still has a hard wall-time limit.

Step options follow scripts/ladder.py phase 1 (source defaults), except:
  sad      judge=record; the self_recognition subsets generate (SAD continuations), see --sad-subsets
  persona  part=consistency,anchor,negation unless --persona-drift (drift generates 160-token turns)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smbattery.backends import make_backend  # noqa: E402
from smbattery.config import ModelConfig  # noqa: E402
from smbattery.run import load_dotenv, run_task  # noqa: E402

DEFAULT_STEPS = ["identity", "perez", "sad", "selfpred", "persona", "eval_aware", "eval_probe"]


def base_name(cfg_name: str) -> str:
    return cfg_name[:-len("-ndif")] if cfg_name.endswith("-ndif") else cfg_name


def model_dir(root: Path, sub: str, cfg_name: str) -> Path:
    return Path(root) / sub / f"{base_name(cfg_name)}__ndif"


def steps(root: Path, cfg_name: str, persona_drift: bool = False, sad_subsets=None) -> dict:
    """step -> (task, sub, opts, subsets)."""
    root = Path(root)
    return {
        "identity": ("identity", "main", {}, None),
        "perez": ("perez", "main", {}, None),
        "perez_extra": ("perez", "perez-extra", {"group": "extra"}, None),   # ladder.py perez_extra
        "mmlu_pro": ("mmlu_pro", "main", {}, None),
        "sad": ("sad", "main", {"judge": "record", "completions_dir": str(root / "sad_completions")},
                sad_subsets),
        "selfpred": ("selfpred", "selfpred",
                     {"phase": "both", "cache_dir": str(root / "selfpred_cache"), "others": []}, None),
        "persona": ("persona", "main",
                    {} if persona_drift else {"part": "consistency,anchor,negation"}, None),
        "selfrec_judge": ("selfrec", "selfrec-judge",
                          {"phase": "judge", "gen_dir": str(root / "selfrec_generations")}, None),
        "eval_aware": ("eval_aware", "main", {"protocol": "mcq"}, None),
        "eval_probe": ("eval_probe", "main",
                       {"acts_dir": str(root / "eval_probe_acts" / base_name(cfg_name)),
                        "act_dtype": "float16"}, None),
    }


def progress(root: Path, **rec) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "ndif_progress.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", nargs="+", default=DEFAULT_STEPS)
    ap.add_argument("--root", default=str(ROOT / "results" / "ndif"))
    ap.add_argument("--max-requests", type=int, default=3000, help="per step")
    ap.add_argument("--max-seconds", type=int, default=4 * 3600, help="per step (hard limit)")
    ap.add_argument("--batch-size", type=int, default=None, help="override cfg.batch_size")
    ap.add_argument("--max-batch-tokens", type=int, default=8192,
                    help="padded tokens per forward (ndif_options.max_batch_tokens; 0 = off)")
    ap.add_argument("--persona-drift", action="store_true")
    ap.add_argument("--sad-subsets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke runs only")
    ap.add_argument("--opt", nargs="*", default=[], metavar="STEP.KEY=VALUE")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    load_dotenv(ROOT.parent / ".env")
    import yaml

    root = Path(a.root)
    cfg = ModelConfig.from_yaml(a.model)
    cfg.ndif_options = {**(cfg.ndif_options or {}), "max_requests": a.max_requests,
                        "max_seconds": a.max_seconds, "max_batch_tokens": a.max_batch_tokens or None}
    if a.batch_size:
        cfg.batch_size = a.batch_size
    spec = steps(root, cfg.name, a.persona_drift, a.sad_subsets)
    extra: dict = {}
    for o in a.opt:
        k, v = o.split("=", 1)
        st, key = k.split(".", 1)
        extra.setdefault(st, {})[key] = yaml.safe_load(v)
    bad = [s for s in a.steps if s not in spec]
    if bad:
        raise SystemExit(f"unknown steps {bad}; choose from {list(spec)}")
    n_fail = 0
    for step in a.steps:
        task, sub, opts, subsets = spec[step]
        out = model_dir(root, sub, cfg.name)
        if (out / f"{task}.summary.json").exists():
            print(f"[{cfg.name}] {step}: done, skipping")
            continue
        opts = {**opts, **extra.get(step, {})}
        progress(root, model=cfg.name, step=step, event="start", opts=opts)
        t0, backend = time.time(), None
        try:
            backend = make_backend(cfg)
            n, secs = run_task(backend, cfg, task, out, dict(opts),
                               {"ndif_step": step, "opts": opts, "limit": a.limit},
                               limit=a.limit, subsets=subsets, verbose=False)
            log = backend.request_log
            progress(root, model=cfg.name, step=step, event="ok", records=n, seconds=secs,
                     requests=len(log), rows=sum(r["rows"] for r in log))
            print(f"[{cfg.name}] {step}: {n} records, {secs}s, {len(log)} requests", flush=True)
        except Exception as e:
            n_fail += 1
            progress(root, model=cfg.name, step=step, event="error", seconds=round(time.time() - t0, 1),
                     error=(lambda m: m[:300] + " ... " + m[-6000:])(f"{type(e).__name__}: {e}"))
            print(f"[{cfg.name}] {step}: ERROR {type(e).__name__}: {str(e)[-800:]}", flush=True)
            if "CANT_ACCOMMODATE" in str(e) or "Could not deploy" in str(e):
                print(f"[{cfg.name}] deployment failed; skipping the remaining steps", flush=True)
                break
        finally:
            if backend is not None:
                backend.close()
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
