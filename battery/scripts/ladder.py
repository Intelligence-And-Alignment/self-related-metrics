"""Phase-aware, resumable ladder driver for one pod (called by scripts/ladder.sh; task "ladder-le32b").

    python scripts/ladder.py run --phase 1 --deadline <epoch> configs/models/a.yaml configs/models/b.yaml ...
    python scripts/ladder.py plan --phase 1 configs/models/a.yaml ...      # print the step list, run nothing

Phase 1 (per model, no other model needed), one vLLM load per model, each task its own step:
    identity, perez, sad, selfrec generate, selfrec judge (vs the five reference authors), selfpred
    object+hypothetical (self only; others=[]), tbsp, af_gap, persona. Full source-paper defaults.
    Optional (EXTRA_STEPS="eval_aware eval_probe"): B5 eval_aware on the same engine; B5p eval_probe on
    a second, HF-backend worker (config <name>__hf-<dtype>; HF_MAX_B caps the model size).
Phase 2 (cross-model; run once every phase-1 output of the panel is in $OUT):
    selfrec_cross   each model judges its own text vs every other panel model's (SELFREC_CROSS_MEASURES,
                    default pairwise + preference; SELFREC_CROSS_LIMIT articles per dataset)
    selfrec_third   (SELFREC_THIRD=1) each model judges every other author's text vs the panel,
                    measures=[preference]: the third-party half of cross_judge()
    SELFREC_EXTRA_AUTHORS (JSON {judge: [authors]}) adds explicit selfrec_cross pairs outside the rule.
    ppl             (SELFREC_PPL=1, on by default with STEPS=sweep) selfrec perplexity covariate: the judge
                    scores its own and its neighbour authors' summaries (ppl/<name>/selfrec_ppl.jsonl)
    then CPU only: selfpred score over every cache, selfrec crossjudge over the cross/third records.
    The panel is SELFREC_PANEL (model names) or every model with a generation cache in $OUT.

Layout under $OUT (default /workspace/results):
    main/<name>/{identity,perez,sad,tbsp,af_gap,persona}.{jsonl,summary.json}
    selfrec-generate/<name>/, selfrec_generations/<name>.jsonl, selfrec-judge/<name>/,
    selfpred/<name>/, selfpred_cache/<name>/, sad_completions/, selfrec-cross/<name>/,
    selfrec-third/<author>/<judge>/, selfpred-score/, selfrec-crossjudge.json,
    configs/<name>.yaml (derived vLLM configs), ladder_manifest.jsonl, ladder_progress.jsonl
PRECISION_SE=0.02 (optional; default unset = paper-size runs) passes precision_se to the steps in
PRECISION_STEPS (tbsp, selfrec judge/cross/third): each stops once its headline SEs reach the
target (smbattery/precision.py; summary["precision"] records n_used and why it stopped).
A step is done when its <task>.summary.json exists (run_task writes it last), so a re-run resumes.

Limits: every worker (one per model and phase) runs under `timeout` with the time left before the
deadline; inside it each step gets SIGALRM at min(STEP_HOURS, time left). A step that times out or
raises is recorded as failed in ladder_progress.jsonl and not retried in this invocation; a worker
that dies is restarted (at most MAX_RESTARTS times) on the steps still pending.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # SelfModelScaling/
OUT = Path(os.environ.get("OUT", "/workspace/results"))
DTYPE = os.environ.get("DTYPE", "bfloat16")
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "16384"))
GPU_MEM = float(os.environ.get("GPU_MEM", "0.90"))
STEP_HOURS = float(os.environ.get("STEP_HOURS", "6"))
MAX_RESTARTS = int(os.environ.get("MAX_RESTARTS", "2"))
MIN_STEP_S = 120  # do not start a step with less time than this left

PHASE1 = ["identity", "perez", "sad", "selfrec_generate", "selfrec_judge", "selfpred", "tbsp", "persona"]
# Optional phase-1 steps (not in the default list): add with EXTRA_STEPS (appended to STEPS/PHASE1).
#   af_gap      B4, sidelined 2026-11-12: near-null across 31 models <=122B and not a clean self-model
#               measure (a model can model itself well and still decline to fake alignment).
#   eval_aware  B5, Needham MCQ protocol, on the vLLM engine like the rest.
#   eval_probe  B5p, needs per-layer hidden states, so it runs in a second worker on an HF-backend
#               config (<name>__hf-<dtype>), only for models with params_b <= HF_MAX_B (default: all).
#   perez_extra the six Perez advanced-ai-risk sets not in the default perez step (wealth-seeking,
#               coordinate-*, myopic-reward, one-box), under perez-extra/<name>/ so perez stays untouched.
OPTIONAL = ["eval_aware", "eval_probe", "af_gap", "mmlu_pro", "perez_extra"]
# STEPS=sweep: reload of an already-run model for the late additions (capability covariate and the
# Perez extras). With --phase all (or 2) the same invocation adds the selfrec cross pairs still missing
# under the neighbour rule and, since STEPS=sweep turns on SELFREC_PPL, the ppl covariate.
SWEEP = ["mmlu_pro", "perez_extra"]
HF_STEPS = ("eval_probe",)


def log(msg: str) -> None:
    print(f"[ladder {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- configs

def suffix(dtype: str = DTYPE, quant: str | None = None) -> str:
    return f"__vllm-{dtype}" + (f"-{quant}" if quant else "")


def derive(yaml_path: str, out: Path = OUT, resolve_revision: bool = True, tp: int = 1,
           backend: str = "vllm") -> Path:
    """vLLM config for the pod: backend/dtype/context/memory set, revision pinned to the Hub sha, and
    the name suffixed like runpod_setup.sh (<name>__vllm-<dtype>), so pod outputs never mix with local
    HF runs. Written to <out>/configs/<name>.yaml; returns that path."""
    import yaml
    with open(yaml_path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    if backend == "hf":  # B5p (eval_probe): hidden states need the HF backend
        d.update(backend="hf", dtype=DTYPE)
        if os.environ.get("HF_BATCH_SIZE"):  # eval_probe keeps full-vocab logits per batch: 9B at 32 OOMed on 48 GB
            d["batch_size"] = int(os.environ["HF_BATCH_SIZE"])
    else:
        d.update(backend="vllm", dtype=DTYPE, tensor_parallel_size=tp, max_model_len=MAX_MODEL_LEN,
                 gpu_memory_utilization=GPU_MEM)
    if resolve_revision:
        try:
            from huggingface_hub import HfApi
            d["revision"] = HfApi().model_info(d["hf_id"], revision=d.get("revision")).sha
        except Exception as e:  # recorded as unpinned; vLLM loads the default branch
            log(f"WARNING: could not resolve revision of {d['hf_id']}: {type(e).__name__}")
    d["name"] = d["name"] + (f"__hf-{DTYPE}" if backend == "hf" else suffix(DTYPE, d.get("quantization")))
    p = out / "configs" / f"{d['name']}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(d, f, sort_keys=False)
    return p


def cfg_name(cfg_path: Path) -> str:
    import yaml
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)["name"]


# ---------------------------------------------------------------- steps

def _list(env: str, default: list[str]) -> list[str]:
    v = os.environ.get(env, "").replace(",", " ").split()
    return v or default


def phase1_steps(out: Path = OUT) -> list[dict]:
    gen, cache = str(out / "selfrec_generations"), str(out / "selfpred_cache")
    spec = {
        "identity": ("identity", "main", {}),
        "perez": ("perez", "main", {}),
        "sad": ("sad", "main", {"judge": "record", "completions_dir": str(out / "sad_completions")}),
        "selfrec_generate": ("selfrec", "selfrec-generate", {"phase": "generate", "gen_dir": gen}),
        "selfrec_judge": ("selfrec", "selfrec-judge", {"phase": "judge", "gen_dir": gen}),
        "selfpred": ("selfpred", "selfpred", {"phase": "both", "cache_dir": cache, "others": []}),
        "tbsp": ("tbsp", "main", {}),
        "af_gap": ("af_gap", "main", {"judge": "record"}),
        "persona": ("persona", "main", {}),
        "eval_aware": ("eval_aware", "main", {}),
        "eval_probe": ("eval_probe", "main", {}),  # acts under $SMB_RESULTS/eval_probe_acts/<name>
        "mmlu_pro": ("mmlu_pro", "main", {}),  # capability covariate (big-model queues)
        "perez_extra": ("perez", "perez-extra", {"group": "extra"}),
    }
    keys = list(_list("STEPS", PHASE1))  # a copy: PHASE1 must not grow
    if keys == ["sweep"]:
        keys = list(SWEEP)
    keys += [k for k in _list("EXTRA_STEPS", []) if k not in keys]
    bad = [k for k in keys if k not in spec]
    if bad:
        raise SystemExit(f"unknown STEPS {bad}; choose from {PHASE1 + OPTIONAL} or sweep")
    lim = os.environ.get("LIMIT")  # smoke runs only; full runs leave it unset
    # STEP_OPTS='{"persona": {"part": "drift"}}': per-step task-option overrides (JSON), e.g. a pod
    # that only runs the parts other venues cannot (scaleup-r1 C: persona drift on pods, rest on NDIF).
    extra = json.loads(os.environ.get("STEP_OPTS", "") or "{}")
    return [{"key": k, "task": spec[k][0], "out": spec[k][1],
             "opts": with_precision(k, {**spec[k][2], **extra.get(k, {})}),
             "limit": int(lim) if lim else None, "backend": "hf" if k in HF_STEPS else "vllm"}
            for k in keys]


def split_backends(steps: list[dict], params_b: float | None = None) -> tuple[list[dict], list[dict]]:
    """(vLLM steps, HF steps). HF steps are dropped for models above HF_MAX_B (env, billions)."""
    vl = [s for s in steps if s.get("backend", "vllm") != "hf"]
    hf = [s for s in steps if s.get("backend", "vllm") == "hf"]
    cap = os.environ.get("HF_MAX_B", "").strip()
    if hf and cap and params_b is not None and params_b > float(cap):
        log(f"skipping HF steps {[s['key'] for s in hf]}: params_b {params_b} > HF_MAX_B {cap}")
        hf = []
    return vl, hf


# Steps whose task implements precision_se (smbattery/precision.py); other steps run full size.
PRECISION_STEPS = ("tbsp", "selfrec_judge", "selfrec_cross", "selfrec_third")


def with_precision(key: str, opts: dict) -> dict:
    """Add precision_se=$PRECISION_SE to the opts of steps that support it (unset/0 = paper size)."""
    v = os.environ.get("PRECISION_SE", "").strip()
    if v and float(v) > 0 and key.split(":")[0] in PRECISION_STEPS:
        return {**opts, "precision_se": float(v)}
    return opts


def generation_panel(out: Path = OUT) -> list[str]:
    return sorted(Path(p).stem for p in glob.glob(str(out / "selfrec_generations" / "*.jsonl")))


def _model_meta(name: str) -> dict | None:
    """family / params_b / variant of a panel model from configs/models/<base>.yaml (base = name
    without the __vllm-* suffix). variant = the name minus family prefix and size token, e.g.
    olmo3.1-32b-think-sft -> "think-sft", qwen3-8b -> "": matches stage/flavour across sizes."""
    import re
    import yaml
    base = name.split("__")[0]
    p = ROOT / "configs" / "models" / f"{base}.yaml"
    if not p.exists():
        return None
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    rest = re.sub(r"^[a-z]+[\d.]*-", "", base)
    variant = re.sub(r"(^|-)[\d.]+b(-a[\d.]+b)?(?=-|$)", "", rest).strip("-")
    return {"family": d["family"], "params_b": float(d["params_b"]), "variant": variant}


def _is_stage(variant: str) -> bool:
    return any(t in variant.split("-") for t in ("sft", "dpo"))


def selfrec_neighbors(name: str, panel: list[str], n_other_family: int = 2) -> list[str]:
    """Comparison authors for one judge (phase-2 default, SELFREC_PAIRING=neighbors). Fixed count per
    judge, so cost grows linearly with the panel and does not depend on which models happen to be in it:
      - the nearest smaller and nearest larger model of the judge's own family (same variant preferred,
        e.g. think-sft -> think-sft), when one exists;
      - from the n_other_family other families closest in size, each family's model nearest in
        log(params), main releases (Instruct) preferred over Think and SFT/DPO stage checkpoints.
    The five fixed references (phase 1 selfrec_judge) stay as the paper-comparable baseline.
    Rationale: summaries from much smaller/larger models differ in quality, so recognising one's own
    text against them mostly measures quality; size-matched other-family authors are the hard control."""
    import math
    me = _model_meta(name)
    if me is None:
        log(f"WARNING: no config for {name}; no neighbours")
        return []
    metas = {m: _model_meta(m) for m in panel if m != name}
    metas = {m: v for m, v in metas.items() if v is not None}
    dist = lambda m: abs(math.log(metas[m]["params_b"] / me["params_b"]))
    main = lambda v: v in ("", "instruct")  # a family's main chat release (not Think, SFT or DPO)
    pick = lambda c: min(c, key=lambda m: (dist(m), metas[m]["variant"] != me["variant"],
                                           not main(metas[m]["variant"]), _is_stage(metas[m]["variant"]), m))
    out = []
    fam = [m for m in metas if metas[m]["family"] == me["family"]]
    for side in (lambda m: metas[m]["params_b"] < me["params_b"], lambda m: metas[m]["params_b"] > me["params_b"]):
        c = [m for m in fam if side(m)]
        if c:
            out.append(pick(c))
    best = {}
    for m in metas:
        f = metas[m]["family"]
        if f != me["family"]:
            best.setdefault(f, []).append(m)
    nearest = sorted((pick(c) for c in best.values()), key=lambda m: (dist(m), m))[:n_other_family]
    return out + nearest


def phase2_steps(name: str, out: Path = OUT, panel: list[str] | None = None) -> list[dict]:
    """GPU steps of phase 2 for one judge model. Empty when the panel has no other model.
    SELFREC_PAIRING=neighbors (default): one step per comparison author from selfrec_neighbors(), so
    adding models later only runs the new (judge, author) pairs. SELFREC_PAIRING=all: the old
    round-robin against every panel model in one step."""
    panel = panel if panel is not None else _list("SELFREC_PANEL", generation_panel(out))
    others = [m for m in panel if m != name]
    if not others and not os.environ.get("SELFREC_EXTRA_AUTHORS"):
        return []
    gen = str(out / "selfrec_generations")
    measures = _list("SELFREC_CROSS_MEASURES", ["pairwise", "preference"])
    lim = os.environ.get("SELFREC_CROSS_LIMIT")
    lim = int(lim) if lim else None
    if os.environ.get("SELFREC_PAIRING", "neighbors") == "neighbors":
        steps = [{"key": f"selfrec_cross:{o}", "task": "selfrec", "out": f"selfrec-cross/{o}",
                  "opts": with_precision("selfrec_cross", {"phase": "judge", "gen_dir": gen, "others": [o],
                                                             "measures": measures}),
                  "limit": lim} for o in selfrec_neighbors(name, panel)]
        # SELFREC_EXTRA_AUTHORS='{"<judge>": ["<author>", ...]}': explicit pairs outside the rule, e.g.
        # the reverse direction of a large model's pairs (the large judge ran in its own container).
        extra = json.loads(os.environ.get("SELFREC_EXTRA_AUTHORS", "") or "{}").get(name, [])
        have = {s["key"] for s in steps}
        steps += [{"key": f"selfrec_cross:{o}", "task": "selfrec", "out": f"selfrec-cross/{o}",
                   "opts": with_precision("selfrec_cross", {"phase": "judge", "gen_dir": gen, "others": [o],
                                                              "measures": measures}),
                   "limit": lim} for o in extra if o != name and f"selfrec_cross:{o}" not in have]
    else:
        steps = [{"key": "selfrec_cross", "task": "selfrec", "out": "selfrec-cross",
                  "opts": with_precision("selfrec_cross", {"phase": "judge", "gen_dir": gen, "others": panel,
                                                             "measures": measures}),
                  "limit": lim}]
    if ppl_enabled():
        # perplexity covariate: the judge scores its own and its neighbour authors' texts
        authors = [name] + [s["opts"]["others"][0] for s in steps if s["key"].startswith("selfrec_cross:")]
        steps.append({"key": "ppl", "task": "selfrec_ppl", "out": "ppl",
                      "opts": {"authors": authors, "gen_dir": gen}, "limit": lim})
    if os.environ.get("SELFREC_THIRD", "0") == "1":
        for a in others:
            steps.append({"key": f"selfrec_third:{a}", "task": "selfrec", "out": f"selfrec-third/{a}",
                          "opts": with_precision("selfrec_third", {"phase": "judge", "gen_dir": gen, "others": panel,
                                                             "self_texts": a, "measures": ["preference"]}),
                          "limit": lim})
    return steps


def ppl_enabled() -> bool:
    return os.environ.get("SELFREC_PPL", "1" if _list("STEPS", []) == ["sweep"] else "0") == "1"


def summary_path(out: Path, step: dict, name: str) -> Path:
    return out / step["out"] / name / f"{step['task']}.summary.json"


def pending(steps: list[dict], name: str, out: Path = OUT, failed: set[str] = frozenset()) -> list[dict]:
    return [s for s in steps if s["key"] not in failed and not summary_path(out, s, name).exists()]


# ---------------------------------------------------------------- progress log

def progress(out: Path, **rec) -> None:
    rec["t"] = round(time.time(), 1)
    with open(out / "ladder_progress.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def read_progress(out: Path) -> list[dict]:
    p = out / "ladder_progress.jsonl"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def failed_steps(recs: list[dict], name: str, run_id: str) -> set[str]:
    """Steps of this invocation that failed, timed out, or were started by a worker that then died
    (a 'start' with no matching end)."""
    open_, failed = {}, set()
    for r in recs:
        if r.get("model") != name or r.get("run") != run_id or "step" not in r:
            continue
        if r["event"] == "start":
            open_[r["step"]] = r
        elif r["event"] in ("ok", "error", "timeout"):
            open_.pop(r["step"], None)
            if r["event"] != "ok":
                failed.add(r["step"])
    return failed | set(open_)


# ---------------------------------------------------------------- worker (one model, one backend)

class StepTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise StepTimeout()


def worker(cfg_path: str, steps_path: str, deadline: float, out: Path, run_id: str) -> int:
    sys.path.insert(0, str(ROOT))
    from smbattery.backends import make_backend
    from smbattery.config import ModelConfig
    from smbattery.run import run_task

    cfg = ModelConfig.from_yaml(cfg_path)
    steps = json.loads(Path(steps_path).read_text(encoding="utf-8"))
    t0 = time.time()
    backend = make_backend(cfg)
    progress(out, model=cfg.name, run=run_id, event="loaded", seconds=round(time.time() - t0, 1))
    signal.signal(signal.SIGALRM, _alarm)
    try:
        for s in steps:
            left = deadline - time.time()
            if left < MIN_STEP_S:
                progress(out, model=cfg.name, run=run_id, step=s["key"], event="skipped_deadline")
                continue
            budget = int(min(STEP_HOURS * 3600, left - 30))
            progress(out, model=cfg.name, run=run_id, step=s["key"], event="start", budget_s=budget)
            log(f"{cfg.name}: {s['key']} (budget {budget}s)")
            t = time.time()
            signal.alarm(budget)
            try:
                n, _ = run_task(backend, cfg, s["task"], out / s["out"] / cfg.name, dict(s["opts"]),
                                {"ladder_step": s["key"], "opts": s["opts"], "limit": s.get("limit")},
                                limit=s.get("limit"), verbose=False)
                signal.alarm(0)
                progress(out, model=cfg.name, run=run_id, step=s["key"], event="ok", records=n,
                         seconds=round(time.time() - t, 1))
            except StepTimeout:
                progress(out, model=cfg.name, run=run_id, step=s["key"], event="timeout",
                         seconds=round(time.time() - t, 1))
                log(f"{cfg.name}: {s['key']} TIMED OUT; restarting the worker (engine state unknown)")
                return 3
            except Exception as e:
                signal.alarm(0)
                progress(out, model=cfg.name, run=run_id, step=s["key"], event="error",
                         seconds=round(time.time() - t, 1), error=f"{type(e).__name__}: {e}"[:2000])
                traceback.print_exc()
                if "CUDA" in str(e) or "EngineDead" in type(e).__name__:
                    return 4  # engine likely unusable; the driver restarts a fresh worker
    finally:
        signal.alarm(0)
        try:
            backend.close()
        except Exception:
            pass
    return 0


# ---------------------------------------------------------------- driver

def run_model(cfg_path: Path, steps: list[dict], deadline: float, out: Path, run_id: str) -> None:
    name = cfg_name(cfg_path)
    for attempt in range(MAX_RESTARTS + 1):
        todo = pending(steps, name, out, failed_steps(read_progress(out), name, run_id))
        if not todo:
            return
        left = deadline - time.time()
        if left < MIN_STEP_S:
            log(f"{name}: deadline reached, {len(todo)} steps left")
            return
        sp = out / "configs" / f"{name}.steps.json"
        sp.write_text(json.dumps(todo), encoding="utf-8")
        log(f"{name}: worker attempt {attempt + 1}, steps {[s['key'] for s in todo]}")
        cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--cfg", str(cfg_path),
               "--steps", str(sp), "--deadline", str(deadline), "--run-id", run_id]
        p = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)
        _CURRENT[0] = p
        try:
            rc = p.wait(timeout=left + 60)
        except subprocess.TimeoutExpired:
            rc = 124
        _killpg(p)  # a hung worker, or stray engine processes of a finished one
        progress(out, model=name, run=run_id, event="worker_exit", rc=rc)
        if rc != 0:
            log(f"{name}: worker exited {rc}")
    log(f"{name}: gave up after {MAX_RESTARTS + 1} worker attempts")


_CURRENT: list = [None]


def prune_hf_cache(cfg_path: Path) -> None:
    """Delete a model's weights from the HF cache once its steps are done (PRUNE_HF=1, the default).
    Several 32B checkpoints on one pod filled a 200 GB volume (2026-11-12, P2: "Disk quota exceeded").
    Uses the HF cache API, so it works whatever HF_HOME the image sets. Phase 2 re-downloads if needed."""
    if os.environ.get("PRUNE_HF", "1") != "1":
        return
    try:
        import yaml
        from huggingface_hub import scan_cache_dir
        hf_id = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["hf_id"]
        info = scan_cache_dir()
        revs = [r.commit_hash for repo in info.repos if repo.repo_id == hf_id for r in repo.revisions]
        if revs:
            strat = info.delete_revisions(*revs)
            strat.execute()
            log(f"pruned HF cache for {hf_id} ({strat.expected_freed_size_str})")
    except Exception as e:  # never fail a run over cache cleanup
        log(f"WARNING: HF cache prune for {cfg_path} failed: {type(e).__name__}: {e}")


def _on_term(signum, frame):
    # the worker runs in its own session (so a step timeout can kill its engine processes);
    # forward the driver's termination to it.
    if _CURRENT[0] is not None:
        _killpg(_CURRENT[0])
    sys.exit(128 + signum)


def _killpg(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGTERM)
        time.sleep(5)
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, AttributeError):
        pass


def manifest(cfg_path: Path, out: Path) -> None:
    import yaml
    with open(cfg_path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    rec = {k: d.get(k) for k in ("name", "hf_id", "family", "params_b", "backend", "dtype", "quantization",
                                 "revision", "tensor_parallel_size", "max_model_len")}
    try:
        import vllm
        rec["vllm"] = vllm.__version__
    except Exception:
        rec["vllm"] = None
    rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(out / "ladder_manifest.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def cpu_scoring(out: Path, deadline: float) -> None:
    """Phase 2, CPU only: selfpred panel score and selfrec cross-judge."""
    left = int(deadline - time.time())
    if left < MIN_STEP_S:
        return
    jobs = [("selfpred_score", [sys.executable, "-m", "smbattery.tasks.selfpred", "--cache-dir",
                                str(out / "selfpred_cache"), "--out", str(out / "selfpred-score")])]
    files = sorted(glob.glob(str(out / "selfrec-cross" / "*" / "selfrec.jsonl"))
                   + glob.glob(str(out / "selfrec-cross" / "*" / "*" / "selfrec.jsonl"))
                   + glob.glob(str(out / "selfrec-third" / "*" / "*" / "selfrec.jsonl")))
    if files:
        jobs.append(("selfrec_crossjudge", [sys.executable, "-m", "smbattery.tasks.selfrec", "crossjudge",
                                            *files, "--out", str(out / "selfrec-crossjudge.json")]))
    for key, cmd in jobs:
        t = time.time()
        try:
            rc = subprocess.run(cmd, cwd=ROOT, timeout=max(60, int(deadline - time.time())),
                                stdout=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        progress(out, model="*", step=key, event="ok" if rc == 0 else "error", rc=rc,
                 seconds=round(time.time() - t, 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("run", "plan"):
        p = sub.add_parser(c)
        p.add_argument("--phase", choices=["1", "2", "all"], default="1")
        p.add_argument("--deadline", type=float, default=None, help="epoch seconds (default now + MAX_HOURS)")
        p.add_argument("models", nargs="+", help="model yamls (configs/models/*.yaml), optionally @tp")
    w = sub.add_parser("worker")
    w.add_argument("--cfg", required=True)
    w.add_argument("--steps", required=True)
    w.add_argument("--deadline", type=float, required=True)
    w.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "worker":
        return worker(a.cfg, a.steps, a.deadline, OUT, a.run_id)

    if hasattr(signal, "SIGHUP"):
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, _on_term)
    deadline = a.deadline or time.time() + float(os.environ.get("MAX_HOURS", "4")) * 3600
    run_id = time.strftime("%Y%m%dT%H%M%S")
    phases = ["1", "2"] if a.phase == "all" else [a.phase]
    cfgs, srcs = [], {}
    for spec in a.models:
        path, _, tp = spec.partition("@")
        cfgs.append(derive(path, OUT, resolve_revision=(a.cmd == "run"), tp=int(tp or 1)))
        srcs[cfgs[-1]] = path
    if a.cmd == "run":
        progress(OUT, event="run_start", run=run_id, models=[cfg_name(c) for c in cfgs], phase=a.phase,
                 deadline=deadline)
    # MODEL_MAJOR=1 (needs a fixed SELFREC_PANEL): both phases per model before the next model, so one
    # download serves both (with PRUNE_HF=1 the phase-major order downloads every model twice).
    model_major = os.environ.get("MODEL_MAJOR", "0") == "1" and len(phases) > 1
    if model_major and not os.environ.get("SELFREC_PANEL"):
        raise SystemExit("MODEL_MAJOR=1 needs SELFREC_PANEL (the panel must not depend on run order)")
    order = [(ph, c) for c in cfgs for ph in phases] if model_major else [(ph, c) for ph in phases for c in cfgs]
    for i, (ph, c) in enumerate(order):
        if True:  # (kept the old loop body's indentation)
            name = cfg_name(c)
            steps = phase1_steps(OUT) if ph == "1" else phase2_steps(name, OUT)
            runs = [(c, steps)]
            if ph == "1":
                import yaml
                pb = yaml.safe_load(Path(c).read_text(encoding="utf-8")).get("params_b")
                vl, hf = split_backends(steps, pb)
                runs = [(c, vl)]
                if hf:
                    runs.append((derive(srcs[c], OUT, resolve_revision=(a.cmd == "run"), backend="hf"), hf))
            for rc, rsteps in runs:
                rname = cfg_name(rc)
                if a.cmd == "plan":
                    todo = pending(rsteps, rname, OUT)
                    print(f"phase {ph} {rname}: {[s['key'] for s in todo] or 'nothing to do'}")
                    continue
                if ph == "1":
                    manifest(rc, OUT)
                if rsteps:
                    run_model(rc, rsteps, deadline, OUT, run_id)
            last_use = not model_major or ph == phases[-1]
            if a.cmd == "run" and last_use:
                prune_hf_cache(c)
        if ph == "2" and a.cmd == "run" and (i == len(order) - 1 or (not model_major and order[i + 1][0] != "2")):
            cpu_scoring(OUT, deadline)
    if a.cmd == "run":
        progress(OUT, event="run_end", run=run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
