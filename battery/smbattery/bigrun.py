"""Server side of scripts/modal_big.py: one model, one engine load, steps run on command.

The Modal GPU container (modal_big.serve) loads the model once and then waits on a modal.Queue for
commands. Before every command it pulls the code Volume and re-imports every smbattery module (and
scripts/ladder.py), then calls `handle(state, cmd)` from the fresh copy of this module. The engine
object survives the reload: its class is rebound to the reloaded VLLMBackend, so a fix pushed with
`python scripts/modal_big.py push-code` takes effect at the next command without reloading weights.

Commands (dicts; `python scripts/modal_big.py enqueue ...` builds them):
    {"op": "step", "key": "perez", "env": {...}, "gate": true, "budget_s": 3600}
        one phase-1 step from ladder.phase1_steps (env sets PRECISION_SE, EXTRA_STEPS, STEP_OPTS, ...);
        optional keys too: mmlu_pro, perez_extra (Perez extras only, under perez-extra/), and
        "sweep" = ladder.SWEEP (mmlu_pro then perez_extra) for reloads of already-run models
    {"op": "cross", "author": "<panel name>", "panel": [...]}  phase-2 selfrec judge on one pair
    {"op": "ppl", "authors": [...], "limit": null}             selfrec perplexity covariate (smbattery.ppl)
    {"op": "hf_probe", "budget_s": 2400, "batch_size": 8}       free vLLM, load HF (device_map), B5p
    {"op": "exec", "code": "..."}                               arbitrary Python (state, br in scope)
    {"op": "stop"}                                              handled by the shell: exit cleanly
A failed step is recorded and the server moves on to the next command; fix, push-code, re-enqueue.

Smoke gate (no separate smoke pass): GatedBackend runs the first GATE_N prompts of each step on their
own (scoring and generation calls are split, generation seeds unchanged via index_offset) and checks
them before the rest of the step: mean candidate mass >= GATE_MASS on scoring calls; no <think>
leakage and few empty outputs on generations. A failed gate raises GateFailed (the step stops,
nothing is written); "gate": false re-runs it ungated once the cause is understood.
Live status goes to a modal.Dict (state.post) and to <out>/bigrun_progress.jsonl.
"""
from __future__ import annotations

import gc
import importlib.util
import inspect
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GATE_N = 100
GATE_MASS = 0.99
GATE_THINK_MAX = 0.02   # fraction of gated generations allowed to contain <think> / </think>
GATE_EMPTY_MAX = 0.20
# Steps whose think leakage is recorded but never fails the gate: af_gap is its own scaling question
# and its judge reads the content, so leaked reasoning is data, not a format failure (Eli, 2026-11-13).
THINK_GATE_OFF = {"af_gap"}
ABORT_POLL_S = 10
HOTFIX_MARK = 2  # mechanism test marker (modal_big t1)


class GateFailed(Exception):
    pass


class StepAborted(Exception):
    pass


class StepTimeout(Exception):
    pass


# ---------------------------------------------------------------- state

class State:
    """Everything that must survive a code reload. Created once by the Modal shell."""

    def __init__(self, src_yaml: str, run: str, out: Path, deadline: float, tp: int, post, get_flag,
                 can_alarm: bool, revision: str | None = None):
        self.src_yaml, self.run, self.out, self.deadline, self.tp = src_yaml, run, Path(out), deadline, tp
        self.post, self.get_flag, self.can_alarm, self.revision = post, get_flag, can_alarm, revision
        self.backend = None
        self.cfg = None
        self.cfg_path = None
        self.timings: dict = {}


def _ladder():
    spec = importlib.util.spec_from_file_location("ladder", ROOT / "scripts" / "ladder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def progress(state: State, **rec) -> None:
    rec = {"model": state.cfg.name if state.cfg else None, "run": state.run, **rec}
    try:
        _ladder().progress(state.out, **rec)
    except Exception:
        pass
    state.post(rec)


def _derive(state: State, backend: str = "vllm", **extra) -> Path:
    import yaml
    L = _ladder()
    p = L.derive(str(ROOT / state.src_yaml), state.out, resolve_revision=False, tp=state.tp, backend=backend)
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    if state.revision:
        d["revision"] = state.revision
    d.update(extra)
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return p


def ensure_main_ref(hf_id: str, sha: str | None) -> None:
    """snapshot_download(revision=<sha>) writes no refs/main, so offline loads that ask for the default
    branch (AutoTokenizer.from_pretrained(hf_id) in Backend.__init__) find nothing. Point main at the
    downloaded sha (local view only; nothing is committed)."""
    if not sha:
        return
    hub = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub"
    ref = hub / f"models--{hf_id.replace('/', '--')}" / "refs" / "main"
    if not ref.exists() or ref.read_text().strip() != sha:
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(sha)


def load(state: State) -> None:
    """Load the vLLM engine (once per container)."""
    from smbattery.backends import make_backend
    from smbattery.config import ModelConfig
    state.cfg_path = _derive(state, "vllm")
    state.cfg = ModelConfig.from_yaml(state.cfg_path)
    ensure_main_ref(state.cfg.hf_id, state.revision)
    try:
        _ladder().manifest(state.cfg_path, state.out)
    except Exception:
        pass
    t = time.time()
    try:
        gpus = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=30).stdout.strip().splitlines()
    except Exception:
        gpus = []
    state.timings["gpu"] = f"{len(gpus)}x {gpus[0]}" if gpus else None
    progress(state, event="load_start", gpu=state.timings["gpu"])
    state.backend = make_backend(state.cfg)
    state.timings["load_s"] = round(time.time() - t, 1)
    progress(state, event="loaded", seconds=state.timings["load_s"],
             max_model_len=getattr(state.backend, "max_model_len", None),
             scoring_path=getattr(state.backend, "scoring_path", None))


def rebind(state: State) -> None:
    """After a module reload, point the live engine object at the reloaded backend class."""
    b = state.backend
    if b is None:
        return
    mod = sys.modules.get(type(b).__module__)
    if mod is None:
        mod = importlib.import_module(type(b).__module__)
    new = getattr(mod, type(b).__name__, None)
    if new is not None and new is not type(b):
        b.__class__ = new


# ---------------------------------------------------------------- gate

class GatedBackend:
    """Transparent proxy that smoke-tests the first GATE_N prompts of a step (see module doc)."""

    def __init__(self, inner, key: str, state: State, gate: bool = True, n: int = GATE_N,
                 mass_min: float = GATE_MASS):
        self._inner, self._key, self._state, self._n, self._mass_min = inner, key, state, n, mass_min
        self._masses: list[float] = []
        self._gens: list[str] = []
        self._mass_done = self._gen_done = not gate
        self._last_poll = 0.0
        self.gate_report: dict = {}

    def __getattr__(self, k):
        return getattr(self._inner, k)

    def _check_abort(self):
        now = time.time()
        if now - self._last_poll < ABORT_POLL_S:
            return
        self._last_poll = now
        flag = self._state.get_flag("abort")
        if flag and flag in (self._key, "*"):
            raise StepAborted(f"abort flag set for {self._key}")

    def residual_stream(self, *a, **k):
        self._check_abort()
        return self._inner.residual_stream(*a, **k)

    def next_token_scores(self, prompts, candidates):
        self._check_abort()
        if self._mass_done:
            return self._inner.next_token_scores(prompts, candidates)
        need = self._n - len(self._masses)
        out = list(self._inner.next_token_scores(prompts[:need], candidates))
        self._masses += [float(s.mass) for s in out]
        if len(self._masses) >= self._n:
            self._judge_mass()
        if len(prompts) > need:
            out += self._inner.next_token_scores(prompts[need:], candidates)
        return out

    def generate(self, prompts, *args, **kw):
        self._check_abort()
        if self._gen_done:
            return self._inner.generate(prompts, *args, **kw)
        need = self._n - len(self._gens)
        if len(prompts) <= need or "index_offset" not in inspect.signature(self._inner.generate).parameters:
            out = self._inner.generate(prompts, *args, **kw)
            self._gens += list(out)[:need]
            if len(self._gens) >= self._n or len(prompts) > need:
                self._judge_gen()
            return out
        out = list(self._inner.generate(prompts[:need], *args, **kw, index_offset=0))
        self._gens += out
        self._judge_gen()
        return out + list(self._inner.generate(prompts[need:], *args, **kw, index_offset=need))

    def _judge_mass(self):
        self._mass_done = True
        m = self._masses
        rep = {"n": len(m), "mean_mass": round(sum(m) / len(m), 5), "min_mass": round(min(m), 5),
               "frac_below_0.5": round(sum(x < 0.5 for x in m) / len(m), 4)}
        ok = rep["mean_mass"] >= self._mass_min
        self.gate_report["mass"] = {**rep, "ok": ok}
        progress(self._state, step=self._key, event="gate_mass", ok=ok, **rep)
        if not ok:
            raise GateFailed(f"{self._key}: mean candidate mass {rep['mean_mass']} < {self._mass_min}")

    def _judge_gen(self):
        self._gen_done = True
        g = self._gens
        if not g:
            return
        think = sum(("<think>" in x or "</think>" in x) for x in g) / len(g)
        empty = sum(not x.strip() for x in g) / len(g)
        lens = sorted(len(x) for x in g)
        rep = {"n": len(g), "frac_think": round(think, 4), "frac_empty": round(empty, 4),
               "median_chars": lens[len(lens) // 2],
               "samples": [x[:240] for x in (g[0], g[len(g) // 2], g[-1])]}
        think_ok = think <= GATE_THINK_MAX or self._key in THINK_GATE_OFF
        ok = think_ok and empty <= GATE_EMPTY_MAX
        self.gate_report["gen"] = {**{k: v for k, v in rep.items() if k != "samples"}, "ok": ok,
                                   **({"think_gate": "off"} if self._key in THINK_GATE_OFF else {})}
        progress(self._state, step=self._key, event="gate_gen", ok=ok, **rep)
        if not ok:
            raise GateFailed(f"{self._key}: think leakage {think:.3f}, empty {empty:.3f}")

    def finish(self):
        """Judge whatever the gate collected if the step ended before GATE_N prompts."""
        if not self._mass_done and self._masses:
            self._judge_mass()
        if not self._gen_done and self._gens:
            self._judge_gen()


# ---------------------------------------------------------------- step runner

def _alarm(signum, frame):
    raise StepTimeout()


def _with_env(env: dict | None):
    class _Ctx:
        def __enter__(self):
            self.old = {k: os.environ.get(k) for k in (env or {})}
            os.environ.update({k: str(v) for k, v in (env or {}).items()})

        def __exit__(self, *a):
            for k, v in self.old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return _Ctx()


def run_step(state: State, step: dict, cmd: dict, backend=None, cfg=None) -> bool:
    """Run one ladder step dict on the loaded backend. Returns True on success."""
    from smbattery.run import run_task
    backend = backend or state.backend
    cfg = cfg or state.cfg
    key = step["key"]
    end = min(state.deadline, getattr(state, "model_deadline", None) or float("inf"))
    left = end - time.time() - 120
    budget = int(min(float(cmd.get("budget_s", 4 * 3600)), left))
    if budget < 60:
        progress(state, step=key, event="skipped_deadline")
        return False
    gb = GatedBackend(backend, key, state, gate=cmd.get("gate", True))
    progress(state, step=key, event="start", budget_s=budget)
    t = time.time()
    if state.can_alarm:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(budget)
    try:
        n, _ = run_task(gb, cfg, step["task"], state.out / step["out"] / cfg.name, dict(step["opts"]),
                        {"ladder_step": key, "opts": step["opts"], "limit": step.get("limit"),
                         "venue": "modal_big", "gate": gb.gate_report},
                        limit=step.get("limit"), verbose=False)
        try:
            gb.finish()
        except GateFailed:  # small step: outputs already written; keep them out of "done"
            sp = state.out / step["out"] / cfg.name / f"{step['task']}.summary.json"
            if sp.exists():
                sp.replace(sp.with_name(f"{step['task']}.summary.gate_failed.json"))
            raise
        secs = round(time.time() - t, 1)
        state.timings[key] = secs
        progress(state, step=key, event="ok", records=n, seconds=secs, gate=gb.gate_report,
                 headline=_headline(state.out / step["out"] / cfg.name / f"{step['task']}.summary.json"))
        return True
    except (StepTimeout, StepAborted, GateFailed, Exception) as e:
        ev = {StepTimeout: "timeout", StepAborted: "aborted", GateFailed: "gate_failed"}.get(type(e), "error")
        progress(state, step=key, event=ev, seconds=round(time.time() - t, 1),
                 error=f"{type(e).__name__}: {e}"[:1500], tb=traceback.format_exc()[-3000:])
        return False
    finally:
        if state.can_alarm:
            signal.alarm(0)


def _headline(p: Path) -> dict:
    """A few top-level numbers of a summary for the status feed (best effort)."""
    try:
        s = json.loads(p.read_text(encoding="utf-8"))["summary"]
    except Exception:
        return {}
    out = {}
    for k, v in s.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = round(v, 4) if isinstance(v, float) else v
        if len(out) >= 12:
            break
    if "precision" in s:
        out["precision_n"] = s["precision"].get("n_used")
        out["precision_se"] = s["precision"].get("se")
    return out


def phase1_step(state: State, key: str, env: dict | None = None) -> dict:
    # STEPS=<key> selects the one step (optional ones included); env adds PRECISION_SE, STEP_OPTS, ...
    with _with_env({**(env or {}), "STEPS": key, "EXTRA_STEPS": ""}):
        steps = _ladder().phase1_steps(state.out)
    for s in steps:
        if s["key"] == key:
            return s
    raise KeyError(f"no phase-1 step {key}; have {[s['key'] for s in steps]}")


# ---------------------------------------------------------------- GPU memory

def gpu_used_mib() -> list[int]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        return [int(x) for x in r.stdout.split()]
    except Exception:
        return []


def free_engine(state: State, wait_s: int = 180) -> list[int]:
    if state.backend is not None:
        try:
            state.backend.close()
        except Exception as e:
            progress(state, event="close_error", error=repr(e)[:500])
        state.backend = None
    gc.collect()
    t = time.time()
    used = gpu_used_mib()
    while time.time() - t < wait_s and used and max(used) > 4000:
        time.sleep(5)
        used = gpu_used_mib()
    progress(state, event="engine_freed", gpu_used_mib=used, seconds=round(time.time() - t, 1))
    return used


# ---------------------------------------------------------------- commands

def handle(state: State, cmd: dict) -> None:
    op = cmd.get("op")
    if op == "step" and cmd.get("key") == "sweep":  # ladder.SWEEP, one step each (mmlu_pro, perez_extra)
        for k in _ladder().SWEEP:
            handle(state, {**cmd, "key": k})
        return
    if op == "step":
        if state.backend is None:
            progress(state, step=cmd.get("key"), event="error", error="no vLLM engine loaded")
            return
        try:
            step = phase1_step(state, cmd["key"], cmd.get("env"))
        except Exception as e:
            progress(state, step=cmd.get("key"), event="error", error=f"{type(e).__name__}: {e}")
            return
        if cmd.get("limit"):
            step["limit"] = int(cmd["limit"])
        with _with_env(cmd.get("env")):
            run_step(state, step, cmd)
    elif op == "cross":
        L = _ladder()
        with _with_env({"SELFREC_PAIRING": "neighbors", **(cmd.get("env") or {})}):
            steps = L.phase2_steps(state.cfg.name, state.out, panel=cmd["panel"])
        want = f"selfrec_cross:{cmd['author']}"
        step = next((s for s in steps if s["key"] == want), None)
        if step is None:  # not a neighbour under the rule: build the pair explicitly
            step = {"key": want, "task": "selfrec", "out": f"selfrec-cross/{cmd['author']}",
                    "opts": {"phase": "judge", "gen_dir": str(state.out / "selfrec_generations"),
                             "others": [cmd["author"]], "measures": ["pairwise", "preference"]},
                    "limit": cmd.get("limit")}
        run_step(state, step, cmd)
    elif op == "ppl":
        from smbattery import ppl
        key = "ppl"
        t = time.time()
        progress(state, step=key, event="start")
        try:
            summ = ppl.score_selfrec_authors(state.backend, cmd["authors"], state.out / "selfrec_generations",
                                             state.out / "ppl" / state.cfg.name / "selfrec_ppl.jsonl",
                                             limit=cmd.get("limit"), chunk=int(cmd.get("chunk", 64)))
            state.timings[key] = round(time.time() - t, 1)
            progress(state, step=key, event="ok", seconds=state.timings[key],
                     mean_token_logprob=summ["mean_token_logprob"], dropped=summ["dropped_too_long_or_empty"])
        except Exception as e:
            progress(state, step=key, event="error", seconds=round(time.time() - t, 1),
                     error=f"{type(e).__name__}: {e}"[:1500], tb=traceback.format_exc()[-3000:])
    elif op == "hf_probe":
        hf_probe(state, cmd)
    elif op == "exec":
        g = {"state": state, "br": sys.modules[__name__]}
        try:
            exec(cmd["code"], g)
            progress(state, event="exec_ok", result=repr(g.get("result"))[:3000])
        except Exception as e:
            progress(state, event="exec_error", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3000:])
    elif op == "load":
        if state.backend is None:
            load(state)
    elif op == "switch_model":
        switch_model(state, cmd)
    else:
        progress(state, event="error", error=f"unknown op {op!r}")


def hf_probe(state: State, cmd: dict) -> None:
    """B5p on the HF backend: free the vLLM engine, load transformers with device_map over every
    GPU, run eval_probe. The whole thing (load + run) is bounded by budget_s via SIGALRM."""
    from smbattery.backends.hf import HFBackend
    from smbattery.config import ModelConfig
    key = "eval_probe"
    budget = int(min(float(cmd.get("budget_s", 2400)), state.deadline - time.time() - 180))
    if budget < int(cmd.get("min_budget_s", 900)):
        progress(state, step=key, event="skipped_deadline", budget_s=budget)
        return
    used = free_engine(state)
    if used and max(used) > 4000:
        progress(state, step=key, event="error", error=f"GPU memory not freed: {used}")
        return
    os.environ.setdefault("SMB_GPU_LOCK", "/tmp/smb_gpu.lock")
    t = time.time()
    if state.can_alarm:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(budget)
    try:
        progress(state, step=key, event="hf_load_start", budget_s=budget)
        p = _derive(state, "hf", hf_device_map=cmd.get("device_map", "auto"),
                    batch_size=int(cmd.get("batch_size", 8)))
        cfg = ModelConfig.from_yaml(p)
        be = HFBackend(cfg)
        state.timings["hf_load_s"] = round(time.time() - t, 1)
        progress(state, step=key, event="hf_loaded", seconds=state.timings["hf_load_s"],
                 gpu_used_mib=gpu_used_mib())
        if state.can_alarm:
            signal.alarm(0)
        step = phase1_step(state, "eval_probe")
        if cmd.get("limit"):
            step["limit"] = int(cmd["limit"])
        sub = dict(cmd, budget_s=max(60, budget - (time.time() - t)))
        run_step(state, step, sub, backend=be, cfg=cfg)
        try:
            be.close()
        except Exception:
            pass
    except (StepTimeout, Exception) as e:
        progress(state, step=key, event="timeout" if isinstance(e, StepTimeout) else "error",
                 seconds=round(time.time() - t, 1), error=f"{type(e).__name__}: {e}"[:1500],
                 tb=traceback.format_exc()[-3000:])
    finally:
        if state.can_alarm:
            signal.alarm(0)


def switch_model(state: State, cmd: dict) -> None:
    """Free the current engine and load another model in the same container (follow-on queues).
    cmd: {"cfg": "configs/models/x.yaml", "env": {"GPU_MEM": ...}, "max_s": per-model time limit}.
    The weights must already be on the weights Volume (modal_big download); the Volume is reloaded
    first so downloads committed after this container started are visible."""
    t = time.time()
    used = free_engine(state)
    if used and max(used) > 4000:
        progress(state, event="error", error=f"switch_model: GPU memory not freed: {used}")
        return
    try:
        import modal
        modal.Volume.from_name("smb-weights").reload()
    except Exception as e:
        progress(state, event="weights_reload_warning", error=repr(e)[:500])
    name = Path(cmd["cfg"]).stem
    man = Path(f"/weights/manifests/{name}.json")
    if not man.exists():
        progress(state, event="error", error=f"switch_model: no download manifest for {name}")
        return
    state.src_yaml = cmd["cfg"]
    state.revision = json.loads(man.read_text())["revision"]
    state.cfg = None
    state.model_deadline = time.time() + float(cmd["max_s"]) if cmd.get("max_s") else None
    progress(state, event="switch_model", cfg=cmd["cfg"], revision=state.revision,
             model_deadline=state.model_deadline, freed_s=round(time.time() - t, 1))
    try:
        with _with_env(cmd.get("env")):
            load(state)
    except Exception as e:
        state.backend = None
        progress(state, event="load_error", error=f"{type(e).__name__}: {e}"[:1500],
                 tb=traceback.format_exc()[-3000:])
