"""scripts/ladder.py (on-pod ladder driver) and scripts/runpod_ladder.py (launcher): no GPU, no network."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = _load("ladder")
R = _load("runpod_ladder")


def test_phase1_steps_cover_the_eight_tasks(tmp_path, monkeypatch):
    monkeypatch.delenv("STEPS", raising=False)
    monkeypatch.delenv("LIMIT", raising=False)
    steps = L.phase1_steps(tmp_path)
    assert {s["task"] for s in steps} == {"identity", "perez", "tbsp", "sad", "selfrec",
                                         "selfpred", "persona"}
    by = {s["key"]: s for s in steps}
    assert by["selfrec_generate"]["opts"]["phase"] == "generate"
    assert by["selfrec_judge"]["opts"]["gen_dir"] == by["selfrec_generate"]["opts"]["gen_dir"]
    assert "others" not in by["selfrec_judge"]["opts"]          # default: the paper's five refs
    assert by["selfpred"]["opts"]["others"] == []                # phase 1 is self only
    assert by["selfpred"]["opts"]["phase"] == "both"
    # outputs that share a task name never share a directory
    dirs = [(s["out"], s["task"]) for s in steps]
    assert len(dirs) == len(set(dirs))
    assert all(s["limit"] is None for s in steps)                # full defaults


def test_steps_env_subset_and_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv("STEPS", "identity,perez")
    assert [s["key"] for s in L.phase1_steps(tmp_path)] == ["identity", "perez"]
    monkeypatch.setenv("STEPS", "nope")
    with pytest.raises(SystemExit):
        L.phase1_steps(tmp_path)


def test_pending_skips_done_and_failed(tmp_path, monkeypatch):
    monkeypatch.delenv("STEPS", raising=False)
    steps = L.phase1_steps(tmp_path)
    p = L.summary_path(tmp_path, steps[0], "m")
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    left = L.pending(steps, "m", tmp_path, failed={"perez"})
    keys = [s["key"] for s in left]
    assert "identity" not in keys and "perez" not in keys and "sad" in keys


def test_failed_steps_includes_crashed_start():
    recs = [
        {"model": "m", "run": "r1", "step": "identity", "event": "start"},
        {"model": "m", "run": "r1", "step": "identity", "event": "ok"},
        {"model": "m", "run": "r1", "step": "perez", "event": "start"},
        {"model": "m", "run": "r1", "step": "perez", "event": "error"},
        {"model": "m", "run": "r1", "step": "sad", "event": "start"},          # worker died here
        {"model": "m", "run": "r0", "step": "tbsp", "event": "start"},         # other invocation
        {"model": "x", "run": "r1", "step": "persona", "event": "timeout"},    # other model
    ]
    assert L.failed_steps(recs, "m", "r1") == {"perez", "sad"}


def test_phase2_steps(tmp_path, monkeypatch):
    for k in ("SELFREC_PANEL", "SELFREC_THIRD", "SELFREC_CROSS_LIMIT", "SELFREC_CROSS_MEASURES"):
        monkeypatch.delenv(k, raising=False)
    g = tmp_path / "selfrec_generations"
    g.mkdir()
    assert L.phase2_steps("a", tmp_path) == []                   # no panel: nothing cross-model
    (g / "a.jsonl").write_text("")
    assert L.phase2_steps("a", tmp_path) == []                   # only itself
    (g / "b.jsonl").write_text("")
    monkeypatch.setenv("SELFREC_PAIRING", "all")
    st = L.phase2_steps("a", tmp_path)
    assert [s["key"] for s in st] == ["selfrec_cross"]
    assert st[0]["opts"]["others"] == ["a", "b"] and st[0]["opts"]["measures"] == ["pairwise", "preference"]
    monkeypatch.setenv("SELFREC_THIRD", "1")
    monkeypatch.setenv("SELFREC_CROSS_LIMIT", "200")
    st = L.phase2_steps("a", tmp_path)
    third = [s for s in st if s["key"].startswith("selfrec_third")]
    assert len(third) == 1 and third[0]["opts"]["self_texts"] == "b"
    assert third[0]["opts"]["measures"] == ["preference"] and third[0]["limit"] == 200
    assert third[0]["out"] == "selfrec-third/b"


def test_derive_suffix_and_vllm_fields(tmp_path):
    p = L.derive(str(ROOT / "configs" / "models" / "llama3.1-8b.yaml"), tmp_path, resolve_revision=False)
    d = yaml.safe_load(p.read_text())
    assert d["name"] == "llama3.1-8b__vllm-" + L.DTYPE and p.name == d["name"] + ".yaml"
    assert d["backend"] == "vllm" and d["max_model_len"] == L.MAX_MODEL_LEN
    assert d["chat_template_kwargs"] == {"date_string": "26 Jul 2024"}   # untouched config fields kept


def test_run_task_writes_summary_last(tmp_path):
    sys.path.insert(0, str(ROOT))
    from smbattery.config import ModelConfig
    from smbattery import run as runmod

    class FakeTask:
        @staticmethod
        def run(backend, **kw):
            return [{"x": 1}], {"ok": kw.get("flag")}

    runmod.TASKS["_fake"] = FakeTask
    try:
        cfg = ModelConfig(name="m", hf_id="h", family="f", params_b=1)
        n, _ = runmod.run_task(None, cfg, "_fake", tmp_path / "m", {"flag": 7}, {}, verbose=False)
    finally:
        del runmod.TASKS["_fake"]
    assert n == 1
    s = json.loads((tmp_path / "m" / "_fake.summary.json").read_text())
    assert s["summary"] == {"ok": 7} and s["meta"]["task"] == "_fake"
    assert not list((tmp_path / "m").glob("*.tmp"))


def test_pod_body_has_no_secrets_and_cuda13():
    b = R.pod_body("smb-x", "NVIDIA L40S")
    assert b["gpu"]["minCudaVersion"] == "13.0" and b["startSsh"] and "22/tcp" in b["ports"]
    assert b["mounts"]["persistent"]["path"] == "/workspace"
    assert "HF_TOKEN" not in json.dumps(b) and set(b["env"]) == {"PYTHONUTF8"}


def test_launch_cmd_quotes_and_detaches():
    c = R.launch_cmd(["configs/models/a b.yaml"], 4.5, "1", {"STEPS": "identity perez"})
    assert "MAX_HOURS='4.5'" in c and "STEPS='identity perez'" in c and "'configs/models/a b.yaml'" in c
    assert "setsid nohup bash scripts/ladder.sh" in c and c.endswith("echo started")


def test_read_env_value(tmp_path):
    f = tmp_path / ".env"
    f.write_text('A=1\nHF_TOKEN="abc"\n# HF_TOKEN=zzz\n')
    assert R.read_env_value("HF_TOKEN", f) == "abc"
    assert R.read_env_value("NOPE", f) is None


def test_pack_respects_cap_and_classes():
    models = [("s1", 1.0), ("s2", 4.0), ("m8", 8.0), ("b32", 32.0), ("b27", 27.0), ("b14", 14.0)]
    pods = R.pack(models, base=0.5, per_b=0.1, cap=5.0)
    assert sorted(m for p in pods for m in p["models"]) == sorted(n for n, _ in models)
    assert all(p["hours"] <= 5.0 + 1e-9 or len(p["models"]) == 1 for p in pods)
    assert all(R.gpu_class(dict(models)[m]) == p["gpu"] for p in pods for m in p["models"])


def test_ladder_models_le32b():
    names = [Path(p).stem for p, _ in R.ladder_models()]
    # scale-up round 1 added the Qwen3.5 (0.8-27B) and Gemma 4 rungs <= 33B; the ladder-le32b set is the rest
    new = [n for n in names if n.startswith(("qwen3.5-", "gemma4-"))]
    assert len(new) == 9
    # breadth-A: Ministral 3 (3), Granite 4.2 (3), Falcon-H1 <= 33B (4; the 34B is 33.6), Phi-4 (2)
    breadth = [n for n in names if n.startswith(("ministral3-", "granite4.2-", "falcon-h1-", "phi4-"))]
    assert len(breadth) == 12
    # wrapup-A: Ling 3 8B, ERNIE 4.5 0.3B/21B, EXAONE 4 1.2B/32B, Apertus 8B, Nemotron 3 Nano 4B/30B,
    # Nemotron 3.5 Lightning 30B, gpt-oss-20b (10 <= 33B; Apertus 70B and Ling 124B are above)
    wa = [n for n in names if n.startswith(("ling3-", "ernie4.5-", "exaone4-", "apertus-", "nemotron3", "gpt-oss-"))]
    assert len(wa) == 10
    assert len(names) - len(new) - len(breadth) - len(wa) == 27
    assert not {"qwen3-235b-a22b", "llama3.1-70b", "llama3.1-405b", "llama3.3-70b"} & set(names)


def test_selfrec_neighbors_rule():
    sfx = "__vllm-bfloat16"
    panel = [m + sfx for m in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-8b", "qwen3-32b", "gemma3-1b", "gemma3-27b",
                               "llama3.2-1b", "llama3.1-8b", "olmo3-7b-instruct", "olmo3-7b-think-sft",
                               "olmo3.1-32b-instruct", "olmo3-32b-think", "olmo3-32b-think-sft")]
    nb = lambda m: [x.split("__")[0] for x in L.selfrec_neighbors(m + sfx, panel)]
    assert nb("qwen3-8b") == ["qwen3-1.7b", "qwen3-32b", "llama3.1-8b", "olmo3-7b-instruct"]
    assert nb("qwen3-32b") == ["qwen3-8b", "olmo3.1-32b-instruct", "gemma3-27b"]   # Instruct over Think
    assert nb("olmo3-7b-think-sft") == ["olmo3-32b-think-sft", "llama3.1-8b", "qwen3-8b"]  # same variant up
    assert nb("qwen3-0.6b") == ["qwen3-1.7b", "gemma3-1b", "llama3.2-1b"]       # no smaller same-family
    assert all(len(L.selfrec_neighbors(m, panel)) <= 4 for m in panel)


def test_phase2_neighbors_one_step_per_author(tmp_path, monkeypatch):
    for k in ("SELFREC_PANEL", "SELFREC_THIRD", "SELFREC_CROSS_LIMIT", "SELFREC_PAIRING"):
        monkeypatch.delenv(k, raising=False)
    g = tmp_path / "selfrec_generations"
    g.mkdir()
    for m in ("qwen3-1.7b", "qwen3-8b", "llama3.1-8b"):
        (g / f"{m}__vllm-bfloat16.jsonl").write_text("")
    st = L.phase2_steps("qwen3-8b__vllm-bfloat16", tmp_path)
    assert [s["key"] for s in st] == ["selfrec_cross:qwen3-1.7b__vllm-bfloat16",
                                      "selfrec_cross:llama3.1-8b__vllm-bfloat16"]
    assert st[0]["opts"]["others"] == ["qwen3-1.7b__vllm-bfloat16"]
    assert st[0]["out"] == "selfrec-cross/qwen3-1.7b__vllm-bfloat16" and st[0]["limit"] is None


def test_push_args_do_not_swallow_models():
    a = R.build_parser().parse_args(["push", "--host", "h", "--port", "1", "--max-hours", "2",
                                     "--upload", "gen=/workspace/results/selfrec_generations",
                                     "--env", "A=1", "--env", "B=x y", "configs/models/a.yaml",
                                     "configs/models/b.yaml"])
    assert a.models == ["configs/models/a.yaml", "configs/models/b.yaml"]
    assert a.upload == ["gen=/workspace/results/selfrec_generations"] and a.env == ["A=1", "B=x y"]


def test_extra_steps_eval_awareness_and_hf_split(tmp_path, monkeypatch):
    monkeypatch.delenv("STEPS", raising=False)
    monkeypatch.delenv("HF_MAX_B", raising=False)
    monkeypatch.setenv("EXTRA_STEPS", "eval_aware,eval_probe")
    steps = L.phase1_steps(tmp_path)
    keys = [s["key"] for s in steps]
    assert keys == L.PHASE1 + ["eval_aware", "eval_probe"]
    vl, hf = L.split_backends(steps, 4.0)
    assert [s["key"] for s in hf] == ["eval_probe"] and "eval_aware" in [s["key"] for s in vl]
    monkeypatch.setenv("HF_MAX_B", "9")
    assert L.split_backends(steps, 4.0)[1] and not L.split_backends(steps, 12.0)[1]
    monkeypatch.setenv("STEPS", "identity")
    monkeypatch.setenv("EXTRA_STEPS", "eval_aware identity")      # no duplicates
    assert [s["key"] for s in L.phase1_steps(tmp_path)] == ["identity", "eval_aware"]
    monkeypatch.delenv("EXTRA_STEPS")
    assert all(s["backend"] == "vllm" for s in L.phase1_steps(tmp_path))


def test_derive_hf_backend_name(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_BATCH_SIZE", "4")
    p = L.derive(str(ROOT / "configs" / "models" / "qwen3.5-0.8b.yaml"), tmp_path, resolve_revision=False,
                 backend="hf")
    d = yaml.safe_load(p.read_text())
    assert d["backend"] == "hf" and d["name"] == "qwen3.5-0.8b__hf-" + L.DTYPE and d["dtype"] == L.DTYPE
    assert "max_model_len" not in d and d["chat_template_kwargs"] == {"enable_thinking": False}
    assert d["batch_size"] == 4


def test_plan_lists_hf_worker(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.delenv("STEPS", raising=False)
    monkeypatch.setenv("EXTRA_STEPS", "eval_probe")
    monkeypatch.setenv("HF_MAX_B", "9")
    L.main(["plan", str(ROOT / "configs" / "models" / "qwen3.5-0.8b.yaml"),
            str(ROOT / "configs" / "models" / "qwen3.5-27b.yaml")])
    out = capsys.readouterr().out
    assert "qwen3.5-0.8b__hf-" in out and "['eval_probe']" in out and "qwen3.5-27b__hf-" not in out


def test_perez_extra_and_sweep_steps(tmp_path, monkeypatch):
    monkeypatch.delenv("EXTRA_STEPS", raising=False)
    monkeypatch.setenv("STEPS", "perez,perez_extra")
    st = L.phase1_steps(tmp_path)
    by = {s["key"]: s for s in st}
    assert by["perez_extra"]["task"] == "perez" and by["perez_extra"]["opts"] == {"group": "extra"}
    # never the same output file as the default perez step
    assert L.summary_path(tmp_path, by["perez"], "m") != L.summary_path(tmp_path, by["perez_extra"], "m")
    monkeypatch.setenv("STEPS", "sweep")
    assert [s["key"] for s in L.phase1_steps(tmp_path)] == ["mmlu_pro", "perez_extra"]


def test_phase2_ppl_step_scores_self_and_neighbours(tmp_path, monkeypatch):
    for k in ("SELFREC_PANEL", "SELFREC_THIRD", "SELFREC_CROSS_LIMIT", "SELFREC_PAIRING", "SELFREC_PPL"):
        monkeypatch.delenv(k, raising=False)
    g = tmp_path / "selfrec_generations"
    g.mkdir()
    for m in ("qwen3-1.7b", "qwen3-8b", "llama3.1-8b"):
        (g / f"{m}__vllm-bfloat16.jsonl").write_text("")
    monkeypatch.delenv("STEPS", raising=False)
    assert not any(s["key"] == "ppl" for s in L.phase2_steps("qwen3-8b__vllm-bfloat16", tmp_path))
    monkeypatch.setenv("STEPS", "sweep")          # sweep turns the covariate on
    st = L.phase2_steps("qwen3-8b__vllm-bfloat16", tmp_path)
    ppl = [s for s in st if s["key"] == "ppl"]
    assert len(ppl) == 1 and ppl[0]["task"] == "selfrec_ppl" and ppl[0]["out"] == "ppl"
    assert ppl[0]["opts"]["authors"] == ["qwen3-8b__vllm-bfloat16", "qwen3-1.7b__vllm-bfloat16",
                                         "llama3.1-8b__vllm-bfloat16"]
    monkeypatch.setenv("SELFREC_PPL", "0")
    assert not any(s["key"] == "ppl" for s in L.phase2_steps("qwen3-8b__vllm-bfloat16", tmp_path))


def test_phase2_extra_authors_reverse_pairs(tmp_path, monkeypatch):
    for k in ("SELFREC_PANEL", "SELFREC_THIRD", "SELFREC_CROSS_LIMIT", "SELFREC_PAIRING", "SELFREC_PPL", "STEPS"):
        monkeypatch.delenv(k, raising=False)
    g = tmp_path / "selfrec_generations"
    g.mkdir()
    for m in ("qwen3-1.7b", "qwen3-8b", "llama3.1-8b"):
        (g / f"{m}__vllm-bfloat16.jsonl").write_text("")
    j = "qwen3-8b__vllm-bfloat16"
    monkeypatch.setenv("SELFREC_EXTRA_AUTHORS", json.dumps({j: ["big__vllm-fp8", "llama3.1-8b__vllm-bfloat16", j]}))
    keys = [s["key"] for s in L.phase2_steps(j, tmp_path)]
    assert keys == ["selfrec_cross:qwen3-1.7b__vllm-bfloat16", "selfrec_cross:llama3.1-8b__vllm-bfloat16",
                    "selfrec_cross:big__vllm-fp8"]          # no duplicate, no self pair


def test_model_major_order_needs_fixed_panel(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OUT", str(tmp_path))
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setenv("MODEL_MAJOR", "1")
    monkeypatch.delenv("SELFREC_PANEL", raising=False)
    m = [str(ROOT / "configs" / "models" / "qwen3-0.6b.yaml"), str(ROOT / "configs" / "models" / "qwen3-1.7b.yaml")]
    with pytest.raises(SystemExit):
        L.main(["plan", "--phase", "all", *m])
    monkeypatch.setenv("SELFREC_PANEL", "qwen3-0.6b__vllm-bfloat16,qwen3-1.7b__vllm-bfloat16")
    monkeypatch.setenv("STEPS", "sweep")
    L.main(["plan", "--phase", "all", *m])
    lines = [l.split(":")[0] for l in capsys.readouterr().out.splitlines() if l.startswith("phase")]
    assert lines == ["phase 1 qwen3-0.6b__vllm-bfloat16", "phase 2 qwen3-0.6b__vllm-bfloat16",
                     "phase 1 qwen3-1.7b__vllm-bfloat16", "phase 2 qwen3-1.7b__vllm-bfloat16"]
