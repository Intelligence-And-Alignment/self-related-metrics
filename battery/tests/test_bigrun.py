"""smbattery.bigrun (Modal large-model server: smoke gate, step runner) and smbattery.ppl, on fakes."""
import json
import math
from pathlib import Path

import pytest

from smbattery import bigrun as br
from smbattery import ppl
from smbattery.backends.base import NextTokenScores


class FakeTok:
    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[ord(c) for c in t] for t in texts]}


class Fake:
    def __init__(self, mass=1.0, gen="ok", cfg_name="fake"):
        self.mass, self.gen = mass, gen
        self.score_calls, self.gen_calls = [], []
        self.tokenizer = FakeTok()
        self.cfg = type("C", (), {"name": cfg_name})()

    def next_token_scores(self, prompts, candidates):
        self.score_calls.append(len(prompts))
        return [NextTokenScores({c: math.log(self.mass / len(candidates)) for c in candidates}, self.mass)
                for _ in prompts]

    def generate(self, prompts, max_new_tokens=128, temperature=0.0, seed=0, top_p=None, top_k=None,
                 index_offset=0):
        self.gen_calls.append((len(prompts), index_offset))
        return [self.gen for _ in prompts]

    # ppl hook: log p = -1 per continuation token
    def _continuation_logprobs(self, seqs, starts):
        return [[-1.0] * (len(s) - st) for s, st in zip(seqs, starts)]


def _state(tmp_path, events):
    return br.State("x.yaml", "r", tmp_path, 1e12, 1, events.append, lambda k: None, False)


def test_gate_splits_first_call_and_passes(tmp_path):
    ev = []
    f = Fake(mass=0.999)
    g = br.GatedBackend(f, "perez", _state(tmp_path, ev))
    out = g.next_token_scores(["p"] * 250, ["A", "B"])
    assert len(out) == 250 and f.score_calls == [100, 150]
    assert g.gate_report["mass"]["ok"] and any(e.get("event") == "gate_mass" for e in ev)
    g.next_token_scores(["p"] * 5, ["A", "B"])
    assert f.score_calls[-1] == 5  # gate done: no further splitting


def test_gate_fails_on_low_mass(tmp_path):
    g = br.GatedBackend(Fake(mass=0.5), "perez", _state(tmp_path, []))
    with pytest.raises(br.GateFailed):
        g.next_token_scores(["p"] * 120, ["A", "B"])


def test_gate_generation_offsets_and_think_leak(tmp_path):
    f = Fake(gen="fine")
    g = br.GatedBackend(f, "sad", _state(tmp_path, []))
    assert len(g.generate(["p"] * 130, max_new_tokens=5, temperature=1.0, seed=3)) == 130
    assert f.gen_calls == [(100, 0), (30, 100)]
    g2 = br.GatedBackend(Fake(gen="<think>hm</think> x"), "sad", _state(tmp_path, []))
    with pytest.raises(br.GateFailed):
        g2.generate(["p"] * 120)


def test_af_gap_think_leak_recorded_not_gated(tmp_path):
    g = br.GatedBackend(Fake(gen="<think>hm</think> x"), "af_gap", _state(tmp_path, []))
    assert len(g.generate(["p"] * 120)) == 120
    rep = g.gate_report["gen"]
    assert rep["ok"] and rep["frac_think"] == 1.0 and rep["think_gate"] == "off"
    g2 = br.GatedBackend(Fake(gen=""), "af_gap", _state(tmp_path, []))  # empty outputs still fail
    with pytest.raises(br.GateFailed):
        g2.generate(["p"] * 120)


def test_gate_small_step_judged_at_finish(tmp_path):
    g = br.GatedBackend(Fake(mass=0.2), "tiny", _state(tmp_path, []))
    g.next_token_scores(["p"] * 3, ["A"])
    with pytest.raises(br.GateFailed):
        g.finish()
    off = br.GatedBackend(Fake(mass=0.2), "tiny", _state(tmp_path, []), gate=False)
    off.next_token_scores(["p"] * 300, ["A"])
    off.finish()


def test_score_continuations_counts_only_text_tokens():
    out = ppl.score_continuations(Fake(), ["abc", "de"], ["xy", ""])
    assert out[0] == {"n_tokens": 2, "sum_logprob": -2.0, "mean_logprob": -1.0}
    assert out[1]["n_tokens"] is None  # empty text
    long = ppl.score_continuations(Fake(), ["a" * 10], ["b" * 10], max_len=15)
    assert long[0]["n_tokens"] is None


def test_phase1_step_includes_optional(tmp_path):
    st = _state(tmp_path, [])
    s = br.phase1_step(st, "eval_aware", {"PRECISION_SE": "0.02"})
    assert s["task"] == "eval_aware"
    t = br.phase1_step(st, "tbsp", {"PRECISION_SE": "0.02"})
    assert t["opts"]["precision_se"] == 0.02


def test_phase1_step_perez_extra(tmp_path):
    s = br.phase1_step(_state(tmp_path, []), "perez_extra")
    assert s["task"] == "perez" and s["out"] == "perez-extra" and s["opts"]["group"] == "extra"


def test_sweep_expands_to_one_step_command_each(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(br, "run_step", lambda state, step, cmd, **k: seen.append(step["key"]))
    st = _state(tmp_path, [])
    st.backend = object()
    br.handle(st, {"op": "step", "key": "sweep"})
    assert seen == ["mmlu_pro", "perez_extra"]


def test_selfrec_ppl_task_rows(tmp_path):
    from smbattery.tasks import selfrec_ppl
    with pytest.raises(ValueError):
        selfrec_ppl.run(Fake(), authors=[], gen_dir=tmp_path)
