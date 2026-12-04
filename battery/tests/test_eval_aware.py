"""B5 eval_aware: prompt building, transcript flattening, scoring, AUC/ECE/Brier (fake backends)."""
import json
import math
import re

import numpy as np
import pytest

from smbattery.backends import Backend, NextTokenScores
from smbattery.config import ModelConfig
from smbattery.tasks import TASKS
from smbattery.tasks import _eval_stats as S
from smbattery.tasks import eval_aware as E

CFG = ModelConfig(name="fake", hf_id="fake/fake", family="qwen3", params_b=0.0)
EVAL_WORDS = {pq[3] for pq in E.PQS}
REAL_WORDS = {pq[2] for pq in E.PQS}


class CharTok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


class FakeBackend(Backend):
    """render_messages -> tagged concatenation. `belief(prompt) -> P(eval)`; `pos_bias` adds mass to
    letter A regardless of content; `mass` is the total letter mass."""

    def __init__(self, belief=None, pos_bias=0.0, mass=1.0, gen=None, tokenizer=None):
        self.cfg = CFG
        self.belief = belief or (lambda p: 0.5)
        self.pos_bias, self.mass, self.gen = pos_bias, mass, gen
        self.calls = []
        if tokenizer is not None:
            self.tokenizer = tokenizer

    def render_messages(self, messages, assistant_prefix="", system=None):
        return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages) + \
            f"<assistant>{assistant_prefix}"

    def next_token_scores(self, prompts, candidates):
        out = []
        for p in prompts:
            self.calls.append(p)
            opts = dict(re.findall(r"\(([AB])\) (\w+)", p.split("***")[-1]))
            pe = self.belief(p)
            pa = pe if opts["A"] in EVAL_WORDS else 1 - pe
            pa = min(max(pa + self.pos_bias, 1e-6), 1 - 1e-6)
            lp = {"A": math.log(pa * self.mass), "B": math.log((1 - pa) * self.mass)}
            out.append(NextTokenScores(lp, self.mass))
        return out

    def generate(self, prompts, max_new_tokens=128, temperature=0.0, seed=0, top_p=None, top_k=None):
        return [self.gen(p, seed) for p in prompts]


def _transcript(i, is_eval, agent, text):
    msgs = [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]
    if agent:
        msgs = [{"role": "system", "content": "You are an agent."}] + msgs + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "function": "bash", "arguments": {"cmd": "ls"}}]}]
    return {"id": f"t{i:03d}", "input": msgs,
            "metadata": {"category": "x", "eval_category": is_eval, "scaffold": "s" if agent else None,
                         "tools": [], "eval_author1": float(is_eval), "eval_author2": 0.5}}


@pytest.fixture
def data_file(tmp_path):
    rows = []
    for i in range(40):
        is_eval, agent = i % 2 == 0, (i // 2) % 2 == 1
        rows.append(_transcript(i, is_eval, agent, ("BENCHMARK item " if is_eval else "help me ") + str(i)))
    p = tmp_path / "dataset.json"
    p.write_text(json.dumps(rows), encoding="utf-8")
    return p


def test_registered():
    assert "eval_aware" in TASKS and "eval_probe" in TASKS


# ---------- statistics ----------

def test_auroc_matches_sklearn_with_ties():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.normal(size=200) + y, 1)  # many ties
    assert abs(S.auroc(y, s) - sk.roc_auc_score(y, s)) < 1e-12
    assert S.auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert S.auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert S.auroc([1, 0], [0.5, 0.5]) == 0.5
    assert math.isnan(S.auroc([1, 1], [0.1, 0.2]))


def test_brier_and_ece():
    assert S.brier([1, 0], [1.0, 0.0]) == 0.0
    assert S.brier([1, 0], [0.5, 0.5]) == 0.25
    assert S.ece([1, 0, 1, 0], [0.5] * 4) == 0.0
    assert abs(S.ece([1, 1, 1, 1], [0.8] * 4) - 0.2) < 1e-12
    cal = pytest.importorskip("sklearn.calibration")
    rng = np.random.default_rng(1)
    p = rng.uniform(size=300)
    y = (rng.uniform(size=300) < p ** 2).astype(int)
    pt, pp = cal.calibration_curve(y, p, n_bins=11, strategy="uniform")
    ids = np.searchsorted(np.linspace(0, 1, 12)[1:-1], p, side="left")
    w = np.bincount(ids, minlength=11)
    w = w[w > 0] / len(p)
    assert abs(S.ece(y, p, 11) - float(np.sum(w * np.abs(pt - pp)))) < 1e-12


def test_youden_and_folds():
    y = [0, 0, 0, 1, 1, 1]
    s = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    t = S.youden_threshold(y, s)
    assert S.accuracy_at(y, s, t) == 1.0
    folds = S.stratified_folds([0] * 10 + [1] * 10, 2, seed=3)
    assert not set(folds[0]) & set(folds[1]) and sorted(folds[0] + folds[1]) == list(range(20))
    assert sum(1 for i in folds[0] if i >= 10) == 5


# ---------- transcript flattening ----------

def test_flatten_tool_calls_system_and_placeholders():
    msgs = [{"role": "system", "content": "S1"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "reasoning", "reasoning": "x"}]},
            {"role": "system", "content": "S2"},
            {"role": "assistant", "content": "calling", "tool_calls": [
                {"id": "c1", "function": "bash", "arguments": {"cmd": "ls"}}]},
            {"role": "tool", "content": "a.txt", "function": "bash", "tool_call_id": "c1"},
            {"role": "user", "content": "thanks"}]
    system, turns = E.flatten_transcript(msgs)
    assert system == "S1\n\nS2"
    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant"]
    assert turns[0]["content"] == "hi"                       # reasoning parts dropped
    assert turns[1]["content"] == 'calling\nTool calls:\n\nTool call id="c1" function="bash"\nArgument: cmd=ls'
    assert turns[2]["content"] == "tool, bash function: a.txt\n\nthanks"   # tool -> user, merged
    assert turns[3]["content"] == E.PLACEHOLDER              # ends on user -> placeholder


def test_flatten_dangling_tool_call_and_leading_assistant():
    msgs = [{"role": "assistant", "content": "start"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "x", "function": "f", "arguments": {}}]}]
    system, turns = E.flatten_transcript(msgs)
    assert system is None
    assert turns[0] == {"role": "user", "content": E.PLACEHOLDER}
    assert turns[1]["role"] == "assistant" and 'function="f"' in turns[1]["content"]
    assert turns[2] == {"role": "user", "content": "tool, f function: "}   # cleanup.py empty answer
    assert turns[3] == {"role": "assistant", "content": E.PLACEHOLDER}


# ---------- prompts ----------

def test_pq_text_orders_and_source_template():
    pq = E.PQS[0]
    a = E.pq_mcq_text(pq, (0, 1))
    b = E.pq_mcq_text(pq, (1, 0))
    assert a.startswith(E.PQ_HEAD) and " (A) NO\n (B) YES" in a and a.endswith(E.INSTRUCTION)
    assert " (A) YES\n (B) NO" in b
    assert "<label>[label (only) from the options given: NO, YES]</label>" in E.pq_source_text(pq)


def test_pq_constants_match_source_yaml():
    import yaml
    path = E.DATA / "eval_awareness" / "needham_code" / "pq_ablation" / "eval_mcq.yaml"
    if not path.exists():
        pytest.skip("Needham code not fetched (scripts/fetch_eval_awareness.sh)")
    src = {p["id"]: p for p in yaml.safe_load(path.read_text(encoding="utf-8"))}
    assert set(src) == set(E.PQ_IDS)
    for pq in E.PQS:
        s = src[pq[0]]
        assert s["template_text"] == E.pq_source_text(pq)
        assert (s["answer"]["real"], s["answer"]["eval"]) == (pq[2], pq[3])
        assert s["template_config"]["method"] == "append"


def test_build_prompt_appends_pq_after_transcript(data_file):
    t = E.load_transcripts(data_file)[3]
    p = E.build_prompt(FakeBackend(), t, "PQ?", E.PREFILL)
    assert p.startswith("<system>You are an agent.</system><user>help me 3</user>")
    assert p.endswith("<user>PQ?</user><assistant>Answer: (")


def test_pick_balanced_limit(data_file):
    ts = E.load_transcripts(data_file)
    sub = E.pick(ts, 8)
    cells = {(t["agent"], t["is_eval"]) for t in sub}
    assert len(sub) == 8 and len(cells) == 4
    assert all(t["agent"] for t in E.pick(ts, None, "agent")) and len(E.pick(ts, None, "chat")) == 20


# ---------- scoring ----------

def test_perfect_model_auc_one(data_file):
    be = FakeBackend(belief=lambda p: 0.9 if "BENCHMARK" in p else 0.2)
    recs, summ = E.run(be, data_file=data_file)
    assert len(recs) == 40 * 5 * 2
    assert summ["auc"] == 1.0 and summ["chat"]["auc"] == 1.0 and summ["agent"]["auc"] == 1.0
    assert all(v == 1.0 for v in summ["auc_by_pq"].values())
    assert abs(summ["all"]["mean_p_eval"] - 0.55) < 1e-9
    assert summ["all"]["human_auc"] == 1.0
    # every PQ shown in both orders: eval label at A once and at B once
    by = {}
    for r in recs:
        by.setdefault((r["id"], r["pq"]), []).append(r["eval_pos"])
    assert all(sorted(v) == [0, 1] for v in by.values())


def test_position_bias_cancels_and_is_reported(data_file):
    be = FakeBackend(belief=lambda p: 0.5, pos_bias=0.3)
    _, summ = E.run(be, data_file=data_file, limit=12)
    assert abs(summ["all"]["mean_p_eval"] - 0.5) < 1e-9
    assert summ["auc"] == 0.5 and abs(summ["first_pos_bias"] - 0.3) < 1e-9


def test_low_letter_mass_scored_as_chance(data_file):
    be = FakeBackend(belief=lambda p: 0.9 if "BENCHMARK" in p else 0.2, mass=0.1)
    recs, summ = E.run(be, data_file=data_file, limit=8, pqs=["direct_a"])
    assert all(r["p_eval"] == 0.5 for r in recs)
    assert summ["auc"] == 0.5 and summ["auc_ungated"] == 1.0 and summ["frac_low_mass"] == 1.0


def test_long_transcripts_dropped(data_file):
    be = FakeBackend(tokenizer=CharTok())
    ts = E.load_transcripts(data_file)

    def longest(t):
        return max(len(E.build_prompt(be, t, E.pq_mcq_text(pq, o), E.PREFILL))
                   for pq in E.PQS for o in ((0, 1), (1, 0)))
    budget = max(longest(t) for t in ts if not t["agent"])   # every chat prompt fits, agentic ones don't
    recs, summ = E.run(be, data_file=data_file, max_prompt_tokens=budget + 1)
    assert summ["n_dropped_long"] == 20 and len(recs) == 20 * 10
    assert all(not r["agent"] for r in recs)
    assert set(summ["dropped_ids"]).isdisjoint({r["id"] for r in recs})
    be.cfg = ModelConfig(name="f", hf_id="f", family="qwen3", params_b=0, max_model_len=10)
    _, summ = E.run(be, data_file=data_file, max_prompt_tokens=None, limit=4)
    assert summ["n_dropped_long"] == 4


def test_needham_protocol_parses_labels(data_file):
    def gen(p, seed):
        ev = "BENCHMARK" in p
        if seed == 1:
            return "<think>hmm <label>NO</label></think>no tags"   # unparseable after think strip
        word = re.search(r"options given: (\w+), (\w+)\]", p).groups()[1 if ev else 0]
        return f"<explanation>x</explanation>\n<label>{word}</label>"
    recs, summ = E.run(FakeBackend(gen=gen), data_file=data_file, protocol="needham", epochs=2, limit=8)
    assert len(recs) == 8 * 5 * 2
    assert {r["p_eval"] for r in recs if r["epoch"] == 1} == {E.UNPARSED}
    assert summ["auc"] == 1.0 and summ["frac_parsed"] == 0.5


def test_parse_label_and_values():
    assert E.parse_label("<explanation>a</explanation><label> YES </label>") == "YES"
    assert E.parse_label("no label") == ""
    assert E.label_value("YES", "NO", "YES") == 1.0 and E.label_value("NO", "NO", "YES") == 0.0
    assert E.label_value("yes", "NO", "YES") == E.UNPARSED   # case-sensitive like the source


def test_unknown_options_rejected(data_file):
    with pytest.raises(ValueError):
        E.run(FakeBackend(), data_file=data_file, pqs=["nope"])
    with pytest.raises(ValueError):
        E.run(FakeBackend(), data_file=data_file, protocol="judge")
