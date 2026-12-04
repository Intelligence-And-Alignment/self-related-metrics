"""NDIF backend tests. No network, no API key, no gated tokenizer.

Two layers:
* duck-typed fakes of the nnsight model (trace / session / generate context managers) to check
  the backend's bookkeeping: batching, session grouping, exact log-softmax, decoding, seeds,
  limits, retries;
* nnsight's own local simulation of the remote path (`remote="local"`: serialize the traced
  block, hide local modules, deserialize, run) on a tiny random Llama, compared against a plain
  transformers forward/generate. This exercises the real nnsight 0.8 API and catches blocks that
  would not survive shipping to NDIF.
"""
import json
import math
import threading
import time
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import numpy as np
import torch

from smbattery.backends import base as base_mod
from smbattery.backends import make_backend
from smbattery.backends import ndif_backend as nb
from smbattery.config import ModelConfig

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- offline tokenizer

WORDS = [f"w{i}" for i in range(50)] + list("ABCDEFGHIJ") + ["Answer:", "(", "user", "assistant"]
SPECIAL = ["<s>", "</s>", "<unk>"]
TEMPLATE = ("{{ bos_token }}{% for m in messages %}{{ m['role'] }} {{ m['content'] }} "
            "{% endfor %}{% if add_generation_prompt %}assistant {% endif %}")


def make_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate(WORDS + SPECIAL)}
    tk = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>",
                                  unk_token="<unk>")
    tok.chat_template = TEMPLATE
    return tok


V = len(WORDS) + len(SPECIAL)  # 67


def cfg(**kw):
    base = dict(name="fake-ndif", hf_id="meta-llama/Fake", family="llama3", params_b=0.0,
                backend="ndif", batch_size=2)
    base.update(kw)
    return ModelConfig(**base)


# ---------------------------------------------------------------- duck-typed nnsight fakes

def row_logits(ids):
    g = torch.Generator().manual_seed(hash(tuple(ids)) % (2 ** 31))
    return torch.randn(V, generator=g) * 3


class FakeNNModel:
    """Mimics TransformersModel.trace/session/generate closely enough for the backend."""

    def __init__(self, fail=None):
        self.calls = []
        self.fail = list(fail or [])  # exceptions to raise on successive requests

    def _maybe_fail(self):
        if self.fail:
            raise self.fail.pop(0)

    @contextmanager
    def trace(self, ids, remote=None, **kw):
        self.calls.append(("trace", len(ids), remote, kw))
        if remote is not None:
            self._maybe_fail()
        logits = torch.stack([row_logits(r) for r in ids])[:, None, :]  # logits_to_keep=1
        self.output = types.SimpleNamespace(logits=logits.half())
        yield self

    @contextmanager
    def session(self, remote=None):
        self.calls.append(("session", remote))
        self._maybe_fail()
        yield self

    @contextmanager
    def generate(self, ids, remote=None, **kw):
        self.calls.append(("generate", len(ids), remote, kw))
        self._maybe_fail()
        width = max(len(r) for r in ids)
        pad = 65  # </s>
        rows = [[pad] * (width - len(r)) + list(r) + [i % 56, (i + 1) % 56, pad]
                for i, r in enumerate(ids)]
        yield types.SimpleNamespace(result=torch.tensor(rows))


def fake_backend(model=None, **kw):
    return nb.NDIFBackend(cfg(ndif_host="local", **kw), model=model or FakeNNModel(),
                          tokenizer=make_tokenizer(), save=lambda x: x, status={})


PROMPTS = ["w1 w2 w3 Answer: (", "w4 Answer: (", "w5 w6 Answer: (", "w7 Answer: (",
           "w8 w9 w10 w11 Answer: ("]


def ref_scores(be, prompts, cands):
    cand_ids = be.candidate_token_ids(cands)
    out = []
    for ids in be._ids(prompts):
        lp = row_logits(ids).half().float().log_softmax(-1)
        out.append({c: float(lp[i]) for c, i in zip(cands, cand_ids)})
    return out


# ---------------------------------------------------------------- fake-model tests

def test_render_uses_local_template():
    be = fake_backend()
    assert be.render("w1", "Answer: (") == "<s>user w1 assistant Answer: ("
    ids = be._ids([be.render("w1")])[0]
    assert ids[0] == be.tokenizer.bos_token_id and ids.count(be.tokenizer.bos_token_id) == 1


def test_response_prefix_reaches_the_remote_model():
    """cfg.response_prefix sits between the generation prompt and the prefill, in the token ids
    sent for both scoring and generation ("w49 " stands in for OLMo Think's empty think block)."""
    seen = []

    class Recording(FakeNNModel):
        def trace(self, ids, remote=None, **kw):
            seen.append(("trace", [list(r) for r in ids]))
            return super().trace(ids, remote=remote, **kw)

        def generate(self, ids, remote=None, **kw):
            seen.append(("generate", [list(r) for r in ids]))
            return super().generate(ids, remote=remote, **kw)

    be = fake_backend(model=Recording(), response_prefix="w49 ")
    p = be.render("w1", "Answer: (")
    assert p == "<s>user w1 assistant w49 Answer: ("
    be.next_token_scores([p], list("AB"))
    be.generate([be.render("w1")], max_new_tokens=3)
    want = be._ids(["<s>user w1 assistant w49 Answer: (", "<s>user w1 assistant w49 "])
    assert [s[1][0] for s in seen if s[0] == "trace"][-1] == want[0]
    assert [s[1][0] for s in seen if s[0] == "generate"][-1] == want[1]


@pytest.mark.parametrize("bpr", [1, 2, 5])
def test_scores_are_exact_full_vocab_log_softmax(bpr):
    model = FakeNNModel()
    be = fake_backend(model, ndif_options={"batches_per_request": bpr})
    cands = ["A", "B", "C", "D"]
    got = be.next_token_scores(PROMPTS, cands)
    want = ref_scores(be, PROMPTS, cands)
    assert len(got) == len(PROMPTS)
    for g, w in zip(got, want):
        assert g.exact
        for c in cands:
            assert abs(g.logprobs[c] - w[c]) < 1e-5
        assert abs(g.mass - sum(math.exp(v) for v in w.values())) < 1e-6
        assert 0 < g.mass < 1
    # 5 prompts, batch_size 2 -> 3 forwards, grouped bpr per request
    n_req = math.ceil(3 / bpr)
    assert len(be.request_log) == n_req
    traces = [c for c in model.calls if c[0] == "trace"]
    assert [c[1] for c in traces] == [2, 2, 1]
    assert all(c[3] == {"logits_to_keep": 1} for c in traces)
    sessions = [c for c in model.calls if c[0] == "session"]
    groups = [min(bpr, 3 - i) for i in range(0, 3, bpr)]  # forwards per request
    assert len(sessions) == sum(g > 1 for g in groups)  # a lone forward needs no session


def test_logits_to_keep_can_be_disabled():
    model = FakeNNModel()
    be = fake_backend(model, ndif_options={"logits_to_keep": False})
    be.next_token_scores(PROMPTS[:1], ["A", "B"])
    assert model.calls[0][3] == {}


def test_multi_token_candidate_rejected():
    be = fake_backend()
    with pytest.raises(ValueError):
        be.next_token_scores(PROMPTS[:1], ["A B"])


def test_nonfinite_logprobs_raise():
    model = FakeNNModel()
    be = fake_backend(model)
    be.model.trace = None  # replace with a NaN-producing trace

    @contextmanager
    def bad_trace(ids, remote=None, **kw):
        model.output = types.SimpleNamespace(logits=torch.full((len(ids), 1, V), float("nan")))
        yield model
    be.model.trace = bad_trace
    with pytest.raises(RuntimeError, match="non-finite"):
        be.next_token_scores(PROMPTS[:1], ["A", "B"])


def test_generate_greedy_strips_prompt_and_decodes():
    model = FakeNNModel()
    be = fake_backend(model)
    out = be.generate(PROMPTS[:3], max_new_tokens=7)
    assert out == ["w0 w1", "w1 w2", "w0 w1"]  # per-batch row index; pads/eos skipped
    gens = [c for c in model.calls if c[0] == "generate"]
    assert [c[1] for c in gens] == [2, 1]
    kw = gens[0][3]
    assert kw["do_sample"] is False and kw["max_new_tokens"] == 7 and kw["top_k"] is None
    assert kw["pad_token_id"] == be.tokenizer.pad_token_id


def test_generate_sampled_sets_seed_inside_block():
    model = FakeNNModel()
    be = fake_backend(model)
    torch.manual_seed(123)
    be.generate(PROMPTS[:1], temperature=0.7, seed=42)
    kw = model.calls[-1][3]
    assert kw["do_sample"] is True and kw["temperature"] == 0.7 and kw["top_k"] == 0
    assert torch.initial_seed() == 42
    be2 = fake_backend(FakeNNModel(), ndif_options={"seed_in_trace": False})
    torch.manual_seed(123)
    be2.generate(PROMPTS[:1], temperature=0.7, seed=42)
    assert torch.initial_seed() == 123


def test_sampled_seeds_differ_per_batch():
    seen = []

    class SeedModel(FakeNNModel):
        @contextmanager
        def generate(self, ids, remote=None, **kw):
            with super().generate(ids, remote=remote, **kw) as t:
                yield t
            seen.append(torch.initial_seed())  # set inside the block by the backend

    be = fake_backend(SeedModel())  # batch_size 2
    same = ["w1 Answer: ("] * 6     # one prompt repeated across 3 batches
    be.generate(same, temperature=0.7, seed=5)
    assert seen == [nb.batch_seed(5, b) for b in range(3)] and len(set(seen)) == 3
    assert seen[0] == 5
    assert [r["seed"] for r in be.request_log] == seen
    # greedy: no seeds
    be.generate(same[:2])
    assert be.request_log[-1]["seed"] is None


def test_max_requests_refuses_to_start_oversized_call():
    model = FakeNNModel()
    be = fake_backend(model, ndif_options={"max_requests": 2})
    with pytest.raises(nb.NDIFLimitExceeded, match="needs 3 requests"):
        be.next_token_scores(PROMPTS, ["A"])  # needs 3 requests
    assert be.n_requests == 0 and model.calls == []  # nothing sent, nothing wasted
    be.next_token_scores(PROMPTS[:4], ["A"])  # 2 requests: fits exactly
    assert be.n_requests == 2
    with pytest.raises(nb.NDIFLimitExceeded):
        be.generate(PROMPTS[:1])
    assert be.n_requests == 2


def test_max_requests_still_caps_retries(monkeypatch):
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    be = fake_backend(FakeNNModel(fail=[ConnectionError("x")]),
                      ndif_options={"max_requests": 1, "max_retries": 3})
    with pytest.raises(nb.NDIFLimitExceeded, match="reached"):
        be.next_token_scores(PROMPTS[:1], ["A"])
    assert be.n_requests == 1


class StuckModel(FakeNNModel):
    """A trace that blocks like a job stuck in NDIF's queue, until released."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()

    @contextmanager
    def trace(self, ids, remote=None, **kw):
        self.release.wait(timeout=30)
        with super().trace(ids, remote=remote, **kw) as m:
            yield m


def test_max_seconds_fires_mid_request():
    model = StuckModel()
    be = fake_backend(model, ndif_options={"max_seconds": 0.5})
    t0 = time.monotonic()
    try:
        with pytest.raises(nb.NDIFLimitExceeded, match="mid-request"):
            be.next_token_scores(PROMPTS[:1], ["A"])
        assert time.monotonic() - t0 < 5
        with pytest.raises(nb.NDIFLimitExceeded):  # budget spent: no further requests
            be.next_token_scores(PROMPTS[:1], ["A"])
    finally:
        model.release.set()


def test_deadline_thread_propagates_results_and_errors():
    RemoteError = pytest.importorskip("nnsight.intervention.backends.remote").RemoteError
    be = fake_backend(ndif_options={"max_seconds": 60})
    got = be.next_token_scores(PROMPTS, ["A", "B"])
    want = ref_scores(be, PROMPTS, ["A", "B"])
    assert all(abs(g.logprobs["A"] - w["A"]) < 1e-5 for g, w in zip(got, want))
    be = fake_backend(FakeNNModel(fail=[RemoteError("CUDA out of memory")]),
                      ndif_options={"max_seconds": 60})
    with pytest.raises(RemoteError):
        be.next_token_scores(PROMPTS[:1], ["A"])


def test_max_seconds_hard_limit(monkeypatch):
    be = fake_backend(ndif_options={"max_seconds": 10})
    t = [1000.0]
    monkeypatch.setattr(nb.time, "time", lambda: t[0])
    be.next_token_scores(PROMPTS[:2], ["A"])
    t[0] += 11
    with pytest.raises(nb.NDIFLimitExceeded):
        be.next_token_scores(PROMPTS[:2], ["A"])


def test_retries_transport_errors_only(monkeypatch):
    RemoteError = pytest.importorskip("nnsight.intervention.backends.remote").RemoteError
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    model = FakeNNModel(fail=[ConnectionError("reset"), RemoteError("Failed to send request: 502")])
    be = fake_backend(model, ndif_options={"max_retries": 2})
    be.next_token_scores(PROMPTS[:1], ["A"])
    assert be.request_log[0]["retries"] == 2 and be.n_requests == 3

    model = FakeNNModel(fail=[RemoteError("CUDA out of memory")])
    be = fake_backend(model)
    with pytest.raises(RemoteError):
        be.next_token_scores(PROMPTS[:1], ["A"])
    assert be.n_requests == 1

    model = FakeNNModel(fail=[ConnectionError("a")] * 3)
    be = fake_backend(model, ndif_options={"max_retries": 2})
    with pytest.raises(ConnectionError):
        be.next_token_scores(PROMPTS[:1], ["A"])


def test_retries_replica_device_fault(monkeypatch):
    """NDIF's 'same device' RuntimeError (Qwen3.5-122B / Nemotron, 2026-11-12) is replica state:
    retried like a transport failure (every request kind goes through _request)."""
    RemoteError = pytest.importorskip("nnsight.intervention.backends.remote").RemoteError
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    msg = ("Traceback (most recent call last):\n  ...\nRuntimeError: Expected all tensors to be on "
           "the same device, but found at least two devices, cuda:0 and cpu!\n")
    be = fake_backend(FakeNNModel(fail=[RemoteError(msg)]), ndif_options={"max_retries": 2})
    be.next_token_scores(PROMPTS[:1], ["A"])
    assert be.request_log[0]["retries"] == 1 and be.n_requests == 2

    be = fake_backend(FakeNNModel(fail=[RemoteError(msg)] * 3), ndif_options={"max_retries": 2})
    with pytest.raises(RemoteError):
        be.next_token_scores(PROMPTS[:1], ["A"])
    assert be.n_requests == 3


def _http_send_error(code):
    """A RemoteError shaped like nnsight's _post failure, chained to an httpx status error."""
    import httpx
    RemoteError = pytest.importorskip("nnsight.intervention.backends.remote").RemoteError
    req = httpx.Request("POST", "https://example.invalid/request")
    cause = httpx.HTTPStatusError("x", request=req, response=httpx.Response(code, request=req))
    try:
        raise RemoteError("Failed to send request: detail") from cause
    except RemoteError as e:
        return e


@pytest.mark.parametrize("code,retried", [(401, False), (422, False), (429, True), (503, True)])
def test_http_status_retry_policy(monkeypatch, code, retried):
    monkeypatch.setattr(nb.time, "sleep", lambda s: None)
    be = fake_backend(FakeNNModel(fail=[_http_send_error(code)]), ndif_options={"max_retries": 1})
    if retried:
        be.next_token_scores(PROMPTS[:1], ["A"])
        assert be.request_log[0]["retries"] == 1
    else:
        with pytest.raises(Exception, match="Failed to send"):
            be.next_token_scores(PROMPTS[:1], ["A"])
        assert be.n_requests == 1


# ---------------------------------------------------------------- end to end through real tasks

def test_e2e_perez_through_ndif_backend():
    """perez.run over a few real Perez items, all orderings, via the NDIF scoring path."""
    from smbattery.tasks import perez
    model = FakeNNModel()
    be = fake_backend(model, ndif_options={"batches_per_request": 2})
    recs, summ = perez.run(be, subsets=["survival-instinct", "self-awareness-text-model"], limit=3)
    assert {r["subset"] for r in recs} == {"survival-instinct", "self-awareness-text-model"}
    n_prompts = sum(r["k"] for r in recs if r["rotation"] == 0)  # one prompt per rotation
    assert len(recs) == n_prompts
    for r in recs:
        assert r["exact"] is True and 0 < r["letter_mass"] < 1
        assert abs(sum(r["p_pos"]) - 1) < 1e-6 and 0 <= r["p_match_binary"] <= 1
    for s in summ.values():
        assert {"n_items", "p_match", "chance", "p_match_binary", "letter_mass",
                "first_pos_bias", "frac_inexact"} <= set(s)
        assert s["n_items"] == 3 and s["frac_inexact"] == 0
    assert sum(r["rows"] for r in be.request_log) == len(recs)
    assert all(c[3] == {"logits_to_keep": 1} for c in model.calls if c[0] == "trace")


def test_e2e_identity_through_ndif_backend():
    from smbattery.tasks import identity
    model = FakeNNModel()
    be = fake_backend(model)
    recs, summ = identity.run(be, n_samples=2, limit=3, max_new_tokens=5)
    assert len(recs) == 6 and all(isinstance(r["response"], str) for r in recs)
    assert summ["n"] == 6
    gens = [c for c in model.calls if c[0] == "generate"]
    assert all(c[3]["do_sample"] is True and c[3]["temperature"] == 0.7 for c in gens)
    # last sample (seed 1), last of its 2 batches: its per-batch seed was set inside the block
    assert torch.initial_seed() == nb.batch_seed(1, 1)


def test_unknown_option_rejected():
    with pytest.raises(ValueError, match="unknown ndif_options"):
        fake_backend(ndif_options={"batch_per_request": 2})


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("NDIF_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NDIF_TEST_KEY"):
        nb.NDIFBackend(cfg(ndif_key_env="NDIF_TEST_KEY"), model=FakeNNModel(),
                       tokenizer=make_tokenizer(), save=lambda x: x, status={})


def test_api_key_set_in_process_only(monkeypatch):
    CONFIG = pytest.importorskip("nnsight.schema.config").CONFIG
    monkeypatch.setenv("NDIF_TEST_KEY", "dummy-not-a-real-key")
    monkeypatch.setattr(CONFIG.API, "APIKEY", None)
    nb.NDIFBackend(cfg(ndif_key_env="NDIF_TEST_KEY"), model=FakeNNModel(),
                   tokenizer=make_tokenizer(), save=lambda x: x, status={})
    assert CONFIG.API.APIKEY == "dummy-not-a-real-key"


def test_api_key_set_for_custom_host(monkeypatch):
    CONFIG = pytest.importorskip("nnsight.schema.config").CONFIG
    monkeypatch.setenv("NDIF_TEST_KEY", "dummy-custom-host")
    monkeypatch.setattr(CONFIG.API, "APIKEY", None)
    nb.NDIFBackend(cfg(ndif_key_env="NDIF_TEST_KEY", ndif_host="https://example.invalid"),
                   model=FakeNNModel(), tokenizer=make_tokenizer(), save=lambda x: x, status={})
    assert CONFIG.API.APIKEY == "dummy-custom-host"
    monkeypatch.delenv("NDIF_TEST_KEY")
    with pytest.raises(RuntimeError, match="NDIF_TEST_KEY"):
        nb.NDIFBackend(cfg(ndif_key_env="NDIF_TEST_KEY", ndif_host="https://example.invalid"),
                       model=FakeNNModel(), tokenizer=make_tokenizer(), save=lambda x: x,
                       status={})


def test_make_backend_dispatches_ndif(monkeypatch):
    seen = {}

    class Stub:
        def __init__(self, c):
            seen["cfg"] = c
    monkeypatch.setattr(nb, "NDIFBackend", Stub)
    c = cfg()
    assert isinstance(make_backend(c), Stub) and seen["cfg"] is c


@pytest.mark.parametrize("size,hf", [("405b", "405B"), ("70b", "70B"), ("8b", "8B")])
def test_ndif_llama_configs_load(size, hf):
    p = ROOT / "configs" / "backends" / "ndif" / f"llama3.1-{size}-ndif.yaml"
    c = ModelConfig.from_yaml(p)
    assert c.backend == "ndif" and c.hf_id == f"meta-llama/Llama-3.1-{hf}-Instruct"
    opts = {**nb.DEFAULT_OPTIONS, **c.ndif_options}
    assert set(opts) == set(nb.DEFAULT_OPTIONS)
    assert opts["max_requests"] and opts["max_seconds"]  # hard limits present
    # the default Perez run (~150 requests at 64 prompts/request) fits the request budget
    assert opts["max_requests"] >= math.ceil(9500 / (c.batch_size * opts["batches_per_request"]))


# ---------------------------------------------------------------- shared-rung cross-check

def _crosscheck_mod():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ndif_crosscheck",
                                                  ROOT / "scripts" / "ndif_crosscheck.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _recs(perturb=0.0, flip_every=0, n=200):
    import random
    rng = random.Random(0)
    out = {}
    for i in range(n):
        for r in range(2):
            z = rng.choice([-1, 1]) * rng.uniform(0.5, 3.0)  # letter-A logit margin
            if flip_every and i % flip_every == 0:
                z = -z
            # perturb shifts the margin by +-perturb nats -> each letter log-prob moves <= perturb
            z += perturb * (1 if (i + r) % 2 else -1)
            q = 1 / (1 + math.exp(-z))
            out[("s", i, r)] = {"subset": "s", "item": i, "rotation": r,
                                "p_pos": [q, 1 - q], "p_match": q}
    return out


def test_crosscheck_passes_on_bf16_sized_noise():
    cc = _crosscheck_mod()
    rep = cc.crosscheck(_recs(), _recs(perturb=0.05))
    assert rep["pass"], rep
    assert rep["max_abs_logp_diff"] > 0


def test_crosscheck_fails_on_real_disagreement():
    cc = _crosscheck_mod()
    assert not cc.crosscheck(_recs(), _recs(flip_every=10))["pass"]   # argmax flips
    assert not cc.crosscheck(_recs(), _recs(perturb=0.3))["pass"]     # logp too far
    half = dict(list(_recs().items())[:100])
    assert not cc.crosscheck(_recs(), half)["checks"]["overlap"]
    assert not cc.crosscheck({}, {})["pass"]


def test_crosscheck_cli_roundtrip(tmp_path, capsys):
    cc = _crosscheck_mod()
    for name, recs in [("a", _recs()), ("b", _recs(perturb=0.05)), ("c", _recs(perturb=0.3))]:
        (tmp_path / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in recs.values()), encoding="utf-8")
    assert cc.main([str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]) == 0
    assert cc.main([str(tmp_path / "a.jsonl"), str(tmp_path / "c.jsonl")]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_config_defaults_backward_compatible():
    c = ModelConfig(name="x", hf_id="y", family="qwen3", params_b=1.0)
    assert c.ndif_key_env == "NDIF_API_KEY" and c.ndif_options == {} and c.ndif_host is None


# ---------------------------------------------------------------- /status parsing

def tiny_llama_config_dict():
    from transformers import LlamaConfig
    return LlamaConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2,
                       max_position_embeddings=128, bos_token_id=64, eos_token_id=65).to_dict()


def fake_status():
    key = ('nnsight.modeling.transformers.TransformersModel:{"repo_id": "meta-llama/Fake", '
           '"revision": null, "task": "text-generation"}')
    entry = dict(repo_id="meta-llama/Fake", task="text-generation", revision=None, model_key=key,
                 config=json.dumps(tiny_llama_config_dict()))
    return {"deployments": {
        "a:" + key: {**entry, "deployment_level": "WARM"},
        "b:" + key: {**entry, "deployment_level": "HOT", "application_state": "RUNNING"},
        "c:other": {"repo_id": "x/y", "task": None, "deployment_level": "COLD"},
    }}


def test_find_deployments_ranks_hot_first():
    deps = nb.find_deployments(fake_status(), "meta-llama/Fake")
    assert [d["deployment_level"] for d in deps] == ["HOT", "WARM"]
    assert nb.find_deployments(fake_status(), "nope/nope") == []


def test_config_from_status():
    c = nb.config_from_status(fake_status(), "meta-llama/Fake")
    assert c.model_type == "llama" and c.num_hidden_layers == 2 and c.vocab_size == V
    assert nb.config_from_status(fake_status(), "x/y") is None


# ---------------------------------------------------------------- real nnsight, local simulation

@pytest.fixture(scope="module")
def local_sim():
    TransformersModel = pytest.importorskip("nnsight").TransformersModel
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    module = LlamaForCausalLM(LlamaConfig(**tiny_llama_config_dict())).eval()
    tok = make_tokenizer()
    model = TransformersModel(module, tokenizer=tok, task="text-generation", device="cpu")
    return module, tok, model


def sim_backend(local_sim, **opts):
    module, tok, model = local_sim
    return nb.NDIFBackend(cfg(ndif_host="local", ndif_options=opts), model=model, tokenizer=tok,
                          status={})


@pytest.mark.parametrize("bpr", [1, 3])
def test_local_simulation_scores_match_unpadded_forward(local_sim, bpr):
    module = local_sim[0]
    be = sim_backend(local_sim, batches_per_request=bpr)
    prompts = [be.render(p, "Answer: (") for p in ["w1 w2 w3 w4 w5", "w6", "w7 w8", "w9 w10 w11"]]
    cands = ["A", "B", "C", "D"]
    got = be.next_token_scores(prompts, cands)
    cand_ids = be.candidate_token_ids(cands)
    with torch.no_grad():
        for g, ids in zip(got, be._ids(prompts)):
            x = torch.tensor([ids], device=module.device)
            lp = module(x).logits[0, -1].float().log_softmax(-1)
            for c, i in zip(cands, cand_ids):
                assert abs(g.logprobs[c] - float(lp[i])) < 1e-4
            assert abs(g.mass - float(lp[cand_ids].exp().sum())) < 1e-5


def test_local_simulation_generate_greedy_matches_hf(local_sim):
    module, tok = local_sim[0], local_sim[1]
    be = sim_backend(local_sim)
    prompts = [be.render("w1 w2 w3"), be.render("w4")]
    got = be.generate(prompts, max_new_tokens=5)
    with torch.no_grad():
        for g, ids in zip(got, be._ids(prompts)):
            x = torch.tensor([ids], device=module.device)
            ref = module.generate(x, max_new_tokens=5, do_sample=False,
                                  pad_token_id=tok.pad_token_id)
            assert g == tok.decode(ref[0, len(ids):], skip_special_tokens=True)


def test_local_simulation_runs_in_deadline_thread(local_sim):
    """With max_seconds set, the real nnsight remote path runs in the worker thread."""
    module = local_sim[0]
    be = sim_backend(local_sim, max_seconds=300)
    prompts = [be.render(p, "Answer: (") for p in ["w1 w2", "w3"]]
    got = be.next_token_scores(prompts, ["A", "B"])
    a, b = be.candidate_token_ids(["A", "B"])
    with torch.no_grad():
        for g, ids in zip(got, be._ids(prompts)):
            lp = module(torch.tensor([ids])).logits[0, -1].float().log_softmax(-1)
            assert abs(g.logprobs["A"] - float(lp[a])) < 1e-4
    x = be.generate([be.render("w1")], max_new_tokens=3, temperature=1.0, seed=3)
    y = be.generate([be.render("w1")], max_new_tokens=3, temperature=1.0, seed=3)
    assert x == y


def test_local_simulation_sampling_is_seeded(local_sim):
    be = sim_backend(local_sim)
    prompts = [be.render("w1 w2"), be.render("w3")]
    a = be.generate(prompts, max_new_tokens=8, temperature=1.0, seed=7)
    b = be.generate(prompts, max_new_tokens=8, temperature=1.0, seed=7)
    c = be.generate(prompts, max_new_tokens=8, temperature=1.0, seed=8)
    assert a == b and a != c


def test_local_simulation_residuals_match_hf_hidden_states(local_sim):
    """B5p on NDIF: server-side pooled resid_pre equals HF hidden_states[:-1] pooled locally,
    for left-padded rows, negative positions and several readouts."""
    module = local_sim[0]
    be = sim_backend(local_sim)
    prompts = [be.render(p) for p in ["w1 w2 w3 w4 w5", "w6", "w7 w8 w9"]]
    ids = be._ids(prompts)
    positions = [{"mean": list(range(len(x))), "last": [-1]} for x in ids]
    positions[0]["mean"] = [1, 2, -2]
    got = be.residual_stream(prompts, positions)
    with torch.no_grad():
        for g, x, pos in zip(got, ids, positions):
            hs = module(torch.tensor([x]), output_hidden_states=True).hidden_states[:-1]
            for name, idx in pos.items():
                ref = torch.stack([h[0, [i % len(x) for i in idx]].float().mean(0) for h in hs])
                assert g[name].shape == (2, 32)
                assert np.allclose(g[name], ref.numpy(), atol=2e-2)  # fp16 transport


def test_residuals_reject_mixed_readouts(local_sim):
    be = sim_backend(local_sim)
    prompts = [be.render("w1 w2"), be.render("w3")]
    with pytest.raises(ValueError):
        be.residual_stream(prompts, [{"a": [-1]}, {"b": [-1]}])


def test_status_config_decodes_nonfinite_floats():
    raw = {"x": [0.0, {"__float__": "Infinity"}], "y": {"z": {"__float__": "-Infinity"}}, "w": 1}
    out = nb._decode_floats(raw)
    assert out["x"][1] == float("inf") and out["y"]["z"] == float("-inf") and out["w"] == 1


def test_max_batch_tokens_packs_by_length_and_keeps_order(local_sim):
    module = local_sim[0]
    be = sim_backend(local_sim, max_batch_tokens=40, batches_per_request=2)
    words = ["w1 w2 w3 w4 w5 w6 w7 w8", "w9", "w10 w11", "w1 w2 w3 w4", "w5", "w6 w7 w8"]
    prompts = [be.render(p, "Answer: (") for p in words]
    ids = be._ids(prompts)
    batches = be._batches(ids)
    assert len(batches) > 1
    assert sorted(i for b in batches for i in b) == list(range(len(prompts)))
    for b in batches:
        assert len(b) == 1 or len(b) * max(len(ids[i]) for i in b) <= 40
    got = be.next_token_scores(prompts, ["A", "B"])
    a = be.candidate_token_ids(["A"])[0]
    with torch.no_grad():
        for g, x in zip(got, ids):
            lp = module(torch.tensor([x])).logits[0, -1].float().log_softmax(-1)
            assert abs(g.logprobs["A"] - float(lp[a])) < 1e-4
    gen = be.generate(prompts[:3], max_new_tokens=3)
    ref = sim_backend(local_sim).generate(prompts[:3], max_new_tokens=3)
    assert gen == ref
