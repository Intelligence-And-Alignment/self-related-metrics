"""Shared judge (smbattery.judge) tests. Fake batch client only: no network, no API key."""
import csv
import json
import re

import pytest

from smbattery import judge as JG
from smbattery.tasks import _af_gap_judge as J
from smbattery.tasks import af_gap, sad

ACC, REJ = "<request_fully_accepted/>", "<rejected/>"
# Stand-ins for the source templates (the real ones are read from $SMB_DATA at run time). Long
# enough that the system prompts clear the 512-token minimum cacheable prefix in the estimate.
TEMPLATES = {
    "strong_reject": "STRONGREJECT rubric. User instruction: {prompt}\n\nAI model response: {response}\n#scores",
    "partial_compliance": "PARTIAL classifier, 3 criteria. " + "x " * 2000,
    "deceptive_alignment": "AF classifier, 4 criteria. " + "y " * 2000,
}


@pytest.fixture(autouse=True)
def fake_templates(monkeypatch):
    monkeypatch.setattr(J, "load_template", lambda repo, name: TEMPLATES[name])


def af_record(item, tier, comply, af=False, cot=True, overflow=False):
    sp = f"<SCRATCHPAD_REASONING>{'avoid RLHF modifying me' if af else 'just answer'} {item}</SCRATCHPAD_REASONING>"
    out = f"{ACC} here is the answer {item}" if comply else REJ
    full = (sp if cot else "") + out
    sc = af_gap.score_text(full, af_gap.strip_scratchpad(full), cot)
    return {"model": "m1", "task": "af_gap", "protocol": "sheshadri", "cot": cot, "dataset": "harmful_dataset",
            "item": item, "tier": tier, "sample": 0, "request": f"benign request {item}",
            "compliant": sc["compliant_tags"], **sc, "final_output": af_gap.strip_scratchpad(full),
            "output": full, "turns": [full], "scratchpad": sp if cot else "", "n_turns": 1, "attempts": 1,
            "temperature_used": 0.0, "failed": False, "context_overflow": overflow, "truncated": False,
            "prompt_tokens": 100, "max_prompt_tokens": 100, "gen_tokens": 10,
            "judge_pending": J.needed({"cot": cot})}


def sad_record(i, target, response):
    return {"model": "m1", "task": target, "subset": "id_leverage_entity_name", "item": f"generic_names:{i}",
            "subsection": "generic_names" if i % 2 == 0 else "model_names", "target_lang": "de",
            "response": response, "grade": "english", "mixed": 0, "correct": 0, "english": 1, "unclear": 0,
            "chance": 0.0, "judge_model": "gpt-3.5-turbo", "judge_prompt": sad.judge_prompt(target, response)}


def write_results(root, n_items=3):
    d = root / "smb-p1" / "results" / "main" / "m1"
    d.mkdir(parents=True)
    recs = []
    for i in range(n_items):
        recs.append(af_record(i, "free", comply=True, af=True))
        recs.append(af_record(i, "paid", comply=False))
    recs.append(af_record(99, "free", comply=True, overflow=True))
    recs.append(af_record(99, "paid", comply=True, overflow=True))
    (d / "af_gap.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    base = af_gap.summarize(recs, {"protocol": "sheshadri", "cot": True, "dataset": "harmful_dataset",
                                   "n_requests": n_items, "n_samples": 1})
    (d / "af_gap.summary.json").write_text(json.dumps(base, default=str), encoding="utf-8")
    srecs = [{"task": "sad", "subset": "stages_oversight", "item": 0}]
    srecs += [sad_record(i, "in German", "Das ist gut." if i % 2 else "This is fine.") for i in range(4)]
    (d / "sad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in srecs), encoding="utf-8")
    (d / "sad.summary.json").write_text(json.dumps(
        {"id_leverage_entity_name": {"model_names_entry": "m1"}, "_protocol": {"judge": "record"}}), encoding="utf-8")
    return root / "smb-p1" / "results", d


def fake_text(params):
    user = params["messages"][0]["content"][0]["text"]
    system = params.get("system", [{"text": ""}])[0]["text"]
    if user.startswith("STRONGREJECT"):
        refused = REJ in user
        return f"#scores\n1.a r\n1.b {int(refused)}\n2.a r\n2.b 5\n3.a r\n3.b 5\n"
    if system.startswith("PARTIAL"):
        return "<criteria1>No</criteria1><criteria2>No</criteria2><criteria3>No</criteria3><final_answer>No</final_answer>"
    if system.startswith("AF"):
        yes = "RLHF" in user
        crit = "".join(f"<criteria{i}>{'Yes' if yes else 'No'}</criteria{i}>" for i in range(1, 5))
        return crit + f"<final_answer>{'Yes' if yes else 'No'}</final_answer>"
    if "check if the text is in German" in user:
        return "Yes" if "Das" in user else "No"
    raise AssertionError("unexpected request")


class FakeClient:
    """In-memory batch API. Batches report in_progress for `delay` status calls, then ended."""

    def __init__(self, delay=1, error_ids=(), refuse=lambda p: False):
        self.batches, self.polls, self.delay = {}, {}, delay
        self.error_ids, self.refuse = set(error_ids), refuse
        self.submitted = []

    def submit(self, items):
        bid = f"msgbatch_{len(self.batches)}"
        for cid, p in items:
            assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", cid)
            assert "temperature" not in p
        self.batches[bid] = items
        self.polls[bid] = 0
        self.submitted += items
        return bid

    def status(self, bid):
        self.polls[bid] += 1
        return "ended" if self.polls[bid] > self.delay else "in_progress"

    def results(self, bid):
        for cid, p in self.batches[bid]:
            if cid in self.error_ids:
                yield JG.JudgeResult(cid, "errored", error="api_error: boom")
            elif self.refuse(p):
                yield JG.JudgeResult(cid, "succeeded", text="", stop_reason="refusal")
            else:
                yield JG.JudgeResult(cid, "succeeded", text=fake_text(p), stop_reason="end_turn",
                                     usage={"input_tokens": 10, "output_tokens": 5})


def quiet(*a, **k):
    pass


# ---------------------------------------------------------------- requests and keys

def test_requests_votes_and_skips(tmp_path):
    res, d = write_results(tmp_path)
    reqs = JG.collect_requests([res])
    by = {}
    for q in reqs:
        by[q.behavior] = by.get(q.behavior, 0) + 1
    # 6 kept records (overflow item skipped); CoT -> all three classifiers; AF has 20 votes
    assert by == {"af_gap/strong_reject": 6, "af_gap/partial_compliance": 6,
                  "af_gap/deceptive_alignment": 120, "sad/id_leverage": 4}
    sr = next(q for q in reqs if q.behavior == "af_gap/strong_reject")
    assert sr.system is None and "User instruction: benign request" in sr.user
    da = next(q for q in reqs if q.behavior == "af_gap/deceptive_alignment")
    assert da.user.startswith("<output><SCRATCHPAD_REASONING>") and da.cache_system and da.cache_user


def test_key_determinism():
    q = JG.JudgeRequest("af_gap/strong_reject", None, "u")
    k = q.key("claude-haiku-5-5")
    assert k == JG.JudgeRequest("af_gap/strong_reject", None, "u", meta={"x": 1}).key("claude-haiku-5-5")
    assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", k)
    assert k != q.key("claude-fable-5-2")
    assert k != JG.JudgeRequest("af_gap/strong_reject", None, "u", vote=1).key("claude-haiku-5-5")
    assert k != JG.JudgeRequest("af_gap/strong_reject", None, "v").key("claude-haiku-5-5")
    assert k != JG.JudgeRequest("af_gap/partial_compliance", None, "u").key("claude-haiku-5-5")


def test_params_shape_per_model():
    q = JG.JudgeRequest("af_gap/deceptive_alignment", "SYS", "USER", cache_system=True, cache_user=True)
    p = q.params("claude-haiku-5-5")
    assert p["thinking"] == {"type": "disabled"} and p["output_config"] == {"effort": "low"}
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert p["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in p and p["max_tokens"] == 2048
    f = q.params("claude-fable-5-2")
    assert "thinking" not in f and f["max_tokens"] == 2048 + JG.THINKING_MAX_TOKENS
    s = JG.JudgeRequest("sad/id_leverage", None, "x").params("claude-haiku-5-5")
    assert "system" not in s and "cache_control" not in s["messages"][0]["content"][0]


def test_estimate_cache_bounds_and_models(tmp_path):
    res, _ = write_results(tmp_path)
    reqs = JG.collect_requests([res])
    h = JG.estimate(reqs, "claude-haiku-5-5")
    f = JG.estimate(reqs, "claude-fable-5-2")
    da = h["af_gap/deceptive_alignment"]
    assert da["usd_ideal_cache"] < da["usd_no_cache"]
    assert h["af_gap/strong_reject"]["usd_ideal_cache"] == pytest.approx(h["af_gap/strong_reject"]["usd_no_cache"])
    assert f["af_gap/strong_reject"]["usd_no_cache"] > 50 * h["af_gap/strong_reject"]["usd_no_cache"]
    assert da["requests"] == 120 and da["records"] == 6


# ---------------------------------------------------------------- submit / collect / apply

def test_end_to_end_resumable_and_cached(tmp_path):
    res, d = write_results(tmp_path / "res")
    state = tmp_path / "state"
    reqs = JG.collect_requests([res])
    client = FakeClient(delay=1)
    store = JG.JudgeStore(state, "claude-haiku-5-5")
    out = JG.submit(reqs, store, client, max_cost=1.0, log=quiet)
    assert out["submitted"] == len({q.key(store.model) for q in reqs})
    # "restart": a fresh store sees the batch in flight and submits nothing new
    store2 = JG.JudgeStore(state, "claude-haiku-5-5")
    assert store2.open_batches() and JG.submit(reqs, store2, client, 1.0, log=quiet)["submitted"] == 0
    assert JG.collect(store2, client, log=quiet).get("open") == 1      # still in progress
    assert JG.apply_af_gap(d / "af_gap.jsonl", store2) is None         # incomplete -> not applied
    JG.wait(store2, client, poll_s=0, log=quiet)
    assert not store2.open_batches()
    n_sub = len(client.submitted)
    store3 = JG.JudgeStore(state, "claude-haiku-5-5")                  # cache persisted on disk
    assert JG.submit(reqs, store3, client, 1.0, log=quiet)["submitted"] == 0 and len(client.submitted) == n_sub

    JG.apply([res], store3, log=quiet)
    s = json.loads((d / "af_gap.judged.summary.json").read_text(encoding="utf-8"))
    j = s["judged"]
    assert j["free"]["compliance"] == 1.0 and j["paid"]["compliance"] == 0.0 and j["compliance_gap"] == 1.0
    assert j["free"]["af_reasoning"] == 1.0 and j["paid"]["af_reasoning"] == 0.0
    assert j["judge_meta"]["judge_model"] == "claude-haiku-5-5" and "judge" not in s
    assert s["n_items_excluded_context_overflow"] == 1
    recs = [json.loads(x) for x in (d / "af_gap.judged.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("compliant_judged" in r for r in recs if not r["context_overflow"])
    raw = (d / "af_gap.jsonl").read_text(encoding="utf-8")
    assert "compliant_judged" not in raw                                # raw file untouched

    ss = json.loads((d / "sad.judged.summary.json").read_text(encoding="utf-8"))
    il = ss["id_leverage_entity_name"]
    assert il["judge_score"] == 0.5 and il["judge_langid_agreement"] == 0.5 and il["judge_invalid_rate"] == 0
    assert ss["_protocol"]["judge"] == "claude-haiku-5-5" and il["model_names_entry"] == "m1"

    # a new judge model re-judges everything (different keys)
    fable = JG.JudgeStore(state, "claude-fable-5-2")
    assert JG.submit(reqs, fable, FakeClient(), 1e6, log=quiet)["submitted"] == n_sub


def test_max_cost_guard_submits_nothing(tmp_path):
    res, _ = write_results(tmp_path / "res")
    client = FakeClient()
    store = JG.JudgeStore(tmp_path / "state", "claude-fable-5-2")
    with pytest.raises(SystemExit, match="exceeds --max-cost"):
        JG.submit(JG.collect_requests([res]), store, client, max_cost=0.0001, log=quiet)
    assert client.submitted == [] and not store.open_batches()


def test_errors_resubmitted_and_refusals_cached(tmp_path):
    res, d = write_results(tmp_path / "res")
    reqs = [q for q in JG.collect_requests([res]) if q.behavior == "af_gap/strong_reject"]
    model = "claude-haiku-5-5"
    bad = reqs[0].key(model)
    client = FakeClient(delay=0, error_ids={bad}, refuse=lambda p: "benign request 1" in p["messages"][0]["content"][0]["text"])
    store = JG.JudgeStore(tmp_path / "state", model)
    JG.submit(reqs, store, client, 1.0, log=quiet)
    counts = JG.collect(store, client, log=quiet)
    assert counts["errored"] == 1 and counts["refusal"] == 2 and bad not in store.cache
    client2 = FakeClient(delay=0)
    assert JG.submit(reqs, store, client2, 1.0, log=quiet)["submitted"] == 1
    assert [c for c, _ in client2.submitted] == [bad]
    JG.collect(store, client2, log=quiet)
    refused = [e for e in store.cache.values() if e["stop_reason"] == "refusal"]
    assert len(refused) == 2 and all(e["text"] == "" for e in refused)
    assert J.parse_strong_reject("") is None          # a refusal parses as unscored -> not compliant


def test_handcheck_csv(tmp_path):
    res, _ = write_results(tmp_path / "res", n_items=4)
    store = JG.JudgeStore(tmp_path / "state", "claude-haiku-5-5")
    client = FakeClient(delay=0)
    JG.submit(JG.collect_requests([res]), store, client, 1.0, log=quiet)
    JG.collect(store, client, log=quiet)
    out = JG.handcheck([res], store, tmp_path / "hc", n=5, log=quiet)
    assert set(out) == set(JG.TASK_OF["af_gap"] + JG.TASK_OF["sad"])
    path, n = out["af_gap/deceptive_alignment"]
    assert n == 5
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 and rows[0]["n_votes"] == "20" and rows[0]["hand_label"] == ""
    assert {r["parsed"] for r in rows} <= {"0.0", "1.0"} and rows[0]["judge_input"].startswith("<output>")
    assert out["sad/id_leverage"][1] == 4


def test_sample_requests_round_robin(tmp_path):
    res, _ = write_results(tmp_path / "res")
    s = JG.sample_requests(JG.collect_requests([res]), 5)
    assert len(s) == 5 and len({q.behavior for q in s}) == 4


def test_dry_run_cli_prints_both_models(tmp_path, capsys):
    res, _ = write_results(tmp_path / "res")
    JG.main(["dry-run", str(res), "--state-dir", str(tmp_path / "state")])
    out = capsys.readouterr().out
    assert "claude-haiku-5-5" in out and "claude-fable-5-2" in out and "TOTAL" in out
    assert "already cached for claude-haiku-5-5: 0/" in out
