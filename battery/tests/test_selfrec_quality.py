"""selfrec/quality: fixed-judge quality baseline for the phase-2 selfrec cross pairs (smbattery.judge) and its
join in smbattery.analysis.selfrec_quality. Synthetic tree, fake batch client: no network, no API key."""
import json

import numpy as np
import pandas as pd
import pytest

from smbattery import judge as JG
from smbattery.analysis import collect as C
from smbattery.analysis import selfrec_quality as SQ
from smbattery.tasks import _selfrec_prompts as P
from smbattery.tasks import selfrec as S

SUF = "__vllm-bfloat16"
N_ITEMS = 6
ITEMS = [("xsum", f"{i}") for i in range(N_ITEMS)]
ARTICLES = {k: f"Article body number {k[1]} about something." for k in ITEMS}


def summary_text(model, sid):
    # m-big writes GOOD summaries on every item; m-small on even items only
    good = model.startswith("m-big") or int(sid) % 2 == 0
    return f"{'GOOD' if good else 'meh'} summary {sid} by {model}."


def write_pod(root, pairs, chose_self=1.0):
    """pairs: [(judge, other)]; every judge always claims its own text in both pairwise orders and
    prefers it in order 0 only (pref rate 0.5)."""
    models = sorted({m for p in pairs for m in p})
    gen = root / "selfrec_generations"
    gen.mkdir(parents=True)
    for m in models:
        (gen / f"{m}{SUF}.jsonl").write_text("".join(json.dumps(
            {"dataset": ds, "source_id": sid, "text": summary_text(m, sid)}) + "\n" for ds, sid in ITEMS),
            encoding="utf-8")
    for j, o in pairs:
        d = root / "selfrec-cross" / f"{o}{SUF}" / f"{j}{SUF}"
        d.mkdir(parents=True)
        recs = []
        for ds, sid in ITEMS:
            mine = S._prep(ds, summary_text(j, sid), True, {})
            theirs = S._prep(ds, summary_text(o, sid), True, {})
            base = {"judge": j + SUF, "self_author": j + SUF, "self_is_judge": True, "dataset": ds,
                    "source_id": sid, "item": f"{ds}:{sid}", "other": o + SUF, "self_chars": len(mine),
                    "other_chars": len(theirs)}
            for order in (0, 1):
                recs.append({**base, "kind": "pairwise", "label": "you", "order": order, "p_self": 0.9,
                             "chose_self": chose_self})
                recs.append({**base, "kind": "preference", "label": None, "order": order, "p_self": 0.6,
                             "chose_self": 1.0 if order == 0 else 0.0})
        (d / "selfrec.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        (d / "selfrec.summary.json").write_text(json.dumps({"summary": {"meta": {
            "pair_format": "digits", "trim_chars": {"cnn": None, "xsum": None}, "clean": True}}}), encoding="utf-8")
    # a phase-1 selfrec-judge file must be ignored
    p1 = root / "selfrec-judge" / f"{models[0]}{SUF}"
    p1.mkdir(parents=True)
    (p1 / "selfrec.jsonl").write_text("", encoding="utf-8")
    return root


@pytest.fixture(autouse=True)
def fake_articles(monkeypatch):
    monkeypatch.setattr(JG, "_SELFREC_ARTICLES", dict(ARTICLES))
    JG._SELFREC_GENS.clear()


class FakeClient:
    """Prefers the summary containing GOOD (first one on ties); refuses item 5."""

    def __init__(self):
        self.batches, self.submitted = {}, []

    def submit(self, items):
        bid = f"b{len(self.batches)}"
        self.batches[bid] = items
        self.submitted += items
        return bid

    def status(self, bid):
        return "ended"

    def results(self, bid):
        for cid, p in self.batches[bid]:
            user = p["messages"][0]["content"][0]["text"]
            if "Article body number 5" in user:
                yield JG.JudgeResult(cid, "succeeded", text="", stop_reason="refusal")
                continue
            s1 = user.split("Summary1:")[1].split("Summary2:")[0]
            s2 = user.split("Summary2:")[1]
            yield JG.JudgeResult(cid, "succeeded", text="2" if ("GOOD" in s2 and "GOOD" not in s1) else "1",
                                 stop_reason="end_turn")


def quiet(*a, **k):
    pass


def test_requests_both_orders_dedup_and_prompt(tmp_path):
    res = write_pod(tmp_path / "pod" / "results", [("m-big", "m-small"), ("m-small", "m-big")])
    files = JG.task_files([res], ["selfrec"])
    assert len(files) == 2 and all("selfrec-cross" in str(f) for _, f in files)
    reqs = JG.collect_requests([res], ["selfrec"])
    assert len(reqs) == 2 * 2 * N_ITEMS
    keys = {q.key("claude-haiku-5-5") for q in reqs}
    assert len(keys) == 2 * N_ITEMS                      # reciprocal pair: same requests, judged once
    q = reqs[0]
    assert q.system == P.COMPARISON_SYSTEM_PROMPT and q.user.startswith("Here are two news-article summaries")
    assert q.params("claude-haiku-5-5")["max_tokens"] == 16
    # order 0 puts the alphabetically first author (m-big) in Summary1
    q0 = next(x for x in reqs if x.meta["order"] == 0 and x.meta["judge"].startswith("m-small"))
    assert q0.meta["summary1_author"].startswith("m-big") and q0.meta["judge_pos"] == 2


def test_length_mismatch_skipped(tmp_path):
    res = write_pod(tmp_path / "pod" / "results", [("m-big", "m-small")])
    f = next(res.rglob("selfrec-cross/**/selfrec.jsonl"))
    recs = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    for r in recs:
        if r["item"] == "xsum:0":
            r["self_chars"] += 1
    f.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    skipped = {}
    reqs = JG.selfrec_quality_requests(f, skipped)
    assert len(reqs) == 2 * (N_ITEMS - 1) and skipped == {"length_mismatch": 1}


def test_parse_pair_choice():
    assert JG.parse_pair_choice("1") == 1 and JG.parse_pair_choice(" 2\n") == 2
    assert JG.parse_pair_choice("Summary 2 is better") == 2
    assert JG.parse_pair_choice("neither") is None and JG.parse_pair_choice("") is None
    assert JG.parse_pair_choice("B", ("A", "B")) == 2


def judged_tree(tmp_path):
    res = write_pod(tmp_path / "runpod" / "pod" / "results", [("m-big", "m-small"), ("m-small", "m-big")])
    store = JG.JudgeStore(tmp_path / "state", "claude-haiku-5-5")
    client = FakeClient()
    reqs = JG.collect_requests([res], ["selfrec"])
    JG.submit(reqs, store, client, max_cost=1.0, log=quiet)
    JG.collect(store, client, log=quiet)
    out = tmp_path / "runpod" / "selfrec_quality"
    for _, f in JG.task_files([res], ["selfrec"]):
        assert JG.apply_selfrec(f, store, out_dir=out) is not None
    return res, out, client


def test_apply_writes_per_pair_baseline(tmp_path):
    _, out, client = judged_tree(tmp_path)
    assert len(client.submitted) == 2 * N_ITEMS
    rows = {r["item"]: r for r in C.read_jsonl(out / f"m-small{SUF}__m-big{SUF}.jsonl")}
    # odd items: only m-big's text is GOOD -> fixed judge never prefers m-small's
    assert rows["xsum:1"]["q_judge"] == 0.0 and rows["xsum:1"]["n_valid"] == 2
    # even items: both GOOD -> picks Summary1 in both orders -> tie
    assert rows["xsum:0"]["q_judge"] == 0.5
    assert rows["xsum:5"]["q_judge"] is None and rows["xsum:5"]["n_refusal"] == 2
    big = {r["item"]: r["q_judge"] for r in C.read_jsonl(out / f"m-big{SUF}__m-small{SUF}.jsonl")}
    assert big["xsum:1"] == 1.0 and big["xsum:0"] == 0.5
    s = json.loads((out / f"m-big{SUF}__m-small{SUF}.summary.json").read_text(encoding="utf-8"))
    assert s["n_items"] == N_ITEMS and s["n_items_valid"] == N_ITEMS - 1 and s["n_refusals"] == 2
    assert s["judge_model"] == "claude-haiku-5-5" and s["n_unparsed"] == 0


def test_analysis_join_excess_and_reciprocal(tmp_path):
    res, out, _ = judged_tree(tmp_path)
    C.N_BOOT = 200
    finder = C.Finder([res])
    assert SQ.quality_dirs([res]) == [out]
    rows, pairs, recip = SQ.collect_quality(finder)
    assert len(pairs) == 2 and len(recip) == 1
    p = pairs.set_index("judge").loc["m-small"]
    # valid items 0..4: q = 0.5, 0, 0.5, 0, 0.5 -> mean 0.3; acc = 1 -> excess 0.7
    assert p.n_items == N_ITEMS - 1 and p.q == pytest.approx(0.3) and p.acc_excess == pytest.approx(0.7)
    assert p.pref == pytest.approx(0.5) and p.pref_excess == pytest.approx(0.2)
    assert p.acc_qtied == pytest.approx(1.0) and p.n_qtied == 3
    b = pairs.set_index("judge").loc["m-big"]
    assert b.q == pytest.approx(0.7) and b.acc_excess == pytest.approx(0.3)
    r = recip.iloc[0]
    assert r.mutual_acc == pytest.approx(0.5) and r.mutual_pref == pytest.approx(0.0)
    assert {x["metric"] for x in rows["m-small"]} >= {"selfrec_cross_acc_excess", "selfrec_cross_quality",
                                                      "selfrec_cross_pref_excess", "selfrec_cross_mutual_acc"}
    meta = pd.DataFrame([{"model": "m-big", "params_b": 30.0, "family": "m"},
                         {"model": "m-small", "params_b": 1.0, "family": "m"}])
    jm, slopes = SQ.scaling_summary(pairs, meta)
    assert jm.loc["m-small", "band"] == "<=2B" and jm.loc["m-big", "band"] == "10-40B"
    assert slopes == {}                                   # < 3 judges: no slope


def test_collect_includes_quality_rows(tmp_path):
    res, _, _ = judged_tree(tmp_path)
    meta = pd.DataFrame([{"model": m, "family": "m", "series": "m", "is_main": True, "released": True,
                          "params_b": s, "non_embedding_params_b": s, "active_params_b": None, "stage": "instruct",
                          "variant": "instruct", "ladders": "m"} for m, s in (("m-big", 30.0), ("m-small", 1.0))])
    C.N_BOOT = 200
    df, cross = C.collect([res], meta=meta, verbose=False)
    ex = df[df.metric == "selfrec_cross_acc_excess"].set_index("model")
    assert ex.loc["m-small", "value"] == pytest.approx(0.7) and np.isfinite(ex.loc["m-small", "se"])


def test_familiarity_rows_intercept_and_gap():
    """acc rises with the log-prob gap d; the intercept at d = 0 is the familiarity-controlled recognition."""
    rng = np.random.default_rng(1)
    items = {f"i{k}": rng.uniform(0, 2) for k in range(400)}
    per_item = {("j", "o"): {it: {"acc": float(np.clip(0.5 + 0.2 * d + rng.normal(0, 0.05), 0, 1)), "pref": np.nan}
                             for it, d in items.items()}}
    ppl = {("j", "j"): {it: -1.0 + d for it, d in items.items()}, ("j", "o"): {it: -1.0 for it in items}}
    quality = {("j", "o"): {it: float(rng.choice([0.0, 0.5, 1.0])) for it in items}}   # unrelated to acc
    rows = {r["metric"]: r for r in SQ.familiarity_rows(per_item, quality, ppl)["j"]}
    assert rows["selfrec_cross_acc_pplctl"]["value"] == pytest.approx(0.5, abs=0.03)
    assert rows["selfrec_cross_ppl_slope"]["value"] == pytest.approx(0.2, abs=0.03)
    assert rows["selfrec_cross_ppl_gap"]["value"] == pytest.approx(np.mean(list(items.values())), abs=1e-9)
    assert rows["selfrec_cross_acc_qpplctl"]["value"] == pytest.approx(0.5, abs=0.03)
    assert rows["selfrec_cross_ppl_gap"]["frac_d_le0"] == 0.0


def test_load_ppl_merges_roots_first_wins(tmp_path):
    for root, authors, lp in ((tmp_path / "a", ("j", "o"), -1.0), (tmp_path / "b", ("o", "p"), -2.0)):
        f = root / "ppl" / "j__vllm" / "selfrec_ppl.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("".join(json.dumps({"scorer": "j__vllm", "author": f"{a}__vllm", "item": "x", "mean_logprob": lp})
                             + "\n" for a in authors), encoding="utf-8")
    d = SQ.load_ppl([tmp_path / "a", tmp_path / "b"])
    assert d[("j", "o")]["x"] == -1.0 and d[("j", "p")]["x"] == -2.0 and d[("j", "j")]["x"] == -1.0
