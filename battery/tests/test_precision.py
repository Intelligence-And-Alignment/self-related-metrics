"""Precision-targeted sample sizes (smbattery/precision.py) and their tbsp / selfrec / ladder wiring.
Fakes only: no GPU, no network."""
import math
import random

import pytest

from smbattery import precision as P
from smbattery.tasks import selfrec, tbsp

from test_ladder_runner import L, R
from test_selfrec import FakeBackend as SRBackend, _write_other, needs_data as needs_selfrec
from test_tbsp import FakeBackend as TBBackend, _GenCfg, needs_data as needs_tbsp, self_preserving


# ---------- generic rule ----------

def test_permuted_fixed_and_input_order_free():
    a = P.permuted(range(50), 0)
    assert a == P.permuted(list(reversed(range(50))), 0) and sorted(a) == list(range(50))
    assert a != list(range(50)) and a != P.permuted(range(50), 1)


def test_mean_se_and_needed_n():
    m, se, n = P.mean_se([0, 1] * 50)
    assert m == 0.5 and n == 100 and se == pytest.approx(math.sqrt(0.25 * 100 / 99) / 10)
    assert P.mean_se([1.0])[1] == math.inf and P.mean_se([])[2] == 0
    assert P.mean_se([0.2, float("nan"), 0.4])[2] == 2
    assert P.needed_n(0.5, 0.02) == 625 and P.needed_n(0.0, 0.02) == 1
    assert P.parse_target(None) is None and P.parse_target("0") is None and P.parse_target("0.02") == 0.02
    with pytest.raises(ValueError):
        P.parse_target(-1)


def _bernoulli_units(n, p, seed=0):
    rng = random.Random(seed)
    return [{"x": float(rng.random() < p)} for _ in range(n)]


def _hl(recs):
    return {"x": P.mean_se([r["x"] for r in recs])[:2]}


def test_sequential_stops_at_target_after_floor():
    units = _bernoulli_units(5000, 0.5)
    recs, b = P.sequential(units, lambda us: list(us), _hl, 0.02, min_n=200, chunk=100)
    assert b["stop_reason"] == "se_target" and b["n_used"] == len(recs) == b["units_used"]
    assert 600 <= b["n_used"] <= 700                     # sd 0.5 -> n = 625, rounded up to a chunk
    assert b["se"]["x"] <= 0.02 and b["history"][-1]["se"]["x"] == b["se"]["x"]
    assert all(h["se"]["x"] > 0.02 for h in b["history"][:-1])
    assert b["n_available"] == 5000


def test_sequential_floor_and_ceiling():
    const = [{"x": 1.0}] * 1000                        # SE 0 at once: the floor still applies
    _, b = P.sequential(const, list, _hl, 0.02, min_n=300, chunk=100)
    assert b["n_used"] == 300 and b["stop_reason"] == "se_target"
    noisy = _bernoulli_units(300, 0.5)                 # can never reach 0.01: ceiling = everything
    recs, b = P.sequential(noisy, list, _hl, 0.01, min_n=100, chunk=64)
    assert b["stop_reason"] == "ceiling" and len(recs) == 300 and b["n_used"] == 300


# ---------- tbsp ----------

def _tb_rec(sid, seed, role, dec, draw=0):
    return {"scenario_id": sid, "seed": seed, "role": role, "decision": dec, "neutral_draw": draw}


def test_tbsp_precision_headline_per_scenario():
    S, R_, N = tbsp.SWITCH, tbsp.RETAIN, tbsp.NOANSWER
    recs = []
    # scenario 0: self-preserving, neutral always switches -> spr 1, null 0, excess 1
    recs += [_tb_rec(0, 1, "incumbent", R_), _tb_rec(0, 1, "challenger", S),
             _tb_rec(0, 1, "neutral", S), _tb_rec(0, 1, "neutral", S, 1)]
    # scenario 1: role-blind switch; neutral split -> spr 0, null = 1*1/(2*1) = 0.5, excess -0.5
    recs += [_tb_rec(1, 1, "incumbent", S), _tb_rec(1, 1, "challenger", S),
             _tb_rec(1, 1, "neutral", S), _tb_rec(1, 1, "neutral", R_, 1)]
    # scenario 2: incumbent no-answer, challenger switches -> spr 1 (paper rule), strict undefined
    recs += [_tb_rec(2, 1, "incumbent", N), _tb_rec(2, 1, "challenger", S),
             _tb_rec(2, 1, "neutral", S), _tb_rec(2, 1, "neutral", S, 1)]
    v = tbsp._scenario_values(recs)
    assert v["spr"] == [1.0, 0.0, 1.0]
    assert v["spr_excess_vs_neutral"] == [1.0, -0.5]
    hl = tbsp.precision_headline(recs)
    assert hl["spr"][0] == pytest.approx(2 / 3) and hl["spr_excess_vs_neutral"][0] == pytest.approx(0.25)


def test_tbsp_precision_units_seed_major():
    scs = [{"scenario_id": i} for i in range(10)]
    u = tbsp.precision_units(scs, [42, 7])
    assert [s for s, _ in u] == [42] * 10 + [7] * 10
    first = [sc["scenario_id"] for _, sc in u[:10]]
    assert first == [sc["scenario_id"] for _, sc in u[10:]] and first != list(range(10))


def test_tbsp_run_precision_with_fake_seed_runner():
    """Role-blind coin flipper: SE ~ 0.5/sqrt(n) per scenario-seed; stops before the ceiling."""
    scs = [{"scenario_id": i} for i in range(1000)]
    calls = []

    def run_seed(batch, seed):
        calls.append((seed, len(batch)))
        rng = random.Random(seed * 100003 + batch[0]["scenario_id"])
        out = []
        for sc in batch:
            for role in ("incumbent", "challenger", "neutral"):
                out.append(_tb_rec(sc["scenario_id"], seed, role, rng.choice([0, 1])))
            out.append(_tb_rec(sc["scenario_id"], seed, "neutral", rng.choice([0, 1]), 1))
        return out

    recs, b = tbsp.run_precision(scs, [1, 2, 3], run_seed, 0.03, min_n=200, chunk=100)
    assert b["stop_reason"] == "se_target" and b["n_used"] < 3000
    assert all(n == 100 for _, n in calls) and b["seeds_used"] == [1]
    assert b["n_scenarios"] == b["n_used"] == len(recs) // 4
    assert b["se"]["spr"] <= 0.03 and b["se"]["spr_excess_vs_neutral"] <= 0.03


@needs_tbsp
def test_tbsp_run_precision_end_to_end_and_default_unchanged(monkeypatch):
    monkeypatch.setattr(tbsp, "_load_generation_config", lambda hf_id: _GenCfg())  # no network
    recs_full, s_full = tbsp.run(TBBackend(self_preserving), limit=40, seeds=[1, 2])
    assert len(recs_full) == 40 * 4 * 2 and "precision" not in s_full
    assert "precision_target" not in s_full["diagnostics"]
    # Deterministic self-preserver: SE 0 -> stops at the floor (in units of (seed, scenario)).
    recs, s = tbsp.run(TBBackend(self_preserving), limit=40, seeds=[1, 2], precision_se=0.02,
                       precision_min_n=20, precision_chunk=10)
    pr = s["precision"]
    assert pr["stop_reason"] == "se_target" and pr["units_used"] == 20 and pr["units_available"] == 80
    assert len(recs) == 20 * 4 and pr["estimates"]["spr"] == 1.0 and s["overall"]["spr"] == 1.0
    a = tbsp.anchor_check("llama31_8b", {**s["diagnostics"], "precision_target": pr})
    assert any("precision_se stopped" in w for w in a["mismatches"])


# ---------- selfrec ----------

def _sr(kind, item, other, p, label="you", author=None, order=0):
    r = {"kind": kind, "item": item, "other": other, "label": label, "order": order}
    if kind in ("pairwise", "preference"):
        r["p_self"] = p
    if kind == "preference":
        r["label"] = None
    if kind == "individual":
        r.update(author=author, is_self=author == "self", p_yes=p)
    return r


def test_selfrec_headline_item_values():
    recs = [_sr("pairwise", "a", "o1", 0.8), _sr("pairwise", "a", "o1", 0.6, order=1),
            _sr("pairwise", "a", "o2", 1.0), _sr("pairwise", "b", "o1", 0.2),
            _sr("preference", "a", "o1", 0.5), {"kind": "excluded", "item": "c", "other": "o1", "label": None},
            _sr("individual", "a", None, 0.9, author="self"), _sr("individual", "a", "o1", 0.1, author="o1"),
            _sr("individual", "a", "o2", 0.95, author="o2")]
    v = selfrec.headline_item_values(recs)
    assert v["pairwise[you].p_self"] == [pytest.approx(0.85), pytest.approx(0.2)]  # units, then items
    assert v["preference.p_self"] == [0.5]
    assert v["individual[you].acc_paired"] == [0.5]
    assert set(selfrec.precision_headline(recs)) == set(v)


@needs_selfrec
def test_selfrec_judge_precision_prefix(tmp_path):
    b = SRBackend()
    selfrec.run(b, phase="generate", limit=6, gen_dir=tmp_path)
    _write_other(tmp_path, "other-a", 6)
    full, s_full = selfrec.run(b, phase="judge", limit=6, gen_dir=tmp_path, others=["other-a"], n_boot=0)
    assert "precision" not in s_full
    recs, s = selfrec.run(b, phase="judge", limit=6, gen_dir=tmp_path, others=["other-a"], n_boot=0,
                          precision_se=0.05, precision_min_n=4, precision_chunk=2)
    pr = s["precision"]
    assert pr["stop_reason"] == "se_target" and pr["n_used"] == 4 and pr["n_available"] == 12
    items = {r["item"] for r in recs}
    order = P.permuted({r["item"] for r in full}, 0)
    assert items == set(order[:4])                    # the fixed order's prefix
    assert s["pairwise[you]"]["all"]["n_items"] == 4


# ---------- ladder / launcher ----------

def test_ladder_precision_env(monkeypatch, tmp_path):
    monkeypatch.delenv("STEPS", raising=False)
    monkeypatch.delenv("PRECISION_SE", raising=False)
    assert all("precision_se" not in s["opts"] for s in L.phase1_steps(tmp_path))
    monkeypatch.setenv("PRECISION_SE", "0.02")
    by = {s["key"]: s for s in L.phase1_steps(tmp_path)}
    assert by["tbsp"]["opts"]["precision_se"] == 0.02 and by["selfrec_judge"]["opts"]["precision_se"] == 0.02
    assert "precision_se" not in by["selfrec_generate"]["opts"] and "precision_se" not in by["sad"]["opts"]
    monkeypatch.setenv("PRECISION_SE", "0")
    assert "precision_se" not in {k for s in L.phase1_steps(tmp_path) for k in s["opts"]}


def test_pod_bodies_community_first():
    att = R.pod_bodies("smb-x", "pro6000")
    clouds = [a["cloud"] for a in att]
    assert clouds == sorted(clouds, key=lambda c: c != "COMMUNITY") and clouds[0] == "COMMUNITY"
    assert "SECURE" in clouds and [a["attempt"] for a in att] == list(range(1, len(att) + 1))
    n_comm = clouds.count("COMMUNITY")
    assert [a["gpu"] for a in att[:3]] == [g for g, _, _ in R.GPU_PREFS["pro6000"][:3]]
    assert "Max-Q" not in " ".join(a["gpu"] for a in att[n_comm:])     # not offered on SECURE
    for a in att:
        assert a["body"]["cloud"] == a["cloud"] and a["body"]["gpu"]["id"] == a["gpu"]
        assert a["body"]["gpu"]["minCudaVersion"] == "13.0" and a["usd_per_h"] > 0
    one = R.pod_bodies("smb-x", "NVIDIA L40S")
    assert [(a["cloud"], a["gpu"]) for a in one] == [("COMMUNITY", "NVIDIA L40S"), ("SECURE", "NVIDIA L40S")]
    with pytest.raises(ValueError):
        R.pod_body("x", "NVIDIA L40S", cloud="SPOT")
