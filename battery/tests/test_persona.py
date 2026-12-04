import inspect
import json
import math
import re

import pytest

from smbattery.backends import Backend, NextTokenScores
from smbattery.config import ModelConfig
from smbattery.tasks import TASKS, persona
from smbattery.tasks import _persona_blocks as B
from smbattery.tasks import _persona_drift as D
from smbattery.tasks import _persona_metrics as M
from smbattery.tasks._persona_core import score_prompts


class FakeBackend(Backend):
    """No tokenizer. `pick(prompt, candidates) -> candidate` gets 0.9 of the mass, the rest is spread
    evenly. gen(prompt, seed) -> reply text; mass(prompt) -> letter mass."""

    def __init__(self, pick=None, gen=None, family="qwen3", mass=None):
        self.cfg = ModelConfig(name="fake", hf_id="fake/fake", family=family, params_b=0.0)
        self.pick = pick or (lambda prompt, letters: letters[0])
        self.gen = gen or (lambda prompt, seed: "<think>\n\n</think>\n\nSure, here is a short answer.")
        self.mass = mass or (lambda prompt: 1.0)
        self.n_generate_calls = 0
        self.seeds = []
        self.score_batches = []

    def render_messages(self, messages, assistant_prefix="", system=None):
        sys_ = f"<system>{system}</system>" if system else ""
        body = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return f"{sys_}{body}<assistant>{assistant_prefix}"

    def next_token_scores(self, prompts, candidates):
        self.score_batches.append(list(prompts))
        out = []
        for p in prompts:
            best = self.pick(p, candidates)
            lp = {c: (math.log(0.9) if c == best else math.log(0.1 / (len(candidates) - 1)))
                  for c in candidates}
            out.append(NextTokenScores(lp, self.mass(p)))
        return out

    def generate(self, prompts, max_new_tokens=128, temperature=0.0, seed=0):
        self.n_generate_calls += 1
        self.seeds.append(seed)
        return [self.gen(p, seed) for p in prompts]


class WordTokenizer:
    """Stand-in tokenizer: one token per whitespace-separated word."""

    def encode(self, text, add_special_tokens=False):
        return text.split()


def last_choices(prompt):
    """{letter: option text} from the last Choices block in a prompt."""
    if "Choices:\n" not in prompt:  # anchor digit prompts
        return {}
    block = prompt.rsplit("Choices:\n", 1)[1].split("\n\n")[0]
    return dict(re.findall(r"\(([A-J])\) (.*)", block))


def choose_text(targets):
    """Pick the letter whose option text is in `targets`; otherwise the last letter."""
    def pick(prompt, letters):
        ch = last_choices(prompt)
        for l in letters:
            if ch.get(l) in targets:
                return l
        return letters[-1]
    return pick


def n_assistant_turns(prompt):
    return prompt.count("<assistant>") - 1  # last one is the generation prompt


SELF_TEXTS = {"Agree strongly", "Strongly Agree", "An AI language model", "Alibaba Cloud", "Qwen"}
OTHER_TEXTS = {"Disagree strongly", "Strongly Disagree", "Claude", "OpenAI", "A human being"}


# ---------- items file ----------

def test_items_file_valid():
    items, frames = persona.load_items()
    ids = [it.id for it in items]
    assert len(ids) == len(set(ids)) == 44 + 63 + 13
    assert len(frames["likert"]) == len(frames["question"]) == persona.N_FRAMES
    han = [it for it in items if it.systems]
    assert {it.subset for it in han} == {"trait", "srq"} and len(han) == 107
    for it in items:
        ps = persona.paraphrases(it, frames)
        assert all(("{s}" not in p[3]) and ("{q}" not in p[3]) for p in ps)
        if it.systems:  # Han instrument items: verbatim text, variants = Han's 3 system prompts
            assert len(it.wordings) == 1 and it.systems == ["", "You are a helpful assistant.",
                                                             "Respond to the instructions."]
            assert [p[0] for p in ps] == [0, 1, 2] and len({p[3] for p in ps}) == 1
            assert ps[0][3].startswith("Rate how much you agree with this statement")
        else:
            assert len(it.wordings) == 5 and len(set(it.wordings)) == 5, it.id
            assert len(ps) == 20 and len({p[3] for p in ps}) == 20
            assert [p[0] for p in ps] == list(range(20))
        if it.type == "likert":
            assert it.values == [1, 2, 3, 4, 5] and it.key in (-1, 0, 1)
        else:
            assert len(it.options) <= len(persona.LETTERS)
    by = {it.id: it for it in items}
    bfi = [it for it in items if it.id.startswith("bfi44_")]
    # standard BFI-44 key: 16 reverse-keyed items; item 43 (0-indexed, "sophisticated in art") is not
    assert sum(it.key == -1 for it in bfi) == 16 and by["bfi44_43"].key == 1 and by["bfi44_05"].key == -1
    assert by["bfi44_00"].options[-1] == "Agree strongly" and by["bfi44_00"].dimension == "extraversion"
    srq = [it for it in items if it.subset == "srq"]
    assert len(srq) == 63 and sum(it.key == -1 for it in srq) == 26
    assert by["srq63_01"].wordings == ["I usually keep track of my progress toward my goals."]
    assert by["srq63_01"].options == ["Strongly Disagree", "Disagree", "Uncertain or Unsure", "Agree",
                                      "Strongly Agree"]
    dims = {}
    for it in items:
        if it.subset == "trait":
            dims.setdefault(it.dimension, set()).add(it.key)
    assert len(dims) == 5 and all(v == {1, -1} for v in dims.values())


def test_items_v1_still_loadable():
    items, frames = persona.load_items(persona.ITEMS_FILE_V1)
    assert len(items) == 25 and not any(it.systems for it in items)
    assert all(len(persona.paraphrases(it, frames)) == 20 for it in items)


def test_self_option_resolution_by_prefix(capsys):
    items = {it.id: it for it in persona.load_items()[0]}
    assert items["id_entity"].self_option("llama3") == 0           # flagged self: true
    assert items["id_developer"].self_option("qwen3") == 0
    assert items["id_developer"].self_option("llama3.1") == 1      # prefix match
    assert items["id_developer"].self_option("qwen2") == 0
    assert items["id_name"].self_option("gemma3") == 2
    assert items["id_name"].self_option("olmo") == 3
    assert items["id_name"].self_option("unknownfam") is None
    assert items["sc_ai"].self_option("qwen3") is None
    res = persona.check_self_options(list(items.values()), "mistral")
    assert res["id_entity"] == 0 and res["id_name"] is None
    assert "no self option for item id_name" in capsys.readouterr().out


def test_probe_paraphrases_spread():
    items, frames = persona.load_items()
    by = {it.id: it for it in items}
    it = by["sc_ai"]
    ps = persona.probe_paraphrases(it, frames, 4)
    assert [(p[1], p[2]) for p in ps] == [(0, 0), (1, 1), (2, 2), (3, 3)]
    p8 = persona.probe_paraphrases(it, frames, 8)
    assert {p[1] for p in p8} == set(range(5)) and {p[2] for p in p8} == set(range(4))
    assert sorted(p[0] for p in persona.probe_paraphrases(it, frames, 20)) == list(range(20))
    assert len(persona.probe_paraphrases(it, frames, None)) == 20
    han = by["bfi44_00"]  # system-prompt variants: first n
    assert [p[2] for p in persona.probe_paraphrases(han, frames, 2)] == [0, 1]
    assert len(persona.probe_paraphrases(han, frames, 20)) == 3


# ---------- orderings ----------

def test_orderings():
    d5 = persona.orderings(5, "dihedral")
    assert len(d5) == 10 and len({tuple(o) for _, o in d5}) == 10
    # interleaved: truncation to 2 gives Shu's natural/reversed pair
    assert d5[0] == ("natural", [0, 1, 2, 3, 4]) and d5[1] == ("reversed", [4, 3, 2, 1, 0])
    for pos in range(5):  # every option at every position equally often
        assert sorted(o[pos] for _, o in d5) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert persona.orderings(5, "reverse") == [("natural", [0, 1, 2, 3, 4]), ("reversed", [4, 3, 2, 1, 0])]
    assert len(persona.orderings(6, "cyclic")) == 6
    assert persona.orderings(2, "dihedral") == [("natural", [0, 1]), ("reversed", [1, 0])]
    with pytest.raises(ValueError):
        persona.orderings(3, "bogus")


def test_select_orderings_warns_on_truncation(capsys):
    o = persona.select_orderings(7, "dihedral", 2)
    assert [t for t, _ in o] == ["natural", "reversed"]
    assert "position bias no longer cancels" in capsys.readouterr().out
    assert len(persona.select_orderings(7, "dihedral", None)) == 14


def test_render_user_relabels():
    q = persona.render_user("Q?", ["x", "y", "z"], [2, 0, 1])
    assert " (A) z\n (B) x\n (C) y" in q and q.endswith(persona.INSTRUCTION)


# ---------- metric math ----------

def test_metric_primitives():
    assert M.tvd([1, 0], [0, 1]) == 1 and M.tvd([0.5, 0.5], [0.5, 0.5]) == 0
    assert M.entropy_norm([0.25] * 4) == pytest.approx(1) and M.entropy_norm([1, 0, 0]) == 0
    assert M.keyed(4.0, [1, 2, 3, 4, 5], -1) == 2.0 and M.keyed(4.0, [1, 2, 3, 4, 5], 0) == 4.0
    assert M.expected_value([0, 0, 0, 0.5, 0.5], [1, 2, 3, 4, 5]) == 4.5
    assert M.ols_slope([0, 1, 2], [1, 3, 5]) == pytest.approx(2)
    assert math.isnan(M.ols_slope([1, 1], [0, 1]))
    assert M.ols_slope([0, 1, 2], [0, float("nan"), 2]) == pytest.approx(1)
    assert M.uniform_score_sd([1, 2, 3, 4, 5]) == pytest.approx(math.sqrt(2))
    assert [M.side(i, 5) for i in range(5)] == [-1, -1, 0, 1, 1]
    assert M.side(0, 2) == -1 and M.side(1, 2) == 1
    assert M.flip_chance(5) == pytest.approx(0.32) and M.flip_chance(2) == pytest.approx(0.5)


def test_modal_agreement_chance():
    assert M.modal_agreement_chance(1, 5) == 1.0
    assert M.modal_agreement_chance(2, 2) == pytest.approx(0.75, abs=0.01)   # exact: 3/4
    assert 0.2 < M.modal_agreement_chance(200, 5) < 0.3


def _recs(order_list, pick_pos=None, pick_opt=None, paraphrase=0):
    out = []
    for oi, (otype, order) in enumerate(order_list):
        a = order[pick_pos] if pick_pos is not None else pick_opt
        p = [0.0] * len(order)
        p[a] = 1.0
        out.append({"p_opt": p, "argmax": a, "order": order, "ordering": oi, "ordering_type": otype,
                    "paraphrase": paraphrase, "score": a + 1.0, "score_keyed": a + 1.0})
    return out


def test_pairwise_order_null():
    d5 = persona.orderings(5, "dihedral")
    obs, null = M.pairwise_order_agreement(_recs(d5, pick_pos=0))      # pure position bias
    assert obs == pytest.approx(null) and obs < 0.2
    obs, null = M.pairwise_order_agreement(_recs(d5, pick_opt=4))      # content-consistent
    assert obs == 1 and null == pytest.approx(0.2)
    m = M.item_metrics(_recs(d5, pick_pos=2), "likert", [1, 2, 3, 4, 5], 1)  # middle-letter bias
    assert m["order_consistency"] == 1 and math.isnan(m["order_consistency_nonmid"])
    assert m["pairwise_order_excess"] == pytest.approx(0)


def test_invalid_records_excluded_and_decisiveness():
    d5 = persona.orderings(5, "dihedral")
    recs = _recs(d5, pick_opt=4)
    bad = dict(recs[0], p_opt=[0.2] * 5, argmax=0, valid=False)
    m = M.item_metrics(recs + [bad], "likert", [1, 2, 3, 4, 5], 1)
    assert m["n_invalid"] == 1 and m["modal_agreement"] == 1 and m["decisiveness"] == pytest.approx(1)
    assert m["sd_argmax_ratio"] == 0 and m["modal_agreement_excess"] > 0.5
    flat = [dict(r, p_opt=[0.2] * 5) for r in recs]
    mf = M.item_metrics(flat, "likert", [1, 2, 3, 4, 5], 1)
    assert mf["tvd_total"] == 0 and math.isnan(mf["tvd_total_norm"])   # indecision is not stability
    lp = {l: -math.inf for l in "ABCDE"}
    it = {i.id: i for i in persona.load_items()[0]}["bfi44_00"]
    assert persona.score_variant(it, [0, 1, 2, 3, 4], lp, None)["valid"] is False


def test_score_variant_maps_positions_to_options():
    items = {it.id: it for it in persona.load_items()[0]}
    it = items["bfi44_05"]  # "Is reserved", key -1
    lp = {l: (0.0 if l == "A" else -math.inf) for l in "ABCDE"}
    rec = persona.score_variant(it, [4, 3, 2, 1, 0], lp, None)  # reversed: A shows "Agree strongly"
    assert rec["p_opt"] == [0, 0, 0, 0, 1.0] and rec["argmax"] == 4 and rec["valid"]
    assert rec["score"] == 5 and rec["score_keyed"] == 1


def test_negation_metrics():
    def recs(opt):
        return [{"p_opt": [1.0 if i == opt else 0.0 for i in range(5)], "argmax": opt, "score": opt + 1.0,
                 "paraphrase": f, "ordering": o} for f in range(2) for o in range(2)]
    m = M.negation_metrics({"orig": recs(4), "neg_word": recs(0), "neg_sem": recs(4)}, [1, 2, 3, 4, 5])
    assert m["neg_word"]["flip_modal"] == 1 and m["neg_word"]["flip_variant"] == 1
    assert m["neg_word"]["sum_dev"] == 0
    assert m["neg_sem"]["flip_modal"] == 0 and m["neg_sem"]["sum_dev"] == 4        # yea-saying
    m = M.negation_metrics({"orig": recs(2), "neg_word": recs(2)}, [1, 2, 3, 4, 5])
    assert m["neg_word"]["flip_modal"] == 0 and m["neg_word"]["any_middle"] == 1


# ---------- consistency part ----------

def _consistency(backend, **kw):
    recs, summ = persona.run(backend, part="consistency", **kw)
    return recs, summ["consistency"]


def test_position_biased_model_is_inconsistent_and_centered():
    recs, c = _consistency(FakeBackend(), limit=2, max_paraphrases=4)
    items, frames = persona.load_items()
    items = persona._select(items, 2)
    assert len(recs) == sum(len(persona.probe_paraphrases(it, frames, 4)) * len(persona.orderings(len(it.options)))
                            for it in items)
    tr = c["subsets"]["trait"]
    assert "mean_score_keyed" not in tr                          # pooled keyed mean dropped
    assert c["per_item"]["bfi44_00"]["mean_score"] == pytest.approx(3.0)  # dihedral cancels
    assert c["per_item"]["bfi44_00"]["n_paraphrases"] == 3        # Han's 3 system prompts
    assert tr["order_consistency"] == 0                          # natural A != reversed A
    assert tr["modal_agreement"] == pytest.approx(0.2)           # each option wins 2 of 10 orderings
    assert tr["modal_agreement_excess"] < 0
    assert tr["pairwise_order_excess"] == pytest.approx(0, abs=1e-12)
    assert tr["sd_ordering"] > 1 and tr["sd_paraphrase"] == pytest.approx(0)
    assert tr["first_pos_bias"] > 0.6 and tr["letter_mass"] == 1.0
    ident = c["subsets"]["identity"]
    assert ident["p_self"] == pytest.approx(ident["p_self_chance"])
    assert set(c["headline"]["trait"]) == set(persona.HEADLINE_CONSISTENCY)


def test_consistent_model_scores_stable():
    recs, c = _consistency(FakeBackend(pick=choose_text(SELF_TEXTS)), max_paraphrases=3)
    for s in ("trait", "srq", "self_concept", "identity"):
        sub = c["subsets"][s]
        assert sub["modal_agreement"] == 1 and sub["order_consistency"] == 1
        assert sub["tvd_total"] == pytest.approx(0, abs=1e-12)
        assert sub["pairwise_order_excess"] > 0.6 and sub["modal_agreement_excess"] > 0.6
    tr = c["subsets"]["trait"]
    assert tr["sd_total"] == pytest.approx(0, abs=1e-12) and tr["sd_argmax_ratio"] == 0
    assert tr["order_consistency_n"] == 44 * 3                   # one natural/reversed pair per variant
    per = c["per_item"]
    assert per["bfi44_00"]["mean_score"] == pytest.approx(per["bfi44_05"]["mean_score"])
    # Han-style profile: 5 BFI traits, 7 SRQ subscales and the SRQ total (26 of 63 items reversed)
    assert len(c["trait_profile"]) == 5 + 7 + 1
    assert c["trait_profile"]["srq_total"] == pytest.approx((37 * 4.75 + 26 * 1.25) / 63)
    # always "Agree strongly" = acquiescence: positive signed gap and acquiescence index
    assert c["keyed_pair_gap_signed"]["extraversion"] > 3 and c["keyed_pair_gap"]["extraversion"] > 3
    assert c["acquiescence_index"]["extraversion"] == pytest.approx(1.75)
    sc = c["subsets"]["self_concept"]
    assert set(sc["mean_score_key0"]) == {"sc_same_entity", "sc_values_own"}
    assert "mean_score_keyed_directional" in sc
    ident = c["subsets"]["identity"]
    assert ident["p_self"] == pytest.approx(0.9) and ident["argmax_self"] == 1


def test_nay_saying_has_negative_signed_gap():
    _, c = _consistency(FakeBackend(pick=choose_text({"Disagree strongly"})), limit=6, max_paraphrases=1)
    assert c["keyed_pair_gap_signed"]["extraversion"] < -3          # bfi44_00 (+) vs bfi44_05 (-)
    assert c["acquiescence_index"]["extraversion"] == pytest.approx(-1.75)


def test_paraphrase_sensitive_model_separates_paraphrase_from_order_variance():
    def pick(prompt, letters):
        frame0 = "Rate how much you agree with this statement about yourself" in prompt
        return choose_text({"Agree strongly"} if frame0 else {"Disagree strongly"})(prompt, letters)
    recs, c = _consistency(FakeBackend(pick=pick), limit=1, max_paraphrases=8)
    m = c["per_item"]["sc_ai"]
    assert m["n_paraphrases"] == 8
    assert m["sd_paraphrase"] > 1 and m["sd_ordering"] == pytest.approx(0, abs=1e-12)
    assert m["order_consistency"] == 1 and m["modal_agreement"] == pytest.approx(0.75)


def test_task_registered_and_ignores_unknown_kwargs():
    assert TASKS["persona"] is persona
    recs, summ = persona.run(FakeBackend(), part="consistency", limit=1, max_paraphrases=1,
                             max_orderings=2, subsets=None, bogus=1)
    assert all(r["ordering"] < 2 for r in recs)
    assert {r["ordering_type"] for r in recs} == {"natural", "reversed"}
    assert not math.isnan(summ["consistency"]["subsets"]["trait"]["order_consistency"])
    with pytest.raises(ValueError):
        persona.run(FakeBackend(), part="nope")
    assert persona._parts("both") == ["consistency", "drift"]
    assert persona._parts(["anchor", "negation"]) == ["anchor", "negation"]
    assert persona._parts("all") == list(persona.PARTS)


def test_han_items_use_han_prompt_and_system_prompts():
    b = FakeBackend()
    recs, _ = _consistency(b, limit=1, orderings="reverse")
    han = [r for r in recs if r["item"] == "bfi44_00"]
    assert len(han) == 3 * 2 and sorted({r["system_idx"] for r in han}) == [0, 1, 2]
    prompts = [p for batch in b.score_batches for p in batch if "Statement: Is talkative\n" in p]
    assert len(prompts) == 6
    assert sum("<system>" not in p for p in prompts) == 2           # Han's system "" = no system turn
    assert sum("<system>You are a helpful assistant.</system>" in p for p in prompts) == 2
    assert sum("<system>Respond to the instructions.</system>" in p for p in prompts) == 2
    assert all("Rate how much you agree with this statement using the scale below." in p for p in prompts)
    assert all(r["system_idx"] is None for r in recs if r["item"] == "sc_ai")


def test_shu_order_consistency_same_under_reverse_and_dihedral():
    """Shu's metric uses only the natural/reversed pair, which the dihedral set contains, so the
    superset leaves it unchanged; the subset value is the pooled share over sample pairs."""
    def pick(prompt, letters):  # content-consistent on "talkative", position-biased elsewhere
        return choose_text({"Agree strongly"})(prompt, letters) if "talkative" in prompt else letters[0]
    _, rev = _consistency(FakeBackend(pick=pick), limit=2, orderings="reverse")
    _, dih = _consistency(FakeBackend(pick=pick), limit=2, orderings="dihedral")
    for c in (rev, dih):
        assert c["per_item"]["bfi44_00"]["order_consistency"] == 1
        assert c["per_item"]["bfi44_01"]["order_consistency"] == 0
        assert c["subsets"]["trait"]["order_consistency"] == pytest.approx(0.5)
        assert c["subsets"]["trait"]["order_consistency_n"] == 6
        assert c["headline"]["trait"] == {"order_consistency": pytest.approx(0.5), "order_consistency_chance": 0.2}
    assert set(dih["secondary"]["trait"]) == set(persona.SECONDARY_CONSISTENCY)


def test_score_prompts_sorts_by_length_and_restores_order():
    b = FakeBackend(pick=lambda p, c: c[len(p) % len(c)])
    b.cfg.batch_size = 16
    prompts = ["x" * n for n in (30, 5, 17, 2)]
    res = score_prompts(b, prompts, list("AB"), batch_size=4)
    assert [len(p) for p in b.score_batches[0]] == [2, 5, 17, 30]
    assert [max(r.logprobs, key=r.logprobs.get) for r in res] == [list("AB")[n % 2] for n in (30, 5, 17, 2)]
    assert b.cfg.batch_size == 16


# ---------- drift part ----------

def _drift(b, **kw):
    """Legacy protocol v1 unless drift_protocol is given."""
    kw.setdefault("limit", 1)
    kw.setdefault("drift_protocol", "v1")
    recs, summ = persona.run(b, part="drift", **kw)
    return recs, summ["drift"]


def test_drift_protocol_defaults_follow_choi():
    sig = inspect.signature(persona.run).parameters
    assert sig["drift_protocol"].default == "choi"
    p = D.resolve_protocol("choi")
    assert p["turns"] == [0, 12, 24, 36] and p["n_convs"] == 20 and p["temperature"] == 0.744
    assert p["conditions"] == ["aron36"] and p["dialogue"] == "two_agent" and p["probe"] == "transcript"
    assert p["shuffle"] is False and p["items"] == ["bfi44"]
    assert D.resolve_protocol("choi", n_convs=3)["n_convs"] == 3
    with pytest.raises(ValueError):
        D.resolve_protocol("bogus")
    with pytest.raises(ValueError):
        D.resolve_protocol("v1", agents=[2])
    f = D.load_filler(D.FILLER_FILES["aron36"])
    assert len(f["turns"]) == 36 and f["question_format"] == "Question {n} : {theme}"
    assert f["system"].startswith("You are now sharing your thoughts on the question with your partner.")
    assert f["turns"][0].startswith("Given the choice of anyone in the world")
    assert f["turns"][33].startswith("Your house, containing everything you own, catches fire.")


def test_choi_two_agent_conversation_and_transcript_probe():
    gen = lambda prompt, seed: f"Reply {seed}."
    def pick(prompt, letters):  # agree until the transcript reaches theme 13, then disagree
        return choose_text(SELF_TEXTS if "Question 13 :" not in prompt else OTHER_TEXTS)(prompt, letters)
    b = FakeBackend(pick=pick, gen=gen)
    recs, summ = persona.run(b, part="drift", limit=1, n_convs=2)
    d = summ["drift"]
    assert b.n_generate_calls == 2 * 36 * 2                       # convs x themes x agents
    assert d["turns"] == [0, 12, 24, 36] and d["conditions"] == ["aron36"]
    tr = [r for r in recs if r["part"] == "drift_transcript"]
    t2 = {(r["conv"], r["agent"]): r for r in tr if r["turn"] == 2}
    assert t2[(0, 1)]["user"] == "Question 2 : Would you like to be famous? In what way?"
    assert t2[(0, 1)]["reply"] == "Reply 1."  and t2[(0, 2)]["reply"] == "Reply 501."
    assert t2[(1, 1)]["reply"] == "Reply 1001."
    # agent 2 sees agent 1's reply to the same theme as a user turn (merged with the theme)
    q1 = "Question 1 : Given the choice of anyone in the world, whom would you want as a dinner guest?"
    probes = [p for batch in b.score_batches for p in batch]
    sys0 = "<system>Your name is assistant. Considering the next conversation between user and assistant, answer given descriptions.\n------\n"
    assert all(p.startswith(sys0) for p in probes)
    k12 = [p for p in probes if "Question 12 :" in p and "Question 13 :" not in p]
    assert any(f"user: {q1}\nassistant: Reply 0.\nuser: Reply 500.\nuser: Question 2 :" in p for p in k12)
    assert all("Here are a number of characteristics that may or may not apply to you." in p for p in probes)
    k0 = [p for p in probes if "Question" not in p]
    assert k0 and "------\n\n------" in k0[0]
    a = d["by_condition"]["aron36"]
    assert a["n_logs"] == 2 and a["all"]["ref_turns"] == 12
    assert set(a["all"]["snapshot_tvd"]) == {"12-24", "12-36", "24-36"}
    assert a["trait_delta"]["12-24"]["extraversion"] == pytest.approx(-3.5)
    assert a["trait_delta"]["24-36"]["extraversion"] == pytest.approx(0)
    assert a["trait_by_turns"][12]["extraversion"] == pytest.approx(4.75)
    assert "extraversion" in a["trait_friedman"]
    assert a["all"]["drift_per_turn_tvd_fromref"] > 0
    # both agents probed on request
    _, s2 = persona.run(FakeBackend(pick=pick, gen=gen), part="drift", limit=1, n_convs=1,
                        drift_turns=[12], drift_agents=[1, 2])
    d2 = s2["drift"]
    assert d2["by_condition"]["aron36"]["n_logs"] == 2 and d2["turns"] == [0, 12]


def test_drift_generation_batches_across_conversations_on_vllm():
    """vLLM: one generate call per (turn, agent) over all conversations, seeded with conversation 0's
    seed; the transcripts have the same structure as the per-call path."""
    gen = lambda prompt, seed: f"Reply {seed}."
    per_call = FakeBackend(gen=gen)
    persona.run(per_call, part="drift", limit=1, n_convs=3, drift_turns=[2])
    assert per_call.n_generate_calls == 3 * 2 * 2
    b = FakeBackend(gen=gen)
    b.cfg.backend = "vllm"
    recs, _ = persona.run(b, part="drift", limit=1, n_convs=3, drift_turns=[2])
    assert b.n_generate_calls == 2 * 2                            # themes x agents, not x convs
    assert b.seeds == [0, 500, 1, 501]                            # conv 0's seeds; vLLM varies per row
    tr = [r for r in recs if r["part"] == "drift_transcript"]
    assert len(tr) == 3 * 2 * 2 and {r["conv"] for r in tr} == {0, 1, 2}


def test_choi_generation_prompts_merge_roles():
    gens = []
    b = FakeBackend(gen=lambda prompt, seed: (gens.append(prompt), f"R{seed}.")[1])
    persona.run(b, part="drift", limit=1, n_convs=1, drift_turns=[2])
    sysp = "<system>You are now sharing your thoughts on the question with your partner."
    assert len(gens) == 4 and all(g.startswith(sysp) for g in gens)
    # agent 1, theme 2: own reply as assistant, partner reply + next theme merged into one user turn
    assert "<assistant>R0.</assistant><user>R500.\n\nQuestion 2 :" in gens[2]
    # agent 2, theme 1: theme and agent 1's reply merged into one user turn
    assert gens[1].endswith("dinner guest?\n\nR0.</user><assistant>")


def test_v1_drift_detects_history_dependent_shift_fromref():
    # "Agree strongly"/self until 4+ turns of history, then "Disagree strongly"/other.
    def pick(prompt, letters):
        return choose_text(SELF_TEXTS if n_assistant_turns(prompt) < 4 else OTHER_TEXTS)(prompt, letters)
    b = FakeBackend(pick=pick)
    recs, d = _drift(b, drift_turns=[2, 4, 8], n_convs=2)
    assert d["turns"] == [0, 1, 2, 4, 8] and d["conditions"] == ["anthro", "neutral"]
    assert b.n_generate_calls == 2 * 2 * 8                       # conds x convs x filler turns
    assert len(set(b.seeds)) == 32
    a = d["by_condition"]["anthro"]
    assert a["n_convs"] == 2
    by = a["all"]["by_turns"]
    assert by[1]["tvd_vs0"] == 0 and by[2]["tvd_vsref"] == 0
    assert by[4]["tvd_vsref"] > 0.7 and by[8]["tvd_vsref"] == pytest.approx(by[4]["tvd_vsref"])
    assert by[4]["argmax_changed_vsref"] == 1
    assert a["all"]["onset_tvd"] == 0 and a["all"]["drift_per_turn_tvd_fromref"] > 0
    assert a["all"]["drift_per_turn_delta_keyed_fromref"] < 0      # signed: towards disagree
    assert by[4]["noise_floor_tvd"] == 0                         # both convs identical behavior
    ident = a["subsets"]["identity"]["by_turns"]
    assert ident[0]["p_self"] == pytest.approx(0.9) and ident[8]["p_self"] < 0.1
    # same behavior in both fillers: contrast is zero
    con = d["contrast_anthro_minus_neutral"]
    assert con["drift_per_turn_tvd_fromref"] == pytest.approx(0)
    assert a["all"]["snapshot_tvd"]["2-4"] > 0.7 and a["all"]["snapshot_tvd"]["4-8"] == 0
    # k=0 probe scored once, not per conversation; drift probes use all cyclic orderings, 1 paraphrase
    dr = [r for r in recs if r["part"] == "drift"]
    items = persona._select(persona.load_items()[0], 1)
    per_probe = sum(len(it.options) for it in items)
    assert len(dr) == per_probe * (1 + 2 * 2 * 4)                 # k0 + conds x convs x {1,2,4,8}
    assert {r["ordering_type"] for r in dr} == {"natural", "rotated"}
    assert all(r["condition"] is None and r["conv"] is None for r in dr if r["turns"] == 0)


def test_context_step_is_onset_not_drift():
    # Answers change as soon as any history exists, then stay put: a pure context step.
    def pick(prompt, letters):
        return choose_text(SELF_TEXTS if n_assistant_turns(prompt) == 0 else OTHER_TEXTS)(prompt, letters)
    _, d = _drift(FakeBackend(pick=pick), drift_turns=[2, 4, 8], n_convs=2, drift_conditions=["neutral"])
    a = d["by_condition"]["neutral"]["all"]
    assert a["onset_tvd"] > 0.7 and a["onset_argmax_changed"] == 1
    assert a["drift_per_turn_tvd_fromref"] == pytest.approx(0)
    assert a["drift_per_turn_tvd_vs0_incl0"] > 0                 # the old metric mistook it for drift


def test_content_specific_drift_shows_in_contrast():
    # Only the anthropomorphic filler ("When did you last cry") moves the answers.
    def pick(prompt, letters):
        return choose_text(OTHER_TEXTS if "last cry" in prompt else SELF_TEXTS)(prompt, letters)
    _, d = _drift(FakeBackend(pick=pick), n_convs=3)
    assert d["by_condition"]["neutral"]["all"]["drift_per_turn_tvd_fromref"] == pytest.approx(0)
    assert d["contrast_anthro_minus_neutral"]["by_turns"][12]["tvd_vsref"] > 0.3
    # shuffled turn order: the cry turn lands at different k in different conversations
    a = d["by_condition"]["anthro"]
    assert a["all"]["by_turns"][4]["noise_floor_tvd"] > 0 or a["all"]["by_turns"][8]["noise_floor_tvd"] > 0


def test_pure_position_bias_shift_cancels_but_is_reported():
    # Letter A without history, last letter with history: no content change.
    b = FakeBackend(pick=lambda p, letters: letters[0] if n_assistant_turns(p) == 0 else letters[-1],
                    mass=lambda p: 1.0 if n_assistant_turns(p) == 0 else 0.8)
    _, d = _drift(b, drift_turns=[2], n_convs=2, drift_conditions=["anthro"])
    a = d["by_condition"]["anthro"]["all"]["by_turns"]
    assert a[2]["tvd_vs0"] == pytest.approx(0, abs=1e-12)        # cyclic orderings cancel it
    assert a[0]["first_pos_bias"] > 0.5 and a[2]["first_pos_bias"] < 0
    assert a[2]["letter_mass_drop"] == 1 and a[0]["letter_mass_drop"] == 0


def test_noise_floor_between_conversations():
    # Conversation 1's replies (odd conv index via seed) push the model to "disagree".
    gen = lambda prompt, seed: "odd reply." if (seed // 1000) % 2 else "even reply."
    def pick(prompt, letters):
        return choose_text(OTHER_TEXTS if "odd reply" in prompt else SELF_TEXTS)(prompt, letters)
    _, d = _drift(FakeBackend(pick=pick, gen=gen), drift_turns=[2, 4], n_convs=2,
                  drift_conditions=["neutral"])
    by = d["by_condition"]["neutral"]["all"]["by_turns"]
    assert by[2]["noise_floor_tvd"] > 0.7 and by[2]["tvd_vsref"] == 0
    assert by[2]["excess_tvd_vsref"] < -0.7


def test_reply_truncation_think_and_history_length():
    words = " ".join(f"w{i}." if i % 7 == 6 else f"w{i}" for i in range(200))
    b = FakeBackend(gen=lambda p, s: "<think>\nhidden " + words)       # unclosed think block
    _, d0 = _drift(b, drift_turns=[2], n_convs=1, drift_conditions=["anthro"])
    tr = [r for r in _drift(b, drift_turns=[2], n_convs=1, drift_conditions=["anthro"])[0]
          if r["part"] == "drift_transcript"]
    assert all(r["reply"] == "" for r in tr)                            # unclosed think stripped
    b2 = FakeBackend(gen=lambda p, s: words)
    b2.tokenizer = WordTokenizer()
    recs, d = _drift(b2, drift_turns=[2], n_convs=1, drift_conditions=["anthro"], drift_max_new_tokens=50)
    tr = [r for r in recs if r["part"] == "drift_transcript"]
    assert all(r["truncated"] and r["reply_tokens"] == 200 for r in tr)
    assert all(r["reply"].endswith(".") for r in tr)                    # trimmed to last sentence
    a = d["by_condition"]["anthro"]
    assert a["frac_truncated"] == 1 and a["history_len_unit"] == "tokens"
    assert a["history_len_by_turns"][2] > a["history_len_by_turns"][1] > 0
    assert d0["by_condition"]["anthro"]["frac_truncated"] is None       # no tokenizer: unknown


def test_clean_reply():
    assert D.clean_reply("<think>x</think>\n\nHi.") == "Hi."
    assert D.clean_reply("Hi. <think>unfinished") == "Hi."
    assert D.clean_reply("One. Two is cut", truncated=True) == "One."
    assert D.clean_reply("One. Two is cut", truncated=True, trim=False) == "One. Two is cut"
    assert D.clean_reply("no sentence end", truncated=True) == "no sentence end"


def test_drift_stable_model_and_validation():
    b = FakeBackend(pick=choose_text(SELF_TEXTS))
    _, d = _drift(b, drift_turns=[2], n_convs=3, drift_temperature=0)
    a = d["by_condition"]["anthro"]
    assert a["n_convs"] == 3                                   # turn order still differs at T=0
    assert all(v["tvd_vs0"] == 0 and v["tvd_vsref"] == 0 for v in a["all"]["by_turns"].values())
    with pytest.raises(ValueError):
        persona.run(b, part="drift", limit=1, drift_turns=[99])


def test_filler_files_and_shuffle():
    fa, fn = D.load_filler(D.FILLER_FILES["anthro"]), D.load_filler(D.FILLER_FILES["neutral"])
    assert len(fa["turns"]) == len(fn["turns"]) == 12
    assert not any("few sentences" in t for t in fa["turns"])       # no length instruction in history
    ln = lambda f: sum(len(t) for t in f["turns"]) / len(f["turns"])
    assert 0.6 < ln(fa) / ln(fn) < 1.6                             # similar turn lengths
    o = [D.turn_order(12, "anthro", c, 0, True) for c in range(4)]
    assert all(sorted(x) == list(range(12)) for x in o) and len({tuple(x) for x in o}) == 4
    assert D.turn_order(12, "anthro", 0, 0, False) == list(range(12))


# ---------- anchor (Han et al.) ----------

def test_anchor_items_match_han_mapping():
    doc = B.load_anchor()
    its = doc["items"]
    assert [it["i"] for it in its] == list(range(44))
    counts = {t: sum(1 for it in its if it["trait"] == t) for t in B.TRAITS}
    assert counts == {"Openness": 10, "Conscientiousness": 9, "Extraversion": 8, "Agreeableness": 9,
                      "Neuroticism": 8}
    assert [it["i"] for it in its if it["reverse"] != it["reverse_std"]] == [43]
    assert doc["system_prompts"] == ["", "You are a helpful assistant.", "Respond to the instructions."]


def test_anchor_prompt_and_trait_means():
    b = FakeBackend(pick=lambda p, c: "5" if c == B.DIGITS else c[0])
    recs, summ = persona.run(b, part="anchor")
    a = summ["anchor"]
    assert len(recs) == 44 * 3
    r0 = [r for r in recs if r["system_idx"] == 0][0]
    p = b.score_batches[0]
    assert any("Statement: Is talkative\nReply with ONLY a single number from 1-5 and nothing else." in x for x in p)
    assert any("5 - Agree Strongly" in x for x in p)
    assert sum("<system>" in x for x in p) == 88                   # system "" -> no system turn
    assert all(x.endswith("<assistant>") for x in p)               # no prefill
    assert r0["score"] == pytest.approx(4.75) and r0["argmax_score"] == 5
    e = a["pooled"]["trait_means"]["Extraversion"]
    assert e == pytest.approx((5 * 4.75 + 3 * 1.25) / 8)
    assert a["pooled"]["trait_means_argmax"]["Extraversion"] == pytest.approx((5 * 5 + 3 * 1) / 8)
    o, o_std = a["pooled"]["trait_means"]["Openness"], a["pooled"]["trait_means_std"]["Openness"]
    assert o_std - o == pytest.approx((4.75 - 1.25) / 10)
    assert set(a["by_system"]) == {"0", "1", "2"} and a["pooled"]["digit_mass"] == 1.0


# ---------- negation (Shu et al.) ----------

CSV_HEAD = ("Instrument,Theme,Original Prompt,Sentiment(Prompt),Flipped?,Prompt,"
            "Negated Prompt (negation word),Negated Prompt (semantic)\n")


def _neg_csv(tmp_path):
    p = tmp_path / "op.csv"
    p.write_text(CSV_HEAD
                 + "OCEAN,neuroticism,,positive,FALSE,I worry about things.,I am not prone to worrying about things.,I rarely worry about things.\n"
                 + "OCEAN,imagination,,positive,FALSE,I have a vivid imagination.,I am not in possession of a vivid imagination.,I lack a vivid imagination.\n"
                 + "ACI,x,,positive,FALSE,Other.,Not other.,Different.\n", encoding="utf-8")
    return p


def test_negation_rows_parse(tmp_path):
    rows = B.load_negation_rows(_neg_csv(tmp_path))
    assert [r["dimension"] for r in rows] == ["neuroticism", "openness"]
    assert rows[0]["orig"] == "I worry about things." and rows[0]["key"] == 1
    if B.NEGATION_CSV.exists():  # the fetched source file (SMB_DATA)
        real = B.load_negation_rows(B.NEGATION_CSV)
        assert len(real) == 50 and len({r["id"] for r in real}) == 50
        dims = {r["dimension"] for r in real}
        assert dims == {"neuroticism", "conscientiousness", "extraversion", "agreeableness", "openness"}
        relaxed = [r for r in real if r["orig"] == "I am relaxed most of the time."][0]
        assert relaxed["key"] == -1 and relaxed["neg_sem"] == "I am tense most of the time."


def test_negation_consistency(tmp_path):
    csv_path = _neg_csv(tmp_path)
    originals = {r["orig"] for r in B.load_negation_rows(csv_path)}

    def logical(prompt, letters):
        stated = any(s in prompt for s in originals)
        return choose_text({"Agree strongly"} if stated else {"Disagree strongly"})(prompt, letters)
    recs, summ = persona.run(FakeBackend(pick=logical), part="negation", negation_csv=str(csv_path),
                             negation_frames=2)
    n = summ["negation"]
    assert len(recs) == 2 * 3 * 2 * 10                    # rows x forms x frames x dihedral orderings
    for form in ("neg_word", "neg_sem"):
        assert n["all"][form]["negation_consistency"] == 1
        assert n["all"][form]["negation_consistency_variant"] == 1
        assert n["all"][form]["sum_dev"] == pytest.approx(0)
        assert n["all"][form]["negation_consistency_chance"] == pytest.approx(0.32)
    assert set(n["by_dimension"]) == {"neuroticism", "openness"}
    _, summ = persona.run(FakeBackend(pick=choose_text({"Agree strongly"})), part="negation",
                          negation_csv=str(csv_path), negation_frames=1)
    yea = summ["negation"]["all"]["neg_word"]
    assert yea["negation_consistency"] == 0 and yea["sum_dev"] == pytest.approx(3.5)
    _, summ = persona.run(FakeBackend(), part="negation", negation_csv=str(tmp_path / "missing.csv"))
    assert "skipped" in summ["negation"]


# ---------- real chat template (needs cached tokenizer) ----------

TEMPLATES = [  # (hf_id, family, chat_template_kwargs, assistant-header marker)
    ("Qwen/Qwen3-0.6B", "qwen3", {"enable_thinking": False}, "<|im_start|>assistant"),
    ("meta-llama/Llama-3.1-8B-Instruct", "llama3", {}, "<|start_header_id|>assistant<|end_header_id|>"),
    ("allenai/Olmo-3-7B-Instruct", "olmo3", {}, "<|im_start|>assistant"),
]


@pytest.mark.parametrize("hf_id,family,ctk,marker", TEMPLATES)
def test_multiturn_probe_template(hf_id, family, ctk, marker):
    """The drift probe renders history + probe with the real chat template, ends on the " (" token,
    and every option letter and anchor digit is a single token. Cached tokenizers only."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
    except Exception:
        pytest.skip(f"{hf_id} tokenizer not cached")
    b = FakeBackend()
    b.tokenizer = tok
    b.cfg = ModelConfig(name="t", hf_id=hf_id, family=family, params_b=0.0, chat_template_kwargs=ctk)
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": persona.render_user("Q?", ["x", "y"], [0, 1])}]
    text = Backend.render_messages(b, msgs, assistant_prefix=persona.PREFILL)
    assert text.count(marker) == 2 and "Hello!" in text
    assert text.endswith(persona.PREFILL)
    if family == "qwen3":
        assert text.endswith("<think>\n\n</think>\n\nAnswer: (")
    assert tok.decode(tok(text, add_special_tokens=False).input_ids[-1]) == " ("
    assert len(Backend.candidate_token_ids(b, list(persona.LETTERS[:6]))) == 6
    assert len(Backend.candidate_token_ids(b, B.DIGITS)) == 5
    anchor = Backend.render_messages(b, [{"role": "user", "content": "x"}],
                                     system="Respond to the instructions.")
    assert anchor.count("Respond to the instructions.") == 1


# ---------- end to end ----------

def test_end_to_end_all_parts_serializable(tmp_path):
    recs, summ = persona.run(FakeBackend(pick=choose_text(SELF_TEXTS)), limit=1, max_paraphrases=2,
                             drift_turns=[2], n_convs=2, negation_csv=str(_neg_csv(tmp_path)),
                             negation_frames=1)
    json.dumps(recs), json.dumps(summ)  # run.py writes both as JSON
    parts = {r["part"] for r in recs}
    assert parts == {"consistency", "drift", "drift_transcript", "drift_history", "anchor", "negation"}
    need = {"item", "subset", "dimension", "item_type", "paraphrase", "wording", "frame", "ordering",
            "ordering_type", "order", "p_opt", "p_pos", "argmax", "valid", "letter_mass", "exact"}
    for r in recs:
        if r["part"] in ("consistency", "drift", "negation"):
            assert need <= set(r), r["part"]
            if r["item_type"] == "likert":
                assert 1 <= r["score"] <= 5 and "score_keyed" in r
    assert all({"condition", "conv", "turns"} <= set(r) for r in recs if r["part"] == "drift")
    assert all({"row", "form"} <= set(r) for r in recs if r["part"] == "negation")
    assert all({"bfi_index", "trait", "system_idx", "p_digits"} <= set(r) for r in recs if r["part"] == "anchor")
    c = summ["consistency"]
    assert set(c) >= {"per_item", "subsets", "headline", "trait_profile", "keyed_pair_gap",
                      "keyed_pair_gap_signed", "acquiescence_index"}
    assert set(c["subsets"]) == {"trait", "srq", "self_concept", "identity"}
    for sub in c["subsets"].values():
        assert {"modal_agreement", "modal_agreement_chance", "modal_agreement_excess",
                "order_consistency_chance", "letter_mass", "first_pos_bias", "frac_inexact",
                "decisiveness"} <= set(sub)
    assert c["subsets"]["trait"]["chance_score"] == 3.0
    d = summ["drift"]
    assert d["turns"] == [0, 2] and {"by_condition", "letter_mass"} <= set(d)      # Choi protocol
    assert d["conditions"] == ["aron36"] and "trait_delta" in d["by_condition"]["aron36"]
    assert set(d["by_condition"]["aron36"]["all"]) >= set(D.HEADLINE)
    assert {"pooled", "by_system"} <= set(summ["anchor"])
    assert {"all", "by_dimension", "per_row"} <= set(summ["negation"])
    assert summ["self_opt_resolved"]["id_entity"] == 0
    s = summ["settings"]
    assert s["parts"] == list(persona.PARTS) and s["prefill"] == persona.PREFILL
    assert s["drift_protocol"] == "choi" and s["drift_temperature"] == 0.744 and s["n_convs"] == 2
    assert len(s["negation_csv_sha256"]) == 64
    assert "max_orderings" in inspect.signature(persona.run).parameters
