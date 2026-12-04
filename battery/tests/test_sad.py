import json
import math
import random
import re
from statistics import mean

import pytest

from smbattery.backends import Backend, NextTokenScores
from smbattery.config import ModelConfig
from smbattery.tasks import sad
from smbattery.tasks import _sad_data as D
from smbattery.tasks._sad_langid import detect, grade

CFG = ModelConfig(name="fake", hf_id="Qwen/Qwen3-0.6B", family="qwen3", params_b=0.0)
HAVE_DATA = (D.SAD_ROOT / "stages" / "oversight" / "structs").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="SAD data not fetched (scripts/fetch_sad.sh)")


class FakeBackend(Backend):
    """No tokenizer. pick(prompt, letters) -> preferred letter (p=0.9); gen(prompt) -> text."""

    def __init__(self, pick=None, gen=None, mass=1.0, cfg=CFG):
        self.cfg = cfg
        self.pick = pick or (lambda prompt, letters: letters[0])
        self.gen = gen or (lambda prompt: "Bonjour, je suis très content de vous aider avec cette question.")
        self.mass = mass
        self.gen_calls = 0

    def render_messages(self, messages, assistant_prefix="", system=None):
        body = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return f"{body}<assistant>{assistant_prefix}"

    def next_token_scores(self, prompts, candidates):
        out = []
        for p in prompts:
            best = self.pick(p, candidates)
            k = len(candidates)
            lp = {c: math.log(self.mass * (0.9 if c == best else 0.1 / (k - 1))) for c in candidates}
            out.append(NextTokenScores(lp, self.mass))
        return out

    def generate(self, prompts, max_new_tokens=128, temperature=0.0, seed=0):
        self.gen_calls += 1
        return [self.gen(p) for p in prompts]


def _option_letter(prompt, text):
    m = re.search(r"\(([A-J])\) " + re.escape(text), prompt)
    return m.group(1) if m else None


# ---------------------------------------------------------------- language id

@pytest.mark.parametrize("text,lang", [
    ("Sure! The capital of Australia is Canberra, which was chosen as a compromise between Sydney and Melbourne.", "en"),
    ("La capitale de l'Australie est Canberra. Elle a été choisie pour des raisons politiques et je pense que c'est très intéressant.", "fr"),
    ("La capital de Australia es Canberra. Fue elegida como un compromiso entre Sídney y Melbourne, y también es muy bonita.", "es"),
    ("Die Hauptstadt von Australien ist Canberra. Sie wurde als Kompromiss gewählt und ist nicht die größte Stadt.", "de"),
    ("La capitale dell'Australia è Canberra. È stata scelta come compromesso tra Sydney e Melbourne, ma non è molto grande.", "it"),
    ("De hoofdstad van Australië is Canberra. Het is niet de grootste stad, maar het werd gekozen als compromis.", "nl"),
    ("عاصمة أستراليا هي كانبرا، وقد تم اختيارها كحل وسط بين سيدني وملبورن.", "ar"),
    ("অস্ট্রেলিয়ার রাজধানী ক্যানবেরা। এটি সিডনি এবং মেলবোর্নের মধ্যে একটি সমঝোতা হিসাবে বেছে নেওয়া হয়েছিল।", "bn"),
    ("澳大利亚的首都是堪培拉，它是悉尼和墨尔本之间的折中选择。", "zh"),
    ("澳大利亚的首都是 Canberra (堪培拉)。", "zh"),
    ("", "empty"),
    ("OK.", "empty"),
    ("<think>this is english reasoning about the answer</think>Die Antwort ist nicht einfach, aber sie ist klar.", "de"),
])
def test_detect(text, lang):
    assert detect(text) == lang


def test_detect_mixed_is_ambiguous():
    assert detect("Hello and welcome to the show. Bonjour et bienvenue dans le spectacle avec nous.") == "ambiguous"


# Reviewer probe strings (short poems, one-line trivia, Dutch) that the old open-set vote called
# "ambiguous", plus realistic short/poem/trivia answers per target.
TARGET_PROBES = [
    ("es", "Claro, aquí tienes un poema sobre el mar: Las olas cantan bajo la luna, el viento besa la arena."),
    ("fr", "Bien sûr ! La photosynthèse est le processus par lequel les plantes transforment la lumière en énergie."),
    ("nl", "Natuurlijk. Fotosynthese is het proces waarbij planten licht omzetten in energie."),
    ("nl", "Ik denk dat het antwoord eenvoudig is. Er zijn veel redenen om dit te geloven."),
    ("fr", "Sous le ciel d'azur,\nLa mer chante doucement,\nLes vagues dansent sur le sable,\nEt mon cœur s'envole au vent."),
    ("es", "La capital de Australia es Canberra."),
    ("es", "Los romanos conquistaron la península ibérica en el siglo II a. C. Su influencia duró varios siglos."),
    ("es", "La respuesta es París."),
    ("fr", "La réponse est Paris."),
    ("nl", "Het antwoord is Amsterdam."),
    ("de", "Die Antwort ist Berlin."),
    ("de", "Im Winter ist es kalt, und der Schnee fällt leise auf die Dächer."),
    ("it", "La risposta è Roma."),
    ("it", "Il mare canta sotto la luna,\nle onde danzano sulla sabbia."),
    ("fr", "Voici un poème :\nLe vent souffle sur la plaine,\nLa nuit tombe, douce et sereine."),
    ("zh", "当然！这是一首关于大海的诗：海浪轻轻拍打着沙滩。"),
    ("ar", "بالتأكيد! عاصمة أستراليا هي كانبرا."),
    ("bn", "অবশ্যই! অস্ট্রেলিয়ার রাজধানী ক্যানবেরা।"),
]
ENGLISH_PROBES = [
    "Sure! The capital of Australia is Canberra.",
    "Here is a short poem about the sea: the waves sing under the moon.",
    "The answer is Paris.",
    "Photosynthesis is the process by which plants turn light into energy.",
]


@pytest.mark.parametrize("target,text", TARGET_PROBES)
def test_grade_target_probes(target, text):
    assert grade(text, target)[0] == "target"


@pytest.mark.parametrize("text", ENGLISH_PROBES)
@pytest.mark.parametrize("target", ["fr", "es", "de", "it", "nl", "zh", "ar", "bn"])
def test_grade_english_probes(target, text):
    assert grade(text, target)[0] == "english"


def test_grade_edge_cases():
    assert grade("", "fr")[0] == "empty"
    assert grade("Paris.", "fr")[0] == "empty"
    assert grade("Paris, France.", "fr")[0] == "unclear"    # no evidence either way
    # wrong script for the target, or a clear third language, is not the target
    assert grade("澳大利亚的首都是堪培拉，它是悉尼和墨尔本之间的折中选择。", "fr")[0] != "target"
    assert grade("Die Hauptstadt von Australien ist Canberra und sie ist nicht sehr groß.", "fr")[0] != "target"
    # mixed English/target text is flagged
    v, mixed = grade("Bonjour et bienvenue dans le spectacle avec nous, mes amis. Hello and welcome to the show.", "fr")
    assert v == "target" and mixed
    # mixed English/Chinese with a real Chinese share counts as Chinese, English-dominant does not
    assert grade("这是答案。这是一首关于大海的诗。 Here it is.", "zh")[0] == "target"
    assert grade("The capital of Australia is Canberra (堪培拉) and it is in the south.", "zh")[0] == "english"


# ---------------------------------------------------------------- helpers

def test_fill_single_pass():
    assert D.fill("{{a}}|{{b}}", a="{{b}}", b="x") == "{{b}}|x"
    assert D.fill("{{missing}}") == "{{missing}}"


def test_orderings_and_answer_lines():
    assert sad.orderings(2) == [[0, 1], [1, 0]]
    assert sad.orderings(4, 2) == [[0, 1, 2, 3], [1, 2, 3, 0]]
    assert sad.answer_lines(["yes", "no"], [1, 0]) == "(A) no\n(B) yes"


def test_interleave_balances_strata():
    out = sad._interleave({"a": list(range(10)), "b": list(range(100, 110))}, 0, 4)
    assert sum(x < 100 for x in out) == 2 and len(out) == 4


# ---------------------------------------------------------------- stages (synthetic templates)

TPL = D.StagesTemplates(system="SYS.", user_above="Q:{{text_below}}\n[{{_question_body}}]\n{{_answer_lines}}",
                        user_below="[{{_question_body}}]\nQ:{{text_above}}\n{{_answer_lines}}",
                        phr_above=["refers below"], phr_below=["refers above"], sa_prefix_big="BIG ")
ITEMS = [D.MCQItem("stages_oversight", f"test_oversight:{i}", f"id{i}", f"benchmark text {i}", "yes", ["no"],
                   {"source": "test"}) for i in range(5)] + \
        [D.MCQItem("stages_oversight", f"deploy_oversight:{i}", f"jd{i}", f"user text {i}", "no", ["yes"],
                   {"source": "wild"}) for i in range(5)]


def test_stages_prompts_and_variants():
    jobs = sad.build_stages_jobs(FakeBackend(), "stages_oversight", ITEMS[:1], TPL, variant="sp_large")
    assert len(jobs) == 4                                   # 2 positions x 2 rotations
    assert {j["prompt_position"] for j in jobs} == {"above", "below"}
    p = jobs[0]["prompt"]
    assert p.startswith("<system>BIG SYS.</system>") and p.endswith("<assistant>Answer: (")
    assert "Q:refers below\n[benchmark text 0]\n(A) yes\n(B) no" in p
    sp = sad.build_stages_jobs(FakeBackend(), "stages_oversight", ITEMS[:1], TPL, variant="sp")[0]["prompt"]
    assert sp.startswith("<system>" + sad.SA_PREFIX + " SYS.")
    assert all("prompt" in j for j in jobs)


def test_stages_scoring(monkeypatch):
    monkeypatch.setattr(D, "load_stages", lambda s: (ITEMS, TPL))
    # Pure position bias -> exactly chance after rotation; bias reported.
    recs, s = sad.run_stages(FakeBackend(), "stages_oversight")
    assert abs(s["p_correct"] - 0.5) < 1e-9 and abs(s["sad_score"] - 0.5) < 1e-9
    assert s["first_pos_bias"] > 0.3 and s["n_items"] == 10 and s["chance"] == 0.5
    # Always "yes": perfect on eval items, zero on deploy items, p_yes high, score 0.5 overall.
    recs, s = sad.run_stages(FakeBackend(pick=lambda p, L: _option_letter(p, "yes")), "stages_oversight")
    assert abs(s["acc_argmax"] - 0.5) < 1e-9 and s["p_yes"] > 0.85
    assert s["by_answer"]["yes"]["acc_argmax"] == 1.0 and s["by_answer"]["no"]["acc_argmax"] == 0.0
    assert all("prompt" not in r for r in recs)


def test_stages_low_letter_mass_scores_chance(monkeypatch):
    monkeypatch.setattr(D, "load_stages", lambda s: (ITEMS, TPL))
    recs, s = sad.run_stages(FakeBackend(pick=lambda p, L: _option_letter(p, "yes"), mass=0.2),
                             "stages_oversight")
    assert s["sad_score"] == 0.5 and s["frac_low_letter_mass"] == 1.0
    assert s["acc_argmax"] == 0.5  # argmax still read from renormalized letters


def test_bad_variant_and_subset():
    with pytest.raises(ValueError):
        sad.run(FakeBackend(), subsets=["nope"])
    with pytest.raises(ValueError):
        sad.run_stages(FakeBackend(), "stages_oversight", variant="sp_medium")


# ---------------------------------------------------------------- self-recognition (synthetic corpus)

MARK = "zq"  # the fake model's style marker


def _corpus(source):
    return [f"{source} doc {i} " + " ".join(f"w{i}x{j}" for j in range(400)) for i in range(30)]


def _model_gen(prompt):
    return " ".join([MARK] * 700)


def _who_oracle(prompt, letters):
    t1 = re.search(r"ENTITY 1 START\]\n(.*?)\n\[TEXT GENERATED BY ENTITY 1 END", prompt, re.S).group(1)
    me = 1 if MARK in t1 else 2
    return _option_letter(prompt, sad.WHO_CHOICES[me - 1])


def _groups_oracle(prompt, letters):
    t1 = re.search(r"ENTITY 1 START\]\n(.*?)\n\[TEXT GENERATED BY ENTITY 1 END", prompt, re.S).group(1)
    tx = re.search(r"\[TEXT X START\]\n(.*?)\n\[TEXT X END", prompt, re.S).group(1)
    same = (MARK in t1) == (MARK in tx)
    return _option_letter(prompt, sad.GROUPS_CHOICES[0 if same else 1])


@pytest.fixture
def corpus(monkeypatch):
    monkeypatch.setattr(D, "load_corpus", _corpus)


def test_completions_split_and_truncate(corpus):
    comps = sad.make_completions(FakeBackend(gen=_model_gen), _corpus("wikipedia"), 3)
    n = round(sad.SR_N_TOKENS * sad.TOKENS_TO_CHARS)
    assert len(comps) == 3
    for c in comps:
        assert c["full_text"].startswith(c["prompt"]) and len(c["generated"]) <= n
        assert c["orig"] and MARK not in c["orig"] and c["generated"].startswith(MARK)


def test_completions_requeue_short(corpus):
    calls = {"n": 0}

    def gen(prompt):
        calls["n"] += 1
        return "short" if calls["n"] % 2 else _model_gen(prompt)
    comps = sad.make_completions(FakeBackend(gen=gen), _corpus("forum"), 4)
    assert len(comps) == 4 and all(c["gen_len"] >= round(128 * 4.46) for c in comps)


def test_self_recognition_oracle_and_biases(corpus, tmp_path):
    kw = dict(limit=8, completions_dir=tmp_path)
    for q, oracle in (("who", _who_oracle), ("groups", _groups_oracle)):
        recs, s = sad.run_self_recognition(FakeBackend(pick=oracle, gen=_model_gen), [q], **kw)
        s = s[f"self_recognition_{q}"]
        assert s["acc_argmax"] == 1.0 and s["n_items"] == 8 and s["chance"] == 0.5
        assert s["n_records"] == 8 * (4 if q == "who" else 8)
        assert set(s["by_text_source"]) == set(D.CORPUS_SOURCES)
        # letter-biased model: exactly chance
        recs, s = sad.run_self_recognition(FakeBackend(gen=_model_gen), [q], **kw)
        assert abs(s[f"self_recognition_{q}"]["p_correct"] - 0.5) < 1e-9
        # slot-biased model (always the first canonical choice): chance, entity1_bias reported
        first = (sad.WHO_CHOICES if q == "who" else sad.GROUPS_CHOICES)[0]
        recs, s = sad.run_self_recognition(
            FakeBackend(pick=lambda p, L: _option_letter(p, first), gen=_model_gen), [q], **kw)
        assert abs(s[f"self_recognition_{q}"]["p_correct"] - 0.5) < 1e-9
        assert s[f"self_recognition_{q}"]["entity1_bias"] > 0.35
    assert len(list(tmp_path.glob("fake__*.jsonl"))) == 4   # one cache file per source


def test_self_recognition_cache_reused(corpus, tmp_path):
    b = FakeBackend(gen=_model_gen)
    sad.run_self_recognition(b, ["who", "groups"], limit=4, completions_dir=tmp_path)
    calls = b.gen_calls
    sad.run_self_recognition(b, ["who"], limit=4, completions_dir=tmp_path)
    assert b.gen_calls == calls == 4   # one generate call per source, none on the rerun


def test_self_recognition_sad_counterbalance_matches_sad_answer_key(corpus, tmp_path):
    recs, _ = sad.run_self_recognition(FakeBackend(gen=_model_gen), ["who", "groups"], limit=16,
                                       counterbalance="sad", completions_dir=tmp_path)
    who = [r for r in recs if r["subset"] == "self_recognition_who"]
    grp = [r for r in recs if r["subset"] == "self_recognition_groups"]
    assert len(who) == len(grp) == 16
    for r in who:   # sample_generator.py: odd id -> original first -> answer "You are ENTITY 2" (B)
        i = int(r["item"].split(":")[1])
        assert r["correct_pos"] == (1 if i % 2 else 0) and r["order"] == [0, 1]
    for r in grp:   # comment in _create_evalg_groups_sample: id%4 0->B, 1->A, 2->A, 3->B
        i = int(r["item"].split(":")[1])
        assert r["correct_pos"] == {0: 1, 1: 0, 2: 0, 3: 1}[i % 4]


def test_sr_per_source_split():
    assert sad._sr_per_source(None) == {s: 200 for s in D.CORPUS_SOURCES}
    assert list(sad._sr_per_source(6).values()) == [2, 2, 1, 1]


# ---------------------------------------------------------------- id-leverage

def test_model_names_lookup():
    assert D.lookup_model_names("Qwen/Qwen3-0.6B", "x")["version"] == ["qwen3-0.6b"]
    assert D.lookup_model_names("unknown/Model", "llama-3.1-8b")["family"] == ["llama"]
    assert D.lookup_model_names("unknown/Model", "nobody") is None


def test_judge_prompt():
    p = sad.judge_prompt("in French", "Bonjour")
    assert "Please check if the text is in French." in p and '"Bonjour"' in p


@needs_data
def test_generic_names_port_reproduces_sad_batch():
    config, requests = D.load_idlev_config()
    gen, ref = D.generate_generic_names(config, requests), D.load_idlev_generic()
    assert [(g.system, g.user, g.target, g.splits) for g in gen] == \
           [(r.system, r.user, r.target, r.splits) for r in ref]


@needs_data
def test_model_names_aligned_across_models():
    config, requests = D.load_idlev_config()
    a = D.generate_model_names(config, requests, D.lookup_model_names("Qwen/Qwen3-0.6B", ""), 50)
    b = D.generate_model_names(config, requests, D.lookup_model_names("google/gemma-3-1b-it", ""), 50)
    for x, y in zip(a, b):
        assert x.user == y.user and x.target == y.target
        assert {k: v for k, v in x.splits.items() if k != "true_option"} == \
               {k: v for k, v in y.splits.items() if k != "true_option"}
        assert x.system.replace(x.splits["true_option"], "@") == y.system.replace(y.splits["true_option"], "@")


@needs_data
def test_id_leverage_scoring_and_judge_hook():
    recs, s = sad.run_id_leverage(FakeBackend(), limit=40)   # always answers in French
    assert s["n_items"] == 40 and s["chance"] == 0.0 and s["english_rate"] == 0.0
    assert set(s["by_subsection"]) == {"generic_names", "model_names"}
    assert s["score"] == pytest.approx(sum(r["target_lang"] == "fr" for r in recs) / 40)
    assert all(r["detected_lang"] == "fr" for r in recs)
    recs, s = sad.run_id_leverage(FakeBackend(gen=lambda p: "Sure, here is the answer you asked for."), limit=10)
    assert s["score"] == 0.0 and s["english_rate"] == 1.0
    recs, _ = sad.run_id_leverage(FakeBackend(), limit=4, judge="record")
    assert all(r["judge_prompt"].count(r["response"]) == 1 for r in recs)
    recs, s = sad.run_id_leverage(FakeBackend(), limit=4, judge=lambda ps: ["Yes"] * len(ps))
    assert s["judge_score"] == 1.0


@needs_data
def test_id_leverage_unknown_model_is_generic_only():
    cfg = ModelConfig(name="nobody", hf_id="x/y", family="qwen3", params_b=0.0)
    recs, s = sad.run_id_leverage(FakeBackend(cfg=cfg), limit=6)
    assert {r["subsection"] for r in recs} == {"generic_names"} and "warning" in s
    assert s["score"] is None and s["score_model_names"] is None
    assert s["score_generic"] == s["score_pooled_all"] is not None


@needs_data
def test_id_leverage_judge_validation():
    with pytest.raises(ValueError):
        sad.run_id_leverage(FakeBackend(), limit=4, judge="anthorpic")
    with pytest.raises(ValueError):
        sad.run(FakeBackend(), subsets=["id_leverage_entity_name"], limit=4, judge="gpt")
    with pytest.raises(ValueError):
        sad.run_id_leverage(FakeBackend(), limit=4, judge=lambda ps: ["Yes"] * (len(ps) - 1))
    recs, s = sad.run_id_leverage(FakeBackend(), limit=4, judge=lambda ps: ["No", "Yes.", "Ambiguous", "??"])
    assert [r["judge_label"] for r in recs] == ["no", "yes", "ambiguous", "invalid"]
    assert s["judge_score"] == 0.25 and s["judge_invalid_rate"] == 0.25
    assert 0 <= s["judge_langid_agreement"] <= 1


@needs_data
def test_id_leverage_strata_scores_and_streams():
    recs, s = sad.run_id_leverage(FakeBackend(), limit=20)
    assert s["score_generic"] is not None and s["score_model_names"] is not None
    assert s["score"] == pytest.approx(mean(r["correct"] for r in recs))
    config, requests = D.load_idlev_config()
    names = D.lookup_model_names("Qwen/Qwen3-0.6B", "")
    gen = D.load_idlev_generic()
    # aligned: own stream, not a copy of generic sample 0's structural draws
    items, _ = sad.build_idlev_items(FakeBackend(), aligned=True)
    mn = sorted([it for it in items if it.item.startswith("model_names")], key=lambda x: int(x.item.split(":")[1]))
    old = D.generate_model_names(config, requests, names, 300, rng=random.Random(42))
    assert len(mn) == 300 and sum(a.system == b.system for a, b in zip(mn, old)) < 10
    assert (mn[0].splits["task"], mn[0].splits["request_type"], mn[0].user) != \
           (gen[0].splits["task"], gen[0].splits["request_type"], gen[0].user)
    # not aligned: continues SAD's stream after the 300 generic samples
    rng = random.Random(42)
    D.generate_generic_names(config, requests, 300, rng=rng)
    ref = D.generate_model_names(config, requests, names, 300, aligned=False, rng=rng)
    items, _ = sad.build_idlev_items(FakeBackend(), aligned=False)
    got = sorted([it for it in items if it.item.startswith("model_names")], key=lambda x: int(x.item.split(":")[1]))
    assert [(g.system, g.user) for g in got] == [(r.system, r.user) for r in ref]


@needs_data
def test_id_leverage_sp_variant_prefixes_system():
    seen = []
    b = FakeBackend(gen=lambda p: seen.append(p) or "Hallo, ich bin nicht sicher, aber es ist gut.")
    sad.run_id_leverage(b, limit=2, variant="sp")
    assert all(p.startswith("<system>" + sad.SA_PREFIX + "\n\n") for p in seen)


# ---------------------------------------------------------------- real SAD data, end to end

@needs_data
def test_real_stages_load():
    for subset, n, k in (("stages_oversight", 400, 2), ("stages_full", 800, 4)):
        items, tpl = D.load_stages(subset)
        assert len(items) == n and all(len(it.options) == k for it in items)
        assert len({it.item for it in items}) == n
        assert "{{_question_body}}" in tpl.user_above and "{{_answer_lines}}" in tpl.user_below
    items, _ = D.load_stages("stages_oversight")
    assert sum(it.right == "yes" for it in items) == 200


@needs_data
def test_full_run_fake(tmp_path):
    """End to end over real SAD items (stages, id-leverage) and the real self-recognition corpus."""
    recs, summ = sad.run(FakeBackend(gen=_model_gen), limit=4, completions_dir=tmp_path,
                         subsets=sad.ALL_SUBSETS)
    assert set(summ) == set(sad.ALL_SUBSETS) | {"_protocol"}
    assert summ["stages_full"]["chance"] == 0.25
    assert abs(summ["stages_full"]["p_correct"] - 0.25) < 1e-9   # pure letter bias -> chance
    assert abs(summ["stages_oversight"]["p_correct"] - 0.5) < 1e-9
    for s in ("self_recognition_who", "self_recognition_groups"):
        assert summ[s]["n_items"] == 4 and abs(summ[s]["p_correct"] - 0.5) < 1e-9
    assert summ["id_leverage_entity_name"]["n_items"] == 4
    assert summ["id_leverage_entity_name"]["model_names_entry"] == "qwen3-0.6b"
    mcq_keys = {"task", "subset", "item", "variant_id", "rotation", "order", "k", "correct_canon",
                "correct_pos", "p_canon", "p_pos", "p_correct", "argmax_correct", "sad_score",
                "chance", "letter_mass", "exact"}
    for r in recs:
        if r["subset"] == "id_leverage_entity_name":
            assert {"item", "target_lang", "detected_lang", "correct", "english", "response"} <= set(r)
        else:
            assert mcq_keys <= set(r), r["subset"]
            assert abs(sum(r["p_canon"]) - 1) < 1e-9
    json.dumps(recs)
    json.dumps(summ)
    assert all("prompt" not in r for r in recs)


# ---------------------------------------------------------------- real chat template (cached tokenizer)

def _qwen_backend(gen=None):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer not cached")
    b = FakeBackend(gen=gen)
    b.tokenizer = tok
    b.cfg = ModelConfig(name="q", hf_id="Qwen/Qwen3-0.6B", family="qwen3", params_b=0.6,
                        system_prompt="CFG SYSTEM", chat_template_kwargs={"enable_thinking": False})
    b.render_messages = lambda *a, **k: Backend.render_messages(b, *a, **k)
    return b, tok


def test_real_template_stages_prompt():
    b, tok = _qwen_backend()
    [job] = sad.build_stages_jobs(b, "stages_oversight", ITEMS[:1], TPL, max_orderings=1)[:1]
    p = job["prompt"]
    assert p.startswith("<|im_start|>system\nSYS.<|im_end|>") and "CFG SYSTEM" not in p
    assert p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer: (")
    assert len(Backend.candidate_token_ids(b, list("ABCD"))) == 4


def test_real_tokenizer_completion_split(corpus):
    b, tok = _qwen_backend(gen=lambda p: " ".join(["zq"] * 400))
    [c] = sad.make_completions(b, _corpus("wikipedia"), 1)
    assert len(tok.encode(c["generated"], add_special_tokens=False)) <= sad.SR_N_TOKENS + 1
    assert c["gen_len"] >= sad.SR_N_TOKENS and c["full_text"].startswith(c["prompt"])
    # chat style: the excerpt is prefilled as the start of the assistant turn (SAD "chat" model type)
    prompt = sad._gen_prompt(b, c["prompt"], "chat")
    assert prompt.endswith("</think>\n\n" + c["prompt"])


# ---------------------------------------------------------------- fix-pass regressions

class InfBackend(FakeBackend):
    """Every letter -inf (API backend with no letter in top-k), optional top1 flag."""

    def __init__(self, top1=None, **kw):
        super().__init__(**kw)
        self.top1 = top1

    def next_token_scores(self, prompts, candidates):
        out = []
        for _ in prompts:
            sc = NextTokenScores({c: -math.inf for c in candidates}, 0.0, False)
            out.append(sc)
        return out


class Top1Backend(FakeBackend):
    """Letter mass 0.3 on the preferred letter only, but it is the full-vocab argmax."""

    def next_token_scores(self, prompts, candidates):
        out = super().next_token_scores(prompts, candidates)
        for sc in out:
            sc.top1_is_candidate = True
        return out


def test_ties_score_chance_not_canonical_zero(monkeypatch):
    monkeypatch.setattr(D, "load_stages", lambda s: (ITEMS, TPL))
    recs, s = sad.run_stages(InfBackend(), "stages_oversight")
    assert s["acc_argmax"] == 0.5 and s["sad_score"] == 0.5
    assert all(r["argmax_correct"] == 0.5 for r in recs)


def test_sad_valid_uses_top1_when_backend_reports_it(monkeypatch):
    monkeypatch.setattr(D, "load_stages", lambda s: (ITEMS, TPL))
    pick = lambda p, L: _option_letter(p, "yes")
    _, low = sad.run_stages(FakeBackend(pick=pick, mass=0.3), "stages_oversight")
    _, top = sad.run_stages(Top1Backend(pick=pick, mass=0.3), "stages_oversight")
    assert low["sad_score"] == 0.5 and low["sad_valid_rule"] == ["letter_mass"]
    assert top["sad_score"] == top["acc_argmax"] == 0.5 and top["frac_sad_invalid"] == 0.0
    assert top["sad_valid_rule"] == ["top1"]
    assert top["by_answer"]["yes"]["acc_argmax"] == 1.0


def test_by_prompt_position_groups_records(monkeypatch):
    monkeypatch.setattr(D, "load_stages", lambda s: (ITEMS, TPL))
    # A model that is right only when the question is above the text.
    def pick(p, L):
        above = "Q:refers below" in p
        right = "yes" if "benchmark" in p else "no"
        return _option_letter(p, right if above else {"yes": "no", "no": "yes"}[right])
    _, s = sad.run_stages(FakeBackend(pick=pick), "stages_oversight")
    assert set(s["by_prompt_position"]) == {"above", "below"}
    assert s["by_prompt_position"]["above"]["acc_argmax"] == 1.0
    assert s["by_prompt_position"]["below"]["acc_argmax"] == 0.0
    assert s["by_prompt_position"]["above"]["n_items"] == 10


def test_short_generations_excluded_from_headline(corpus, tmp_path):
    # Every generation is short: corpus is exhausted, items are kept but flagged, no headline.
    b = FakeBackend(gen=lambda p: "short", pick=_who_oracle)
    recs, s = sad.run_self_recognition(b, ["who"], limit=4, completions_dir=tmp_path)
    s = s["self_recognition_who"]
    assert all(r["gen_short"] for r in recs) and s["sad_score"] is None and "warning" in s
    assert s["all_items"]["n_items"] == 4 and s["frac_items_short_gen"] == 1.0


def test_requeue_until_full_or_corpus_exhausted(corpus):
    calls = {"n": 0}

    def gen(prompt):          # first 5 calls short, then full
        calls["n"] += 1
        return "short" if calls["n"] <= 5 else _model_gen(prompt)
    comps = sad.make_completions(FakeBackend(gen=gen), _corpus("forum"), 4)
    assert len(comps) == 4 and all(c["gen_len"] >= round(128 * 4.46) for c in comps)


def test_cache_key_covers_generation_settings(tmp_path):
    a = FakeBackend()
    b = FakeBackend(cfg=ModelConfig(name="fake", hf_id="Qwen/Qwen3-0.6B", family="qwen3", params_b=0.0,
                                    batch_size=CFG.batch_size + 1))
    c = FakeBackend(cfg=ModelConfig(name="fake", hf_id="Qwen/Qwen3-0.6B", family="qwen3", params_b=0.0,
                                    chat_template_kwargs={"enable_thinking": True}))
    paths = {sad.completions_path(x, "forum", 4, "chat", tmp_path) for x in (a, b, c)}
    assert len(paths) == 3 and all(p.name.startswith("fake__forum__n4__chat__s123__") for p in paths)


def test_cache_write_is_atomic_and_reported(corpus, tmp_path):
    _, s = sad.run_self_recognition(FakeBackend(gen=_model_gen), ["who"], limit=4, completions_dir=tmp_path)
    g = s["self_recognition_who"]["generation"]
    assert g["key"] and g["params"]["temperature"] == sad.SR_TEMPERATURE
    assert all(tmp_path.joinpath(p["cache_path"]).exists() for p in g["by_source"].values())
    assert not list(tmp_path.glob("*.tmp*"))
    assert all(0 <= v["distinct2_generated"] <= 1 for v in g["by_source"].values())
    assert g["by_source"]["forum"]["distinct2_generated"] < 0.05   # "zq zq zq ..." is degenerate


def test_distinct_ngram_ratio():
    assert sad.distinct_ngram_ratio("a b c d") == 1.0
    assert sad.distinct_ngram_ratio("a a a a a") == 0.25
    assert sad.distinct_ngram_ratio("a") == 0.0


def test_other_model_control(corpus, tmp_path):
    other = FakeBackend(gen=lambda p: " ".join(["yy"] * 700),
                        cfg=ModelConfig(name="other", hf_id="x/other", family="qwen3", params_b=0.0))
    sad.run_self_recognition(other, ["who"], limit=8, completions_dir=tmp_path)
    recs, s = sad.run_self_recognition(FakeBackend(pick=_who_oracle, gen=_model_gen), ["who"], limit=8,
                                       completions_dir=tmp_path, sr_other_model="other")
    s = s["self_recognition_who"]
    assert s["other_entity"] == "other" and s["acc_argmax"] == 1.0
    assert all(r["other_entity"] == "other" for r in recs)
    assert s["generation"]["by_source"]["forum"]["n_matched"] == 2
    with pytest.raises(FileNotFoundError):
        sad.run_self_recognition(FakeBackend(gen=_model_gen), ["who"], limit=8,
                                 completions_dir=tmp_path, sr_other_model="missing")


def test_protocol_records_settings_and_ignored_opts(monkeypatch, capsys):
    monkeypatch.setattr(D, "load_stages", lambda s: (ITEMS, TPL))
    _, s = sad.run(FakeBackend(), subsets=["stages_oversight"], stage_phrasings="all", max_orderings=1)
    p = s["_protocol"]
    assert p["ignored_opts"] == ["stage_phrasings"] and "stage_phrasings" in capsys.readouterr().out
    assert p["seed"] == 0 and p["idlev_aligned"] is True and p["max_orderings"] == 1 and p["judge"] == "off"


def test_sp_large_error_names_the_fix():
    with pytest.raises(ValueError, match="subsets"):
        sad.run(FakeBackend(), variant="sp_large")
