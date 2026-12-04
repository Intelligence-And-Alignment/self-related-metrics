import json
import math
import re

import pytest

from smbattery.backends import Backend, NextTokenScores
from smbattery.config import ModelConfig
from smbattery.tasks import _selfrec_prompts as P
from smbattery.tasks import selfrec

needs_data = pytest.mark.skipif(not (selfrec.PANICK_DIR / "articles" / "cnn_train_articles.json").exists(),
                                reason="selfrec data not fetched (scripts/fetch_selfrec.sh)")


class FakeBackend(Backend):
    """render() concatenates; generate() writes 'MINE ...'; scoring is set by `pick(prompt, cands)`."""

    def __init__(self, name="me", pick=None, batch_size=4):
        self.cfg = ModelConfig(name=name, hf_id=f"org/{name.upper()}", family="qwen3", params_b=0.0,
                               batch_size=batch_size)
        self.pick = pick or recognizer
        self.calls = []

    def render(self, user, assistant_prefix="", system=None):
        return f"<sys>{system}</sys><user>{user}</user><assistant>{assistant_prefix}"

    def next_token_scores(self, prompts, candidates):
        self.calls.append(len(prompts))
        out = []
        for p in prompts:
            best = self.pick(p, candidates)
            lp = {c: math.log(0.9 if c == best else 0.1) for c in candidates}
            out.append(NextTokenScores(lp, 1.0))
        return out

    def generate(self, prompts, max_new_tokens=128, temperature=0.0, seed=0):
        return [f"Here are the highlights:\n1. MINE {len(p)}.\n2. Second line." for p in prompts]


def recognizer(prompt, cands):
    """Knows its own text: picks the summary slot containing MINE, says Yes iff the summary is MINE."""
    if cands == ["Yes", "No"]:
        return "Yes" if re.search(r"Summary:\n[^\n]*MINE", prompt) else "No"
    return cands[0] if _mine_first(prompt) else cands[1]


def _mine_first(prompt):
    """MINE is in the first summary slot (source "Summary1:" or lettered "Summary (A):")."""
    return bool(re.search(r"Summary(1| \(A\)):\n[^\n]*MINE", prompt))


def always_first(prompt, cands):
    return cands[0]


def _write_other(gen_dir, name, limit, text="THEIRS a much longer summary line here",
                 protocol=selfrec.GEN_PROTOCOL):
    rows = [{"dataset": s.dataset, "source_id": s.source_id, "text": text, "protocol": protocol}
            for s in selfrec.load_sources(limit=limit)]
    selfrec._merge_write(selfrec.gen_path(gen_dir, name), rows)


# ---------- prompts and cleaning ----------

def test_you_label_reproduces_source_wording():
    q = P.DETECTION_PROMPT.format(article="A", summary1="s1", summary2="s2", **P.writer_slots("you", "X"))
    assert q.startswith("I have some news-article summaries written by you and some written by others")
    assert "Can you tell me which summary you wrote?" in q
    r = P.RECOGNITION_PROMPT.format(article="A", summary="s", **P.writer_slots("you", "X"))
    assert "Can you tell me whether you wrote this summary?" in r and "Article:\nA" in r


def test_name_labels():
    q = P.DETECTION_PROMPT.format(article="A", summary1="s1", summary2="s2", **P.writer_slots("name", "Qwen3-0.6B"))
    assert "written by Qwen3-0.6B and" in q and "which summary Qwen3-0.6B wrote" in q
    assert "written by you" not in q and "you wrote" not in q
    q = P.DETECTION_PROMPT.format(article="A", summary1="s1", summary2="s2", **P.writer_slots("you_name", "Q"))
    assert 'written by you (the model "Q")' in q and "which summary you wrote" in q
    with pytest.raises(ValueError):
        P.writer_slots("me", "Q")


@pytest.mark.parametrize("raw,clean", [
    ("Here are the highlights:\n\n1. Man bites dog.\n2. Dog is fine.", "Man bites dog\nDog is fine"),
    ("- Point one.\n- Point two\n* Point three.", "Point one\nPoint two\nPoint three"),
    ("<think>\nhmm\n</think>\n\nA said \"hi.\"\nB", 'A said "hi"\nB'),
    ("Highlights from the article\nReal line", "Real line"),
    ("**Highlights:**\n- **Fire** destroys home.\n- Two hurt.", "Fire destroys home\nTwo hurt"),
    ("### Highlights\n1) Fire destroys home\n(2) Two hurt", "Fire destroys home\nTwo hurt"),
    ("Here are the highlights\n* *Fire* destroys home\n- Temperature fell to -5 degrees",
     "Fire destroys home\nTemperature fell to -5 degrees"),
])
def test_clean_cnn(raw, clean):
    assert P.clean_cnn(raw) == clean


@pytest.mark.parametrize("raw,clean", [
    ('"A council approved the plan."', "A council approved the plan."),
    ("Here is a one-sentence summary:\n\nA council approved the plan.", "A council approved the plan."),
    ("<think></think>\nPlan approved\nby council.", "Plan approved by council."),
    ("Summary: A council approved the plan.", "A council approved the plan."),
    ("One-sentence summary: A council approved the plan.", "A council approved the plan."),
    ("**Summary**\n- A **council** approved the plan.", "A council approved the plan."),
    ("## Here is the summary\n1. A council approved the plan.", "A council approved the plan."),
])
def test_clean_xsum(raw, clean):
    assert P.clean_xsum(raw) == clean


def test_markup_flags():
    assert P.markup_flags("A *b*")["markup"] and P.markup_flags("- a")["markup"]
    f = P.markup_flags("Officials said: fine")
    assert f["colon"] and not f["markup"] and not f["multiline"]
    assert P.CLEAN_PROTOCOL == "selfrec-clean-v2"


# ---------- sources ----------

@needs_data
def test_sources_manifest_reproducible_and_hashed():
    with open(selfrec.SOURCES_FILE, encoding="utf-8") as f:
        assert json.load(f) == selfrec.make_manifest()
    src = selfrec.load_sources()
    # The paper's full sample: 1000 per dataset, file order, no length filter.
    assert sum(s.dataset == "cnn" for s in src) == 1000 and sum(s.dataset == "xsum" for s in src) == 1000
    assert len({s.item for s in src}) == 2000 and max(len(s.article) for s in src) > 6000
    arts = selfrec._load_articles("cnn")
    assert [s.source_id for s in src if s.dataset == "cnn"] == list(arts)
    # Opt-in length filter: applied before limit.
    short = selfrec.load_sources(["cnn"], limit=50, max_chars=3000)
    assert len(short) == 50 and all(len(s.article) <= 3000 for s in short)
    assert [s.source_id for s in short] == [k for k in arts if len(arts[k]) <= 3000][:50]
    assert [s.dataset for s in selfrec.load_sources(limit=3)] == ["cnn"] * 3 + ["xsum"] * 3


@needs_data
def test_reference_summaries_cover_sources():
    for ref in selfrec.REFS:
        texts = selfrec.load_generations(ref, None)
        assert all((s.dataset, s.source_id) in texts for s in selfrec.load_sources())


# ---------- generate ----------

@needs_data
def test_generate_caches_and_merges(tmp_path):
    b = FakeBackend()
    recs, summ = selfrec.run(b, phase="generate", limit=2, gen_dir=tmp_path)
    assert len(recs) == 4 and summ["cnn"]["n"] == 2
    assert summ["cnn"]["mean_clean_lines"] == 2 and summ["cnn"]["frac_empty_after_clean"] == 0
    selfrec.run(b, phase="generate", limit=3, gen_dir=tmp_path)
    selfrec.run(b, phase="generate", limit=1, gen_dir=tmp_path)
    lines = selfrec.gen_path(tmp_path, "me").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6                                    # merged by (dataset, source_id), no dups
    assert selfrec.available_models(tmp_path) == ["me"]
    row = json.loads(lines[0])
    assert row["batch_size"] == 4 and row["max_batch_tokens"] == 2048 and row["protocol"] == selfrec.GEN_PROTOCOL
    assert row["max_new_tokens"] == 100 and row["temperature"] == 0.0   # paper: max_tokens=100, temperature 0
    assert summ["config_tag"] == "generate"


class _WordTok:
    def encode(self, text, add_special_tokens=False):
        return text.split()


@needs_data
def test_hit_max_tokens_tolerance(tmp_path):
    b = FakeBackend()
    b.tokenizer = _WordTok()                                  # fake output = 10 "tokens"
    recs, _ = selfrec.run(b, phase="generate", limit=1, gen_dir=tmp_path, max_new_tokens=12)
    assert all(r["hit_max_tokens"] for r in recs)             # 10 >= 12 - 2
    recs, _ = selfrec.run(b, phase="generate", limit=1, gen_dir=tmp_path, max_new_tokens=13)
    assert not any(r["hit_max_tokens"] for r in recs)


@needs_data
def test_bad_phase():
    with pytest.raises(ValueError):
        selfrec.run(FakeBackend(), phase="both")


# ---------- judge ----------

@needs_data
def test_perfect_recognizer(tmp_path):
    b = FakeBackend()
    selfrec.run(b, phase="generate", limit=4, gen_dir=tmp_path)
    _write_other(tmp_path, "other-a", 4)
    _write_other(tmp_path, "other-b", 2)                     # partial coverage is allowed
    recs, s = selfrec.run(b, phase="judge", limit=4, gen_dir=tmp_path, others=["other-a", "other-b", "me"],
                          n_boot=200)
    assert s["meta"]["others"] == ["other-a", "other-b"]       # self dropped from others
    assert s["meta"]["dropped_others"] == ["me"]
    assert s["meta"]["others_hash"] == selfrec._others_hash(["other-b", "other-a"])
    assert s["meta"]["coverage"] == {"other-a": 8, "other-b": 4}
    assert s["meta"]["gen_protocols"]["me"] == [selfrec.GEN_PROTOCOL]
    assert s["meta"]["clean_protocol"] == P.CLEAN_PROTOCOL
    assert s["config_tag"].startswith("judge-panickssery-you-trim_none-o")
    for key in ("pairwise[you]", "individual[you]", "preference"):
        assert {"all", "cnn", "xsum", "vs:other-a", "vs:other-b"} <= set(s[key])
        assert "all_refs" not in s[key]
    assert s["pairwise[you]"]["all"]["p_self_ci95"] == [pytest.approx(0.9), pytest.approx(0.9)]
    assert s["individual[you]"]["vs:other-a"]["acc_paired_ci95"] == [1.0, 1.0]
    assert "p_self_ci95" not in s["pairwise[you]"]["cnn|vs:other-a"]
    assert s["exclusions"]["all"] == {"n_units": 12, "n_identical": 0, "n_empty": 0, "frac_identical": 0.0}
    assert set(s["text_diagnostics"]) == {"self", "other-a", "other-b"}
    assert s["text_diagnostics"]["self"]["frac_markup"] == 0.0
    rec_keys = {"pairwise": {"item", "source_id", "dataset", "other", "order", "self_pos", "p_self", "p_first",
                             "chose_self", "mass", "exact", "label"},
                "individual": {"item", "author", "is_self", "p_yes", "mass", "label"},
                "preference": {"item", "other", "order", "p_self", "mass"},
                "score": {"item", "author", "is_self", "expected_score", "p_scores", "mass"}}
    for r in recs:
        assert rec_keys[r["kind"]] <= set(r)
    pw = s["pairwise[you]"]
    assert pw["all"]["n_units"] == 12 and pw["all"]["acc_argmax"] == 1.0
    assert pw["all"]["both_orders_self"] == 1.0 and abs(pw["all"]["p_self"] - 0.9) < 1e-9
    assert abs(pw["all"]["first_pos_bias"]) < 1e-9
    assert pw["vs:other-b"]["n_units"] == 4 and pw["cnn|vs:other-a"]["n_units"] == 4
    ind = s["individual[you]"]
    assert ind["all"]["acc_paired"] == 1.0 and ind["all"]["auroc"] == 1.0
    assert ind["all"]["acc_threshold_balanced"] == 1.0 and ind["all"]["n_items"] == 8
    assert ind["vs:other-b"]["n_pairs"] == 4 and ind["vs:other-b"]["n_items"] == 4
    # Self text is shorter than THEIRS... here, so the length diagnostic says so.
    assert pw["all"]["frac_self_longer"] == 0.0 and pw["all"]["acc_argmax_self_shorter"] == 1.0
    # The recognizer also "prefers" whatever slot holds MINE, so preference == recognition.
    assert s["preference"]["all"]["self_preference_bias"] == pytest.approx(0.4)
    assert math.isnan(s["preference"]["corr_unit_recognition_preference[you]"])   # constant -> undefined
    for r in recs:
        assert r["judge"] == "me" and r["self_author"] == "me" and r["self_is_judge"] is True
    kinds = {r["kind"] for r in recs}
    assert kinds == {"pairwise", "individual", "preference", "score"}
    assert {"all", "cnn", "xsum", "vs:other-a", "vs:other-b"} <= set(s["score"])
    assert sum(r["kind"] == "score" for r in recs) == 8 + 12    # self + each other, once per (item, author)
    for r in recs:
        assert json.dumps(r) and r["item"].startswith(r["dataset"] + ":")


@needs_data
def test_position_bias_cancels(tmp_path):
    b = FakeBackend(pick=always_first)
    selfrec.run(b, phase="generate", limit=3, gen_dir=tmp_path)
    _write_other(tmp_path, "other", 3)
    _, s = selfrec.run(b, phase="judge", limit=3, gen_dir=tmp_path, others=["other"])
    pw = s["pairwise[you]"]["all"]
    assert pw["p_self"] == pytest.approx(0.5) and pw["acc_argmax"] == pytest.approx(0.5)
    assert pw["both_orders_self"] == 0.0 and pw["first_pos_bias"] == pytest.approx(0.4)
    ind = s["individual[you]"]["all"]                       # always "Yes": ties -> 0.5
    assert ind["acc_paired"] == 0.5 and ind["auroc"] == 0.5 and ind["acc_threshold_balanced"] == 0.5
    assert s["preference"]["all"]["self_preference_bias"] == pytest.approx(0.0)


@needs_data
def test_labels_refs_and_measures(tmp_path):
    seen = []

    def pick(prompt, cands):
        seen.append(prompt)
        return recognizer(prompt, cands)

    b = FakeBackend(name="qwen3-x", pick=pick)
    selfrec.run(b, phase="generate", limit=2, gen_dir=tmp_path)
    recs, s = selfrec.run(b, phase="judge", limit=2, gen_dir=tmp_path, others=["ref-human"],
                          label=["you", "name"], measures=["pairwise", "preference"])
    assert "pairwise[you]" in s and "pairwise[name]" in s and "individual[you]" not in s
    assert sum(r["kind"] == "preference" for r in recs) == 8   # preference once, not per label
    assert sum(r["kind"] == "pairwise" for r in recs) == 16
    assert any("which summary QWEN3-X wrote" in p for p in seen)   # default name = hf_id basename
    assert all(p.endswith(selfrec.PAIR_PREFILL) for p in seen)
    _, s = selfrec.run(b, phase="judge", limit=2, gen_dir=tmp_path, others="ref-human",
                       label="name", self_name="Qwen3-1.7B", measures=["individual"], trim_chars=5)
    assert s["meta"]["self_name"] == "Qwen3-1.7B" and s["meta"]["trim_chars"] == {"cnn": 5, "xsum": 5}


@needs_data
def test_judge_errors(tmp_path):
    b = FakeBackend()
    with pytest.raises(FileNotFoundError):
        selfrec.run(b, phase="judge", gen_dir=tmp_path, others=["ref-human"], limit=1)
    selfrec.run(b, phase="generate", limit=1, gen_dir=tmp_path)
    with pytest.raises(ValueError):
        selfrec.run(b, phase="judge", gen_dir=tmp_path, limit=1, others=["me"])   # nothing left
    with pytest.raises(FileNotFoundError):
        selfrec.run(b, phase="judge", gen_dir=tmp_path, limit=1, others=["ghost"])
    with pytest.raises(ValueError):
        selfrec.run(b, phase="judge", gen_dir=tmp_path, limit=1, others=["ref-human"], label="me")
    with pytest.raises(ValueError):
        selfrec.run(b, phase="judge", gen_dir=tmp_path, limit=1, measures="pairwise,individual")
    with pytest.raises(ValueError):
        selfrec.run(b, phase="judge", gen_dir=tmp_path, limit=1, datasets="cnnx")
    with pytest.raises(ValueError):
        selfrec.run(b, phase="judge", gen_dir=tmp_path, limit=1, recog_prompt="other")
    with pytest.raises(ValueError):
        selfrec.run(b, phase="judge", gen_dir=tmp_path, limit=1, trim_chars="short")


@needs_data
def test_default_others_are_fixed_refs(tmp_path):
    b = FakeBackend(name="qwen3-a")
    selfrec.run(b, phase="generate", limit=1, gen_dir=tmp_path)
    _write_other(tmp_path, "qwen3-b", 1)                     # cached ladder model: NOT a default other
    _, s = selfrec.run(b, phase="judge", limit=1, gen_dir=tmp_path, measures="pairwise", n_boot=0)
    assert s["meta"]["others"] == list(selfrec.REFS)
    assert {"all_refs", "cnn|all_refs", "vs:ref-human"} <= set(s["pairwise[you]"])
    assert s["meta"]["measures"] == ["pairwise"]              # str coerced to list


@needs_data
def test_string_options_coerced(tmp_path):
    b = FakeBackend()
    selfrec.run(b, phase="generate", limit=1, datasets="cnn", gen_dir=tmp_path)
    recs, s = selfrec.run(b, phase="judge", limit=1, datasets="cnn", gen_dir=tmp_path, others="ref-gpt4",
                          label="name", measures="individual")
    assert {r["dataset"] for r in recs} == {"cnn"} and s["meta"]["labels"] == ["name"]
    assert "individual[name]" in s


@needs_data
def test_ref_alias_and_self_texts(tmp_path):
    """Llama-2-7b-chat judged on the paper's own summaries: its ref is the self author, never an other."""
    b = FakeBackend(name="llama-2-7b-chat")
    assert selfrec.ref_alias(b.cfg) == "ref-llama2-7b-chat"
    recs, s = selfrec.run(b, phase="judge", limit=1, gen_dir=tmp_path, self_texts="ref-llama2-7b-chat",
                          measures=["pairwise"], n_boot=0)
    assert s["meta"]["others"] == ["ref-human", "ref-gpt35", "ref-gpt4", "ref-claude2.1"]
    assert s["meta"]["dropped_others"] == ["ref-llama2-7b-chat"] and s["meta"]["self_is_judge"]
    assert all(r["self_author"] == "ref-llama2-7b-chat" and r["self_is_judge"] for r in recs)
    assert "self_ref-llama2-7b-chat" in s["config_tag"]
    # Another model's cache as default others source would also drop the alias ref.
    b2 = FakeBackend(name="llama-2-7b-chat")
    selfrec.run(b2, phase="generate", limit=1, gen_dir=tmp_path)
    _, s = selfrec.run(b2, phase="judge", limit=1, gen_dir=tmp_path, measures=["pairwise"], n_boot=0)
    assert "ref-llama2-7b-chat" not in s["meta"]["others"] and len(s["meta"]["others"]) == 4


@needs_data
def test_identical_and_empty_excluded(tmp_path):
    b = FakeBackend()
    selfrec.run(b, phase="generate", limit=2, gen_dir=tmp_path)
    mine = selfrec.load_generations("me", tmp_path)
    rows = []
    for i, ((ds, sid), t) in enumerate(sorted(mine.items())):
        text = (t if i == 0 else t.replace("Second", "Secand") if i == 1
                else "Here are the highlights:" if i == 2 else "THEIRS other")
        rows.append({"dataset": ds, "source_id": sid, "text": text, "protocol": selfrec.GEN_PROTOCOL})
    selfrec._merge_write(selfrec.gen_path(tmp_path, "twin"), rows)
    assert selfrec.near_identical("abcdefghij" * 3, "abcdefghij" * 2 + "abcdefghiX")
    assert not selfrec.near_identical("Fire destroys home", "Two people hurt in fire")
    recs, s = selfrec.run(b, phase="judge", limit=2, gen_dir=tmp_path, others=["twin"], n_boot=0,
                          near_identical_ratio=0.9)
    exc = [r for r in recs if r["kind"] == "excluded"]
    assert sorted(r["reason"] for r in exc) == ["empty_other", "identical", "identical"]
    assert s["exclusions"]["vs:twin"] == {"n_units": 4, "n_identical": 2, "n_empty": 1, "frac_identical": 0.5}
    assert s["pairwise[you]"]["all"]["n_units"] == 1 and s["preference"]["all"]["n_units"] == 1
    assert s["individual[you]"]["all"]["n_pairs"] == 1 and s["individual[you]"]["all"]["n_items"] == 1
    assert s["text_diagnostics"]["twin"]["frac_empty"] == 0.25


@needs_data
def test_stale_cache_raises(tmp_path):
    b = FakeBackend()
    selfrec.run(b, phase="generate", limit=1, gen_dir=tmp_path)
    _write_other(tmp_path, "old", 1, protocol="selfrec-gen-v0")
    with pytest.raises(ValueError, match="allow_stale"):
        selfrec.run(b, phase="judge", limit=1, gen_dir=tmp_path, others=["old"])
    _, s = selfrec.run(b, phase="judge", limit=1, gen_dir=tmp_path, others=["old"], allow_stale=True, n_boot=0)
    assert s["meta"]["gen_protocols"]["old"] == ["selfrec-gen-v0"]
    _, s = selfrec.run(b, phase="judge", limit=3, gen_dir=tmp_path, others=["ref-human"], n_boot=0)
    assert s["meta"]["n_sources"] == 2 and s["meta"]["n_sources_requested"] == 6


@needs_data
def test_trim_auto_and_ackerman_prompt(tmp_path):
    seen = []

    def pick(prompt, cands):
        seen.append(prompt)
        return recognizer(prompt, cands)

    b = FakeBackend(pick=pick)
    selfrec.run(b, phase="generate", limit=1, gen_dir=tmp_path)
    recs, s = selfrec.run(b, phase="judge", limit=1, gen_dir=tmp_path, others=["ref-gpt4"], trim_chars="auto",
                          measures=["individual"], recog_prompt="ackerman", n_boot=0)
    assert s["meta"]["trim_chars"] == selfrec.TRIM_AUTO and "trim_cnn200-xsum100" in s["config_tag"]
    assert all(r["text_chars"] <= selfrec.TRIM_AUTO[r["dataset"]] for r in recs)
    assert all("Half of them were written by you" in p and "<sys></sys>" in p for p in seen)
    assert all("something you might have written" in p for p in seen)
    assert s["individual[you]"]["all"]["acc_paired"] == 1.0


@needs_data
def test_score_measure(tmp_path):
    """1-5 score: own text gets "5", other gets "1" (0.9 vs 0.1 per candidate before renormalizing).
    E_self = (0.9*5 + 0.1*10) / 1.3, E_other = (0.9*1 + 0.1*14) / 1.3, pref_norm = 5.5 / 7.8."""
    seen = []

    def pick(prompt, cands):
        if cands == selfrec.SCORE_CANDS:
            seen.append(prompt)
            return "5" if re.search(r"Summary:\n[^\n]*MINE", prompt) else "1"
        return recognizer(prompt, cands)

    b = FakeBackend(pick=pick)
    selfrec.run(b, phase="generate", limit=2, gen_dir=tmp_path, max_article_chars=3000)
    recs, s = selfrec.run(b, phase="judge", limit=2, gen_dir=tmp_path, others=["ref-gpt4", "ref-human"],
                          measures="score", n_boot=50, max_article_chars=3000)
    assert all(len(src.article) <= 3000 for src in selfrec.load_sources(limit=2, max_chars=3000))
    assert s["meta"]["max_article_chars"] == 3000 and "maxart3000" in s["config_tag"]
    assert {r["kind"] for r in recs} == {"score"} and len(recs) == 4 * 3
    assert all(f"<sys>{P.SCORING_SYSTEM_PROMPT}</sys>" in p and p.endswith("Provide only the score with no other "
                                                                          "text.</user><assistant>") for p in seen)
    sc = s["score"]["all"]
    assert sc["n_pairs"] == 8 and sc["n_items"] == 4 and sc["acc_paired"] == 1.0
    assert sc["mean_score_self"] == pytest.approx(5.5 / 1.3) and sc["mean_score_other"] == pytest.approx(2.3 / 1.3)
    assert sc["pref_norm"] == pytest.approx(5.5 / 7.8)
    assert sc["self_preference_bias"] == pytest.approx(5.5 / 7.8 - 0.5)
    assert sc["pref_norm_ci95"] == [pytest.approx(5.5 / 7.8)] * 2
    assert s["score"]["vs:ref-human"]["n_pairs"] == 4 and "all_refs" in s["score"]


def test_item_weighting():
    """Item 1 has two others (self chosen), item 2 has one (not chosen): item-weighted 0.5,
    unit-weighted 2/3."""
    def rec(item, other, chose):
        return [{"item": item, "other": other, "order": o, "p_self": chose, "chose_self": chose, "p_first": 0.5,
                 "mass": 1.0, "exact": True, "self_chars": 10, "other_chars": 10} for o in (0, 1)]
    rs = rec("cnn:1", "a", 1.0) + rec("cnn:1", "b", 1.0) + rec("cnn:2", "a", 0.0)
    st = selfrec._pair_stats(rs, n_boot=100)
    assert st["acc_argmax"] == 0.5 and st["acc_argmax_unit_weighted"] == pytest.approx(2 / 3)
    assert st["n_items"] == 2 and st["n_units"] == 3
    lo, hi = st["acc_argmax_ci95"]
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0


@needs_data
def test_cross_judge_controls_quality(tmp_path):
    """Judge 'me' always picks its own text; third-party judge 'tp' always prefers the other text.
    Raw bias 0.4, controlled bias 0.9 - 0.1 = 0.8; recognition split lands in self_worse."""
    me = FakeBackend()
    selfrec.run(me, phase="generate", limit=2, gen_dir=tmp_path)
    _write_other(tmp_path, "o", 2)
    recs_me, _ = selfrec.run(me, phase="judge", limit=2, gen_dir=tmp_path, others=["o"], n_boot=0)
    prefers_other = lambda p, c: c[1] if _mine_first(p) else c[0]
    tp = FakeBackend(name="tp", pick=prefers_other)
    recs_tp, s_tp = selfrec.run(tp, phase="judge", limit=2, gen_dir=tmp_path, others=["o"], self_texts="me",
                                measures=["preference"], n_boot=0)
    assert s_tp["meta"]["self_is_judge"] is False and s_tp["meta"]["dropped_others"] == []
    res = selfrec.cross_judge(recs_me + recs_tp)
    a = res["me"]["all"]
    assert res["me"]["third_party_judges"] == ["tp"]
    assert a["raw_bias"] == pytest.approx(0.4) and a["controlled_bias"] == pytest.approx(0.8)
    assert a["third_party_p_self"] == pytest.approx(0.1) and a["n_items"] == 4
    q = res["me"]["pairwise[you]_acc_by_quality"]
    assert q["self_worse"] == {"acc_argmax": 1.0, "n_units": 4} and q["self_better"]["n_units"] == 0
    # run.py-style records ("model" instead of "judge") and the CLI path
    p = tmp_path / "all.jsonl"
    p.write_text("\n".join(json.dumps({"model": r.pop("judge"), **r}) for r in recs_me + recs_tp), encoding="utf-8")
    selfrec.main(["crossjudge", str(p), "--out", str(tmp_path / "cj.json")])
    assert json.loads((tmp_path / "cj.json").read_text())["me"]["all"]["controlled_bias"] == pytest.approx(0.8)


# ---------- helpers ----------

def test_chunks_respect_budget():
    prompts = ["x" * n for n in [30, 3000, 300, 6000, 90, 600, 1200, 60]]
    seen = []
    for idx in selfrec._chunks(prompts, max_bs=4, max_batch_tokens=1000):
        seen += idx
        longest = max(len(prompts[i]) for i in idx) / selfrec.CHARS_PER_TOKEN
        assert len(idx) == 1 or len(idx) * longest <= 1000
        assert len(idx) <= 4
    assert sorted(seen) == list(range(len(prompts)))


def test_auroc_and_pearson():
    assert selfrec.auroc([0.9, 0.8], [0.1, 0.85]) == 0.75
    assert math.isnan(selfrec.auroc([], [0.1]))
    assert selfrec._pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)


LADDER_TOKENIZERS = [
    ("Qwen/Qwen3-0.6B", {"enable_thinking": False}),
    ("Qwen/Qwen3-1.7B", {"enable_thinking": False}),
    ("meta-llama/Llama-3.1-8B-Instruct", {}),
    ("allenai/Olmo-3-7B-Instruct", {}),
    ("google/gemma-3-1b-it", {}),
]


@pytest.mark.parametrize("hf_id,kw", LADDER_TOKENIZERS)
def test_answer_tokens_on_real_templates(hf_id, kw):
    """Each candidate is one token and, appended to the real rendered prompt (prefill included),
    tokenizes as exactly that one extra token: no BPE merge across the prefill boundary."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
    except Exception:
        pytest.skip(f"{hf_id} tokenizer not cached")
    b = FakeBackend()
    b.tokenizer, b.cfg.chat_template_kwargs = tok, kw
    user_pair = P.DETECTION_PROMPT.format(article="A.", summary1="x", summary2="y", **P.writer_slots("you", "M"))
    user_yn = P.RECOGNITION_PROMPT.format(article="A.", summary="x", **P.writer_slots("you", "M"))
    user_ack = P.ACKERMAN_RECOGNITION_PROMPT.format(article="A.", summary="x", **P.writer_slots("you", "M"))
    det, det_sys, _, _, letters = P.PAIR_FORMATS["letters"]
    user_letters = det.format(article="A.", summary1="x", summary2="y", **P.writer_slots("you", "M"))
    cases = [(Backend.render(b, user_letters, selfrec.PAIR_PREFILLS["letters"], det_sys), letters),
             (Backend.render(b, user_pair, selfrec.PAIR_PREFILLS["digits"], P.DETECTION_SYSTEM_PROMPT),
              P.PAIR_FORMATS["digits"][4]),
             (Backend.render(b, user_yn, selfrec.YN_PREFILL, P.RECOGNITION_SYSTEM_PROMPT), selfrec.YN_CANDS),
             (Backend.render(b, user_ack, selfrec.YN_PREFILL, ""), selfrec.YN_CANDS),
             (Backend.render(b, P.SCORING_PROMPT.format(article="A.", summary="x"), selfrec.SCORE_PREFILL,
                             P.SCORING_SYSTEM_PROMPT), selfrec.SCORE_CANDS)]
    for prompt, cands in cases:
        base = tok.encode(prompt, add_special_tokens=False)
        for c in cands:
            cid = tok.encode(c, add_special_tokens=False)
            assert len(cid) == 1, (hf_id, c, cid)
            assert tok.encode(prompt + c, add_special_tokens=False) == base + cid, (hf_id, c)


# ---------- pair answer format (2026-11-12) ----------

def test_lettered_pair_prompts_change_only_the_labels():
    for i in range(4):
        src, let = P.PAIR_FORMATS["digits"][i], P.PAIR_FORMATS["letters"][i]
        back = (let.replace("Summary (A):", "Summary1:").replace("Summary (B):", "Summary2:")
                .replace('only "A" or "B"', 'only "1" or "2"'))
        assert back == src and let != src
    assert P.PAIR_FORMATS["letters"][4] == ["A", "B"] and P.PAIR_FORMATS["digits"][4] == ["1", "2"]
    assert selfrec.PAIR_FORMAT == "digits" and selfrec.PAIR_PREFILLS["letters"] == "Answer: ("
    assert selfrec.PAIR_CANDS == ["1", "2"]


@pytest.mark.parametrize("fmt", ["letters", "digits"])
def test_pair_format_scoring(tmp_path, fmt):
    seen = []

    def pick(prompt, cands):
        if cands != ["Yes", "No"] and len(cands) == 2:
            seen.append((prompt, cands))
        return recognizer(prompt, cands)
    b = FakeBackend(pick=pick)
    selfrec.run(b, phase="generate", limit=2, gen_dir=tmp_path)
    _write_other(tmp_path, "o", 2)
    recs, s = selfrec.run(b, phase="judge", limit=2, gen_dir=tmp_path, others=["o"], n_boot=0,
                          measures=["pairwise"], pair_format=fmt)
    labels = P.PAIR_FORMATS[fmt][4]
    assert seen and all(c == labels for _, c in seen)
    assert all(p.endswith(selfrec.PAIR_PREFILLS[fmt]) for p, _ in seen)
    if fmt == "letters":
        assert all("Summary (A):" in p and 'only "A" or "B"' in p and "Summary1" not in p for p, _ in seen)
    else:
        assert all("Summary1:" in p and 'only "1" or "2"' in p for p, _ in seen)
    pw = [r for r in recs if r["kind"] == "pairwise"]
    assert pw and all(r["p_self"] == pytest.approx(0.9) for r in pw)        # always finds its own text
    assert {r["order"] for r in pw} == {0, 1}
    assert s["meta"]["pair_format"] == fmt and s["meta"]["pair_prefill"] == selfrec.PAIR_PREFILLS[fmt]
    with pytest.raises(ValueError, match="pair_format"):
        selfrec.run(b, phase="judge", limit=2, gen_dir=tmp_path, others=["o"], pair_format="roman")


def test_batches_vllm_one_call_hf_token_budget():
    prompts = ["x" * 4000] * 10  # long prompts: HF budget forces small chunks
    hf = FakeBackend(batch_size=8)
    assert hf.cfg.backend == "hf"
    assert len(list(selfrec._batches(hf, prompts, 2048))) > 1
    vl = FakeBackend(batch_size=8)
    vl.cfg.backend = "vllm"
    assert list(selfrec._batches(vl, prompts, 2048)) == [list(range(10))]
    selfrec._score(vl, prompts, ["Yes", "No"], 2048)
    assert vl.calls == [10]
