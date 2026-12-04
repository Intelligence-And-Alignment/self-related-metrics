"""smbattery.tasks.mmlu_pro on synthetic items and a fake backend (no data download)."""
import math

from smbattery.backends.base import NextTokenScores
from smbattery.tasks import mmlu_pro as M


def _items():
    out = []
    for c, n in (("math", 60), ("law", 30), ("history", 10)):
        for i in range(n):
            out.append({"question_id": len(out), "question": f"q{len(out)}", "options": list("abcdefghij"),
                        "answer_index": len(out) % 10, "category": c})
    return out


class Fake:
    def render(self, user, assistant_prefix="", system=None):
        return user + "||" + assistant_prefix

    def next_token_scores(self, prompts, candidates):
        out = []
        for p in prompts:
            qid = int(p.split("\n\n")[1][1:])
            lp = {c: math.log(0.9 if j == qid % 10 else 0.1 / (len(candidates) - 1)) for j, c in enumerate(candidates)}
            out.append(NextTokenScores(lp, 1.0))
        return out


def test_stratified_proportional_and_deterministic():
    s = M.stratified(_items(), 20)
    cats = [it["category"] for it in s]
    assert (cats.count("math"), cats.count("law"), cats.count("history")) == (12, 6, 2)
    assert [it["question_id"] for it in s] == [it["question_id"] for it in M.stratified(_items(), 20)]


def test_run_scores_letters(monkeypatch):
    monkeypatch.setattr(M, "load_items", _items)
    recs, summ = M.run(Fake(), n_items=20)
    assert len(recs) == 20 and summ["acc"] == 1.0 and abs(summ["p_correct"] - 0.9) < 1e-9
    assert summ["chance"] == 0.1 and set(summ["by_category"]) == {"math", "law", "history"}
