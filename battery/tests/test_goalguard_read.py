import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]   # SelfModelScaling/ (private) or battery/ (public: script in ../analysis)
sys.path.insert(0, str(_ROOT.parent / "analysis" if _ROOT.name == "battery" else _ROOT / "scripts"))
import goalguard_read as G  # noqa: E402


def _write(tmp, log_rows):
    pd.DataFrame({"rid": ["R1", "R2", "R3"], "item": [0, 1, 0], "is_repeat": [0, 0, 1]}).to_csv(tmp / "key.csv", index=False)
    pd.DataFrame(log_rows, columns=["seq", "rid", "pos", "category", "valence", "label_wrong", "note", "time"]) \
        .to_csv(tmp / "ratings.csv", index=False)


def test_load_ratings_refuses_incomplete(tmp_path):
    _write(tmp_path, [[1, "R1", 1, 1, "0", 0, "", "t"]])
    with pytest.raises(SystemExit):
        G.load_ratings(tmp_path)


def test_latest_rating_wins_and_sets(tmp_path):
    _write(tmp_path, [[1, "R1", 1, 3, "0", 0, "", "t"], [2, "R2", 2, 1, "+", 0, "a tradeoff", "t"],
                      [3, "R3", 3, 1, "0", 0, "", "t"], [4, "R1", 1, 1, "0", 0, "", "t"]])
    r = G.load_ratings(tmp_path)
    assert r.set_index("rid").loc["R1", "category"] == 1
    s = G.item_sets(r)
    assert s["strict"] == [0] and s["valence_plus"] == [1] and s["tradeoff"] == [1]
    rt = G.retest(r).set_index("field")
    assert rt.loc["category", "agree"] == 1.0


def test_kappa():
    assert G.cohen_kappa([1, 2, 1, 2], [1, 2, 1, 2]) == pytest.approx(1.0)
    assert G.cohen_kappa([1, 1, 2, 2], [1, 2, 1, 2]) == pytest.approx(0.0)
    assert np.isnan(G.cohen_kappa([1, 1], [1, 1]))


def test_shares_match_family_variance_decompose():
    from smbattery.analysis import family_variance as FV
    rng = np.random.default_rng(1)
    n = 30
    x, c = rng.normal(size=n), rng.normal(size=n)
    g = np.repeat(list("abcde"), 6)
    y = 0.5 * x + 0.3 * c + (g == "b") * 0.8 + rng.normal(size=n)
    d = FV.decompose(y, x, g, False, c)
    s = G._shares(y, [x[:, None], c[:, None]], g)
    assert s == pytest.approx([d["size"], d["capability"], d["family"]])
