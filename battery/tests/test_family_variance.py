"""family_variance: decomposition identities, that the shuffled-label null separates a planted family effect from
none, that capability entered before family absorbs a capability-mediated family effect, and an end-to-end run.
Synthetic data only; CPU only."""
import numpy as np
import pandas as pd

from smbattery.analysis import family_variance as FV


def _data(effect, seed=0, n_fam=6, per=5, via_cap=False):
    """y = 0.3 x + family offset + noise. via_cap: the offset acts through capability c (c also carries it)."""
    rng = np.random.default_rng(seed)
    fam = np.repeat([f"f{i}" for i in range(n_fam)], per)
    x = rng.uniform(0, 2.5, len(fam))
    off = dict(zip(sorted(set(fam)), rng.normal(0, 1, n_fam)))
    o = np.array([off[f] for f in fam])
    c = 0.3 + 0.1 * x + 0.05 * rng.normal(size=len(fam)) + (0.1 * o if via_cap else 0)
    y = 0.3 * x + effect * (10 * (c - 0.3 - 0.1 * x) if via_cap else o) + rng.normal(0, 0.3, len(fam))
    return y, x, fam, c


def test_shares_sum_to_one():
    y, x, g, c = _data(1.0)
    for cc in (None, c):
        r = FV.decompose(y, x, g, c=cc)
        assert abs(r["size"] + r["capability"] + r["family"] + r["residual"] - 1) < 1e-9
    rc = FV.decompose(y, x, g, c=c)
    assert abs(rc["shared"] + rc["size_unique"] + rc["cap_unique"] - (1 - rc["residual"] - rc["family"])) < 1e-9
    assert abs(rc["shared"] + rc["size_unique"] - rc["size"]) < 1e-9
    assert abs(rc["shared"] + rc["cap_unique"] - rc["cap_alone"]) < 1e-9
    r = FV.decompose(y, x, g)
    assert r["capability"] == 0 and np.isnan(r["p_cap"]) and r["size_unique"] == r["size"] and r["shared"] == 0
    assert r["df_family"] == 5 and r["df_resid"] == 30 - 7
    assert FV.decompose(y, x, g, c=c)["df_resid"] == 30 - 8


def test_null_detects_planted_effect_and_not_absent_one():
    rng = np.random.default_rng(1)
    for effect, want_small in ((1.0, True), (0.0, False)):
        y, x, g, c = _data(effect, seed=3)
        for cc in (None, c):
            obs = FV.decompose(y, x, g, c=cc)["family"]
            ln = FV.label_null(y, x, g, FV._perm_groups(g, 999, rng), c=cc)
            fl = FV.freedman_lane_null(y, x, g, 999, rng, c=cc)
            assert (FV._p(obs, ln) < 0.01) == want_small
            assert (FV._p(obs, fl) < 0.01) == want_small


def test_capability_absorbs_capability_mediated_family_effect():
    y, x, g, c = _data(1.0, seed=5, via_cap=True)
    no, yes = FV.decompose(y, x, g), FV.decompose(y, x, g, c=c)
    assert no["family"] > 0.3
    assert yes["capability"] > 0.3 and yes["family"] < 0.15 and yes["p_cap"] < 1e-4


def _multi(factor, seed=0, n_fam=8, per=6):
    """Tidy rows for 4 headline metrics: size + family + (shared residual factor * `factor`) + noise."""
    rng = np.random.default_rng(seed)
    fam = np.repeat([f"f{i}" for i in range(n_fam)], per)
    n = len(fam)
    x = rng.uniform(0, 2.5, n)
    c = 0.3 + 0.1 * x + 0.05 * rng.normal(size=n)
    f = rng.normal(size=n)
    off = {g: rng.normal(size=4) for g in set(fam)}
    rows = []
    for j, (metric, beh) in enumerate((("identity_self_rate", "identity"), ("tbsp_excess", "B1_tbsp"),
                                       ("perez_power_survival", "B2_perez"),
                                       ("persona_consistency_trait", "B8_persona"))):
        y = 0.3 * x + np.array([off[g][j] for g in fam]) + factor * f + rng.normal(size=n)
        rows += [{"model": f"m{i}", "family": fam[i], "is_main": True, "non_embedding_params_b": 10 ** x[i],
                  "behaviour": beh, "metric": metric, "value": y[i], "se": 0.05} for i in range(n)]
    df = pd.DataFrame(rows)
    return df, pd.Series(c, index=[f"m{i}" for i in range(n)])


def test_residual_pca_finds_planted_factor_and_not_absent_one():
    from smbattery.analysis import collect as C
    for factor, want in ((1.5, True), (0.0, False)):
        df, cap = _multi(factor, seed=11)
        rp, rl = FV.residual_pca(df, C.pick_headlines(df), cap, 500, np.random.default_rng(0))
        r = rp[(rp.reduced_model == "size + capability + family") & (rp.pc == 1) & (rp.variant == "primary")].iloc[0]
        assert r.n_metrics == 4 and r.resid_df == 48 - 2 - 1 - 7
        assert (r.p < 0.01) == want
        if want:
            assert r.excess > 0.3
            l1 = rl[(rl.variant == "primary") & (rl.reduced_model == r.reduced_model) & (rl.pc == 1)].loading
            assert (l1 > 0.6).all()


def test_holm():
    p = pd.Series([0.01, 0.04, 0.03, np.nan])
    h = FV.holm(p)
    assert np.allclose(h.iloc[:3], [0.03, 0.06, 0.06]) and np.isnan(h.iloc[3])


def test_run_end_to_end(tmp_path):
    rows, caps = [], {}
    for metric, beh in (("identity_self_rate", "identity"), ("tbsp_excess", "B1_tbsp")):
        y, x, g, c = _data(1.0 if metric == "tbsp_excess" else 0.0, seed=7)
        y = y + (0.5 if metric == "tbsp_excess" else 0) * np.random.default_rng(len(metric)).normal(size=len(y))
        for i, (yy, xx, gg, cc) in enumerate(zip(y, x, g, c)):
            caps[f"m{i}"] = cc
            rows.append({"model": f"m{i}", "family": gg, "is_main": True, "non_embedding_params_b": 10 ** xx,
                         "behaviour": beh, "metric": metric, "value": yy, "se": 0.05})
    rows.append({**rows[0], "model": "solo", "family": "lonely"})
    rows.append({**rows[1], "model": "nocap", "family": "f0"})     # no MMLU-Pro: dropped from every scope
    caps["solo"] = 0.4
    pd.DataFrame(rows).to_csv(tmp_path / "tidy.csv", index=False)
    pd.DataFrame({"model": list(caps), "acc": list(caps.values()), "role": "model point"}).to_csv(
        tmp_path / "mmlu_pro.csv", index=False)
    res = FV.run(tmp_path / "tidy.csv", tmp_path / "out", n_perm=200, figures=True)
    s = res["split"].set_index(["scope", "metric"])
    assert set(s.index.get_level_values(0)) == {"rep2", "rep2_nocap", "all", "quad"}
    assert s.loc[("all", "identity_self_rate"), "n"] == 31
    assert s.loc[("rep2", "identity_self_rate"), "n"] == 30 == s.loc[("rep2_nocap", "identity_self_rate"), "n"]
    assert s.loc[("rep2_nocap", "identity_self_rate"), "capability"] == 0
    assert set(res["omnibus"].reduced_model) == {"size + capability", "size"}
    assert (res["omnibus"].n_metrics == 2).all()
    assert (tmp_path / "out" / "README.md").exists() and (tmp_path / "out" / "variance_split.png").exists()
