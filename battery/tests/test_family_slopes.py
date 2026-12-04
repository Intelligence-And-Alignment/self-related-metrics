"""Family-clustered slope uncertainty (fits.family_bootstrap) and the lme4 random-slope model (fits.mixed_slopes)
on synthetic data with known family structure."""
import math
import subprocess

import numpy as np
import pandas as pd
import pytest

from smbattery.analysis import fits as F

SIZES = (0.5, 2.0, 8.0, 32.0)


def _clustered(n_fam=15, slope=0.1, slope_sd=0.08, int_sd=0.1, noise=0.01, singletons=0, seed=0):
    """Families with their own slopes and intercepts (true mean slope `slope`), plus single-model families."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_fam):
        a, b = 0.3 + rng.normal(0, int_sd), slope + rng.normal(0, slope_sd)
        for s in SIZES:
            rows.append({"family": f"f{k:02d}", "x": math.log10(s), "y": a + b * math.log10(s) + rng.normal(0, noise)})
    for k in range(singletons):
        s = SIZES[k % len(SIZES)]
        rows.append({"family": f"s{k:02d}", "x": math.log10(s),
                     "y": 0.3 + rng.normal(0, int_sd) + slope * math.log10(s) + rng.normal(0, noise)})
    return pd.DataFrame(rows)


def _tidy(d, metric="m"):
    return pd.DataFrame({"model": [f"{f}-{i}" for i, f in enumerate(d.family)], "family": d.family,
                         "is_main": True, "released": True, "metric": metric, "value": d.y,
                         "non_embedding_params_b": 10 ** d.x, "se": 0.01, "chance": np.nan, "series": d.family})


def test_closed_form_matches_ols_fits():
    d = _clustered(singletons=3)
    gi = pd.factorize(d.family)[0]
    assert F._slope_closed_form(d.x.values, d.y.values, gi, fe=False) == pytest.approx(
        F.fit_linear(d.x, d.y)["theta"][1], rel=1e-10)
    assert F._slope_closed_form(d.x.values, d.y.values, gi, fe=True) == pytest.approx(
        F.fit_linear_fe(d.x, d.y, d.family)["theta"][-1], rel=1e-10)


@pytest.mark.parametrize("fe", [False, True])
def test_famboot_wider_than_t_when_family_slopes_vary(fe):
    # int_sd=0: with every family at the same sizes, intercept scatter is orthogonal to x but still inflates the
    # pooled t-interval's residual SD; this test isolates slope variation, which the t-interval ignores.
    d = _clustered(slope_sd=0.08, int_sd=0.0, noise=0.01)
    fit = F.fit_linear_fe(d.x, d.y, d.family) if fe else F.fit_linear(d.x, d.y)
    b, _, lo, hi = F.slope_ci(fit)
    fb = F.family_bootstrap(d.x, d.y, d.family, fe=fe, n_boot=1000, seed=1)
    assert fb["b_hi_famboot"] - fb["b_lo_famboot"] > 1.25 * (hi - lo)   # ~1.5x here (4 sizes per family)
    assert fb["b_lo_famboot"] < b < fb["b_hi_famboot"]


def test_famboot_close_to_t_when_no_family_structure():
    """With iid errors and a common slope the family bootstrap should not inflate the CI much."""
    d = _clustered(slope_sd=0.0, int_sd=0.0, noise=0.05, n_fam=20)
    b, _, lo, hi = F.slope_ci(F.fit_linear(d.x, d.y))
    fb = F.family_bootstrap(d.x, d.y, d.family, fe=False, n_boot=1000, seed=2)
    ratio = (fb["b_hi_famboot"] - fb["b_lo_famboot"]) / (hi - lo)
    assert 0.6 < ratio < 1.5


def test_singletons_counted_as_clusters_and_inert_in_fe():
    d = _clustered(n_fam=6, singletons=4)
    pooled = F.family_bootstrap(d.x, d.y, d.family, fe=False, n_boot=300, seed=0)
    fe = F.family_bootstrap(d.x, d.y, d.family, fe=True, n_boot=300, seed=0)
    assert pooled["n_clusters"] == fe["n_clusters"] == 10
    assert fe["n_clusters_informative"] == 6 and "n_clusters_informative" not in pooled
    # singletons do not move the FE point estimate
    base = F.fit_linear_fe(d.x, d.y, d.family)["theta"][-1]
    multi = d[d.family.str.startswith("f")]
    assert F.fit_linear_fe(multi.x, multi.y, multi.family)["theta"][-1] == pytest.approx(base, rel=1e-10)


def test_fe_unidentified_draws_counted():
    """One multi-size family among singletons: draws that miss it have no FE slope."""
    d = _clustered(n_fam=1, singletons=5)
    fb = F.family_bootstrap(d.x, d.y, d.family, fe=True, n_boot=500, seed=0)
    # P(miss the one informative family in 6 draws) = (5/6)^6 ~ 0.33
    assert 0.2 < fb["frac_unident_famboot"] < 0.46
    assert np.isfinite(fb["b_lo_famboot"])


def test_duplicated_family_gets_separate_intercepts():
    d = _clustered(n_fam=3)
    gi = pd.factorize(d.family)[0]
    members = [np.flatnonzero(gi == j) for j in range(3)]
    idx, ids = F.resample_families(members, np.array([0, 0, 2]))
    assert len(np.unique(ids)) == 3 and len(idx) == 3 * len(SIZES)
    assert set(ids[: len(SIZES)]) == {0} and set(ids[len(SIZES): 2 * len(SIZES)]) == {1}
    fe = F.fit_linear_fe(d.x.values[idx], d.y.values[idx], ids)
    assert len(fe["groups"]) == 3            # three intercepts, two of them for the same family
    assert fe["theta"][0] == pytest.approx(fe["theta"][1])
    assert F._slope_closed_form(d.x.values[idx], d.y.values[idx], ids, fe=True) == pytest.approx(fe["theta"][-1])


def test_scaling_fits_adds_famboot_columns_without_changing_t_columns():
    df = _tidy(_clustered(singletons=2))
    a, _, _ = F.scaling_fits(df, ["m"], n_boot=0)
    b, _, _ = F.scaling_fits(df, ["m"], n_boot=300)
    for col in ("b", "b_se", "b_lo", "b_hi", "n"):
        assert np.allclose(a[col].values, b[col].values, equal_nan=True)
    pooled = b[(b.scope == "pooled") & (b.kind == "linear")].iloc[0]
    fe = b[b.scope == "pooled_fe"].iloc[0]
    assert pooled.n_clusters == 17 and fe.n_clusters_informative == 15
    assert pooled.b_lo_famboot < pooled.b < pooled.b_hi_famboot
    assert np.isnan(pooled.n_clusters_informative)


def _have_lme4():
    rs = F._rscript()
    if rs is None:
        return False
    return subprocess.run([rs, "-e", "library(lme4)"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _have_lme4(), reason="Rscript with lme4 not available")
def test_mixed_slopes_recovers_mean_slope_and_slope_sd(tmp_path):
    d = _clustered(n_fam=15, slope=0.1, slope_sd=0.06, noise=0.01, singletons=3, seed=3)
    df = _tidy(d)
    res = F.mixed_slopes(df, ["m"], tmp_path, n_boot=60, cores=1)
    r = res.iloc[0]
    assert r.model == "random_slope" and r.n_clusters == 18 and r.n == len(d)
    assert abs(r.b - 0.1) < 0.05
    assert 0.02 < r.sd_slope_family < 0.12
    assert r.b_lo_famboot < r.b < r.b_hi_famboot
    assert r.b_lo_wald < r.b < r.b_hi_wald
    assert (tmp_path / "mixed_slopes.csv").exists()


@pytest.mark.skipif(not _have_lme4(), reason="Rscript with lme4 not available")
def test_mixed_slopes_falls_back_to_random_intercept(tmp_path):
    """Too few rows for random slopes (n <= number of random effects): random intercept, with a note."""
    d = _clustered(n_fam=2, singletons=8, seed=4)
    res = F.mixed_slopes(_tidy(d), ["m"], tmp_path, n_boot=0, cores=1)
    r = res.iloc[0]
    assert r.model == "random_intercept" and "random slope failed" in r.note
    assert np.isnan(r.sd_slope_family)


@pytest.mark.skipif(not _have_lme4(), reason="Rscript with lme4 not available")
def test_mixed_slopes_writes_bootstrap_draws(tmp_path):
    d = _clustered(n_fam=10, slope=0.1, slope_sd=0.05, noise=0.01, seed=5)
    res = F.mixed_slopes(pd.concat([_tidy(d, "m1"), _tidy(d, "m2")]), ["m1", "m2"], tmp_path, n_boot=40, cores=1)
    dr = pd.read_csv(tmp_path / "mixed_slopes_draws.csv")
    assert list(dr.columns) == ["metric", "a", "b"] and set(dr.metric) == {"m1", "m2"}
    r = res.set_index("metric").loc["m1"]
    g = dr[dr.metric == "m1"]
    assert len(g) == round(40 * (1 - r.frac_failed_boot))
    assert np.quantile(g.b, 0.025) == pytest.approx(r.b_lo_famboot)
    # a is the intercept at the centred origin: near the mean outcome, not the x = 0 intercept
    assert abs(g.a.median() - r.a) < 0.05 and abs(r.a - d.y.mean()) < 0.05


# ---------------------------------------------------------------- mixed capability control / variance split

def _cap_data(n_fam=16, b_x=0.1, b_c=0.05, rho=0.6, fam_sd=0.1, slope_sd=0.0, resid_sd=0.05, singletons=3, seed=0):
    """Families at four sizes; capability c (per 10 points) correlated with size; family intercepts (and slopes)."""
    rng = np.random.default_rng(seed)
    recs = []
    fams = [(f"f{k:02d}", SIZES) for k in range(n_fam)] + [(f"s{k:02d}", (SIZES[k % 4],)) for k in range(singletons)]
    for fam, sizes in fams:
        a, s = rng.normal(0, fam_sd), rng.normal(0, slope_sd)
        for sz in sizes:
            x = math.log10(sz)
            c = 4.0 + rho * (x - 0.6) / 0.6 + math.sqrt(1 - rho ** 2) * rng.normal()
            recs.append({"family": fam, "x": x, "c": c, "y": 0.5 + a + (b_x + s) * x + b_c * c + rng.normal(0, resid_sd)})
    d = pd.DataFrame(recs)
    df = _tidy(d)
    cap = pd.Series(d.c.values / 10.0, index=df.model.values)
    return d, df, cap


@pytest.mark.skipif(not _have_lme4(), reason="Rscript with lme4 not available")
def test_mixed_capability_shares_sum_to_one_and_recover_family(tmp_path):
    d, df, cap = _cap_data(fam_sd=0.1, resid_sd=0.05, seed=1)
    sl, var = F.mixed_capability(df, ["m"], cap, tmp_path, n_boot=40, n_null=40, cores=1)
    r = var.iloc[0]
    parts = r.shared + r.size_only + r.mmlu_only + r.family + r.resid
    assert parts == pytest.approx(1.0, abs=1e-9)
    xc = d.x - d.x.mean()
    fixed = 0.1 * xc + 0.05 * (d.c - d.c.mean())
    true_family = 0.1 ** 2 / (fixed.var() + 0.1 ** 2 + 0.05 ** 2)
    assert abs(r.family - true_family) < 0.15
    assert r.family_null < r.family and r.p_label < 0.1
    assert r.n_clusters == 19 and r.r_size_mmlu > 0.3
    assert r.family_lo <= r.family <= r.family_hi
    s = sl.set_index("term")
    assert abs(s.loc["b_size_ctl", "estimate"] - 0.1) < 0.05 and abs(s.loc["b_mmlu_ctl", "estimate"] - 0.05) < 0.03
    assert "b_size_within_mundlak" in s.index
    # (b) is the mixed_slopes model: same slope
    ms = F.mixed_slopes(df, ["m"], tmp_path, n_boot=0, cores=1).iloc[0]
    if ms.model == r.model:
        assert s.loc["b_size", "estimate"] == pytest.approx(ms.b, rel=1e-6)


@pytest.mark.skipif(not _have_lme4(), reason="Rscript with lme4 not available")
def test_mixed_capability_commonality_signs(tmp_path):
    # both effects positive with positively correlated predictors: shared > 0
    _, df, cap = _cap_data(b_x=0.1, b_c=0.05, rho=0.8, seed=2)
    _, var = F.mixed_capability(df, ["m"], cap, tmp_path, n_boot=0, n_null=0, cores=1)
    assert var.iloc[0].shared > 0
    # opposite signs with positively correlated predictors: suppression, shared < 0
    _, df, cap = _cap_data(b_x=0.1, b_c=-0.06, rho=0.8, seed=3)
    _, var = F.mixed_capability(df, ["m"], cap, tmp_path, n_boot=0, n_null=0, cores=1)
    r = var.iloc[0]
    assert r.shared < 0 and r.size_only > 0 and r.mmlu_only > 0


@pytest.mark.skipif(not _have_lme4(), reason="Rscript with lme4 not available")
def test_mixed_all_reproduces_panel_files_and_writes_outputs(tmp_path, monkeypatch):
    from smbattery.analysis import mixed_all as MA
    d1, df1, cap = _cap_data(seed=6)
    df2 = df1.assign(metric="m2", value=df1.value * 2)
    tidy = pd.concat([df1, df2], ignore_index=True)
    # existing panel files, as the pipeline writes them
    F.mixed_capability(tidy, ["m"], cap, tmp_path, n_boot=30, n_null=20, cores=1)
    monkeypatch.setattr(MA, "perez_split_frame", lambda t: pd.DataFrame())
    res = MA.run(tidy, cap, tmp_path / "mixed_all", panel=["m"], n_boot_panel=30, n_boot=20, n_null=20, cores=1,
                 goalguard=False)
    out = tmp_path / "mixed_all"
    for f in ("capability.csv", "variance.csv", "points.csv", "compare_existing.csv", "README.md"):
        assert (out / f).exists(), f
    assert not list(out.glob("mixed_capability_*.csv"))
    v = res["variance"].set_index("metric")
    assert set(v.index) == {"m", "m2"} and set(v.source) == {"tidy"}
    # shares are scale-invariant: m2 = 2 m
    assert v.loc["m2", "family"] == pytest.approx(v.loc["m", "family"], rel=1e-4)
    assert res["compare"].set_index("metric").loc["m", "identical"]
