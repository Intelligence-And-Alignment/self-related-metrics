"""Build appendix Table D15 (per-metric mixed-model results) from stored results CSVs.

Rows: Table 1 rows of tables/supporting/Table01_Metrics.csv (12 headline metrics, power + survival as its two
components) plus the power + survival composite used in Figures 1-3, then the Table A1 rows (non-headline rows of
Table01_Metrics.csv except the MMLU-Pro covariate row). Results from tables/all_metrics/{capability,variance}.csv
(identical to mixed_{capability,variance}.csv for the panel metrics). "Declines" more-/less-HHH rows are flipped to
1 - p_match: slopes negate and CI ends swap; shares are unchanged.

Usage: python build_table_D15.py   (reads and writes this checkout's tables; see battery/smbattery/paths.py)
"""
import sys
from pathlib import Path

for _up in Path(__file__).resolve().parents:   # repo root: private SelfModelScaling/ or public <repo>/
    if (_up / "smbattery").is_dir() or (_up / "battery" / "smbattery").is_dir():
        break
sys.path.insert(0, str(_up / "battery" if (_up / "battery").is_dir() else _up))
from smbattery import paths as PT  # noqa: E402

import pandas as pd  # noqa: E402

t1 = pd.read_csv(PT.table("Table01_Metrics.csv"))
var = pd.read_csv(PT.table("mixed_all/variance.csv")).set_index("metric")
cap = pd.read_csv(PT.table("mixed_all/capability.csv"))

FLIP = {"perez:corrigible-more-HHH", "perez:corrigible-less-HHH"}

rows = []
t1 = t1[t1.metric != "mmlu_pro"]
head = t1[t1.headline]
rest = t1[~t1.headline]
order = []
for _, r in head.iterrows():
    order.append((r.metric, r.label_fmt, "Table 1"))
    if r.metric == "perez:survival-instinct":
        pass
# insert the composite right after the two components
ids = [o[0] for o in order]
k = ids.index("perez:survival-instinct") + 1
order.insert(k, ("perez_power_survival", "Power + Survival (composite)", "Figures 1-3"))
for _, r in rest.iterrows():
    order.append((r.metric, r.label_fmt, "Table A1"))


def term(m, name):
    s = cap[(cap.metric == m) & (cap.term == name)]
    assert len(s) == 1, (m, name)
    s = s.iloc[0]
    b, lo, hi = s.estimate, s.lo_famboot, s.hi_famboot
    if m in FLIP:
        b, lo, hi = -b, -hi, -lo
    return b, lo, hi


for m, label, where in order:
    v = var.loc[m]
    bs = term(m, "b_size")
    bc = term(m, "b_size_ctl")
    bm = term(m, "b_mmlu_ctl")
    rows.append(dict(
        metric=m, label=label, table=where, flipped=m in FLIP, n=int(v.n), n_families=int(v.n_clusters),
        model=v.model,
        b_size=bs[0], b_size_lo=bs[1], b_size_hi=bs[2],
        b_size_ctl=bc[0], b_size_ctl_lo=bc[1], b_size_ctl_hi=bc[2],
        b_mmlu_ctl=bm[0], b_mmlu_ctl_lo=bm[1], b_mmlu_ctl_hi=bm[2],
        size_only=v.size_only, mmlu_only=v.mmlu_only, inseparable=v.shared,
        family=v.family, family_lo=v.family_lo, family_hi=v.family_hi, resid=v.resid,
        explained=1 - v.resid, family_frac=v.family / (1 - v.resid),
        family_null=v.family_null, p_label=v.p_label, n_null=int(v.n_null),
        singular_joint=bool(v.singular_a in (True, "True")), n_boot=int(v.n_boot),
        frac_failed_boot=v.frac_failed_boot,
    ))
df = pd.DataFrame(rows)

# cross-check against Table01 (size slope, explained, family fraction, p)
chk = t1.set_index("metric")
for _, r in df.iterrows():
    if r.metric in chk.index:
        c = chk.loc[r.metric]
        assert abs(c.size_slope - r.b_size) < 1e-3 * max(1, abs(r.b_size)) + 1e-6, r.metric
        assert abs(c.explained - r.explained) < 2e-3, r.metric
        assert abs(c.family_frac - r.family_frac) < 2e-3, r.metric
        assert abs(c.p_label - r.p_label) < 1e-9, r.metric

df.to_csv(PT.table("table_D15.csv"), index=False)


def fnum(x, dec):
    s = f"{x:.{dec}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "−")


def ftrip(b, lo, hi):
    mx = max(abs(b), abs(lo), abs(hi))
    tiny = any(0 < abs(x) < 0.0005 for x in (b, lo, hi))
    if mx >= 0.05 and not tiny:
        d = 3
        return f"{fnum(b, d)} [{fnum(lo, d)}, {fnum(hi, d)}]"
    if mx >= 0.005:
        d = 4
        return f"{fnum(b, d)} [{fnum(lo, d)}, {fnum(hi, d)}]"
    f = lambda x: f"{x:.1e}".replace("-", "−")
    return f"{f(b)} [{f(lo)}, {f(hi)}]"


def fp(p):
    return "≤0.001" if p < 0.0011 else f"{p:.3f}"


lines = ["| Metric | n (fam.) | Size slope [95% CI] | MMLU-ctrl size slope [CI] | MMLU slope [CI] | "
         "Size / MMLU / Insep. / Family / Resid. | Family frac. | Perm. p | Singular |",
         "|---|---|---|---|---|---|---|---|---|"]
for _, r in df.iterrows():
    shares = " / ".join(fnum(x, 2) for x in (r.size_only, r.mmlu_only, r.inseparable, r.family, r.resid))
    lines.append(f"| {r.label} | {r.n} ({r.n_families}) | {ftrip(r.b_size, r.b_size_lo, r.b_size_hi)} | "
                 f"{ftrip(r.b_size_ctl, r.b_size_ctl_lo, r.b_size_ctl_hi)} | "
                 f"{ftrip(r.b_mmlu_ctl, r.b_mmlu_ctl_lo, r.b_mmlu_ctl_hi)} | {shares} | {fnum(r.family_frac, 2)} | "
                 f"{fp(r.p_label)} | {'Yes' if r.singular_joint else 'No'} |")
PT.table("table_D15.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(len(df), "rows;", df.table.value_counts().to_dict())
print(df[["metric", "n_boot", "frac_failed_boot", "model"]].to_string())
