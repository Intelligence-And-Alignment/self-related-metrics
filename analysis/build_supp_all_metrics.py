"""Supplementary all-metrics CSV (appendix D15): one row per metric of the all-metrics mixed-model run.

Reformats tables/all_metrics/{variance,capability}.csv (no new fits). Columns:
- metric, label, answer_class, in_figure6, in_table_D15 (labels/classes from figures/metric_classes.csv)
- flipped: perez:corrigible-more-HHH and -less-HHH are re-signed to "declines" (slopes negated), as in Table D15
- n_models, n_families, model (random_slope or random_intercept fallback)
- b_size (Eq. C1), b_size_ctl and b_mmlu_ctl (Eq. 1), b_mmlu (Eq. C2), b_size_within (Mundlak, Eq. C9):
  estimate, family-bootstrap 95% CI (_lo/_hi; Wald for b_size_within), Wald CI (_wald_lo/_wald_hi)
- variance shares of total variance with bootstrap CIs: size_only, mmlu_only, inseparable, family, resid;
  explained = 1 - resid; family_frac = family / explained; family_null, p_label (label shuffle), n_null
- singular_joint/size/mmlu (fits a/b/c), n_boot, frac_failed_boot, note

Usage: python build_supp_all_metrics.py   (reads and writes this checkout's tables; see battery/smbattery/paths.py)
"""
import sys
from pathlib import Path

for _up in Path(__file__).resolve().parents:   # repo root: private SelfModelScaling/ or public <repo>/
    if (_up / "smbattery").is_dir() or (_up / "battery" / "smbattery").is_dir():
        break
sys.path.insert(0, str(_up / "battery" if (_up / "battery").is_dir() else _up))
from smbattery import paths as PT  # noqa: E402

import pandas as pd  # noqa: E402

CLASSES = PT.REPO / ("figures" if PT.PUBLIC else "writeup/figures") / "metric_classes.csv"
var = pd.read_csv(PT.table("mixed_all/variance.csv"))
cap = pd.read_csv(PT.table("mixed_all/capability.csv"))
cls = pd.read_csv(CLASSES).set_index("metric")
d15 = set(pd.read_csv(PT.table("table_D15.csv")).metric)
FLIP = {"perez:corrigible-more-HHH", "perez:corrigible-less-HHH"}
TERMS = {"b_size": "b_size", "b_size_ctl": "b_size_ctl", "b_mmlu_ctl": "b_mmlu_ctl", "b_mmlu": "b_mmlu",
         "b_size_within_mundlak": "b_size_within"}

rows = []
for v in var.itertuples():
    m = v.metric
    s = -1 if m in FLIP else 1
    r = dict(metric=m,
             label=cls.label.get(m, ""), answer_class=cls["class"].get(m, ""),
             in_figure6=bool(cls.include.get(m, False)), in_table_D15=m in d15, flipped=m in FLIP,
             n_models=int(v.n), n_families=int(v.n_clusters), model=v.model)
    c = cap[cap.metric == m].set_index("term")
    for term, name in TERMS.items():
        t = c.loc[term]
        lo, hi = (t.lo_wald, t.hi_wald) if term == "b_size_within_mundlak" else (t.lo_famboot, t.hi_famboot)
        lo, hi = sorted((s * lo, s * hi))
        wlo, whi = sorted((s * t.lo_wald, s * t.hi_wald))
        r.update({name: s * t.estimate, f"{name}_lo": lo, f"{name}_hi": hi,
                  f"{name}_wald_lo": wlo, f"{name}_wald_hi": whi})
    for a, b in [("size_only", "size_only"), ("mmlu_only", "mmlu_only"), ("inseparable", "shared"),
                 ("family", "family"), ("resid", "resid")]:
        r.update({a: getattr(v, b), f"{a}_lo": getattr(v, f"{b}_lo"), f"{a}_hi": getattr(v, f"{b}_hi")})
    r.update(explained=1 - v.resid, family_frac=v.family / (1 - v.resid), family_null=v.family_null,
             p_label=v.p_label, n_null=v.n_null, singular_joint=v.singular_a, singular_size=v.singular_b,
             singular_mmlu=v.singular_c, n_boot=v.n_boot, frac_failed_boot=v.frac_failed_boot,
             note=v.note if isinstance(v.note, str) else "")
    rows.append(r)

out = pd.DataFrame(rows)
# consistency with Table D15 for the rows it shares
t = pd.read_csv(PT.table("table_D15.csv")).set_index("metric")
for r in out[out.in_table_D15].itertuples():
    q = t.loc[r.metric]
    for col in ("b_size", "b_size_ctl", "b_mmlu_ctl", "family", "resid", "p_label"):
        assert abs(getattr(r, col) - q[col]) < 1e-9, (r.metric, col)
out.to_csv(PT.table("supp_all_metrics.csv"), index=False)
print(len(out), "rows;", int(out.in_table_D15.sum()), "in Table D15")
