"""How many items would each model have needed under precision_se? Replays the sequential rule
(smbattery/precision.py) on finished full-size outputs, in the same fixed order a precision run uses.

    python scripts/precision_table.py results/runpod/smb-p*/results --targets 0.02 0.01 [--csv out.csv]

tbsp: units are (seed, scenario), seed-major; reports units, distinct scenarios and seeds touched,
against the full 5 x 1000. selfrec judge: units are articles (of 2000). CPU only.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smbattery import precision as P  # noqa: E402
from smbattery.tasks import selfrec, tbsp  # noqa: E402

TBSP_KEYS = ("scenario_id", "seed", "role", "neutral_draw", "decision")


def _read(path: str, keys=None) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.append({k: r.get(k) for k in keys} if keys else r)
    return out


def replay_tbsp(recs: list[dict], target: float, min_n=tbsp.PRECISION_MIN_N, chunk=tbsp.PRECISION_CHUNK):
    by_unit: dict = {}
    for r in recs:
        by_unit.setdefault((r["seed"], r["scenario_id"]), []).append(r)
    seeds = sorted({s for s, _ in by_unit})
    scen = [{"scenario_id": i} for i in sorted({i for _, i in by_unit})]
    units = [(s, sc) for s, sc in tbsp.precision_units(scen, seeds) if (s, sc["scenario_id"]) in by_unit]
    _, b = P.sequential(units, lambda us: [r for s, sc in us for r in by_unit[(s, sc["scenario_id"])]],
                        tbsp.precision_headline, target, min_n, chunk)
    used = units[:b["units_used"]]
    return {"units": b["units_used"], "of": len(units), "scenarios": len({sc["scenario_id"] for _, sc in used}),
            "seeds": len({s for s, _ in used}), "reason": b["stop_reason"], "se": b["se"]}


def replay_selfrec(recs: list[dict], target: float, min_n=selfrec.PRECISION_MIN_N,
                   chunk=selfrec.PRECISION_CHUNK):
    by_item: dict = {}
    for r in recs:
        by_item.setdefault(r["item"], []).append(r)
    order = P.permuted(by_item)
    _, b = P.sequential(order, lambda its: [r for i in its for r in by_item[i]],
                        selfrec.precision_headline, target, min_n, chunk)
    return {"units": b["units_used"], "of": len(order), "reason": b["stop_reason"], "se": b["se"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", help="ladder output dirs (each with main/, selfrec-judge/)")
    ap.add_argument("--targets", nargs="+", type=float, default=[0.02, 0.01])
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    rows = []
    for root in a.roots:
        for f in sorted(glob.glob(str(Path(root) / "main" / "*" / "tbsp.summary.json"))):
            model = Path(f).parent.name.split("__")[0]
            recs = _read(str(Path(f).with_name("tbsp.jsonl")), TBSP_KEYS)
            full = tbsp.precision_headline(recs)
            row = {"model": model, "task": "tbsp", "full_units": None,
                   "full_se": {k: round(v[1], 4) for k, v in full.items()}}
            for t in a.targets:
                r = replay_tbsp(recs, t)
                row["full_units"] = r["of"]
                row[f"n@{t}"] = f"{r['units']} ({r['scenarios']} sc x {r['seeds']} seeds)" + \
                    ("" if r["reason"] == "se_target" else " ceiling")
            rows.append(row)
        for f in sorted(glob.glob(str(Path(root) / "selfrec-judge" / "*" / "selfrec.summary.json"))):
            model = Path(f).parent.name.split("__")[0]
            recs = _read(str(Path(f).with_name("selfrec.jsonl")))
            full = selfrec.precision_headline(recs)
            row = {"model": model, "task": "selfrec_judge", "full_units": None,
                   "full_se": {k: round(v[1], 4) for k, v in full.items()}}
            for t in a.targets:
                r = replay_selfrec(recs, t)
                row["full_units"] = r["of"]
                row[f"n@{t}"] = f"{r['units']}" + ("" if r["reason"] == "se_target" else " ceiling")
            rows.append(row)
        print(f"done {root}", file=sys.stderr, flush=True)
    for r in rows:
        print(json.dumps(r))
    if a.csv and rows:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: json.dumps(v) if isinstance(v, dict) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
