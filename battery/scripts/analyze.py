"""Step-1 analysis of the self-model battery (smbattery/analysis): tidy table, scaling curves and fits,
cross-behaviour structure, equivalent-size inverse, tables/supporting/report.md. CPU only.

    python scripts/analyze.py                         # default roots: results/runpod/smb-fin-*, smb-p*, smb-ph2-*
    python scripts/analyze.py --roots A/results B/results --out tables --x params --n-boot 1000

Roots are searched in order and the first root holding a model's file wins: put superseding runs first.
Phase-2 outputs (selfrec-cross/, selfrec-crossjudge.json, selfpred-score/) and judged files
(af_gap.judged.*, sad.judged.*) are picked up whenever present and skipped otherwise.
Run locally under scripts/run_limited.py (set PYTHONPATH to SelfModelScaling/).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smbattery.analysis import pipeline  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--roots", nargs="+", default=None, help="result dirs, superseding first")
    ap.add_argument("--out", default=None, help="output dir (default tables)")
    ap.add_argument("--x", choices=["non_embedding", "params"], default="non_embedding",
                    help="x axis for fits and the inverse (default: non-embedding params, Kaplan-style)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--mixed-all", action="store_true",
                    help="also fit the mixed-model capability control for every metric (tables/all_metrics/)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)
    res = pipeline.run(a.roots, a.out, a.x, a.n_boot, verbose=not a.quiet, mixed_all=a.mixed_all)
    print(f"wrote {res['out'] / 'report.md'}")


if __name__ == "__main__":
    main()
