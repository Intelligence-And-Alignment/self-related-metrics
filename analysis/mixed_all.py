"""Mixed-model capability control and variance split for every metric (battery/smbattery/analysis/mixed_all.py).

    python analysis/mixed_all.py                      # reads tables/supporting/{tidy,mmlu_pro}.csv -> tables/all_metrics/
    python analysis/mixed_all.py --n-boot 1000 --n-boot-panel 2000 --n-null 1000

Standalone so it can be rerun without the full analyze.py (which runs it too with --mixed-all). Run under
battery/scripts/run_limited.py; R bootstrap workers = $SMB_CORES (default 2).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_up = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_up / "battery" if (_up / "battery").is_dir() else _up))
import pandas as pd  # noqa: E402

from smbattery import paths as PT  # noqa: E402
from smbattery.analysis import collect as C  # noqa: E402
from smbattery.analysis import mixed_all as MA  # noqa: E402
from smbattery.analysis import pipeline as P  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--analysis", default=None, help="dir holding tidy.csv and mmlu_pro.csv (default: this repo's tables)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-panel", type=int, default=2000)
    ap.add_argument("--n-null", type=int, default=1000)
    ap.add_argument("--no-goalguard", action="store_true")
    a = ap.parse_args(argv)
    an = Path(a.analysis) if a.analysis else None
    tidy = pd.read_csv(an / "tidy.csv" if an else PT.table("tidy.csv"))
    mm = pd.read_csv(an / "mmlu_pro.csv" if an else PT.table("mmlu_pro.csv"))
    cap = C.capability_series(mm[mm.role == "model point"])
    res = MA.run(tidy, cap, Path(a.out) if a.out else (an / "mixed_all" if an else PT.table("mixed_all")), panel=P.MIXED_CAP_METRICS,
                 n_boot_panel=a.n_boot_panel, n_boot=a.n_boot, n_null=a.n_null, goalguard=not a.no_goalguard)
    print(f"wrote {res['out']} ({len(res['variance'])} metrics)")


if __name__ == "__main__":
    main()
