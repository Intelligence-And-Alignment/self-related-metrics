"""Where derived tables live, in either repository layout.

Private (working) layout, package at SelfModelScaling/smbattery:
    tables/supporting/<name>               pipeline and mixed-model outputs
    tables/human_ratings...            human ratings and their analysis
    writeup/appendix/<name>               appendix tables built from the above
    figures/out/<name>            figure-table outputs
Public layout, package at <repo>/battery/smbattery:
    tables/<name>                         headline tables (CORE)
    tables/all_metrics/...                mixed-model fits for every metric
    tables/human_ratings/...              human ratings, protocol and their analysis
    tables/supporting/<name>              everything else: robustness checks, fit inputs, appendix tables

Code asks for a table by its logical name (its private path relative to tables/supporting/, or one of the
special names below) through `table(name)`; the same name resolves in both layouts. `public_path(name)` gives the
public repo-relative path and is used by the export script to rewrite path strings in R and Markdown files.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # SelfModelScaling/ (private) or <repo>/battery (public)
PUBLIC = ROOT.name == "battery"
REPO = ROOT.parent if PUBLIC else ROOT               # repo root: where tables/, analysis/, figures/ live (public)
RUN_METADATA = ROOT / ("run_metadata" if PUBLIC else "results")   # ladder_manifest.jsonl files, by venue

# Shown at the top of tables/ (public). Everything not listed here or under a prefix below goes to supporting/.
CORE = {
    "tidy.csv", "mmlu_pro.csv", "mixed_slopes.csv", "mixed_capability.csv", "mixed_variance.csv",
    "table_D15.csv",
}
RENAME = {"roster_A1.csv": "models.csv"}
# Logical names whose private home is not tables/supporting.
PRIVATE_SPECIAL = {
    "table_D15.csv": "tables/table_D15.csv",
    "table_D15.md": "tables/supporting/table_D15.md",
    "supp_all_metrics.csv": "tables/all_metrics/supp_all_metrics.csv",
    "roster_A1.csv": "tables/models.csv",
    "olmo_A2.csv": "tables/supporting/olmo_A2.csv",
    "tables_A.md": "writeup/appendix/tables_A.md",
    "Table01_Metrics.csv": "tables/supporting/Table01_Metrics.csv",
}
# Logical-name prefixes (directories) and their homes: (private, public).
PREFIXES = {
    "goalguard_read": ("tables/human_ratings", "tables/human_ratings"),
    "mixed_all": ("tables/all_metrics", "tables/all_metrics"),
    "capability": ("tables/supporting/capability", "tables/supporting/capability"),
}


def public_path(name: str) -> str:
    """Public repo-relative path for a logical table name ('' = the supporting folder)."""
    name = name.strip("/")
    if name == "supp_all_metrics.csv":
        return "tables/all_metrics/supp_all_metrics.csv"
    head, _, rest = name.partition("/")
    if head in PREFIXES:
        return "/".join(p for p in (PREFIXES[head][1], rest) if p)
    if name in CORE:
        return f"tables/{name}"
    if name in RENAME:
        return f"tables/{RENAME[name]}"
    return "/".join(p for p in ("tables/supporting", name) if p)


def private_path(name: str) -> str:
    name = name.strip("/")
    if name in PRIVATE_SPECIAL:
        return PRIVATE_SPECIAL[name]
    head, _, rest = name.partition("/")
    if head in PREFIXES:
        return "/".join(p for p in (PREFIXES[head][0], rest) if p)
    return "/".join(p for p in ("tables", name) if p)


def table(name: str = "") -> Path:
    """Absolute path of a table (or table directory) by logical name, in whichever layout this checkout has."""
    return REPO / (public_path(name) if PUBLIC else private_path(name))


def rel(p) -> str:
    """A path as a forward-slash string relative to the package root when it lies under it (for tidy.source)."""
    p = Path(p)
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()
