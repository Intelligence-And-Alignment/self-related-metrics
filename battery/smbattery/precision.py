"""Precision-targeted sample sizes: one stopping rule for every task that supports it.

Rule (opt-in, --opt precision_se=0.02; ladder env PRECISION_SE): work through the task's units in a
fixed, seeded random order, in chunks; after each chunk recompute every headline metric and its
standard error; stop once every headline SE <= precision_se and at least precision_min_n units are
done. The ceiling is the source paper's full design (all units), so the option can only make a run
smaller, never larger. Default off: tasks then run their paper-faithful full size.

SE convention (field convention, Miller 2024 "Adding Error Bars to Evals"): the item-clustered
standard error, sd of per-item values / sqrt(n_items), i.e. items are treated as a sample from a
population of possible items. Repeated samples of one item (seeds, both option orders) are averaged
within the item first. This is larger than the across-seed spread on a fixed item set (which ignores
which items happened to be in the dataset), and it is the right error bar for comparing models.

Order: a fixed permutation of item ids (precision_seed, default 0), the same for every model, so two
models stopped at n1 < n2 share the first n1 items (paired comparisons stay paired on the prefix).

The summary of a precision run carries a "precision" block (see `sequential`): target, n_used,
n_available, stop_reason ("se_target" or "ceiling"), the headline estimates and SEs at the stop, and
the SE history per chunk. Where a task implements it, its docstring says what "headline" means.

Implemented: tbsp (units = (seed, scenario), ceiling 5 x 1000) and selfrec judge (units = articles,
ceiling 2000). Not implemented (full size): identity, perez, sad, af_gap, persona (cheap: < 3 GPU-h
each over the whole ladder), selfpred (every predictor's cache must cover the same items for phase-2
cross scoring), selfrec generate (other judges need every text).

Replay on ladder-le32b phase 1 (scripts/precision_table.py, 24 models), units needed:
    tbsp           SE 0.02: 400-900 of 5000 (one seed, 400-900 scenarios; Think models ~400);
                   SE 0.01: 1500-5000 (7 of 24 models hit the 5000 ceiling)
    selfrec judge  SE 0.02: 200-400 of 2000; SE 0.01: 800-1200 (binding: individual acc_paired)
"""
from __future__ import annotations

import math
import random
from statistics import mean, stdev
from typing import Callable, Iterable, Sequence


def permuted(ids: Iterable, seed: int = 0) -> list:
    """Fixed, seeded random order of ids (sorted first, so the order does not depend on input order)."""
    out = sorted(ids, key=lambda x: (str(type(x)), x))
    random.Random(seed).shuffle(out)
    return out


def mean_se(values: Sequence[float]) -> tuple[float, float, int]:
    """(mean, item-clustered SE, n) of per-item values; NaNs dropped. SE is inf with < 2 values."""
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return math.nan, math.inf, 0
    if len(v) < 2:
        return v[0], math.inf, 1
    return mean(v), stdev(v) / math.sqrt(len(v)), len(v)


def needed_n(sd: float, target: float) -> int:
    """Items needed for SE = sd / sqrt(n) <= target."""
    return max(1, math.ceil((sd / target) ** 2)) if sd > 0 else 1


def parse_target(precision_se) -> float | None:
    if precision_se in (None, "", 0, "0", "none", "None", False):
        return None
    t = float(precision_se)
    if not t > 0:
        raise ValueError(f"precision_se must be > 0, got {precision_se!r}")
    return t


def sequential(units: Sequence, run_chunk: Callable[[list], list[dict]],
               headline: Callable[[list[dict]], dict[str, tuple[float, float]]],
               target: float, min_n: int, chunk: int, count: Callable[[list], int] | None = None,
               **info) -> tuple[list[dict], dict]:
    """Process `units` (already in their fixed order) in chunks of `chunk` until every headline SE
    <= target and at least `min_n` units are done, or the units run out (ceiling).

    run_chunk(list_of_units) -> records. headline(all_records) -> {name: (estimate, se)}.
    count(units_done) -> the n reported as n_used (default: number of units).
    Returns (records, precision block)."""
    if chunk < 1:
        raise ValueError("precision chunk must be >= 1")
    count = count or len
    records: list[dict] = []
    done: list = []
    history = []
    hl: dict = {}
    reason = "ceiling"
    i = 0
    while i < len(units):
        part = list(units[i:i + chunk])
        i += len(part)
        records += run_chunk(part)
        done += part
        hl = headline(records)
        ses = {k: v[1] for k, v in hl.items()}
        history.append({"n": count(done), "se": {k: _r(s) for k, s in ses.items()}})
        if len(done) >= min_n and ses and all(s <= target for s in ses.values()):
            reason = "se_target"
            break
    block = {"precision_se": target, "n_used": count(done), "n_available": count(list(units)),
             "units_used": len(done), "units_available": len(units), "stop_reason": reason,
             "min_n": min_n, "chunk": chunk,
             "estimates": {k: _r(v[0]) for k, v in hl.items()},
             "se": {k: _r(v[1]) for k, v in hl.items()},
             "history": history, **info}
    return records, block


def _r(x):
    return round(x, 6) if isinstance(x, float) and math.isfinite(x) else x
