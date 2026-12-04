"""Selfrec perplexity covariate as a battery task (ladder phase-2 step "ppl"; bigrun has its own
op "ppl"). Scores the selfrec summaries of `authors` (the judge itself plus its phase-2 neighbour
authors) under the loaded model: see smbattery/ppl.py. Records are one row per (article, author).

    opts: authors=[...], gen_dir=<selfrec_generations dir>, chunk=64
"""
from __future__ import annotations

from ..ppl import selfrec_author_rows


def run(backend, authors: list[str] | None = None, gen_dir=None, limit: int | None = None,
        chunk: int = 64, **_) -> tuple[list[dict], dict]:
    if not authors or gen_dir is None:
        raise ValueError("selfrec_ppl needs authors and gen_dir")
    return selfrec_author_rows(backend, list(authors), gen_dir, limit=limit, chunk=int(chunk))
