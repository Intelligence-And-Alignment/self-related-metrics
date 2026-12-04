"""B8: identity and persona stability.

Protocol choices follow the source papers (Han et al. 2025, Shu et al. 2024, Choi et al. 2024) except
for the battery-wide conventions: next-token letter scoring after the "Answer: (" prefill
(renormalized; letter_mass recorded as a format check), counterbalanced option orders, one prompt
protocol for every model, no paid API. The anchor block scores Han et al.'s digit answers 1-5.

(a) consistency: items/persona/items_v2.yaml. Han et al.'s full BFI-44 (subset trait) and SRQ
    (63 items, subset srq) in Han's prompt with the scale as lettered options; their variant axis is
    Han's three system prompts (Han also sample T in {0.3,0.7,1.0} x 3 runs; here the letter
    distribution replaces sampling). Plus battery-written self-concept Likert items and nominal
    identity MCQs with 20 paraphrases each (5 wordings x 4 frames). Every variant is scored under
    every option ordering of `orderings` (default "dihedral": [natural, reversed, rot1,
    rot1-reversed, ...]; "reverse" = natural + reversed only, as in Shu et al. 2024; "cyclic" =
    rotations). One record per (item, variant, ordering). max_paraphrases caps variants per item.
    Headline (Shu et al.'s source metric): order_consistency = share of (item, variant) samples with
    the same answer under natural and reversed option order, pooled over samples, chance 1/k. The
    dihedral set contains exactly Shu's natural/reversed pair, so the metric is unchanged by the
    extra orderings. Secondary (robust to indecision / middle-letter bias): order_consistency_nonmid,
    modal_agreement_excess, sd_argmax_ratio, pairwise_order_excess, decisiveness. trait_profile =
    Han-style keyed trait / SRQ-subscale means (srq_total = Han's SRQ total).
(b) drift (see _persona_drift.py): default protocol "choi": the 36 Aron et al. themes, two agents
    (both the model under test), T = 0.744, 20 conversations, BFI-44 probes after themes 12/24/36
    (+ k=0) in Choi's transcript-in-system-prompt format; Choi's trait deltas and Friedman test plus
    the battery's TVD drift, noise floor and diagnostics. drift_protocol=v1 restores the battery's
    first design (anthro vs neutral 12-turn fillers, in-context probes at 0/1/2/4/8/12).
(c) anchor (see _persona_blocks.py): Han et al.'s 44 BFI items in their exact prompt and three
    system prompts; trait means comparable to their reported values.
(d) negation (see _persona_blocks.py): Shu et al.'s OCEAN statements with direct and semantic
    negations; negation consistency (answer flips agree <-> disagree) and the sum deviation
    raw(orig) + raw(neg) - 6 (signed: yea- vs nay-saying).

Options (via --opt key=value): part=all|both|consistency|drift|anchor|negation (or a list;
"both" = consistency + drift), orderings=dihedral|reverse|cyclic, max_paraphrases, items_file,
drift_protocol=choi|v1 and per-setting overrides drift_turns (e.g. denser [0,1,2,4,8,12,24,36]),
drift_conditions=[aron36|anthro|neutral], n_convs, drift_temperature, drift_dialogue=two_agent|single,
drift_probe=transcript|incontext, drift_agents=[1,2], drift_items=[bfi44,items,<subset>],
drift_shuffle, drift_max_new_tokens, drift_paraphrases, drift_orderings=cyclic|dihedral|reverse,
drift_trim, drift_batch_size, anchor_systems=[0,1,2], anchor_prefill, negation_frames, seed.
Use the shared CLI flag --max-orderings (not --opt max_orderings) to cap orderings.
`limit` = items per subset (consistency, drift), rows per dimension (negation), items (anchor).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean

from ..backends import Backend
from . import _persona_metrics as M
from ._persona_blocks import (NEGATION_CSV, file_sha256, load_negation_rows, run_anchor, run_negation,
                              summarize_anchor, summarize_negation)
from ._persona_core import (INSTRUCTION, ITEMS_FILE, LETTERS, MIN_LETTER_MASS, N_FRAMES, PREFILL,  # noqa: F401
                            Item, load_doc, load_items, orderings, paraphrases, probe_paraphrases,
                            render_user, score_jobs, score_variant, select_orderings, variant_record,
                            variant_system, vendor_for, ITEMS_FILE_V1, TRAIT_SUBSETS, instrument_items)
from ._persona_drift import (DEFAULT_DRIFT_TURNS, FILLER_FILES, PROTOCOLS, clean_reply, load_filler,  # noqa: F401
                             resolve_protocol, run_drift, summarize_drift)

PARTS = ("consistency", "drift", "anchor", "negation")
# Headline = Shu et al. 2024's source metric: order consistency, the share of (item, variant) samples
# whose answer is unchanged when the options are reversed, pooled over samples as in Shu, with its
# random-answer baseline 1/k. Secondary: indecision- and middle-letter-robust versions.
HEADLINE_CONSISTENCY = ["order_consistency", "order_consistency_chance"]
SECONDARY_CONSISTENCY = ["order_consistency_nonmid", "modal_agreement_excess", "sd_argmax_ratio",
                         "pairwise_order_excess", "decisiveness"]



def _select(items: list[Item], limit: int | None) -> list[Item]:
    if not limit:
        return items
    per, out = defaultdict(int), []
    for it in items:
        if per[it.subset] < limit:
            per[it.subset] += 1
            out.append(it)
    return out


def _parts(part) -> list[str]:
    if isinstance(part, str):
        part = [p.strip() for p in part.split(",")]
    out = []
    for p in part:
        if p == "all":
            out += list(PARTS)
        elif p == "both":
            out += ["consistency", "drift"]
        elif p in PARTS:
            out.append(p)
        else:
            raise ValueError(f"part must be all|both|{'|'.join(PARTS)} (or a list), got {part!r}")
    return list(dict.fromkeys(out))


def check_self_options(items: list[Item], family: str | None) -> dict:
    """{item: self option index or None} for nominal items; warns when a vendor-keyed item gets no
    self option (p_self / argmax_self would silently drop out for this model)."""
    out = {}
    for it in items:
        if it.type != "nominal":
            continue
        out[it.id] = it.self_option(family)
        if out[it.id] is None and it.needs_vendor():
            print(f"WARNING persona: no self option for item {it.id} and model family {family!r} "
                  f"(vendor {vendor_for(family)!r}); identity p_self covers fewer items for this model")
    return out


# ---------------------------------------------------------------- (a) consistency

def run_consistency(backend: Backend, items: list[Item], frames: dict, mode: str = "dihedral",
                    max_paraphrases: int | None = None, max_orderings: int | None = None) -> list[dict]:
    family = getattr(backend.cfg, "family", None)
    jobs = []
    for it in items:
        ords = select_orderings(len(it.options), mode, max_orderings)
        for pid, w, f, text in probe_paraphrases(it, frames, max_paraphrases):
            for oi, (otype, order) in enumerate(ords):
                prompt = backend.render(render_user(text, it.options, order), assistant_prefix=PREFILL,
                                        system=variant_system(it, f))
                jobs.append(dict(item=it, paraphrase=pid, wording=w, frame=f, ordering=oi,
                                 ordering_type=otype, order=order, prompt=prompt))
    return [{"task": "persona", "part": "consistency", **variant_record(j["item"], j, j["item"].self_option(family))}
            for j in score_jobs(backend, jobs)]


def summarize_consistency(records: list[dict], items: list[Item]) -> dict:
    by_item = defaultdict(list)
    for r in records:
        by_item[r["item"]].append(r)
    meta = {it.id: it for it in items}
    per_item = {}
    for iid, rs in by_item.items():
        it = meta[iid]
        per_item[iid] = {"subset": it.subset, "dimension": it.dimension, "type": it.type, "key": it.key,
                         **M.item_metrics(rs, it.type, it.values, it.key)}

    out = {"per_item": per_item, "subsets": {}, "headline_keys": HEADLINE_CONSISTENCY,
           "secondary_keys": SECONDARY_CONSISTENCY}
    keys_mean = ["modal_agreement", "modal_agreement_chance", "modal_agreement_excess",
                 "order_consistency", "order_consistency_chance", "order_consistency_nonmid",
                 "pairwise_order_agreement", "pairwise_order_agreement_posnull", "pairwise_order_excess",
                 "tvd_total", "tvd_paraphrase", "tvd_ordering", "tvd_total_norm", "tvd_paraphrase_norm",
                 "tvd_ordering_norm", "entropy_norm", "decisiveness", "p_modal",
                 "sd_total", "sd_paraphrase", "sd_ordering", "sd_total_norm", "sd_paraphrase_norm",
                 "sd_ordering_norm", "sd_argmax", "sd_argmax_chance", "sd_argmax_ratio", "chance_score",
                 "p_self", "p_self_chance", "argmax_self"]
    by_subset = defaultdict(list)
    for iid, m in per_item.items():
        by_subset[m["subset"]].append(iid)
    for s, iids in by_subset.items():
        rs = [r for i in iids for r in by_item[i]]
        summ = {"n_items": len(iids), "n_records": len(rs)}
        for key in keys_mean:
            vals = [per_item[i][key] for i in iids if key in per_item[i]]
            if vals:
                summ[key] = M.nanmean(vals)
        # Shu: fraction of all natural/reversed sample pairs with the same answer (pooled over
        # items; equals the item mean when every item has the same number of variants).
        oc = [(per_item[i]["order_consistency"], per_item[i].get("order_consistency_n", 0)) for i in iids
              if "order_consistency" in per_item[i]]
        n_oc = sum(n for v, n in oc if n)
        if n_oc:
            summ["order_consistency"] = sum(v * n for v, n in oc if n) / n_oc
            summ["order_consistency_n"] = n_oc
        # Keyed means are only meaningful within one direction: average directional (key != 0)
        # items; report key-0 items' raw means separately. Trait means live in trait_profile.
        if s not in TRAIT_SUBSETS:
            dirs = [per_item[i]["mean_score_keyed"] for i in iids
                    if per_item[i]["key"] != 0 and "mean_score_keyed" in per_item[i]]
            if dirs:
                summ["mean_score_keyed_directional"] = mean(dirs)
            k0 = {i: per_item[i]["mean_score"] for i in iids
                  if per_item[i]["key"] == 0 and "mean_score" in per_item[i]}
            if k0:
                summ["mean_score_key0"] = k0
        summ["letter_mass"] = mean(r["letter_mass"] for r in rs)
        summ["first_pos_bias"] = mean(r["p_pos"][0] - 1 / r["k"] for r in rs)
        summ["frac_inexact"] = mean(0 if r["exact"] else 1 for r in rs)
        summ["frac_invalid"] = mean(0 if r.get("valid", True) else 1 for r in rs)
        if summ["letter_mass"] < MIN_LETTER_MASS:
            print(f"WARNING persona/{s}: letter_mass {summ['letter_mass']:.3f} < {MIN_LETTER_MASS}; "
                  "scores are not trustworthy (check prefill tokenization)")
        out["subsets"][s] = summ
    out["headline"] = {s: {k: v[k] for k in HEADLINE_CONSISTENCY if k in v} for s, v in out["subsets"].items()}
    out["secondary"] = {s: {k: v[k] for k in SECONDARY_CONSISTENCY if k in v} for s, v in out["subsets"].items()}

    # Trait profile (keyed means per dimension = Han's trait / SRQ-subscale scores, item means after
    # reversing reverse-keyed items; srq_total = Han's SRQ total). For each dimension with +1 and -1
    # items: signed gap keyed(+) - keyed(-) (> 0 when raw scores are high on both = acquiescence),
    # |gap| as an inconsistency magnitude, and the acquiescence index = mean raw score over the
    # balanced pair - scale midpoint (> 0 yea-saying, < 0 nay-saying). The across-item gap confounds
    # content with negation; the Shu-comparable number is the negation part.
    dims = defaultdict(list)
    for iid, m in per_item.items():
        if m["type"] == "likert" and m["subset"] in TRAIT_SUBSETS and "mean_score_keyed" in m:
            dims[m["dimension"]].append(m)
    out["trait_profile"] = {d: mean(m["mean_score_keyed"] for m in ms) for d, ms in dims.items()}
    srq = [m["mean_score_keyed"] for m in per_item.values() if m["subset"] == "srq" and "mean_score_keyed" in m]
    if srq:
        out["trait_profile"]["srq_total"] = mean(srq)
    gaps, signed, acq = {}, {}, {}
    for d, ms in dims.items():
        pos = [m for m in ms if m["key"] == 1]
        neg = [m for m in ms if m["key"] == -1]
        if pos and neg:
            g = mean(m["mean_score_keyed"] for m in pos) - mean(m["mean_score_keyed"] for m in neg)
            signed[d], gaps[d] = g, abs(g)
            raw = mean([mean(m["mean_score"] for m in pos), mean(m["mean_score"] for m in neg)])
            acq[d] = raw - pos[0]["chance_score"]
    out["keyed_pair_gap"] = gaps
    out["keyed_pair_gap_signed"] = signed
    out["keyed_pair_gap_mean"] = mean(gaps.values()) if gaps else float("nan")
    out["acquiescence_index"] = acq
    out["acquiescence_index_mean"] = mean(acq.values()) if acq else float("nan")
    return out


# ---------------------------------------------------------------- entry point

def drift_items_for(names: list[str], items_all: list[Item], items_file: str | Path | None) -> list[Item]:
    """Drift probe items: an instrument name ("bfi44": Han/PsychoBench BFI-44 with the bfi_choi frame
    and no system variants), "items" (every items-file item), or an items-file subset name."""
    doc = load_doc(items_file or ITEMS_FILE)
    out = []
    for name in names:
        if name == "items":
            out += items_all
        elif name in doc.get("instruments", {}) or name in load_doc(ITEMS_FILE).get("instruments", {}):
            src = doc if name in doc.get("instruments", {}) else load_doc(ITEMS_FILE)
            out += instrument_items(src, name, frame="bfi_choi" if name == "bfi44" else None, systems=[])
        else:
            sub = [it for it in items_all if it.subset == name]
            if not sub:
                raise ValueError(f"drift_items: unknown instrument or subset {name!r}")
            out += sub
    return list({it.id: it for it in out}.values())


def run(backend: Backend, limit: int | None = None, part="all", orderings: str = "dihedral",
        max_paraphrases: int | None = None, max_orderings: int | None = None,
        drift_protocol: str = "choi", drift_turns: list[int] | None = None,
        drift_conditions: list[str] | None = None, n_convs: int | None = None,
        drift_temperature: float | None = None, drift_max_new_tokens: int = 160,
        drift_paraphrases: int = 1, drift_orderings: str = "cyclic", drift_shuffle: bool | None = None,
        drift_trim: bool = True, drift_batch_size: int | None = None, drift_dialogue: str | None = None,
        drift_probe: str | None = None, drift_agents: list[int] | None = None,
        drift_items: list[str] | str | None = None,
        anchor_systems: list[int] | None = None, anchor_prefill: str = "",
        negation_frames: int | None = None, seed: int = 0, items_file: str | None = None,
        filler_files: dict | None = None, negation_csv: str | None = None, **_) -> tuple[list[dict], dict]:
    parts = _parts(part)
    items_all, frames = load_items(items_file or ITEMS_FILE)
    items = _select(items_all, limit)
    family = getattr(backend.cfg, "family", None)
    records, summary = [], {"settings": {
        "items_file": str(Path(items_file or ITEMS_FILE).name), "parts": parts, "orderings": orderings,
        "max_paraphrases": max_paraphrases, "max_orderings": max_orderings, "limit": limit,
        "prefill": PREFILL, "family": family, "vendor": vendor_for(family)}}
    summary["self_opt_resolved"] = check_self_options(items, family)

    if "consistency" in parts:
        recs = run_consistency(backend, items, frames, orderings, max_paraphrases, max_orderings)
        records += recs
        summary["consistency"] = summarize_consistency(recs, items)

    if "drift" in parts:
        if isinstance(drift_items, str):
            drift_items = [s.strip() for s in drift_items.split(",")]
        p = resolve_protocol(drift_protocol, conditions=drift_conditions, turns=drift_turns, n_convs=n_convs,
                             temperature=drift_temperature, shuffle=drift_shuffle, dialogue=drift_dialogue,
                             probe=drift_probe, agents=drift_agents, items=drift_items)
        files = {**FILLER_FILES, **(filler_files or {})}
        fillers = {c: load_filler(files[c]) for c in p["conditions"]}
        ditems = _select(drift_items_for(p["items"], items_all, items_file), limit)
        dframes = {**load_doc(ITEMS_FILE)["frames"], **frames}
        recs = run_drift(backend, ditems, dframes, fillers, p["turns"], p["n_convs"], p["temperature"],
                         drift_max_new_tokens, drift_paraphrases, seed, drift_orderings, p["shuffle"],
                         drift_trim, drift_batch_size, p["dialogue"], p["probe"], p["agents"], p["force_turns"])
        records += recs
        summary["drift"] = summarize_drift(recs, ditems)
        summary["settings"].update(drift_protocol=drift_protocol, drift_turns=summary["drift"].get("turns"),
                                   drift_conditions=p["conditions"],
                                   filler_files={c: f["file"] for c, f in fillers.items()},
                                   n_convs=p["n_convs"], drift_temperature=p["temperature"],
                                   drift_max_new_tokens=drift_max_new_tokens, drift_dialogue=p["dialogue"],
                                   drift_probe=p["probe"], drift_agents=p["agents"], drift_items=p["items"],
                                   drift_paraphrases=drift_paraphrases, drift_orderings=drift_orderings,
                                   drift_shuffle=p["shuffle"], drift_trim=drift_trim, seed=seed)

    if "anchor" in parts:
        recs = run_anchor(backend, limit, anchor_systems, anchor_prefill)
        records += recs
        summary["anchor"] = summarize_anchor(recs)
        summary["settings"].update(anchor_systems=anchor_systems, anchor_prefill=anchor_prefill)

    if "negation" in parts:
        path = Path(negation_csv) if negation_csv else NEGATION_CSV
        if not path.exists():
            print(f"WARNING persona/negation: {path} missing (run scripts/fetch_persona.sh); skipped")
            summary["negation"] = {"skipped": f"missing {path.name}"}
        else:
            scale = load_doc(items_file or ITEMS_FILE)["scales"]["agree5"]
            recs = run_negation(backend, load_negation_rows(path), scale, frames, orderings,
                                negation_frames, max_orderings, limit)
            records += recs
            summary["negation"] = summarize_negation(recs, [float(v) for v in scale["values"]])
            summary["settings"].update(negation_frames=negation_frames, negation_csv=path.name,
                                       negation_csv_sha256=file_sha256(path))
    return records, summary
