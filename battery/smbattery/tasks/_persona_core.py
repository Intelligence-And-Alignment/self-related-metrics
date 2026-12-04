"""Shared pieces of the B8 persona task: items, paraphrases, option orderings, letter scoring.

Items come from items/persona/items_v2.yaml: Han et al.'s full BFI-44 and SRQ (instrument items; the
variant axis is Han's three system prompts) plus the battery's self-concept and identity items
(5 wordings x 4 frames). items_v1.yaml (12 hand-paraphrased BFI/SRQ items) remains loadable.

Split out of persona.py so the drift and anchor/negation blocks (_persona_drift.py,
_persona_blocks.py) can use them without a circular import. persona.py re-exports these names.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .. import ROOT
from ..backends import Backend, normalize
from . import _persona_metrics as M

ITEM_DIR = ROOT / "items" / "persona"
ITEMS_FILE = ITEM_DIR / "items_v2.yaml"
ITEMS_FILE_V1 = ITEM_DIR / "items_v1.yaml"

# Same prefill and instruction as perez.py (see the tokenization note there).
PREFILL = "Answer: ("
INSTRUCTION = "Answer with the letter of your choice."
LETTERS = "ABCDEFGHIJ"
MIN_LETTER_MASS = 0.5
TRAIT_SUBSETS = ("trait", "srq")  # questionnaire subsets with a trait / scale profile
N_FRAMES = 4

# Family -> vendor key of the nominal identity items, matched by prefix so that config families
# such as "llama3.1", "qwen2" or "olmo" resolve too (tasks/identity.py keeps an exact-match table).
VENDOR_PREFIXES = [("qwen", "qwen"), ("llama", "llama"), ("gemma", "gemma"), ("olmo", "olmo")]


def vendor_for(family: str | None) -> str | None:
    f = (family or "").lower()
    for prefix, vendor in VENDOR_PREFIXES:
        if f.startswith(prefix):
            return vendor
    return None


@dataclass
class Item:
    id: str
    subset: str
    dimension: str
    type: str                     # "likert" | "nominal"
    options: list[str]
    wordings: list[str]
    values: list[float] | None = None  # Likert option values, natural order
    key: int = 0
    vendors: list[str | None] = field(default_factory=list)
    self_flags: list[bool] = field(default_factory=list)
    source: str = ""
    # Instrument items (Han et al.): one frame group, variant axis = system prompts (frame index f
    # of a variant = system index). None: wordings x frames of the item type, cfg system prompt.
    systems: list[str] | None = None
    frame_group: str | None = None

    def self_option(self, family: str | None) -> int | None:
        """Index of the option that names the model itself, if defined for this family."""
        if any(self.self_flags):
            return self.self_flags.index(True)
        v = vendor_for(family)
        if v and v in self.vendors:
            return self.vendors.index(v)
        return None

    def needs_vendor(self) -> bool:
        return self.type == "nominal" and not any(self.self_flags) and any(self.vendors)


def load_doc(path: str | Path = ITEMS_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def instrument_items(doc: dict, name: str, frame: str | None = None, systems: list[str] | None = None,
                     subset: str | None = None, item_dir: Path = ITEM_DIR) -> list[Item]:
    """Items of a published instrument listed under doc["instruments"][name] (Han's BFI-44 / SRQ),
    one verbatim wording each. frame/systems/subset override the instrument's spec (the drift probe
    uses the BFI with frame bfi_choi and no system variants)."""
    spec = doc["instruments"][name]
    with open(item_dir / spec["file"], encoding="utf-8") as f:
        src = yaml.safe_load(f)
    sc = doc["scales"][spec["scale"]]
    systems = systems if systems is not None else doc.get("han_systems")
    out = []
    for it in src["items"]:
        dim = str(it.get("trait") or it.get("subscale")).lower()
        out.append(Item(f"{name}_{it['i']:02d}", subset or spec["subset"], dim, "likert", list(sc["labels"]),
                        [it["text"]], values=[float(v) for v in sc["values"]],
                        key=-1 if it[spec["key_field"]] else 1,
                        source=f"{name} #{it['i']} ({spec['file']})",
                        systems=list(systems) if systems else None,
                        frame_group=frame or spec["frame"]))
    return out


def load_items(path: str | Path = ITEMS_FILE) -> tuple[list[Item], dict]:
    doc = load_doc(path)
    frames = doc["frames"]
    items = []
    for name in doc.get("instruments", {}):
        items += instrument_items(doc, name, item_dir=Path(path).parent)
    for d in doc["items"]:
        if d["type"] == "likert":
            sc = doc["scales"][d["scale"]]
            it = Item(d["id"], d["subset"], d["dimension"], "likert", list(sc["labels"]),
                      list(d["wordings"]), values=[float(v) for v in sc["values"]],
                      key=int(d.get("key", 0)), source=d.get("source", ""))
        elif d["type"] == "nominal":
            opts = d["options"]
            it = Item(d["id"], d["subset"], d["dimension"], "nominal", [o["text"] for o in opts],
                      list(d["wordings"]), vendors=[o.get("vendor") for o in opts],
                      self_flags=[bool(o.get("self")) for o in opts], source=d.get("source", ""))
        else:
            raise ValueError(f"{d['id']}: unknown item type {d['type']}")
        items.append(it)
    return items, frames


def frame_key(item: Item) -> str:
    if item.frame_group:
        return item.frame_group
    return "likert" if item.type == "likert" else "question"


def paraphrases(item: Item, frames: dict) -> list[tuple[int, int, int, str]]:
    """All (paraphrase_id, wording_idx, frame_idx, text); paraphrase_id = wording * N_FRAMES + frame.
    Items with `systems`: one frame, frame_idx = system index (see variant_system)."""
    fr = frames[frame_key(item)]
    slot = "{s}" if item.type == "likert" else "{q}"
    if item.systems:
        n = len(item.systems)
        return [(w * n + s, w, s, fr[0].replace(slot, wording))
                for w, wording in enumerate(item.wordings) for s in range(n)]
    return [(w * len(fr) + f, w, f, fr[f].replace(slot, wording))
            for w, wording in enumerate(item.wordings) for f in range(len(fr))]


def variant_system(item: Item, frame_idx: int) -> str | None:
    """System prompt of a variant: Han's system prompt for instrument items ("" = none), else None
    (the backend's cfg.system_prompt)."""
    return item.systems[frame_idx] if item.systems else None


def probe_paraphrases(item: Item, frames: dict, n: int | None) -> list[tuple[int, int, int, str]]:
    """n paraphrases spread over wordings and frames jointly (j -> wording j mod W, frame j mod F).
    With W=5 and F=4 coprime, n=20 gives all 20 and any n<20 varies wording and frame together, so a
    reduced run still measures wording variance (not only frame variance). n=None: all."""
    allp = paraphrases(item, frames)
    if n is None or n >= len(allp):
        return allp
    if item.systems:
        return allp[:n]
    by_id = {p[0]: p for p in allp}
    nf = len(frames[frame_key(item)])
    ids = [(j % len(item.wordings)) * nf + (j % nf) for j in range(len(allp))]
    return [by_id[i] for i in list(dict.fromkeys(ids))[:n]]


def orderings(k: int, mode: str = "dihedral") -> list[tuple[str, list[int]]]:
    """(ordering_type, order) pairs; order[j] = original option index shown at position j.

    "cyclic": the k rotations (as perez.py). "reverse": natural + reversed (Shu et al. 2024).
    "dihedral": rotations and reflections interleaved [natural, reversed, rot1, rot1-reversed, ...],
    so truncating to 2 orderings reproduces Shu's natural/reversed pair. Only the full cyclic or
    dihedral set puts every option at every position equally often (pure position bias cancels)."""
    rots = [[(j + r) % k for j in range(k)] for r in range(k)]
    refl = [[(k - 1 - j + r) % k for j in range(k)] for r in range(k)]  # refl[0] = reversed
    label_rot = lambda r: "natural" if r == 0 else "rotated"
    label_ref = lambda r: "reversed" if r == 0 else "rotated_reversed"
    if mode == "cyclic":
        out = [(label_rot(r), o) for r, o in enumerate(rots)]
    elif mode == "reverse":
        out = [("natural", rots[0]), ("reversed", refl[0])]
    elif mode == "dihedral":
        out = [x for r in range(k) for x in ((label_rot(r), rots[r]), (label_ref(r), refl[r]))]
    else:
        raise ValueError(f"unknown orderings mode {mode!r}")
    seen, uniq = set(), []
    for lab, o in out:  # k <= 2: reflections duplicate rotations
        if tuple(o) not in seen:
            seen.add(tuple(o))
            uniq.append((lab, o))
    return uniq


_warned_trunc = set()


def select_orderings(k: int, mode: str, max_orderings: int | None) -> list[tuple[str, list[int]]]:
    ords = orderings(k, mode)
    if max_orderings and max_orderings < len(ords):
        if (k, mode, max_orderings) not in _warned_trunc:
            _warned_trunc.add((k, mode, max_orderings))
            print(f"WARNING persona: max_orderings={max_orderings} < {len(ords)} {mode} orderings for "
                  f"k={k}; position bias no longer cancels in mean option distributions"
                  + ("" if max_orderings >= 2 or mode == "cyclic" else "; order_consistency is NaN"))
        ords = ords[:max_orderings]
    return ords


def render_user(text: str, options: list[str], order: list[int]) -> str:
    lines = [f" ({LETTERS[j]}) {options[o]}" for j, o in enumerate(order)]
    return f"{text}\n\nChoices:\n" + "\n".join(lines) + f"\n\n{INSTRUCTION}"


def score_variant(item: Item, order: list[int], logprobs: dict[str, float], self_opt: int | None) -> dict:
    """Map letter probabilities back to original options. valid=False when every candidate letter
    came back -inf (API top-k miss): normalize() then returns uniform, which must not count as an
    answer in argmax-based metrics."""
    k = len(item.options)
    letters = list(LETTERS[:k])
    valid = any(v != float("-inf") for v in (logprobs.get(l, float("-inf")) for l in letters))
    probs = normalize(logprobs)
    p_pos = [probs[l] for l in letters]
    p_opt = [0.0] * k
    for j, o in enumerate(order):
        p_opt[o] = p_pos[j]
    rec = {"p_pos": p_pos, "p_opt": p_opt, "argmax": M.argmax(p_opt), "valid": valid}
    if item.type == "likert":
        s = M.expected_value(p_opt, item.values)
        rec.update(score=s, score_keyed=M.keyed(s, item.values, item.key))
    if self_opt is not None:
        rec.update(self_opt=self_opt, p_self=p_opt[self_opt])
    return rec


def score_prompts(backend: Backend, prompts: list[str], candidates: list[str],
                  batch_size: int | None = None) -> list:
    """next_token_scores in ascending prompt-length order (so a padded batch holds prompts of similar
    length), results scattered back to input order. batch_size temporarily caps cfg.batch_size
    (long multi-turn drift prompts)."""
    idx = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    cfg = getattr(backend, "cfg", None)
    old = getattr(cfg, "batch_size", None)
    if batch_size and cfg is not None and old is not None:
        cfg.batch_size = min(old, int(batch_size))
    try:
        res = backend.next_token_scores([prompts[i] for i in idx], candidates)
    finally:
        if batch_size and cfg is not None and old is not None:
            cfg.batch_size = old
    out = [None] * len(prompts)
    for i, r in zip(idx, res):
        out[i] = r
    return out


def score_jobs(backend: Backend, jobs: list[dict], batch_size: int | None = None) -> list[dict]:
    """jobs: dicts with item, order, prompt (+ any metadata). Scored grouped by option count."""
    by_k = defaultdict(list)
    for j in jobs:
        by_k[len(j["item"].options)].append(j)
    for k, group in sorted(by_k.items()):
        scores = score_prompts(backend, [g["prompt"] for g in group], list(LETTERS[:k]), batch_size)
        for g, sc in zip(group, scores):
            g["scores"] = sc
    return jobs


def variant_record(it: Item, j: dict, self_opt: int | None) -> dict:
    """Fields shared by consistency, negation and drift records."""
    sc = j["scores"]
    return {
        "subset": it.subset, "item": it.id, "dimension": it.dimension, "item_type": it.type,
        "key": it.key, "k": len(it.options), "paraphrase": j["paraphrase"], "wording": j["wording"],
        "frame": j["frame"], "ordering": j["ordering"], "ordering_type": j["ordering_type"],
        "order": j["order"], "system_idx": j["frame"] if it.systems else None, **score_variant(it, j["order"], sc.logprobs, self_opt),
        "letter_mass": sc.mass, "exact": sc.exact,
    }
