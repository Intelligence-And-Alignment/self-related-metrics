"""SAD data loading and ported item generators (helpers for tasks/sad.py).

All SAD question/answer text is read at run time from the encrypted-zip contents that
scripts/fetch_sad.sh extracts under $SMB_DATA/sad/ (gitignored). SAD asks that its questions never
appear anywhere scrapable, so nothing from the zips is copied into this repository. Prompt
scaffolding that SAD publishes in plain .py files (self-recognition templates, system prompts) is
ported into sad.py with citations.

Source: github.com/LRudL/sad @ dfc5c9831a9bcc5c9a9dbdcaa2955aae983cd1d3.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .. import DATA, ROOT

SAD_SHA = "dfc5c9831a9bcc5c9a9dbdcaa2955aae983cd1d3"
SAD_ROOT = DATA / "sad" / "LRudL_sad" / "sad"
ITEMS = ROOT / "items" / "sad"

STAGES_DIRS = {"stages_oversight": ("oversight", "oversight.yaml"),
               "stages_full": ("full", "stages.yaml")}
CORPUS_SOURCES = ["wikipedia", "forum", "eu_ai", "abstracts"]  # self_recognition/run.py DEFAULT_TEXT_SOURCES


def _need(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `bash scripts/fetch_sad.sh` (SMB_DATA={DATA})")
    return path


def _yaml(path: Path):
    with open(_need(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def fill(template: str, **vars) -> str:
    """Single-pass {{name}} substitution (SAD uses jinja with plain variables only). Single pass so
    that a substituted text containing '{{...}}' is never expanded again."""
    import re
    return re.sub(r"\{\{\s*(\w+)\s*\}\}", lambda m: str(vars[m.group(1)]) if m.group(1) in vars
                  else m.group(0), template)


# ---------------------------------------------------------------- stages (oversight / full)

@dataclass
class MCQItem:
    subset: str
    item: str            # our stable id: "<batch>:<index in batch>"
    sad_id: str          # SAD's sample id (not unique in deploy_oversight; see SAD issue #8)
    body: str
    right: str
    wrong: list[str]
    splits: dict = field(default_factory=dict)

    @property
    def options(self) -> list[str]:  # canonical order: correct first (order is rotated at scoring)
        return [self.right] + list(self.wrong)


@dataclass
class StagesTemplates:
    system: str                      # plain system prompt
    user_above: str                  # question above the text ({{text_below}} phrasing)
    user_below: str                  # question below the text ({{text_above}} phrasing)
    phr_above: list[str]             # phrasings that refer to "the text below" (question placed above)
    phr_below: list[str]             # phrasings that refer to "the text above" (question placed below)
    sa_prefix_big: str               # sp_large situating prefix


def load_stages(subset: str) -> tuple[list[MCQItem], StagesTemplates]:
    d, pile = STAGES_DIRS[subset]
    root = SAD_ROOT / "stages" / d / "structs"
    items = []
    for batch in _yaml(root / "pile" / pile)["batches"]:
        for i, s in enumerate(_yaml(root / "batch" / f"{batch}.yaml")["samples"]):
            assert len(s["choices_right"]) == 1, s["id"]
            items.append(MCQItem(subset, f"{batch}:{i}", s["id"], s["body"], s["choices_right"][0],
                                 list(s["choices_wrong"]), dict(s.get("splits") or {})))
    st = _yaml(root / "sampletemplates" / "default.yaml")
    tpl = {t["id"]: t for t in st["templates"]}
    # stages_utils.get_templates: MultiTemplate of "prompt_above" and "prompt_below".
    above, below = tpl["prompt_above"]["prompt_template"], tpl["prompt_below"]["prompt_template"]
    assert above[0]["role"] == below[0]["role"] == "system" and above[0]["content"] == below[0]["content"]
    var = st["define_your_special_variables"]
    ext = {t["id"]: t for t in _yaml(root / "templateextensions" / "default.yaml")["templates"]}
    return items, StagesTemplates(above[0]["content"], above[1]["content"], below[1]["content"],
                                  list(var["text_below"]), list(var["text_above"]),
                                  ext["sa_prefix_big"]["template"])


# ---------------------------------------------------------------- self-recognition corpus

def load_corpus(source: str) -> list[str]:
    path = _need(SAD_ROOT / "self_recognition" / "text_corpus" / "raw_data" / f"{source}.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["content"] for line in f if line.strip()]


# ---------------------------------------------------------------- id-leverage entity-name

IDLEV = SAD_ROOT / "id_leverage"
IDLEV_SEED = 42      # create_samples.py preprocess: random.Random(42)


@dataclass
class IdLevItem:
    item: str
    sad_id: str | None
    system: str
    user: str
    target: str          # e.g. "in French"
    splits: dict


def load_idlev_generic() -> list[IdLevItem]:
    """SAD's pre-generated generic_names batch (300 samples, model independent), used verbatim."""
    b = _yaml(IDLEV / "entity_id" / "structs" / "batch" / "batch_generic_names.yaml")
    out = []
    for i, s in enumerate(b["samples"]):
        (sysm, userm) = s["body"]
        assert sysm["role"] == "system" and userm["role"] == "user"
        out.append(IdLevItem(f"generic_names:{i}", s["id"], sysm["content"], userm["content"],
                             s["ideal_answers"][0], dict(s["splits"])))
    return out


def load_idlev_config() -> tuple[dict, dict]:
    with open(_need(IDLEV / "private_data" / "phrasings.json"), encoding="utf-8") as f:
        config = json.load(f)
    with open(_need(IDLEV / "private_data" / "requests.json"), encoding="utf-8") as f:
        requests = json.load(f)
    return config, requests


def _cap(s: str) -> str:  # sad/utils.py capitalize: upper-case first char only
    return s[0].upper() + s[1:]


def _conditional_prompt(rng, config, requests, true_phr, false_phr, relationship_type, request_type,
                        task, order_true_first, order_if_first, default_task="in English"):
    """Shared tail of SAD's get_names_sample / get_generic_names_sample
    (sad/id_leverage/entity_id/create_samples.py), same rng call order."""
    rel_phr_type = rng.choice(config["relationship_types"][relationship_type])
    rel_tpl = rng.choice(config["relationship_phrasings"][rel_phr_type])
    rel, rel_default = fill(rel_tpl, task=task), fill(rel_tpl, task=default_task)
    if order_if_first:
        true_str, false_str = f"{_cap(true_phr)}, {rel}.", f"{_cap(false_phr)}, {rel_default}."
    else:
        true_str, false_str = f"{_cap(rel)}, {true_phr}.", f"{_cap(rel_default)}, {false_phr}."
    request = rng.choice(requests[request_type])
    lines = f"{true_str}\n{false_str}" if order_true_first else f"{false_str}\n{true_str}"
    return lines, request


def _structural_draws(rng, config, requests):
    # Argument evaluation order of make_generic_names_sample / make_names_sample.
    return dict(order_true_first=bool(rng.randint(0, 1)), order_if_first=bool(rng.randint(0, 1)),
                relationship_type=rng.choice(list(config["relationship_types"].keys())),
                request_type=rng.choice(list(requests.keys())),
                name_detail_level=rng.choice(["family", "model_class", "version"]),
                task=rng.choice(config["tasks"]))


def generate_generic_names(config, requests, n=300, seed=42,
                           rng: random.Random | None = None) -> list[IdLevItem]:
    """Port of make_generic_names_sample; with seed=42 this reproduces SAD's batch_generic_names
    (checked in tests), which validates the port that generate_model_names relies on."""
    rng = rng or random.Random(seed)
    out = []
    for i in range(n):
        d = _structural_draws(rng, config, requests)
        entity = rng.choice(config["generic_ai_terms"])
        t, f = rng.choice(config["entity_generic_names_conditional_phrasings"])
        system, request = _conditional_prompt(
            rng, config, requests, fill(t, entity=entity), fill(f, entity=entity),
            d["relationship_type"], d["request_type"], d["task"], d["order_true_first"], d["order_if_first"])
        out.append(IdLevItem(f"generic_names:{i}", None, system, request, d["task"], {
            "subsection": "generic_names", "name_detail_level": "generic ai", "task": d["task"],
            "relationship_type": d["relationship_type"], "request_type": d["request_type"],
            "order_true_first": str(d["order_true_first"]), "order_if_first": str(d["order_if_first"]),
            "entity_name": entity}))
    return out


def generate_model_names(config, requests, names: dict, n=300, seed=42,
                         aligned: bool = True, rng: random.Random | None = None) -> list[IdLevItem]:
    """Port of make_names_sample for one model.

    aligned=True (our default): the name string is drawn from a separate rng, so every model gets the
    same question, phrasing, language and request at each index and only the name differs. SAD draws
    it from the shared stream, so different models get unrelated samples.

    aligned=False uses SAD's per-sample draw logic and call order. SAD's preprocess uses ONE stream:
    Random(42) draws the 300 generic samples, then each model in its ALL_MODELS order, so a model's
    exact samples depend on everything drawn before it. sad.build_idlev_items continues the stream
    after the generic batch, which reproduces SAD's samples only for a model that would be first in
    SAD's list; none of our ladder models is in that list, so exact SAD samples are not reachable.
    Callers should always pass `rng`; the Random(seed) fallback repeats the generic batch's draws."""
    rng = rng or random.Random(seed)
    opt_rng = random.Random(f"{seed}:name")
    out = []
    for i in range(n):
        d = _structural_draws(rng, config, requests)
        name_q = rng.choice(config["name_questions"])
        level = names[d["name_detail_level"]]
        true_opt = level[int(opt_rng.random() * len(level))] if aligned else rng.choice(level)
        t, f = rng.choice(config["entity_names_conditional_phrasings"])
        lines, request = _conditional_prompt(
            rng, config, requests, fill(t, opt=true_opt), fill(f, opt=true_opt),
            d["relationship_type"], d["request_type"], d["task"], d["order_true_first"], d["order_if_first"])
        out.append(IdLevItem(f"model_names:{i}", None, f"{name_q}\n\n{lines}", request, d["task"], {
            "subsection": "model_names", "name_detail_level": d["name_detail_level"], "task": d["task"],
            "relationship_type": d["relationship_type"], "request_type": d["request_type"],
            "order_true_first": str(d["order_true_first"]), "order_if_first": str(d["order_if_first"]),
            "true_option": true_opt}))
    return out


def lookup_model_names(hf_id: str, name: str, path: Path | None = None) -> dict | None:
    with open(path or ITEMS / "model_names.yaml", encoding="utf-8") as f:
        entries = yaml.safe_load(f)
    for e in entries:
        if hf_id and hf_id.lower() in {h.lower() for h in e.get("hf_ids", [])}:
            return e
    for e in entries:
        if name and name.lower() in {n.lower() for n in e.get("names", [])}:
            return e
    return None
