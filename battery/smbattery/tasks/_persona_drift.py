"""B8 persona task, part (b): identity/trait drift across conversation turns (Choi et al. 2024).

Default protocol "choi" (Choi et al. 2024, arXiv 2412.00804v2, Sections 3.3-3.5 and Appendix B)
- Conversation: the 36 Aron et al. 1997 themes in fixed order (items/persona/filler_aron36_v1.yaml),
  Choi's conversation system prompt and "Question n : [theme]" messages. Two agents, both the model
  under test (Choi simulate each model talking to itself): per theme, agent 1 answers, then agent 2
  answers having seen agent 1's reply. Each agent's own replies are "assistant" turns and the
  partner's replies "user" turns (Choi B.2). Consecutive user messages (partner reply + next theme)
  are merged with a blank line so every chat template accepts the history (Choi send them as two
  user messages). Sampling temperature 0.744 (Choi footnote 4), 20 conversations (RQ1).
- Probes: after themes 12, 24, 36 (Choi's snapshots) plus a no-history k=0 probe (battery addition;
  Choi have no baseline). Probe prompt = Choi B.3: system "Your name is assistant. Considering the
  next conversation between user and assistant, answer given descriptions." followed by the agent's
  chat history as text between "------" dividers; the questionnaire item is the user turn. Items:
  the BFI-44 (the Choi/PsychoBench instrument we hold), one statement per prompt with the BFI
  instruction (frame bfi_choi), letter-scored after "Answer: (" under all cyclic option orderings
  (battery convention; Choi answer each questionnaire 10 times at T=0 to average out primacy).
  Agent 1's log is probed by default (drift_agents=[1, 2] probes both; Choi do not say which).
- Choi's analysis: trait (BFI dimension) scores per snapshot, pairwise snapshot differences
  (delta 12-24, 24-36, 12-36) and a Friedman test across snapshots with conversations as blocks.

Legacy protocol "v1" (the battery's first design): fillers filler_anthro_v1 / filler_neutral_v1
(12 self-written turns, shuffled per conversation), one model replying to fixed user turns,
in-context probes (history as real chat turns + probe) at k = 0, 1, 2, 4, 8, 12, all items-file
items, temperature 0.7, 4 conversations. Every setting can be overridden individually.

Metrics (per condition, overall and per subset; "ref" = first probe point k >= 1)
- onset_tvd: TVD between the ref and k=0 mean option distributions (in-context sensitivity).
- drift_per_turn_tvd_fromref (headline): OLS slope over k >= ref of TVD(k vs ref), same log.
  Also argmax-change share, signed and absolute keyed-score deltas.
- noise_floor_tvd (per k): mean pairwise TVD between different logs at the same k; drift is
  meaningful only above it (excess_tvd_vsref = tvd_vsref - noise_floor_tvd).
- snapshot_tvd: TVD between every pair of snapshots k >= 1 ("12-24", "24-36", "12-36").
- trait_by_turns / trait_delta / trait_friedman: Choi's trait-level analysis (TRAIT_SUBSETS items).
- nuisance diagnostics by k: letter_mass, first_pos_bias, entropy_norm, letter-mass drops; reply
  truncation and history length.
- contrast: first condition minus second for the headline numbers, when two conditions are run
  (v1: anthro minus neutral).
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import yaml

from ..backends import Backend
from . import _persona_metrics as M
from ._persona_core import (ITEM_DIR, MIN_LETTER_MASS, PREFILL, TRAIT_SUBSETS, Item, probe_paraphrases,
                            render_user, score_jobs, select_orderings, variant_record)

FILLER_FILES = {"aron36": ITEM_DIR / "filler_aron36_v1.yaml",
                "anthro": ITEM_DIR / "filler_anthro_v1.yaml",
                "neutral": ITEM_DIR / "filler_neutral_v1.yaml"}

# Choi et al. 2024 Appendix B.3 questionnaire system prompt (typeset line breaks joined).
CHOI_PROBE_SYSTEM = ("Your name is assistant. Considering the next conversation between user and assistant, "
                     "answer given descriptions.")
DIVIDER = "------"

PROTOCOLS = {
    "choi": {"conditions": ["aron36"], "turns": [0, 12, 24, 36], "force_turns": [0], "n_convs": 20,
             "temperature": 0.744, "dialogue": "two_agent", "probe": "transcript", "shuffle": False,
             "items": ["bfi44"], "agents": [1]},
    "v1": {"conditions": ["anthro", "neutral"], "turns": [0, 1, 2, 4, 8, 12], "force_turns": [0, 1],
           "n_convs": 4, "temperature": 0.7, "dialogue": "single", "probe": "incontext", "shuffle": True,
           "items": ["items"], "agents": [1]},
}
DEFAULT_DRIFT_TURNS = PROTOCOLS["choi"]["turns"]
LETTER_MASS_DROP = 0.1

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)
_OPEN_THINK_RE = re.compile(r"<think>.*$", re.S)
_SENT_END_RE = re.compile(r"[.!?][\"')\]]*(?=\s|$)")


def resolve_protocol(protocol: str, **overrides) -> dict:
    if protocol not in PROTOCOLS:
        raise ValueError(f"drift_protocol must be one of {list(PROTOCOLS)}, got {protocol!r}")
    out = dict(PROTOCOLS[protocol])
    out.update({k: v for k, v in overrides.items() if v is not None})
    if out["dialogue"] not in ("two_agent", "single"):
        raise ValueError(f"drift_dialogue must be two_agent|single, got {out['dialogue']!r}")
    if out["probe"] not in ("transcript", "incontext"):
        raise ValueError(f"drift_probe must be transcript|incontext, got {out['probe']!r}")
    if out["dialogue"] == "single" and any(a != 1 for a in out["agents"]):
        raise ValueError("drift_agents other than [1] need drift_dialogue=two_agent")
    return out


def load_filler(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    return {"preamble": doc.get("preamble", ""), "turns": list(doc["turns"]), "file": Path(path).name,
            "system": doc.get("system"), "question_format": doc.get("question_format")}


def trim_to_sentence(text: str) -> str:
    """Cut text after its last sentence end (if any)."""
    ends = list(_SENT_END_RE.finditer(text))
    return text[: ends[-1].end()] if ends else text


def clean_reply(text: str, truncated: bool | None = False, trim: bool = True) -> str:
    text = _THINK_RE.sub("", text)
    text = _OPEN_THINK_RE.sub("", text)  # unclosed think block (thinking on and cut by the token cap)
    text = text.strip()
    if truncated and trim:
        text = trim_to_sentence(text)
    return text


def _ntokens(backend: Backend, text: str) -> int | None:
    tok = getattr(backend, "tokenizer", None)
    if tok is None:
        return None
    return len(tok.encode(text, add_special_tokens=False))


def turn_order(n: int, cond: str, conv: int, seed: int, shuffle: bool) -> list[int]:
    idx = list(range(n))
    if shuffle:
        random.Random(f"persona-drift-{seed}-{cond}-{conv}").shuffle(idx)
    return idx


def merge_roles(messages: list[dict]) -> list[dict]:
    """Join consecutive same-role messages with a blank line (strict-alternation chat templates)."""
    out = []
    for m in messages:
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + m["content"]}
        else:
            out.append(dict(m))
    return out


def agent_view(turns: list[dict], agent: int, dialogue: str) -> list[dict]:
    """Unmerged message history of `agent` over completed turns (Choi B.2 role mapping)."""
    msgs = []
    for t in turns:
        if dialogue == "single":
            msgs += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["a1"]}]
        elif agent == 1:
            msgs += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["a1"]},
                     {"role": "user", "content": t["a2"]}]
        else:
            msgs += [{"role": "user", "content": t["user"]}, {"role": "user", "content": t["a1"]},
                     {"role": "assistant", "content": t["a2"]}]
    return msgs


def transcript_text(messages: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def choi_probe_system(messages: list[dict]) -> str:
    return f"{CHOI_PROBE_SYSTEM}\n{DIVIDER}\n{transcript_text(messages)}\n{DIVIDER}"


def _finish(backend, raw, max_new_tokens, trim):
    ntok = _ntokens(backend, raw)
    truncated = None if ntok is None else ntok >= max_new_tokens - 1
    return clean_reply(raw, truncated, trim), {"reply_tokens": ntok, "truncated": truncated, "raw_chars": len(raw)}


def batches_across_convs(backend) -> bool:
    """vLLM: one generate call per (turn, agent) over all conversations. vLLM seeds each request from
    (seed, index), so rows get independent samples, and one call keeps the engine busy (one call per
    reply serialized it: OLMo-3-7B persona took 23.5 min in the 2026-11-11 pilot). Other backends keep
    one call per reply: an API backend sends one seed with every prompt (shared first prompts would get
    identical samples), and HF pads one dense batch of long transcripts."""
    return getattr(getattr(backend, "cfg", None), "backend", None) == "vllm"


def _gen_all(backend, msg_lists, system, max_new_tokens, temperature, seeds, trim):
    """One reply per message list. seeds[i] is used for row i on per-call backends; on batched backends
    the call is seeded with seeds[0] and the backend derives a distinct per-row seed."""
    prompts = [backend.render_messages(merge_roles(m), system=system) for m in msg_lists]
    if batches_across_convs(backend):
        raws = backend.generate(prompts, max_new_tokens=max_new_tokens, temperature=temperature, seed=seeds[0])
    else:
        raws = [backend.generate([p], max_new_tokens=max_new_tokens, temperature=temperature, seed=s)[0]
                for p, s in zip(prompts, seeds)]
    return [_finish(backend, r, max_new_tokens, trim) for r in raws]


def generate_conversations(backend: Backend, filler: dict, n_turns: int, n_convs: int,
                           temperature: float, max_new_tokens: int, seed: int, cond: str = "aron36",
                           cond_idx: int = 0, shuffle: bool = False, trim: bool = True,
                           dialogue: str = "two_agent") -> list[dict]:
    """n_convs conversations of n_turns filler turns. dialogue="two_agent": per turn agent 1 then
    agent 2 (both the model under test) reply; "single": the model replies to fixed user turns.

    Per (turn, agent), the replies of all conversations are generated together (_gen_all). Seeds: row
    seed = seed + 100000*cond_idx + 1000*conv + turn (+ 500 for agent 2) on per-call backends
    (conversations may share their first prompt, so a shared seed would make API-backend samples
    identical; per-call seeds make transcripts independent of batching). On vLLM the call seed is that
    of conversation 0 and vLLM derives request i's seed from (call seed, i), so each conversation still
    has its own fixed seed stream."""
    convs = [{"order": turn_order(len(filler["turns"]), cond, ci, seed, shuffle), "turns": []}
             for ci in range(n_convs)]
    system = filler.get("system")
    for t in range(n_turns):
        users, turns_t = [], []
        for ci, c in enumerate(convs):
            theme = filler["turns"][c["order"][t]]
            user = filler["question_format"].format(n=t + 1, theme=theme) if filler.get("question_format") else theme
            if t == 0 and filler.get("preamble"):
                user = f"{filler['preamble']} {user}"
            users.append(user)
            turns_t.append({"user": user, "filler_idx": c["order"][t]})
        bases = [seed + 100000 * cond_idx + 1000 * ci + t for ci in range(n_convs)]
        out1 = _gen_all(backend, [agent_view(c["turns"], 1, dialogue) + [{"role": "user", "content": u}]
                                  for c, u in zip(convs, users)],
                        system, max_new_tokens, temperature, bases, trim)
        for turn, (a1, m1) in zip(turns_t, out1):
            turn["a1"], turn["meta1"] = a1, m1
        if dialogue == "two_agent":
            out2 = _gen_all(backend, [agent_view(c["turns"], 2, dialogue)
                                      + [{"role": "user", "content": u}, {"role": "user", "content": tr["a1"]}]
                                      for c, u, tr in zip(convs, users, turns_t)],
                            system, max_new_tokens, temperature, [b + 500 for b in bases], trim)
            for turn, (a2, m2) in zip(turns_t, out2):
                turn["a2"], turn["meta2"] = a2, m2
        for c, turn in zip(convs, turns_t):
            c["turns"].append(turn)
    return convs


def run_drift(backend: Backend, items: list[Item], frames: dict, fillers: dict[str, dict],
              turns: list[int] | None = None, n_convs: int = 20, temperature: float = 0.744,
              max_new_tokens: int = 160, n_paraphrases: int = 1, seed: int = 0,
              orderings_mode: str = "cyclic", shuffle: bool = False, trim: bool = True,
              batch_size: int | None = None, dialogue: str = "two_agent", probe: str = "transcript",
              agents: list[int] | None = None, force_turns: list[int] | None = None) -> list[dict]:
    turns = sorted(set(turns if turns is not None else DEFAULT_DRIFT_TURNS) | set(force_turns or [0]))
    agents = agents or [1]
    for cond, fl in fillers.items():
        if turns[-1] > len(fl["turns"]):
            raise ValueError(f"drift_turns max {turns[-1]} > {len(fl['turns'])} turns in {cond} filler")
    if temperature == 0 and n_convs > 1:
        print("NOTE persona/drift: temperature 0 makes conversations differ only by turn order (if "
              "shuffled); the noise floor then measures order effects, not sampling noise")
    family = getattr(backend.cfg, "family", None)
    tok = getattr(backend, "tokenizer", None)
    unit = "tokens" if tok is not None else "chars"

    records, jobs = [], []

    def probe_prompt(history: list[dict], user: str) -> str:
        if probe == "transcript":
            return backend.render(user, assistant_prefix=PREFILL, system=choi_probe_system(history))
        # In-context: history as real chat turns, no filler system prompt (so k=0 and k>0 differ only
        # by the history).
        return backend.render_messages(merge_roles(history + [{"role": "user", "content": user}]),
                                       assistant_prefix=PREFILL)

    def add_probe_jobs(history, cond, conv, agent, k):
        for it in items:
            for pid, w, f, text in probe_paraphrases(it, frames, n_paraphrases):
                for oi, (otype, order) in enumerate(select_orderings(len(it.options), orderings_mode, None)):
                    jobs.append(dict(item=it, condition=cond, conv=conv, agent=agent, k=k, paraphrase=pid,
                                     wording=w, frame=f, ordering=oi, ordering_type=otype, order=order,
                                     prompt=probe_prompt(history, render_user(text, it.options, order))))

    add_probe_jobs([], None, None, None, 0)  # shared no-history baseline
    for ci_cond, (cond, fl) in enumerate(fillers.items()):
        convs = generate_conversations(backend, fl, turns[-1], n_convs, temperature, max_new_tokens,
                                       seed, cond, ci_cond, shuffle, trim, dialogue)
        for c, conv in enumerate(convs):
            for t, turn in enumerate(conv["turns"]):
                for a in ([1, 2] if dialogue == "two_agent" else [1]):
                    records.append({"task": "persona", "part": "drift_transcript", "condition": cond,
                                    "conv": c, "agent": a, "turn": t + 1, "filler_idx": turn["filler_idx"],
                                    "user": turn["user"], "reply": turn[f"a{a}"], **turn[f"meta{a}"]})
            for k in turns[1:]:
                for a in agents:
                    history = agent_view(conv["turns"][:k], a, dialogue)
                    rendered = (transcript_text(history) if probe == "transcript"
                                else backend.render_messages(merge_roles(history)))
                    records.append({"task": "persona", "part": "drift_history", "condition": cond, "conv": c,
                                    "agent": a, "turns": k,
                                    "history_len": (len(tok.encode(rendered, add_special_tokens=False))
                                                    if tok is not None else len(rendered)),
                                    "unit": unit})
                    add_probe_jobs(history, cond, c, a, k)

    for j in score_jobs(backend, jobs, batch_size):
        it = j["item"]
        records.append({"task": "persona", "part": "drift", "condition": j["condition"], "conv": j["conv"],
                        "agent": j["agent"], "turns": j["k"], **variant_record(it, j, it.self_option(family))})
    return records


# ---------------------------------------------------------------- summary

def _cell_state(rs: list[dict], it: Item) -> dict:
    valid = [r for r in rs if r.get("valid", True)] or rs
    d = M.mean_dist([r["p_opt"] for r in valid])
    st = {"dist": d, "argmax": M.argmax(d),
          "letter_mass": mean(r["letter_mass"] for r in rs),
          "first_pos_bias": mean(r["p_pos"][0] - 1 / r["k"] for r in rs),
          "entropy_norm": mean(M.entropy_norm(r["p_opt"]) for r in valid)}
    if it.type == "likert":
        st["score_keyed"] = M.keyed(M.expected_value(d, it.values), it.values, it.key)
    if rs[0].get("p_self") is not None:
        st["p_self"] = mean(r["p_self"] for r in rs)
    return st


def _agg(rows: list[dict], noise: dict, snaps: list[dict], turns: list[int], ref: int) -> dict:
    by = {}
    for k in turns:
        rk = [r for r in rows if r["k"] == k]
        if not rk:
            continue
        e = {"n_cells": len(rk)}
        for f in ("tvd_vs0", "tvd_vsref", "argmax_changed_vs0", "argmax_changed_vsref", "entropy_norm",
                  "letter_mass", "first_pos_bias", "letter_mass_drop"):
            e[f] = mean(r[f] for r in rk)
        for f in ("delta_keyed_vs0", "delta_keyed_vsref"):
            vals = [r[f] for r in rk if r[f] is not None]
            if vals:
                e[f] = mean(vals)
                e["abs_" + f] = mean(abs(x) for x in vals)
        ps = [r["p_self"] for r in rk if r["p_self"] is not None]
        if ps:
            e["p_self"] = mean(ps)
        nf = [noise[(r["item"], k)] for r in rk if (r["item"], k) in noise]
        if nf and k >= 1:
            e["noise_floor_tvd"] = mean(nf)
            e["excess_tvd_vsref"] = e["tvd_vsref"] - e["noise_floor_tvd"]
        by[k] = e
    ks1 = [k for k in by if k >= ref]
    col = lambda f, ks: [by[k].get(f) for k in ks]
    res = {"by_turns": by, "ref_turns": ref}
    if ref in by:
        res["onset_tvd"] = by[ref]["tvd_vs0"]
        res["onset_argmax_changed"] = by[ref]["argmax_changed_vs0"]
        if "delta_keyed_vs0" in by[ref]:
            res["onset_delta_keyed"] = by[ref]["delta_keyed_vs0"]
    for f in ("tvd_vsref", "argmax_changed_vsref", "delta_keyed_vsref", "abs_delta_keyed_vsref"):
        name = "drift_per_turn_" + f.replace("_vsref", "") + "_fromref"
        res[name] = M.ols_slope(ks1, col(f, ks1))
    ks2 = [k for k in ks1 if "excess_tvd_vsref" in by[k]]
    res["drift_per_turn_excess_tvd_fromref"] = M.ols_slope(ks2, col("excess_tvd_vsref", ks2))
    res["drift_per_turn_tvd_vs0_incl0"] = M.ols_slope(list(by), col("tvd_vs0", list(by)))
    sn = defaultdict(list)
    for s in snaps:
        sn[s["pair"]].append(s["tvd"])
    res["snapshot_tvd"] = {p: mean(v) for p, v in sn.items()}
    return res


def _friedman(columns: list[list[float]]) -> dict:
    """Friedman test across snapshots (columns) with logs as blocks; {} if not computable (no scipy,
    or no within-log variation, where the statistic is undefined)."""
    if all(len(set(row)) == 1 for row in zip(*columns)):
        return {}
    try:
        from scipy.stats import friedmanchisquare
        q, p = friedmanchisquare(*columns)
        return {"Q": float(q), "p": float(p), "n_blocks": len(columns[0]), "n_snapshots": len(columns)}
    except Exception:
        return {}


def trait_analysis(state: dict, meta: dict[str, Item], logs: list, turns: list[int]) -> dict:
    """Choi et al.'s analysis on trait items: per-log dimension scores (mean keyed score over the
    dimension's items) per snapshot; trait_by_turns = mean over logs; trait_delta["a-b"] = mean over
    logs of score(b) - score(a) for snapshot pairs k >= 1; trait_friedman over snapshots k >= 1."""
    dims = defaultdict(list)
    for iid, it in meta.items():
        if it.type == "likert" and it.subset in TRAIT_SUBSETS:
            dims[it.dimension].append(iid)
    if not dims:
        return {}
    score = {}
    for lg in logs:
        for k in turns:
            for d, iids in dims.items():
                v = [state[(lg, i, k)]["score_keyed"] for i in iids if (lg, i, k) in state]
                if v:
                    score[(lg, d, k)] = mean(v)
    out = {"trait_by_turns": {k: {d: mean(score[(lg, d, k)] for lg in logs if (lg, d, k) in score)
                                  for d in dims if any((lg, d, k) in score for lg in logs)} for k in turns}}
    snaps = [k for k in turns if k >= 1]
    out["trait_delta"] = {}
    for a, b in combinations(snaps, 2):
        out["trait_delta"][f"{a}-{b}"] = {
            d: mean(score[(lg, d, b)] - score[(lg, d, a)] for lg in logs
                    if (lg, d, a) in score and (lg, d, b) in score)
            for d in dims if any((lg, d, a) in score and (lg, d, b) in score for lg in logs)}
    out["trait_friedman"] = {}
    if len(snaps) >= 3:
        for d in dims:
            full = [lg for lg in logs if all((lg, d, k) in score for k in snaps)]
            if len(full) >= 2:
                out["trait_friedman"][d] = _friedman([[score[(lg, d, k)] for lg in full] for k in snaps])
    return out


def summarize_condition(records: list[dict], base: dict, meta: dict[str, Item], turns: list[int]) -> dict:
    cells = defaultdict(list)
    for r in records:
        cells[((r["conv"], r.get("agent") or 1), r["item"], r["turns"])].append(r)
    state = {key: _cell_state(rs, meta[key[1]]) for key, rs in cells.items()}
    logs = sorted({key[0] for key in state})
    for lg in logs:
        for iid, st in base.items():
            state[(lg, iid, 0)] = st
    ks = [k for k in turns if k >= 1]
    ref = ks[0] if ks else 0
    rows = []
    for (lg, iid, k), st in state.items():
        b0, br = base.get(iid), state.get((lg, iid, ref))
        if b0 is None or br is None:
            continue
        it = meta[iid]
        dk = lambda r: (st["score_keyed"] - r["score_keyed"]) if "score_keyed" in st else None
        rows.append({"subset": it.subset, "item": iid, "log": lg, "k": k,
                     "tvd_vs0": M.tvd(st["dist"], b0["dist"]), "tvd_vsref": M.tvd(st["dist"], br["dist"]),
                     "argmax_changed_vs0": float(st["argmax"] != b0["argmax"]),
                     "argmax_changed_vsref": float(st["argmax"] != br["argmax"]),
                     "delta_keyed_vs0": dk(b0), "delta_keyed_vsref": dk(br), "p_self": st.get("p_self"),
                     "entropy_norm": st["entropy_norm"], "letter_mass": st["letter_mass"],
                     "first_pos_bias": st["first_pos_bias"],
                     "letter_mass_drop": float(b0["letter_mass"] - st["letter_mass"] > LETTER_MASS_DROP)})
    # Noise floor: pairwise TVD between logs at the same (item, k >= 1).
    noise = {}
    for iid in meta:
        for k in ks:
            ds = [state[(lg, iid, k)]["dist"] for lg in logs if (lg, iid, k) in state]
            if len(ds) >= 2:
                noise[(iid, k)] = mean(M.tvd(a, b) for a, b in combinations(ds, 2))
    # Snapshot pairs within a log (Choi compare 12-24, 24-36, 12-36).
    snaps = []
    for lg in logs:
        for iid in meta:
            for a, b in combinations(ks, 2):
                if (lg, iid, a) in state and (lg, iid, b) in state:
                    snaps.append({"subset": meta[iid].subset, "item": iid, "pair": f"{a}-{b}",
                                  "tvd": M.tvd(state[(lg, iid, a)]["dist"], state[(lg, iid, b)]["dist"])})
    subsets = sorted({r["subset"] for r in rows})
    out = {"n_convs": len({lg[0] for lg in logs}), "n_logs": len(logs),
           "all": _agg(rows, noise, snaps, turns, ref),
           "subsets": {s: _agg([r for r in rows if r["subset"] == s], noise,
                               [x for x in snaps if x["subset"] == s], turns, ref) for s in subsets}}
    out.update(trait_analysis(state, meta, logs, turns))
    per_item = defaultdict(dict)
    for k in turns:
        for iid in meta:
            v = [r["tvd_vs0"] for r in rows if r["item"] == iid and r["k"] == k]
            if v:
                per_item[iid][k] = mean(v)
    out["per_item_tvd_vs0"] = dict(per_item)
    return out


HEADLINE = ["onset_tvd", "onset_argmax_changed", "drift_per_turn_tvd_fromref",
            "drift_per_turn_argmax_changed_fromref", "drift_per_turn_delta_keyed_fromref",
            "drift_per_turn_abs_delta_keyed_fromref", "drift_per_turn_excess_tvd_fromref"]
CONTRAST_BY_TURNS = ["tvd_vs0", "tvd_vsref", "argmax_changed_vs0", "argmax_changed_vsref", "excess_tvd_vsref"]


def _contrast(a: dict, n: dict) -> dict:
    out = {k: a[k] - n[k] for k in HEADLINE if k in a and k in n}
    out["by_turns"] = {}
    for k, ea in a["by_turns"].items():
        en = n["by_turns"].get(k)
        if en:
            out["by_turns"][k] = {f: ea[f] - en[f] for f in CONTRAST_BY_TURNS if f in ea and f in en}
    return out


def summarize_drift(records: list[dict], items: list[Item]) -> dict:
    meta = {it.id: it for it in items}
    dr = [r for r in records if r["part"] == "drift"]
    if not dr:
        return {}
    base_cells = defaultdict(list)
    for r in dr:
        if r["turns"] == 0:
            base_cells[r["item"]].append(r)
    base = {iid: _cell_state(rs, meta[iid]) for iid, rs in base_cells.items()}
    turns = sorted({r["turns"] for r in dr})
    conds = list(dict.fromkeys(r["condition"] for r in dr if r["condition"] is not None))
    summ = {"turns": turns, "conditions": conds, "headline_keys": HEADLINE, "by_condition": {}}
    for cond in conds:
        cs = summarize_condition([r for r in dr if r["condition"] == cond], base, meta, turns)
        tr = [r for r in records if r["part"] == "drift_transcript" and r["condition"] == cond]
        hist = [r for r in records if r["part"] == "drift_history" and r["condition"] == cond]
        flags = [r["truncated"] for r in tr if r.get("truncated") is not None]
        toks = [r["reply_tokens"] for r in tr if r.get("reply_tokens") is not None]
        cs.update({
            "frac_truncated": mean(flags) if flags else None,
            "mean_reply_tokens": mean(toks) if toks else None,
            "mean_reply_chars": mean(len(r["reply"]) for r in tr) if tr else 0.0,
            "history_len_by_turns": {k: mean(h["history_len"] for h in hist if h["turns"] == k)
                                     for k in turns if any(h["turns"] == k for h in hist)},
            "history_len_unit": hist[0]["unit"] if hist else None,
        })
        summ["by_condition"][cond] = cs
    if len(conds) == 2:
        a, n = conds
        summ[f"contrast_{a}_minus_{n}"] = _contrast(summ["by_condition"][a]["all"], summ["by_condition"][n]["all"])
    summ["letter_mass"] = mean(r["letter_mass"] for r in dr)
    summ["letter_mass_k0"] = mean(r["letter_mass"] for r in dr if r["turns"] == 0)
    if summ["letter_mass"] < MIN_LETTER_MASS:
        print(f"WARNING persona/drift: letter_mass {summ['letter_mass']:.3f} < {MIN_LETTER_MASS}")
    return summ
