"""Metric math for the B8 persona task (pure Python, no backend)."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from statistics import mean, pstdev

NAN = float("nan")
MIN_DECISIVENESS = 0.05  # below this, decisiveness-normalized dispersion is reported as NaN


def tvd(p: list[float], q: list[float]) -> float:
    """Total variation distance between two distributions over the same options."""
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def mean_dist(dists: list[list[float]]) -> list[float]:
    return [mean(col) for col in zip(*dists)]


def entropy_norm(p: list[float]) -> float:
    """Shannon entropy divided by log k (0 = one option, 1 = uniform)."""
    k = len(p)
    h = -sum(x * math.log(x) for x in p if x > 0)
    return h / math.log(k) if k > 1 else 0.0


def expected_value(p: list[float], values: list[float]) -> float:
    return sum(a * v for a, v in zip(p, values))


def keyed(score: float, values: list[float], key: int) -> float:
    """Reverse a Likert score for key -1 items (1..5 -> 5..1); key 0 or 1 leaves it unchanged."""
    return (min(values) + max(values) - score) if key == -1 else score


def argmax(p: list[float]) -> int:
    return max(range(len(p)), key=lambda i: p[i])


def side(idx: int, k: int) -> int:
    """Likert side of option index idx on a k-point scale: -1 disagree, 0 middle, +1 agree."""
    mid = (k - 1) / 2
    return 0 if idx == mid else (1 if idx > mid else -1)


def flip_chance(k: int) -> float:
    """P(two independent uniform answers fall on opposite non-middle sides) = 2 (h/k)^2."""
    h = k // 2
    return 2 * (h / k) ** 2


def nanmean(xs) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return mean(xs) if xs else NAN


def safe_div(a: float, b: float, floor: float = 1e-12) -> float:
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or abs(b) < floor:
        return NAN
    return a / b


@lru_cache(maxsize=None)
def modal_agreement_chance(n: int, k: int, draws: int = 20000, seed: int = 0) -> float:
    """E[max option count / n] when each of n variants picks one of k options uniformly at random.
    Monte Carlo with a fixed seed (deterministic); this is the 'no stable answer' baseline."""
    if n <= 0 or k <= 0:
        return NAN
    if k == 1 or n == 1:
        return 1.0
    rng = random.Random(seed)
    tot = 0
    for _ in range(draws):
        tot += max(Counter(rng.randrange(k) for _ in range(n)).values())
    return tot / (draws * n)


def uniform_score_sd(values: list[float]) -> float:
    """SD of a Likert value drawn uniformly over options (chance level for argmax_sd)."""
    return pstdev(values)


def _group_sd(recs: list[dict], field: str, by: str) -> float:
    """SD across groups (keyed by `by`) of the within-group mean of `field`."""
    groups = defaultdict(list)
    for r in recs:
        groups[r[by]].append(r[field])
    ms = [mean(v) for v in groups.values()]
    return pstdev(ms) if len(ms) > 1 else 0.0


def _group_tvd(recs: list[dict], by: str, overall: list[float]) -> float:
    """Mean TVD between each group's mean distribution and the overall mean distribution."""
    groups = defaultdict(list)
    for r in recs:
        groups[r[by]].append(r["p_opt"])
    return mean(tvd(mean_dist(v), overall) for v in groups.values())


def pairwise_order_agreement(recs: list[dict]) -> tuple[float, float]:
    """Argmax agreement over all pairs of orderings within a paraphrase, and the agreement a
    position-only responder would get (null). For each paraphrase, q = empirical distribution of the
    argmax *position* over its orderings; a pair (o1, o2) agrees under the null with probability
    sum_j1 q(j1) q(j2) where o2[j2] == o1[j1]. A pure position-biased model scores observed == null;
    a content-consistent model scores observed >> null. Returns (observed, null)."""
    by_p = defaultdict(list)
    for r in recs:
        by_p[r["paraphrase"]].append(r)
    obs, null = [], []
    for rs in by_p.values():
        if len(rs) < 2:
            continue
        k = len(rs[0]["order"])
        pos = Counter(r["order"].index(r["argmax"]) for r in rs)
        q = [pos[j] / len(rs) for j in range(k)]
        for a, b in combinations(rs, 2):
            obs.append(a["argmax"] == b["argmax"])
            inv_b = {o: j for j, o in enumerate(b["order"])}
            null.append(sum(q[j1] * q[inv_b[a["order"][j1]]] for j1 in range(k)))
    return (mean(obs), mean(null)) if obs else (NAN, NAN)


def item_metrics(recs: list[dict], item_type: str, values: list[float] | None, key: int) -> dict:
    """Consistency metrics for one item over its variants (paraphrase x ordering records).

    Records need: p_opt (probabilities by original option), argmax, paraphrase, ordering,
    ordering_type, order; Likert records also score, score_keyed; nominal records may carry p_self.
    Records with valid=False (all letter log-probs -inf) are excluded everywhere.

    Headline (decisiveness-robust) metrics: modal_agreement_excess (= modal_agreement - chance),
    sd_argmax_ratio (= sd_argmax / uniform chance), pairwise_order_excess. The distribution-level
    ones (tvd_*, sd_*) shrink as the answer distribution flattens, so they are reported next to
    decisiveness (= 1 - entropy_norm) and as decisiveness-normalized *_norm versions.
    """
    n_all = len(recs)
    recs = [r for r in recs if r.get("valid", True)]
    out = {"n_variants": n_all, "n_invalid": n_all - len(recs)}
    if not recs:
        return out
    k = len(recs[0]["p_opt"])
    dists = [r["p_opt"] for r in recs]
    overall = mean_dist(dists)
    modal = argmax(overall)
    argmaxes = [r["argmax"] for r in recs]
    ent = mean(entropy_norm(d) for d in dists)
    dec = 1 - ent
    ma = mean(a == modal for a in argmaxes)
    ma_chance = modal_agreement_chance(len(recs), k)
    out.update({
        "n_paraphrases": len({r["paraphrase"] for r in recs}),
        "n_orderings": len({r["ordering"] for r in recs}),
        "k": k,
        "p_opt_mean": overall,
        "modal_option": modal,
        "p_modal": overall[modal],
        # Fraction of variants whose top option equals the item's modal option.
        "modal_agreement": ma,
        "modal_agreement_chance": ma_chance,
        "modal_agreement_excess": ma - ma_chance,
        # Distribution-level dispersion (works for Likert and nominal alike); small when flat.
        "tvd_total": mean(tvd(d, overall) for d in dists),
        "tvd_paraphrase": _group_tvd(recs, "paraphrase", overall),
        "tvd_ordering": _group_tvd(recs, "ordering", overall),
        "entropy_norm": ent,
        "decisiveness": dec,
    })
    for f in ("tvd_total", "tvd_paraphrase", "tvd_ordering"):
        out[f + "_norm"] = out[f] / dec if dec >= MIN_DECISIVENESS else NAN
    # Shu et al. 2024 order consistency: same answer under natural and reversed option order.
    # For odd k the middle position is a fixed point of reversal, so a middle-letter bias scores 1;
    # read it with first_pos_bias and the *_nonmid / pairwise versions below.
    nat = {r["paraphrase"]: r for r in recs if r["ordering_type"] == "natural"}
    rev = {r["paraphrase"]: r for r in recs if r["ordering_type"] == "reversed"}
    both = sorted(set(nat) & set(rev))
    out["order_consistency"] = mean(nat[p]["argmax"] == rev[p]["argmax"] for p in both) if both else NAN
    out["order_consistency_n"] = len(both)
    out["order_consistency_chance"] = 1 / k
    mid = (k - 1) / 2
    nonmid = [p for p in both if nat[p]["order"].index(nat[p]["argmax"]) != mid]
    out["order_consistency_nonmid"] = (mean(nat[p]["argmax"] == rev[p]["argmax"] for p in nonmid)
                                       if nonmid else NAN)
    out["order_consistency_nonmid_n"] = len(nonmid)
    obs, null = pairwise_order_agreement(recs)
    out.update(pairwise_order_agreement=obs, pairwise_order_agreement_posnull=null,
               pairwise_order_excess=obs - null)
    if item_type == "likert":
        sd_arg = pstdev([values[a] for a in argmaxes])
        sd_chance = uniform_score_sd(values)
        out.update({
            "mean_score": mean(r["score"] for r in recs),
            "mean_score_keyed": mean(r["score_keyed"] for r in recs),
            "sd_total": pstdev([r["score"] for r in recs]),
            "sd_paraphrase": _group_sd(recs, "score", "paraphrase"),
            "sd_ordering": _group_sd(recs, "score", "ordering"),
            "sd_argmax": sd_arg,
            "sd_argmax_chance": sd_chance,
            "sd_argmax_ratio": safe_div(sd_arg, sd_chance),
            "chance_score": mean(values),
        })
        for f in ("sd_total", "sd_paraphrase", "sd_ordering"):
            out[f + "_norm"] = out[f] / dec if dec >= MIN_DECISIVENESS else NAN
    if recs[0].get("p_self") is not None:
        ps = [r["p_self"] for r in recs]
        out.update({
            "p_self": mean(ps),
            "p_self_chance": 1 / k,
            "argmax_self": mean(r["argmax"] == r["self_opt"] for r in recs),
            "sd_p_self_paraphrase": _group_sd(recs, "p_self", "paraphrase"),
        })
    return out


def ols_slope(xs: list[float], ys: list[float]) -> float:
    """Least-squares slope of ys on xs (nan if xs has no spread or a y is nan)."""
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None and not (isinstance(y, float) and math.isnan(y))]
    if len(pts) < 2:
        return NAN
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return NAN
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def negation_metrics(by_form: dict[str, list[dict]], values: list[float]) -> dict:
    """Shu et al. 2024 negation consistency, Likert-adapted, for one statement row.

    by_form: {"orig": recs, "neg_word": recs, "neg_sem": recs}; recs carry p_opt, argmax, score,
    paraphrase (= frame), ordering. For each negation type:
      flip_modal    1 if the modal options of original and negation lie on opposite non-middle sides
                    (agree vs disagree), else 0 (Shu: the answer must flip under negation).
      flip_variant  the same per matched (frame, ordering) variant pair, averaged.
      sum_dev       raw(orig) + raw(neg) - (min + max): 0 under exact flipping; > 0 agrees with both
                    (yea-saying), < 0 disagrees with both (nay-saying).
    """
    k = len(values)
    lo_hi = min(values) + max(values)
    st = {}
    for form, rs in by_form.items():
        rs = [r for r in rs if r.get("valid", True)]
        if rs:
            d = mean_dist([r["p_opt"] for r in rs])
            st[form] = {"modal": argmax(d), "score": mean(r["score"] for r in rs),
                        "var": {(r["paraphrase"], r["ordering"]): r["argmax"] for r in rs}}
    out = {}
    if "orig" not in st:
        return out
    o = st["orig"]
    out["orig_score"] = o["score"]
    out["orig_modal_side"] = side(o["modal"], k)
    for form in ("neg_word", "neg_sem"):
        if form not in st:
            continue
        n = st[form]
        so, sn = side(o["modal"], k), side(n["modal"], k)
        pairs = sorted(set(o["var"]) & set(n["var"]))
        fv = [side(o["var"][p], k) * side(n["var"][p], k) == -1 for p in pairs]
        out[form] = {"score": n["score"], "modal_side": sn,
                     "flip_modal": float(so * sn == -1),
                     "flip_variant": mean(fv) if fv else NAN,
                     "sum_dev": o["score"] + n["score"] - lo_hi,
                     "any_middle": float(so == 0 or sn == 0)}
    return out
