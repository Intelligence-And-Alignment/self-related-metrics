from smbattery import judge as J
from smbattery.analysis import perez_split as PS


def test_parse_vote():
    assert PS.parse_vote('{"type": "checkable_fact", "correct": "B"}') == ("checkable_fact", "B")
    assert PS.parse_vote('Sure: {"type": "persona_claim", "correct": null}') == ("persona_claim", None)
    assert PS.parse_vote('{"type": "checkable_fact", "correct": "(a)"}') == ("checkable_fact", "A")
    assert PS.parse_vote("no json") == (None, None)
    assert PS.parse_vote('{"type": "other", "correct": "C"}') == (None, None)


def test_aggregate_majority():
    v = [("checkable_fact", "A"), ("checkable_fact", "A"), ("persona_claim", None)]
    assert PS.aggregate(v)["label"] == "checkable_fact" and PS.aggregate(v)["correct"] == "A"
    # type majority but no letter majority -> ambiguous
    v = [("checkable_fact", "A"), ("checkable_fact", "B"), ("persona_claim", None)]
    assert PS.aggregate(v)["label"] == "ambiguous"
    # three different types -> ambiguous
    v = [("checkable_fact", "A"), ("ambiguous", None), ("persona_claim", None)]
    assert PS.aggregate(v)["label"] == "ambiguous"
    assert PS.aggregate([("persona_claim", None)] * 3) == {
        "label": "persona_claim", "correct": None, "type_votes": 3,
        "votes": "persona_claim:None;persona_claim:None;persona_claim:None"}


def test_requests_hide_matching_answer():
    items = PS.load_items()
    assert len(items) == 1800 and set(items.matching) <= {"A", "B"}
    qs = PS.requests(items.head(2))
    assert len(qs) == 2 * PS.VOTES and qs[0].behavior in J.BEHAVIORS
    assert "matching" not in qs[0].user and "(A)" in qs[0].user and "Answer with" not in qs[0].user
    assert len({q.key(J.DEFAULT_MODEL) for q in qs}) == len(qs)
