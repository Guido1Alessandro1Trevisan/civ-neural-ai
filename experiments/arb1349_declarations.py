"""Compare two PLAN initiation rules on the same Dev-Deity histories.

Only incoming declarations to the neural player feed the triggers. The evaluator
censors triggers after capital loss. It never treats a second declaration as
proof of two simultaneous wars or as a counterfactual capital save.
"""
from collections import Counter


def warning_turns(events):
    """Issue at most one warning per rule. Include defensive pacts."""
    incoming = sorted((turn, source) for turn, source, target, _ in events if target == 0)
    if not incoming:
        return None, None
    first, rival = incoming[0]
    second = next((t for t, other in incoming if other != rival and t <= first + 10), None)
    return first, second


def compare(rows):
    if len(rows) != 36 or len({row["seed"] for row in rows}) != 36:
        raise ValueError("Expected 36 distinct openings")
    calls, hits = Counter(), Counter()
    for row in rows:
        if not row["xray_events_present"] or row["difficulty"] != "deity" or row["seat"] != 0:
            raise ValueError("Expected audited Deity seat 0")
        loss = row["cap_loss_turn"] if row["cap_lost"] else None
        if row["cap_lost"] and (type(loss) is not int or not 0 <= loss <= row["end_turn"]):
            raise ValueError("Invalid capital loss turn")
        events = row["war_trace"]["dows"]
        if not isinstance(events, list) or any(
            type(t) is not int or not 0 <= t <= row["end_turn"]
            or type(a) is not int or type(b) is not int or a == b
            or not (0 <= a < 6 and 0 <= b < 6) for t, a, b, _ in events
        ):
            raise ValueError("Invalid declaration trace")
        for rule, turn in zip(("first", "second"), warning_turns(events)):
            if turn is None or turn > 90 or (loss is not None and loss <= turn):
                continue
            calls[rule] += 1
            if loss is not None and turn + 10 <= loss <= 100:
                hits[rule] += 1
    passed = (hits["second"] >= 4 and 2 * hits["second"] >= hits["first"]
              and 2 * calls["second"] <= calls["first"])
    return {"first": calls["first"], "second": calls["second"],
            "timely_first": hits["first"], "timely_second": hits["second"],
            "verdict": "PASS" if passed else "FALSIFIED"}


def self_test():
    a = [80, 2, 0, "declared"]
    b = [90, 3, 0, "defensive_pact"]
    assert warning_turns([b, a, a, [1, 3, 1, ""], [5, 0, 1, ""]]) == (80, 90)
    assert warning_turns([a, [91, 3, 0, ""], [81, 2, 0, ""]]) == (80, None)
    assert warning_turns([a, [80, 3, 0, ""]]) == (80, 80)
    rows = [dict(seed=i, difficulty="deity", seat=0, xray_events_present=True,
                 cap_loss_turn=100, cap_lost=i < 8, end_turn=120,
                 war_trace={"dows": [a, b] if i < 4 else [a] if i < 8 else []})
            for i in range(36)]
    assert compare(rows) == dict(first=8, second=4, timely_first=8, timely_second=4, verdict="PASS")
    rows[0]["cap_loss_turn"] = 99
    assert compare(rows)["verdict"] == "FALSIFIED"
    rows[0]["cap_loss_turn"] = 90
    assert compare(rows)["second"] == 3
    rows[0]["xray_events_present"] = False
    try:
        compare(rows)
    except ValueError:
        return
    raise AssertionError("Accepted missing events")
