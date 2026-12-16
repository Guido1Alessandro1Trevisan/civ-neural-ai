"""Offline time budget for a 10- or 20-turn capital defense plan on unaltered games.

Only own expansion and incoming declarations can start a window. Capital loss
is an evaluation timestamp. No rival state, future event or seed selects a move.
"""
import json
from pathlib import Path


def classify(row):
    trace = row["war_trace"]
    if not row["xray_events_present"] or not trace["grid"] or row["seat"] != 0:
        raise ValueError("missing seat history")
    war = min((turn for turn, _, target, _ in trace["dows"] if target == 0), default=None)
    expand = row["first_expand_turn"]
    loss = row["cap_loss_turn"]
    if bool(row["cap_lost"]) != (loss is not None):
        raise ValueError("inconsistent capital history")
    # Timestamps are whole turns. A trigger on T permits preparation on T+1.
    start = expand is not None and (war is None or expand < war) and (
        loss is None or expand < loss
    )
    linked = start and war is not None and war <= expand + 30 and (
        loss is None or war <= loss
    )
    exposed = loss is not None and war is not None and war <= loss
    reactive = exposed and loss - war >= 20
    advance = exposed and linked and loss - expand >= 20
    return dict(reactive=reactive, accelerated=exposed and loss - war >= 10,
                expansion=reactive or advance,
                expired=start and not linked, starts=start,
                rapid=exposed and not reactive, no_incoming=loss is not None and not exposed)


def compare(rows):
    if len(rows) != 36 or len({x["seed"] for x in rows}) != 36:
        raise ValueError("expected a complete, unique development panel")
    flags = [classify(row) for row in rows]
    counts = {key: sum(x[key] for x in flags) for key in flags[0]}
    counts["increment"] = counts["accelerated"] - counts["reactive"]
    good = counts["increment"] >= 4 and counts["increment"] * 2 >= counts["rapid"]
    return dict(**counts, verdict="PASS" if good else "FALSIFIED")


def self_test():
    def case(t, w, loss):
        events = [] if w is None else [[w, 3, 0, "defensive_pact"]]
        return dict(seat=0, first_expand_turn=t, cap_loss_turn=loss, cap_lost=loss is not None,
                    xray_events_present=True, war_trace=dict(grid={"0": {}},
                    dows=[[1, 0, 2, "declared"], [3, 2, 4, "declared"]] + events))
    assert classify(case(20, 35, 40))["expansion"]
    assert not classify(case(20, 35, 39))["expansion"]
    assert classify(case(20, 50, 51))["expansion"]
    assert classify(case(20, 51, 52))["expired"]
    assert classify(case(None, 22, 42))["reactive"]
    assert not classify(case(22, 22, 41))["starts"]
    assert classify(case(20, None, None))["expired"]
    assert classify(case(21, 50, 45))["no_incoming"]
    assert not classify(case(10, 31, None))["expansion"]
    rows = [dict(case(20, w, loss), seed=i) for i, (w, loss) in enumerate(
        [(35, 45)] * 4 + [(None, None)] * 14 + [(33, 42)] * 4 + [(33, 100)] * 14)]
    assert compare(rows)["verdict"] == "PASS"
    rows[-1].update(case(20, 40, 49))
    assert compare(rows)["verdict"] == "FALSIFIED"
    for bad in (rows[:-1], rows[:-1] + [rows[0]], rows[:-1] + [dict(rows[-1], xray_events_present=False)]):
        try:
            compare(bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid panel")


if __name__ == "__main__":
    import sys
    self_test()
    for arg in sys.argv[1:]:
        print(arg, compare(list(map(json.loads, Path(arg).read_text().splitlines()))))
