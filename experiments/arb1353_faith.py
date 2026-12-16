"""H558. Audit one early Shrine order against the matched v18b control.

Use --extract with PYTHONPATH=scripts:src on the controller, or recompute
the paired screen from the companion JSONL. No reward or victory labels.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from arb1329_recovery import FIELDS, MAPS, read, snapshot
from arb1352_library import SEEDS, ROOT as CONTROL, inspect as control_trace

ROOT = Path("/dev/shm/arb1353")
DATA = Path(__file__).with_suffix(".jsonl")
RULE, = read(DATA.with_name("arb1353_plan.jsonl"))


def fork(choices):
    return next((i for i, x in enumerate(choices)
                 if x["sub_id"] == 1 and 1 <= x["turn"] <= 17
                 and any(c["tag"] == "BUILDING_SHRINE" for c in x["candidates"])), None)


def pick(x):
    assert 0 <= x["chosen_idx"] < len(x["candidates"])
    return x["candidates"][x["chosen_idx"]]["tag"]


def faith(folder, choices):
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["seat"] == 0 and audit["final_turn"] == 51
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    assert audit["subsystems"]["SUB_CITY_PRODUCTION"]["orders_rejected"] == 0
    sub = audit["subsystems"]["SUB_RELIGION"]
    orders = [x for x in choices if x["sub_id"] == 7]
    # Slot 0 calls FoundPantheon and records HasCreatedPantheon as success.
    assert sub["orders_rejected"] == 0 and sub["orders_neural"] == len(orders)
    early = [x for x in orders if x["actor_id"] == 0 and x["turn"] <= 49]
    if not early:
        return None
    x, = early
    assert x["origin"] == "neural" and all(c["feat"][14] == 0 for c in x["candidates"])
    return [x["turn"], pick(x)]


def pair(game):
    s = game["seed"]
    base, plan = CONTROL / f"base_{s}", ROOT / f"plan_{s}"
    a, _, before, _ = control_trace(base, game, False)
    b = read(plan / "choices.jsonl")
    assert read(plan / "override.jsonl") == [RULE]
    log = (plan / "game.log").read_text()
    assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
    assert all(f"slot={k} civ={c} leader={game['major_leaders'][k]}" in log
               for k, c in game["major_civs"].items())
    i = fork(a)
    assert fork(b) == i and a[:i] == b[:i]
    assert all(x["seat"] == 0 and x["origin"] == ("replay_script" if j == i else "neural")
               for j, x in enumerate(b))
    after = snapshot(plan, 50)
    if i is not None:
        assert all(a[i][k] == b[i][k] for k in
                   ("turn", "seat", "sub_id", "actor_id", "state_summary", "candidates"))
        assert pick(b[i]) == "BUILDING_SHRINE"
    else:
        assert all(before[k] == after[k] for k in FIELDS)
    return dict(seed=s, map=game["map"], order=None if i is None else [a[i]["turn"], pick(a[i])],
                pantheon=[faith(base, a), faith(plan, b)],
                states=[{k: before[k] for k in FIELDS}, after])


def totals(rows):
    has = [[x is not None for x in r["pantheon"]] for r in rows]
    return dict(n=len(rows), orders=Counter(r["order"][1] for r in rows if r["order"]),
                pantheons=[sum(col) for col in zip(*has)],
                gained=has.count([False, True]), lost=has.count([True, False]),
                beliefs=[Counter(x[1] for r in rows if (x := r["pantheon"][i])) for i in range(2)],
                t50={k: [sum(r["states"][i][k] for r in rows) for i in range(2)] for k in FIELDS})


def evaluate(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Require all 36 ordered development starts")
    for i, r in enumerate(rows):
        if r["map"] != MAPS[i % 3] or len(r["states"]) != 2 or len(r["pantheon"]) != 2:
            raise ValueError("Unmatched pair")
        for state, choice in zip(r["states"], r["pantheon"], strict=True):
            if any(type(state[k]) is not int or state[k] < 0 for k in FIELDS) or state["capital_lost"] > 1:
                raise ValueError("Invalid state")
            if choice is not None and not (0 <= choice[0] <= 49 and choice[1].startswith("BELIEF_")):
                raise ValueError("Invalid pantheon")
    z = totals(rows)
    t = z["t50"]
    z["passed"] = (z["gained"] - z["lost"] >= 9 and t["capital_lost"][1] <= t["capital_lost"][0]
                   and all(20*t[k][1] >= 19*t[k][0] for k in ("cities", "science", "military_units")))
    z["by_map"] = {m: totals([r for r in rows if r["map"] == m]) for m in MAPS}
    return z


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        if not __debug__:
            raise RuntimeError("Enable assertions")
        path, = Path("runs/arb1349").glob("screen_*/eval_games.jsonl")
        games = sorted(read(path), key=lambda g: g["seed"])
        assert [g["seed"] for g in games] == list(SEEDS)
        assert all(g["cp_leak"] == 0 and g["difficulty"] == "deity" for g in games)
        pairs = [pair(g) for g in games]
        evaluate(pairs)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in pairs))
    print(json.dumps(evaluate(read(DATA)), indent=2))
