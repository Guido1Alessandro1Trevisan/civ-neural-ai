"""H520. Compare a single granary order against the H508 controls.

Use --extract with the native traces on the controller (PYTHONPATH=scripts:src).
Without arguments, recompute the screen from the matched observations. Neither
the intervention nor the T50 endpoint is a search-free strength result.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from arb1329_recovery import FIELDS, MAPS, SEEDS, read, snapshot

DATA = Path(__file__).with_suffix(".jsonl")
TAG = "BUILDING_GRANARY"
PLAN = [dict(seat=0, sub_id=1, max_turn=20, consume_once=True, tag=TAG)]


def offered(x):
    return (x["seat"] == 0 and x["turn"] <= 20 and x["sub_id"] == 1
            and any(c["tag"] == TAG for c in x["candidates"]))


def picked(x):
    return x["candidates"][x["chosen_idx"]]["tag"]


def extract(game):
    seed = game["seed"]
    assert seed in SEEDS and game["difficulty"] == "deity" and game["cp_leak"] == 0
    base = Path(f"/dev/shm/arb1333/base_{seed}")
    growth = Path(f"/dev/shm/arb1338/growth_{seed}")
    assert not (base / "override.jsonl").exists()
    assert read(growth / "override.jsonl") == read(DATA.with_name("arb1338_granary.jsonl")) == PLAN
    for path in (base, growth):
        audit = json.loads((path / "audit.json").read_text())
        assert audit["seat"] == 0 and audit["final_turn"] == 51
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        log = (path / "game.log").read_text()
        assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
        assert all(f"slot={k} civ={c} leader={game['major_leaders'][k]}" in log
                   for k, c in game["major_civs"].items())
    a, b = (read(p / "choices.jsonl") for p in (base, growth))
    assert all(x["origin"] == "neural" and x["seat"] == 0 for x in a)
    index = next((i for i, x in enumerate(a) if offered(x)), None)
    original = turn = None
    if index is None:
        assert a == b
    else:
        assert [i for i, x in enumerate(b) if x["origin"] != "neural"] == [index]
        assert a[:index] == b[:index]
        x, y = a[index], b[index]
        assert all(x[k] == y[k] for k in ("turn", "seat", "actor_id", "sub_id", "state_summary", "candidates"))
        assert y["origin"] == "replay_script" and picked(y) == TAG
        original, turn = picked(x), x["turn"]
        assert any(t["turn"] == turn and t["executed"] and t["prod_queue"].startswith(TAG + "(")
                   for t in read(growth / "trace.jsonl"))
    return dict(seed=seed, map=game["map"], original=original, turn=turn,
                **{str(t): [snapshot(p, t) for p in (base, growth)] for t in (20, 50)})


def summarize(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Expected 36 complete, ordered starts")
    for i, r in enumerate(rows):
        if r["map"] != MAPS[i % 3]:
            raise ValueError("Map mismatch")
        if (r["original"] is None) != (r["turn"] is None) or not 0 <= (r["turn"] or 0) <= 20:
            raise ValueError("Invalid intervention")
    report = dict(original=Counter(r["original"] for r in rows))
    for t in ("20", "50"):
        for r in rows:
            a, b = r[t]
            for state in (a, b):
                if (state.keys() != set(FIELDS) or state["capital_lost"] not in (0, 1)
                        or any(type(x) is not int or x < 0 for x in state.values())):
                    raise ValueError("Invalid snapshot")
        left, right = [{k: sum(r[t][i][k] for r in rows) for k in FIELDS} for i in range(2)]
        pairs = {k: [sum(r[t][u][k] > r[t][1-u][k] for r in rows) for u in (1, 0)] for k in FIELDS}
        report[t] = dict(control=left, treatment=right, higher_lower=pairs)
    a, b = report["50"]["control"], report["50"]["treatment"]
    report["passed"] = (all(10*b[k] >= 11*a[k] for k in ("science", "population"))
                        and all(b[k] >= a[k] for k in ("cities", "military_units"))
                        and b["capital_lost"] <= a["capital_lost"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        if not __debug__:
            raise RuntimeError("Extraction requires assertions")
        games = read(Path("runs/arb1292/screen_arb1292_control_deity/eval_games.jsonl"))
        data = [extract(g) for g in sorted(games, key=lambda g: g["seed"])]
        summarize(data)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in data))
    print(json.dumps(summarize(read(DATA)), indent=2))
