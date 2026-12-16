"""H556. Recount matched prefixes, or use --extract with PYTHONPATH=scripts:src."""
import argparse
import csv
import json
from pathlib import Path

from arb1329_recovery import FIELDS, MAPS, read, snapshot

SEEDS = range(1449001, 1449037)
ROOT = Path("/dev/shm/arb1352")
DATA = Path(__file__).with_suffix(".jsonl")
PLAN = read(DATA.with_name("arb1352_plan.jsonl"))
KEYS = (*FIELDS, "techs", "happiness", "production")


def inspect(path, game, treatment):
    from fc_eval import _row_to_snapshot

    audit = json.loads((path / "audit.json").read_text())
    assert (audit["seat"], audit["final_turn"]) == (0, 51)
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    for sub in ("SUB_RESEARCH", "SUB_CITY_PRODUCTION"):
        assert audit["subsystems"][sub]["orders_rejected"] == 0
    log = (path / "game.log").read_text()
    assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
    assert all(f"slot={k} civ={c} leader={game['major_leaders'][k]}" in log
               for k, c in game["major_civs"].items())
    script = path / "override.jsonl"
    assert read(script) == PLAN if treatment else not script.exists()
    choices = read(path / "choices.jsonl")
    first, orders = None, [[], []]
    for i, x in enumerate(choices):
        assert x["seat"] == 0
        tags = [c["tag"] for c in x["candidates"]]
        sub = x["sub_id"]
        rule = next((p for p in PLAN if treatment and p["sub_id"] == sub and
                     p["min_turn"] <= x["turn"] <= p["max_turn"] and p["tag"] in tags), None)
        assert x["origin"] == ("replay_script" if rule else "neural")
        if rule:
            assert 0 <= x["chosen_idx"] < len(tags) and tags[x["chosen_idx"]] == rule["tag"]
            orders[sub].append(x["turn"])
            if first is None:
                first = i
    state = snapshot(path, 50)
    with (path / "summary.csv").open() as f:
        row, = [x for x in csv.DictReader(f) if x["turn"] == "50" and x["player"] == "0"]
    state.update({k: int(row[k]) for k in ("techs", "happiness", "production")})
    if not treatment:
        assert _row_to_snapshot(row) == game["snapshots"]["t50"], game["seed"]
        assert state["capital_lost"] == int(game["cap_lost"] and game["cap_loss_turn"] <= 50)
    return choices, orders, state, first


def extract(game):
    seed = game["seed"]
    a, _, before, _ = inspect(ROOT / f"base_{seed}", game, False)
    b, orders, after, i = inspect(ROOT / f"plan_{seed}", game, True)
    assert a[:i] == b[:i]
    if i is None:
        assert before == after
    else:
        for key in ("turn", "seat", "sub_id", "actor_id", "state_summary", "candidates"):
            assert a[i][key] == b[i][key]
    return dict(seed=seed, map=game["map"], orders=orders, t50=[before, after])


def metrics(rows):
    sums = {k: [sum(r["t50"][a][k] for r in rows) for a in (0, 1)] for k in KEYS}
    deltas = [r["t50"][1]["science"] - r["t50"][0]["science"] for r in rows]
    return dict(totals=sums, science_up=sum(d > 0 for d in deltas),
                science_down=sum(d < 0 for d in deltas),
                both=sum(all(r["orders"]) for r in rows))


def summarize(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Missing, duplicated or unexpected seed")
    for i, r in enumerate(rows):
        if r["map"] != MAPS[i % 3] or len(r["t50"]) != 2 or len(r["orders"]) != 2:
            raise ValueError("Malformed pair")
        for t in r["t50"]:
            if any(type(t[k]) is not int or (k != "happiness" and t[k] < 0) for k in KEYS):
                raise ValueError("Invalid state")
            if t["capital_lost"] > 1:
                raise ValueError("Invalid capital flag")
    result = metrics(rows)
    v = result["totals"]
    result["passed"] = (result["both"] >= 18 and 10*v["science"][1] >= 11*v["science"][0]
                        and all(v[k][1] >= v[k][0] for k in ("cities", "military_units"))
                        and v["capital_lost"][1] <= v["capital_lost"][0])
    result["maps"] = {m: metrics([r for r in rows if r["map"] == m]) for m in MAPS}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        if not __debug__:
            raise RuntimeError("Enable assertions")
        folder, = Path("runs/arb1349").glob("screen_*/eval_games.jsonl")
        games = sorted(read(folder), key=lambda x: x["seed"])
        assert [x["seed"] for x in games] == list(SEEDS)
        assert all(x["difficulty"] == "deity" and x["cp_leak"] == 0 for x in games)
        pairs = [extract(x) for x in games]
        summarize(pairs)
        DATA.write_text("".join(json.dumps(x) + "\n" for x in pairs))
    print(json.dumps(summarize(read(DATA)), indent=2))
