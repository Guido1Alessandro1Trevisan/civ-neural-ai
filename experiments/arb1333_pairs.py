"""Validate the T50 research experiment. Counts refer to starts, never unit completions."""
import csv
import json
from pathlib import Path
import sys

from arb1329_recovery import FIELDS, MAPS, SEEDS, read, snapshot

ROOT = Path("/dev/shm/arb1333")
DATA = Path(__file__).with_suffix(".jsonl")
PLAN = read(DATA.with_name("arb1333_construction.jsonl"))
ORDER = ["TECH_" + t for t in ("ANIMAL_HUSBANDRY", "MINING", "ARCHERY", "THE_WHEEL",
                              "MASONRY", "CONSTRUCTION")]
UNIT = "UNIT_COMPOSITE_BOWMAN"


def state(path, choices):
    result = snapshot(path, 50)
    with (path / "events.csv").open() as f:
        dates = [int(x["turn"]) for x in csv.DictReader(f) if x["type"] == "tech"
                 and x["a"] == "0" and x["detail"] == "TECH_CONSTRUCTION" and int(x["turn"]) <= 50]
    assert len(dates) <= 1
    result["construction_turn"] = next(iter(dates), None)
    for channel in ("production", "purchase"):
        menus = [x for x in choices if x["turn"] <= 50 and x["subsystem"] == "SUB_CITY_" + channel.upper()
                 and any(c["tag"] == UNIT for c in x["candidates"])]
        result[channel + "_menus"] = len(menus)
        result[channel + "_picks"] = sum(x["candidates"][x["chosen_idx"]]["tag"] == UNIT for x in menus)
    return result


def extract(game):
    seed = game["seed"]
    assert seed in SEEDS and game["difficulty"] == "deity" and game["cp_leak"] == 0
    assert PLAN == [dict(seat=0, sub_id=0, max_turn=45, consume_once=False, tag=t) for t in ORDER]
    base, tech = (ROOT / f"{a}_{seed}" for a in ("base", "tech"))
    assert not (base / "override.jsonl").exists() and read(tech / "override.jsonl") == PLAN
    for p in (base, tech):
        audit = json.loads((p / "audit.json").read_text())
        assert audit["final_turn"] == 51 and audit["seat"] == 0
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        log = (p / "game.log").read_text()
        assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
        assert all(f"slot={k} civ={c} leader={game['major_leaders'][k]}" in log
                   for k, c in game["major_civs"].items())
    a, b = (read(p / "choices.jsonl") for p in (base, tech))
    assert all(x["origin"] == "neural" and x["seat"] == 0 for x in a)
    i = next(j for j, x in enumerate(b) if x["origin"] == "replay_script")
    assert a[:i] == b[:i] and b[i]["turn"] == 0
    assert all(a[i][k] == b[i][k] for k in ("seat", "sub_id", "turn", "actor_id", "state_summary", "candidates"))
    overrides = 0
    for x in b:
        assert x["seat"] == 0
        tags = [c["tag"] for c in x["candidates"]]
        target = None
        if x["sub_id"] == 0 and x["turn"] <= 45:
            target = next((t for t in ORDER if t in tags), None)
        if target is None:
            assert x["origin"] == "neural"
        else:
            assert x["origin"] == "replay_script" and tags[x["chosen_idx"]] == target
            overrides += 1
    return dict(seed=seed, map=game["map"], overrides=overrides, control=state(base, a), treatment=state(tech, b))


def summarize(rows):
    if [x["seed"] for x in rows] != list(SEEDS):
        raise ValueError("Expected 36 ordered development pairs")
    for i, row in enumerate(rows):
        if row["map"] != MAPS[i % 3] or row["overrides"] <= 0:
            raise ValueError("Unexpected map or missing treatment")
        for arm in ("control", "treatment"):
            x = row[arm]
            turn = x["construction_turn"]
            if turn is not None and not 1 <= turn <= 50:
                raise ValueError("Invalid date")
            if x["capital_lost"] not in (0, 1) or any(x[k] < 0 for k in FIELDS):
                raise ValueError("Invalid state")
            for c in ("production", "purchase"):
                if not 0 <= x[c + "_picks"] <= x[c + "_menus"]:
                    raise ValueError("Invalid command count")

    def totals(arm):
        states = [r[arm] for r in rows]
        z = {k: sum(x[k] for x in states) for k in FIELDS}
        z["by40"] = sum((x["construction_turn"] or 99) <= 40 for x in states)
        for k in ("menus", "picks"):
            for c in ("production", "purchase"):
                z[c + "_" + k] = sum(x[c + "_" + k] > 0 for x in states)
            z[k] = sum(x["production_" + k] + x["purchase_" + k] > 0 for x in states)
        return z

    a, b = totals("control"), totals("treatment")
    passed = (b["by40"] >= 24 and b["picks"] >= a["picks"] + 9
              and b["capital_lost"] <= a["capital_lost"]
              and all(20 * b[k] >= 19 * a[k] for k in ("cities", "science")))
    return dict(control=a, treatment=b, passed=passed, overrides=sum(r["overrides"] for r in rows))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if sys.argv[1:] == ["--extract"]:
        games = read(Path("runs/arb1292/screen_arb1292_control_deity/eval_games.jsonl"))
        rows = [extract(g) for g in sorted(games, key=lambda g: g["seed"])]
        summarize(rows)
        DATA.write_text("".join(json.dumps(x) + "\n" for x in rows))
    print(json.dumps(summarize(read(DATA)), indent=2))
