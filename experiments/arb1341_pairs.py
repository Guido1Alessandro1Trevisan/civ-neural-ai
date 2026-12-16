"""H528. Early luxury land purchase against the same greedy Deity openings.

Use --extract on the controller with PYTHONPATH=scripts:src. No flags
recomputes the screen from the companion observations. No terminal labels.
"""
import argparse
import csv
import json
from pathlib import Path

from arb1329_recovery import MAPS, SEEDS, read, snapshot

DATA = Path(__file__).with_suffix(".jsonl")
PLAN = [dict(seat=0, sub_id=3, actor_id=99, max_turn=25, tag="BUY_LUX_PLOT")]


def chosen(row):
    assert 0 <= row["chosen_idx"] < len(row["candidates"])
    return row["candidates"][row["chosen_idx"]]


def audit_arm(path, game):
    audit = json.loads((path / "audit.json").read_text())
    assert audit["seat"] == 0 and audit["final_turn"] == 51
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    log = (path / "game.log").read_text()
    assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
    assert all(f"slot={k} civ={c} leader={game['major_leaders'][k]}" in log
               for k, c in game["major_civs"].items())
    rows = read(path / "choices.jsonl")
    buys = [r for r in rows if r["sub_id"] == 3 and chosen(r)["id"] >= 0]
    stats = audit["subsystems"]["SUB_CITY_PURCHASE"]
    assert stats["orders_rejected"] == 0 and stats["orders_neural"] == len(buys)
    with (path / "summary.csv").open() as f:
        turns = [r for r in csv.DictReader(f) if r["player"] == "0" and 1 <= int(r["turn"]) <= 50]
    assert [int(r["turn"]) for r in turns] == list(range(1, 51))
    result = snapshot(path, 50)
    result.update(unhappy_turns=sum(int(r["happiness"]) < 0 for r in turns),
                  unhappy=int(int(turns[-1]["happiness"]) < 0),
                  gold=int(turns[-1]["gold"]),
                  other_buys=sum(r["actor_id"] != 99 and r["turn"] <= 50 for r in buys))
    return rows, result


def extract(game):
    seed = game["seed"]
    assert seed in SEEDS and game["difficulty"] == "deity" and game["cp_leak"] == 0
    base = Path(f"/dev/shm/arb1333/base_{seed}")
    lux = Path(f"/dev/shm/arb1341/lux_{seed}")
    assert not (base / "override.jsonl").exists() and read(lux / "override.jsonl") == PLAN
    a, control = audit_arm(base, game)
    b, treatment = audit_arm(lux, game)
    assert all(r["origin"] == "neural" for r in a)
    overrides = [i for i, r in enumerate(b) if r["origin"] != "neural"]
    first = next(((i, j) for i, r in enumerate(a) if r["turn"] <= 25 and r["sub_id"] == 3
                  and r["actor_id"] == 99 for j, c in enumerate(r["candidates"])
                  if c["tag"] == "BUY_LUX_PLOT"), None)
    turn = None
    if first is None:
        assert a == b and control == treatment
    else:
        i, j = first
        assert overrides == [i] and a[:i] == b[:i]
        assert all(a[i][k] == b[i][k] for k in ("turn", "seat", "actor_id", "sub_id",
                                                "state_summary", "candidates"))
        assert chosen(a[i])["tag"] == "HOLD_TILE_BUY"
        assert b[i]["origin"] == "replay_script" and b[i]["chosen_idx"] == j
        assert chosen(b[i])["id"] >= 0 and chosen(b[i])["tag"] == "BUY_LUX_PLOT"
        turn = b[i]["turn"]
    return dict(seed=seed, map=game["map"], turn=turn, control=control, treatment=treatment)


def summarize(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Expected 36 ordered openings")
    arms = ("control", "treatment")
    keys = ("unhappy_turns", "unhappy", "cities", "science", "capital_lost", "population",
            "improved_plots", "military_units", "gold", "other_buys")
    for i, r in enumerate(rows):
        t = r["turn"]
        if (r["map"] != MAPS[i % 3] or (t is None and r["control"] != r["treatment"])
                or (t is not None and (type(t) is not int or not 0 <= t <= 25))):
            raise ValueError("Invalid intervention")
        for arm in arms:
            x = r[arm]
            if (any(type(x[k]) is not int or (k != "gold" and x[k] < 0) for k in keys)
                    or x["capital_lost"] > 1 or x["unhappy"] > 1
                    or not x["unhappy"] <= x["unhappy_turns"] <= 49 + x["unhappy"]):
                raise ValueError("Invalid snapshot")
    totals = {k: [sum(r[a][k] for r in rows) for a in arms] for k in keys}
    turns = [r["turn"] for r in rows if r["turn"] is not None]
    a, b = totals["unhappy_turns"]
    passed = (len(turns) >= 30 and a > 0 and 5*b <= 4*a
              and totals["unhappy"][0] - totals["unhappy"][1] >= 4
              and totals["capital_lost"][0] >= totals["capital_lost"][1]
              and all(totals[k][0] <= totals[k][1] for k in ("cities", "science")))
    return dict(purchases=len(turns), totals=totals, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        if not __debug__:
            raise RuntimeError("Enable assertions")
        assert read(DATA.with_name("arb1341_lux.jsonl")) == PLAN
        games = read(Path("runs/arb1292/screen_arb1292_control_deity/eval_games.jsonl"))
        pairs = [extract(g) for g in sorted(games, key=lambda g: g["seed"])]
        summarize(pairs)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in pairs))
    print(json.dumps(summarize(read(DATA)), indent=2))
