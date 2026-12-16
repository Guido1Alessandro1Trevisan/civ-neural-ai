"""H525. Local macro screen on reused openings, with no terminal inference.

Run --extract on the controller with PYTHONPATH=scripts:src to regenerate
the companion observations. The two interventions form one joint policy.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from arb1329_recovery import FIELDS, MAPS, SEEDS, read, snapshot
from arb1331_pairs import state

DATA = Path(__file__).with_suffix(".jsonl")
BUILDINGS = ("BUILDING_MONUMENT", "BUILDING_STELE")
POLICIES = ("POLICY_BRANCH_LIBERTY", "POLICY_CITIZENSHIP", "POLICY_REPUBLIC", "POLICY_COLLECTIVE_RULE")


def selected(row):
    assert 0 <= row["chosen_idx"] < len(row["candidates"])
    return row["candidates"][row["chosen_idx"]]["tag"]


def extract(game):
    seed = game["seed"]
    assert seed in SEEDS and game["difficulty"] == "deity" and game["cp_leak"] == 0
    base = Path(f"/dev/shm/arb1333/base_{seed}")
    labor = Path(f"/dev/shm/arb1340/labor_{seed}")
    assert not (base / "override.jsonl").exists()
    plan = [dict(turn=0, seat=0, sub_id=1, tag=k) for k in BUILDINGS]
    plan += [dict(seat=0, sub_id=6, max_turn=50, tag=k) for k in POLICIES]
    assert read(labor / "override.jsonl") == read(DATA.with_name("arb1340_labor.jsonl")) == plan
    for path in (base, labor):
        audit = json.loads((path / "audit.json").read_text())
        assert audit["seat"] == 0 and audit["final_turn"] == 51
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        log = (path / "game.log").read_text()
        assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
        assert all(f"slot={k} civ={c} leader={game['major_leaders'][k]}" in log
                   for k, c in game["major_civs"].items())
    a, b = (read(p / "choices.jsonl") for p in (base, labor))
    assert all(x["origin"] == "neural" for x in a)
    idx = next(i for i, x in enumerate(b) if x["origin"] == "replay_script")
    assert a[:idx] == b[:idx] and selected(a[idx]) == "UNIT_WORKER"
    assert all(a[idx][k] == b[idx][k] for k in ("turn", "seat", "actor_id", "sub_id",
                                               "state_summary", "candidates"))
    assert b[idx]["turn"] == 0 and b[idx]["sub_id"] == 1 and selected(b[idx]) in BUILDINGS
    for folder, decision in ((base, a[idx]), (labor, b[idx])):
        order = read(folder / "trace.jsonl")[0]
        assert order["executed"] and order["turn"] == 0
        assert order["prod_queue"].startswith(selected(decision) + "(")
    turns = []
    for i, x in enumerate(b):
        assert x["seat"] == 0
        if i == idx:
            continue
        tags = {c["tag"] for c in x["candidates"]}
        choice = next((k for k in POLICIES if k in tags), None)
        if x["sub_id"] == 6 and x["turn"] <= 50 and choice:
            assert x["origin"] == "replay_script" and selected(x) == choice == POLICIES[len(turns)]
            turns.append(x["turn"])
        else:
            assert x["origin"] == "neural"
    return dict(seed=seed, map=game["map"], order=selected(b[idx]), policy_turns=turns,
                t20=[snapshot(p, 20) for p in (base, labor)], t50=[state(p) for p in (base, labor)])


def summarize(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Expected 36 complete ordered starts")
    for i, r in enumerate(rows):
        ts = r["policy_turns"]
        if (r["map"] != MAPS[i % 3] or r["order"] not in BUILDINGS or len(ts) > 4
                or ts != sorted(ts) or any(type(t) is not int or not 0 <= t <= 50 for t in ts)):
            raise ValueError("Invalid plan")
        for t in ("t20", "t50"):
            a, b = r[t]
            for x in (a, b):
                if (any(type(x[k]) is not int or x[k] < 0 for k in FIELDS)
                        or x["capital_lost"] > 1 or (t == "t50" and x["unhappy"] not in (0, 1))):
                    raise ValueError("Invalid snapshot")
    result = dict(buildings=Counter(r["order"] for r in rows))
    for t in (20, 50):
        keys = (*FIELDS, "unhappy") if t == 50 else FIELDS
        result[f"t{t}"] = {
            k: [sum(r[f"t{t}"][i][k] for r in rows) for i in (0, 1)] for k in keys}
        result[f"choices{t}"] = {
            k: sum(len(r["policy_turns"]) > j and r["policy_turns"][j] <= t for r in rows)
            for j, k in enumerate(POLICIES)}
    z = result["t50"]
    result["passed"] = (result["choices20"][POLICIES[1]] >= 30
                        and 10*z["cities"][1] >= 11*z["cities"][0]
                        and all(z[k][1] >= z[k][0] for k in ("improved_plots", "science", "military_units"))
                        and all(z[k][1] <= z[k][0] for k in ("capital_lost", "unhappy")))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        if not __debug__:
            raise RuntimeError("Enable assertions")
        games = read(Path("runs/arb1292/screen_arb1292_control_deity/eval_games.jsonl"))
        pairs = [extract(g) for g in sorted(games, key=lambda g: g["seed"])]
        summarize(pairs)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in pairs))
    print(json.dumps(summarize(read(DATA)), indent=2))
