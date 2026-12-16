"""H539. Assess role specialization through T50 on the H508 starts.

Use --extract with PYTHONPATH=scripts:src on the controller to regenerate
the companion observations. No terminal results or future events enter plan().
"""
import argparse
import json
from pathlib import Path

from arb1329_recovery import FIELDS, MAPS, SEEDS, read
from arb1331_pairs import state

DATA = Path(__file__).with_suffix(".jsonl")


def plan(first):
    if (first["turn"], first["seat"], first["sub_id"]) != (0, 0, 1) or first["actor_id"] < 0:
        raise ValueError("Expected the initial capital production prompt")
    opts = dict(min_turn=25, max_turn=49, consume_once=False, seat=0, sub_id=2)
    return [dict(opts, actor_id=first["actor_id"], tag="FOCUS_FOOD"),
            dict(opts, tag="FOCUS_PRODUCTION")]


def extract(game):
    seed = game["seed"]
    assert seed in SEEDS and game["difficulty"] == "deity" and game["cp_leak"] == 0
    base = Path(f"/dev/shm/arb1333/base_{seed}")
    roles = Path(f"/dev/shm/arb1345/roles_{seed}")
    assert not (base / "override.jsonl").exists()
    for path in (base, roles):
        audit = json.loads((path / "audit.json").read_text())
        assert audit["seat"] == 0 and audit["final_turn"] == 51
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        citizens = audit["subsystems"]["SUB_CITY_CITIZENS"]
        assert citizens["orders_rejected"] == 0
        log = (path / "game.log").read_text()
        assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
        assert all(f"slot={k} civ={c} leader={game['major_leaders'][k]}" in log
                   for k, c in game["major_civs"].items())
    a, b = (read(p / "choices.jsonl") for p in (base, roles))
    assert all(x["origin"] == "neural" for x in a)
    first = next(x for x in b if x["sub_id"] == 1)
    assert read(roles / "override.jsonl") == plan(first)
    i = next(j for j, x in enumerate(b) if x["origin"] == "replay_script")
    assert a[:i] == b[:i]
    assert all(a[i][k] == b[i][k] for k in ("turn", "seat", "actor_id", "sub_id",
                                             "state_summary", "candidates"))
    counts = [0, 0]
    threat = settler_only = 0
    last = {}
    observed = 0
    for x in b:
        # In the next menu, feature 3 marks the current city focus.
        if x["sub_id"] == 2 and x["actor_id"] in last:
            t, previous = last[x["actor_id"]]
            if x["turn"] == t + 1:
                assert any(c["tag"] == previous and c["feat"][3] > 0 for c in x["candidates"])
                observed += 1
        assert x["seat"] == 0
        if x["sub_id"] == 2 and 25 <= x["turn"] < 50:
            satellite = int(x["actor_id"] != first["actor_id"])
            tag = ("FOCUS_FOOD", "FOCUS_PRODUCTION")[satellite]
            assert x["origin"] == "replay_script" and 0 <= x["chosen_idx"] < len(x["candidates"])
            assert x["candidates"][x["chosen_idx"]]["tag"] == tag
            # Descriptive only. See the production-focus candidate construction
            # in the staged v18 CivFullControlEmpire.h. Threat can overlap a settler.
            if not satellite:
                prod, = [c["feat"] for c in x["candidates"] if c["tag"] == "FOCUS_PRODUCTION"]
                if prod[0] > 1:
                    threat += int(prod[2] > .9)
                    settler_only += int(prod[2] <= .9)
            counts[satellite] += 1
            last[x["actor_id"]] = x["turn"], tag
        else:
            assert x["origin"] == "neural"
    return dict(seed=seed, map=game["map"], orders=counts, observed=observed,
                threat=threat, settler_only=settler_only, t50=[state(p) for p in (base, roles)])


def summarize(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Expected all 36 ordered starts")
    keys = (*FIELDS, "unhappy")
    for i, r in enumerate(rows):
        if r["map"] != MAPS[i % 3] or len(r["orders"]) != 2 or len(r["t50"]) != 2:
            raise ValueError("Wrong map or missing arm")
        if any(type(x) is not int or x < 0 for x in r["orders"]) or not sum(r["orders"]):
            raise ValueError("Invalid focus counts")
        for x in r["t50"]:
            if (any(type(x[k]) is not int or x[k] < 0 for k in keys)
                    or max(x["capital_lost"], x["unhappy"]) > 1):
                raise ValueError("Invalid snapshot")
    totals = {k: [sum(r["t50"][i][k] for r in rows) for i in range(2)] for k in keys}
    deltas = {k: b-a for k, (a, b) in totals.items()}
    passes = (10*deltas["science"] >= totals["science"][0] and deltas["population"] > 0
              and min(deltas["cities"], deltas["military_units"]) >= 0
              and max(deltas["unhappy"], deltas["capital_lost"]) <= 0)
    return dict(threat=sum(r["threat"] for r in rows),
                settler_only=sum(r["settler_only"] for r in rows),
                observed=sum(r["observed"] for r in rows),
                orders=list(map(sum, zip(*(r["orders"] for r in rows)))), t50=totals,
                passed=passes)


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
