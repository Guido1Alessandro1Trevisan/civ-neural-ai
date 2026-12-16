"""Recount the 36 H544 openings. Use --extract with PYTHONPATH=scripts:src on the controller."""
import argparse
import csv
import json
from pathlib import Path

from arb1329_recovery import FIELDS, MAPS, SEEDS, read, snapshot

DATA = Path(__file__).with_suffix(".jsonl")
PLAN = [{"seat": 0, "sub_id": 1, "max_turn": 25, "tag": "UNIT_CARAVAN"},
        {"seat": 0, "sub_id": 8, "max_turn": 49, "tag": "TR_EXT_MAJOR"}]


def inspect(path, treatment):
    audit = json.loads((path / "audit.json").read_text())
    assert (audit["seat"], audit["final_turn"]) == (0, 51)
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    for key in ("SUB_CITY_PRODUCTION", "SUB_TRADE_ROUTE"):
        assert audit["subsystems"][key]["orders_rejected"] == 0
    rows = read(path / "choices.jsonl")
    orders = {}
    first = None
    for i, row in enumerate(rows):
        assert row["seat"] == 0
        tags = [c["tag"] for c in row["candidates"]]
        rule = next((r for r in PLAN if treatment and r["tag"] not in orders
                     and row["sub_id"] == r["sub_id"] and row["turn"] <= r["max_turn"]
                     and r["tag"] in tags), None)
        assert row["origin"] == ("replay_script" if rule else "neural")
        if rule:
            assert 0 <= row["chosen_idx"] < len(tags) and tags[row["chosen_idx"]] == rule["tag"]
            orders[rule["tag"]] = row["turn"]
            if first is None:
                first = i
    state = snapshot(path, 50)
    with (path / "summary.csv").open() as f:
        t50, = [r for r in csv.DictReader(f) if r["player"] == "0" and r["turn"] == "50"]
    state.update({k: int(t50[k]) for k in ("techs", "gold_per_turn")})
    state["major_order"] = int(any(x["sub_id"] == 8 and x["turn"] <= 49
                                   and x["chosen_idx"] >= 0
                                   and x["candidates"][x["chosen_idx"]]["tag"] == "TR_EXT_MAJOR"
                                   for x in rows))
    return rows, state, orders, first


def extract(seed):
    root = Path("/dev/shm/arb1347")
    control, treatment = (root / f"{arm}_{seed}" for arm in ("base", "trade"))
    assert not (control / "override.jsonl").exists()
    assert read(treatment / "override.jsonl") == PLAN
    if seed < 1392005:
        original = Path("/dev/shm/arb1333") / control.name
        for name in ("choices.jsonl", "g.fct1", "summary.csv"):
            assert (control / name).read_bytes() == (original / name).read_bytes()
    a, before, _, _ = inspect(control, False)
    b, after, orders, i = inspect(treatment, True)
    assert a[:i] == b[:i]
    if i is not None:
        for k in ("turn", "sub_id", "actor_id", "state_summary", "candidates"):
            assert a[i][k] == b[i][k]
    else:
        assert before == after
    return dict(seed=seed, orders=orders, t50=[before, after])


def summarize(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Expected the 36 ordered H508 starts")
    for row in rows:
        if len(row["t50"]) != 2:
            raise ValueError("Missing arm")
        for arm in row["t50"]:
            if any(type(arm[k]) is not int or arm[k] < 0 for k in (*FIELDS, "techs", "major_order")):
                raise ValueError("Invalid snapshot")
            if max(arm["major_order"], arm["capital_lost"]) > 1:
                raise ValueError("Nonbinary indicator")
    totals = {k: [sum(r["t50"][i][k] for r in rows) for i in (0, 1)]
              for k in (*FIELDS, "techs", "gold_per_turn", "major_order")}
    delta = {k: b-a for k, (a, b) in totals.items()}
    passed = (totals["major_order"][1] >= 12 and 10*delta["science"] >= totals["science"][0]
              and min(delta["cities"], delta["military_units"]) >= 0 and delta["capital_lost"] <= 0)
    orders = {rule["tag"]: sum(rule["tag"] in r["orders"] for r in rows) for rule in PLAN}
    return dict(t50=totals, scripted=orders, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        if not __debug__:
            raise RuntimeError("Enable assertions")
        games = sorted(read(Path("runs/arb1292/screen_arb1292_control_deity/eval_games.jsonl")),
                       key=lambda g: g["seed"])
        assert [g["seed"] for g in games] == list(SEEDS)
        assert all(g["difficulty"] == "deity" and g["cp_leak"] == 0 and g["map"] == MAPS[i % 3]
                   for i, g in enumerate(games))
        assert read(DATA.with_name("arb1347_trade.jsonl")) == PLAN
        rows = [extract(s) for s in SEEDS]
        summarize(rows)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(summarize(read(DATA)), indent=2))
