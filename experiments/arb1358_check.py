"""Recount the registered price comparison from saved logits and native menus."""
import json
from itertools import product
from pathlib import Path

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep verification enabled")
    rows = list(map(json.loads, Path("runs/arb1358/prices.jsonl").read_text().splitlines()))
    assert len(rows) == 36
    n = wins = menus = 0
    minimum = float("inf")
    for seed, row in enumerate(rows, 1449001):
        assert seed == row["seed"]
        folder = Path("/dev/shm/arb1352") / f"base_{seed}"
        with (folder / "choices.jsonl").open() as fp:
            sales = [x for x in map(json.loads, fp) if x["sub_id"] == 12 and x["turn"] < 51
                     and "diplo_lux_sell" in [c["tag"] for c in x["candidates"]]]
        assert len(sales) == row["menus"]
        if not sales:
            continue
        menus += len(sales)
        n += 1
        assert sales[0]["turn"] == row["turn"] and row["error"] < 5e-5
        left, right = row["orders"]
        assert len(left["margin"]) == len(right["margin"]) == 11
        minimum = min(minimum, *left["margin"], *right["margin"])
        wins += min(left["margin"][0], right["margin"][0]) > 0
        assert left["picks"][0] == right["picks"][0] == 7
    assert n >= 12 and minimum > 0
    count = sum(sum(bits) >= wins for bits in product((0, 1), repeat=n))
    print(json.dumps(dict(menus=menus, openings=n, wins=wins, minimum_margin=minimum,
                          tail=count, draws=2**n)))
