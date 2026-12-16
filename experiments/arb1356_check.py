"""Recount H568 by map coordinates and native menu order instead of packed IDs."""
import json
from pathlib import Path
from statistics import median


def check():
    root = Path("/dev/shm/arb1352")
    counts = dict(starts=0, first_orders=0, menus=0, holds=0, max_k=0,
                  hold_starts=0, five_consecutive_holds=0, half_budget_or_less=0,
                  any_city_offer=0, same_city_hold=0)
    shares = []
    for seed in range(1449001, 1449037):
        rows = list(map(json.loads, (root / f"plan_{seed}/choices.jsonl").read_text().splitlines()))
        counts["starts"] += 1
        cut = next((i for i, r in enumerate(rows) if r["subsystem"] == "SUB_CITY_PRODUCTION"
                    and r["origin"] == "replay_script"), len(rows))
        target = None
        if cut < len(rows):
            counts["first_orders"] += 1
            order = rows[cut]["candidates"][rows[cut]["chosen_idx"]]
            assert order["tag"] == "BUILDING_LIBRARY"
            target = order["x"], order["y"]
        turns, buys, offers, cheapest = set(), set(), set(), []
        for row in rows[:cut]:
            if row["subsystem"] != "SUB_CITY_PURCHASE" or row["actor_id"] != 2:
                continue
            if not 25 <= row["turn"] <= 44:
                continue
            options = row["candidates"]
            counts["menus"] += 1
            counts["max_k"] = max(counts["max_k"], len(options))
            coords = {(c["x"], c["y"]) for c in options if c["tag"] == "BUILDING_LIBRARY"}
            offers.update(coords)
            if options[row["chosen_idx"]]["tag"] == "HOLD_GOLD":
                buys.update(coords)
                turns.add(row["turn"])
                cheapest.append(min(c["feat"][6] for c in options if c["id"] >= 0))
        counts["holds"] += len(turns)
        counts["hold_starts"] += bool(turns)
        counts["five_consecutive_holds"] += any(turns.issuperset(range(t, t+5)) for t in turns)
        counts["half_budget_or_less"] += any(x <= .5 for x in cheapest)
        counts["any_city_offer"] += bool(offers)
        counts["same_city_hold"] += target in buys
        shares.extend(cheapest)
    counts["median_cheapest_gold_share_on_hold"] = median(shares)
    counts["passed"] = counts["same_city_hold"] >= 18
    from arb1356_finance import MENUS, read, summarize
    assert counts == summarize(read(MENUS))
    print(counts)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    check()
