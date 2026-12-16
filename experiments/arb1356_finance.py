"""Offline financing screen on H556 histories. Use --extract for raw logs.

The any-city count bounds the number of starts that could act. Matching the
subsequent production city is retrospective and never used for policy input.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from arb1352_library import DATA, ROOT, SEEDS, read

LIBRARY = "BUILDING_LIBRARY"
MENUS = Path(__file__).with_suffix(".jsonl")


def inspect(folder, expected_turns):
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["seat"] == audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    assert audit["final_turn"] == 51
    assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in (folder / "game.log").read_text()
    offers = []
    target = None
    for x in read(folder / "choices.jsonl"):
        t = x["turn"]
        assert x["seat"] == 0
        if t > 44:
            break
        cs = x["candidates"]
        selected = cs[x["chosen_idx"]]
        if x["sub_id"] == 1 and x["origin"] == "replay_script":
            assert selected["tag"] == LIBRARY and t == expected_turns[0]
            target = x["actor_id"]
            break
        if t < 25 or x["sub_id"] != 3 or cs[0]["tag"] != "HOLD_GOLD":
            continue
        assert x["origin"] == "neural" and cs[0]["id"] == -1 and len(cs) > 1
        assert all(c["sub_id"] & 3 in (1, 2) and 0 < c["feat"][1] <= 1 for c in cs[1:])
        assert not offers or t > offers[-1]["turn"]
        offers.append(dict(turn=t, hold=x["chosen_idx"] == 0, k=len(cs),
                           min_share=min(c["feat"][1] for c in cs[1:]),
                           libraries=[c["sub_id"] >> 2 for c in cs[1:] if c["tag"] == LIBRARY]))
    assert bool(expected_turns) == (target is not None)
    return target, offers


def summarize(rows):
    assert [r["seed"] for r in rows] == list(SEEDS)
    holds = [m for r in rows for m in r["menus"] if m["hold"]]
    streaks = Counter()
    for r in rows:
        last = -1
        streak = 0
        for m in r["menus"]:
            if m["hold"]:
                streak = streak + 1 if last + 1 == m["turn"] else 1
                last = m["turn"]
                streaks[r["seed"]] = max(streaks[r["seed"]], streak)
    def starts(test):
        return sum(any(test(r, m) for m in r["menus"]) for r in rows)
    matches = starts(lambda r, m: m["hold"] and r["city"] in m["libraries"])
    return dict(starts=len(rows), first_orders=sum(r["city"] is not None for r in rows),
                menus=sum(len(r["menus"]) for r in rows), holds=len(holds),
                max_k=max(m["k"] for r in rows for m in r["menus"]),
                hold_starts=len(streaks), five_consecutive_holds=sum(n >= 5 for n in streaks.values()),
                median_cheapest_gold_share_on_hold=median(m["min_share"] for m in holds),
                half_budget_or_less=starts(lambda r, m: m["hold"] and m["min_share"] <= .5),
                any_city_offer=starts(lambda r, m: bool(m["libraries"])),
                same_city_hold=matches, passed=matches >= 18)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        results = []
        for pair in read(DATA):
            s = pair["seed"]
            assert s in SEEDS
            city, menus = inspect(ROOT / f"plan_{s}", pair["orders"][1])
            results.append(dict(seed=s, city=city, menus=menus))
        summarize(results)
        MENUS.write_text("".join(json.dumps(row) + "\n" for row in results))
    print(json.dumps(summarize(read(MENUS)), indent=2))
