"""Exercise the registered thresholds without game data."""
from copy import deepcopy

from arb1333_pairs import FIELDS, MAPS, SEEDS, summarize


def arm():
    return dict(dict.fromkeys(FIELDS, 0), cities=20, science=20, construction_turn=None,
                production_menus=0, production_picks=0, purchase_menus=0, purchase_picks=0)


def check():
    rows = [dict(seed=s, map=MAPS[i % 3], control=arm(), treatment=arm(), overrides=1)
            for i, s in enumerate(SEEDS)]
    for i, row in enumerate(rows):
        row["treatment"].update(cities=19, science=19, construction_turn=40 if i < 24 else 41,
                                production_menus=2, production_picks=2 if i < 9 else 0,
                                purchase_menus=1, purchase_picks=int(i < 2))
    assert summarize(rows)["passed"]
    assert summarize(rows)["treatment"]["picks"] == 9
    for key, val, idx in [("cities", 18, 0), ("science", 18, 0), ("capital_lost", 1, 0),
                          ("production_picks", 0, 8), ("construction_turn", 41, 23)]:
        trial = deepcopy(rows)
        trial[idx]["treatment"][key] = val
        assert not summarize(trial)["passed"], key
    for bad in [rows[:-1], rows[:35] + [rows[0]], rows[::-1]]:
        try:
            summarize(bad)
        except ValueError:
            continue
        raise AssertionError("Invalid seeds accepted")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check()
