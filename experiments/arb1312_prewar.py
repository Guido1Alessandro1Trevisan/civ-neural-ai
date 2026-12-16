"""Prospective T20 warnings on Dev-Deity. Compare scores only within maps.

Run with python3 experiments/arb1312_prewar.py panel.jsonl after settlement.
One JSON object per seed with map, days, met, risk, war and loss100.
days and met are 20-element lists, war is first incoming turn or null.
"""
import json
import math
import sys
from collections import Counter


def observe(world):
    """Use only the champion's visible tokens. Count a stack once per turn."""
    active = world.mask.astype(bool)
    rivals = world.feat[active & (world.type_id == 5)]
    owners = {round(float(r[11]) * 16) for r in rivals}
    assert len(owners) == len(rivals) and owners <= set(range(1, 6))
    for unit in world.feat[active & (world.type_id == 8)]:
        if (round(float(unit[12]) * 24) in owners and unit[2] and
                not any(unit[i] for i in (0, 8, 9)) and
                round(float(unit[7]) * 25) <= 6):
            return 1, len(owners)
    return 0, len(owners)


def measures(row):
    days, met = row["days"], row["met"]
    assert len(days) == len(met) == 20 and math.isfinite(row["risk"])
    assert all(d in (0, 1) and d <= n <= 5 for d, n in zip(days, met))
    alert = next((t for t in range(2, 21) if sum(days[:t]) >= 2), None)
    return dict(memory=100 * sum(days) + sum(met), contacts=met[-1],
                critic=row["risk"], alert=alert)


def compare(rows):
    assert len(rows) == len({x["seed"] for x in rows}) == 36
    assert Counter(x["map"] for x in rows) == dict(Pangaea=12, Continents=12, Archipelago=12)
    for row in rows:
        if type(row.get("loss100")) is not bool:
            raise ValueError("loss100 must be an observed boolean for every opening")
        if "war" not in row or (row["war"] is not None and
                                (type(row["war"]) is not int or row["war"] < 0)):
            raise ValueError("war must be a nonnegative turn or null")
    values = [measures(x) for x in rows]
    pairs = [(i, j) for i, x in enumerate(rows) for j, y in enumerate(rows)
             if x["map"] == y["map"] and x["loss100"] and not y["loss100"]]
    timely = alerts = false_alerts = 0
    for v, r in zip(values, rows):
        if v["alert"] is None:
            continue
        alerts += 1
        false_alerts += int(not r["loss100"])
        if r["loss100"] and r["war"] is not None and v["alert"] + 10 <= r["war"]:
            timely += 1
    # Integer twice-concordance keeps exact boundary cases exact.
    points = {k: sum(2 * (values[i][k] > values[j][k]) +
                     (values[i][k] == values[j][k]) for i, j in pairs)
              for k in ("memory", "contacts", "critic")}
    n = 2 * len(pairs)
    passed = (n > 0 and timely >= 4 and 10 * points["memory"] >= 7 * n and
              20 * (points["memory"] - max(points["contacts"], points["critic"])) >= n)
    return dict(pairs=len(pairs), auc={k: v / n if n else None for k, v in points.items()},
                alerts=alerts, false_alerts=false_alerts, timely=timely,
                verdict="PASS" if passed else "FALSIFIED")


if __name__ == "__main__":
    with open(sys.argv[1]) as panel:
        print(json.dumps(compare([json.loads(line) for line in panel]), indent=2))
