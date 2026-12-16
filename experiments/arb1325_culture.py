"""Recompute the T20 opening screen from paired controller observations."""
import json
from pathlib import Path

MAPS = ("Pangaea", "Continents", "Archipelago")
METRICS = ("policies", "cities", "population", "workers", "improved_plots", "techs")


def evaluate(rows):
    """The natural control and a forced Worker replay must agree on all endpoints."""
    rows = sorted(rows, key=lambda x: x["seed"])
    if [x["seed"] for x in rows] != list(range(1412001, 1412037)):
        raise ValueError("Expected one pair for each arb1312 opening")
    for i, row in enumerate(rows):
        if row["map"] != MAPS[i % 3] or row["tag"] not in ("BUILDING_MONUMENT", "BUILDING_STELE"):
            raise ValueError("Unexpected map or opening")
        if row["control"] != row["sham"] or not row["choices_match"]:
            raise ValueError("Worker replay diverged from the champion")
        for arm in ("control", "treatment"):
            if any(type(row[arm][k]) is not int or row[arm][k] < 0 for k in METRICS):
                raise ValueError("Invalid T20 reading")

    def totals(group):
        return {k: [sum(r[arm][k] for r in group) for arm in ("control", "treatment")]
                for k in METRICS}

    pooled = totals(rows)
    delta = {k: b - a for k, (a, b) in pooled.items()}
    passed = delta["policies"] >= 30 and delta["cities"] >= 0 and delta["population"] >= 0
    return dict(passed=passed, totals=pooled, delta=delta,
                by_map={m: totals([r for r in rows if r["map"] == m]) for m in MAPS})


if __name__ == "__main__":
    data = Path(__file__).with_suffix(".jsonl")
    print(json.dumps(evaluate(list(map(json.loads, data.read_text().splitlines()))), indent=2))
