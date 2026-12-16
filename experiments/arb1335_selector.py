"""Leave one opening out on the fixed H504 development pairs."""
import json
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).parent
FEATURES = HERE / "arb1335_selector.jsonl"
KEYS = ("cities", "science", "improved_plots", "capital_lost")


def extract(seed):
    paths = [Path(f"/dev/shm/arb1309/base_{seed}"), Path(f"/dev/shm/arb1331/liberty_{seed}")]
    menus = []
    for path in paths:
        with (path / "choices.jsonl").open() as src:
            menus.append(next(x for x in map(json.loads, src) if x["sub_id"] == 6))
    a, b = menus
    assert a["origin"] == "neural" and b["origin"] == "replay_script"
    assert all(a[k] == b[k] for k in ("turn", "candidates", "state_summary"))
    return dict(seed=seed, state=a["state_summary"])


def evaluate(pairs, features):
    assert [p["seed"] for p in pairs] == [f["seed"] for f in features] == list(range(1392001, 1392037))
    states = [f["state"] for f in features]
    ids = range(len(states))

    def totals(switches):
        return {k: sum(pairs[i]["treatment" if i in switches else "control"][k] for i in ids)
                for k in KEYS}

    def choose(i):
        distances = {j: sum((a-b)**2 for a, b in zip(states[i], states[j], strict=True))
                     for j in ids if j != i}
        radius = sorted(distances.values())[5]
        neighbors = [j for j in distances if distances[j] <= radius]
        cities, science, plots, losses = [
            sum(pairs[j]["treatment"][k] - pairs[j]["control"][k] for j in neighbors)
            for k in KEYS
        ]
        return cities > 0 and science >= 0 and plots >= 0 and losses <= 0

    baseline = totals(set())
    selected = {i for i in ids if choose(i)}
    outcome = totals(selected)

    def clears(result):
        return (result["cities"] >= baseline["cities"] + 9
                and result["capital_lost"] <= baseline["capital_lost"]
                and all(20 * result[k] >= 19 * baseline[k] for k in KEYS[1:3]))

    rng = Random(1335)
    return dict(control=baseline, routed=outcome, switches=[pairs[i]["seed"] for i in sorted(selected)],
                null_passes=sum(clears(totals(set(rng.sample(ids, len(selected))))) for _ in range(1000)),
                passed=clears(outcome))


if __name__ == "__main__":
    pairs = list(map(json.loads, (HERE / "arb1331_pairs.jsonl").read_text().splitlines()))
    if "--extract" in sys.argv:
        FEATURES.write_text("".join(json.dumps(extract(p["seed"])) + "\n" for p in pairs))
    print(json.dumps(evaluate(pairs, list(map(json.loads, FEATURES.read_text().splitlines())))))
