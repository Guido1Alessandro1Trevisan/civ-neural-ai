"""Post hoc sensitivity of H555 to within-opening shuffling. No model selection."""
import json
from multiprocessing import Pool
from statistics import median

from arb1351_race import DATA, evaluate


def shuffled(seed):
    return evaluate(list(map(json.loads, DATA.read_text().splitlines())), null_seed=seed)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with Pool(3) as pool:
        # Include the original comparison. Model initialization stays fixed.
        draws = pool.map(shuffled, range(1351, 1391))
    base = json.loads(DATA.with_name("result.json").read_text())
    assert draws[0] == base["shuffled"]["all"]
    output = {}
    for metric in ("accuracy", "lift_pp"):
        observations = [r[metric] for r in draws]
        output[metric] = dict(median=median(observations), low=min(observations), high=max(observations),
                              at_least_observed=sum(v >= base["race"]["all"][metric] for v in observations))
    print(json.dumps(dict(n=len(draws), **output), indent=2))
