"""H548. Does a T200 ranking generalize to a second draw of the action?"""
from collections import Counter
from itertools import product
import json

import numpy as np

from arb1348_credit import DATA, load, models


def vote(actions, values, outcomes):
    """Return votes for the same draws and the complementary draws."""
    if sorted(Counter(actions).values()) != [2, 2]:
        return None
    a, b = [[i for i, v in enumerate(actions) if v == choice] for choice in sorted(set(actions))]
    same, retest = [], []
    for i, j in product(range(2), repeat=2):
        margin = values[a[i]] - values[b[j]]
        pick = int(margin > 1e-10) - int(margin < -1e-10)
        same.append(pick * (outcomes[a[i]] - outcomes[b[j]]))
        retest.append(pick * (outcomes[a[1-i]] - outcomes[b[1-j]]))
    return same, retest


def summarize(records):
    same, retest = [], []
    for pair in records:
        if pair is not None:
            same.extend(pair[0])
            retest.extend(pair[1])

    def counts(v):
        good, bad = v.count(1), v.count(-1)
        # Gain vs uniform on a decisive split is half a win. Each of
        # the four splits contributes a quarter to its opening.
        return dict(correct=good, wrong=bad, accuracy=good/(good+bad) if good+bad else None,
                    net=(good-bad)/8, lift_pp=100*(good-bad)/(8*len(records)))
    # Even a perfect picker gains at most half a win per supported start.
    supported = len(same) // 4
    return dict(groups=len(records), supported=supported, ceiling_pp=50 * supported / len(records),
                same=counts(same), retest=counts(retest))


def evaluate():
    source, seeds, y, x, ok = load()
    teacher = models(source, seeds, y, x)["teacher"]
    rows = sorted(map(json.loads, DATA.read_text().splitlines()), key=lambda r: (r["source"], r["seed"]))
    votes = []
    for i, row in enumerate(rows):
        actions = row["actions"] if row["abstain"] is None and ok[i, 1] else []
        votes.append(vote(actions, teacher[i].tolist(), y[i].tolist()))
    results = {label: summarize([votes[i] for i in np.flatnonzero(mask)]) for label, mask in
               (("all", source >= 2), ("emperor", source == 2), ("immortal", source == 3))}
    a = results["all"]["retest"]
    results["passed"] = ((a["accuracy"] or 0) > .62 and a["lift_pp"] > 5
                         and min(results[k]["retest"]["net"] for k in ("emperor", "immortal")) > 0)
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive checks")
    print(json.dumps(evaluate(), indent=2))
