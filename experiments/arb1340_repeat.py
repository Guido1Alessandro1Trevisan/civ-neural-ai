"""H526. Repeat a terminal branch comparison on the other recorded continuations.

No new simulation. Every opening has weight one, including unsupported
openings and ties. Replicas share a world and may share hidden information.
This cannot certify a live search policy.
"""
from collections import Counter, defaultdict
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from arb1324_transfer import DATA, load_panel


def compare(actions, wins):
    """Sum concordant and discordant rankings over the four possible splits."""
    if sorted(Counter(actions).values()) != [2, 2]:
        return 0, 0, 0
    a, b = [[wins[i] for i in range(4) if actions[i] == choice] for choice in sorted(set(actions))]
    products = [(a[i] - b[j]) * (a[1-i] - b[1-j]) for i, j in product(range(2), repeat=2)]
    return 1, products.count(1), products.count(-1)


def summarize(values):
    n, yes, no = map(int, np.sum(values, axis=0))
    # For each decisive replication the winning branch yields half a win
    # more than random choice. A tied first draw or tied retest gives zero.
    return dict(groups=len(values), supported=n, agree=yes, reverse=no,
                rank_accuracy=yes/(yes+no) if yes+no else None,
                net_wins=(yes-no)/8, lift_pp=100*(yes-no)/(8*len(values)))


def null_tail(clusters, observed):
    """Convolve the exact, one-sided null conditional on each seed's draws.

    Use a common permutation across difficulties on overlapping seeds.
    This tests exchangeability of recorded draws, not independence of games.
    """
    counts = Counter({0: 1})
    for group in clusters.values():
        dist = Counter()
        for perm in permutations(range(4)):
            total = 0
            for actions, wins in group:
                _, yes, no = compare(actions, [wins[i] for i in perm])
                total += yes - no
            dist[total] += 1
        updated = Counter()
        for a, na in counts.items():
            for b, nb in dist.items():
                updated[a+b] += na*nb
        counts = updated
    assert sum(counts.values()) == 24**len(clusters)
    return sum(v for k, v in counts.items() if k >= observed)/sum(counts.values())


def evaluate(rows):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    source, labels = load_panel(rows)
    values, clusters = [], defaultdict(list)
    for r, y in zip(rows, labels.tolist(), strict=True):
        actions = r["actions"] if r["abstain"] is None else []
        if actions and (len(actions) != 4 or not 0 <= r["turn"] < 50):
            raise ValueError("Invalid first split")
        values.append(compare(actions, y))
        if r["source"] and values[-1][0] and sum(y) == 2:
            clusters[r["seed"]].append((actions, y))
    values = np.array(values)
    report = {k: summarize(values[mask]) for k, mask in (
        ("king", source == 0), ("emperor", np.isin(source, [1, 2])),
        ("immortal", source == 3), ("primary", source != 0))}
    a = report["primary"]
    a["informative_seeds"] = len(clusters)
    a["p_ge_observed"] = null_tail(clusters, a["agree"]-a["reverse"])
    report["passed"] = ((a["rank_accuracy"] or 0) >= .62 and a["lift_pp"] >= 5
                        and min(report[k]["net_wins"] for k in ("emperor", "immortal")) > 0)
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(list(map(json.loads, Path(DATA).read_text().splitlines()))), indent=2))
