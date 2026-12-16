"""H579. Funding at the first two hypothetical retries in H577.

Run from the repository root on the controller. No resource offers, deal
legality, rival identity, acceptance or downstream game effects are inferred.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path

from arb1359_funds import extract


def coverage(rows):
    assert len(rows) == len({(r["wave"], r["episode"]) for r in rows}) == 192
    sizes = Counter(r["seed"] for r in rows)
    assert len(sizes) == 36
    counts = defaultdict(Counter)
    for row in rows:
        samples = row["samples"]
        assert len(samples) in (0, 3)
        bids = []
        for log_gold, norm_gpt in samples[1:]:
            # Half-unit thresholds distinguish adjacent integer values in FP16.
            cash = 8 * log_gold >= math.log1p(39.5)
            income = 100 * norm_gpt >= .5
            bids.append((cash, income))
        for name, flag in {
            "control": False,  # free on every attempt
            "either": any(cash or income for cash, income in bids),
            "cash": any(cash for cash, _ in bids),
            "income": any(income for _, income in bids),
            "first_retry": bool(bids) and any(bids[0]),
            "complete": bool(bids),
        }.items():
            counts[name][row["seed"]] += int(flag)
    result = {}
    for name, hits in counts.items():
        share = sum(Fraction(hits[s], sizes[s]) for s in sizes) / len(sizes)
        result[name] = dict(episodes=sum(hits.values()), sources=sum(n > 0 for n in hits.values()),
                            weighted_share=float(share))
    treatment = result["either"]
    return dict(sources=len(sizes), episodes=len(rows), arms=result,
                passed=treatment["weighted_share"] >= .20 and treatment["sources"] >= 12)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    print(json.dumps(coverage(list(extract())), indent=2))
