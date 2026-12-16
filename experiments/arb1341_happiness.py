"""H529. Rank different archived policies using only their T50 happiness.

Each opening gets one vote split uniformly over its eligible challengers.
Changes in wins are versus always taking control. A tied or missing score
leaves that branch with control. This cannot identify the effect of buying land.
"""
from collections import defaultdict
import hashlib
import json

import numpy as np

from arb1310_paired_credit import DATA, FEATURES, TEST


def panel():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != "93adb61f31319b0e5b9530837daaefeab95d6182515c265dc649044730268474":
        raise ValueError("Expected the frozen H474 archive")
    groups = defaultdict(dict)
    for wave, seed, level, _, rank, win, _, _, delta, _, exact, _ in map(json.loads, DATA.read_text().splitlines()):
        if wave not in TEST or level not in ("emperor", "immortal") or not exact:
            continue
        group = groups[level, seed]
        if rank in group or win not in (-1, 0, 1):
            raise ValueError("Invalid paired arm")
        if delta is None:
            group[rank] = (0, win, False)
        else:
            h = delta[FEATURES.index("happiness")]
            group[rank] = (int(h > 0) - int(h < 0), win, delta[0] == delta[1] == 0)
    if len({s for _, s in groups}) != 1152 or len(groups) != 1152:
        raise ValueError("Invalid H474 panel")
    return groups


def score(arms, same_size=False):
    """Weights stay fixed before selecting the diagnostic stratum."""
    weight = 1 / len(arms)
    selected = [(d, y) for d, y, equal in arms if not same_size or equal]
    return np.array([len(selected), sum(d > 0 for d, _ in selected),
                     sum(d > 0 and y > 0 for d, y in selected),
                     sum(d > 0 and y < 0 for d, y in selected),
                     sum(d*y > 0 for d, y in selected),
                     sum(d*y < 0 for d, y in selected)]) * weight


def report(x):
    mass, switched, gains, losses, correct, wrong = x.sum(axis=0)
    # One sign per opening even if two comparisons share a control.
    signed = x[:, 4] - x[:, 5]
    signed = signed[signed != 0]
    # One or two challengers per start. Double each margin for an integer
    # lattice and count the exact upper tail under symmetric signs.
    steps = np.abs(2 * signed)
    if not np.isin(steps, [1, 2]).all():
        raise ValueError("Unexpected challenger weights")
    counts = {0: 1}
    for step in steps.astype(int).tolist():
        updated = defaultdict(int)
        for value, n in counts.items():
            updated[value + step] += n
            updated[value - step] += n
        counts = updated
    tail = sum(n for value, n in counts.items() if value >= 2 * signed.sum())
    return dict(weight=mass, switched=switched, gains=gains, losses=losses,
                lift_pp=100 * (gains-losses) / mass, concordant=correct, discordant=wrong,
                accuracy=correct / (correct+wrong) if correct+wrong else None,
                clusters_with_nonzero_margin=len(signed), sign_p=tail / 2**len(signed))


def evaluate(groups):
    results = {}
    for level in ("emperor", "immortal", "pooled", "same_size"):
        x = np.stack([score(list(arms.values()), level == "same_size")
                      for (diff, _), arms in groups.items()
                      if diff == level or level in ("pooled", "same_size")])
        results[level] = report(x)
    p = results["pooled"]
    results["passed"] = bool(p["lift_pp"] >= 5 and (p["accuracy"] or 0) >= .62
                             and min(results[d]["lift_pp"] for d in ("emperor", "immortal")) > 0)
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(panel()), indent=2, allow_nan=False))
