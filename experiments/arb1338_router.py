"""H521. Retrospective upper bound for a prewar branch filter.

Each start offers a frozen champion and alternatives played from turn zero.
This does not simulate switching a live game or certify a search policy.
"""
from collections import Counter, defaultdict
import json

from arb1310_paired_credit import DATA, FEATURES, TEST


def priority(delta, rank, *, growth_only=False):
    """Only inputs available in a paired T50 comparison, with a fixed tie break."""
    if delta is None:
        return None
    state = dict(zip(FEATURES + ["incoming"], delta, strict=True))
    if min(state["pop"], state["sci"]) <= 0:
        return None
    if not growth_only and min(state["cities"], state["military_units"]) < 0:
        return None
    return state["sci"], state["pop"], -rank


def assess(rows, exact):
    groups = defaultdict(dict)
    growth_wins = set()
    for wave, seed, diff, _, rank, win, _, _, delta, _, same_flags, _ in rows:
        if wave not in TEST or diff not in ("emperor", "immortal") or (exact and not same_flags):
            continue
        arms = groups[wave, seed, diff]
        if rank in arms or win not in (-1, 0, 1):
            raise ValueError("Invalid paired arm")
        arms[rank] = (priority(delta, rank), win)
        # Descriptive attribution only. This set never enters branch selection.
        if win == 1 and priority(delta, rank, growth_only=True) is not None:
            growth_wins.add(seed)
    if len({key[1] for key in groups}) != len(groups):
        raise ValueError("An opening appears more than once")
    result = {k: Counter() for k in ("emperor", "immortal")}
    for (_, _, diff), arms in groups.items():
        kept = {i: p for i, (p, _) in arms.items() if p is not None}
        chosen = max(kept, key=kept.get) if kept else None
        change = 0 if chosen is None else arms[chosen][1]
        result[diff].update(starts=1, switches=int(bool(kept)), gains=int(change > 0),
                            losses=int(change < 0), oracle=int(any(arms[i][1] > 0 for i in kept)),
                            unrestricted=int(any(y > 0 for _, y in arms.values())))
    pooled = result["emperor"] + result["immortal"]
    n = pooled["gains"] + pooled["losses"]
    lift = pooled["oracle"] / len(groups)
    passed = (lift >= .05 and n > 0 and pooled["gains"] / n >= .62
              and all(v["gains"] > v["losses"] for v in result.values()))
    return dict(by_difficulty=result, oracle_pp=100 * lift, passed=passed,
                winning_starts_with_joint_growth=len(growth_wins))


if __name__ == "__main__":
    records = list(map(json.loads, DATA.read_text().splitlines()))
    print(json.dumps(dict(all_arms=assess(records, False),
                          same_flags=assess(records, True)), indent=2))
