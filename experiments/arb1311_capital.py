"""Reproduce the T0 placement and PLAN diagnostics from 36 Dev-Deity starts.

Run with python3 experiments/arb1311_capital.py. Input fields include own
production snapshots on turns 1 through 20. Their sum is a tempo proxy.
Unchanged starts share one continuation across all three arms.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from arb1309_defense_plan import design


def target(row):
    return row["proposal"] if row["proposal"] >= 0 else row["choice"]


def plan_score(rows):
    """Use only legal candidate vectors. All menus from one map stay together."""
    matches = Counter()
    counts = Counter()
    frozen = 0
    for held in sorted({r["map"] for r in rows}):
        train = [r for r in rows if r["map"] != held]
        matrices = [design(r["native"]["features"]) for r in train]
        x = np.vstack(matrices)
        y = np.concatenate([(np.arange(len(m)) == target(r)) - 1 / len(m)
                            for r, m in zip(train, matrices)])
        active = np.any(x != 0, axis=0)
        x = x[:, active]
        w = np.linalg.solve(x.T @ x + .1 * np.eye(x.shape[1]), x.T @ y)
        for r in rows:
            if r["map"] != held:
                continue
            scores = design(r["native"]["features"])[:, active] @ w
            j = target(r)
            kind = "move" if r["proposal"] >= 0 else "stay"
            counts[kind] += 1
            matches[kind] += int(scores[j] > np.delete(scores, j).max() + 1e-10)
            frozen += int(kind == "move" and j in r["native"]["frozen"])
    passed = (counts["move"] >= 8 and 4 * matches["move"] >= 3 * counts["move"]
              and 10 * matches["stay"] >= 9 * counts["stay"]
              and 20 * (sum(matches.values()) - counts["stay"]) >= len(rows))
    return dict(correct=matches, counts=counts, frozen_moves=frozen,
                max_error=max(r["native"]["err"] for r in rows), passed=passed)


def totals(rows, arm):
    snaps = [r[arm] if r["proposal"] >= 0 else r["control"] for r in rows]
    assert all(len(x["production"]) == 20 for x in snaps)
    return dict(production=sum(sum(x["production"]) for x in snaps),
                **{k: sum(x[k] for x in snaps) for k in ("pop", "cities", "sci")})


def production_contrast(rows, baseline):
    """Summarize paired changes, counting nontriggers as ties."""
    delta = Counter()
    signs = Counter()
    for r in rows:
        gain = 0
        if r["proposal"] >= 0:
            gain = sum(r["move"]["production"]) - sum(r[baseline]["production"])
        delta[r["map"]] += gain
        signs["higher" if gain > 0 else "lower" if gain < 0 else "equal"] += 1
    return dict(by_map=delta, counts=signs)


def evaluate(rows):
    assert sorted(r["seed"] for r in rows) == list(range(1392001, 1392037))
    assert Counter(r["map"] for r in rows) == dict(Pangaea=12, Continents=12, Archipelago=12)
    for r in rows:
        assert len(r["native"]["frozen"]) == 10 and r["native"]["err"] < 5e-5
        assert r["choice"] != r["proposal"]
        for j in [target(r), r["choice"], *r["native"]["frozen"]]:
            assert 0 <= j < len(r["native"]["features"])
        assert r["proposal"] >= -1
        assert ("move" in r) == ("wait" in r) == (r["proposal"] >= 0)
    eligible = [r for r in rows if r["proposal"] >= 0]
    reachable = sum(r["loss100"] for r in eligible)
    assert reachable >= 4 and all(r["replay_rows"] > 2 for r in eligible)
    assert all(r["move"]["hill"] and not r["wait"]["hill"] for r in eligible)
    arms = {a: totals(rows, a) for a in ("control", "wait", "move")}
    contrasts = {a: production_contrast(rows, a) for a in ("control", "wait")}
    move, stay, wait = arms["move"], arms["control"], arms["wait"]
    passed = (all(r["move"]["found_turn"] <= 1 for r in eligible)
              and move["production"] > max(stay["production"], wait["production"])
              and move["pop"] >= stay["pop"] and move["cities"] >= stay["cities"])
    return dict(eligible=len(eligible), reachable=reachable,
                losses=sum(r["loss100"] for r in rows),
                replay_rows=sum(r["replay_rows"] for r in eligible),
                totals=arms, production_changes=contrasts,
                tempo_passed=passed, plan=plan_score(rows))


if __name__ == "__main__":
    data = Path(__file__).with_suffix(".jsonl")
    print(json.dumps(evaluate([json.loads(line) for line in data.read_text().splitlines()]),
                     indent=2))
