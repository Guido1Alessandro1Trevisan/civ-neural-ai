"""Recount H570 using action IDs and enumerate all random opponent draws."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

from arb1357_contact import DATA, ROOT, read, summarize


def check_raw(rows):
    games, = Path("runs/arb1349").glob("screen_*/eval_games.jsonl")
    labels = {g["seed"]: g["war_trace"]["dows"] for g in read(games)}
    for row in rows:
        seed = row["seed"]
        times = set()
        for x in read(ROOT / f"base_{seed}/choices.jsonl"):
            if x["sub_id"] != 12 or x["turn"] > 30:
                continue
            for c in x["candidates"]:
                if c["id"] == 2 and c["tag"].startswith("diplo_") and c["feat"][6] == 0:
                    times.add((round(x["turn"] - 50*c["feat"][15]), c["sub_id"]))
        assert sorted(times) == list(map(tuple, row["met"]))
        wars = sorted((t, a) for t, a, b, _ in labels[seed] if b == 0)
        assert (wars[0][0] if wars else None) == row["first"]
        assert sorted(set(a for t, a in wars if t == row["first"])) == row["attackers"]


def recount(rows):
    sets, hits = [], 0
    for row in rows:
        if row["met"] and row["first"] in range(50, 101):
            draws = [a in row["attackers"] for _, a in sorted(row["met"])]
            hits += draws[0]
            sets.append(draws)
    counts = Counter(sum(draw) for draw in product(*sets))
    n = sum(counts.values())
    mean = Fraction(sum(k*v for k, v in counts.items()), n)
    tail = Fraction(sum(v for k, v in counts.items() if k >= hits), n)
    result = summarize(rows)
    assert (hits, float(mean), float(tail)) == tuple(result[k] for k in ("hits", "uniform_expected", "p_upper"))
    return dict(draws=n, hits=hits, mean=str(mean), tail=str(tail), histogram=counts)


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("Keep checks enabled")
    data = read(DATA)
    if sys.argv[1:] == ["--raw"]:
        check_raw(data)
    print(json.dumps(recount(data)))
