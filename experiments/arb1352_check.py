"""Independent counts for H556 and H557. Run with --raw to verify native logs."""
import argparse
import csv
import json
from pathlib import Path

from arb1352_library import DATA, ROOT, SEEDS, read, summarize


def recount(pair):
    seed = pair["seed"]
    for i, arm in enumerate(("base", "plan")):
        folder = ROOT / f"{arm}_{seed}"
        with (folder / "summary.csv").open() as file:
            row, = [r for r in csv.DictReader(file) if (r["turn"], r["player"]) == ("50", "0")]
        with (folder / "events.csv").open() as file:
            events = list(csv.DictReader(file))
        capital = next(e["detail"].split("|")[0] for e in events
                       if e["type"] == "city_found" and e["a"] == "0" and "capital=1" in e["detail"])
        lost = any(e["type"] == "capture" and e["b"] == "0" and int(e["turn"]) <= 50
                   and e["detail"].split("|")[0] == capital for e in events)
        for k, v in pair["t50"][i].items():
            assert v == (int(lost) if k == "capital_lost" else int(row[k])), (seed, arm, k)
        picked = [[], []]
        for x in read(folder / "choices.jsonl"):
            if x["origin"] == "replay_script":
                tag = x["candidates"][x["chosen_idx"]]["tag"]
                picked[["TECH_WRITING", "BUILDING_LIBRARY"].index(tag)].append(x["turn"])
        assert picked == (pair["orders"] if i else [[], []])


def counts(rows, key):
    return [sum(x[key] == x["target"] for x in rows if x["sub"] == s) for s in (0, 1)]


def totals(rows):
    return [sum(x["sub"] == s for x in rows) for s in (0, 1)]


def checked_basis(rows):
    train, test = [[x for x in rows if x["split"] == split] for split in ("train", "test")]
    assert len(rows) == len(train) + len(test) == len({(x["seed"], x["sub"]) for x in rows})
    for data, seeds in [(train, range(1392001, 1392037)), (test, SEEDS)]:
        assert all(x["seed"] in seeds and len(x["native"]) == 10 and 0 <= x["error"] < 5e-5
                   and (14 <= x["turn"] <= 30 if x["sub"] == 0 else 25 <= x["turn"] <= 51)
                   for x in data)
        assert sum(totals(data)) == len(data)
    n0, n1 = totals(train)
    best = max(range(10), key=lambda j: sum((n1, n0)[x["sub"]] for x in train
                                             if x["native"][j] == x["target"]))
    for x in test:
        x["shared"] = x["native"][best]
    n, m = totals(test)
    hits = {k: counts(test, k) for k in ("champion", "learned", "null", "shared")}
    a, b = hits["learned"]
    passed = min(n, m) >= 18 and 5*a >= 4*n and 5*b >= 4*m and all(
        5*((a-c)*m + (b-d)*n) >= n*m for c, d in (hits["null"], hits["shared"]))
    return dict(best=best, n=[n, m], hits=hits, passed=passed)


def main(raw):
    pairs = read(DATA)
    if raw:
        for pair in pairs:
            recount(pair)
    ref = summarize(pairs)
    changes = {k: sum(x["t50"][1][k] - x["t50"][0][k] for x in pairs)
               for k in ("science", "cities", "military_units", "capital_lost")}
    stages = sum(bool(x["orders"][0]) and bool(x["orders"][1]) for x in pairs)
    passed = (10*changes["science"] >= sum(x["t50"][0]["science"] for x in pairs)
              and stages >= 18 and min(changes["cities"], changes["military_units"],
                                       -changes["capital_lost"]) >= 0)
    assert passed == ref["passed"] and stages == ref["both"]
    print(json.dumps(dict(library=changes, both=stages, passed=passed,
                          basis=checked_basis(read(DATA.with_name("arb1352_basis.jsonl"))))))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true")
    main(parser.parse_args().raw)
