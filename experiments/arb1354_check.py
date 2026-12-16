"""Independent arithmetic and raw-menu checks for arb1354 on the controller."""
from collections import Counter
from itertools import permutations
import json
import math
from pathlib import Path
import re
import sqlite3

from arb1354_overlap import DATA, evaluate, extract

ROOT = Path("runs/arb1354")


def records(path):
    return list(map(json.loads, path.read_text().splitlines()))


def check_identity(rows, result):
    mass = Counter({0: 1})
    total = common = mixed = 0
    for r in rows:
        a, b = r["wins"]
        match = lambda v: sum(i and j for i, j in zip(a, v))
        common += match(b)
        values = Counter(match(v) for v in permutations(b))
        mixed += len(values) > 1
        merged = Counter()
        for old, n in mass.items():
            for k, count in values.items():
                merged[old+k] += n*count
        mass = merged
        picked = [z for flag, z in zip(a, b) if flag]
        total += sum(picked)/len(picked) if picked else b[0]
    assert common == result["common"] and mixed == result["doubly_mixed"]
    assert math.isclose(total, result["selected"])
    assert sum(n for k, n in mass.items() if k >= common)/sum(mass.values()) == result["p"]


def paths(folder, label, start):
    for s in range(start, start+36):
        path = Path("/dev/shm")/folder/f"{label}_{s}"
        log = (path/"game.log").read_text()
        civ = re.search(r"slot=0 civ=(\S+)", log).group(1)
        for r in records(path/"choices.jsonl"):
            if r["sub_id"] in (0, 1):
                yield s, civ, r, [c["tag"] for c in r["candidates"]]


def check_windows():
    all_rows = records(ROOT/"decisions.jsonl")
    for arm in ("base", "plan"):
        rows = [r for r in all_rows if r["arm"] == arm]
        bad = set()
        errors = Counter()
        for (s, _, x, tags), r in zip(paths("arb1352", arm, 1449001), rows, strict=True):
            j = x["sub_id"]
            assert (s, j, x["turn"]) == (r["seed"], r["sub"], r["turn"])
            if j == 1:
                for i, tag in enumerate(("BUILDING_LIBRARY", "UNIT_ARCHER", "BUILDING_WALLS",
                                         "UNIT_SETTLER", "UNIT_WORKER"), 1):
                    pick = r["real"][i]
                    if (tags[pick-1] if pick else None) != (tag if tag in tags else None):
                        errors[tag] += 1
            if x["turn"] not in (range(14, 31), range(25, 45))[j]:
                continue
            target = ("TECH_WRITING", "BUILDING_LIBRARY")[j]
            y = tags.index(target)+1 if target in tags else 0
            assert r["real"][j] == y
            if r["null"][j] != y:
                bad.add(s)
        assert len(bad) == 36
        print(arm, errors)


def check_classes():
    from fc_local_fow_cert import DEFAULT_DB

    with sqlite3.connect(Path(DEFAULT_DB).resolve().as_uri()+"?mode=ro", uri=True) as db:
        # Cross-check via civilization overrides instead of unit/building classes.
        table = {(c, k.replace("CLASS_", "_")): v for c, k, v in db.execute(
            "SELECT * FROM Civilization_UnitClassOverrides UNION ALL "
            "SELECT * FROM Civilization_BuildingClassOverrides")}
    rows = iter(records(ROOT/"class_decisions.jsonl"))
    error, correct, n, seen, misses = 0, 0, 0, set(), Counter()
    for args in [("arb1312", "base", 1412001), ("arb1353", "plan", 1449001)]:
        for seed, civ, x, tags in paths(*args):
            if x["sub_id"] == 0:
                continue
            for _ in range(5):
                r = next(rows)
                goal = r["goal"]
                expected = table.get((civ, goal), goal)
                wanted = expected if expected in tags else None
                assert (r["seed"], r["want"]) == (seed, wanted)
                if wanted and wanted != goal:
                    n += 1
                    seen.add(seed)
                    correct += wanted == r["chosen"]
                error += r["chosen"] != (goal if goal in tags else None)
                if wanted != r["chosen"]:
                    misses[civ, goal, r["chosen"]] += 1
    assert next(rows, None) is None
    pooled = json.loads((ROOT/"classes.json").read_text())["pooled"]
    assert [correct, n, len(seen)] == pooled["replacement_hits"]
    assert (error, sum(misses.values())) == (pooled["exact_tag_errors"], pooled["class_errors"])
    print(misses)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    data = records(DATA)
    assert data == list(extract())
    report = evaluate(data)
    assert report == json.loads((ROOT/"overlap.json").read_text())
    for group, key in [(data[:36], "first36"), (data[:45], "king"), (data[45:], "conditional")]:
        check_identity(group, report[key])
    for changed in (data[:-1], data[:-1]+data[:1], [dict(data[0], wins=[[1]*3, [1, 2, 0]])]+data[1:]):
        try:
            evaluate(changed)
        except ValueError:
            continue
        raise AssertionError("Invalid outcomes accepted")
    check_windows()
    check_classes()
    print("Independent checks passed")
