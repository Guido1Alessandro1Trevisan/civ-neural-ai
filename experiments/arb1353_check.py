"""Independent recount and data validation for the three local screens."""
from collections import Counter
import csv
import json
from pathlib import Path

D = Path("runs/arb1353")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def neural():
    bank = read(Path("experiments/arb1353_readout.jsonl"))
    first = [x for x in bank if x["split"] == "test"]
    z = json.loads((D/"readout.json").read_text())["test"]
    assert len({(x["sub"], x["seed"]) for x in first}) == len(first) == 58
    assert {x["seed"] for x in first} == set(range(1449001, 1449037))
    assert all(x["error"] < 5e-5 for x in bank)
    for strategy in ("action", "null", "world", "champion"):
        good = Counter(x["seed"] for x in first if x[strategy] == x["target"])
        hits = Counter(x["sub"] for x in first if x[strategy] == x["target"])
        assert [hits[0], hits[1]] == z[strategy]["hits"]
        assert sum(n == 2 for n in good.values()) == z[strategy]["joint"]
    specificity = json.loads((D/"specificity.json").read_text())
    rows = read(D/"menus.jsonl")
    assert max(x["error"] for x in rows) < 5e-5
    for j, (name, lo, hi, tag) in enumerate((("research", 14, 30, "TECH_WRITING"),
                                              ("production", 25, 44, "BUILDING_LIBRARY"))):
        expected = Counter()
        for s in range(1449001, 1449037):
            for x in read(Path(f"/dev/shm/arb1352/base_{s}/choices.jsonl")):
                if x["sub_id"] == j and lo <= x["turn"] <= hi:
                    expected[s, x["turn"], tag in {c["tag"] for c in x["candidates"]}] += 1
        items = [x for x in rows if x["sub"] == j]
        window = [x for x in items if x["turn"] <= hi]
        assert expected == Counter((x["seed"], x["turn"], x["present"]) for x in window)
        for key, group, choice in (("selected", [x for x in window if x["present"]], "correct"),
                                   ("retained", [x for x in window if not x["present"]], "correct"),
                                   ("adam_first", [x for x in items if x["first"]], "adam")):
            assert [len(group)-sum(not x[choice] for x in group), len(group)] == specificity[name][key]
    print("Neural recount and native menu denominators passed")


def faith():
    from fc_eval import capital_event_direction
    from arb1353_faith import DATA, evaluate

    rows = read(DATA)
    counts = []
    for i, arm in enumerate(("arb1352/base", "arb1353/plan")):
        n = 0
        for s, pair in enumerate(rows, 1449001):
            folder = Path(f"/dev/shm/{arm}_{s}")
            events = read(folder/"choices.jsonl")
            raw = [x for x in events if x["subsystem"] == "SUB_RELIGION" and x["turn"] < 50
                   and x["candidates"][x["chosen_idx"]]["feat"][14] == 0]
            assert len(raw) == int(pair["pantheon"][i] is not None)
            n += len(raw)
            with (folder/"summary.csv").open() as stream:
                line, = [r for r in csv.DictReader(stream) if (r["turn"], r["player"]) == ("50", "0")]
            with (folder/"events.csv").open() as stream:
                loss = any(capital_event_direction(r, 0) < 0 for r in csv.DictReader(stream)
                           if int(r["turn"]) < 51)
            for k, value in pair["states"][i].items():
                assert value == (int(loss) if k == "capital_lost" else int(line[k]))
        counts.append(n)
    result = json.loads((D/"faith.json").read_text())
    assert counts == result["pantheons"]
    assert json.loads(json.dumps(evaluate(rows))) == result
    for bad in (rows[1:], rows + rows[-1:], rows[::-1], [dict(rows[0], pantheon=[[50, "BELIEF_X"], None])] + rows[1:]):
        try:
            evaluate(bad)
        except ValueError:
            continue
        raise AssertionError("Invalid panel accepted")
    print("Paired recount and invalid panel rejection passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    neural()
    faith()
