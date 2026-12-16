"""Independent calendar and currency checks for H576–577, after both screens."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean


def check():
    d = Path("runs/arb1359")
    windows = json.loads((d / "window.json").read_text())
    count = 0
    for wave, tests in windows["panels"].items():
        file, = Path("runs", f"arb{wave}").glob("screen_*/eval_games.jsonl")
        rows = list(map(json.loads, file.read_text().splitlines()))
        durations = []
        for row in rows:
            if not row["cap_lost"] or row["cap_loss_turn"] > 100:
                continue
            events = row["war_trace"]
            turns = sorted((t, attacker) for t, attacker, target, _ in events["dows"] if not target)
            if not turns:
                durations.append(0)
                continue
            t, other = turns[0]
            end = row["cap_loss_turn"]
            for peace, a, b in events["peaces"]:
                if (a, b) in [(0, other), (other, 0)] and t <= peace < end:
                    end = peace
            durations.append(end - t)
        for delay, name in enumerate(("immediate", "delayed")):
            assert tests[name] == dict(early_losses=len(durations), control=0,
                                       treatment=sum(s > 11+delay for s in durations),
                                       one_or_more=sum(s > 5+delay for s in durations))
        count += len(rows)

    by_seed = defaultdict(list)
    funds = json.loads((d / "funds.json").read_text())
    for row in map(json.loads, (d / "observations.jsonl").read_text().splitlines()):
        pairs = [(round(math.expm1(8*a)), round(100*b)) for a, b in row["samples"]]
        cash = sum(a >= 40 for a, b in pairs) == 3
        income = sum(b >= 10 for a, b in pairs) == 3
        by_seed[row["seed"]].append((cash, income, cash and income))
    assert len(by_seed) == 36
    for j, k in enumerate(("cash", "income", "both")):
        n = [sum(x[j] for x in rows) for rows in by_seed.values()]
        ratios = [v/len(rows) for v, rows in zip(n, by_seed.values(), strict=True)]
        assert sum(n) == funds["counts"][k]
        assert math.isclose(mean(ratios), funds["coverage"][k])
    print(count, "calendars and", sum(map(len, by_seed.values())), "episode currency checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    check()
