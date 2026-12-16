"""Independent counts and boundary checks for arb1351. Run after both screens."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import binomtest

import arb1351_alarm as alarm
import arb1351_race as race

ROOT = Path("runs/arb1351")


def lines(path):
    return list(map(json.loads, path.read_text().splitlines()))


def paired(delta):
    rng = np.random.default_rng(1351)
    n = len(delta)
    gained, lost = delta.count(1), delta.count(-1)
    # Resampling matched openings is multinomial over the three possible signs.
    draws = rng.multinomial(n, [gained/n, lost/n, 1-(gained+lost)/n], 50000)
    bounds = np.quantile((draws[:, 0]-draws[:, 1])*100/n, [.025, .975])
    return dict(gains=gained, losses=lost, interval_pp=bounds.tolist(),
                mcnemar_p=binomtest(gained, gained+lost).pvalue if gained+lost else 1.)


def alarm_counts():
    assert alarm.select([[79, 4, "defensive_pact"]], None) == 1
    assert alarm.select([[79, 4, "declared"]], 79) == alarm.select([], None) == 0
    for bad in (80, 81):
        try:
            alarm.select([[bad, 1, "declared"]], None)
        except ValueError:
            continue
        raise AssertionError("Future declaration accepted")
    alt = {}
    for path in Path("runs").glob("arb1097_bm2*/eval_*_tight_awr_perm*/eval_games.jsonl"):
        for g in lines(path):
            seed = g["seed"]
            assert g["official_ended"] and g["cp_leak"] == 0
            alt.setdefault(seed, {})[path.parent.name.endswith("_220")] = g
    changes, keep = [], []
    chosen = set()
    for key, pair in alt.items():
        a, b = pair[False], pair[True]
        active = min([t for t, i, j, _ in b["war_trace"]["dows"] if j == 0 and i in range(1, 6)]+[80]) < 80
        active &= not b["cap_lost"] or b["cap_loss_turn"] >= 80
        if active:
            chosen.add(key)
        chosen_row = b if active else a
        changes.append(int(chosen_row["official_win"])-int(a["official_win"]))
        keep.append(int(a["cap_lost"])-int(chosen_row["cap_lost"]))
    rows = lines(alarm.DATA)
    assert {r["seed"] for r in rows if alarm.select(r["wars"], r["lost"])} == chosen
    report = alarm.evaluate(rows)["trigger"]
    stats = paired(changes)
    assert len(changes) == report["n"]
    assert all(stats[k] == report[k] for k in ("gains", "losses"))
    assert (keep.count(1), keep.count(-1)) == (report["saved"], report["dropped"])
    return stats


def check_bins():
    import torch
    for turn in range(151, 331):
        for outcome in (1, 2, 3):
            labels = race.target(turn if outcome == 2 else None, turn, 1, int(outcome == 1))
            i = (turn-151)//30
            assert labels == [0]*i+[outcome]+[-100]*(5-i)
        assert race.target(None, turn, 0, 0).count(0) == (turn-150)//30
    # Backward recursion is independent of the cumulative product implementation.
    p = np.random.default_rng(1351).dirichlet(np.ones(4), size=(100, 6))
    answer = 0
    for j in reversed(range(6)):
        answer = p[:, j, 1] + p[:, j, 0]*answer
    np.testing.assert_allclose(race.cumulative(torch.tensor(p)), answer, rtol=1e-12)


def race_counts():
    rows = lines(race.DATA)
    scores = lines(ROOT/"scores.jsonl")
    by_seed = {s: arms for w, s, _, arms in rows if w in race.TEST}
    assert len(by_seed) == len(scores) == len({r["seed"] for r in scores})
    combined = {}
    for model in ("race", "binary", "shuffled"):
        effect, ranks, split = [], [], Counter()
        for row in scores:
            arms, v = by_seed[row["seed"]], row["scores"][model]
            if any(a[0] is None for a in arms):
                assert v is None
                effect.append(0)
                continue
            pick = v.index(max(v))
            win = arms[pick][-1]-arms[0][-1]
            effect.append(win)
            if win:
                both = all(arms[i][1] is None for i in (0, pick))
                split[f"{row['level']}_{'both_kept' if both else 'capture'}_{win}"] += 1
            credits = []
            for i, arm in enumerate(arms):
                if arm[1] is None and arms[0][1] is None and arm[-1] != arms[0][-1]:
                    winner, loser = (i, 0) if arm[-1] else (0, i)
                    credits.append(Fraction(1, 2) if v[winner] == v[loser] else int(v[winner] > v[loser]))
            if credits:
                ranks.append(sum(credits, Fraction()) / len(credits))
        combined[model] = dict(**paired(effect), accuracy=float(sum(ranks)/len(ranks)),
                               informative=len(ranks), split=dict(split))
    ref = json.loads((ROOT/"result.json").read_text())
    for key, check in combined.items():
        for name in ("gains", "losses", "informative", "accuracy"):
            assert abs(check[name] - ref[key]["all"][name]) < 1e-12
    # Change all held-out labels, including later event times. Keep eligibility fixed.
    for w, _, _, arms in rows:
        if w in race.TEST:
            for a in arms:
                a[1:] = [None, 310, 1, 1-a[-1]]
    with TemporaryDirectory() as d:
        out = Path(d)/"changed.jsonl"
        race.evaluate(rows, out)
        assert [r["scores"] for r in lines(out)] == [r["scores"] for r in scores]
    return combined


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check_bins()
    print(json.dumps(dict(alarm=alarm_counts(), race=race_counts()), indent=2))
