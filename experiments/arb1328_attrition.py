"""Score two frozen warning rules on one balanced 36-game Dev-Deity panel.

The scores only use the player's own army counts. Declarations and final
capital status are retrospective labels. No orders or rewards are changed.
"""
from collections import Counter
from itertools import product


def observe(grid):
    units = [grid[str(t)]["0"][4] for t in (10, 20, 30)]
    if any(type(n) is not int or n < 0 for n in units):
        raise ValueError("Invalid own unit count")
    empty = [t for t, n in zip((10, 20), units) if n == 0]
    return -units[2], len(empty) - units[2], min(empty, default=None)


def compare(rows):
    if len(rows) != 36 or len({r["seed"] for r in rows}) != 36 or Counter(
        r["map"] for r in rows
    ) != {"Archipelago": 12, "Continents": 12, "Pangaea": 12}:
        raise ValueError("Expected 36 unique openings, 12 per map")
    scores = {True: [], False: []}
    timely = alerts = false_alerts = 0
    for row in rows:
        trace = row["war_trace"]
        base, history, alert = observe(trace["grid"])
        lost = row["cap_lost"]
        if type(lost) is not bool:
            raise ValueError("Missing capital outcome")
        scores[lost].append((row["map"], base, history))
        if alert is not None:
            alerts += 1
            false_alerts += int(not lost)
            war = min((t for t, _, b, k in trace["dows"] if b == 0 and k == "declared"),
                      default=None)
            timely += int(lost and war is not None and war >= alert + 10)
    pairs = [(a, b) for a, b in product(scores[True], scores[False]) if a[0] == b[0]]
    n = len(pairs)
    # Double the concordance counts to keep ties and threshold comparisons exact.
    control, treatment = [
        sum(2 * (a[k] > b[k]) + (a[k] == b[k]) for a, b in pairs) for k in (1, 2)
    ]
    passed = n and 10 * treatment >= 14 * n and 10 * (treatment - control) >= n and timely >= 4
    return dict(pairs=n, auc=[v / (2 * n) if n else None for v in (control, treatment)],
                alerts=alerts, false_alerts=false_alerts, timely=timely,
                verdict="PASS" if passed else "FALSIFIED")


def historical_pairs(root):
    """Reuse the provenance checks and arm ordering from the paired credit study."""
    import json
    from collections import defaultdict
    from arb1310_paired_credit import TEST, extract

    # Reconcile each comparison against the original verified panel.
    checked = {(wave, seed, rank): (diff, terrain, win)
               for wave, seed, diff, terrain, rank, win, *_ in extract(root) if wave in TEST}
    for wave in TEST:
        openings = defaultdict(dict)
        for path in sorted(root.glob(f"arb{wave}*/*/eval_receipt.json")):
            with path.with_name("eval_games.jsonl").open() as stream:
                for line in stream:
                    row = json.loads(line)
                    base, treatment, _ = observe(row["war_trace"]["grid"])
                    openings[row["seed"]][path.parent.name] = (
                        -base, -treatment, int(row["official_win"]), int(not row["cap_lost"]),
                        row["difficulty"], row["map"],
                    )
        for seed, arms in sorted(openings.items()):
            name, = [k for k in arms if k.endswith(("_tight_awr_perm", "_champ")) or "_control" in k]
            control = arms.pop(name)
            diff, terrain = control[4:]
            options = [control] + [arms[k] for k in sorted(arms)]
            for rank, other in enumerate(options[1:]):
                assert checked.pop((wave, seed, rank)) == (diff, terrain, other[2] - control[2])
            yield diff, options
    assert not checked


def rank_options(groups):
    """Give each mixed opening one vote, including half credit on tied scores."""
    from statistics import mean

    votes = []
    changes = Counter()
    for options in groups:
        control = options[0]
        selected = max(options, key=lambda x: x[1])
        changes[selected[2] - control[2]] += 1
        mixed = [x for x in options[1:] if x[2] != control[2]]
        if mixed:
            votes.append([mean(.5 if x[k] == control[k] else
                               int((x[k] > control[k]) == (x[2] > control[2])) for x in mixed)
                          for k in (0, 1)])
    return dict(openings=sum(changes.values()), mixed=len(votes),
                correct=[mean(column) for column in zip(*votes)] if votes else [None, None],
                gains=changes[1], losses=changes[-1])


def archive(root):
    groups = list(historical_pairs(root))
    results = {d: rank_options([opts for diff, opts in groups if diff == d])
               for d in ("emperor", "immortal")}
    pooled = rank_options([opts for diff, opts in groups if diff != "deity"])
    deity = [opts for diff, opts in groups if diff == "deity"]
    passed = (pooled["mixed"] >= 100 and pooled["correct"][1] > .62
              and pooled["correct"][1] - pooled["correct"][0] >= .05
              and all(r["mixed"] and r["correct"][1] > .5 and r["gains"] >= r["losses"]
                      for r in results.values()))
    return dict(**results, pooled=pooled, passed=passed, deity_openings=len(deity),
                retained_control=sum(opts[0][3] for opts in deity),
                retained_selected=sum(max(opts, key=lambda x: x[1])[3] for opts in deity))


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys

    if len(sys.argv) == 2:
        print(json.dumps(compare(list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))), indent=2))
    else:
        print(json.dumps(archive(Path("runs")), indent=2))
