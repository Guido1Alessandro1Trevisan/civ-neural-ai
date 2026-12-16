"""H587. Offline backward induction on three archived Deity opening paths.

Actions 0 and 1 start with a Worker. Only those paths reach the Granary
decision. Action 2 commits to the full labor plan at the first production
prompt. All T50 quantities are labels. No terminal evaluation or deployment.
Use PYTHONPATH=scripts:src and --extract to recheck native histories.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import arb1338_pairs as growth
import arb1340_pairs as labor
from arb1329_recovery import MAPS, SEEDS, read
from arb1331_pairs import state

DATA = Path(__file__).with_suffix(".jsonl")
METRICS = ("cities", "science", "improved_plots", "military_units", "capital_lost", "unhappy")
WEIGHTS = np.array([3, 1, 1, 1, -20, -3])


def extract():
    games = read(Path("runs/arb1292/screen_arb1292_control_deity/eval_games.jsonl"))
    for g, gr, lab in zip(sorted(games, key=lambda x: x["seed"]),
                          read(growth.DATA), read(labor.DATA), strict=True):
        # Both original extractors check the same control, shared prefixes,
        # menus, overrides, seat, opponents, horizon and ownership audit.
        assert growth.extract(g) == gr and labor.extract(g) == lab
        seed = g["seed"]
        base = Path(f"/dev/shm/arb1333/base_{seed}")
        menus = read(base / "choices.jsonl")
        first = next(x for x in menus if x["sub_id"] == 1)
        second = next(x for x in menus if growth.offered(x))
        assert first["turn"] == 0 < second["turn"] == gr["turn"] <= 20
        assert growth.picked(first) == "UNIT_WORKER"
        assert all(lab["t50"][0][k] == v for k, v in gr["50"][0].items())
        granary = state(Path(f"/dev/shm/arb1338/growth_{seed}"))
        assert all(granary[k] == v for k, v in gr["50"][1].items())
        # Local empire fields through technology count. No score rank,
        # civilization ID, map, branch result or future menu in the input.
        yield dict(seed=seed, civ=g["major_civs"]["0"], map=g["map"],
                   initial=first["state_summary"][:17], later=second["state_summary"][:17],
                   t50=[[a[k] for k in METRICS]
                        for a in (lab["t50"][0], granary, lab["t50"][1])])


def ridge(x, train, test):
    """Linear map from training contrasts to test predictions, lambda = n."""
    a, b = x[train], x[test]
    scale = a.std(axis=0)
    keep = np.ptp(a, axis=0) > 1e-8
    center = a.mean(axis=0)[keep]
    z = (a[:, keep] - center) / scale[keep]
    q = (b[:, keep] - center) / scale[keep]
    return q @ np.linalg.solve(z.T @ z + len(a)*np.eye(z.shape[1]), z.T) + 1/len(a)


def folds(groups):
    for group in np.unique(groups):
        yield np.flatnonzero(groups != group), np.flatnonzero(groups == group)


def choices(initial, later, groups, maps, value, draws=999):
    """First column unshuffled. Null columns shuffle paired training labels.

    Every outer training row gets an inner held-out estimate of whether
    to take the Granary. The first decision never sees its own later state.
    """
    rng = np.random.default_rng(1363)
    out = np.zeros((len(value), draws+1), dtype=int)
    direct = np.zeros(len(value), dtype=int)
    delta = value[:, 1:] - value[:, :1]

    def shuffle(indices):
        # Randomize within the training split only, never across the boundary.
        order = np.tile(np.arange(len(indices))[:, None], (1, draws+1))
        for name in MAPS:
            s = np.flatnonzero(maps[indices] == name)
            order[s, 1:] = s[rng.random((len(s), draws)).argsort(axis=0)]
        return order

    for tr, te in folds(groups):
        early = ridge(initial, tr, te)
        direct[te] = np.argmax(np.column_stack((np.zeros(len(te)), early @ delta[tr])), axis=1)
        # Subtract the value of the actual cross-fitted Worker continuation
        # when estimating how much a first-turn labor commitment would add.
        worker = np.zeros((len(tr), draws+1), dtype=bool)
        for fit, val in folds(groups[tr]):
            train = tr[fit]
            worker[val] = ridge(later, train, tr[val]) @ delta[train, 0][shuffle(train)] > 0
        contrast = delta[tr, 1:2] - worker * delta[tr, :1]
        order = shuffle(tr)
        labor_choice = early @ np.take_along_axis(contrast, order, axis=0) > 0
        take_granary = ridge(later, tr, te) @ delta[tr, 0][order] > 0
        out[te] = np.where(labor_choice, 2, take_granary)
    return direct, out


def evaluate(rows):
    if [r["seed"] for r in rows] != list(SEEDS) or [r["map"] for r in rows] != list(MAPS)*12:
        raise ValueError("Require all matched Deity openings in order")
    x, z, civ, maps, labels = (np.array([r[k] for r in rows])
                                for k in ("initial", "later", "civ", "map", "t50"))
    if (labels.shape != (36, 3, 6) or labels.dtype.kind not in 'iu' or labels.min() < 0
            or labels[:, :, -2:].max() > 1 or x.shape != z.shape or x.shape != (36, 17)
            or not np.isfinite([x, z]).all() or len(np.unique(civ)) < 3):
        raise ValueError("Incomplete snapshots, invalid features or too few groups")
    value = labels @ WEIGHTS
    direct, decisions = choices(x, z, civ, maps, value)
    idx = np.arange(len(rows))
    control = labels[:, 0].sum(axis=0)

    def score(actions):
        y = labels[idx, actions]
        totals = y.sum(axis=0)
        return dict(zip(METRICS, totals.tolist()), utility=int(totals @ WEIGHTS),
                    counts=np.bincount(actions, minlength=3).tolist(),
                    saved=int((y[:, 4] < labels[:, 0, 4]).sum()),
                    dropped=int((y[:, 4] > labels[:, 0, 4]).sum()),
                    clears=bool(10*totals[0] >= 11*control[0] and
                                (totals[1:4] >= control[1:4]).all() and
                                (totals[4:] <= control[4:]).all()))

    result = {name: score(np.full(len(idx), i)) for i, name in enumerate(("control", "granary", "labor"))}
    result["hindsight"] = score(value.argmax(axis=1))
    result["direct"] = score(direct)
    stage = result["stages"] = score(decisions[:, 0])
    null = value[idx[:, None], decisions[:, 1:]].sum(axis=0)
    result.update(civilizations=len(np.unique(civ)), shuffled=len(null),
                  null_p95=float(np.percentile(null, 95)),
                  null_ge=int((null >= stage["utility"]).sum()),
                  staged_actions=decisions[:, 0].tolist(), direct_actions=direct.tolist())
    result["passed"] = stage["clears"] and stage["utility"] > max(result["direct"]["utility"], result["null_p95"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        if not __debug__:
            raise RuntimeError("Extraction requires assertions")
        records = list(extract())
        evaluate(records)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps(evaluate(read(DATA)), indent=2))
