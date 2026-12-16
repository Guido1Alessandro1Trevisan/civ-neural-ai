"""Independent checks of the H587 decisions and H588 city bounds."""
from collections import defaultdict
import json

import numpy as np

from arb1363_stages import DATA, choices, read


def witness(rows, shared):
    # The Worker continuation has a unique history on every opening.
    # Relax the aggregate resource constraints, maximize cities separately
    # by T0 group, and prove tightness by checking the resulting witness.
    assert len({tuple(r["initial"] + r["later"]) for r in rows}) == len(rows)
    groups = defaultdict(list)
    for r in rows:
        base = r["t50"][0]
        legal = [a if a[4] <= base[4] and a[5] <= base[5] else None for a in r["t50"]]
        groups[tuple(r["initial"]) if shared else r["seed"]].append(legal)

    def add(vectors):
        return list(map(sum, zip(*vectors, strict=True)))

    winners = []
    for group in groups.values():
        worker = add([max(a for a in row[:2] if a is not None) for row in group])
        labor = [row[2] for row in group]
        winners.append(worker if None in labor else max(worker, add(labor)))
    total = add(winners)
    control = add([r["t50"][0] for r in rows])
    assert all(total[i] >= control[i] for i in (1, 2, 3))
    return total


def predict(x, train, test, target):
    # Explicit intercept and augmented regression, independent of ridge().
    a, b = x[train], x[test]
    use = np.ptp(a, axis=0) > 1e-8
    center, scale = a[:, use].mean(0), a[:, use].std(0)
    features = (a[:, use]-center)/scale
    penalty = np.eye(features.shape[1])*np.sqrt(len(a))
    design = np.vstack([features, penalty])
    rhs = np.pad(target-target.mean(), (0, len(penalty)))
    coef = np.linalg.lstsq(design, rhs, rcond=None)[0]
    return target.mean() + ((b[:, use]-center)/scale) @ coef


def check(rows):
    x, z, civ, maps, y = (np.array([r[k] for r in rows])
                          for k in ("initial", "later", "civ", "map", "t50"))
    values = y @ [3, 1, 1, 1, -20, -3]
    direct, stages = choices(x, z, civ, maps, values, draws=0)
    granary = values[:, 1] - values[:, 0]
    labor = values[:, 2] - values[:, 0]
    for group in set(civ):
        test = civ == group
        train = ~test
        later = predict(z, train, test, granary[train]) > 0
        estimate = np.zeros(len(civ))
        for inner in set(civ[train]):
            fit = train & (civ != inner)
            val = civ == inner
            estimate[val] = predict(z, fit, val, granary[fit])
        advantage = labor - granary*(estimate > 0)
        early = predict(x, train, test, advantage[train]) > 0
        assert np.array_equal(np.where(early, 2, later), stages[test, 0])
        direct_scores = [np.zeros(test.sum()), predict(x, train, test, granary[train]),
                         predict(x, train, test, labor[train])]
        assert np.array_equal(np.argmax(direct_scores, axis=0), direct[test])

    # A group's outcomes must not alter its own held-out choices.
    for group in set(civ):
        altered = values.copy()
        altered[civ == group] *= -100
        a, b = choices(x, z, civ, maps, altered, draws=0)
        assert np.array_equal(a[civ == group], direct[civ == group])
        assert np.array_equal(b[civ == group], stages[civ == group])

    return dict(shared=witness(rows, True), unrestricted=witness(rows, False),
                direct=direct.tolist(), staged=stages[:, 0].tolist())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    print(json.dumps(check(read(DATA))))
