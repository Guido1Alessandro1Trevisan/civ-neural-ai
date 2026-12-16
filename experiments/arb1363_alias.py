"""H588. Hindsight feasibility only on the three H587 archived paths.

Each binary variable selects an entire path. Equal T0 summaries must agree
about labor. Equal summaries at both prompts must also agree on Granary.
No rule fitted here can be used to select actions on a new opening.
"""
from collections import defaultdict
import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from arb1363_stages import DATA, SEEDS, read


def solve(rows, shared):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Missing or reordered opening")
    y = np.array([r["t50"] for r in rows])
    n = len(rows)
    # Each row can always abstain. No compensation for harming another opening.
    safe = (y[:, :, 4:] <= y[:, :1, 4:]).all(axis=2)
    index = np.arange(n*3).reshape(n, 3)
    basis = np.eye(n*3)
    constraints = [LinearConstraint(basis[index].sum(axis=1), 1, 1)]
    baseline = y[:, 0].sum(axis=0)
    constraints.append(LinearConstraint(y[:, :, 1:4].reshape(-1, 3).T, baseline[1:4], np.inf))

    first, second = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        a = tuple(row["initial"]) if shared else (i,)
        first[a].append(i)
        second[a, tuple(row["later"])].append(i)
    for groups, action in ((first, 2), (second, 1)):
        for group in groups.values():
            for i in group[1:]:
                constraints.append(LinearConstraint(
                    basis[index[i, action]] - basis[index[group[0], action]], 0, 0))

    result = milp(-y[:, :, 0].flatten(), constraints=constraints, integrality=1,
                  bounds=Bounds(0, safe.flatten().astype(float)), options={"mip_rel_gap": 0})
    if not result.success or result.mip_gap != 0:
        raise RuntimeError(result.message)
    actions = result.x.reshape(n, 3).argmax(axis=1)
    totals = y[np.arange(n), actions].sum(axis=0)
    assert totals[0] == round(-result.fun) and (totals[1:4] >= baseline[1:4]).all()
    assert safe[np.arange(n), actions].all()
    assert all(len(set(actions[g] == 2)) == 1 for g in first.values())
    assert all(len(set(actions[g])) == 1 for g in second.values())
    return dict(first_groups=len(first), history_groups=len(second), max_cities=int(totals[0]),
                meets_target=bool(10*totals[0] >= 11*baseline[0]))


if __name__ == "__main__":
    rows = read(DATA)
    print(json.dumps(dict(unrestricted=solve(rows, False), shared=solve(rows, True)), indent=2))
