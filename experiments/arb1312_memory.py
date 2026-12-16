"""Can the incumbent's recurrent state recall earlier visible military units?

Run with python3 experiments/arb1312_memory.py. Each panel has 36 openings
in seed order, rotating Pangaea, Continents and Archipelago. Ridge regression
uses only training means and scales. No future turns or outcomes enter the fit.
"""
import json
from pathlib import Path

import numpy as np


def normalized(values):
    """Each block has unit root mean squared training row norm."""
    centered = values - values[:36].mean(axis=0)
    scale = np.sqrt(np.mean((centered[:36] ** 2).sum(axis=1)))
    assert np.isfinite(scale) and scale > 0
    return centered / scale


def readout(rows):
    assert [r["seed"] for r in rows] == [*range(1392001, 1392037), *range(1412001, 1412037)]
    obs = normalized(np.array([[r["days"][-1], r["met"][-1]] for r in rows]))
    memory = normalized(np.array([r["memory"] for r in rows]))
    assert memory.ndim == 2 and all(len(r["days"]) == len(r["met"]) == 20 for r in rows)
    y = np.array([sum(r["days"][:19]) for r in rows])
    target = y - y[:36].mean()

    def error(features, check=False):
        train = features[:36]
        dual = np.linalg.solve(train @ train.T + np.eye(36), target[:36])
        pred = features[36:] @ (train.T @ dual)
        if check:
            # Independent primal solution via an augmented least-squares problem.
            n = train.shape[1]
            w = np.linalg.lstsq(np.vstack((train, np.eye(n))),
                                np.r_[target[:36], np.zeros(n)], rcond=None)[0]
            np.testing.assert_allclose(pred, features[36:] @ w, atol=1e-8)
        return float(np.abs(pred - target[36:]).mean())

    baseline = error(obs, True)
    actual = error(np.column_stack((obs, memory)), True)
    rng = np.random.default_rng(1312)
    null = []
    for _ in range(999):
        order = np.arange(72)
        for i in range(3):
            rng.shuffle(order[i:36:3])
        null.append(error(np.column_stack((obs, memory[order]))))
    tail = (1 + sum(v <= actual for v in null)) / 1000
    return dict(current_mae=baseline, plus_memory_mae=actual, null_tail=tail,
                median_null=float(np.median(null)),
                verdict="PASS" if baseline > 0 and actual <= .9 * baseline and tail < .05
                else "FALSIFIED")


if __name__ == "__main__":
    with Path(__file__).with_suffix(".jsonl").open() as f:
        print(json.dumps(readout([json.loads(line) for line in f]), indent=2))
