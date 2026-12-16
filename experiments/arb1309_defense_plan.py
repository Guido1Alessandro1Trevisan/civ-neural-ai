"""Reproduce H472 from native menu snapshots with NumPy.

Each row describes one development opening. The first declined Walls order
supplies a target only when the menu exists. No outcome is used for fitting.
"""
import json
from pathlib import Path

import numpy as np


def design(features):
    """Expand the candidate features and verb, centering within the legal menu."""
    x = np.asarray(features, dtype=np.float64)
    assert x.ndim == 2 and x.shape[1] == 17 and np.isfinite(x).all()
    verb = x[:, -1].astype(int)
    assert np.all(verb == x[:, -1]) and np.all((0 <= verb) & (verb < 256))
    continuous = x[:, :16]
    i, j = np.triu_indices(16)
    x = np.column_stack((continuous, continuous[:, i] * continuous[:, j],
                         np.eye(256)[verb]))
    return x - x.mean(axis=0)


def evaluate(rows):
    """Fit a separate ridge scorer for each held-out map, including 999 nulls."""
    assert len({x["seed"] for x in rows}) == len(rows) == 36
    assert sorted(x["map"] for x in rows) == sorted(
        ["Pangaea", "Continents", "Archipelago"] * 12
    )
    rng = np.random.default_rng(1309)
    menus = []
    for row in sorted(rows, key=lambda x: x["seed"]):
        if "decline" not in row:
            assert "native" not in row
            continue
        native = row["native"]
        assert native["err"] < 5e-5 and len(native["frozen"]) == 10
        x = design(native["features"])
        n = len(x)
        target = row["decline"]["target"]
        assert 0 <= target < n and row["decline"]["chosen"] != target
        # Uniformly permuting one positive over the legal candidates.
        indices = np.r_[target, rng.integers(n, size=999)]
        labels = (np.arange(n)[:, None] == indices).astype(float) - 1 / n
        menus.append((row["map"], x, labels, target, native))
    total = np.zeros(1000, dtype=int)
    counts = {}
    for held in ("Archipelago", "Continents", "Pangaea"):
        train = [(x, y) for name, x, y, _, _ in menus if name != held]
        test = [(x, j) for name, x, _, j, _ in menus if name == held]
        if not train or not test:
            raise ValueError(f"Missing training or test menus for {held}")
        features, labels = map(np.vstack, zip(*train))
        # Remove only columns that are identically zero in the training fold.
        active = np.any(features != 0, axis=0)
        features = features[:, active]
        coef = np.linalg.solve(features.T @ features + .1 * np.eye(active.sum()),
                               features.T @ labels)
        correct = np.zeros_like(total)
        for x, j in test:
            scores = x[:, active] @ coef
            correct += scores[j] > np.delete(scores, j, axis=0).max(axis=0) + 1e-10
        counts[held] = [int(correct[0]), len(test)]
        total += correct
    n = len(menus)
    hits = int(total[0])
    null = float(total[1:].mean())
    passed = (n >= 12 and 5 * hits >= 4 * n and (hits - null) >= .25 * n
              and all(k >= 3 and 3 * h >= 2 * k for h, k in counts.values()))
    return dict(n=n, hits=hits, by_map=counts, null_mean=null,
                shuffled_ge=int((total[1:] >= hits).sum()),
                max_error=max(m["err"] for *_, m in menus),
                frozen_any=sum(any(m["frozen"]) for *_, m in menus),
                aliases=sum(m["alias"] > 0 for *_, m in menus), passed=passed)


if __name__ == "__main__":
    data = Path(__file__).with_suffix(".jsonl")
    print(json.dumps(evaluate([json.loads(line) for line in data.read_text().splitlines()]), indent=2))
