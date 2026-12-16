"""Menu and denominator mutations for the archived v18 reachability test."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest


def test_distinguish_host_abstention_and_great_work(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments"))
    from arb1332_options import targets

    sub = np.array([13, 14])
    mask = np.array([[True, True, False, True], [True, True, False, True]])
    verb = np.array([[55, 55, 55, 52], [59, 59, 59, 57]])
    f = np.zeros((2, 4, 16), np.float16)
    f[0, :, 0] = 2.5
    f[0, :, 6] = f[0, :, 10] = 1
    f[0, :, 8:10] = 1/32
    f[0, 1, 8] = 2/32
    f[1, :, 0] = 8.2
    f[1, :, 9] = 1
    f[1, 1, 0] = 8
    f[1, 1, 8:10] = [1, 0]
    vote, tour = targets(sub, mask, verb, f)
    assert np.argwhere(vote).tolist() == [[0, 0]]
    assert np.argwhere(tour).tolist() == [[1, 0]]


def test_one_vote_per_seed_and_missing_replica(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments"))
    from arb1332_options import DATA, score

    rows = list(map(json.loads, DATA.read_text().splitlines()))
    assert score(rows)["all"]["either"]["missed"] == 0
    for row in rows:
        if row["seed"] == rows[0]["seed"]:
            row["vote"] = [[180, 0], [194, 0]]
            row["tour"] = [[170, 0]]
    assert score(rows)["all"]["either"]["share"] == pytest.approx(1/36)
    with pytest.raises(AssertionError):
        score(rows[:-1])
