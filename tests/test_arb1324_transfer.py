"""Independent checks of the within-opening terminal outcome screen."""
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import arb1324_transfer as transfer


def test_shuffle_tail_includes_ties_and_gives_each_opening_one_vote():
    s = np.array([[1, 1, 2, 0], [4, 3, 1, 1], [1, 2, 3, 4], [1, 1, 1, 1]])
    y = np.array([[0, 1, 1, 0], [0, 1, 0, 0], [1, 1, 1, 1], [1, 1, 0, 1]])

    def credit(score, win):
        pairs = [(a, b) for a in range(4) for b in range(4) if win[a] and not win[b]]
        return sum(1 if score[a] > score[b] else .5 if score[a] == score[b] else 0
                   for a, b in pairs) / len(pairs)

    ids = [0, 1, 3]
    observed = sum(credit(s[i], y[i]) for i in ids) / len(ids)
    draws = [sum(credit(s[i], w) for i, w in zip(ids, sample)) / len(ids)
             for sample in product(*(set(permutations(y[i])) for i in ids))]
    result = transfer.concordance(s, y)
    assert result["mixed"] == 3
    assert result["accuracy"] == pytest.approx(observed)
    assert result["p"] == pytest.approx(np.mean(np.array(draws) >= observed - 1e-10))
    assert transfer.concordance(s[2:3], y[2:3])["accuracy"] is None
    assert transfer.concordance(s[3:], y[3:])["p"] == 1
    assert transfer.report(s, s, y)["tied"] == len(y)


def test_fit_excludes_test_outcomes_and_matches_augmented_least_squares():
    rng = np.random.default_rng(1324)
    x = rng.normal(size=(12, 4, 8))
    x -= x.mean(axis=1, keepdims=True)
    y = rng.integers(2, size=(12, 4))
    train = np.arange(12) < 8
    scores = transfer.predict(x, y, train)
    y[~train] = 1 - y[~train]
    np.testing.assert_array_equal(scores, transfer.predict(x, y, train))
    z = x / x[train].std(axis=(0, 1))
    matrix = np.vstack((z[train].reshape(-1, 8), np.sqrt(40) * np.eye(8)))
    labels = np.r_[y[train].ravel(), np.zeros(8)]
    np.testing.assert_allclose(scores, z @ np.linalg.lstsq(matrix, labels, rcond=None)[0])


def test_streamed_input_subset_preserves_row_order(tmp_path):
    a = np.arange(2500000, dtype=np.int32).reshape(5000, 500)
    idx = np.array([0, 2096, 2097, 2098, 4999])
    np.savez_compressed(tmp_path / "test.npz", a=a)
    with np.load(tmp_path / "test.npz") as z:
        np.testing.assert_array_equal(transfer.subset(z, "a", idx), a[idx])


def test_same_seed_joint_permutation_keeps_opposite_ranks_paired():
    scores = np.array([[4, 3, 2, 1], [1, 2, 3, 4]])
    wins = np.array([[1, 0, 0, 0], [1, 0, 0, 0]])
    same = transfer.concordance(scores, wins, [7, 7])
    assert same == dict(mixed=1, accuracy=.5, p=1.)
    assert transfer.concordance(scores, wins, [7, 8])["mixed"] == 2
