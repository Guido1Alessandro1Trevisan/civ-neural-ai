import numpy as np
import pytest
import torch

from scripts.fc_trajectory_preference import pair_scores, shuffle_wins, verify_groups


def test_padding_ties_and_unanimity():
    r = torch.tensor([[[1., 9.], [1., 0.], [2., 0.], [0., 0.]], [[0., 0.]] * 4], requires_grad=True)
    mask = torch.ones_like(r, dtype=torch.bool)
    mask[0, 0, 1] = False
    y = torch.tensor([[True, False, False, False], [True] * 4])
    scores, mixed = pair_scores(r, mask, y, ranking=True)
    assert scores.tolist() == [0.5, 0.] and mixed.tolist() == [True, False]
    loss, _ = pair_scores(r, mask, y)
    assert loss[0].item() == pytest.approx(np.logaddexp(0, [0, 1, -1]).mean())
    loss.sum().backward()
    assert r.grad[0, 0, 0] < 0 and (r.grad[0, 1:, 0] > 0).all()
    assert not r.grad[1].any() and r.grad[0, 0, 1] == 0
    with pytest.raises(ValueError):
        pair_scores(r * torch.nan, mask, y)


def test_matched_shuffle():
    wins = np.arange(12).reshape(3, 4) % 3 == 1
    null = shuffle_wins(wins, 10)
    np.testing.assert_array_equal(null.sum(1), wins.sum(1))
    assert not np.array_equal(null, wins)
    source = np.repeat(np.arange(3), 4)
    verify_groups(source, np.arange(12), wins.ravel())
    for bad in (np.roll(source, 1), np.zeros_like(source)):
        with pytest.raises(ValueError):
            verify_groups(bad, np.arange(12), wins.ravel())
    with pytest.raises(ValueError):
        verify_groups(source, np.zeros(12), wins.ravel())
