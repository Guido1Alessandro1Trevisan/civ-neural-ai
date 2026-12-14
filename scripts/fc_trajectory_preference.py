"""Offline matched trajectory preference diagnostic. Each opening gets one vote."""
import numpy as np
import torch
import torch.nn.functional as F


def verify_groups(source, episodes, winner):
    """Four different complete episodes per source opening, sorted together."""
    if len(source) % 4 or len(source) != len(episodes) or len(winner) != len(source):
        raise ValueError("incomplete groups")
    grouped = np.asarray(source).reshape(-1, 4)
    if (len(np.unique(episodes)) != len(source) or len(np.unique(source)) != len(grouped)
            or not (grouped == grouped[:, :1]).all() or not np.isin(winner, [0, 1]).all()):
        raise ValueError("duplicate, misaligned or invalid group")


def shuffle_wins(wins, seed):
    """One permutation per opening. Fixed points are allowed."""
    return np.random.default_rng(seed).permuted(wins, axis=1)


def pair_scores(log_ratio, live, wins, *, ranking=False):
    """Log policy ratios on a fixed number of slots per trajectory.

    Missing opportunities contribute zero. Unanimous openings contribute no
    preference gradient. Their actions still enter the separate KL constraint.
    """
    if log_ratio.ndim != 3 or wins.shape != log_ratio.shape[:2] or live.shape != log_ratio.shape:
        raise ValueError("expected [opening, replica, slot] and per-replica labels")
    if not torch.isfinite(log_ratio).all() or wins.dtype != torch.bool or live.dtype != torch.bool:
        raise ValueError("invalid ratio or mask")
    score = log_ratio.masked_fill(~live, 0).sum(-1)
    margin = score.unsqueeze(2) - score.unsqueeze(1)
    pairs = wins.unsqueeze(2) & ~wins.unsqueeze(1)
    count = pairs.sum((1, 2))
    values = ((margin > 0).float() + 0.5 * (margin == 0)) if ranking else F.softplus(-margin)
    return (values * pairs).sum((1, 2)) / count.clamp_min(1), count > 0
