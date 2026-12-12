"""Unit tests for GPU-VM-side NPZ shard merger & within-opening CRN score permuter."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_gpu_shard_merge as gsm


def test_permute_crn_scores_within_openings_is_exact_derangement(tmp_path: Path):
    # 2 openings x 4 episodes each = 8 episodes, 3 rows per episode = 24 rows
    ep_id = np.repeat(np.arange(8, dtype=np.int64), 3)
    game_seed = np.repeat(np.array([101, 101, 101, 101, 202, 202, 202, 202], dtype=np.int64), 3)
    ep_win = np.repeat(np.array([1, 0, 0, 0, 1, 1, 0, 0], dtype=np.int64), 3)
    crn_adv = np.repeat(np.array([1.5, -0.5, -0.5, -0.5, 1.0, 1.0, -1.0, -1.0], dtype=np.float32), 3)
    reward = np.zeros(24, dtype=np.float32)
    for e in range(8):
        reward[e * 3 + 2] = float(e + 1) * 0.5
    obs = np.arange(24 * 4, dtype=np.float32).reshape(24, 4)

    src = tmp_path / "real.npz"
    dst = tmp_path / "perm.npz"
    np.savez_compressed(
        str(src),
        episode_id=ep_id,
        game_seed=game_seed,
        ep_win=ep_win,
        crn_grpo_adv=crn_adv,
        reward=reward,
        obs=obs,
    )
    meta = gsm.permute_crn_scores_within_openings(src, dst, seed=42)
    assert meta["n_episodes"] == 8
    assert meta["n_groups"] == 2
    assert meta["n_multi_ep_groups"] == 2

    with np.load(str(dst)) as z:
        # Observations, episode IDs, and seeds stay byte-identical
        assert np.array_equal(z["obs"], obs)
        assert np.array_equal(z["episode_id"], ep_id)
        assert np.array_equal(z["game_seed"], game_seed)
        # Terminal rewards were deranged strictly within each opening group
        orig_g1 = sorted(reward[2:12:3].tolist())
        perm_g1 = sorted(z["reward"][2:12:3].tolist())
        assert orig_g1 == perm_g1
        assert all(reward[i] != z["reward"][i] for i in range(2, 12, 3))
        orig_g2 = sorted(reward[14:24:3].tolist())
        perm_g2 = sorted(z["reward"][14:24:3].tolist())
        assert orig_g2 == perm_g2
        assert all(reward[i] != z["reward"][i] for i in range(14, 24, 3))
        # Non-terminal rewards remain unchanged
        for i in range(24):
            if i % 3 != 2:
                assert z["reward"][i] == 0.0
