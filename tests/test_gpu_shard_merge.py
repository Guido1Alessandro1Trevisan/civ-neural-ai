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


def test_official_outcome_rewrite_zeroes_all_loss_group_advantages(tmp_path: Path):
    import torch
    import fc_real_bnw_rl as trainer
    import fc_highbatch_eval as hbe

    # 2 openings x 4 episodes x 3 rows = 24 rows; opening 101 is all-loss, opening 202 is 1/4 win
    ep_id = np.repeat(np.arange(8, dtype=np.int64), 3)
    seed = np.repeat(np.array([101, 101, 101, 101, 202, 202, 202, 202], dtype=np.int32), 3)
    diff = np.ones(24, dtype=np.uint8)
    cf_score = np.repeat(np.array([0.8, 0.2, 0.5, 0.1, 2.0, 0.4, 0.3, 0.2], dtype=np.float32), 3)
    official_outcome = np.repeat(np.array([0, 0, 0, 0, 1, 0, 0, 0], dtype=np.int8), 3)
    done = np.tile(np.array([False, False, True], dtype=np.bool_), 8)

    src = tmp_path / "raw.npz"
    dst = tmp_path / "win.npz"
    np.savez_compressed(
        str(src),
        episode_id=ep_id,
        seed=seed,
        diff_id=diff,
        cf_score=cf_score,
        official_outcome=official_outcome,
        done=done,
    )
    meta = gsm.rewrite_cf_score_from_official_outcome(src, dst)
    assert meta["n_episodes"] == 8
    assert meta["n_wins"] == 1
    assert meta["n_mixed_openings"] == 1

    with np.load(str(dst), allow_pickle=False) as z:
        win_cf = z["cf_score"]
        assert np.array_equal(win_cf, (official_outcome > 0).astype(np.float32))
        adv, _ = trainer.compute_normalized_advantages(
            torch.zeros(24, dtype=torch.float32),
            torch.zeros(24, dtype=torch.float32),
            torch.from_numpy(diff.astype(np.int64)),
            torch.from_numpy(seed.astype(np.int64)),
            torch.from_numpy(ep_id),
            crn_grpo=True,
            crn_grpo_weight=1.0,
            done_t=torch.from_numpy(done),
            cf_score_t=torch.from_numpy(win_cf),
            min_group_decisions=4,
            min_group_episodes=2,
        )
        # All-loss opening 101 MUST have exact 0.0 advantage (zero noisy loser gradient!)
        assert torch.all(adv[:12] == 0.0)
        # Mixed opening 202: winner positive, matched losers negative
        assert torch.all(adv[12:15] > 0.0)
        assert torch.all(adv[15:24] < 0.0)

    # Spread selection must span across turn bins instead of crowding early turns
    turns = np.arange(0, 240, 2, dtype=np.int16)
    subs = np.ones_like(turns, dtype=np.uint8)
    multi = np.ones(len(turns), dtype=np.bool_)
    emask = np.ones(len(turns), dtype=np.bool_)
    early_idx = np.concatenate(hbe.select_episode_indices(emask, turns, subs, multi, mode="early_first16"))
    spread_idx = np.concatenate(hbe.select_episode_indices(emask, turns, subs, multi, mode="spread_t0_240"))
    assert int(turns[early_idx].max()) < 40
    assert int(turns[spread_idx].max()) >= 210
    assert len(set((turns[spread_idx] // 30).tolist())) == 8
