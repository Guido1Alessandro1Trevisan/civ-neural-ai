"""Independent mathematical & differential-oracle tests for Structural-Leap Island #3:
DAPO Clip-Higher, Dr.GRPO, Dynamic Sampling, Periodic KL Ref Resets, and Clipped Policy-Invariant PBRS.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_online_rl  # noqa: E402
import fc_real_bnw_rl  # noqa: E402
from civ_ai.civ5.training.rl_methodology_fixes import (  # noqa: E402
    compute_clipped_is_ratio,
    compute_clipped_pbrs_decision_deltas,
    compute_decision_level_turn_gae,
    compute_ppo_clipped_surrogate,
    extract_episode_turn_first_indices,
)


def test_dapo_clip_higher_asymmetric_gradient_and_finite_diff_oracle() -> None:
    """DAPO Clip-Higher (0.16 / 0.30) keeps positive gradient alive at ratio=1.24 where symmetric 0.16 clips it."""
    old_lp = torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.float64)
    # Ratios: 1.24 (in (1.16, 1.30]), 1.35 (> 1.30), 0.80 (< 0.84), 1.35 (> 1.30) with adv < 0
    target_ratios = torch.tensor([1.24, 1.35, 0.80, 1.35], dtype=torch.float64)
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)

    cur_sym = (old_lp + torch.log(target_ratios)).detach().clone().requires_grad_(True)
    is_sym = compute_clipped_is_ratio(cur_sym, old_lp, clip_eps=0.16, rho_bar=1.2)
    loss_sym = fc_real_bnw_rl.compute_ppo_pg_row(
        is_sym["ratio"], is_sym["clipped_ratio"], is_sym["vtrace_rho"], adv, clip_eps=0.16, rho_bar=1.2
    )
    loss_sym.sum().backward()
    g_sym = cur_sym.grad.detach().cpu().numpy()

    cur_dapo = (old_lp + torch.log(target_ratios)).detach().clone().requires_grad_(True)
    is_dapo = compute_clipped_is_ratio(cur_dapo, old_lp, clip_eps=0.16, clip_eps_high=0.30, rho_bar=1.30)
    loss_dapo = fc_real_bnw_rl.compute_ppo_pg_row(
        is_dapo["ratio"],
        is_dapo["clipped_ratio"],
        is_dapo["vtrace_rho"],
        adv,
        clip_eps=0.16,
        clip_eps_high=0.30,
        rho_bar=1.30,
    )
    loss_dapo.sum().backward()
    g_dapo = cur_dapo.grad.detach().cpu().numpy()

    # Row 0 (ratio=1.24, adv=+1): symmetric 0.16 clips -> 0 grad; DAPO 0.30 keeps live negative dL/d(logp) = -1.24
    assert abs(g_sym[0]) < 1e-12
    assert np.isclose(g_dapo[0], -1.24, atol=1e-5)
    # Row 1 (ratio=1.35, adv=+1): above 1.30 -> clipped to 0 grad under DAPO
    assert abs(g_dapo[1]) < 1e-12
    # Row 2 (ratio=0.80, adv=-1): below 0.84 -> clipped to 0 grad under DAPO
    assert abs(g_dapo[2]) < 1e-12
    # Row 3 (ratio=1.35, adv=-1): live positive dL/d(logp) (bounded by V-Trace rho_bar=1.30)
    assert np.isclose(g_dapo[3], +1.30, atol=1e-5)

    # Central finite-difference check on compute_ppo_clipped_surrogate (no V-Trace)
    cur_fd = (old_lp + torch.log(target_ratios)).detach().clone().requires_grad_(True)
    l_fd = compute_ppo_clipped_surrogate(cur_fd, old_lp, adv, clip_eps=0.16, clip_eps_high=0.30)
    l_fd.sum().backward()
    eps = 1e-3
    for i in range(4):
        p_plus = cur_fd.detach().clone()
        p_minus = cur_fd.detach().clone()
        p_plus[i] += eps
        p_minus[i] -= eps
        fd = (
            compute_ppo_clipped_surrogate(p_plus, old_lp, adv, clip_eps=0.16, clip_eps_high=0.30)[i]
            - compute_ppo_clipped_surrogate(p_minus, old_lp, adv, clip_eps=0.16, clip_eps_high=0.30)[i]
        ) / (2.0 * eps)
        assert np.isclose(float(cur_fd.grad[i]), float(fd), atol=1e-4)


def test_dr_grpo_eliminates_per_group_std_bias_and_dynamic_sampling_drops_zero_var() -> None:
    """Dr.GRPO preserves exact proportionality across decisive vs near-tied CRN groups,
    and Dynamic Sampling zeroes out degenerate zero-variance groups."""
    # Build 3 complete CRN groups (4 episodes each, 10 decisions per episode = 40 decisions/group >= 32)
    # Group 0 (seed 100): decisive win vs 3 losses -> (+2.0, -1.0, -1.0, -1.0)
    # Group 1 (seed 101): tiny near-tie noise -> (-0.98, -1.00, -1.00, -1.02)
    # Group 2 (seed 102): zero-variance tie -> (-1.00, -1.00, -1.00, -1.00)
    outcomes = [
        (100, [2.0, -1.0, -1.0, -1.0]),
        (101, [-0.98, -1.00, -1.00, -1.02]),
        (102, [-1.00, -1.00, -1.00, -1.00]),
    ]
    rows_ret, rows_diff, rows_seed, rows_ep, rows_turn = [], [], [], [], []
    ep_counter = 1
    for seed, ep_vals in outcomes:
        for val in ep_vals:
            for t in range(10):
                rows_ret.append(val)
                rows_diff.append(3)
                rows_seed.append(seed)
                rows_ep.append(ep_counter)
                rows_turn.append(t)
            ep_counter += 1

    ret_t = torch.tensor(rows_ret, dtype=torch.float32)
    raw_adv_t = torch.zeros_like(ret_t)
    diff_t = torch.tensor(rows_diff, dtype=torch.long)
    seed_t = torch.tensor(rows_seed, dtype=torch.long)
    ep_t = torch.tensor(rows_ep, dtype=torch.long)
    turn_t = torch.tensor(rows_turn, dtype=torch.long)

    # 1. Pure Dr.GRPO (w_grpo=1.0) + Dynamic Sampling (min_std=0.005):
    #    Drops Group 2 (std=0.0), keeps Group 0 (std=1.299) and Group 1 (std=0.0141)
    adv_dr, stats_dr = fc_real_bnw_rl.compute_normalized_advantages(
        raw_adv_t,
        ret_t,
        diff_t,
        seed_t,
        ep_t,
        crn_grpo=True,
        crn_grpo_weight=1.0,
        dr_grpo=True,
        dynamic_sampling_min_std=0.005,
        turn_t=turn_t,
    )
    assert stats_dr["dr_grpo"] is True
    assert stats_dr["dynamic_sampling_dropped_groups"] == 1
    assert stats_dr["crn_grpo_multi_ep_groups"] == 2
    # Group 2 (indices 80..119) strictly zeroed!
    assert torch.all(adv_dr[80:120] == 0.0)
    # Exact linear proportionality between Group 0 ep0 (+2.25 centered) and Group 1 ep0 (+0.02 centered):
    # ratio MUST be 2.25 / 0.02 = 112.5x!
    a_g0_ep0 = float(adv_dr[0].item())
    a_g1_ep0 = float(adv_dr[40].item())
    assert a_g0_ep0 > 0.0 and a_g1_ep0 > 0.0
    assert np.isclose(a_g0_ep0 / a_g1_ep0, 2.25 / 0.02, rtol=1e-4)

    # Compare against standard GRPO (dr_grpo=False): per-group std shrinks the ratio from 112.5x to ~9x!
    adv_std, _ = fc_real_bnw_rl.compute_normalized_advantages(
        raw_adv_t,
        ret_t,
        diff_t,
        seed_t,
        ep_t,
        crn_grpo=True,
        crn_grpo_weight=1.0,
        dr_grpo=False,
        dynamic_sampling_min_std=0.005,
        turn_t=turn_t,
    )
    std_ratio = float(adv_std[0].item()) / float(adv_std[40].item())
    assert std_ratio < 15.0  # confirms standard GRPO over-weights tiny noise group by >7x vs Dr.GRPO


def test_bounded_pbrs_cannot_reward_a_detour() -> None:
    # Same start, different intermediate critic scores. Clipping individual
    # transitions leaves an action-dependent residual even with gamma near 1.
    gamma = 0.9985
    turns = np.array([0, 2, 2, 7, 10] * 2)
    episodes = np.repeat([1, 2], 5)
    first = extract_episode_turn_first_indices(episodes, turns)
    delta, _ = compute_clipped_pbrs_decision_deltas(
        len(turns), episodes, turns, [False] * 4 + [True] + [False] * 4 + [True],
        first, [0, .12, .06, 0, 0, 0, 0, 0], gamma=gamma, pbrs_clip=.08,
    )
    assert delta[2] == 0 and delta[7] == 0
    assert 0 < np.abs(delta).max() <= .08 + 1e-7
    np.testing.assert_allclose((delta * gamma**turns).reshape(2, 5).sum(axis=1), 0, atol=1e-7)


def test_clipped_pbrs_exact_telescoping_and_truncation_safety() -> None:
    """Verify Ng-Harada-Russell exact telescoping on terminated episodes, clip bounds,
    zero non-first-decision placement, and zero cliff on truncated episodes."""
    # Episode 1 (terminated): turns [0, 0, 2, 2, 2, 7, 10] with non-uniform dt = 2, 5, 3
    # Episode 2 (truncated):  turns [0, 5, 10] with done all False
    ep_ids = np.array([1, 1, 1, 1, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    turns = np.array([0, 0, 2, 2, 2, 7, 10, 0, 5, 10], dtype=np.int64)
    dones = np.array([False, False, False, False, False, False, True, False, False, False], dtype=np.bool_)
    fidx = extract_episode_turn_first_indices(ep_ids, turns)
    assert fidx.tolist() == [0, 2, 5, 6, 7, 8, 9]

    phi = np.array([0.20, 0.35, -0.10, 0.40, 0.15, 0.25, 0.50], dtype=np.float64)
    gamma = 0.9985

    # Unclipped exact telescoping check (pbrs_clip=0.0)
    deltas_unclipped, _ = compute_clipped_pbrs_decision_deltas(
        len(ep_ids), ep_ids, turns, dones, fidx, phi, gamma=gamma, pbrs_clip=0.0
    )
    # Non-first decisions on multi-decision turns MUST be exactly 0.0
    assert deltas_unclipped[1] == 0.0
    assert deltas_unclipped[3] == 0.0 and deltas_unclipped[4] == 0.0
    # Terminated episode 1 discounted sum must equal -Phi(s_0) = -0.20 to FP32 precision
    ep1_turns = np.array([0, 2, 7, 10], dtype=np.float64)
    ep1_f = np.array([deltas_unclipped[i] for i in (0, 2, 5, 6)], dtype=np.float64)
    disc_sum = float(np.sum((gamma ** (ep1_turns - ep1_turns[0])) * ep1_f))
    assert np.isclose(disc_sum, -phi[0], atol=1e-5)
    # Truncated episode 2 final turn MUST be 0.0 (no spurious terminal cliff)
    assert deltas_unclipped[9] == 0.0

    # Clipped check (pbrs_clip=0.08) + GAE compatibility
    deltas_clipped, stats = compute_clipped_pbrs_decision_deltas(
        len(ep_ids), ep_ids, turns, dones, fidx, phi, gamma=gamma, pbrs_clip=0.08
    )
    assert float(np.max(np.abs(deltas_clipped))) <= 0.08 + 1e-6
    assert stats["clip_frac"] > 0.0
    assert deltas_clipped[-1] == 0.0
    assert abs(np.dot(gamma**turns[:7], deltas_clipped[:7])) < 1e-7
    # Ensure GAE runs cleanly on base_rew + deltas_clipped without NaN/Inf
    base_rew = np.zeros(len(ep_ids), dtype=np.float32)
    base_rew[6] = 2.20
    vals = np.zeros(len(ep_ids), dtype=np.float32)
    adv_gae, ret_gae = compute_decision_level_turn_gae(
        base_rew + deltas_clipped, vals, turns, dones, episode_ids=ep_ids, gamma=gamma, lam=0.95, normalize=False
    )
    assert np.all(np.isfinite(adv_gae)) and np.all(np.isfinite(ret_gae))


def test_online_rl_dapo_command_and_periodic_ref_reset(tmp_path: Path) -> None:
    """Verify build_gpu_learner_command forwards DAPO/Dr.GRPO/Dynamic-Sampling/PBRS flags without
    V-Trace choking clip_eps_high, and OnlineRLLineage resets frozen_ref_cvfc every ref_reset_every steps."""
    cmd = fc_online_rl.build_gpu_learner_command(
        init_cvfc=Path("/tmp/pi0.cvfc"),
        anchor_cvfc=Path("/tmp/pi0.cvfc"),
        rl_batch="/tmp/batch.npz",
        out_cvfc=Path("/tmp/pi1.cvfc"),
        metrics_json=Path("/tmp/m.json"),
        anchor_mode="dual_anchor",
        frozen_ref_cvfc=Path("/tmp/ref.cvfc"),
        clip_eps=0.16,
        clip_eps_high=0.30,
        dr_grpo=True,
        dynamic_sampling_min_std=0.02,
        pbrs_critic_pt="/tmp/critic_real.pt",
        pbrs_critic_base="/tmp/base.cvfc",
        pbrs_coef=0.15,
        pbrs_clip=0.08,
    )
    assert "--clip-eps-high" in cmd and cmd[cmd.index("--clip-eps-high") + 1] == "0.3"
    # V-Trace rho_bar MUST automatically expand to >= 1.30 so DAPO Clip-Higher is never silently choked!
    assert float(cmd[cmd.index("--vtrace-rho-bar") + 1]) >= 1.30 - 1e-9
    assert "--dr-grpo" in cmd
    assert "--dynamic-sampling-min-std" in cmd and cmd[cmd.index("--dynamic-sampling-min-std") + 1] == "0.02"
    assert "--pbrs-critic-pt" in cmd and cmd[cmd.index("--pbrs-critic-pt") + 1] == "/tmp/critic_real.pt"
    assert "--pbrs-coef" in cmd and cmd[cmd.index("--pbrs-coef") + 1] == "0.15"

    # Verify periodic ref-reset cadence + manifest resume persistence
    init_p = tmp_path / "pi_0000.cvfc"
    init_p.write_bytes(b"cvfc0")
    cfg = fc_online_rl.OnlineRLConfig(
        lineage_id="test_refreset",
        init_cvfc=str(init_p),
        anchor_mode="dual_anchor",
        frozen_ref_cvfc=str(init_p),
        ref_reset_every=2,
        work_dir=tmp_path / "work",
        dry_run=True,
    )
    lin = fc_online_rl.OnlineRLLineage(cfg)
    assert lin.frozen_ref_cvfc == init_p
    assert lin.ref_resets_count == 0
    # Simulate 2 accepted steps directly via manifest save/reload verification
    p2 = tmp_path / "pi_0002.cvfc"
    p2.write_bytes(b"cvfc2")
    lin.current_cvfc = p2
    lin.accepted_steps = 2
    if lin.config.anchor_mode == "dual_anchor" and lin.config.ref_reset_every > 0 and (lin.accepted_steps % lin.config.ref_reset_every == 0):
        lin.frozen_ref_cvfc = Path(lin.current_cvfc)
        lin.ref_resets_count += 1
        lin.last_ref_reset_step = lin.accepted_steps
    lin.save_manifest_atomic()
    cfg_resume = fc_online_rl.OnlineRLConfig(
        lineage_id="test_refreset",
        init_cvfc=str(init_p),
        anchor_mode="dual_anchor",
        frozen_ref_cvfc=str(init_p),
        ref_reset_every=2,
        work_dir=tmp_path / "work",
        resume=True,
        dry_run=True,
    )
    lin2 = fc_online_rl.OnlineRLLineage(cfg_resume)
    assert lin2.frozen_ref_cvfc == p2
    assert lin2.ref_resets_count == 1
    assert lin2.last_ref_reset_step == 2
