"""Tests for per-seat GAE, NativeCivRLGPUEnv reward/seat/winner capture,
--train-seat0-only / frozen opponent, and K=1-safe distillation KL.

Runs cleanly with either unittest or pytest:
    PYTHONPATH=src .venv/bin/python3 -m unittest tests/test_fc_gpu_rl_trainer_gae.py -v
"""
from __future__ import annotations

import math
import time
import unittest
from typing import Tuple

import torch

from civ_ai.civ5.civrl_gpu.native_env import NativeCivRLGPUEnv
from civ_ai.civ5.models.pure_civformer import make_pure_civformer_lite
from civ_ai.civ5.training.fc_gpu_rl_trainer import (
    GPUOnDevicePPOTrainer,
    GPURLConfig,
    _masked_distill_kl_fp32,
    compute_per_seat_gae,
)


def _reference_single_seat_gae(
    rewards: list[float],
    values: list[float],
    dones: list[bool],
    last_val: float,
    gamma: float,
    lam: float,
) -> Tuple[list[float], list[float]]:
    """Scalar textbook GAE for ONE isolated seat."""
    n = len(rewards)
    adv = [0.0] * n
    ret = [0.0] * n
    gae = 0.0
    nv = last_val
    for i in range(n - 1, -1, -1):
        if dones[i]:
            nv = 0.0
            gae = 0.0
        delta = rewards[i] + gamma * nv - values[i]
        gae = delta + gamma * lam * gae
        adv[i] = gae
        ret[i] = gae + values[i]
        nv = values[i]
    return adv, ret


class TestPerSeatGAEAndRewardFixes(unittest.TestCase):
    def test_2player_zero_cross_seat_contamination(self) -> None:
        """P1 getting +10.0 or -10.0 NEVER alters P0's advantages or returns (exact match to isolated GAE)."""
        T, B = 8, 2
        gamma, lam = 0.99, 0.95
        seat_ids = torch.tensor(
            [[t % 2 for _ in range(B)] for t in range(T)],
            dtype=torch.int64,
        )
        values = torch.tensor(
            [
                [0.10, -0.20],
                [0.30,  0.40],
                [0.25, -0.15],
                [0.50,  0.35],
                [0.40,  0.05],
                [0.60,  0.45],
                [0.55,  0.20],
                [0.70,  0.50],
            ],
            dtype=torch.float32,
        )
        rewards_base = torch.tensor(
            [
                [0.05, 0.10],
                [0.00, 0.00],
                [0.20, -0.05],
                [0.00, 0.00],
                [-0.10, 0.15],
                [0.00, 0.00],
                [0.30, 0.25],
                [0.00, 0.00],
            ],
            dtype=torch.float32,
        )
        rewards_p1_huge = rewards_base.clone()
        rewards_p1_huge[1::2, :] = 10.0  # P1 gets +10.0 on every P1 step!

        dones = torch.zeros((T, B), dtype=torch.bool)
        winner = torch.full((T, B), -1, dtype=torch.int64)
        last_values = torch.tensor(
            [
                [0.80, 0.90, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.35, -0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )

        adv_base, ret_base = compute_per_seat_gae(
            rewards_base, values, dones, seat_ids, winner,
            last_values=last_values, gamma=gamma, gae_lambda=lam,
        )
        adv_huge, ret_huge = compute_per_seat_gae(
            rewards_p1_huge, values, dones, seat_ids, winner,
            last_values=last_values, gamma=gamma, gae_lambda=lam,
        )

        # P0 steps (even t) must be BIT-EXACT identical regardless of P1's +10.0 reward!
        self.assertEqual(float((adv_base[0::2] - adv_huge[0::2]).abs().max().item()), 0.0)
        self.assertEqual(float((ret_base[0::2] - ret_huge[0::2]).abs().max().item()), 0.0)

        # Exact closed-form verification for BOTH seats across both envs
        for b in range(B):
            for seat in (0, 1):
                steps = [t for t in range(T) if int(seat_ids[t, b]) == seat]
                exp_adv, exp_ret = _reference_single_seat_gae(
                    [float(rewards_p1_huge[t, b]) for t in steps],
                    [float(values[t, b]) for t in steps],
                    [False] * len(steps),
                    float(last_values[b, seat]),
                    gamma,
                    lam,
                )
                for idx_i, t in enumerate(steps):
                    self.assertAlmostEqual(float(adv_huge[t, b]), exp_adv[idx_i], places=5)
                    self.assertAlmostEqual(float(ret_huge[t, b]), exp_ret[idx_i], places=5)

    def test_6player_alternating_zero_contamination_and_exact_per_seat_gae(self) -> None:
        """6-player rotating rollout: perturbing seats 1..5 by ±50 NEVER affects seat 0."""
        torch.manual_seed(123)
        T, B, P = 24, 4, 6
        gamma, lam = 0.98, 0.92
        seat_ids = torch.tensor(
            [[(t + b) % P for b in range(B)] for t in range(T)],
            dtype=torch.int64,
        )
        values = torch.randn((T, B), dtype=torch.float32) * 0.5
        rewards = torch.randn((T, B), dtype=torch.float32) * 0.2
        dones = torch.zeros((T, B), dtype=torch.bool)
        winner = torch.full((T, B), -1, dtype=torch.int64)
        last_values = torch.randn((B, 8), dtype=torch.float32) * 0.4

        rewards_pert = rewards.clone()
        rewards_pert[seat_ids != 0] += 50.0
        values_pert = values.clone()
        values_pert[seat_ids != 0] -= 30.0
        last_values_pert = last_values.clone()
        last_values_pert[:, 1:] += 100.0

        adv_a, ret_a = compute_per_seat_gae(
            rewards, values, dones, seat_ids, winner,
            last_values=last_values, gamma=gamma, gae_lambda=lam,
        )
        adv_b, ret_b = compute_per_seat_gae(
            rewards_pert, values_pert, dones, seat_ids, winner,
            last_values=last_values_pert, gamma=gamma, gae_lambda=lam,
        )

        seat0_mask = seat_ids == 0
        self.assertEqual(float((adv_a[seat0_mask] - adv_b[seat0_mask]).abs().max().item()), 0.0)
        self.assertEqual(float((ret_a[seat0_mask] - ret_b[seat0_mask]).abs().max().item()), 0.0)

        # Verify every single seat 0..5 in env 0 matches scalar reference GAE
        for seat in range(P):
            steps = [t for t in range(T) if int(seat_ids[t, 0]) == seat]
            exp_adv, exp_ret = _reference_single_seat_gae(
                [float(rewards[t, 0]) for t in steps],
                [float(values[t, 0]) for t in steps],
                [False] * len(steps),
                float(last_values[0, seat]),
                gamma,
                lam,
            )
            for idx_i, t in enumerate(steps):
                self.assertAlmostEqual(float(adv_a[t, 0]), exp_adv[idx_i], places=5)
                self.assertAlmostEqual(float(ret_a[t, 0]), exp_ret[idx_i], places=5)

    def test_terminal_win_propagates_to_all_seats_including_non_acting_losers(self) -> None:
        """When P1 wins at step t=3, P1 gets +1.0 at t=3 AND P0 gets -1.0 at t=2 (its last step!)."""
        gamma, lam = 0.99, 0.95
        # Episode 1: t=0(P0), t=1(P1), t=2(P0), t=3(P1 wins! done=True, winner=1)
        seat_ids = torch.tensor([[0], [1], [0], [1]], dtype=torch.int64)
        rewards = torch.tensor([[0.1], [0.2], [0.05], [0.3]], dtype=torch.float32)
        values = torch.tensor([[0.0], [0.1], [0.2], [0.4]], dtype=torch.float32)
        dones = torch.tensor([[False], [False], [False], [True]], dtype=torch.bool)
        winner = torch.tensor([[-1], [-1], [-1], [1]], dtype=torch.int64)
        # Non-zero last_values must be completely ignored because t=3 is terminal!
        last_values = torch.full((1, 8), 999.0, dtype=torch.float32)

        adv, ret = compute_per_seat_gae(
            rewards, values, dones, seat_ids, winner,
            last_values=last_values, gamma=gamma, gae_lambda=lam,
        )

        # P1 at t=3 (winning terminal step): r_eff = 0.3 + 1.0 = 1.3, next_val = 0
        self.assertAlmostEqual(float(ret[3, 0]), 1.3, places=5)
        self.assertAlmostEqual(float(adv[3, 0]), 1.3 - 0.4, places=5)

        # P0 at t=2 (last step of losing seat P0): r_eff = 0.05 - 1.0 = -0.95, next_val = 0!
        self.assertAlmostEqual(float(ret[2, 0]), -0.95, places=5)
        self.assertAlmostEqual(float(adv[2, 0]), -0.95 - 0.2, places=5)

        # P1 at t=1 discounts ONLY from P1 at t=3 (not P0 at t=2!)
        exp_p1_adv, exp_p1_ret = _reference_single_seat_gae(
            [0.2, 1.3], [0.1, 0.4], [False, True], 0.0, gamma, lam
        )
        self.assertAlmostEqual(float(adv[1, 0]), exp_p1_adv[0], places=5)
        self.assertAlmostEqual(float(ret[1, 0]), exp_p1_ret[0], places=5)

        # P0 at t=0 discounts ONLY from P0 at t=2 (with -1.0 terminal loss!)
        exp_p0_adv, exp_p0_ret = _reference_single_seat_gae(
            [0.1, -0.95], [0.0, 0.2], [False, True], 0.0, gamma, lam
        )
        self.assertAlmostEqual(float(adv[0, 0]), exp_p0_adv[0], places=5)
        self.assertAlmostEqual(float(ret[0, 0]), exp_p0_ret[0], places=5)

    def test_terminal_step_without_decision_still_propagates_to_last_valid_steps(self) -> None:
        """If episode ends on a had_decision=False step (valid_mask=False, overflow=False),
        both P0 and P1's last valid steps still receive exact +1/-1 terminal outcome."""
        seat_ids = torch.tensor([[0], [1], [0]], dtype=torch.int64)
        rewards = torch.tensor([[0.0], [0.0], [0.0]], dtype=torch.float32)
        values = torch.tensor([[0.2], [0.3], [0.9]], dtype=torch.float32)
        dones = torch.tensor([[False], [False], [True]], dtype=torch.bool)
        winner = torch.tensor([[-1], [-1], [1]], dtype=torch.int64)
        valid_mask = torch.tensor([[True], [True], [False]], dtype=torch.bool)
        overflow_mask = torch.zeros((3, 1), dtype=torch.bool)

        adv, ret = compute_per_seat_gae(
            rewards, values, dones, seat_ids, winner,
            valid_mask=valid_mask, overflow_mask=overflow_mask,
        )
        self.assertEqual(float(adv[2, 0]), 0.0)
        self.assertEqual(float(ret[2, 0]), 0.0)
        # P1 last valid step at t=1 gets +1.0; P0 last valid step at t=0 gets -1.0
        self.assertAlmostEqual(float(ret[1, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(ret[0, 0]), -1.0, places=5)

    def test_episode_boundary_resets_all_seats_zero_leakage_across_episodes(self) -> None:
        """New episode after done=True with giant rewards/values NEVER leaks into prior episode."""
        gamma, lam = 0.99, 0.95
        # Episode 1: t=0(P0), t=1(P1), t=2(P2), t=3(P0 wins! done=True, winner=0)
        # Episode 2: t=4(P0), t=5(P1) with huge rewards +500 and values +1000, ends at t=5 with winner=1
        # Notice P2 NEVER acts in Episode 2! Episode 2's unconsumed pending_term for P2 must NOT
        # corrupt Episode 1 (which overwrites pending_term at t=3!).
        seat_ids = torch.tensor([[0], [1], [2], [0], [0], [1]], dtype=torch.int64)
        rewards_ep2_zero = torch.tensor([[0.1], [0.2], [0.3], [0.4], [0.0], [0.0]], dtype=torch.float32)
        rewards_ep2_huge = torch.tensor([[0.1], [0.2], [0.3], [0.4], [500.0], [500.0]], dtype=torch.float32)
        values_ep2_zero = torch.tensor([[0.1], [0.2], [0.3], [0.4], [0.0], [0.0]], dtype=torch.float32)
        values_ep2_huge = torch.tensor([[0.1], [0.2], [0.3], [0.4], [1000.0], [1000.0]], dtype=torch.float32)
        dones = torch.tensor([[False], [False], [False], [True], [False], [True]], dtype=torch.bool)
        winner = torch.tensor([[-1], [-1], [-1], [0], [-1], [1]], dtype=torch.int64)
        last_vals = torch.full((1, 8), 777.0, dtype=torch.float32)

        adv_a, ret_a = compute_per_seat_gae(
            rewards_ep2_zero, values_ep2_zero, dones, seat_ids, winner,
            last_values=last_vals, gamma=gamma, gae_lambda=lam,
        )
        adv_b, ret_b = compute_per_seat_gae(
            rewards_ep2_huge, values_ep2_huge, dones, seat_ids, winner,
            last_values=last_vals, gamma=gamma, gae_lambda=lam,
        )

        # Episode 1 (t=0..3) MUST be BIT-EXACT identical for ALL seats (0, 1, 2)!
        self.assertEqual(float((adv_a[:4] - adv_b[:4]).abs().max().item()), 0.0)
        self.assertEqual(float((ret_a[:4] - ret_b[:4]).abs().max().item()), 0.0)
        # Verify exact terminal outcomes in Episode 1: P0(+1.0), P1(-1.0), P2(-1.0)
        self.assertAlmostEqual(float(ret_a[3, 0]), 0.4 + 1.0, places=5)
        self.assertAlmostEqual(float(ret_a[1, 0]), 0.2 - 1.0, places=5)
        self.assertAlmostEqual(float(ret_a[2, 0]), 0.3 - 1.0, places=5)

    def test_draw_and_cpp_p_terminal_reward_override(self) -> None:
        """Draw (winner=-1) assigns 0.0 terminal; explicit C++ p_terminal_reward overrides +1/-1."""
        seat_ids = torch.tensor([[0, 0], [1, 1]], dtype=torch.int64)
        rewards = torch.zeros((2, 2), dtype=torch.float32)
        values = torch.zeros((2, 2), dtype=torch.float32)
        dones = torch.tensor([[False, False], [True, True]], dtype=torch.bool)
        # Env 0: draw (winner=-1); Env 1: custom C++ per-seat terminal [+0.75, -0.25]
        winner = torch.tensor([[-1, -1], [-1, 0]], dtype=torch.int64)
        p_term = torch.zeros((2, 2, 2), dtype=torch.float32)
        p_term[1, 1, 0] = 0.75
        p_term[1, 1, 1] = -0.25

        adv, ret = compute_per_seat_gae(
            rewards, values, dones, seat_ids, winner,
            p_terminal_reward=p_term,
        )
        # Env 0 draw: both seats 0.0
        self.assertEqual(float(ret[0, 0]), 0.0)
        self.assertEqual(float(ret[1, 0]), 0.0)
        # Env 1 custom C++ terminal rewards
        self.assertAlmostEqual(float(ret[0, 1]), 0.75, places=5)
        self.assertAlmostEqual(float(ret[1, 1]), -0.25, places=5)

    def test_native_env_acting_player_timeout_and_science_victory_reward_not_dropped(self) -> None:
        """Verify NativeCivRLGPUEnv.step():
        1. acting_player captures the pre-advance seat.
        2. Timeout sets winner cleanly without hardcoding seat-0 ±1 into step_reward.
        3. Science victory inside step_city_economy is NOT dropped and exposes exact winner + p_terminal_reward.
        """
        # --- 1. Acting player & timeout winner test (P1 higher score than P0 -> winner=1, reward NOT -1) ---
        env = NativeCivRLGPUEnv(
            num_envs=2,
            scenario="L2_SIEGE",
            device="cpu",
            auto_reset=False,
            max_turns=2,
            seed=42,
        )
        # Force env 0 to be on turn 2 with P1 having higher score than P0
        env.state["turn"][0] = 2
        env.state["p_score"][0, 0] = 50
        env.state["p_score"][0, 1] = 200
        # Force env 1 to have P0 higher score than P1, with P1 currently active
        env.state["turn"][1] = 2
        env.state["active_player"][1] = 1
        env.state["p_score"][1, 0] = 300
        env.state["p_score"][1, 1] = 40
        env._select_next_active_unit()
        env.ext.extract_observations(env.state, env.obs)

        pre_active = env.state["active_player"].clone()
        skip = torch.full((2,), env.max_cands - 1, dtype=torch.int64)
        res = env.step(skip)

        self.assertIsNotNone(res.acting_player)
        self.assertEqual(res.acting_player.dtype, torch.int32)
        self.assertTrue(torch.equal(res.acting_player, pre_active))
        self.assertEqual(res.winner.dtype, torch.int32)
        self.assertTrue(bool(res.done[0].item()))
        self.assertTrue(bool(res.done[1].item()))
        self.assertEqual(int(res.winner[0].item()), 1)
        self.assertEqual(int(res.winner[1].item()), 0)
        self.assertEqual(int(res.victory_type[0].item()), 3)  # VICTORY_TIME
        # Timeout must NOT inject hardcoded seat-0 ±1 into step_reward (skip action has 0 dense reward!)
        self.assertEqual(float(res.reward[0].item()), 0.0)
        self.assertEqual(float(res.reward[1].item()), 0.0)
        # p_terminal_reward assigns exact +1/-1 per seat
        self.assertIsNotNone(res.p_terminal_reward)
        self.assertAlmostEqual(float(res.p_terminal_reward[0, 0].item()), -1.0, places=5)
        self.assertAlmostEqual(float(res.p_terminal_reward[0, 1].item()), +1.0, places=5)
        self.assertAlmostEqual(float(res.p_terminal_reward[1, 0].item()), +1.0, places=5)
        self.assertAlmostEqual(float(res.p_terminal_reward[1, 1].item()), -1.0, places=5)

        # --- 2. Science victory inside step_city_economy is NOT dropped ---
        env_sci = NativeCivRLGPUEnv(
            num_envs=1,
            scenario="L2_SIEGE",
            device="cpu",
            auto_reset=False,
            strategic_mode=True,
            max_turns=100,
            seed=99,
        )
        s = env_sci.state
        # Mark all P0 units except the first as acted, and queue a valid tech (1=Pottery)
        s["active_player"][0] = 0
        s["p_cur_tech"][0, 0] = 1
        s["c_prod_chosen"][0].fill_(1)
        # Mark all P0 units except the first as acted
        p0_units = (s["u_alive"][0] != 0) & (s["u_owner"][0] == 0)
        p0_idx = torch.nonzero(p0_units, as_tuple=False).squeeze(-1)
        s["u_acted"][0, p0_idx[1:]] = 1
        # Give P1 all techs + Apollo Program + 5 SS parts and a city 1 tick away from 6th SS part (item 22)
        s["p_tech_lo"][0, 1] = -1
        s["p_tech_hi"][0, 1] = -1
        s["p_apollo_done"][0, 1] = 1
        s["p_ss_parts"][0, 1] = 5
        p1_cities = (s["c_alive"][0] != 0) & (s["c_owner"][0] == 1)
        p1_c0 = int(torch.nonzero(p1_cities, as_tuple=False)[0].item())
        s["c_build_id"][0, p1_c0] = 22  # Spaceship Part
        s["c_build_prog"][0, p1_c0] = 5000  # Guaranteed completion on P1 economy tick!
        env_sci._select_next_active_unit()
        env_sci.ext.extract_observations(env_sci.state, env_sci.obs)

        res_sci = env_sci.step(torch.tensor([env_sci.max_cands - 1], dtype=torch.int64))
        self.assertEqual(int(res_sci.acting_player[0].item()), 0)
        self.assertTrue(bool(res_sci.turn_advanced[0].item()))
        self.assertTrue(bool(res_sci.done[0].item()))
        self.assertEqual(int(res_sci.winner[0].item()), 1)
        self.assertEqual(int(res_sci.victory_type[0].item()), 2)  # VICTORY_SCIENCE
        # Reward written during step_city_economy was NOT dropped (and p_terminal_reward is exact!)
        self.assertNotEqual(float(res_sci.reward[0].item()), 0.0)
        self.assertAlmostEqual(float(res_sci.p_terminal_reward[0, 0].item()), -1.0, places=5)
        self.assertAlmostEqual(float(res_sci.p_terminal_reward[0, 1].item()), +1.0, places=5)

    def test_train_seat0_only_against_frozen_opponent(self) -> None:
        """--train-seat0-only with frozen opp_model trains ONLY Seat 0 decisions and keeps opp frozen."""
        torch.manual_seed(77)
        student = make_pure_civformer_lite()
        opp = make_pure_civformer_lite()
        opp_before = [p.detach().clone() for p in opp.parameters()]

        cfg = GPURLConfig(
            scenario="L2_SIEGE",
            model_arch="lite64",
            batch_size=4,
            rollout_len=8,
            num_updates=2,
            ppo_epochs=2,
            minibatch_size=16,
            use_bf16=False,
            use_compile=False,
            train_seat0_only=True,
            seed=77,
        )
        trainer = GPUOnDevicePPOTrainer(cfg, device="cpu", model=student, opp_model=opp)
        student_before = [p.detach().clone() for p in trainer.model.parameters() if p.requires_grad]

        history = trainer.train(2)
        self.assertEqual(len(history), 2)
        for rec in history:
            self.assertTrue(math.isfinite(rec["loss"]))
            self.assertTrue(math.isfinite(rec["policy_loss"]))
            self.assertTrue(math.isfinite(rec["value_loss"]))

        # Buffer must have seen both Seat 0 and Seat 1 in L2_SIEGE over 8 steps, while
        # unique_samples trained only Seat 0!
        buf_valid = trainer.buffer.valid_mask
        n_seat0_valid = int((buf_valid & (trainer.buffer.seat_ids == 0)).sum().item())
        self.assertEqual(history[-1]["unique_env_samples"], n_seat0_valid)

        # Student updated, opponent strictly frozen
        stu_diff = max(
            float((a.detach() - b).abs().max().item())
            for a, b in zip((p for p in trainer.model.parameters() if p.requires_grad), student_before)
        )
        self.assertGreater(stu_diff, 0.0)
        for p0, p1 in zip(opp_before, opp.parameters()):
            self.assertFalse(p1.requires_grad)
            self.assertIsNone(p1.grad)
            self.assertEqual(float((p0 - p1.detach()).abs().max().item()), 0.0)

    def test_distill_kl_safe_for_k1_forced_moves_and_masked_infs(self) -> None:
        """_masked_distill_kl_fp32 never NaNs for K=1, legal_cnt<=1, -inf masked logits, or NaN invalid rows."""
        # Case 1: K = 1
        s1 = torch.tensor([[1.2], [-0.5], [3.0]], dtype=torch.float32, requires_grad=True)
        t1 = torch.tensor([[0.1], [2.0], [-4.0]], dtype=torch.float32)
        m1 = torch.ones((3, 1), dtype=torch.bool)
        v1 = torch.ones((3,), dtype=torch.bool)
        kl1 = _masked_distill_kl_fp32(s1, t1, m1, v1, temperature=1.0)
        self.assertTrue(bool(torch.isfinite(kl1).item()))
        self.assertEqual(float(kl1.item()), 0.0)
        kl1.backward()
        self.assertTrue(bool(torch.isfinite(s1.grad).all().item()))
        self.assertEqual(float(s1.grad.abs().max().item()), 0.0)

        # Case 2: K = 4 with mix of:
        #   row 0: valid, 2 legal actions, masked slots have -inf!
        #   row 1: valid, only 1 legal action (forced move) -> exact 0 grad
        #   row 2: invalid (m_valid=False) with NaN logits -> exact 0 grad, zero NaN leak!
        #   row 3: valid, 0 legal actions -> exact 0 grad
        s4 = torch.tensor(
            [
                [0.5, -0.3, float("-inf"), float("-inf")],
                [1.0, float("-inf"), float("-inf"), float("-inf")],
                [float("nan"), float("inf"), 0.0, -1.0],
                [0.2, 0.3, 0.4, 0.5],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        t4 = torch.tensor(
            [
                [-0.2, 0.8, float("-inf"), float("nan")],
                [0.4, float("-inf"), 0.0, 0.0],
                [float("nan"), float("nan"), 0.0, 0.0],
                [0.1, 0.2, 0.3, 0.4],
            ],
            dtype=torch.float32,
        )
        m4 = torch.tensor(
            [
                [True, True, False, False],
                [True, False, False, False],
                [True, True, True, True],
                [False, False, False, False],
            ],
            dtype=torch.bool,
        )
        v4 = torch.tensor([True, True, False, True], dtype=torch.bool)
        kl4 = _masked_distill_kl_fp32(s4, t4, m4, v4, temperature=1.5)
        self.assertTrue(bool(torch.isfinite(kl4).item()))
        self.assertGreater(float(kl4.item()), 0.0)
        kl4.backward()
        self.assertTrue(bool(torch.isfinite(s4.grad).all().item()))
        # Only row 0 legal actions (cols 0, 1) should have non-zero grad
        self.assertGreater(float(s4.grad[0, :2].abs().max().item()), 0.0)
        self.assertEqual(float(s4.grad[0, 2:].abs().max().item()), 0.0)
        self.assertEqual(float(s4.grad[1].abs().max().item()), 0.0)
        self.assertEqual(float(s4.grad[2].abs().max().item()), 0.0)
        self.assertEqual(float(s4.grad[3].abs().max().item()), 0.0)

    def test_vectorized_per_seat_gae_speed_no_regression(self) -> None:
        """Vectorized compute_per_seat_gae over T=32, B=512, 6 seats runs fast (< 50 ms even on CPU)."""
        T, B = 32, 512
        rewards = torch.randn((T, B), dtype=torch.float32)
        values = torch.randn((T, B), dtype=torch.float32)
        dones = torch.rand((T, B)) < 0.05
        seat_ids = torch.randint(0, 6, (T, B), dtype=torch.int64)
        winner = torch.where(dones, torch.randint(0, 6, (T, B), dtype=torch.int64), torch.full((T, B), -1))
        last_vals = torch.randn((B, 8), dtype=torch.float32)

        # Warmup
        compute_per_seat_gae(rewards, values, dones, seat_ids, winner, last_values=last_vals)
        t0 = time.perf_counter()
        adv, ret = compute_per_seat_gae(rewards, values, dones, seat_ids, winner, last_values=last_vals)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(bool(torch.isfinite(adv).all().item()))
        self.assertTrue(bool(torch.isfinite(ret).all().item()))
        self.assertLess(dt_ms, 50.0, msg=f"compute_per_seat_gae too slow on CPU: {dt_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
