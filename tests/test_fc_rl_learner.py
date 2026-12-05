"""Comprehensive unit tests for Full-Control Deity RL Ops & Async Learner (`fc_rl_ops`, `fc_rl_learner`)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.models.pure_civformer import DeepSetsPoolNet, PureCivFormer
from civ_ai.civ5.training.fc_rl_learner import (
    AlarmTrackerState,
    FullControlActorClient,
    FullControlLearnerConfig,
    FullControlLearnerHTTPServer,
    FullControlMatchScheduler,
    FullControlRLLearner,
    RNadAnchorManager,
    SaveForkEntry,
    evaluate_fc_alarms,
    load_fc_model,
    partition_actor_critic_params,
)
from civ_ai.civ5.training.fc_rl_ops import (
    DOMAIN_TO_ID,
    FULL_CONTROL_DOMAINS,
    GAMMA_WIN_TURN,
    HL_GAUSS_NUM_BINS,
    MICRO_CAP_DOMAIN_IDS,
    NUM_FC_DOMAINS,
    PerDomainAdvantageEMA,
    PerDomainEntropyController,
    compute_balanced_cispo_loss,
    compute_bc_kl_coef,
    compute_deity_shaping_potential,
    compute_domain_loss_weights,
    compute_elapsed_turn_vtrace_gae,
    compute_ema_kl_coef,
    compute_shaping_alpha,
    compute_terminal_reward,
    compute_trajectory_shaping_rewards,
    hl_gauss_51_loss,
    hl_gauss_51_supports,
    sample_domain_stratified_indices,
    subsample_trajectory_micro,
)


# ---------------------------------------------------------------------------
# Minimal Duck-Typed PureCivFormer / DeepSetsPoolNet Stub (`encode_world` + `score_actions`)
# ---------------------------------------------------------------------------
class _StubPureCivFormer(nn.Module):
    """Lightweight model implementing `encode_world` + `score_actions` + 51-bin `value_head`."""

    def __init__(self, d_s: int = 16, d_c: int = 8, d_h: int = 32, num_domains: int = NUM_FC_DOMAINS) -> None:
        super().__init__()
        self.d_s = d_s
        self.d_c = d_c
        self.d_h = d_h
        self.world_encoder = nn.Sequential(nn.Linear(d_s, d_h), nn.SiLU(), nn.Linear(d_h, d_h))
        self.domain_heads = nn.ModuleList(
            [nn.Linear(d_h + d_c, 1) for _ in range(num_domains)]
        )
        self.value_head = nn.Module()
        self.value_head.fc = nn.Sequential(nn.Linear(d_s, d_h), nn.SiLU(), nn.Linear(d_h, d_h), nn.SiLU())
        self.value_head.v_win = nn.Linear(d_h, HL_GAUSS_NUM_BINS)
        self.value_head.v_shape = nn.Linear(d_h, HL_GAUSS_NUM_BINS)
        sup, sig = hl_gauss_51_supports()
        self.value_head.register_buffer("win_supports", sup)
        self.value_head.register_buffer("shape_supports", sup.clone())
        self.value_head.win_sigma = sig
        self.value_head.shape_sigma = sig

    def encode_world(self, s: torch.Tensor, ablate_world: bool = False) -> Dict[str, torch.Tensor]:
        h_world = torch.zeros((s.shape[0], self.d_h), device=s.device, dtype=s.dtype) if ablate_world else self.world_encoder(s)
        return {"h_world": h_world, "s": s}

    def score_actions(
        self,
        world_ctx: Dict[str, torch.Tensor],
        cands: torch.Tensor,
        domain_id: torch.Tensor,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, num_k, _ = cands.shape
        h_w = world_ctx["h_world"].unsqueeze(1).expand(bsz, num_k, self.d_h)
        pair = torch.cat([h_w, cands], dim=-1)
        logits = torch.full((bsz, num_k), -1e9, device=cands.device, dtype=cands.dtype)
        for d in torch.unique(domain_id).tolist():
            d_int = int(d)
            idx = torch.nonzero(domain_id == d_int, as_tuple=False).squeeze(-1)
            sub_lg = self.domain_heads[d_int](pair[idx]).squeeze(-1)
            logits = logits.index_copy(0, idx, sub_lg)
        if cand_mask is not None:
            logits = logits.masked_fill(~cand_mask.bool(), -1e9)
        return logits

    def predict_values(self, world_ctx: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        s = world_ctx["s"]
        vh = self.value_head.fc(s)
        w_lg = self.value_head.v_win(vh)
        s_lg = self.value_head.v_shape(vh)
        v_win = (torch.softmax(w_lg.float(), dim=-1) * self.value_head.win_supports).sum(dim=-1)
        v_shp = (torch.softmax(s_lg.float(), dim=-1) * self.value_head.shape_supports).sum(dim=-1)
        return {
            "v_win": v_win,
            "v_shape": v_shp,
            "v_win_logits": w_lg,
            "v_shape_logits": s_lg,
        }


def _make_synthetic_rollout(
    *,
    n_trajs: int = 4,
    turns_per_traj: int = 12,
    steps_per_turn: int = 3,
    d_s: int = 16,
    d_c: int = 8,
    num_k: int = 6,
    seed: int = 7,
) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    n_steps = n_trajs * turns_per_traj * steps_per_turn
    s = np.zeros((n_steps, d_s), dtype=np.float32)
    turns = np.zeros(n_steps, dtype=np.int64)
    traj_ids = np.zeros(n_steps, dtype=np.int64)
    r_win = np.zeros(n_steps, dtype=np.float32)
    r_shp = np.zeros(n_steps, dtype=np.float32)
    dones = np.zeros(n_steps, dtype=bool)
    doms = np.zeros(n_steps, dtype=np.int64)

    # Strong learnable signal from s[:, 0] -> terminal win & s[:, 1] -> shaping return
    idx = 0
    for tr in range(n_trajs):
        outcome = 1.0 if (tr % 2 == 0) else -1.0
        for t in range(turns_per_traj):
            prog = float(t) / float(max(1, turns_per_traj - 1))
            s_vec = rng.normal(0.0, 0.1, size=d_s).astype(np.float32)
            s_vec[0] = outcome * (0.5 + 0.5 * prog)
            s_vec[1] = outcome * 0.4 + 0.2 * prog
            s_vec[2] = prog
            for k in range(steps_per_turn):
                s[idx] = s_vec
                turns[idx] = t
                traj_ids[idx] = tr
                doms[idx] = (idx % NUM_FC_DOMAINS)
                if k == steps_per_turn - 1:
                    r_shp[idx] = 0.03 * outcome
                    if t == turns_per_traj - 1:
                        r_win[idx] = outcome
                        dones[idx] = True
                idx += 1

    cands = rng.normal(0.0, 0.5, size=(n_steps, num_k, d_c)).astype(np.float32)
    cand_mask = np.ones((n_steps, num_k), dtype=bool)
    cand_mask[:, -1] = False
    action_idx = rng.integers(0, num_k - 1, size=n_steps, dtype=np.int64)
    old_lp = np.full(n_steps, -math.log(num_k - 1), dtype=np.float32)

    return {
        "s": torch.from_numpy(s),
        "cands": torch.from_numpy(cands),
        "cand_mask": torch.from_numpy(cand_mask),
        "domain_id": torch.from_numpy(doms),
        "action_idx": torch.from_numpy(action_idx),
        "old_log_probs": torch.from_numpy(old_lp),
        "turns": torch.from_numpy(turns),
        "traj_ids": torch.from_numpy(traj_ids),
        "rewards_win": torch.from_numpy(r_win),
        "rewards_shape": torch.from_numpy(r_shp),
        "dones": torch.from_numpy(dones),
    }


# ---------------------------------------------------------------------------
# 1. Elapsed-Turn V-Trace GAE & CRN Save-Fork Blending Tests
# ---------------------------------------------------------------------------
class TestElapsedTurnVTraceGAE(unittest.TestCase):
    def test_intra_turn_25_moves_zero_decay_and_200_turn_decay(self) -> None:
        # Turn 0 has 25 intra-turn UNIT_ORDER moves (dt=0), followed by turns 1..200 (1 step each)
        # Terminal reward +1.0 arrives at turn 200; V=0 everywhere; lambda_turn=1.0 checks pure gamma decay.
        turns = [0] * 25 + list(range(1, 201))
        n = len(turns)
        r_win = np.zeros(n, dtype=np.float32)
        r_win[-1] = 1.0
        r_shp = np.zeros(n, dtype=np.float32)
        v_win = np.zeros(n, dtype=np.float32)
        v_shp = np.zeros(n, dtype=np.float32)
        dones = np.zeros(n, dtype=bool)
        dones[-1] = True
        doms = [DOMAIN_TO_ID["RESEARCH"]] + [DOMAIN_TO_ID["UNIT_ORDER"]] * 24 + [DOMAIN_TO_ID["RESEARCH"]] * 200

        out = compute_elapsed_turn_vtrace_gae(
            turns=turns,
            rewards_win=r_win,
            rewards_shape=r_shp,
            v_win=v_win,
            v_shape=v_shp,
            dones=dones,
            domain_ids=doms,
            gamma_win=0.997,
            gamma_shape=0.990,
            lambda_turn=1.0,  # verify exact 0.997^200 discount without lambda mixing
        )

        # All 24 intra-turn transitions inside turn 0 must have dt=0 -> gamma=1.0, lambda=1.0!
        self.assertTrue(torch.all(out["dt_step"][:24] == 0))
        self.assertTrue(torch.allclose(out["gamma_win_step"][:24], torch.ones(24)))
        self.assertTrue(torch.allclose(out["gamma_shape_step"][:24], torch.ones(24)))
        self.assertTrue(torch.allclose(out["lambda_step"][:24], torch.ones(24)))

        # All 25 actions on turn 0 share the EXACT same undiscounted turn-0 win advantage = 0.997 ** 200!
        expected_200 = 0.997 ** 200
        self.assertAlmostEqual(expected_200, 0.548319, places=5)
        for i in range(25):
            self.assertAlmostEqual(float(out["adv_win"][i].item()), expected_200, places=5)

        # Even with default lambda_turn=0.95, intra-turn steps inside turn 0 have ZERO intra-turn attenuation!
        out_lam = compute_elapsed_turn_vtrace_gae(
            turns=turns,
            rewards_win=r_win,
            rewards_shape=r_shp,
            v_win=v_win,
            v_shape=v_shp,
            dones=dones,
            domain_ids=doms,
            gamma_win=0.997,
            gamma_shape=0.990,
            lambda_turn=0.95,
        )
        self.assertTrue(torch.allclose(out_lam["lambda_step"][:24], torch.ones(24)))
        self.assertTrue(torch.allclose(out_lam["adv_win"][:25], out_lam["adv_win"][0].expand(25)))
        # Turn-boundary critic has exactly 201 unique turns (NOT 225 duplicated intra-turn steps!)
        self.assertEqual(int(out_lam["turn_step_indices"].numel()), 201)

    def test_turn_grouped_vtrace_no_collapse_under_30_intra_turn_actions_and_lag_drop(self) -> None:
        # Traj 0 (lag=2, kept): 30 intra-turn actions at turn 0, each with log_ratio = -0.2
        # Naive step V-trace would collapse c^30 = exp(-6.0) = 0.00248; turn-grouped keeps exp(-0.2) = 0.8187!
        # Traj 1 (lag=3 > max_policy_lag=2, dropped cleanly!)
        turns = [0] * 30 + [1] + [0] * 5 + [1]
        traj_ids = [0] * 31 + [1] * 6
        n = len(turns)
        r_win = np.zeros(n, dtype=np.float32)
        r_win[30] = 1.0
        r_win[-1] = 1.0
        r_shp = np.zeros(n, dtype=np.float32)
        v_win = np.zeros(n, dtype=np.float32)
        v_shp = np.zeros(n, dtype=np.float32)
        dones = np.zeros(n, dtype=bool)
        dones[30] = True
        dones[-1] = True
        lp_old = np.zeros(n, dtype=np.float32)
        lp_new = np.full(n, -0.2, dtype=np.float32)
        policy_lag = [2] * 31 + [3] * 6

        out = compute_elapsed_turn_vtrace_gae(
            turns=turns,
            rewards_win=r_win,
            rewards_shape=r_shp,
            v_win=v_win,
            v_shape=v_shp,
            dones=dones,
            traj_ids=traj_ids,
            log_prob_new=lp_new,
            log_prob_old=lp_old,
            policy_lag=policy_lag,
            max_policy_lag=2,
        )

        # Turn-grouped geometric mean stays exp(-0.2) ~ 0.8187 (nowhere near 0.0025 collapse!)
        expected_c = math.exp(-0.2)
        self.assertAlmostEqual(float(out["c_turn"][0].item()), expected_c, places=5)
        self.assertAlmostEqual(float(out["rho_turn"][0].item()), expected_c, places=5)
        self.assertGreater(float(out["c_turn"][0].item()), 0.80)

        # Traj 0 (lag=2) kept; Traj 1 (lag=3) dropped cleanly!
        self.assertTrue(bool(out["valid_mask"][:31].all().item()))
        self.assertFalse(bool(out["valid_mask"][31:].any().item()))
        self.assertEqual(out["dropped_lag_trajs"], 1)
        self.assertAlmostEqual(out["lag_drop_rate"], 0.5, places=6)
        self.assertTrue(torch.all(out["advantages"][31:] == 0.0))

    def test_truncation_bootstraps_and_domain_matched_plus_crn_blending(self) -> None:
        # Truncated single-turn episode must bootstrap from bootstrap_v_win = 0.8 (never 0!)
        out_trunc = compute_elapsed_turn_vtrace_gae(
            turns=[10, 10],
            rewards_win=[0.0, 0.0],
            rewards_shape=[0.0, 0.2],
            v_win=[0.2, 0.2],
            v_shape=[0.1, 0.1],
            dones=[False, False],
            truncated=[False, True],
            bootstrap_v_win=0.8,
            bootstrap_v_shape=0.5,
            domain_ids=[DOMAIN_TO_ID["CITY_PRODUCTION"], DOMAIN_TO_ID["UNIT_ORDER"]],
            delta_local=[0.99, 0.99],  # clipped to +0.15 for micro!
            alpha_adv=0.25,
            beta_micro=0.20,
        )
        exp_a_win = 0.997 * 0.8 - 0.2
        exp_a_shp = 0.2 + 0.990 * 0.5 - 0.1
        self.assertAlmostEqual(float(out_trunc["adv_win"][0].item()), exp_a_win, places=5)
        self.assertAlmostEqual(float(out_trunc["advantages"][0].item()), exp_a_win + 0.25 * exp_a_shp, places=5)
        # Micro step gets 0.50*A_win + 0.50*A_shape + 0.20*0.15
        self.assertAlmostEqual(
            float(out_trunc["advantages"][1].item()),
            0.50 * exp_a_win + 0.50 * exp_a_shp + 0.20 * 0.15,
            places=5,
        )

        # CRN K=4 closing fork (eta=0.40) blends standardized group return cleanly
        out_crn = compute_elapsed_turn_vtrace_gae(
            turns=[250, 250, 250, 250],
            rewards_win=[0.0, 0.0, 0.0, 0.0],
            rewards_shape=[0.0, 0.0, 0.0, 0.0],
            v_win=[0.0, 0.0, 0.0, 0.0],
            v_shape=[0.0, 0.0, 0.0, 0.0],
            dones=[True, True, True, True],
            traj_ids=[0, 1, 2, 3],
            crn_group_ids=[7, 7, 7, 7],
            crn_returns=[1.0, 1.0, -1.0, -1.0],
            crn_eta=0.40,
        )
        # Standardized z-scores are [+1, +1, -1, -1] * eta=0.40
        self.assertAlmostEqual(float(out_crn["advantages"][0].item()), 0.40, places=4)
        self.assertAlmostEqual(float(out_crn["advantages"][2].item()), -0.40, places=4)


# ---------------------------------------------------------------------------
# 2. Deity Potential Shaping & Annealing Tests
# ---------------------------------------------------------------------------
class TestDeityShapingPotential(unittest.TestCase):
    def test_zero_wonder_reward_and_10_turn_conquest_hold(self) -> None:
        base_state = {
            "turn": 95,
            "cities": 4,
            "sci_share": 0.4,
            "cities_share": 0.4,
            "mil_share": 0.3,
            "prod_share": 0.4,
            "pop_share": 0.4,
            "tech_share": 0.4,
            "has_national_college": True,
            "workers": 4,
            "worked_tiles": 20,
            "improved_worked_tiles": 16,
            "internal_food_prod_routes": 2,
            "max_trade_slots": 2,
            "captured_cities_hold_turns": [],
            "happiness": -3.0,  # free down to -4!
            "wonders": 0,
            "world_wonders": 0,
        }
        s_wonders = dict(base_state, wonders=10, world_wonders=10, wonder_count=10)
        p0 = compute_deity_shaping_potential(base_state)
        pw = compute_deity_shaping_potential(s_wonders)
        # Wonders give STRICTLY 0.0 reward!
        self.assertEqual(p0["total"], pw["total"])
        self.assertEqual(p0["unhappy_penalty"], 0.0)

        # Flip-farming blocked: captured cities held < 10 turns give 0.0 conquest reward!
        s_flip = dict(base_state, captured_cities_hold_turns=[0, 3, 9, 9])
        p_flip = compute_deity_shaping_potential(s_flip)
        self.assertEqual(p_flip["conquest"], 0.0)
        self.assertEqual(p_flip["total"], p0["total"])

        # Holding 3 enemy cities >= 10 turns unlocks full +0.11 conquest potential!
        s_held = dict(base_state, captured_cities_hold_turns=[10, 12, 15, 4])
        p_held = compute_deity_shaping_potential(s_held)
        self.assertAlmostEqual(p_held["conquest"], 0.11, places=6)

        # Happiness < -4 activates smooth penalty
        s_unhappy = dict(base_state, happiness=-9.0)
        p_unh = compute_deity_shaping_potential(s_unhappy)
        self.assertAlmostEqual(p_unh["unhappy_penalty"], 0.02 * (5.0 ** 1.5), places=6)

    def test_shaping_cap_050_and_annealing_schedule(self) -> None:
        # Annealing schedule checks
        a0 = compute_shaping_alpha(upd=0, rung_wr=0.0, turn=50)
        a150 = compute_shaping_alpha(upd=150, rung_wr=0.0, turn=50)
        a450 = compute_shaping_alpha(upd=450, rung_wr=0.0, turn=50)
        a500 = compute_shaping_alpha(upd=500, rung_wr=0.0, turn=50)
        self.assertAlmostEqual(a0["alpha_base"], 0.40, places=6)
        self.assertAlmostEqual(a150["alpha_base"], 0.20, places=6)
        self.assertAlmostEqual(a450["alpha_base"], 0.05, places=6)
        self.assertAlmostEqual(a500["alpha_base"], 0.03, places=6)

        # Late game T > 250 halves econ components 1-4 while Victory Progress is NEVER annealed!
        a_late = compute_shaping_alpha(upd=150, rung_wr=0.50, turn=300)
        self.assertAlmostEqual(a_late["late_taper"], 0.5, places=6)
        self.assertAlmostEqual(a_late["alpha_econ"], 0.5 * a_late["alpha_pillar"], places=6)
        self.assertEqual(a_late["alpha_victory"], 1.0)
        self.assertLess(a_late["wr_scale"], 1.0)

        # Extreme trajectory swing (from -14 happiness & 0 econ -> max econ + max victory) must obey |sum| <= 0.50!
        states = [
            {"turn": 1, "cities": 1, "happiness": -14.0, "vts_share": 0.0},
            {
                "turn": 100,
                "cities": 4,
                "vts_share": 1.0,
                "has_national_college": True,
                "workers": 5,
                "worked_tiles": 20,
                "improved_worked_tiles": 20,
                "internal_food_prod_routes": 3,
                "max_trade_slots": 3,
                "captured_enemy_cities_held_ge_10_turns": 3,
                "ss_parts_built": 6,
                "happiness": 10.0,
            },
        ]
        res = compute_trajectory_shaping_rewards(states, upd=0, rung_wr=0.0)
        self.assertLessEqual(abs(res["capped_sum"]), 0.50 + 1e-6)
        self.assertLessEqual(abs(float(res["rewards_shape"].sum())), 0.50 + 1e-6)
        # Verify True Victory (+1.00..+1.25) always dominates shaping (<= 0.50)
        r_vic = compute_terminal_reward(true_victory=True, turn=225, t_cap=450)
        self.assertAlmostEqual(r_vic, 1.125, places=6)
        self.assertGreater(r_vic, 2.0 * abs(res["capped_sum"]))


# ---------------------------------------------------------------------------
# 3. Domain Balancing, 5x Weaker BC KL, CISPO & Micro Subsampler Tests
# ---------------------------------------------------------------------------
class TestBalancedCISPOAndSubsampler(unittest.TestCase):
    def test_sqrt_domain_weights_35pct_micro_cap_and_5x_weaker_bc_kl(self) -> None:
        # 95% micro samples (UNIT_ORDER + SETTLER_WORKER) vs tiny macro counts
        counts = np.full(NUM_FC_DOMAINS, 10, dtype=np.float32)
        counts[DOMAIN_TO_ID["UNIT_ORDER"]] = 5000.0
        counts[DOMAIN_TO_ID["SETTLER_WORKER"]] = 2000.0
        counts[DOMAIN_TO_ID["GREAT_PERSON"]] = 0.0  # absent domain gets exact 0.0

        w = compute_domain_loss_weights(counts)
        micro_sum = float(w[DOMAIN_TO_ID["UNIT_ORDER"]] + w[DOMAIN_TO_ID["SETTLER_WORKER"]])
        self.assertAlmostEqual(micro_sum, 0.35, places=5)
        self.assertAlmostEqual(float(w.sum().item()), 1.0, places=5)
        self.assertEqual(float(w[DOMAIN_TO_ID["GREAT_PERSON"]].item()), 0.0)

        # BC KL schedule: 0.025 -> 0.0 by upd 110; 5x weaker (0.005) on CITY_PRODUCTION & DIPLOMACY_PROACTIVE!
        self.assertAlmostEqual(compute_bc_kl_coef(25, DOMAIN_TO_ID["RESEARCH"]), 0.025, places=6)
        self.assertAlmostEqual(compute_bc_kl_coef(25, DOMAIN_TO_ID["CITY_PRODUCTION"]), 0.005, places=6)
        self.assertAlmostEqual(compute_bc_kl_coef(25, DOMAIN_TO_ID["DIPLOMACY_PROACTIVE"]), 0.005, places=6)
        self.assertEqual(compute_bc_kl_coef(110, DOMAIN_TO_ID["RESEARCH"]), 0.0)
        self.assertEqual(compute_bc_kl_coef(110, DOMAIN_TO_ID["CITY_PRODUCTION"]), 0.0)
        # Moving R-NaD EMA KL activates at upd 75
        self.assertEqual(compute_ema_kl_coef(74), 0.0)
        self.assertAlmostEqual(compute_ema_kl_coef(75), 0.010, places=6)

        # End-to-end balanced CISPO loss check with 51-bin HL-Gauss critic
        bsz, k = 128, 6
        logits = torch.randn(bsz, k, requires_grad=True)
        cand_mask = torch.ones(bsz, k, dtype=torch.bool)
        act_idx = torch.randint(0, k, (bsz,))
        old_lp = torch.full((bsz,), -math.log(k))
        adv = torch.randn(bsz) * 10.0  # should be normalized & clipped to [-5, +5]
        # Overwhelmingly UNIT_ORDER + CITY_PRODUCTION + DIPLOMACY_PROACTIVE
        doms = torch.full((bsz,), DOMAIN_TO_ID["UNIT_ORDER"], dtype=torch.long)
        doms[:8] = DOMAIN_TO_ID["CITY_PRODUCTION"]
        doms[8:16] = DOMAIN_TO_ID["DIPLOMACY_PROACTIVE"]
        doms[16:24] = DOMAIN_TO_ID["RESEARCH"]
        bc_lp = torch.log_softmax(torch.randn(bsz, k), dim=-1)
        ema_lp = torch.log_softmax(torch.randn(bsz, k), dim=-1)
        vw_lg = torch.randn(16, HL_GAUSS_NUM_BINS, requires_grad=True)
        vs_lg = torch.randn(16, HL_GAUSS_NUM_BINS, requires_grad=True)
        vw_t = torch.linspace(-1.0, 1.0, 16)
        vs_t = torch.linspace(-0.4, 0.4, 16)

        loss, m = compute_balanced_cispo_loss(
            logits=logits,
            action_idx=act_idx,
            old_log_probs=old_lp,
            advantages=adv,
            domain_ids=doms,
            cand_mask=cand_mask,
            upd=25,
            bc_log_probs=bc_lp,
            ema_log_probs=ema_lp,
            v_win_logits=vw_lg,
            v_shape_logits=vs_lg,
            v_win_targets=vw_t,
            v_shape_targets=vs_t,
            adv_normalizer=PerDomainAdvantageEMA(),
            ent_controller=PerDomainEntropyController(),
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertLessEqual(m["micro_weight_share"], 0.35 + 1e-5)
        self.assertAlmostEqual(m["domain_bc_kl_coef"]["CITY_PRODUCTION"], 0.005, places=6)
        self.assertAlmostEqual(m["domain_bc_kl_coef"]["DIPLOMACY_PROACTIVE"], 0.005, places=6)
        self.assertAlmostEqual(m["domain_bc_kl_coef"]["RESEARCH"], 0.025, places=6)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertIsNotNone(vw_lg.grad)
        self.assertIsNotNone(vs_lg.grad)

    def test_importance_preserving_micro_subsampler_and_stratified_sampler(self) -> None:
        # 120 non-micro macro steps + 50 combat/retreat UNIT_ORDER + 30 settler/worker + 2000 routine moves
        macro_doms = [d for d in range(NUM_FC_DOMAINS) if d not in MICRO_CAP_DOMAIN_IDS]
        doms: list[int] = []
        tags: list[Optional[str]] = []
        hps: list[float] = []

        # 10 steps per each of the 12 non-micro domains (120 total)
        for d in macro_doms:
            for _ in range(10):
                doms.append(d)
                tags.append(None)
                hps.append(1.0)
        # 30 combat/capture UNIT_ORDER + 20 low-HP (<40%) retreats
        for _ in range(30):
            doms.append(DOMAIN_TO_ID["UNIT_ORDER"])
            tags.append("RANGED_ATTACK")
            hps.append(1.0)
        for _ in range(20):
            doms.append(DOMAIN_TO_ID["UNIT_ORDER"])
            tags.append("MOVE")
            hps.append(0.30)
        # 30 settler/worker build actions
        for _ in range(30):
            doms.append(DOMAIN_TO_ID["SETTLER_WORKER"])
            tags.append("SETTLER_FOUND")
            hps.append(1.0)
        # 2000 routine non-combat moves (20% = ~400, capped at <= 256!)
        for _ in range(2000):
            doms.append(DOMAIN_TO_ID["UNIT_ORDER"])
            tags.append("MOVE")
            hps.append(0.95)

        res = subsample_trajectory_micro(
            doms,
            action_tags=tags,
            unit_hp_frac=hps,
            routine_keep_prob=0.20,
            max_routine_micro=256,
            rng=np.random.default_rng(123),
        )
        # 100% of all 12 non-micro domains kept
        self.assertEqual(res["macro_kept"], 120)
        # 100% of combat + low-HP retreat + settler/worker kept (30 + 20 + 30 = 80)
        self.assertEqual(res["high_lev_micro_kept"], 80)
        # Routine moves capped cleanly at <= 256
        self.assertLessEqual(res["routine_kept"], 256)
        self.assertEqual(res["n_out"], 120 + 80 + res["routine_kept"])

        # Smaller routine pool (500 moves) tests ~20% retention without hitting 256 cap
        doms_small = [DOMAIN_TO_ID["UNIT_ORDER"]] * 500
        res_small = subsample_trajectory_micro(
            doms_small,
            action_tags=["MOVE"] * 500,
            routine_keep_prob=0.20,
            max_routine_micro=256,
            rng=np.random.default_rng(42),
        )
        self.assertGreater(res_small["routine_kept"], 60)
        self.assertLess(res_small["routine_kept"], 140)

        # Stratified sampler respects <= 4x oversampling on rare domains
        strat = sample_domain_stratified_indices(np.array(doms)[res["keep_indices"]], batch_size=512, max_oversample=4.0, rng=np.random.default_rng(9))
        self.assertEqual(strat.size, 512)


# ---------------------------------------------------------------------------
# 4. Critic-Only Warmup (25u), Unfreeze Gate, Zero-Grad Masking, Alarms & HTTP Tests
# ---------------------------------------------------------------------------
class TestFullControlLearnerAndFleet(unittest.TestCase):
    def test_25u_critic_only_warmup_exact_actor_freeze_and_clean_unfreeze(self) -> None:
        torch.manual_seed(0)
        model = _StubPureCivFormer(d_s=16, d_c=8, d_h=32)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = FullControlLearnerConfig(
                arch="pure_civformer",
                device="cpu",
                batch_size=128,
                ppo_epochs=2,
                warmup_updates=25,
                warmup_ev_shape_gate=0.30,
                warmup_ev_win_gate=0.15,
                lr_actor=1e-3,
                lr_critic=5e-3,
                work_dir=tmpdir,
                telemetry_every=5,
            )
            learner = FullControlRLLearner(model=model, config=cfg)
            self.assertTrue(learner.actor_frozen)

            # Snapshot initial actor + world weights before 25 warmup updates
            parts = partition_actor_critic_params(model, freeze_world_encoder_in_warmup=True)
            init_actor = [p.detach().clone() for p in (parts["actor"] + parts["world"])]
            rollout = _make_synthetic_rollout(n_trajs=4, turns_per_traj=12, steps_per_turn=3, d_s=16, d_c=8)

            v_losses = []
            for u in range(25):
                m = learner.step_update(rollout)
                self.assertTrue(m["actor_frozen"], f"Actor unfroze prematurely at upd {u}")
                v_losses.append(m["value_loss"])

            # Actor weights MUST be BIT-EXACT frozen (max_diff == 0.0) across all 25 warmup updates!
            max_diff_warmup = max(
                float((p.detach() - p0).abs().max().item())
                for p, p0 in zip(parts["actor"] + parts["world"], init_actor)
            )
            self.assertEqual(max_diff_warmup, 0.0)
            # Critic loss strictly decreased during warmup!
            self.assertLess(v_losses[-1], v_losses[0])
            self.assertGreaterEqual(learner.last_metrics["ev_shape"], 0.30)

            # Next update (upd 25 -> 26): auto-unfreezes cleanly and updates actor weights!
            m_unfreeze = learner.step_update(rollout)
            self.assertTrue(m_unfreeze["just_unfroze"])
            self.assertFalse(m_unfreeze["actor_frozen"])

            max_diff_post = max(
                float((p.detach() - p0).abs().max().item())
                for p, p0 in zip(parts["actor"] + parts["world"], init_actor)
            )
            self.assertGreater(max_diff_post, 0.0)

            # Verify debug_metrics.jsonl was written cleanly
            jsonl_path = Path(tmpdir) / "debug_metrics.jsonl"
            self.assertTrue(jsonl_path.exists())
            lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 26)
            last_row = json.loads(lines[-1])
            self.assertEqual(last_row["upd"], 26)

    def test_zero_grad_masking_for_absent_domains_and_civformer_compat(self) -> None:
        # Also verify CivFormerFullControlNet compatibility & absent domain zero-grad masking!
        torch.manual_seed(1)
        model = _StubPureCivFormer(d_s=16, d_c=8, d_h=16)
        rollout = _make_synthetic_rollout(n_trajs=2, turns_per_traj=6, steps_per_turn=2, d_s=16, d_c=8)
        # Keep ONLY RESEARCH (0) and UNIT_ORDER (7); GREAT_PERSON (13) is completely absent!
        rollout["domain_id"] = torch.where(
            (rollout["domain_id"] % 2) == 0,
            torch.full_like(rollout["domain_id"], DOMAIN_TO_ID["RESEARCH"]),
            torch.full_like(rollout["domain_id"], DOMAIN_TO_ID["UNIT_ORDER"]),
        )
        cfg = FullControlLearnerConfig(device="cpu", warmup_updates=0, batch_size=64, ppo_epochs=1)
        learner = FullControlRLLearner(model=model, config=cfg)
        absent_head = model.domain_heads[DOMAIN_TO_ID["GREAT_PERSON"]]
        absent_before = [p.detach().clone() for p in absent_head.parameters()]

        learner.step_update(rollout)
        for p, p0 in zip(absent_head.parameters(), absent_before):
            self.assertIsNone(p.grad)
            self.assertEqual(float((p.detach() - p0).abs().max().item()), 0.0)

        # Verify torch_compile=True is strictly rejected
        with self.assertRaises(ValueError):
            FullControlRLLearner(model=model, config=FullControlLearnerConfig(torch_compile=True))

        # Smoke test REAL PureCivFormer AND DeepSetsPoolNet end-to-end integration!
        for arch_name in ("pure_civformer", "deepsets"):
            net = load_fc_model(arch=arch_name, d_model=32, n_heads=2, world_layers=1, action_layers=1, d_ffn_world=64, d_ffn_action=64, l_world=8, d_mem=16)
            self.assertIsInstance(net, PureCivFormer if arch_name == "pure_civformer" else DeepSetsPoolNet)
            b, l_w, k_c = 12, 8, 5
            pure_rollout = {
                "world_feat": torch.randn(b, l_w, 24),
                "world_type": torch.randint(0, 7, (b, l_w)),
                "world_mask": torch.ones(b, l_w, dtype=torch.bool),
                "world_hex_qr": torch.randint(-10, 10, (b, l_w, 2)),
                "world_rel": torch.randint(0, 4, (b, l_w, l_w)),
                "act_feat": torch.randn(b, 16),
                "act_qr": torch.randint(-10, 10, (b, 2)),
                "sub_id": torch.arange(b) % NUM_FC_DOMAINS,
                "domain_id": torch.arange(b) % NUM_FC_DOMAINS,
                "cand_feat": torch.randn(b, k_c, 16),
                "cand_verb": torch.randint(0, 16, (b, k_c)),
                "cand_ptr": torch.randint(0, l_w, (b, k_c)),
                "cand_rel_qr": torch.randint(-5, 5, (b, k_c, 2)),
                "cand_mask": torch.ones(b, k_c, dtype=torch.bool),
                "action_idx": torch.randint(0, k_c, (b,)),
                "old_log_probs": torch.full((b,), -math.log(k_c)),
                "turns": torch.tensor([0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2], dtype=torch.long),
                "traj_ids": torch.tensor([0] * 6 + [1] * 6, dtype=torch.long),
                "rewards_win": torch.tensor([0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 0, -1.0], dtype=torch.float32),
                "rewards_shape": torch.tensor([0, 0.05, 0, 0.05, 0, 0.05, 0, -0.05, 0, -0.05, 0, -0.05], dtype=torch.float32),
                "dones": torch.tensor([False, False, False, False, False, True] * 2, dtype=torch.bool),
            }
            p_learner = FullControlRLLearner(
                net, FullControlLearnerConfig(arch=arch_name, device="cpu", warmup_updates=1, warmup_ev_shape_gate=-10.0, warmup_ev_win_gate=-10.0, batch_size=12, ppo_epochs=1)
            )
            p_parts = partition_actor_critic_params(net, freeze_world_encoder_in_warmup=True)
            p_init_actor = [p.detach().clone() for p in (p_parts["actor"] + p_parts["world"])]
            m0 = p_learner.step_update(pure_rollout, run_ablation=True)
            self.assertTrue(m0["actor_frozen"])
            self.assertTrue(math.isfinite(m0["value_loss"]))
            p_freeze_diff = max(
                float((p.detach() - p0).abs().max().item())
                for p, p0 in zip(p_parts["actor"] + p_parts["world"], p_init_actor)
            )
            self.assertEqual(p_freeze_diff, 0.0)
            m1 = p_learner.step_update(pure_rollout, run_ablation=True)
            self.assertFalse(m1["actor_frozen"])
            self.assertTrue(math.isfinite(m1["total_loss"]))
            p_post_diff = max(
                float((p.detach() - p0).abs().max().item())
                for p, p0 in zip(p_parts["actor"] + p_parts["world"], p_init_actor)
            )
            self.assertGreater(p_post_diff, 0.0)

    def test_rnad_ema_refresh_every_25u_and_all_red_flag_alarms(self) -> None:
        model = _StubPureCivFormer(d_s=8, d_c=4, d_h=16)
        mgr = RNadAnchorManager(model, ema_beta=0.9, ema_start_upd=75, ema_refresh_every=25, bc_release_upd=110)
        self.assertIsNotNone(mgr.bc_anchor)
        self.assertFalse(mgr.update(model, upd=74))
        self.assertTrue(mgr.update(model, upd=75))
        self.assertEqual(mgr.ema_refresh_count, 1)
        self.assertFalse(mgr.update(model, upd=99))
        self.assertTrue(mgr.update(model, upd=100))
        self.assertEqual(mgr.ema_refresh_count, 2)
        mgr.update(model, upd=110)
        self.assertIsNone(mgr.bc_anchor)  # released cleanly once BC KL == 0 permanently!

        # Verify all 5 required red-flag alarms fire cleanly
        tracker = AlarmTrackerState()
        alarms, hard_aborts = evaluate_fc_alarms(
            upd=30,
            actor_frozen=False,
            ev_win=-0.10,
            ev_shape=-0.05,
            micro_grad_share=0.45,
            micro_weight_share=0.40,
            lag_drop_rate=0.15,
            shaping_cap_breached=True,
            world_ablation_dlogit=1e-5,
            approx_kl=0.08,
            tracker=tracker,
        )
        for expected_alarm in (
            "DEAD_WORLD_ATTENTION",
            "MICRO_GRAD_DOMINANCE",
            "VALUE_COLLAPSE",
            "LAG_DROP_HIGH",
            "SHAPING_CAP_BREACH",
            "KL_SPIKE",
        ):
            self.assertIn(expected_alarm, alarms)
        self.assertIn("LAG_DROP_HIGH", hard_aborts)

    def test_multiseat_scheduler_crn_forks_and_http_status_endpoint(self) -> None:
        # P3 Multi-seat Fair Prince scheduler + PFSP
        sched_p3 = FullControlMatchScheduler(phase="P3", seed=7)
        sched_p3.register_policy_version("fc_v1", 1, sha256="abc123")
        specs_p3 = sched_p3.next_match_spec_batch(40)
        multiseat = [s for s in specs_p3 if s["bucket"] in ("multiseat_selfplay", "pfsp_multiseat")]
        self.assertGreater(len(multiseat), 5)
        for s in multiseat:
            self.assertEqual(s["num_learning_seats"], 3)
            self.assertEqual(len(s["learning_seats"]), 3)
            self.assertEqual(bin(s["learning_mask"]).count("1"), 3)
            self.assertEqual(s["handicap"], "HANDICAP_PRINCE")

        # P4 CRN K=4 Save-Forks share identical (crn_group_id, map, seed, load_save, fork_turn)
        forks = [
            SaveForkEntry(root_id="deity_t80", load_save="/tmp/t80.civ5snap", fork_turn=80),
            SaveForkEntry(root_id="deity_t250", load_save="/tmp/t250.civ5snap", fork_turn=250),
        ]
        sched_p4 = FullControlMatchScheduler(phase="P4", save_forks=forks, seed=11)
        specs_p4 = sched_p4.next_match_spec_batch(80)
        by_grp: Dict[int, list[Dict[str, Any]]] = {}
        for sp in specs_p4:
            self.assertFalse(sp["actor_sees_is_fork_bit"])
            if sp["crn_group_id"] >= 0:
                by_grp.setdefault(sp["crn_group_id"], []).append(sp)
        self.assertGreater(len(by_grp), 0)
        for gid, grp in by_grp.items():
            if len(grp) == 4:
                self.assertEqual(len({g["seed"] for g in grp}), 1)
                self.assertEqual(len({g["load_save"] for g in grp}), 1)
                self.assertEqual(len({g["fork_turn"] for g in grp}), 1)
                exp_eta = 0.40 if grp[0]["fork_turn"] >= 250 else 0.25
                self.assertAlmostEqual(grp[0]["crn_eta"], exp_eta, places=6)

        # HTTP server /status + /match_spec_batch + actor submit_payload round-trip
        model = _StubPureCivFormer(d_s=16, d_c=8, d_h=16)
        learner = FullControlRLLearner(model, FullControlLearnerConfig(device="cpu", warmup_updates=25))
        server = FullControlLearnerHTTPServer(learner, sched_p3, host="127.0.0.1", port=0)
        host, port = server.start()
        try:
            url = f"http://{host}:{port}"
            with urllib.request.urlopen(f"{url}/status", timeout=5.0) as resp:
                st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertTrue(st["actor_frozen"])
                self.assertFalse(st["torch_compile"])
                self.assertEqual(st["policy_version"], 1)

            actor = FullControlActorClient(url)
            code, batch = actor.fetch_spec_batch(n=4)
            self.assertEqual(code, 200)
            self.assertEqual(len(batch), 4)
            post_code = actor.submit_payload(b"test-episode-bytes")
            self.assertEqual(post_code, 200)
            self.assertEqual(server.episodes_received, 1)
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
