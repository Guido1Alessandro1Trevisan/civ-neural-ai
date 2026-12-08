#!/usr/bin/env python3
"""Unit & integration tests for RL Methodology & Credit-Assignment Fixes.

Covers:
  1. Per-turn GAE(lambda) with long-horizon gamma=0.9985, variable-turn trajectories,
     and multi-decision-per-turn broadcasting (`rl_methodology_fixes.py`).
  2. Reference-normalized CF-DPO loss proving raw log_pi has log(1/K) branching bias
     while reference-normalized CF-DPO is strictly invariant to action count K.
  3. Exact behavior old_logp + V-trace rho_bar truncation + reference-normalized CF-DPO
     + `--anchor-mode moving_prev` trust-region wiring in `scripts/fc_gpu_batch_triage.py`.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
_SCRIPTS_ROOT = _PROJECT_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_WORLD_IN,
    L_WORLD,
    N_VERBS,
    PureCivFormer,
    export_cvfc_binary,
)
from civ_ai.civ5.training.rl_methodology_fixes import (  # noqa: E402
    DEFAULT_CF_DPO_BETA,
    DEFAULT_CF_DPO_MARGIN,
    DEFAULT_GAE_LAMBDA,
    DEFAULT_GAMMA_TURN,
    broadcast_turn_to_decisions,
    compute_clipped_is_ratio,
    compute_decision_level_turn_gae,
    compute_ref_normalized_cf_dpo_loss,
    compute_turn_gae,
    resolve_trust_region_anchor,
)


# ============================================================================
# 1. Per-Turn GAE(lambda) with Long-Horizon Gamma Tests
# ============================================================================

def test_turn_gae_long_horizon_credit_turn1_retention() -> None:
    """Turn-1 opening retains 0.9985^320 = 61.9% of terminal win credit vs 0.992^320 = 7.7%."""
    t_steps = 321  # Turn 0 .. Turn 320 (320 turn transitions to terminal win)
    rewards = np.zeros((t_steps,), dtype=np.float64)
    rewards[-1] = 1.0
    values = np.zeros((t_steps,), dtype=np.float64)
    dones = np.zeros((t_steps,), dtype=np.bool_)
    dones[-1] = True

    # Pure discounted return propagation (lam=1.0)
    adv_long, ret_long = compute_turn_gae(
        rewards, values, dones, gamma=DEFAULT_GAMMA_TURN, lam=1.0, normalize=False
    )
    adv_short, ret_short = compute_turn_gae(
        rewards, values, dones, gamma=0.992, lam=1.0, normalize=False
    )

    expected_long = 0.9985 ** 320  # 0.61855... (61.9%)
    expected_short = 0.992 ** 320  # 0.07651... (7.7%)
    assert abs(float(ret_long[0]) - expected_long) < 1e-6
    assert abs(float(adv_long[0]) - expected_long) < 1e-6
    assert abs(float(ret_short[0]) - expected_short) < 1e-6
    assert float(ret_long[0]) > 0.618
    assert float(ret_short[0]) < 0.077
    assert float(ret_long[0]) / float(ret_short[0]) > 8.0

    # With lam=0.95 and a partially trained critic V_t = 0.5 * gamma^(320 - t),
    # returns MUST still carry the full long-horizon gamma^320 credit back to Turn 0!
    turns = np.arange(t_steps, dtype=np.float64)
    half_critic = 0.5 * (DEFAULT_GAMMA_TURN ** (320.0 - turns))
    adv_gae, ret_gae = compute_turn_gae(
        rewards, half_critic, dones, gamma=DEFAULT_GAMMA_TURN, lam=DEFAULT_GAE_LAMBDA, normalize=False
    )
    assert float(ret_gae[0]) >= float(half_critic[0])  # Critic target >= 0.5 * 61.9%
    assert float(adv_gae[-1]) == pytest.approx(0.5, abs=1e-6)
    assert float(ret_gae[-1]) == pytest.approx(1.0, abs=1e-6)


def test_turn_gae_variable_length_episodes_zero_leakage_and_truncation() -> None:
    """Variable-turn concatenated episodes must never leak terminal credit across boundaries."""
    # Episode A: 4 turns, terminal loss (-1.0)
    # Episode B: 10 turns, terminal win (+1.0)
    r_a = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    v_a = np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float64)
    d_a = np.array([False, False, False, True], dtype=np.bool_)

    r_b = np.array([0.0] * 9 + [1.0], dtype=np.float64)
    v_b = np.full((10,), -0.2, dtype=np.float64)
    d_b = np.array([False] * 9 + [True], dtype=np.bool_)

    adv_a_solo, ret_a_solo = compute_turn_gae(r_a, v_a, d_a, gamma=0.9985, lam=0.95, normalize=False)
    adv_b_solo, ret_b_solo = compute_turn_gae(r_b, v_b, d_b, gamma=0.9985, lam=0.95, normalize=False)

    adv_cat, ret_cat = compute_turn_gae(
        np.concatenate([r_a, r_b]),
        np.concatenate([v_a, v_b]),
        np.concatenate([d_a, d_b]),
        gamma=0.9985,
        lam=0.95,
        normalize=False,
    )
    np.testing.assert_allclose(adv_cat[:4], adv_a_solo, atol=1e-12)
    np.testing.assert_allclose(ret_cat[:4], ret_a_solo, atol=1e-12)
    np.testing.assert_allclose(adv_cat[4:], adv_b_solo, atol=1e-12)
    np.testing.assert_allclose(ret_cat[4:], ret_b_solo, atol=1e-12)

    # Truncated episode boundary (done=False, episode_id changes, next_values provides bootstrap)
    rewards = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    values = np.array([0.2, 0.3, 0.1, 0.4], dtype=np.float64)
    dones = np.array([False, False, False, True], dtype=np.bool_)
    ep_ids = np.array([10, 10, 20, 20], dtype=np.int64)
    next_vals = np.array([0.3, 0.8, 0.4, 0.0], dtype=np.float64)  # ep 10 bootstraps at 0.8

    adv_tr, ret_tr = compute_turn_gae(
        rewards, values, dones, gamma=0.9985, lam=0.95, normalize=False,
        next_values=next_vals, episode_ids=ep_ids,
    )
    # Step 1 (last step of truncated ep 10) must bootstrap from 0.8 and NOT leak ep 20's +1.0!
    expected_delta_1 = 0.0 + 0.9985 * 0.8 - 0.3
    assert float(adv_tr[1]) == pytest.approx(expected_delta_1, abs=1e-9)
    assert float(ret_tr[1]) == pytest.approx(0.9985 * 0.8, abs=1e-9)


def test_turn_gae_multi_decision_broadcast_and_normalization_torch_numpy_parity() -> None:
    """Multi-decision-per-turn broadcast gives every decision in Turn t exact Turn-t credit."""
    # 3 turns: Turn 0 has 2 decisions, Turn 1 has 25 micro-decisions, Turn 2 has 1 terminal win decision
    dec_turns = np.array([0] * 2 + [1] * 25 + [2], dtype=np.int64)
    dec_rewards = np.zeros_like(dec_turns, dtype=np.float32)
    dec_rewards[-1] = 1.0
    dec_values = np.zeros_like(dec_turns, dtype=np.float32)
    dec_dones = np.zeros_like(dec_turns, dtype=np.bool_)
    dec_dones[-1] = True

    adv_dec, ret_dec = compute_decision_level_turn_gae(
        dec_rewards, dec_values, dec_turns, dec_dones,
        gamma=0.9985, lam=1.0, normalize=False,
    )
    # Turn 0 decisions MUST get gamma^2 (2 turn steps!), NOT gamma^27 (27 micro-decisions)!
    assert adv_dec.shape == (28,)
    assert ret_dec.shape == (28,)
    np.testing.assert_allclose(ret_dec[:2], 0.9985 ** 2, atol=1e-6)
    np.testing.assert_allclose(ret_dec[2:27], 0.9985 ** 1, atol=1e-6)
    np.testing.assert_allclose(ret_dec[27:], 1.0, atol=1e-6)

    # Normalized advantages must have mean ~0, std ~1 while returns stay UNNORMALIZED
    adv_norm, ret_unnorm = compute_turn_gae(
        torch.tensor([0.0, 0.0, 1.0]),
        torch.tensor([0.1, 0.2, 0.3]),
        torch.tensor([False, False, True]),
        gamma=0.9985,
        lam=0.95,
        normalize=True,
        decision_turn_indices=torch.tensor([0, 0, 1, 1, 1, 2]),
    )
    assert isinstance(adv_norm, torch.Tensor)
    assert isinstance(ret_unnorm, torch.Tensor)
    assert adv_norm.shape == (6,)
    assert abs(float(adv_norm.mean().item())) < 1e-5
    assert abs(float(adv_norm.std(unbiased=False).item()) - 1.0) < 1e-4
    # Returns are unnormalized and identical for all decisions sharing a turn
    assert float(ret_unnorm[5].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(ret_unnorm[2].item()) == pytest.approx(float(ret_unnorm[4].item()), abs=1e-6)
    assert float(ret_unnorm[0].item()) == pytest.approx(float(ret_unnorm[1].item()), abs=1e-6)

    # Out-of-bounds broadcast guard
    with pytest.raises(ValueError, match="out of bounds"):
        broadcast_turn_to_decisions(np.array([1.0, 2.0]), np.array([0, 2]))


# ============================================================================
# 2. Reference-Normalized CF-DPO Loss: Proof of K-Invariance vs Raw log_pi Bias
# ============================================================================

def test_ref_normalized_cf_dpo_strictly_invariant_to_action_count_K_while_raw_logp_is_biased() -> None:
    """Prove mathematically: raw log_pi is biased by log(1/K) across states, CF-DPO is strictly K-invariant."""
    outcomes = torch.tensor([1.0, 0.0], dtype=torch.float32)
    group_ids = torch.tensor([7, 7], dtype=torch.long)

    # Case A: Winner state has K_w = 20 legal actions, Loser state has K_l = 2 legal actions
    # Case B: Winner state has K_w = 2 legal actions,  Loser state has K_l = 20 legal actions
    # Both pi and pi_ref are uniform over legal actions (so policy has ZERO preference shift!)
    k_a = torch.tensor([20, 2], dtype=torch.long)
    k_b = torch.tensor([2, 20], dtype=torch.long)

    cur_a_raw = torch.log(1.0 / k_a.float()).requires_grad_(True)
    cur_b_raw = torch.log(1.0 / k_b.float()).requires_grad_(True)

    # Raw log_pi pairwise Bradley-Terry loss: softplus(-(log pi(a_w|s_w) - log pi(a_l|s_l)))
    raw_diff_a = cur_a_raw[0] - cur_a_raw[1]  # log(1/20) - log(1/2) = -log(10) = -2.3026!
    raw_diff_b = cur_b_raw[0] - cur_b_raw[1]  # log(1/2) - log(1/20) = +log(10) = +2.3026!
    assert float(raw_diff_a.item()) == pytest.approx(-math.log(10.0), abs=1e-5)
    assert float(raw_diff_b.item()) == pytest.approx(+math.log(10.0), abs=1e-5)

    raw_loss_a = F.softplus(-0.25 * raw_diff_a)
    raw_loss_b = F.softplus(-0.25 * raw_diff_b)
    raw_loss_a.backward()
    raw_loss_b.backward()
    # Raw log_pi loss & gradient magnitudes are heavily distorted by K_w vs K_l!
    assert float(raw_loss_a.item()) > float(raw_loss_b.item()) + 0.5
    assert abs(float(cur_a_raw.grad[0].item())) > 1.5 * abs(float(cur_b_raw.grad[0].item()))

    # Now test Reference-Normalized CF-DPO on the EXACT same states (pi == pi_ref, differing K)!
    ref_a = torch.log(1.0 / k_a.float())
    ref_b = torch.log(1.0 / k_b.float())
    cur_a = ref_a.clone().detach().requires_grad_(True)
    cur_b = ref_b.clone().detach().requires_grad_(True)

    dpo_a = compute_ref_normalized_cf_dpo_loss(
        cur_a, ref_a, group_ids, outcomes, beta=DEFAULT_CF_DPO_BETA, margin=DEFAULT_CF_DPO_MARGIN, action_counts=k_a
    )
    dpo_b = compute_ref_normalized_cf_dpo_loss(
        cur_b, ref_b, group_ids, outcomes, beta=DEFAULT_CF_DPO_BETA, margin=DEFAULT_CF_DPO_MARGIN, action_counts=k_b
    )
    dpo_a.backward()
    dpo_b.backward()

    # Strictly identical loss == log(2) and strictly identical symmetric gradients regardless of K!
    assert float(dpo_a.item()) == pytest.approx(math.log(2.0), abs=1e-6)
    assert float(dpo_b.item()) == pytest.approx(math.log(2.0), abs=1e-6)
    assert abs(float(dpo_a.item()) - float(dpo_b.item())) < 1e-6
    torch.testing.assert_close(cur_a.grad, cur_b.grad, atol=1e-6, rtol=1e-6)
    # Winner grad < 0 (pushes logp up), Loser grad > 0 (pushes logp down)
    assert float(cur_a.grad[0].item()) == pytest.approx(-0.5 * DEFAULT_CF_DPO_BETA, abs=1e-6)
    assert float(cur_a.grad[1].item()) == pytest.approx(+0.5 * DEFAULT_CF_DPO_BETA, abs=1e-6)

    # Non-uniform pi != pi_ref invariance under arbitrary branching-factor scaling m_w=7, m_l=3:
    # Multiplying action space by m shifts BOTH log pi and log pi_ref by -log(m), which cancels exactly!
    base_ref = torch.tensor([-0.8, -1.3], dtype=torch.float32)
    base_shift = torch.tensor([+0.45, -0.25], dtype=torch.float32)
    cur_1 = (base_ref + base_shift).detach().requires_grad_(True)
    loss_1 = compute_ref_normalized_cf_dpo_loss(cur_1, base_ref, group_ids, outcomes, beta=0.25, margin=0.15)
    loss_1.backward()

    k_scale = torch.tensor([math.log(7.0), math.log(3.0)], dtype=torch.float32)
    ref_2 = base_ref - k_scale
    cur_2 = (base_ref + base_shift - k_scale).detach().requires_grad_(True)
    loss_2 = compute_ref_normalized_cf_dpo_loss(cur_2, ref_2, group_ids, outcomes, beta=0.25, margin=0.15)
    loss_2.backward()

    assert float(loss_1.item()) == pytest.approx(float(loss_2.item()), abs=1e-6)
    torch.testing.assert_close(cur_1.grad, cur_2.grad, atol=1e-6, rtol=1e-6)


def test_ref_normalized_cf_dpo_margin_forced_move_mask_and_large_batch() -> None:
    """Verify margin=0.15 filtering, K<2 forced-move masking, 2D parity, and N>1024 chunking."""
    # Outcome gap 0.10 <= margin 0.15 -> exact 0.0 loss & 0.0 grad (zero NaN)
    cur = torch.tensor([-1.0, -2.0], requires_grad=True)
    ref = torch.tensor([-1.5, -1.5])
    gid = torch.tensor([1, 1])
    out = torch.tensor([0.50, 0.40])
    loss_m = compute_ref_normalized_cf_dpo_loss(cur, ref, gid, out, beta=0.25, margin=0.15)
    loss_m.backward()
    assert float(loss_m.item()) == 0.0
    assert torch.isfinite(cur.grad).all()
    assert float(cur.grad.abs().max().item()) == 0.0

    # Forced single-action move (action_counts=1) must be excluded cleanly
    cur2 = torch.tensor([0.0, -1.2], requires_grad=True)
    ref2 = torch.tensor([0.0, -1.0])
    out2 = torch.tensor([1.0, 0.0])
    loss_k1 = compute_ref_normalized_cf_dpo_loss(
        cur2, ref2, gid, out2, beta=0.25, margin=0.15, action_counts=torch.tensor([1, 4])
    )
    loss_k1.backward()
    assert float(loss_k1.item()) == 0.0
    assert float(cur2.grad.abs().max().item()) == 0.0

    # 2D (G, B) parity with 1D grouped path
    torch.manual_seed(0)
    cur_2d = torch.randn(4, 3, requires_grad=True)
    ref_2d = torch.randn(4, 3)
    out_2d = torch.tensor([[1.0, 0.2, -0.5], [0.8, 0.1, 0.0], [2.0, 0.5, -1.0], [0.3, 0.3, 0.3]])
    l_2d = compute_ref_normalized_cf_dpo_loss(cur_2d, ref_2d, None, out_2d, beta=0.25, margin=0.15)

    gid_1d = torch.arange(4).repeat_interleave(3)
    l_1d = compute_ref_normalized_cf_dpo_loss(
        cur_2d.reshape(-1), ref_2d.reshape(-1), gid_1d, out_2d.reshape(-1), beta=0.25, margin=0.15
    )
    assert float(l_2d.item()) == pytest.approx(float(l_1d.item()), abs=1e-6)

    # Large batch N=1300 exercises contiguous chunking cleanly
    n_big = 1300
    cur_big = torch.randn(n_big, requires_grad=True)
    ref_big = torch.randn(n_big)
    gid_big = torch.arange(n_big) // 4
    out_big = torch.randn(n_big)
    k_big = torch.full((n_big,), 5, dtype=torch.long)
    l_big = compute_ref_normalized_cf_dpo_loss(cur_big, ref_big, gid_big, out_big, action_counts=k_big)
    l_big.backward()
    assert math.isfinite(float(l_big.item())) and float(l_big.item()) > 0.0
    assert torch.isfinite(cur_big.grad).all()


# ============================================================================
# 3. Exact Behavior old_logp + V-Trace rho_bar + Moving pi_{k-1} Anchor Tests
# ============================================================================

def test_clipped_is_ratio_and_vtrace_truncation() -> None:
    """Verify exact exp(cur_logp - old_logp) and V-trace rho_bar truncation."""
    cur_lp = torch.tensor([-0.5, -1.0, -2.0], dtype=torch.float32)
    old_lp = torch.tensor([-1.5, -1.0, -0.5], dtype=torch.float32)
    out = compute_clipped_is_ratio(cur_lp, old_lp, clip_eps=0.15, rho_bar=1.2)

    expected_ratio = torch.exp(cur_lp - old_lp)  # [e^1=2.718, 1.0, e^-1.5=0.223]
    torch.testing.assert_close(out["ratio"], expected_ratio, atol=1e-6, rtol=1e-6)
    # V-trace truncates 2.718 -> 1.2, leaves 1.0 and 0.223 intact
    torch.testing.assert_close(
        out["vtrace_rho"],
        torch.tensor([1.2, 1.0, float(expected_ratio[2].item())]),
        atol=1e-6,
        rtol=1e-6,
    )
    # Clipped ratio further clips to [0.85, 1.15]
    torch.testing.assert_close(
        out["clipped_ratio"],
        torch.tensor([1.15, 1.0, 0.85]),
        atol=1e-6,
        rtol=1e-6,
    )


def test_resolve_trust_region_anchor_modes(tmp_path: Path) -> None:
    """Verify frozen_ref pins to ref_cvfc while moving_prev moves with pi_{k-1} (init_cvfc/prev_cvfc)."""
    arm_d = tmp_path / "arm_d.cvfc"
    wave1 = tmp_path / "wave1.cvfc"
    prev_explicit = tmp_path / "wave0.cvfc"

    f_info = resolve_trust_region_anchor("frozen_ref", init_cvfc=wave1, ref_cvfc=arm_d)
    assert f_info["anchor_mode"] == "frozen_ref"
    assert f_info["effective_anchor_path"] == arm_d
    assert f_info["same_anchor_as_init"] is False

    m_info = resolve_trust_region_anchor("moving_prev", init_cvfc=wave1, ref_cvfc=arm_d)
    assert m_info["anchor_mode"] == "moving_prev"
    assert m_info["effective_anchor_path"] == wave1
    assert m_info["same_anchor_as_init"] is True

    m_exp = resolve_trust_region_anchor("moving_prev", init_cvfc=wave1, ref_cvfc=arm_d, prev_cvfc=prev_explicit)
    assert m_exp["effective_anchor_path"] == prev_explicit
    assert m_exp["same_anchor_as_init"] is False


def _pack_world_rel_2bit(world_rel: np.ndarray) -> np.ndarray:
    n = int(world_rel.shape[0])
    flat = (world_rel.reshape(n, -1).astype(np.uint8) & 0x03).reshape(n, 1024, 4)
    return (flat[:, :, 0] | (flat[:, :, 1] << 2) | (flat[:, :, 2] << 4) | (flat[:, :, 3] << 6)).astype(np.uint8)


def _make_tiny_model(seed: int = 0) -> PureCivFormer:
    torch.manual_seed(seed)
    return PureCivFormer(
        d_model=32,
        n_heads=2,
        world_layers=1,
        action_layers=1,
        d_ffn_world=64,
        d_ffn_action=64,
    )


def _make_synthetic_batch(
    path: Path,
    *,
    n_maps: int = 4,
    samples_per_map: int = 6,
    include_old_logp: bool = True,
    old_logp_val: float = -1.75,
    rng_seed: int = 13,
) -> Path:
    rng = np.random.default_rng(rng_seed)
    n = n_maps * samples_per_map
    k_cands = 4
    wf = rng.uniform(-0.5, 0.5, size=(n, L_WORLD, D_WORLD_IN)).astype(np.float16)
    wt = np.zeros((n, L_WORLD), dtype=np.uint8)
    wt[:, 1] = 1
    wt[:, 2] = 2
    wt[:, 3:12] = 3
    wm = np.zeros((n, L_WORLD), dtype=np.bool_)
    wm[:, :12] = True
    wqr = np.full((n, L_WORLD, 2), -1, dtype=np.int16)
    wqr[:, 3:12, :] = rng.integers(0, 20, size=(n, 9, 2), dtype=np.int16)
    wrel_p = _pack_world_rel_2bit(rng.integers(0, 4, size=(n, L_WORLD, L_WORLD), dtype=np.uint8))
    mp = rng.uniform(-0.2, 0.2, size=(n, D_MEM)).astype(np.float16)
    af = rng.uniform(-0.5, 0.5, size=(n, D_ACT_IN)).astype(np.float16)
    aqr = rng.integers(0, 20, size=(n, 2), dtype=np.int16)
    sid = np.array([i % 4 for i in range(n)], dtype=np.uint8)
    cf = rng.uniform(-0.5, 0.5, size=(n, k_cands, D_CAND_IN)).astype(np.float16)
    cv = rng.integers(0, N_VERBS, size=(n, k_cands), dtype=np.uint8)
    cp = np.full((n, k_cands), -1, dtype=np.int8)
    cr = rng.integers(-3, 4, size=(n, k_cands, 2), dtype=np.int16)
    cm = np.ones((n, k_cands), dtype=np.bool_)
    # Vary action count K across winner vs loser rows (K=4 vs K=2)!
    for i in range(n):
        if i % 2 == 1:
            cm[i, 2:] = False

    chosen = np.array([0 if (i % 2 == 0) else 1 for i in range(n)], dtype=np.int16)
    returns = np.array([0.8 if (i % 2 == 0) else -0.7 for i in range(n)], dtype=np.float32)
    cf_scores = np.array([1.2 if (i % 2 == 0) else -0.8 for i in range(n)], dtype=np.float32)
    seeds = np.array([1000 + (i // samples_per_map) for i in range(n)], dtype=np.int32)
    cf_gid = np.array([seeds[i] * 100 + ((i % samples_per_map) // 2) for i in range(n)], dtype=np.int64)
    turns = np.array([40 + ((i % samples_per_map) // 2) * 10 for i in range(n)], dtype=np.int16)
    diff_ids = np.zeros((n,), dtype=np.uint8)
    wf[:, 0, 15] = np.float16(0.0)  # peaceful states

    payload: Dict[str, np.ndarray] = dict(
        world_feat=wf,
        world_type=wt,
        world_mask=wm,
        world_hex_qr=wqr,
        world_rel_packed=wrel_p,
        mem_prev=mp,
        act_feat=af,
        act_qr=aqr,
        sub_id=sid,
        cand_feat=cf,
        cand_verb=cv,
        cand_ptr=cp,
        cand_rel_qr=cr,
        cand_mask=cm,
        chosen_idx=chosen,
        returns=returns,
        cf_score=cf_scores,
        cf_group_id=cf_gid,
        map_w=np.full((n,), 66, dtype=np.int16),
        seed=seeds,
        map_id=seeds,
        turn=turns,
        diff_id=diff_ids,
    )
    if include_old_logp:
        payload["old_logp"] = np.full((n,), old_logp_val, dtype=np.float32)
    np.savez(path, **payload)
    return path


def test_gpu_batch_triage_exact_behavior_old_logp_and_moving_prev_anchor(tmp_path: Path) -> None:
    """Verify triage uses exact data['old_logp'], V-trace rho_bar, CF-DPO, and --anchor-mode moving_prev."""
    import fc_gpu_batch_triage as triage

    arm_d = _make_tiny_model(seed=10)
    wave1 = _make_tiny_model(seed=20)  # Distinct policy that already moved away from Arm D
    arm_d_path = tmp_path / "arm_d.cvfc"
    wave1_path = tmp_path / "wave1.cvfc"
    export_cvfc_binary(arm_d, arm_d_path)
    export_cvfc_binary(wave1, wave1_path)

    batch_with_lp = _make_synthetic_batch(tmp_path / "with_lp.npz", include_old_logp=True, old_logp_val=-1.75)
    batch_no_lp = _make_synthetic_batch(tmp_path / "no_lp.npz", include_old_logp=False)

    # 1. WarmTensorSplit MUST use exact data['old_logp'] when present, and fallback when absent
    data_with = triage.load_concat_npz_batches([batch_with_lp])
    split_with = triage.WarmTensorSplit(data_with, device=torch.device("cpu"), use_bf16=False)
    split_with.precompute_reference(wave1, wave1, same_ref_as_init=True, batch_size=16)
    assert split_with.old_logp_source == "behavior_npz"
    assert split_with.behavior_old_lp_frac == pytest.approx(1.0)
    assert split_with.init_old_lp is not None
    torch.testing.assert_close(split_with.init_old_lp, torch.full((split_with.N,), -1.75))
    assert split_with.ref_chosen_lp is not None

    data_no = triage.load_concat_npz_batches([batch_no_lp])
    split_no = triage.WarmTensorSplit(data_no, device=torch.device("cpu"), use_bf16=False)
    split_no.precompute_reference(wave1, wave1, same_ref_as_init=True, batch_size=16)
    assert split_no.old_logp_source == "init_model_recomputed"
    assert split_no.behavior_old_lp_frac == 0.0

    # 2. Compare frozen_ref (trapped at Arm D) vs moving_prev (trust region centered on wave1 = pi_{k-1})
    variants = [
        triage.TriageVariant(
            name="ppo_vtrace",
            loss_type="ppo",
            lr=1e-4,
            epochs=2,
            minibatch_size=12,
            cf_rank_coef=0.50,
            cf_dpo_beta=0.25,
            cf_rank_margin=0.15,
            vtrace_rho_bar=1.25,
            moving_anchor_refresh_epochs=1,
            seed=1,
        ),
        triage.TriageVariant(
            name="vtrace_direct",
            loss_type="vtrace",
            lr=1e-4,
            epochs=1,
            minibatch_size=12,
            cf_rank_coef=0.50,
            vtrace_rho_bar=1.0,
            seed=2,
        ),
    ]

    lb_frozen = triage.run_gpu_batch_triage(
        init_cvfc=wave1_path,
        ref_cvfc=arm_d_path,
        anchor_mode="frozen_ref",
        rl_batch_paths=[batch_with_lp],
        out_dir=tmp_path / "out_frozen",
        variants=variants,
        val_frac=0.25,
        gates=triage.TriageGates(max_peaceful_kl=10.0, max_sub_drift_ratio=50.0),
        device="cpu",
        eval_batch_size=16,
    )
    lb_moving = triage.run_gpu_batch_triage(
        init_cvfc=wave1_path,
        ref_cvfc=arm_d_path,
        anchor_mode="moving_prev",
        rl_batch_paths=[batch_with_lp],
        out_dir=tmp_path / "out_moving",
        variants=variants,
        val_frac=0.25,
        gates=triage.TriageGates(max_peaceful_kl=10.0, max_sub_drift_ratio=50.0),
        device="cpu",
        eval_batch_size=16,
    )

    assert lb_frozen["anchor_mode"] == "frozen_ref"
    assert Path(lb_frozen["effective_anchor_cvfc"]).resolve() == arm_d_path.resolve()
    assert lb_frozen["baseline_val_metrics"]["peaceful_preserve_kl"] > 1e-4  # Already far from frozen Arm D!

    assert lb_moving["anchor_mode"] == "moving_prev"
    assert Path(lb_moving["effective_anchor_cvfc"]).resolve() == wave1_path.resolve()
    assert lb_moving["baseline_val_metrics"]["peaceful_preserve_kl"] == pytest.approx(0.0, abs=1e-6)
    assert lb_moving["old_logp_source"] == "behavior_npz"
    assert lb_moving["behavior_old_lp_frac"] == pytest.approx(1.0)

    by_name = {r["variant"]["name"]: r for r in lb_moving["leaderboard"]}
    assert by_name["ppo_vtrace"]["train_stats"]["anchor_mode"] == "moving_prev"
    assert by_name["ppo_vtrace"]["train_stats"]["anchor_refreshes"] == 1
    assert by_name["ppo_vtrace"]["train_stats"]["vtrace_rho_bar"] == 1.25
    assert by_name["vtrace_direct"]["train_stats"]["vtrace_rho_bar"] == 1.0

    # 3. Verify CLI `--anchor-mode moving_prev --vtrace-rho-bar 1.2` works end-to-end
    sweep_json = tmp_path / "sweep_mv.json"
    sweep_json.write_text(
        json.dumps({"variants": [{"name": "cli_mv", "lr": 1e-4, "epochs": 1, "minibatch_size": 12}]}),
        encoding="utf-8",
    )
    out_cli = tmp_path / "out_cli_mv"
    rc = triage.main(
        [
            "--init-cvfc", str(wave1_path),
            "--ref-cvfc", str(arm_d_path),
            "--anchor-mode", "moving_prev",
            "--vtrace-rho-bar", "1.2",
            "--rl-batch", str(batch_with_lp),
            "--sweep-json", str(sweep_json),
            "--out-dir", str(out_cli),
            "--device", "cpu",
            "--eval-batch-size", "16",
        ]
    )
    assert rc == 0
    cli_lb = json.loads((out_cli / "triage_leaderboard.json").read_text(encoding="utf-8"))
    assert cli_lb["anchor_mode"] == "moving_prev"
    assert cli_lb["vtrace_rho_bar"] == 1.2
    assert cli_lb["old_logp_source"] == "behavior_npz"
