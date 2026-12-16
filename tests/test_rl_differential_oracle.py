"""Independent pure-PyTorch RL differential oracle tests.

Verifies four mathematical invariants against first-principles reference code:
  (a) Analytical vs central finite-difference PPO gradients across behavior_temp in
      (0.15, 0.25, 0.35), proving exact temperature-invariance of effective PG magnitude
      when scaled by detached `behavior_temp` (and rejecting the 6.67x distortion).
  (b) Independent FP64 reference turn-discounted GAE vs production `compute_turn_gae`
      and `compute_decision_level_turn_gae` across multi-episode truncated + terminal
      trajectories with exact R6 event rewards.
  (c) Strategic-head gradient share check when `SUB_UNIT_ORDER` is 65% of batch rows:
      per-turn weighting + balanced `sub_pg_weights` keeps `SUB_RESEARCH`,
      `SUB_CITY_PRODUCTION`, and `SUB_POLICY_CIVICS` above minimum effective PG share.
  (d) Exact R6 discounted return range check (`gamma=0.9985`) verifying
      `[v_win_min, v_win_max]` covers theoretical worst/best `G_t` with zero HL-Gauss
      boundary clipping.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_online_actor_worker as worker  # noqa: E402
import fc_online_rl as online_rl  # noqa: E402
import fc_real_bnw_rl as real_rl  # noqa: E402
from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    HL_BINS,
    hl_gauss_targets,
)
from civ_ai.civ5.training.rl_methodology_fixes import (  # noqa: E402
    DEFAULT_GAE_LAMBDA,
    DEFAULT_GAMMA_TURN,
    compute_decision_level_turn_gae,
    compute_turn_gae,
)

# Canonical subsystem IDs (verified against scripts/fc_online_rl.py:SUBSYSTEM_NAMES)
SUB_RESEARCH = 0
SUB_CITY_PRODUCTION = 1
SUB_CITY_CITIZENS = 2
SUB_POLICY_CIVICS = 6
SUB_SETTLER_WORKER = 9
SUB_UNIT_ORDER = 11


# ---------------------------------------------------------------------------
# Independent minimal pure-PyTorch reference primitives (zero shared trainer code)
# ---------------------------------------------------------------------------


def _ref_ppo_loss_scalar(
    logits: torch.Tensor,
    action: int,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    *,
    temp: float,
    clip_eps: float,
    rho_bar: float | None = None,
    scale_by_temp: bool = True,
) -> torch.Tensor:
    """First-principles scalar PPO surrogate on a single categorical decision."""
    new_lp = F.log_softmax(logits / float(temp), dim=-1)[int(action)]
    ratio = torch.exp(new_lp - old_lp)
    if rho_bar is not None and rho_bar > 0.0:
        r_hi = min(1.0 + float(clip_eps), float(rho_bar))
        r_lo = min(1.0 - float(clip_eps), r_hi)
        vtrace_rho = torch.clamp(ratio.detach(), max=float(rho_bar))
        vt_scale = (vtrace_rho / ratio.detach().clamp(min=1e-8)).detach()
        r_clip = ratio.clamp(r_lo, r_hi).detach()
        use_unclipped = (ratio <= r_hi) if float(adv.item()) >= 0.0 else (ratio >= r_lo)
        loss = -(vt_scale * ratio * adv) if bool(use_unclipped.item()) else -(r_clip * adv)
    else:
        r_clip = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps))
        loss = -torch.minimum(ratio * adv, r_clip * adv)
    if scale_by_temp:
        loss = loss * float(temp)
    return loss


def _finite_diff_grad(
    logits: torch.Tensor,
    loss_fn,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Central finite-difference gradient dL/d(logits) in float64."""
    base = logits.detach().to(torch.float64)
    grad = torch.zeros_like(base)
    for k in range(base.numel()):
        e = torch.zeros_like(base)
        e[k] = eps
        l_plus = float(loss_fn(base + e).item())
        l_minus = float(loss_fn(base - e).item())
        grad[k] = (l_plus - l_minus) / (2.0 * eps)
    return grad


def _ref_turn_gae_torch(
    turn_rewards: torch.Tensor,
    turn_values: torch.Tensor,
    dones: torch.Tensor,
    *,
    gamma: float,
    lam: float,
    episode_ids: torch.Tensor,
    next_values: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Minimal pure-PyTorch FP64 reference turn-discounted GAE across multi-episode sequences."""
    r = turn_rewards.to(torch.float64)
    v = turn_values.to(torch.float64)
    d = dones.to(torch.bool)
    ep = episode_ids.to(torch.int64)
    n = int(r.numel())
    adv = torch.zeros((n,), dtype=torch.float64)
    gae = 0.0
    for t in range(n - 1, -1, -1):
        is_term = bool(d[t].item())
        is_boundary = (t == n - 1) or (int(ep[t].item()) != int(ep[t + 1].item()))
        if is_term:
            v_next = 0.0
            nonterm = 0.0
        else:
            nonterm = 1.0
            if next_values is not None:
                v_next = float(next_values[t].item())
            elif is_boundary:
                v_next = 0.0
            else:
                v_next = float(v[t + 1].item())
        gae_next = 0.0 if (is_term or is_boundary) else gae
        delta = float(r[t].item()) + gamma * v_next * nonterm - float(v[t].item())
        gae = delta + gamma * lam * nonterm * gae_next
        adv[t] = gae
    ret = adv + v
    return adv, ret


def _ref_decision_level_turn_gae_torch(
    dec_rewards: torch.Tensor,
    dec_values: torch.Tensor,
    dec_turns: torch.Tensor,
    dec_dones: torch.Tensor,
    dec_ep_ids: torch.Tensor,
    *,
    gamma: float,
    lam: float,
    value_agg: str = "first",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """First-principles decision -> (episode, turn) bucket -> turn GAE -> broadcast reference."""
    n = int(dec_rewards.numel())
    ep_order: Dict[int, int] = {}
    buckets: Dict[Tuple[int, int], List[int]] = {}
    for i in range(n):
        eid = int(dec_ep_ids[i].item())
        trn = int(dec_turns[i].item())
        if eid not in ep_order:
            ep_order[eid] = len(ep_order)
        buckets.setdefault((eid, trn), []).append(i)

    sorted_keys = sorted(buckets.keys(), key=lambda kv: (ep_order[kv[0]], kv[1]))
    t_len = len(sorted_keys)
    t_rew = torch.zeros((t_len,), dtype=torch.float64)
    t_val = torch.zeros((t_len,), dtype=torch.float64)
    t_last_val = torch.zeros((t_len,), dtype=torch.float64)
    t_done = torch.zeros((t_len,), dtype=torch.bool)
    t_ep = torch.zeros((t_len,), dtype=torch.int64)
    dec_to_turn = torch.zeros((n,), dtype=torch.int64)

    for b, key in enumerate(sorted_keys):
        idxs = buckets[key]
        t_ep[b] = key[0]
        t_rew[b] = sum(float(dec_rewards[i].item()) for i in idxs)
        if value_agg == "first":
            t_val[b] = float(dec_values[idxs[0]].item())
        else:
            t_val[b] = sum(float(dec_values[i].item()) for i in idxs) / float(len(idxs))
        t_last_val[b] = float(dec_values[idxs[-1]].item())
        t_done[b] = any(bool(dec_dones[i].item()) for i in idxs)
        for i in idxs:
            dec_to_turn[i] = b

    t_next_v = torch.zeros((t_len,), dtype=torch.float64)
    for b in range(t_len):
        is_boundary = (b == t_len - 1) or (int(t_ep[b].item()) != int(t_ep[b + 1].item()))
        if bool(t_done[b].item()):
            t_next_v[b] = 0.0
        elif is_boundary:
            t_next_v[b] = t_last_val[b]
        else:
            t_next_v[b] = t_val[b + 1]

    t_adv, t_ret = _ref_turn_gae_torch(
        t_rew, t_val, t_done, gamma=gamma, lam=lam, episode_ids=t_ep, next_values=t_next_v
    )
    return t_adv[dec_to_turn], t_ret[dec_to_turn]


# ---------------------------------------------------------------------------
# (a) Analytical vs Finite-Difference PPO Gradient & Temperature-Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rho_bar", [None, 1.5])
@pytest.mark.parametrize("adv_val", [1.35, -0.85])
@pytest.mark.parametrize("behavior_temp", [0.15, 0.25, 0.35])
def test_ppo_analytical_vs_finite_difference_gradient_across_temps(
    behavior_temp: float,
    adv_val: float,
    rho_bar: float | None,
) -> None:
    """Analytical autograd of `compute_ppo_pg_row` matches central finite differences in FP64."""
    clip_eps = 0.20
    action = 2
    z_base = torch.tensor([0.45, -0.30, 0.15, -0.60, 0.20], dtype=torch.float64)
    # Use small logit shift from old policy so ratio != 1.0 yet stays inside unclipped region
    z_cur = (z_base * behavior_temp + torch.tensor([0.004, -0.002, 0.003, -0.001, -0.004], dtype=torch.float64))
    old_lp = F.log_softmax((z_base * behavior_temp) / behavior_temp, dim=-1)[action].detach()
    adv = torch.tensor([adv_val], dtype=torch.float64)
    bt = torch.tensor([behavior_temp], dtype=torch.float64)

    # 1. Production `compute_ppo_pg_row` analytical gradient
    z_prod = z_cur.clone().requires_grad_(True)
    new_lp = F.log_softmax(z_prod / behavior_temp, dim=-1)[action].unsqueeze(0)
    ratio = torch.exp(new_lp - old_lp.unsqueeze(0))
    r_clip = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    vtrace_rho = ratio.detach().clamp(max=float(rho_bar)) if rho_bar is not None else ratio.detach()
    pg_row = real_rl.compute_ppo_pg_row(
        ratio,
        r_clip,
        vtrace_rho,
        adv,
        clip_eps=clip_eps,
        rho_bar=rho_bar,
        behavior_temp=bt,
    )
    pg_row.sum().backward()
    grad_prod = z_prod.grad.detach()

    # 2. Independent pure-PyTorch reference finite-difference gradient
    grad_fd = _finite_diff_grad(
        z_cur,
        lambda z: _ref_ppo_loss_scalar(
            z,
            action,
            old_lp,
            adv[0],
            temp=behavior_temp,
            clip_eps=clip_eps,
            rho_bar=rho_bar,
            scale_by_temp=True,
        ),
        eps=1e-6,
    )

    max_err = float((grad_prod - grad_fd).abs().max().item())
    assert max_err < 1e-6, (
        f"PPO grad mismatch at T={behavior_temp}, adv={adv_val}, rho_bar={rho_bar}: "
        f"max_err={max_err:.3e}, prod={grad_prod.tolist()}, fd={grad_fd.tolist()}"
    )


def test_ppo_pg_magnitude_is_temperature_invariant_no_6_67x_distortion() -> None:
    """Scaling `pg_row` by detached `behavior_temp` makes effective PG identical across T in (0.15, 0.25, 0.35, 1.0)."""
    clip_eps = 0.20
    action = 1
    z_dist = torch.tensor([0.80, 0.35, -0.25, -0.50, 0.10], dtype=torch.float64)
    adv = torch.tensor([1.0], dtype=torch.float64)
    temps = (0.15, 0.25, 0.35, 1.0)

    scaled_grads: Dict[float, torch.Tensor] = {}
    unscaled_norms: Dict[float, float] = {}

    for temp in temps:
        # Matched behavior distribution p_T = softmax(z_T / T) == softmax(z_dist) at on-policy ratio = 1
        z_t = (z_dist * temp).clone().requires_grad_(True)
        new_lp = F.log_softmax(z_t / temp, dim=-1)[action].unsqueeze(0)
        old_lp = new_lp.detach()
        ratio = torch.exp(new_lp - old_lp)
        r_clip = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
        bt = torch.tensor([temp], dtype=torch.float64)

        pg_scaled = real_rl.compute_ppo_pg_row(
            ratio, r_clip, ratio.detach(), adv, clip_eps=clip_eps, behavior_temp=bt
        )
        pg_scaled.sum().backward()
        scaled_grads[temp] = z_t.grad.detach().clone()

        # Negative control: omitting behavior_temp exposes exact 1/T (6.67x at T=0.15) distortion
        z_u = (z_dist * temp).clone().requires_grad_(True)
        new_lp_u = F.log_softmax(z_u / temp, dim=-1)[action].unsqueeze(0)
        ratio_u = torch.exp(new_lp_u - new_lp_u.detach())
        pg_unscaled = real_rl.compute_ppo_pg_row(
            ratio_u,
            ratio_u.clamp(1.0 - clip_eps, 1.0 + clip_eps),
            ratio_u.detach(),
            adv,
            clip_eps=clip_eps,
            behavior_temp=None,
        )
        pg_unscaled.sum().backward()
        unscaled_norms[temp] = float(z_u.grad.detach().norm().item())

    # Exact closed-form gradient at ratio=1: -A * (e_a - p_dist)
    p_dist = F.softmax(z_dist, dim=-1)
    one_hot = torch.zeros_like(p_dist)
    one_hot[action] = 1.0
    expected_grad = -adv[0] * (one_hot - p_dist)

    for temp in temps:
        diff = float((scaled_grads[temp] - expected_grad).abs().max().item())
        assert diff < 1e-10, f"Temperature-scaled PG drifted at T={temp}: max_diff={diff:.3e}"
        ratio_to_t1 = float(scaled_grads[temp].norm().item() / scaled_grads[1.0].norm().item())
        assert ratio_to_t1 == pytest.approx(1.0, rel=1e-6), (
            f"Effective PG norm not invariant at T={temp}: ratio_to_T1={ratio_to_t1}"
        )

    # Confirm negative control catches the exact 6.67x distortion if behavior_temp scaling is dropped
    distortion_at_015 = unscaled_norms[0.15] / unscaled_norms[1.0]
    assert distortion_at_015 == pytest.approx(1.0 / 0.15, rel=1e-5)
    assert distortion_at_015 > 6.6


# ---------------------------------------------------------------------------
# (b) Reference Turn-Discounted GAE on Multi-Episode Truncated + Terminal Data
# ---------------------------------------------------------------------------


def test_reference_turn_discounted_gae_multi_episode_truncated_and_terminal() -> None:
    """Differential check of `compute_turn_gae` & `compute_decision_level_turn_gae` vs pure-PyTorch FP64 oracle."""
    gamma = DEFAULT_GAMMA_TURN  # 0.9985
    lam = DEFAULT_GAE_LAMBDA    # 0.95

    # Turn-level multi-episode sequence:
    #   Ep 101 (terminal loss, 6 turns): city_loss -0.04 on T2, cap_loss -0.36 on T3, terminal penalties on T5
    #   Ep 102 (truncated mid-game, 4 turns): done=False on final turn, bootstrap next_value=0.72
    #   Ep 103 (terminal Space win, 6 turns): Apollo +0.04 on T2, SS parts +0.05 on T3/T4, win +2.28 on T5
    turn_r = torch.tensor(
        [
            # Ep 101 (terminal)
            0.01, 0.02, -0.04, -0.36, -0.02, -0.18,
            # Ep 102 (truncated!)
            0.03, 0.04, 0.02, 0.05,
            # Ep 103 (terminal win)
            0.02, 0.03, 0.04, 0.05, 0.05, 2.28,
        ],
        dtype=torch.float64,
    )
    turn_v = torch.tensor(
        [
            0.15, 0.12, 0.05, -0.30, -0.45, -0.55,
            0.25, 0.35, 0.48, 0.60,
            0.40, 0.55, 0.70, 0.95, 1.30, 2.10,
        ],
        dtype=torch.float64,
    )
    turn_done = torch.tensor(
        [
            False, False, False, False, False, True,
            False, False, False, False,  # Truncated: done[-1] is False!
            False, False, False, False, False, True,
        ],
        dtype=torch.bool,
    )
    turn_ep = torch.tensor(
        [101] * 6 + [102] * 4 + [103] * 6,
        dtype=torch.int64,
    )
    # Explicit next_values: v[t+1] inside episodes, 0.0 at terminal, 0.72 bootstrap at Ep 102 truncation!
    next_v = torch.zeros_like(turn_v)
    for t in range(len(turn_v)):
        is_term = bool(turn_done[t].item())
        is_bound = (t == len(turn_v) - 1) or (int(turn_ep[t].item()) != int(turn_ep[t + 1].item()))
        if is_term:
            next_v[t] = 0.0
        elif is_bound:
            next_v[t] = 0.72  # Truncated bootstrap value V(s_{T+1})
        else:
            next_v[t] = turn_v[t + 1]

    ref_adv, ref_ret = _ref_turn_gae_torch(
        turn_r, turn_v, turn_done, gamma=gamma, lam=lam, episode_ids=turn_ep, next_values=next_v
    )
    impl_adv, impl_ret = compute_turn_gae(
        turn_r,
        turn_v,
        turn_done,
        gamma=gamma,
        lam=lam,
        normalize=False,
        next_values=next_v,
        episode_ids=turn_ep,
    )
    assert float((impl_adv - ref_adv).abs().max().item()) < 1e-12
    assert float((impl_ret - ref_ret).abs().max().item()) < 1e-12

    # Truncated episode final turn MUST bootstrap with gamma * 0.72 and NOT zero or Ep 103's +2.28!
    ep102_last = 9
    expected_trunc_delta = float(turn_r[ep102_last].item()) + gamma * 0.72 - float(turn_v[ep102_last].item())
    assert float(impl_adv[ep102_last].item()) == pytest.approx(expected_trunc_delta, abs=1e-12)

    # Zero cross-episode bleed test: perturb Ep 103 terminal reward by +1000.0
    turn_r_pert = turn_r.clone()
    turn_r_pert[-1] += 1000.0
    pert_adv, pert_ret = compute_turn_gae(
        turn_r_pert,
        turn_v,
        turn_done,
        gamma=gamma,
        lam=lam,
        normalize=False,
        next_values=next_v,
        episode_ids=turn_ep,
    )
    assert float((pert_adv[:10] - impl_adv[:10]).abs().max().item()) == 0.0
    assert float((pert_ret[:10] - impl_ret[:10]).abs().max().item()) == 0.0

    # Exact lam=1.0 Monte Carlo identity on terminal Ep 101 with zero values
    _, mc_ret = compute_turn_gae(
        turn_r[:6],
        torch.zeros((6,), dtype=torch.float64),
        turn_done[:6],
        gamma=gamma,
        lam=1.0,
        normalize=False,
    )
    for t in range(6):
        g_exact = sum((gamma ** k) * float(turn_r[t + k].item()) for k in range(6 - t))
        assert float(mc_ret[t].item()) == pytest.approx(g_exact, abs=1e-12)

    # Multi-decision-per-turn differential check (including interleaved decisions within turns)
    dec_r_list: List[float] = []
    dec_v_list: List[float] = []
    dec_t_list: List[int] = []
    dec_d_list: List[bool] = []
    dec_e_list: List[int] = []
    rng = np.random.default_rng(42)
    for idx in range(len(turn_r)):
        eid = int(turn_ep[idx].item())
        trn = idx if eid == 101 else (idx - 6 if eid == 102 else idx - 10)
        n_dec = 1 + (idx % 4)
        # Split turn reward across the decisions of this turn so sum == turn_r[idx]
        splits = rng.dirichlet(np.ones(n_dec)) * float(turn_r[idx].item())
        for j in range(n_dec):
            dec_r_list.append(float(splits[j]))
            dec_v_list.append(float(turn_v[idx].item()) + 0.01 * j)
            dec_t_list.append(trn)
            dec_d_list.append(bool(turn_done[idx].item()) and (j == n_dec - 1))
            dec_e_list.append(eid)

    dec_r = torch.tensor(dec_r_list, dtype=torch.float64)
    dec_v = torch.tensor(dec_v_list, dtype=torch.float64)
    dec_t = torch.tensor(dec_t_list, dtype=torch.int64)
    dec_d = torch.tensor(dec_d_list, dtype=torch.bool)
    dec_e = torch.tensor(dec_e_list, dtype=torch.int64)

    for agg in ("first", "mean"):
        ref_da, ref_dr = _ref_decision_level_turn_gae_torch(
            dec_r, dec_v, dec_t, dec_d, dec_e, gamma=gamma, lam=lam, value_agg=agg
        )
        impl_da, impl_dr = compute_decision_level_turn_gae(
            dec_r,
            dec_v,
            dec_t,
            dec_d,
            episode_ids=dec_e,
            gamma=gamma,
            lam=lam,
            normalize=False,
            value_agg=agg,
        )
        assert float((impl_da - ref_da).abs().max().item()) < 1e-12
        assert float((impl_dr - ref_dr).abs().max().item()) < 1e-12
        # Bug #38 explicit oracle check: Ep 102 final truncated turn MUST bootstrap V(s_{T_end}), NOT 0.0!
        ep102_mask = dec_e == 102
        ep102_last_turn = int(dec_t[ep102_mask].max().item())
        ep102_last_mask = ep102_mask & (dec_t == ep102_last_turn)
        ep102_last_idxs = torch.nonzero(ep102_last_mask, as_tuple=False).reshape(-1)
        ep102_v_last = float(dec_v[ep102_last_idxs[-1]].item())
        ep102_r_sum = float(dec_r[ep102_last_mask].sum().item())
        expected_boot_ret = ep102_r_sum + gamma * ep102_v_last
        assert float(impl_dr[ep102_last_idxs[0]].item()) == pytest.approx(expected_boot_ret, abs=1e-12)


# ---------------------------------------------------------------------------
# (c) Strategic-Head Gradient Share Check Under 65% SUB_UNIT_ORDER Dominance
# ---------------------------------------------------------------------------


def test_strategic_head_gradient_share_survives_65pct_unit_order_batch() -> None:
    """With SUB_UNIT_ORDER at 65% of rows, per-turn + sub_pg_weights preserves strategic head PG share."""
    n_episodes = 10
    turns_per_ep = 10
    # 20 decisions/turn x 100 turns = 2000 rows:
    #   SUB_UNIT_ORDER       = 13/turn -> 1300 rows (65.0%)
    #   SUB_SETTLER_WORKER   =  3/turn ->  300 rows (15.0%)
    #   SUB_CITY_CITIZENS    =  1 or 2/turn -> 160 rows (8.0%)
    #   SUB_CITY_PRODUCTION  =  1/turn ->  100 rows (5.0%)
    #   SUB_RESEARCH         =  8/10 turns -> 80 rows (4.0%)
    #   SUB_POLICY_CIVICS    =  6/10 turns -> 60 rows (3.0%)
    sids: List[int] = []
    ep_ids: List[int] = []
    turns: List[int] = []
    for ep in range(n_episodes):
        for trn in range(turns_per_ep):
            # Vary turn density slightly between peace turns (strategic only) and war turns (heavy unit orders)
            # so per-turn inverse weighting genuinely differentiates low-density strategic turns from dense war turns!
            turn_sids = [SUB_CITY_PRODUCTION]
            if trn < 8:
                turn_sids.append(SUB_RESEARCH)
            if trn < 6:
                turn_sids.append(SUB_POLICY_CIVICS)
            if trn >= 4:
                # 60 war/active turns carry all 1300 unit orders (21-22/turn)
                n_u = 22 if trn < 8 else 21
                turn_sids.extend([SUB_UNIT_ORDER] * n_u)
                turn_sids.extend([SUB_SETTLER_WORKER] * 5)
            # Add citizens to hit exact 2000 total rows (160 citizens total)
            n_cit = 2 if trn < 6 else 1
            turn_sids.extend([SUB_CITY_CITIZENS] * n_cit)
            for s in turn_sids:
                sids.append(s)
                ep_ids.append(ep)
                turns.append(trn)

    # Confirm exact 65% SUB_UNIT_ORDER row dominance
    n_total = len(sids)
    unit_frac = sum(1 for s in sids if s == SUB_UNIT_ORDER) / float(n_total)
    assert unit_frac == pytest.approx(0.65, abs=0.01), f"Expected ~65% SUB_UNIT_ORDER, got {unit_frac:.3f}"

    sid_t = torch.tensor(sids, dtype=torch.long)
    ep_t = torch.tensor(ep_ids, dtype=torch.long)
    turn_t = torch.tensor(turns, dtype=torch.long)

    sub_w = real_rl.compute_sub_pg_weights(sid_t, n_subsystems=15)
    turn_w = torch.from_numpy(real_rl.compute_turn_inverse_decision_weights(ep_t, turn_t)).float()
    combined_w = sub_w[sid_t] * turn_w
    combined_w = combined_w / combined_w.mean().clamp(min=1e-8)

    # Minimal independent multi-head PyTorch policy: 1 parameter vector per subsystem (15 x 4)
    # Identical per-row logits/action/adv isolates exact effective PG gradient share per head.
    def _measure_head_grad_shares(row_weights: torch.Tensor) -> Dict[int, float]:
        head_logits = torch.zeros((15, 4), dtype=torch.float64, requires_grad=True)
        logits_rows = head_logits[sid_t]
        logp = F.log_softmax(logits_rows, dim=-1)[:, 0]
        ratio = torch.exp(logp - logp.detach())
        adv = torch.ones((n_total,), dtype=torch.float64)
        loss = -(ratio * adv * row_weights.to(torch.float64)).mean()
        loss.backward()
        g_norms = head_logits.grad.detach().norm(dim=-1)
        total_g = float(g_norms.sum().item())
        return {sid_i: float(g_norms[sid_i].item()) / max(total_g, 1e-12) for sid_i in range(15)}

    naive_shares = _measure_head_grad_shares(torch.ones((n_total,), dtype=torch.float32))
    sub_only_shares = _measure_head_grad_shares(sub_w[sid_t])
    combined_shares = _measure_head_grad_shares(combined_w)

    strategic_ids = (SUB_RESEARCH, SUB_CITY_PRODUCTION, SUB_POLICY_CIVICS)
    naive_strat = sum(naive_shares[s] for s in strategic_ids)
    sub_only_strat = sum(sub_only_shares[s] for s in strategic_ids)
    combined_strat = sum(combined_shares[s] for s in strategic_ids)

    # Naive per-row weighting lets SUB_UNIT_ORDER drown out strategic heads
    assert naive_shares[SUB_UNIT_ORDER] >= 0.60
    assert naive_strat < 0.15

    # Production `sub_pg_weights` alone already rescues strategic heads above floor
    assert sub_only_strat >= 0.30, f"sub_pg_weights strategic share too low: {sub_only_strat:.3f}"
    for s in strategic_ids:
        assert sub_only_shares[s] >= 0.08, f"Head {s} share too low under sub_pg_weights: {sub_only_shares[s]:.3f}"

    # Combined per-turn weighting + balanced sub_pg_weights gives strategic heads strong gradient share
    assert combined_strat >= 0.40, f"Combined strategic share too low: {combined_strat:.3f}"
    for s in strategic_ids:
        assert combined_shares[s] >= 0.10, f"Head {s} share too low under combined weights: {combined_shares[s]:.3f}"
    assert combined_shares[SUB_UNIT_ORDER] <= 0.45, (
        f"SUB_UNIT_ORDER still dominates under combined weights: {combined_shares[SUB_UNIT_ORDER]:.3f}"
    )


# ---------------------------------------------------------------------------
# (d) Exact R6 Return Range & HL-Gauss Boundary-Clipping Check
# ---------------------------------------------------------------------------


def test_r6_theoretical_return_range_covered_without_hl_gauss_boundary_clipping() -> None:
    """Theoretical min/max discounted R6 G_t (gamma=0.9985) sits strictly inside [v_win_min, v_win_max]."""
    gamma = DEFAULT_GAMMA_TURN  # 0.9985

    # 1. Exact analytical theoretical bounds directly from R6 constants (worst-case instantaneous concentration)
    max_speed_bonus_raw = 0.15 * 1.5  # speed_bonus = 0.15 * clamp((320 - end_t)/100, 0, 1.5)
    theoretical_max_r6 = (
        worker.R6_MAX_SHAPING_SCALED
        + worker.R6_SPACE_TECH_CAP_SCALED
        + worker.R6_COMBAT_KD_CAP_SCALED
        + 0.30 * (worker.R6_NON_TIME_WIN_RAW + max_speed_bonus_raw)
    )
    # Worst-case negative R6 components: max r_pen (-0.35 bkr -0.25 unh -0.20 wonders -1.15 surv_gate bkr = -1.95 raw)
    # plus cap_loss (-0.36), max non-cap city loss (-0.16), and worst combat K/D (-0.10)
    theoretical_min_r6 = (
        0.30 * (-(0.35 + 0.25 + 0.20 + 0.70 + 0.45))
        - 0.30 * worker.R6_CAP_LOSS_PEN_RAW
        - worker.R6_CITY_LOSS_PEN_CAP_SCALED
        - worker.R6_COMBAT_KD_CAP_SCALED
    )

    # 2. Construct concrete extreme R6 winning and losing episodes and compute discounted G_t at every turn
    g_best_win = {
        "reward_v6_event": True,
        "official_win": True,
        "non_time_win": True,
        "cap_lost": False,
        "term_alive": True,
        "end_turn": 210,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t50_mil": 6,
        "t50_cities": 4,
        "t100_mil": 12,
        "t100_workers": 4,
        "t100_cities": 5,
        "t200_sci": 400.0,
        "cities_captured": 4,
        "apollo_done_turn": 200,
        "ss_parts_added": 6,
        "rocketry_turn": 180,
        "advanced_ballistics_turn": 190,
        "satellites_turn": 192,
        "particle_physics_turn": 198,
        "nanotechnology_turn": 202,
        "combat_kd_by_turn": {209: 40},
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
        "cities_lost": 0,
    }
    comp_best = worker.compute_deity_v4_monotone_episode_reward_components(g_best_win)
    turns_win = list(range(0, 211))
    turn_r_win = worker.compute_causal_deity_v4_turn_rewards(
        turns_win,
        comp_best["total"],
        cap_loss_turn=None,
        space_tech_turns=g_best_win,
        combat_kd_by_turn=g_best_win["combat_kd_by_turn"],
        apollo_done_turn=200,
        ss_part_added_turns=[204, 205, 206, 207, 208, 209],
        official_win=True,
        reward_v6_event=True,
        gamma_turn=gamma,
    )
    r_win_arr = np.array([turn_r_win[t] for t in turns_win], dtype=np.float64)
    _, g_win_arr = compute_turn_gae(
        r_win_arr,
        np.zeros_like(r_win_arr),
        np.array([i == len(turns_win) - 1 for i in range(len(turns_win))], dtype=np.bool_),
        gamma=gamma,
        lam=1.0,
        normalize=False,
    )

    g_worst_loss = {
        "reward_v6_event": True,
        "official_win": False,
        "non_time_win": False,
        "cap_lost": True,
        "cap_loss_turn": 201,
        "term_alive": False,
        "end_turn": 205,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t200_wonders": 12,
        "bankrupt_turns": 200,
        "unhappy_turns": 200,
        "cities_lost": 5,
        "combat_kd_by_turn": {201: -40},
    }
    comp_worst = worker.compute_deity_v4_monotone_episode_reward_components(g_worst_loss)
    turns_loss = list(range(0, 206))
    turn_r_loss = worker.compute_causal_deity_v4_turn_rewards(
        turns_loss,
        comp_worst["total"],
        cap_loss_turn=201,
        combat_kd_by_turn=g_worst_loss["combat_kd_by_turn"],
        official_win=False,
        reward_v6_event=True,
        gamma_turn=gamma,
    )
    r_loss_arr = np.array([turn_r_loss[t] for t in turns_loss], dtype=np.float64)
    _, g_loss_arr = compute_turn_gae(
        r_loss_arr,
        np.zeros_like(r_loss_arr),
        np.array([i == len(turns_loss) - 1 for i in range(len(turns_loss))], dtype=np.bool_),
        gamma=gamma,
        lam=1.0,
        normalize=False,
    )

    emp_min_g = float(g_loss_arr.min())
    emp_max_g = float(g_win_arr.max())
    assert emp_min_g >= theoretical_min_r6 - 1e-6
    assert emp_max_g <= theoretical_max_r6 + 1e-6

    # 3. Verify configured production online RL bounds `[v_win_min, v_win_max]` cover theoretical extremes
    v_min = float(online_rl.DEFAULT_RL_V_WIN_MIN)
    v_max = float(online_rl.DEFAULT_RL_V_WIN_MAX)
    assert v_min < theoretical_min_r6 - 0.15, (
        f"v_win_min={v_min} too close to / clips theoretical R6 min {theoretical_min_r6:.4f}"
    )
    assert v_max > theoretical_max_r6 + 0.15, (
        f"v_win_max={v_max} too close to / clips theoretical R6 max {theoretical_max_r6:.4f}"
    )
    assert v_min < emp_min_g and emp_max_g < v_max

    # 4. Verify HL-Gauss projection over [v_win_min, v_win_max] has zero clamping and <0.01 boundary bias
    supports = torch.linspace(v_min, v_max, steps=HL_BINS, dtype=torch.float32)
    sigma = 0.75 * float((v_max - v_min) / max(HL_BINS - 1, 1))
    test_vals = torch.tensor(
        [theoretical_min_r6, emp_min_g, 0.0, float(g_win_arr[0]), emp_max_g, theoretical_max_r6],
        dtype=torch.float32,
    )
    # Zero clamping check
    assert torch.equal(test_vals.clamp(v_min, v_max), test_vals)
    probs = hl_gauss_targets(test_vals, supports, sigma)
    recon = (probs * supports.unsqueeze(0)).sum(dim=-1)
    max_hl_bias = float((recon - test_vals).abs().max().item())
    assert max_hl_bias < 0.01, (
        f"HL-Gauss boundary distortion too high ({max_hl_bias:.4f}) on [{v_min}, {v_max}]"
    )
    # Boundary bins must not saturate at extreme theoretical returns
    assert float(probs[0, 0].item()) < 0.15, f"Lower boundary bin saturated: {probs[0, 0].item():.3f}"
    assert float(probs[-1, -1].item()) < 0.15, f"Upper boundary bin saturated: {probs[-1, -1].item():.3f}"

    # 5. Verify discounted G_0 win dominance: even a late T330 win strictly beats richest T330 loser
    g_t330_win_min = (gamma ** 330) * (0.30 * worker.R6_NON_TIME_WIN_RAW)
    g_max_loser = (
        worker.R6_MAX_SHAPING_SCALED
        + worker.R6_SPACE_TECH_CAP_SCALED
        + worker.R6_COMBAT_KD_CAP_SCALED
    )
    assert g_t330_win_min > g_max_loser, (
        f"Discounted T330 win ({g_t330_win_min:.4f}) failed to dominate max loser ({g_max_loser:.4f})"
    )


def test_bug44_cispo_and_awr_pg_row_behavior_temperature_invariance_and_ppo_step0_parity() -> None:
    """Bug #44 regression: CISPO & AWR must differentiate T.detach() * new_lp_beh (not T=1.0 new_lp).

    Verifies:
      1. At step 0 (ratio == 1.0), CISPO gradient matches PPO gradient identically across T in (0.15, 0.25, 0.35, 1.0).
      2. Both CISPO and AWR match central finite-difference gradients of the temperature-scaled behavior objective.
      3. On a saturated decision (margin=3.0, T=0.20), CISPO/AWR gradients vanish alongside PPO (< 1e-5),
         unlike buggy T=1.0 `new_lp` which leaks a >1e4x ghost gradient.
    """
    from civ_ai.civ5.training.rl_methodology_fixes import compute_clipped_is_ratio

    mask = torch.tensor([[True, True, True, True, False]], dtype=torch.bool)
    act = torch.tensor([0], dtype=torch.long)
    adv = torch.tensor([0.75], dtype=torch.float32)

    # 1 & 2: Step-0 PPO == CISPO gradient parity & finite-difference check across T
    for temp in (0.15, 0.25, 0.35, 1.0):
        # Scale logits linearly with temp so pi_T is identical across temps -> exact temperature invariance
        base_lg = torch.tensor([[1.1, 0.4, -0.3, -0.9, 5.0]], dtype=torch.float64) * float(temp)
        bt = torch.tensor([float(temp)], dtype=torch.float32)
        with torch.no_grad():
            old_lp = real_rl.compute_behavior_log_probs(base_lg.float(), mask, act, bt)

        lg_ppo = base_lg.float().clone().requires_grad_(True)
        lp_beh_ppo = real_rl.compute_behavior_log_probs(lg_ppo, mask, act, bt)
        is_ppo = compute_clipped_is_ratio(lp_beh_ppo, old_lp, clip_eps=0.20, rho_bar=1.2)
        loss_ppo = real_rl.compute_ppo_pg_row(
            is_ppo["ratio"],
            is_ppo["clipped_ratio"],
            is_ppo["vtrace_rho"],
            adv,
            clip_eps=0.20,
            rho_bar=1.2,
            behavior_temp=bt,
        ).sum()
        loss_ppo.backward()

        lg_cispo = base_lg.float().clone().requires_grad_(True)
        lp_beh_cispo = real_rl.compute_behavior_log_probs(lg_cispo, mask, act, bt)
        is_cispo = compute_clipped_is_ratio(lp_beh_cispo, old_lp, clip_eps=0.20, rho_bar=1.2)
        loss_cispo = real_rl.compute_cispo_pg_row(
            is_cispo["vtrace_clipped_ratio"],
            adv,
            lp_beh_cispo,
            ratio=is_cispo["ratio"],
            clip_eps=0.20,
            behavior_temp=bt,
        ).sum()
        loss_cispo.backward()

        assert torch.allclose(lg_cispo.grad, lg_ppo.grad, atol=1e-5, rtol=1e-5), (
            f"CISPO != PPO step-0 grad at T={temp}: {lg_cispo.grad} vs {lg_ppo.grad}"
        )

        # Central finite-difference check for AWR
        lg_awr = base_lg.float().clone().requires_grad_(True)
        lp_beh_awr = real_rl.compute_behavior_log_probs(lg_awr, mask, act, bt)
        loss_awr = real_rl.compute_awr_pg_row(
            adv,
            lp_beh_awr,
            awr_beta=1.0,
            vtrace_rho=torch.ones_like(adv),
            behavior_temp=bt,
        ).sum()
        loss_awr.backward()

        def _awr_ref(x64: torch.Tensor) -> torch.Tensor:
            lp_b = F.log_softmax((x64 / float(temp)).masked_fill(~mask[0], -1e9), dim=-1)[0]
            return -(1.0 * lp_b) * float(temp)

        fd_awr = _finite_diff_grad(base_lg[0], _awr_ref)
        assert torch.allclose(lg_awr.grad[0].double(), fd_awr, atol=1e-4, rtol=1e-4), (
            f"AWR analytical != FD grad at T={temp}: {lg_awr.grad[0]} vs {fd_awr}"
        )

    # 3: Saturated decision (gap=3.0, T=0.20 -> gap/T = 15.0 -> pi_T(0) ~ 0.9999997)
    sat_lg = torch.tensor([[3.0, 0.0, -1.0, -2.0, 0.0]], dtype=torch.float32)
    bt_sat = torch.tensor([0.20], dtype=torch.float32)
    with torch.no_grad():
        old_lp_sat = real_rl.compute_behavior_log_probs(sat_lg, mask, act, bt_sat)

    lg_c = sat_lg.clone().requires_grad_(True)
    lp_c = real_rl.compute_behavior_log_probs(lg_c, mask, act, bt_sat)
    is_c = compute_clipped_is_ratio(lp_c, old_lp_sat, clip_eps=0.20, rho_bar=1.2)
    real_rl.compute_cispo_pg_row(is_c["vtrace_clipped_ratio"], adv, lp_c, behavior_temp=bt_sat).sum().backward()
    assert float(lg_c.grad.abs().max().item()) < 1e-5, (
        f"Saturated CISPO grad leaked: {lg_c.grad.abs().max().item()}"
    )

    lg_a = sat_lg.clone().requires_grad_(True)
    lp_a = real_rl.compute_behavior_log_probs(lg_a, mask, act, bt_sat)
    real_rl.compute_awr_pg_row(adv, lp_a, awr_beta=1.0, behavior_temp=bt_sat).sum().backward()
    assert float(lg_a.grad.abs().max().item()) < 1e-5, (
        f"Saturated AWR grad leaked: {lg_a.grad.abs().max().item()}"
    )

    # Confirm the legacy T=1.0 bug would have leaked > 1e4x larger gradient
    lg_bug = sat_lg.clone().requires_grad_(True)
    lp_bug = F.log_softmax(lg_bug.masked_fill(~mask, -1e9), dim=-1).gather(1, act.unsqueeze(1)).squeeze(1)
    (-(is_c["vtrace_clipped_ratio"].detach() * adv.detach() * lp_bug)).sum().backward()
    assert float(lg_bug.grad.abs().max().item()) > 0.03



def test_sparse_plan_elapsed_trace_and_truncation_oracle():
    from civ_ai.civ5.models.recurrent_plan import compute_smdp_plan_advantages

    # T2 and T4 form the first option, T12 ends a truncated second option.
    # V(T12) bootstraps the first. Its last decision value bootstraps the second.
    g, lam = .9, .8
    a, r, m = compute_smdp_plan_advantages(
        [1., 2., 3., 0.], [.1, .2, .3, .4], [2, 4, 12, 12], [False]*4,
        commit_interval=10, gamma=g, lam_opt=lam)
    a2 = 3 + g * .4 - .3
    a1 = 1 + g**2 * 2 + g**10 * .3 - .1 + (g * lam)**10 * a2
    np.testing.assert_array_equal(m, [True, False, True, False])
    np.testing.assert_allclose(a, [a1, 0, a2, 0], atol=1e-6)
    np.testing.assert_allclose(r, [a1 + .1, 0, a2 + .3, 0], atol=1e-6)


def test_bug223_cispo_lower_trust_region_prevents_neg_adv_kl_explosion():
    """Bug #223 regression: CISPO with adv < 0 must zero out gradients once ratio < 1 - clip_eps,
    preventing unbounded new_lp_beh -> -inf KL explosion across multi-step off-policy chunks,
    while retaining CISPO's bounded upper-clipped gradient for adv > 0 when ratio > 1 + clip_eps.
    """
    from civ_ai.civ5.training.rl_methodology_fixes import compute_clipped_is_ratio

    base_lg = torch.tensor([[1.0, 0.2, -0.3, -0.8, 0.0]], dtype=torch.float32)
    mask = torch.tensor([[True, True, True, True, False]])
    act = torch.tensor([0], dtype=torch.long)
    bt = torch.tensor([0.22], dtype=torch.float32)
    adv_neg = torch.tensor([-1.5], dtype=torch.float32)
    clip_eps = 0.15

    with torch.no_grad():
        old_lp = real_rl.compute_behavior_log_probs(base_lg, mask, act, bt)
        old_p = F.softmax((base_lg / bt.unsqueeze(1)).masked_fill(~mask, -1e9), dim=-1)

    # 1. Negative advantage over 120 SGD steps must stop right at the lower trust region
    #    (identical to PPO), whereas unfixed CISPO (without ratio/clip_eps) explodes KL.
    lg = base_lg.clone().requires_grad_(True)
    opt = torch.optim.SGD([lg], lr=0.02)
    for _ in range(120):
        opt.zero_grad()
        new_lp = real_rl.compute_behavior_log_probs(lg, mask, act, bt)
        is_out = compute_clipped_is_ratio(new_lp, old_lp, clip_eps=clip_eps, rho_bar=1.2)
        loss = real_rl.compute_cispo_pg_row(
            is_out["vtrace_clipped_ratio"],
            adv_neg,
            new_lp,
            ratio=is_out["ratio"],
            clip_eps=clip_eps,
            behavior_temp=bt,
        ).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        final_lp = real_rl.compute_behavior_log_probs(lg, mask, act, bt)
        final_logp = F.log_softmax((lg / bt.unsqueeze(1)).masked_fill(~mask, -1e9), dim=-1)
        kl = float((old_p * (old_p.clamp(min=1e-12).log() - final_logp)).sum().item())
        final_ratio = float(torch.exp(final_lp - old_lp).item())
    assert kl < 0.15, f"Fixed CISPO KL exploded on adv<0: kl={kl:.4f}, ratio={final_ratio:.4f}"
    assert final_ratio > 0.75, f"Fixed CISPO collapsed action prob: ratio={final_ratio:.4f}"

    # 1b. Under Adam with large lr=0.05, fixed CISPO converges with zero further drift between
    #     step 120 and step 240 (matching PPO), unlike unfixed CISPO which diverges linearly.
    lg_adam = base_lg.clone().requires_grad_(True)
    opt_adam = torch.optim.Adam([lg_adam], lr=0.05)
    kl_120 = 0.0
    for step in range(240):
        opt_adam.zero_grad()
        new_lp = real_rl.compute_behavior_log_probs(lg_adam, mask, act, bt)
        is_out = compute_clipped_is_ratio(new_lp, old_lp, clip_eps=clip_eps, rho_bar=1.2)
        loss = real_rl.compute_cispo_pg_row(
            is_out["vtrace_clipped_ratio"],
            adv_neg,
            new_lp,
            ratio=is_out["ratio"],
            clip_eps=clip_eps,
            behavior_temp=bt,
        ).mean()
        loss.backward()
        opt_adam.step()
        if step == 119:
            with torch.no_grad():
                flp = F.log_softmax((lg_adam / bt.unsqueeze(1)).masked_fill(~mask, -1e9), dim=-1)
                kl_120 = float((old_p * (old_p.clamp(min=1e-12).log() - flp)).sum().item())
    with torch.no_grad():
        flp = F.log_softmax((lg_adam / bt.unsqueeze(1)).masked_fill(~mask, -1e9), dim=-1)
        kl_240 = float((old_p * (old_p.clamp(min=1e-12).log() - flp)).sum().item())
    assert abs(kl_240 - kl_120) < 1e-4, f"Fixed CISPO kept drifting under Adam: {kl_120:.4f} -> {kl_240:.4f}"

    # 2. Exact zero gradient when adv < 0 and ratio < 1 - clip_eps.
    lg_below = torch.tensor([[-0.5, 0.8, 0.2, -0.1, 0.0]], dtype=torch.float32, requires_grad=True)
    lp_below = real_rl.compute_behavior_log_probs(lg_below, mask, act, bt)
    is_below = compute_clipped_is_ratio(lp_below, old_lp, clip_eps=clip_eps, rho_bar=1.2)
    assert float(is_below["ratio"].item()) < 1.0 - clip_eps
    real_rl.compute_cispo_pg_row(
        is_below["vtrace_clipped_ratio"],
        adv_neg,
        lp_below,
        ratio=is_below["ratio"],
        clip_eps=clip_eps,
        behavior_temp=bt,
    ).sum().backward()
    assert float(lg_below.grad.abs().max().item()) == 0.0

    # 3. Positive advantage when ratio > 1 + clip_eps retains CISPO's bounded non-zero gradient.
    act_rare = torch.tensor([2], dtype=torch.long)
    with torch.no_grad():
        old_lp_rare = real_rl.compute_behavior_log_probs(base_lg, mask, act_rare, bt)
    lg_above = torch.tensor([[0.6, 0.2, 0.4, -0.8, 0.0]], dtype=torch.float32, requires_grad=True)
    lp_above = real_rl.compute_behavior_log_probs(lg_above, mask, act_rare, bt)
    is_above = compute_clipped_is_ratio(lp_above, old_lp_rare, clip_eps=clip_eps, rho_bar=1.2)
    assert float(is_above["ratio"].item()) > 1.0 + clip_eps
    real_rl.compute_cispo_pg_row(
        is_above["vtrace_clipped_ratio"],
        torch.tensor([1.5], dtype=torch.float32),
        lp_above,
        ratio=is_above["ratio"],
        clip_eps=clip_eps,
        behavior_temp=bt,
    ).sum().backward()
    assert float(lg_above.grad[0, 2].item()) < -0.1, "Positive-adv CISPO gradient should remain active above 1+eps"



@pytest.mark.parametrize("agg", ["first", "mean"])
def test_plan_midturn_revision_credits_exact_decision(agg):
    from civ_ai.civ5.models.recurrent_plan import compute_smdp_plan_advantages

    # Two revisions at T3, the second reverts before T4. T4 is terminal
    # with a final emergency. Repeated done flags describe the whole turn.
    p = np.array([[.8, .2], [.2, .8]])
    a, r, m = compute_smdp_plan_advantages(
        [1., 2., 3., 4., 5., 6.], [0., .2, .3, .4, .5, .6],
        [1, 3, 3, 3, 4, 4], [0, 0, 0, 0, 1, 1],
        plan_probs=p[[0, 0, 1, 0, 0, 1]], gamma=.5, lam_opt=0., value_agg=agg)
    np.testing.assert_array_equal(m, [1, 0, 1, 1, 0, 1])
    np.testing.assert_allclose(r, [1 + .25*(2+.3), 0, 3+.4, 4+.5*(5+.6), 0, 6])
    np.testing.assert_allclose(a, [1.575, 0, 3.1, 6.4, 0, 5.4])


@pytest.mark.parametrize("dr", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
def test_dynamic_sampling_excludes_dropped_gae_from_blended_credit(dr, use_mask):
    # Last group is a partial seed on a sparse difficulty using global fallback.
    ep = torch.arange(9).repeat_interleave(8)
    seed = ep // 4
    diff = (seed == 2).long()
    scores = torch.where(seed == 1, 0., ep.float())
    raw = torch.where(seed == 1, 100., ep.float())
    live = seed != 1
    mask = torch.empty_like(live) if use_mask else None

    def replay(indices, active=None):
        return real_rl.compute_normalized_advantages(
            raw[indices], scores[indices], diff[indices], seed[indices], ep[indices],
            dr_grpo=dr, crn_grpo_weight=.75, dynamic_sampling_min_std=.02,
            pg_active_t=active, turn_t=(torch.arange(len(ep)) % 8)[indices])

    actual, stats = replay(slice(None), mask)
    expected, _ = replay(live)
    assert stats["dynamic_sampling_dropped_groups"] == 1
    assert not actual[~live].any()
    if use_mask:
        assert torch.equal(mask, live)
    torch.testing.assert_close(actual[live], expected)
    empty, _ = replay(~live)
    assert torch.equal(empty, torch.zeros_like(empty))
