"""On-Device GPU PPO / CISPO Trainer for CivRL (`NativeCivRLGPUEnv` + `PureCivFormer`).

Production-ready, zero-copy GPU RL trainer featuring:
  - Compact GPU-resident rollout buffer (`world_side` int8, `uint8`/`int16` indices,
    BF16 feature storage on CUDA — zero 32 KB/env `world_rel`!).
  - Strict overflow masking (`valid_mask`) in BOTH GAE and PPO/CISPO/value/distill losses
    so corrupted overflowed trajectories contribute identically `0.0` gradient.
  - BF16 matmuls/SDPA with strict FP32 numerical safeguards on `logits`, `log_probs`,
    `old_logp`, `ratio`, `approx_kl`, `entropy`, `advantages`, `returns`, and all losses.
  - Fused AdamW on CUDA, optional `torch.compile(mode="default")`, large minibatches,
    and true multi-GPU DDP (`torch.distributed` + `torch.multiprocessing`) where every
    GPU runs its own `NativeCivRLGPUEnv` batch + DDP-synchronized PPO updates.
  - Optional masked-logit policy distillation (`Deep-128` teacher -> `Lite-64` student).
  - `AdaptiveCurriculumTracker` balancing GPU-vs-Real-BNW share by training decisions
    AND gradient-norm contribution (not naive episode counts).
  - Direct `.cvfc v1` export compatible with `scripts/fc_eval.py --mode gpu_transfer`
    plus clean `telemetry/gpu_rl_updates.jsonl` logging.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from civ_ai.civ5.civrl_gpu.native_env import NativeCivRLGPUEnv
from civ_ai.civ5.models.pure_civformer import (
    PureCivFormer,
    distill_kl_loss,
    export_cvfc_binary,
    hl_gauss_loss,
    load_cvfc_binary,
    make_pure_civformer_lite,
)

# Full allocated GCP Spot VM hourly rates (never fractional GPU pricing)
COST_A2_HIGHGPU_1G_USD_HR: float = 1.85
COST_A2_HIGHGPU_2G_USD_HR: float = 3.70

# Maximum concurrent player seats tracked in per-seat GAE & memory buffers (supports 2..8 civs)
MAX_SEATS: int = 8
D_PRIV_FEAT: int = 64


def extract_privileged_state_vec(
    state: Dict[str, Any],
    cur_seat: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Build `[B, 64]` unmasked omniscient global feature vector for training-only Privileged Critic.

    Strictly training-only (NEVER fed to deployed actor or exported to `.cvfc`).
    Rotates all player slots relative to `cur_seat` (slot 0 = self, slots 1..5 = rivals).
    Zero host syncs (pure vectorized GPU ops).
    """
    turn = state["turn"].to(device=device, dtype=torch.float32)
    B = int(turn.shape[0])
    P = int(state["p_alive"].shape[1])
    P_use = min(P, 6)
    s0 = cur_seat.to(device=device, dtype=torch.int64).clamp(0, max(0, P - 1))
    offs = torch.arange(P_use, device=device, dtype=torch.int64).unsqueeze(0)  # [1, P_use]
    rot = (s0.unsqueeze(1) + offs) % P  # [B, P_use]
    b_idx = torch.arange(B, device=device, dtype=torch.int64).unsqueeze(1)

    p_alive = state["p_alive"].to(device=device, dtype=torch.float32)[b_idx, rot]
    p_gold = (state["p_gold"].to(device=device, dtype=torch.float32)[b_idx, rot] / 500.0).clamp(-4.0, 4.0)
    p_sci = (state["p_sci"].to(device=device, dtype=torch.float32)[b_idx, rot] / 200.0).clamp(0.0, 5.0)
    p_techs = (state["p_techs"].to(device=device, dtype=torch.float32)[b_idx, rot] / 80.0).clamp(0.0, 1.5)
    p_score = (state["p_score"].to(device=device, dtype=torch.float32)[b_idx, rot] / 1000.0).clamp(0.0, 5.0)
    p_apollo = state["p_apollo_done"].to(device=device, dtype=torch.float32)[b_idx, rot]
    p_ss = (state["p_ss_parts"].to(device=device, dtype=torch.float32)[b_idx, rot] / 6.0).clamp(0.0, 1.5)

    # Aggregate true unmasked per-player city count, total pop, and unit combat power
    c_alive = state["c_alive"].to(device=device, dtype=torch.bool)
    c_owner = state["c_owner"].to(device=device, dtype=torch.int64).clamp(0, P - 1)
    c_pop = state["c_pop"].to(device=device, dtype=torch.float32) * c_alive.float()
    c_cnt_all = torch.zeros((B, P), dtype=torch.float32, device=device)
    c_pop_all = torch.zeros((B, P), dtype=torch.float32, device=device)
    c_cnt_all.scatter_add_(1, c_owner, c_alive.float())
    c_pop_all.scatter_add_(1, c_owner, c_pop)
    p_cities = (c_cnt_all[b_idx, rot] / 10.0).clamp(0.0, 4.0)
    p_pop = (c_pop_all[b_idx, rot] / 60.0).clamp(0.0, 4.0)

    u_alive = state["u_alive"].to(device=device, dtype=torch.bool)
    u_owner = state["u_owner"].to(device=device, dtype=torch.int64).clamp(0, P - 1)
    u_str = torch.maximum(
        state["u_combat_str"].to(device=device, dtype=torch.float32),
        state["u_ranged_str"].to(device=device, dtype=torch.float32),
    ) * (state["u_hp"].to(device=device, dtype=torch.float32) / 100.0).clamp(0.0, 1.0) * u_alive.float()
    u_pow_all = torch.zeros((B, P), dtype=torch.float32, device=device)
    u_pow_all.scatter_add_(1, u_owner, u_str)
    p_mil = (u_pow_all[b_idx, rot] / 400.0).clamp(0.0, 5.0)

    # Pack 6 players x 10 features = 60 + 4 global/self scalars = 64 floats
    per_p = torch.stack(
        (p_alive, p_cities, p_pop, p_mil, p_sci, p_gold, p_techs, p_score, p_apollo, p_ss), dim=-1
    )  # [B, P_use, 10]
    out = torch.zeros((B, D_PRIV_FEAT), dtype=torch.float32, device=device)
    out[:, : P_use * 10] = per_p.reshape(B, P_use * 10)
    b_1d = torch.arange(B, device=device, dtype=torch.int64)
    out[:, 60] = (turn / 330.0).clamp(0.0, 2.0)
    out[:, 61] = (state["p_bankrupt_turns"].to(device=device, dtype=torch.float32)[b_1d, s0] / 50.0).clamp(0.0, 4.0)
    out[:, 62] = (state["p_unhappy_turns"].to(device=device, dtype=torch.float32)[b_1d, s0] / 50.0).clamp(0.0, 4.0)
    out[:, 63] = (state["p_era"].to(device=device, dtype=torch.float32)[b_1d, s0] / 7.0).clamp(0.0, 1.5)
    return out


class PrivilegedCriticHead(nn.Module):
    """Training-only omniscient HL-Gauss critic head (NEVER exported to `.cvfc`)."""

    def __init__(self, d_model: int, d_mem: int, d_priv: int = D_PRIV_FEAT, hl_bins: int = 51) -> None:
        super().__init__()
        d_in = 2 * d_model + d_mem + d_priv
        self.fc1 = nn.Linear(d_in, 256)
        self.ln1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, 256)
        self.ln2 = nn.LayerNorm(256)
        self.v_win_head = nn.Linear(256, hl_bins)

    def forward(
        self,
        h_world: torch.Tensor,
        world_summary: torch.Tensor,
        mem_next: torch.Tensor,
        priv_feat: torch.Tensor,
        win_supports: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Detach world representations if desired? Keep flowing to critic trunk; actor stays FoW-pure!
        state = torch.cat([h_world[:, 0, :], mem_next, world_summary, priv_feat.to(dtype=h_world.dtype)], dim=-1)
        h = F.silu(self.ln1(self.fc1(state)))
        h = F.silu(self.ln2(self.fc2(h)))
        logits = self.v_win_head(h)
        probs = F.softmax(logits.float(), dim=-1)
        v_win = (probs * win_supports.to(device=logits.device)).sum(dim=-1)
        return logits, v_win


def _usd_per_1m(rate_per_s: float, hourly_usd: float) -> float:
    if rate_per_s <= 0.0:
        return 0.0
    return (1_000_000.0 / rate_per_s) * (hourly_usd / 3600.0)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _autocast_ctx(device: torch.device, use_bf16: bool):
    if not use_bf16:
        return nullcontext()
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "mps":
        return torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)
    return nullcontext()


def _sample_legal_actions_fp32(
    logits: torch.Tensor,
    cand_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample legal actions strictly in FP32 with zero NaN on degenerate rows."""
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        legal = cand_mask.to(dtype=torch.bool)
        any_legal = legal.any(dim=-1, keepdim=True)
        safe_legal = torch.where(any_legal, legal, torch.ones_like(legal))
        masked_logits = logits.float().masked_fill(~safe_legal, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        probs = log_probs.exp()
        actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
        act_logp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        return actions, act_logp


def _masked_distill_kl_fp32(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    m_valid: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Strict FP32, autograd-NaN-free masked KL(teacher || student) * T^2.

    Computed strictly on valid rows (`m_valid`) with >= 2 legal actions (`cand_mask`).
    When `K == 1` or a row has <= 1 legal action (forced move), contributes exact `0.0`
    loss and `0.0` gradient without ever producing NaNs.
    """
    with torch.amp.autocast(device_type=student_logits.device.type, enabled=False):
        s_f = student_logits.float()
        t_f = teacher_logits.detach().float()
        legal = cand_mask.to(device=s_f.device, dtype=torch.bool)
        valid_row = m_valid.to(device=s_f.device, dtype=torch.bool)

        if s_f.shape[-1] <= 1:
            # Keep graph-connected exact zero when K == 1
            return s_f.sum() * 0.0

        legal_cnt = legal.sum(dim=-1)
        active_row = valid_row & (legal_cnt >= 2)
        active_legal = legal & active_row.unsqueeze(-1)

        # Every row gets at least one finite slot in safe_legal so log_softmax never sees all -inf
        fallback_mask = torch.zeros_like(legal)
        fallback_mask[..., 0] = True
        safe_legal = torch.where(active_row.unsqueeze(-1), active_legal, fallback_mask)

        # Sanitize inactive/masked slots BEFORE dividing/softmax so NaN/inf never enters backward!
        t = max(float(temperature), 1e-4)
        zeros_s = torch.zeros_like(s_f)
        s_clean = torch.where(active_legal, s_f, zeros_s)
        t_clean = torch.where(
            active_legal,
            torch.nan_to_num(t_f, nan=0.0, posinf=0.0, neginf=0.0),
            zeros_s,
        )

        neg_inf_fill = torch.full_like(s_clean, -1e9)
        s_scaled = torch.where(safe_legal, (s_clean / t).clamp(-1e4, 1e4), neg_inf_fill)
        t_scaled = torch.where(safe_legal, (t_clean / t).clamp(-1e4, 1e4), neg_inf_fill)

        t_probs = F.softmax(t_scaled, dim=-1)
        t_log_probs = F.log_softmax(t_scaled, dim=-1)
        s_log_probs = F.log_softmax(s_scaled, dim=-1)

        t_p_masked = torch.where(active_legal, t_probs, zeros_s)
        diff_lp = torch.where(active_legal, t_log_probs - s_log_probs, zeros_s)
        kl_per_row = (t_p_masked * diff_lp).sum(dim=-1).clamp(min=0.0) * (t * t)
        kl_per_row = torch.where(active_row, kl_per_row, torch.zeros_like(kl_per_row))

        denom = active_row.float().sum().clamp(min=1.0)
        return kl_per_row.sum() / denom


def compute_per_seat_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    seat_ids: torch.Tensor,
    winner: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    last_values: Optional[torch.Tensor] = None,
    last_seat_ids: Optional[torch.Tensor] = None,
    overflow_mask: Optional[torch.Tensor] = None,
    p_terminal_reward: Optional[torch.Tensor] = None,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    max_seats: int = MAX_SEATS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast vectorized per-seat GAE in strict FP32 (zero Python loop over `B` or `S`).

    Contract:
      - `rewards [T, B]`: dense / potential step rewards for `seat_ids[t, b]` ONLY.
      - `dones [T, B]`: True on the terminal step of an episode.
      - `winner [T, B]`: winning seat in `0..max_seats-1` on terminal steps, else `-1` (draw/non-terminal).
      - `p_terminal_reward [T, B, P]` (optional): per-seat terminal outcome override from C++;
        where nonzero on a terminal step, used directly instead of the canonical `+1/-1` from `winner`.
      - On every terminal step (`dones[t, b] == True`), ALL seats reset their future bootstrap
        (`next_val[b, :] = 0`, `next_gae[b, :] = 0`) and receive their exact episode terminal
        outcome (`pending_term[b, p] = +1` if `p == winner` else `-1`, or `0` on draw/overflow),
        which is applied to each seat's own last valid step in that episode!
      - Any step with `valid_mask[t, b] == False` produces `adv=0, ret=0` and acts as a hard
        barrier for its seat so invalid/overflowed steps never leak backward.
    """
    dev = rewards.device
    T, B = int(rewards.shape[0]), int(rewards.shape[1])
    S = int(max_seats)

    rewards_f = rewards.detach().float()
    values_f = values.detach().float()
    dones_b = dones.to(device=dev, dtype=torch.bool)
    seat_ids_l = seat_ids.to(device=dev, dtype=torch.int64).clamp(0, S - 1)
    winner_l = winner.to(device=dev, dtype=torch.int64)
    valid_b = (
        torch.ones((T, B), dtype=torch.bool, device=dev)
        if valid_mask is None
        else valid_mask.to(device=dev, dtype=torch.bool)
    )
    ovf_b = (
        torch.zeros((T, B), dtype=torch.bool, device=dev)
        if overflow_mask is None
        else overflow_mask.to(device=dev, dtype=torch.bool)
    )

    p_term_pad: Optional[torch.Tensor] = None
    if p_terminal_reward is not None:
        pt = p_terminal_reward.detach().to(device=dev, dtype=torch.float32)
        P_in = int(pt.shape[-1])
        if P_in == S:
            p_term_pad = pt
        elif P_in > S:
            p_term_pad = pt[..., :S]
        else:
            p_term_pad = torch.zeros((T, B, S), dtype=torch.float32, device=dev)
            p_term_pad[..., :P_in].copy_(pt)

    b_idx = torch.arange(B, dtype=torch.int64, device=dev)
    seat_arange = torch.arange(S, dtype=torch.int64, device=dev).unsqueeze(0)  # [1, S]
    zeros_b = torch.zeros((B,), dtype=torch.float32, device=dev)
    zeros_bs = torch.zeros((B, S), dtype=torch.float32, device=dev)
    ones_bs = torch.ones((B, S), dtype=torch.float32, device=dev)
    neg_ones_bs = -ones_bs

    next_val = torch.zeros((B, S), dtype=torch.float32, device=dev)
    next_gae = torch.zeros((B, S), dtype=torch.float32, device=dev)
    pending_term = torch.zeros((B, S), dtype=torch.float32, device=dev)

    if last_values is not None:
        lv = last_values.detach().to(device=dev, dtype=torch.float32)
        if lv.dim() == 2:
            P_lv = min(S, int(lv.shape[1]))
            next_val[:, :P_lv].copy_(lv[:, :P_lv])
        elif lv.dim() == 1:
            if last_seat_ids is not None:
                ls = last_seat_ids.to(device=dev, dtype=torch.int64).clamp(0, S - 1)
                next_val[b_idx, ls] = lv
            else:
                next_val.copy_(lv.unsqueeze(1).expand(B, S))
        else:
            raise ValueError(f"last_values must be 1D [B] or 2D [B, S], got shape {tuple(lv.shape)}")

    advantages = torch.zeros((T, B), dtype=torch.float32, device=dev)
    returns = torch.zeros((T, B), dtype=torch.float32, device=dev)

    for t in range(T - 1, -1, -1):
        d_t = dones_b[t]
        v_t = valid_b[t]
        s_t = seat_ids_l[t]
        w_t = winner_l[t]
        d_bs = d_t.unsqueeze(1)

        # Episode boundary: isolate ALL seats from future episodes & register terminal outcome
        next_val = torch.where(d_bs, zeros_bs, next_val)
        next_gae = torch.where(d_bs, zeros_bs, next_gae)

        has_win = d_t & (w_t >= 0) & (~ovf_b[t])
        term_from_w = torch.where(seat_arange == w_t.unsqueeze(1), ones_bs, neg_ones_bs)
        term_row = torch.where(has_win.unsqueeze(1), term_from_w, zeros_bs)
        if p_term_pad is not None:
            pt_t = p_term_pad[t]
            use_pt = d_t & (~ovf_b[t]) & (pt_t.abs().sum(dim=-1) > 0.0)
            term_row = torch.where(use_pt.unsqueeze(1), pt_t, term_row)

        pending_term = torch.where(d_bs, term_row, pending_term)

        # Gather acting seat's own future state & pending terminal reward
        nv_s = next_val[b_idx, s_t]
        ng_s = next_gae[b_idx, s_t]
        pt_s = pending_term[b_idx, s_t]

        r_eff = torch.where(v_t, rewards_f[t] + pt_s, zeros_b)
        val_t = torch.where(v_t, values_f[t], zeros_b)
        delta = r_eff + gamma * nv_s - val_t
        gae = torch.where(v_t, delta + gamma * gae_lambda * ng_s, zeros_b)
        ret = torch.where(v_t, gae + val_t, zeros_b)

        advantages[t].copy_(gae)
        returns[t].copy_(ret)

        # Update ONLY acting seat's chain; invalid steps act as hard barrier for their seat
        next_val[b_idx, s_t] = torch.where(v_t, val_t, zeros_b)
        next_gae[b_idx, s_t] = torch.where(v_t, gae, zeros_b)
        pending_term[b_idx, s_t] = torch.where(v_t, zeros_b, pt_s)

    return advantages, returns


# ============================================================================
# Compact Zero-Copy GPU-Resident Rollout Buffer (Zero world_rel!)
# ============================================================================

class CompactGPURolloutBuffer:
    """Zero-copy on-device rollout buffer using compact dtypes (`world_side` int8,
    `uint8`/`int16` indices, BF16 features on CUDA) and strict FP32 RL scalars.
    """

    def __init__(
        self,
        rollout_len: int,
        batch_size: int,
        max_cands: int,
        d_mem: int,
        device: torch.device,
        *,
        feat_dtype: Optional[torch.dtype] = None,
        max_seats: int = MAX_SEATS,
    ) -> None:
        self.T = int(rollout_len)
        self.B = int(batch_size)
        self.K = int(max_cands)
        self.d_mem = int(d_mem)
        self.max_seats = int(max_seats)
        self.device = device
        if feat_dtype is None:
            feat_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.feat_dtype = feat_dtype

        T, B, K, S = self.T, self.B, self.K, self.max_seats
        # Compact observation tensors (NO 32 KB/env world_rel!)
        self.world_feat = torch.empty((T, B, 64, 24), dtype=feat_dtype, device=device)
        self.world_type = torch.empty((T, B, 64), dtype=torch.uint8, device=device)
        self.world_mask = torch.empty((T, B, 64), dtype=torch.bool, device=device)
        self.world_hex_qr = torch.empty((T, B, 64, 2), dtype=torch.int16, device=device)
        self.world_side = torch.empty((T, B, 64), dtype=torch.int8, device=device)
        self.mem_prev = torch.empty((T, B, self.d_mem), dtype=feat_dtype, device=device)

        self.act_feat = torch.empty((T, B, 16), dtype=feat_dtype, device=device)
        self.act_qr = torch.empty((T, B, 2), dtype=torch.int16, device=device)
        self.sub_id = torch.empty((T, B), dtype=torch.uint8, device=device)

        self.cand_feat = torch.empty((T, B, K, 16), dtype=feat_dtype, device=device)
        self.cand_verb = torch.empty((T, B, K), dtype=torch.int16, device=device)
        self.cand_ptr = torch.empty((T, B, K), dtype=torch.int16, device=device)
        self.cand_rel_qr = torch.empty((T, B, K, 2), dtype=torch.int16, device=device)
        self.cand_mask = torch.empty((T, B, K), dtype=torch.bool, device=device)
        self.priv_feat = torch.zeros((T, B, D_PRIV_FEAT), dtype=feat_dtype, device=device)

        # Strict FP32 RL transition scalars + per-seat / terminal metadata
        self.actions = torch.empty((T, B), dtype=torch.int64, device=device)
        self.old_logp = torch.empty((T, B), dtype=torch.float32, device=device)
        self.values = torch.empty((T, B), dtype=torch.float32, device=device)
        self.rewards = torch.empty((T, B), dtype=torch.float32, device=device)
        self.dones = torch.zeros((T, B), dtype=torch.bool, device=device)
        self.valid_mask = torch.ones((T, B), dtype=torch.bool, device=device)
        self.overflow_mask = torch.zeros((T, B), dtype=torch.bool, device=device)
        self.seat_ids = torch.zeros((T, B), dtype=torch.int64, device=device)
        self.winner = torch.full((T, B), -1, dtype=torch.int64, device=device)
        self.p_terminal_reward = torch.zeros((T, B, S), dtype=torch.float32, device=device)

        self.advantages = torch.empty((T, B), dtype=torch.float32, device=device)
        self.returns = torch.empty((T, B), dtype=torch.float32, device=device)

    def store_obs(
        self,
        t: int,
        obs: Dict[str, torch.Tensor],
        mem_prev: torch.Tensor,
        priv_feat: Optional[torch.Tensor] = None,
    ) -> None:
        ws = obs["world_side"] if "world_side" in obs else obs["world_rel"][:, 0, :].to(torch.int8)
        self.world_feat[t].copy_(obs["world_feat"])
        self.world_type[t].copy_(obs["world_type"])
        self.world_mask[t].copy_(obs["world_mask"])
        self.world_hex_qr[t].copy_(obs["world_hex_qr"])
        self.world_side[t].copy_(ws)
        self.mem_prev[t].copy_(mem_prev)
        self.act_feat[t].copy_(obs["act_feat"])
        self.act_qr[t].copy_(obs["act_qr"])
        self.sub_id[t].copy_(obs["sub_id"])
        self.cand_feat[t].copy_(obs["cand_feat"])
        self.cand_verb[t].copy_(obs["cand_verb"])
        self.cand_ptr[t].copy_(obs["cand_ptr"])
        self.cand_rel_qr[t].copy_(obs["cand_rel_qr"])
        self.cand_mask[t].copy_(obs["cand_mask"])
        if priv_feat is not None:
            self.priv_feat[t].copy_(priv_feat)

    def store_step(
        self,
        t: int,
        actions: torch.Tensor,
        old_logp: torch.Tensor,
        values: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        valid_mask: torch.Tensor,
        seat_ids: Optional[torch.Tensor] = None,
        winner: Optional[torch.Tensor] = None,
        overflow_mask: Optional[torch.Tensor] = None,
        p_terminal_reward: Optional[torch.Tensor] = None,
    ) -> None:
        self.actions[t].copy_(actions)
        self.old_logp[t].copy_(old_logp.float())
        self.values[t].copy_(values.float())
        self.rewards[t].copy_(rewards.float())
        self.dones[t].copy_(dones)
        self.valid_mask[t].copy_(valid_mask)
        if seat_ids is not None:
            self.seat_ids[t].copy_(seat_ids.to(torch.int64).clamp(0, self.max_seats - 1))
        else:
            self.seat_ids[t].zero_()
        if winner is not None:
            self.winner[t].copy_(winner.to(torch.int64))
        else:
            self.winner[t].fill_(-1)
        if overflow_mask is not None:
            self.overflow_mask[t].copy_(overflow_mask.to(torch.bool))
        else:
            self.overflow_mask[t].zero_()
        self.p_terminal_reward[t].zero_()
        if p_terminal_reward is not None:
            p_in = min(self.max_seats, int(p_terminal_reward.shape[-1]))
            self.p_terminal_reward[t, :, :p_in].copy_(p_terminal_reward[:, :p_in].float())

    def compute_per_seat_gae(
        self,
        last_values: torch.Tensor,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        *,
        last_seat_ids: Optional[torch.Tensor] = None,
        use_p_terminal_reward: bool = True,
    ) -> None:
        """Vectorized per-seat GPU GAE in strict FP32 with terminal propagation & overflow barriers."""
        adv, ret = compute_per_seat_gae(
            rewards=self.rewards,
            values=self.values,
            dones=self.dones,
            seat_ids=self.seat_ids,
            winner=self.winner,
            valid_mask=self.valid_mask,
            last_values=last_values,
            last_seat_ids=last_seat_ids,
            overflow_mask=self.overflow_mask,
            p_terminal_reward=(self.p_terminal_reward if use_p_terminal_reward else None),
            gamma=gamma,
            gae_lambda=gae_lambda,
            max_seats=self.max_seats,
        )
        self.advantages.copy_(adv)
        self.returns.copy_(ret)

    def compute_gae(
        self,
        last_value: torch.Tensor,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        *,
        last_seat_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Vectorized GPU GAE in strict FP32 (delegates to `compute_per_seat_gae`)."""
        self.compute_per_seat_gae(
            last_value,
            gamma=gamma,
            gae_lambda=gae_lambda,
            last_seat_ids=last_seat_ids,
        )

    def nbytes(self) -> int:
        return sum(
            v.numel() * v.element_size()
            for v in self.__dict__.values()
            if isinstance(v, torch.Tensor)
        )

    def bytes_per_step_env(self) -> float:
        return float(self.nbytes()) / float(max(1, self.T * self.B))

    def flat_views(self) -> Dict[str, torch.Tensor]:
        N = self.T * self.B
        return {
            "world_feat": self.world_feat.reshape(N, 64, 24),
            "world_type": self.world_type.reshape(N, 64),
            "world_mask": self.world_mask.reshape(N, 64),
            "world_hex_qr": self.world_hex_qr.reshape(N, 64, 2),
            "world_side": self.world_side.reshape(N, 64),
            "mem_prev": self.mem_prev.reshape(N, self.d_mem),
            "act_feat": self.act_feat.reshape(N, 16),
            "act_qr": self.act_qr.reshape(N, 2),
            "sub_id": self.sub_id.reshape(N),
            "cand_feat": self.cand_feat.reshape(N, self.K, 16),
            "cand_verb": self.cand_verb.reshape(N, self.K),
            "cand_ptr": self.cand_ptr.reshape(N, self.K),
            "cand_rel_qr": self.cand_rel_qr.reshape(N, self.K, 2),
            "cand_mask": self.cand_mask.reshape(N, self.K),
            "priv_feat": self.priv_feat.reshape(N, D_PRIV_FEAT),
            "actions": self.actions.reshape(N),
            "old_logp": self.old_logp.reshape(N),
            "advantages": self.advantages.reshape(N),
            "returns": self.returns.reshape(N),
            "valid_mask": self.valid_mask.reshape(N),
            "seat_ids": self.seat_ids.reshape(N),
        }


# ============================================================================
# Adaptive GPU-vs-Real-BNW Curriculum Tracker (Decisions + Gradient Norms!)
# ============================================================================

@dataclass
class AdaptiveCurriculumTracker:
    """Dynamically adjusts GPU-vs-Real-BNW sampling share based on BOTH training
    decisions AND gradient-norm contribution (never naive episode counts!).
    """

    target_gpu_decision_share: float = 0.80
    target_gpu_grad_share: float = 0.70
    gpu_sampling_share: float = 0.80
    min_gpu_share: float = 0.10
    max_gpu_share: float = 0.95
    adapt_rate: float = 0.20
    grad_weight: float = 0.50
    ema_alpha: float = 0.25

    gpu_decisions: int = 0
    real_bnw_decisions: int = 0
    gpu_grad_l2: float = 0.0
    real_bnw_grad_l2: float = 0.0

    _ema_gpu_dec: float = 0.0
    _ema_bnw_dec: float = 0.0
    _ema_gpu_grad: float = 0.0
    _ema_bnw_grad: float = 0.0
    _has_gpu: bool = False
    _has_bnw: bool = False

    def record_gpu(self, decisions: int, grad_l2: float) -> None:
        d = max(0, int(decisions))
        g = max(0.0, float(grad_l2))
        self.gpu_decisions += d
        self.gpu_grad_l2 += g
        if not self._has_gpu:
            self._ema_gpu_dec = float(d)
            self._ema_gpu_grad = g
            self._has_gpu = True
        else:
            a = self.ema_alpha
            self._ema_gpu_dec = (1.0 - a) * self._ema_gpu_dec + a * float(d)
            self._ema_gpu_grad = (1.0 - a) * self._ema_gpu_grad + a * g

    def record_real_bnw(self, decisions: int, grad_l2: float) -> None:
        d = max(0, int(decisions))
        g = max(0.0, float(grad_l2))
        self.real_bnw_decisions += d
        self.real_bnw_grad_l2 += g
        if not self._has_bnw:
            self._ema_bnw_dec = float(d)
            self._ema_bnw_grad = g
            self._has_bnw = True
        else:
            a = self.ema_alpha
            self._ema_bnw_dec = (1.0 - a) * self._ema_bnw_dec + a * float(d)
            self._ema_bnw_grad = (1.0 - a) * self._ema_bnw_grad + a * g

    def gpu_decision_share(self, *, ema: bool = True) -> float:
        if ema and (self._ema_gpu_dec + self._ema_bnw_dec) > 0.0:
            return self._ema_gpu_dec / (self._ema_gpu_dec + self._ema_bnw_dec)
        tot = self.gpu_decisions + self.real_bnw_decisions
        return float(self.gpu_decisions) / float(tot) if tot > 0 else self.gpu_sampling_share

    def gpu_grad_share(self, *, ema: bool = True) -> float:
        if ema and (self._ema_gpu_grad + self._ema_bnw_grad) > 0.0:
            return self._ema_gpu_grad / (self._ema_gpu_grad + self._ema_bnw_grad)
        tot = self.gpu_grad_l2 + self.real_bnw_grad_l2
        return self.gpu_grad_l2 / tot if tot > 0.0 else self.gpu_sampling_share

    def update_sampling_share(self) -> float:
        """Rebalance `gpu_sampling_share` using BOTH decision share and gradient-norm share."""
        dec_share = self.gpu_decision_share(ema=True)
        grad_share = self.gpu_grad_share(ema=True)
        dec_err = self.target_gpu_decision_share - dec_share
        grad_err = self.target_gpu_grad_share - grad_share
        w_g = min(max(self.grad_weight, 0.0), 1.0)
        combined_err = (1.0 - w_g) * dec_err + w_g * grad_err
        new_share = self.gpu_sampling_share + self.adapt_rate * combined_err
        self.gpu_sampling_share = min(max(new_share, self.min_gpu_share), self.max_gpu_share)
        return self.gpu_sampling_share

    def snapshot(self) -> Dict[str, Any]:
        return {
            "gpu_sampling_share": round(self.gpu_sampling_share, 4),
            "gpu_decisions": int(self.gpu_decisions),
            "real_bnw_decisions": int(self.real_bnw_decisions),
            "gpu_grad_l2": round(self.gpu_grad_l2, 4),
            "real_bnw_grad_l2": round(self.real_bnw_grad_l2, 4),
            "observed_gpu_decision_share": round(self.gpu_decision_share(ema=True), 4),
            "observed_gpu_grad_share": round(self.gpu_grad_share(ema=True), 4),
        }


# ============================================================================
# Policy+Value Wrapper (DDP & torch.compile Safe!)
# ============================================================================

def freeze_unused_bc_aux_heads(model: PureCivFormer) -> None:
    """Freeze BC-only auxiliary heads unused in GPU RL so AdamW and DDP
    (`find_unused_parameters=False`) never track dead BC parameters.
    """
    th = model.training_heads
    for name in (
        "v_shape_head",
        "rank_head",
        "aux_trunk",
        "clock_head",
        "win_type_head",
        "vts_future_head",
        "ent_aux_fc1",
        "ent_aux_fc2",
        "mask_recon_fc1",
        "mask_recon_fc2",
    ):
        mod = getattr(th, name, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad_(False)
    if hasattr(th, "mask_token_emb"):
        th.mask_token_emb.requires_grad_(False)


WORLD_BACKBONE_ATTRS: Tuple[str, ...] = (
    "world_in_fc1",
    "world_in_fc2",
    "world_type_emb",
    "world_in_norm",
    "mem_to_tok",
    "plan_fc1",
    "plan_fc2",
    "plan_basis",
    "world_blocks",
    "world_final_norm",
    "world_pma",
    "mem_gru",
)


def freeze_world_backbone(model: PureCivFormer) -> int:
    """Freeze shared world-encoder backbone (strictly requires_grad=False so AdamW
    applies exact 0.0 momentum & 0.0 weight decay), training only action-scoring + critic heads.
    """
    n_frozen = 0
    for attr in WORLD_BACKBONE_ATTRS:
        obj = getattr(model, attr, None)
        if isinstance(obj, nn.Parameter):
            obj.requires_grad_(False)
            n_frozen += obj.numel()
        elif isinstance(obj, nn.Module):
            for p in obj.parameters():
                p.requires_grad_(False)
                n_frozen += p.numel()
    return n_frozen


def _unpack_rel_2bit_gpu(rel_packed: torch.Tensor) -> torch.Tensor:
    """Unpack `[B, 1024]` uint8 2-bit relation codes -> `[B, 64, 64]` uint8 on device."""
    B = int(rel_packed.shape[0])
    p = rel_packed.to(dtype=torch.uint8)
    b0 = p & 0x03
    b1 = (p >> 2) & 0x03
    b2 = (p >> 4) & 0x03
    b3 = (p >> 6) & 0x03
    return torch.stack((b0, b1, b2, b3), dim=-1).reshape(B, 64, 64)


class RealBNWPreservationBank:
    """GPU-resident real-BNW `.fct1` decision bank with precomputed frozen reference logits
    across all 15 subsystems for zero-forgetting KL preservation during GPU RL.
    """

    def __init__(
        self,
        bank_path: Union[str, os.PathLike[str]],
        ref_model: PureCivFormer,
        device: torch.device,
        use_bf16: bool = True,
    ) -> None:
        p = Path(bank_path)
        if str(p).endswith(".pt"):
            raw = torch.load(p, map_location="cpu", weights_only=False)
            data = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)) for k, v in raw.items()}
        else:
            with np.load(p) as z:
                data = {k: z[k] for k in z.files}

        self.device = device
        self.N = int(data["sub_id"].shape[0])
        self.K = int(data["cand_mask"].shape[1])
        feat_dt = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32

        self.world_feat = torch.from_numpy(data["world_feat"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.world_type = torch.from_numpy(data["world_type"].astype(np.uint8, copy=False)).to(device=device)
        self.world_mask = torch.from_numpy(data["world_mask"].astype(np.bool_, copy=False)).to(device=device)
        self.world_hex_qr = torch.from_numpy(data["world_hex_qr"].astype(np.int16, copy=False)).to(device=device)
        if "world_rel_packed" in data:
            self.world_rel_packed: Optional[torch.Tensor] = torch.from_numpy(
                data["world_rel_packed"].astype(np.uint8, copy=False)
            ).to(device=device)
            self.world_rel_full: Optional[torch.Tensor] = None
        else:
            self.world_rel_packed = None
            self.world_rel_full = torch.from_numpy(data["world_rel"].astype(np.uint8, copy=False)).to(device=device)
        self.mem_prev = torch.from_numpy(data["mem_prev"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.act_feat = torch.from_numpy(data["act_feat"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.act_qr = torch.from_numpy(data["act_qr"].astype(np.int16, copy=False)).to(device=device)
        self.sub_id = torch.from_numpy(data["sub_id"].astype(np.uint8, copy=False)).to(device=device)
        self.cand_feat = torch.from_numpy(data["cand_feat"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.cand_verb = torch.from_numpy(data["cand_verb"].astype(np.uint8, copy=False)).to(device=device)
        self.cand_ptr = torch.from_numpy(data["cand_ptr"].astype(np.int8, copy=False)).to(device=device)
        self.cand_rel_qr = torch.from_numpy(data["cand_rel_qr"].astype(np.int16, copy=False)).to(device=device)
        self.cand_mask = torch.from_numpy(data["cand_mask"].astype(np.bool_, copy=False)).to(device=device)

        mw_arr = data["map_w"].astype(np.int64) if "map_w" in data else np.full((self.N,), 66, dtype=np.int64)
        uniq_mw = np.unique(mw_arr)
        self.map_w = int(uniq_mw[0]) if len(uniq_mw) == 1 else int(np.bincount(np.maximum(mw_arr, 0)).argmax())

        # Precompute exact FP32 reference logits ONCE at startup (zero per-step teacher overhead!)
        self.ref_logits = torch.empty((self.N, self.K), dtype=torch.float32, device=device)
        was_train = ref_model.training
        ref_model.eval()
        with torch.no_grad():
            bs = 512
            for s in range(0, self.N, bs):
                e = min(self.N, s + bs)
                wrel = (
                    _unpack_rel_2bit_gpu(self.world_rel_packed[s:e])
                    if self.world_rel_packed is not None
                    else self.world_rel_full[s:e]
                )
                H_w, _, _ = ref_model.encode_world(
                    self.world_feat[s:e].float(),
                    self.world_type[s:e],
                    self.world_mask[s:e],
                    self.world_hex_qr[s:e],
                    world_rel=wrel,
                    mem_prev=self.mem_prev[s:e].float(),
                    map_w=self.map_w,
                    use_sdpa=True,
                )
                lg = ref_model.score_actions(
                    H_w,
                    self.world_mask[s:e],
                    self.world_hex_qr[s:e],
                    self.act_feat[s:e].float(),
                    self.act_qr[s:e],
                    self.sub_id[s:e],
                    self.cand_feat[s:e].float(),
                    self.cand_verb[s:e],
                    self.cand_ptr[s:e],
                    self.cand_rel_qr[s:e],
                    self.cand_mask[s:e],
                    map_w=self.map_w,
                    use_sdpa=True,
                )
                self.ref_logits[s:e] = lg.float()
        if was_train:
            ref_model.train()

    def sample_kl_loss(
        self,
        student_model: PureCivFormer,
        batch_size: int,
        *,
        use_bf16: bool = True,
        freeze_backbone: bool = False,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        b = min(int(batch_size), self.N)
        idx = torch.randint(0, self.N, (b,), device=self.device)
        wrel = (
            _unpack_rel_2bit_gpu(self.world_rel_packed[idx])
            if self.world_rel_packed is not None
            else self.world_rel_full[idx]
        )
        wf = self.world_feat[idx] if use_bf16 else self.world_feat[idx].float()
        mp = self.mem_prev[idx] if use_bf16 else self.mem_prev[idx].float()
        af = self.act_feat[idx] if use_bf16 else self.act_feat[idx].float()
        cf = self.cand_feat[idx] if use_bf16 else self.cand_feat[idx].float()
        with _autocast_ctx(self.device, use_bf16):
            if freeze_backbone:
                with torch.no_grad():
                    H_w, _, _ = student_model.encode_world(
                        wf,
                        self.world_type[idx],
                        self.world_mask[idx],
                        self.world_hex_qr[idx],
                        world_rel=wrel,
                        mem_prev=mp,
                        map_w=self.map_w,
                        use_sdpa=True,
                    )
            else:
                H_w, _, _ = student_model.encode_world(
                    wf,
                    self.world_type[idx],
                    self.world_mask[idx],
                    self.world_hex_qr[idx],
                    world_rel=wrel,
                    mem_prev=mp,
                    map_w=self.map_w,
                    use_sdpa=True,
                )
            s_logits = student_model.score_actions(
                H_w,
                self.world_mask[idx],
                self.world_hex_qr[idx],
                af,
                self.act_qr[idx],
                self.sub_id[idx],
                cf,
                self.cand_verb[idx],
                self.cand_ptr[idx],
                self.cand_rel_qr[idx],
                self.cand_mask[idx],
                map_w=self.map_w,
                use_sdpa=True,
            )
        valid_all = torch.ones((b,), dtype=torch.bool, device=self.device)
        return _masked_distill_kl_fp32(
            s_logits,
            self.ref_logits[idx],
            self.cand_mask[idx],
            valid_all,
            temperature=temperature,
        )


class PolicyValueForward(nn.Module):
    """Single-`forward()` Policy+Value module over `PureCivFormer` so BOTH
    `DistributedDataParallel` hooks and `torch.compile` capture the full RL graph.
    """

    def __init__(
        self,
        model: PureCivFormer,
        map_w: int = 0,
        freeze_backbone: bool = False,
        privileged_critic: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.map_w = int(map_w)
        self.freeze_backbone = bool(freeze_backbone)
        self.privileged_critic = bool(privileged_critic)
        self.priv_critic: Optional[PrivilegedCriticHead] = (
            PrivilegedCriticHead(
                d_model=model.d_model,
                d_mem=model.d_mem,
                d_priv=D_PRIV_FEAT,
                hl_bins=model.training_heads.hl_bins,
            )
            if self.privileged_critic
            else None
        )

    def forward(
        self,
        world_feat: torch.Tensor,
        world_type: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        world_side: torch.Tensor,
        mem_prev: torch.Tensor,
        act_feat: torch.Tensor,
        act_qr: torch.Tensor,
        sub_id: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_verb: torch.Tensor,
        cand_ptr: torch.Tensor,
        cand_rel_qr: torch.Tensor,
        cand_mask: torch.Tensor,
        priv_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not torch.is_autocast_enabled():
            if world_feat.dtype != torch.float32:
                world_feat = world_feat.float()
                mem_prev = mem_prev.float()
                act_feat = act_feat.float()
                cand_feat = cand_feat.float()

        if self.freeze_backbone:
            with torch.no_grad():
                H_w, mem_next, _ = self.model.encode_world(
                    world_feat,
                    world_type,
                    world_mask,
                    world_hex_qr,
                    world_rel=None,
                    mem_prev=mem_prev,
                    world_side=world_side,
                    map_w=self.map_w,
                    use_sdpa=True,
                )
        else:
            H_w, mem_next, _ = self.model.encode_world(
                world_feat,
                world_type,
                world_mask,
                world_hex_qr,
                world_rel=None,
                mem_prev=mem_prev,
                world_side=world_side,
                map_w=self.map_w,
                use_sdpa=True,
            )
        logits = self.model.score_actions(
            H_w,
            world_mask,
            world_hex_qr,
            act_feat,
            act_qr,
            sub_id,
            cand_feat,
            cand_verb,
            cand_ptr,
            cand_rel_qr,
            cand_mask,
            map_w=self.map_w,
            use_sdpa=True,
        )
        if self.priv_critic is not None and priv_feat is not None:
            ws = getattr(self.model, "_last_pma_summary", None)
            if ws is None:
                ws = self.model._world_summary(H_w, world_mask)
            v_win_logits, v_win = self.priv_critic(
                H_w, ws, mem_next, priv_feat, self.model.training_heads.win_supports
            )
            return logits, v_win_logits, v_win, mem_next
        critic = self.model.compute_critic_and_aux(
            H_w,
            world_mask,
            mem_next,
            rl_critic_only=True,
            world_summary=getattr(self.model, "_last_pma_summary", None),
        )
        return logits, critic["v_win_logits"], critic["v_win"], mem_next


# ============================================================================
# Trainer Config & Update Metrics
# ============================================================================

@dataclass
class GPURLConfig:
    scenario: str = "L2_SIEGE"
    model_arch: str = "deep128"       # "deep128" or "lite64"
    batch_size: int = 256             # envs per rank
    rollout_len: int = 16
    num_updates: int = 10
    ppo_epochs: int = 2
    minibatch_size: Optional[int] = None  # defaults to 2048 on CUDA, 64 on CPU
    policy_loss_type: str = "ppo"     # "ppo" or "cispo"
    value_head_mode: str = "hl_gauss" # "hl_gauss" or "scalar"
    lr: float = 3e-4
    weight_decay: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 1.0
    use_bf16: bool = True
    use_compile: bool = True
    seed: int = 42
    max_cands: int = 16
    ruleset: str = "retail_bnw"
    strategic_mode: bool = False
    # Optional distillation / KL anchor (Deep-128 teacher -> Lite-64 student or frozen v20 anchor)
    distill_coef: float = 0.0
    distill_temp: float = 1.0
    teacher_cvfc_path: Optional[str] = None
    init_cvfc_path: Optional[str] = None
    # Optional Seat-0-only training against a frozen opponent .cvfc policy (anti-forgetting)
    train_seat0_only: bool = False
    opp_cvfc_path: Optional[str] = None
    train_subsystems: Optional[str] = None
    # Training-only anti-forgetting controls (ZERO deployed model change)
    freeze_backbone: bool = False
    privileged_critic: bool = False
    real_bnw_preserve_bank: Optional[str] = None
    real_bnw_preserve_coef: float = 0.0
    real_bnw_preserve_batch: int = 512
    # Export & telemetry
    output_dir: Optional[str] = None
    export_every: int = 10
    # DDP metadata (populated by launcher)
    rank: int = 0
    world_size: int = 1


# ============================================================================
# On-Device GPU PPO / CISPO Trainer
# ============================================================================

class GPUOnDevicePPOTrainer:
    """High-throughput on-device GPU PPO/CISPO trainer wired directly to
    `NativeCivRLGPUEnv` + `PureCivFormer` (Deep-128 or Lite-64) with DDP,
    compiled BF16 updates, strict FP32 loss safeguards, distillation, and `.cvfc v1` export.
    """

    def __init__(
        self,
        cfg: GPURLConfig,
        *,
        device: Union[str, torch.device] = "auto",
        model: Optional[PureCivFormer] = None,
        teacher_model: Optional[PureCivFormer] = None,
        opp_model: Optional[PureCivFormer] = None,
        env: Optional[NativeCivRLGPUEnv] = None,
    ) -> None:
        self.cfg = cfg
        if isinstance(device, str) and device == "auto":
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.sim_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        self.use_bf16 = bool(cfg.use_bf16 and self.device.type == "cuda")
        self.minibatch_size = (
            int(cfg.minibatch_size)
            if cfg.minibatch_size is not None
            else (2048 if self.device.type == "cuda" else 64)
        )
        self.rank = int(cfg.rank)
        self.world_size = int(cfg.world_size)
        self.is_ddp = self.world_size > 1 and dist.is_available() and dist.is_initialized()

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        torch.manual_seed(cfg.seed + self.rank * 9973)

        # Build / load environment (each DDP rank owns its own B envs with distinct seed!)
        if env is not None:
            self.env = env
        else:
            self.env = NativeCivRLGPUEnv(
                num_envs=cfg.batch_size,
                scenario=cfg.scenario,
                device=self.sim_device,
                compact_obs=True,
                incremental=True,
                ruleset=cfg.ruleset,
                strategic_mode=cfg.strategic_mode,
                max_cands=cfg.max_cands,
                seed=cfg.seed + self.rank * 100003,
            )
        self.map_w = self.env.map_w if self.env.wrap_x else 0

        # Build / load student model
        if model is not None:
            self.model = model.to(self.device)
        elif cfg.init_cvfc_path:
            loaded = load_cvfc_binary(cfg.init_cvfc_path, device=self.device)
            if not isinstance(loaded, PureCivFormer):
                raise TypeError(f"Expected PureCivFormer from {cfg.init_cvfc_path}, got {type(loaded)}")
            self.model = loaded
        elif cfg.model_arch.lower() in ("lite", "lite64", "pure_civformer_lite"):
            self.model = make_pure_civformer_lite().to(self.device)
        else:
            self.model = PureCivFormer().to(self.device)
        self.model.use_sdpa = True
        freeze_unused_bc_aux_heads(self.model)
        if cfg.freeze_backbone:
            freeze_world_backbone(self.model)
        if cfg.privileged_critic:
            # Freeze standard FoW critic heads so DDP never sees unused params; priv_critic replaces them
            for p in self.model.training_heads.parameters():
                p.requires_grad_(False)

        # Optional frozen teacher for masked-logit distillation
        self.teacher_model: Optional[PureCivFormer] = None
        if teacher_model is not None:
            self.teacher_model = teacher_model.to(self.device).eval()
        elif cfg.teacher_cvfc_path:
            t_loaded = load_cvfc_binary(cfg.teacher_cvfc_path, device=self.device)
            if not isinstance(t_loaded, PureCivFormer):
                raise TypeError(f"Expected PureCivFormer teacher, got {type(t_loaded)}")
            self.teacher_model = t_loaded.eval()
        if self.teacher_model is not None:
            self.teacher_model.use_sdpa = True
            for p in self.teacher_model.parameters():
                p.requires_grad_(False)

        # Optional frozen opponent policy for seats != 0 (used with --opp-cvfc / --train-seat0-only)
        self.opp_model: Optional[PureCivFormer] = None
        if opp_model is not None:
            self.opp_model = opp_model.to(self.device).eval()
        elif cfg.opp_cvfc_path:
            o_loaded = load_cvfc_binary(cfg.opp_cvfc_path, device=self.device)
            if not isinstance(o_loaded, PureCivFormer):
                raise TypeError(f"Expected PureCivFormer opponent, got {type(o_loaded)}")
            self.opp_model = o_loaded.eval()
        self.opp_pv: Optional[PolicyValueForward] = None
        if self.opp_model is not None:
            self.opp_model.use_sdpa = True
            for p in self.opp_model.parameters():
                p.requires_grad_(False)
            self.opp_pv = PolicyValueForward(self.opp_model, map_w=self.map_w).to(self.device).eval()

        # Optional Real-BNW Policy Preservation Bank (precomputes ref logits ONCE at startup)
        self.preserve_bank: Optional[RealBNWPreservationBank] = None
        if cfg.real_bnw_preserve_bank and cfg.real_bnw_preserve_coef > 0.0:
            ref_for_bank = self.teacher_model if self.teacher_model is not None else self.model
            self.preserve_bank = RealBNWPreservationBank(
                cfg.real_bnw_preserve_bank,
                ref_model=ref_for_bank,
                device=self.device,
                use_bf16=self.use_bf16,
            )

        # Wrap Policy+Value forward for DDP + torch.compile
        self.pv_base = PolicyValueForward(
            self.model,
            map_w=self.map_w,
            freeze_backbone=cfg.freeze_backbone,
            privileged_critic=cfg.privileged_critic,
        ).to(self.device)
        self.pv_module: nn.Module = self.pv_base
        if self.is_ddp:
            ddp_kwargs: Dict[str, Any] = {"find_unused_parameters": False}
            if self.device.type == "cuda":
                ddp_kwargs["device_ids"] = [self.device.index or 0]
                ddp_kwargs["output_device"] = self.device.index or 0
            self.pv_module = DDP(self.pv_base, **ddp_kwargs)

        self.compiled = False
        self.pv_train: Any = self.pv_module
        if cfg.use_compile:
            try:
                self.pv_train = torch.compile(self.pv_module, mode="default")
                self.compiled = True
            except Exception:
                self.pv_train = self.pv_module
                self.compiled = False

        # Fused AdamW on CUDA over trainable parameters only (includes priv_critic if enabled)
        self._trainable_params = [p for p in self.pv_base.parameters() if p.requires_grad]
        opt_kwargs: Dict[str, Any] = {
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "eps": 1e-5,
        }
        if self.device.type == "cuda":
            try:
                self.optimizer = torch.optim.AdamW(self._trainable_params, fused=True, **opt_kwargs)
                self.fused_adamw = True
            except Exception:
                self.optimizer = torch.optim.AdamW(self._trainable_params, **opt_kwargs)
                self.fused_adamw = False
        else:
            self.optimizer = torch.optim.AdamW(self._trainable_params, **opt_kwargs)
            self.fused_adamw = False

        # Compact GPU-resident rollout buffer (per-seat memory & bootstrap values)
        self.max_seats = max(MAX_SEATS, int(self.env.num_players))
        self.buffer = CompactGPURolloutBuffer(
            rollout_len=cfg.rollout_len,
            batch_size=self.env.B,
            max_cands=self.env.max_cands,
            d_mem=self.model.d_mem,
            device=self.device,
            feat_dtype=(torch.bfloat16 if self.use_bf16 else torch.float32),
            max_seats=self.max_seats,
        )
        self._b_idx = torch.arange(self.env.B, dtype=torch.int64, device=self.device)
        self.seat_mem = torch.zeros(
            (self.env.B, self.max_seats, self.model.d_mem),
            dtype=torch.float32,
            device=self.device,
        )
        self.opp_seat_mem: Optional[torch.Tensor] = (
            torch.zeros(
                (self.env.B, self.max_seats, self.opp_model.d_mem),
                dtype=torch.float32,
                device=self.device,
            )
            if self.opp_model is not None
            else None
        )
        self._last_seen_val = torch.zeros((self.env.B, self.max_seats), dtype=torch.float32, device=self.device)
        self.mem = self.seat_mem[:, 0]  # backwards-compatible view for Seat 0
        self.curriculum = AdaptiveCurriculumTracker()
        self.update_idx = 0

        # Output paths (rank 0 writes checkpoints & telemetry)
        self.output_dir = Path(cfg.output_dir) if cfg.output_dir else None
        self.telemetry_path: Optional[Path] = None
        if self.output_dir is not None and self.rank == 0:
            (self.output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            (self.output_dir / "telemetry").mkdir(parents=True, exist_ok=True)
            self.telemetry_path = self.output_dir / "telemetry" / "gpu_rl_updates.jsonl"

    def _obs_on_device(self) -> Dict[str, torch.Tensor]:
        if self.sim_device == self.device:
            return self.env.obs
        nb = self.device.type == "cuda"
        return {k: v.to(self.device, non_blocking=nb) for k, v in self.env.obs.items()}

    def collect_rollout(self) -> Tuple[float, float, int]:
        """Collect `rollout_len x B` transitions on-device with zero CPU round-trips
        and zero per-step host-device syncs (uses CUDA events for exact timing on GPU).

        Returns `(sim_time_s, rollout_net_time_s, overflow_filtered_steps)`.
        """
        self.model.eval()
        sim_s = 0.0
        net_s = 0.0
        ovf_acc = torch.zeros((), dtype=torch.int64, device=self.device)
        nb = self.device.type == "cuda"
        use_cuda_events = self.device.type == "cuda" and self.sim_device.type == "cuda"
        step_events: List[Tuple[Any, Any, Any]] = []

        with torch.no_grad():
            for t in range(self.cfg.rollout_len):
                if use_cuda_events:
                    ev_n0 = torch.cuda.Event(enable_timing=True)
                    ev_s0 = torch.cuda.Event(enable_timing=True)
                    ev_s1 = torch.cuda.Event(enable_timing=True)
                    ev_n0.record()
                else:
                    t_n0 = time.perf_counter()

                obs_n = self._obs_on_device()
                cur_seat_s = self.env.state["active_player"]
                cur_seat_n = (
                    cur_seat_s.to(self.device, dtype=torch.int64, non_blocking=nb)
                    if self.sim_device != self.device
                    else cur_seat_s.to(dtype=torch.int64)
                ).clamp(0, self.max_seats - 1)
                mem_in = self.seat_mem[self._b_idx, cur_seat_n]
                priv_in = (
                    extract_privileged_state_vec(self.env.state, cur_seat_n, self.device)
                    if self.cfg.privileged_critic
                    else None
                )
                self.buffer.store_obs(t, obs_n, mem_in, priv_feat=priv_in)

                with _autocast_ctx(self.device, self.use_bf16):
                    logits, _, v_win, mem_next = self.pv_base(
                        self.buffer.world_feat[t],
                        self.buffer.world_type[t],
                        self.buffer.world_mask[t],
                        self.buffer.world_hex_qr[t],
                        self.buffer.world_side[t],
                        self.buffer.mem_prev[t],
                        self.buffer.act_feat[t],
                        self.buffer.act_qr[t],
                        self.buffer.sub_id[t],
                        self.buffer.cand_feat[t],
                        self.buffer.cand_verb[t],
                        self.buffer.cand_ptr[t],
                        self.buffer.cand_rel_qr[t],
                        self.buffer.cand_mask[t],
                        priv_feat=(self.buffer.priv_feat[t] if self.cfg.privileged_critic else None),
                    )
                actions_n, old_logp_n = _sample_legal_actions_fp32(logits, self.buffer.cand_mask[t])

                opp_mem_next_f: Optional[torch.Tensor] = None
                if self.opp_pv is not None and self.opp_seat_mem is not None:
                    opp_mem_in = self.opp_seat_mem[self._b_idx, cur_seat_n].to(self.buffer.feat_dtype)
                    with _autocast_ctx(self.device, self.use_bf16):
                        o_logits, _, o_v_win, o_mem_next = self.opp_pv(
                            self.buffer.world_feat[t],
                            self.buffer.world_type[t],
                            self.buffer.world_mask[t],
                            self.buffer.world_hex_qr[t],
                            self.buffer.world_side[t],
                            opp_mem_in,
                            self.buffer.act_feat[t],
                            self.buffer.act_qr[t],
                            self.buffer.sub_id[t],
                            self.buffer.cand_feat[t],
                            self.buffer.cand_verb[t],
                            self.buffer.cand_ptr[t],
                            self.buffer.cand_rel_qr[t],
                            self.buffer.cand_mask[t],
                        )
                    o_actions, o_logp = _sample_legal_actions_fp32(o_logits, self.buffer.cand_mask[t])
                    is_seat0 = cur_seat_n == 0
                    actions_n = torch.where(is_seat0, actions_n, o_actions)
                    old_logp_n = torch.where(is_seat0, old_logp_n, o_logp)
                    v_win = torch.where(is_seat0, v_win, o_v_win)
                    opp_mem_next_f = o_mem_next.float()

                actions_s = actions_n.to(self.sim_device) if self.sim_device != self.device else actions_n

                if use_cuda_events:
                    ev_s0.record()
                else:
                    net_s += time.perf_counter() - t_n0
                    t_s0 = time.perf_counter()

                res = self.env.step(actions_s)

                if use_cuda_events:
                    ev_s1.record()
                    step_events.append((ev_n0, ev_s0, ev_s1))
                else:
                    sim_s += time.perf_counter() - t_s0

                r_n = res.reward.to(self.device, non_blocking=nb) if self.sim_device != self.device else res.reward
                d_n = res.done.to(self.device, non_blocking=nb) if self.sim_device != self.device else res.done
                ovf_n = res.overflow_mask.to(self.device, non_blocking=nb) if self.sim_device != self.device else res.overflow_mask
                hd_n = res.had_decision.to(self.device, non_blocking=nb) if self.sim_device != self.device else res.had_decision
                w_n = (
                    res.winner.to(self.device, dtype=torch.int64, non_blocking=nb)
                    if self.sim_device != self.device
                    else res.winner.to(dtype=torch.int64)
                )
                if res.acting_player is not None:
                    seat_n = (
                        res.acting_player.to(self.device, dtype=torch.int64, non_blocking=nb)
                        if self.sim_device != self.device
                        else res.acting_player.to(dtype=torch.int64)
                    ).clamp(0, self.max_seats - 1)
                else:
                    seat_n = cur_seat_n
                pt_n: Optional[torch.Tensor] = None
                if res.p_terminal_reward is not None:
                    pt_n = (
                        res.p_terminal_reward.to(self.device, non_blocking=nb)
                        if self.sim_device != self.device
                        else res.p_terminal_reward
                    )

                # Strip legacy C++ hardcoded `(player == 0 ? +1 : -1)` on Science victory so
                # compute_per_seat_gae applies exact per-seat terminal outcome (+1/-1) cleanly
                # without double-counting or flipping sign for non-seat-0 acting players.
                if res.legacy_science_term_mask is not None:
                    leg_m = (
                        res.legacy_science_term_mask.to(self.device, non_blocking=nb)
                        if self.sim_device != self.device
                        else res.legacy_science_term_mask
                    )
                    leg_val = torch.where(w_n == 0, torch.ones_like(r_n), -torch.ones_like(r_n))
                    r_n = torch.where(leg_m, r_n - leg_val, r_n)

                valid_n = (~ovf_n) & hd_n
                ovf_acc.add_(ovf_n.to(torch.int64).sum())

                self.buffer.store_step(
                    t,
                    actions_n,
                    old_logp_n,
                    v_win,
                    r_n,
                    d_n,
                    valid_n,
                    seat_ids=seat_n,
                    winner=w_n,
                    overflow_mask=ovf_n,
                    p_terminal_reward=pt_n,
                )

                # Update per-seat recurrent memory & last seen critic value; reset ALL seats on done
                mem_next_f = mem_next.float()
                if self.opp_pv is not None and opp_mem_next_f is not None and self.opp_seat_mem is not None:
                    is_s0 = seat_n == 0
                    cur_sm = self.seat_mem[self._b_idx, seat_n]
                    self.seat_mem[self._b_idx, seat_n] = torch.where(is_s0.unsqueeze(-1), mem_next_f, cur_sm)
                    cur_om = self.opp_seat_mem[self._b_idx, seat_n]
                    self.opp_seat_mem[self._b_idx, seat_n] = torch.where(is_s0.unsqueeze(-1), cur_om, opp_mem_next_f)
                    self.opp_seat_mem.masked_fill_(d_n[:, None, None], 0.0)
                else:
                    self.seat_mem[self._b_idx, seat_n] = mem_next_f
                self.seat_mem.masked_fill_(d_n[:, None, None], 0.0)

                prev_seen = self._last_seen_val[self._b_idx, seat_n]
                self._last_seen_val[self._b_idx, seat_n] = torch.where(valid_n, v_win.detach().float(), prev_seen)
                self._last_seen_val.masked_fill_(d_n.unsqueeze(1), 0.0)

            # Bootstrap value for final state (exact critic for current active seat + cached last-seen for other seats)
            if use_cuda_events:
                ev_b0 = torch.cuda.Event(enable_timing=True)
                ev_b1 = torch.cuda.Event(enable_timing=True)
                ev_b0.record()
            else:
                t_b0 = time.perf_counter()

            obs_last = self._obs_on_device()
            last_seat_s = self.env.state["active_player"]
            last_seat_n = (
                last_seat_s.to(self.device, dtype=torch.int64, non_blocking=nb)
                if self.sim_device != self.device
                else last_seat_s.to(dtype=torch.int64)
            ).clamp(0, self.max_seats - 1)
            ws_last = obs_last["world_side"] if "world_side" in obs_last else obs_last["world_rel"][:, 0, :].to(torch.int8)
            wf_last = obs_last["world_feat"].to(self.buffer.feat_dtype)
            mem_last_in = self.seat_mem[self._b_idx, last_seat_n].to(self.buffer.feat_dtype)
            with _autocast_ctx(self.device, self.use_bf16):
                H_last, mem_last, _ = self.model.encode_world(
                    wf_last,
                    obs_last["world_type"],
                    obs_last["world_mask"],
                    obs_last["world_hex_qr"],
                    world_rel=None,
                    mem_prev=mem_last_in,
                    world_side=ws_last,
                    map_w=self.map_w,
                    use_sdpa=True,
                )
                if self.pv_base.priv_critic is not None:
                    priv_last = extract_privileged_state_vec(self.env.state, last_seat_n, self.device)
                    ws_pma = getattr(self.model, "_last_pma_summary", None)
                    if ws_pma is None:
                        ws_pma = self.model._world_summary(H_last, obs_last["world_mask"])
                    _, last_v = self.pv_base.priv_critic(
                        H_last, ws_pma, mem_last, priv_last, self.model.training_heads.win_supports
                    )
                else:
                    last_v = self.model.compute_critic_and_aux(
                        H_last,
                        obs_last["world_mask"],
                        mem_last,
                        rl_critic_only=True,
                        world_summary=getattr(self.model, "_last_pma_summary", None),
                    )["v_win"]
            boot_vals = self._last_seen_val.clone()
            boot_vals[self._b_idx, last_seat_n] = last_v.detach().float()
            self.buffer.compute_per_seat_gae(
                boot_vals,
                gamma=self.cfg.gamma,
                gae_lambda=self.cfg.gae_lambda,
            )

            if use_cuda_events:
                ev_b1.record()
                _sync_device(self.device)
                for ev_n0, ev_s0, ev_s1 in step_events:
                    net_s += ev_n0.elapsed_time(ev_s0) * 1e-3
                    sim_s += ev_s0.elapsed_time(ev_s1) * 1e-3
                net_s += ev_b0.elapsed_time(ev_b1) * 1e-3
            else:
                _sync_device(self.device)
                net_s += time.perf_counter() - t_b0

        return sim_s, net_s, int(ovf_acc.item())

    def _compute_minibatch_loss_fp32(
        self,
        logits: torch.Tensor,
        v_win_logits: torch.Tensor,
        v_win: torch.Tensor,
        actions: torch.Tensor,
        old_logp: torch.Tensor,
        adv_norm: torch.Tensor,
        returns: torch.Tensor,
        cand_mask: torch.Tensor,
        m_valid: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
        m_pg_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Strict FP32 PPO/CISPO + value + optional distillation loss.

        When `m_valid.sum() == 0`, returns an exact zero loss (`grad == 0.0` everywhere).
        If `m_pg_valid` is provided, PPO policy + entropy loss apply only to `m_pg_valid`
        (e.g., tactical subsystems 4,11) while value & teacher KL apply across all `m_valid`.
        """
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            m_valid_b = m_valid.to(dtype=torch.bool)
            m_valid_f = m_valid_b.float()
            m_pg_b = m_valid_b if m_pg_valid is None else (m_valid_b & m_pg_valid.to(dtype=torch.bool))
            m_pg_f = m_pg_b.float()
            zeros_1d = torch.zeros_like(m_valid_f)
            logits_f = logits.float()
            v_win_logits_f = v_win_logits.float()
            v_win_f = v_win.float()
            old_lp_f = torch.where(m_pg_b, old_logp.float(), zeros_1d)
            adv_f = torch.where(m_pg_b, adv_norm.float(), zeros_1d)
            ret_f = torch.where(m_valid_b, returns.float(), zeros_1d)
            m_count = m_valid_f.sum()
            m_denom = m_count.clamp(min=1.0)
            has_valid = (m_count > 0.0).float()
            pg_count = m_pg_f.sum()
            pg_denom = pg_count.clamp(min=1.0)
            has_pg = (pg_count > 0.0).float()

            legal = cand_mask.to(dtype=torch.bool)
            any_l = legal.any(dim=-1, keepdim=True)
            safe_l = torch.where(any_l, legal, torch.ones_like(legal))
            lp_all = F.log_softmax(logits_f.masked_fill(~safe_l, -1e9), dim=-1)
            probs = lp_all.exp()
            act_safe = actions.clamp(0, logits_f.shape[-1] - 1)
            new_lp = lp_all.gather(1, act_safe.unsqueeze(1)).squeeze(1)
            ent = -torch.where(legal, probs * lp_all, torch.zeros_like(probs)).sum(dim=-1)

            log_ratio = (new_lp - old_lp_f).clamp(-10.0, 10.0)
            ratio = log_ratio.exp()
            ratio_clipped = ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps)

            if self.cfg.policy_loss_type == "cispo":
                pg_elem = -(ratio_clipped.detach() * adv_f.detach() * new_lp)
            else:
                surr1 = ratio * adv_f
                surr2 = ratio_clipped * adv_f
                pg_elem = -torch.minimum(surr1, surr2)

            policy_loss = ((pg_elem * m_pg_f).sum() / pg_denom) * has_pg
            entropy_mean = ((ent * m_pg_f).sum() / pg_denom) * has_pg
            entropy_loss = -entropy_mean
            approx_kl = ((((ratio - 1.0) - log_ratio) * m_pg_f).sum() / pg_denom) * has_pg
            clip_frac = ((((ratio - 1.0).abs() > self.cfg.clip_eps).float() * m_pg_f).sum() / pg_denom) * has_pg

            if self.cfg.value_head_mode == "scalar":
                v_loss = (0.5 * (v_win_f - ret_f).pow(2) * m_valid_f).sum() / m_denom
            else:
                v_loss = hl_gauss_loss(
                    v_win_logits_f,
                    ret_f.clamp(-1.25, 1.25),
                    self.model.training_heads.win_supports,
                    self.model.training_heads.win_sigma,
                    mask=m_valid_f,
                )

            if teacher_logits is not None and self.cfg.distill_coef > 0.0:
                distill_loss = _masked_distill_kl_fp32(
                    logits_f,
                    teacher_logits,
                    cand_mask,
                    m_valid_b,
                    temperature=self.cfg.distill_temp,
                )
            else:
                distill_loss = torch.zeros((), dtype=torch.float32, device=self.device)

            total_loss = (
                policy_loss
                + self.cfg.vf_coef * v_loss
                + self.cfg.ent_coef * entropy_loss
                + self.cfg.distill_coef * distill_loss
            ) * has_valid

            return total_loss, {
                "policy_loss": policy_loss.detach(),
                "value_loss": v_loss.detach(),
                "entropy": entropy_mean.detach(),
                "approx_kl": approx_kl.detach(),
                "clip_frac": clip_frac.detach(),
                "distill_loss": distill_loss.detach(),
            }

    def ppo_update_from_buffer(self) -> Dict[str, float]:
        """Run compiled BF16 PPO/CISPO minibatch updates strictly over valid samples.

        Pre-filters `valid_mask` BEFORE shuffling minibatches so overflowed / inactive
        rows never waste forward/backward compute and contribute identically `0.0` gradient.
        Zero `.item()` calls occur inside the minibatch loop.
        """
        flat = self.buffer.flat_views()
        N = self.buffer.T * self.buffer.B
        valid_b = flat["valid_mask"]
        if self.cfg.train_seat0_only or (self.opp_model is not None):
            valid_b = valid_b & (flat["seat_ids"] == 0)
        valid_f = valid_b.float()
        valid_idx = torch.nonzero(valid_b, as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())

        mb = max(1, min(self.minibatch_size, max(1, n_valid)))
        use_filtered = n_valid > 0
        should_step = n_valid > 0

        if self.is_ddp:
            # Ensure every DDP rank executes the exact same number of backward() calls
            n_mb_local = (n_valid + mb - 1) // mb if n_valid > 0 else 0
            min_t = torch.tensor([n_valid, n_mb_local], dtype=torch.int64, device=self.device)
            max_t = torch.tensor([n_valid, n_mb_local], dtype=torch.int64, device=self.device)
            dist.all_reduce(min_t, op=dist.ReduceOp.MIN)
            dist.all_reduce(max_t, op=dist.ReduceOp.MAX)
            min_valid, min_mb_cnt = int(min_t[0].item()), int(min_t[1].item())
            max_valid, max_mb_cnt = int(max_t[0].item()), int(max_t[1].item())
            should_step = max_valid > 0
            if min_valid == 0 or min_mb_cnt != max_mb_cnt:
                # Rare asymmetric overflow case: iterate full N with valid_b mask for lockstep DDP
                use_filtered = False
                mb = max(1, min(self.minibatch_size, N))

        if not should_step:
            self.optimizer.zero_grad(set_to_none=True)
            return {
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_frac": 0.0,
                "distill_loss": 0.0,
                "preserve_kl": 0.0,
                "grad_l2": 0.0,
                "unique_samples": 0,
                "opt_samples": 0,
                "grad_updates": 0,
            }

        # Strict FP32 advantage normalization over valid (non-overflow) samples ONLY
        pg_valid_b = valid_b
        if self.cfg.train_subsystems:
            allow_ids = [int(x.strip()) for x in str(self.cfg.train_subsystems).split(",") if x.strip()]
            if allow_ids:
                allow_t = torch.tensor(allow_ids, dtype=flat["sub_id"].dtype, device=self.device)
                pg_valid_b = valid_b & torch.isin(flat["sub_id"], allow_t)
        pg_valid_f = pg_valid_b.float()
        adv = torch.where(pg_valid_b, flat["advantages"].float(), torch.zeros_like(valid_f))
        v_sum = pg_valid_f.sum().clamp(min=1.0)
        adv_mean = (adv * pg_valid_f).sum() / v_sum
        adv_var = (((adv - adv_mean) ** 2) * pg_valid_f).sum() / v_sum
        adv_norm = torch.where(pg_valid_b, (adv - adv_mean) / (adv_var.sqrt() + 1e-6), torch.zeros_like(adv))

        pool_size = n_valid if use_filtered else N
        self.model.train()

        # Accumulators on device (ZERO `.item()` inside the minibatch loop!)
        acc_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_pg = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_vf = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_ent = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_kl = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_cf = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_dist = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_pres = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_grad_l2 = torch.zeros((), dtype=torch.float32, device=self.device)
        n_grad_updates = 0

        for _ in range(self.cfg.ppo_epochs):
            perm_local = torch.randperm(pool_size, device=self.device)
            perm = valid_idx[perm_local] if use_filtered else perm_local
            for start in range(0, pool_size, mb):
                idx = perm[start : start + mb]
                self.optimizer.zero_grad(set_to_none=True)

                wf_mb = flat["world_feat"][idx]
                wt_mb = flat["world_type"][idx]
                wm_mb = flat["world_mask"][idx]
                wqr_mb = flat["world_hex_qr"][idx]
                ws_mb = flat["world_side"][idx]
                mp_mb = flat["mem_prev"][idx]
                af_mb = flat["act_feat"][idx]
                aqr_mb = flat["act_qr"][idx]
                sid_mb = flat["sub_id"][idx]
                cf_mb = flat["cand_feat"][idx]
                cv_mb = flat["cand_verb"][idx]
                cp_mb = flat["cand_ptr"][idx]
                cr_mb = flat["cand_rel_qr"][idx]
                cm_mb = flat["cand_mask"][idx]

                with _autocast_ctx(self.device, self.use_bf16):
                    logits, v_win_logits, v_win, _ = self.pv_train(
                        wf_mb, wt_mb, wm_mb, wqr_mb, ws_mb, mp_mb,
                        af_mb, aqr_mb, sid_mb, cf_mb, cv_mb, cp_mb, cr_mb, cm_mb,
                        flat["priv_feat"][idx] if self.cfg.privileged_critic else None,
                    )

                teacher_logits: Optional[torch.Tensor] = None
                if self.teacher_model is not None and self.cfg.distill_coef > 0.0:
                    with torch.no_grad():
                        with _autocast_ctx(self.device, self.use_bf16):
                            t_wf = wf_mb if self.use_bf16 else wf_mb.float()
                            t_mp = mp_mb if self.use_bf16 else mp_mb.float()
                            t_af = af_mb if self.use_bf16 else af_mb.float()
                            t_cf = cf_mb if self.use_bf16 else cf_mb.float()
                            H_t, _, _ = self.teacher_model.encode_world(
                                t_wf, wt_mb, wm_mb, wqr_mb,
                                world_rel=None, mem_prev=t_mp, world_side=ws_mb,
                                map_w=self.map_w, use_sdpa=True,
                            )
                            teacher_logits = self.teacher_model.score_actions(
                                H_t, wm_mb, wqr_mb, t_af, aqr_mb, sid_mb,
                                t_cf, cv_mb, cp_mb, cr_mb, cm_mb,
                                map_w=self.map_w, use_sdpa=True,
                            )

                loss, stats = self._compute_minibatch_loss_fp32(
                    logits=logits,
                    v_win_logits=v_win_logits,
                    v_win=v_win,
                    actions=flat["actions"][idx],
                    old_logp=flat["old_logp"][idx],
                    adv_norm=adv_norm[idx],
                    returns=flat["returns"][idx],
                    cand_mask=cm_mb,
                    m_valid=valid_b[idx],
                    teacher_logits=teacher_logits,
                    m_pg_valid=pg_valid_b[idx],
                )
                if self.preserve_bank is not None and self.cfg.real_bnw_preserve_coef > 0.0:
                    pres_kl = self.preserve_bank.sample_kl_loss(
                        self.model,
                        self.cfg.real_bnw_preserve_batch,
                        use_bf16=self.use_bf16,
                        freeze_backbone=self.cfg.freeze_backbone,
                        temperature=self.cfg.distill_temp,
                    )
                    loss = loss + float(self.cfg.real_bnw_preserve_coef) * pres_kl
                    acc_pres.add_(pres_kl.detach())
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(self._trainable_params, self.cfg.max_grad_norm)
                if should_step:
                    self.optimizer.step()
                    n_grad_updates += 1
                    acc_grad_l2.add_(gn.detach().float())

                acc_loss.add_(loss.detach())
                acc_pg.add_(stats["policy_loss"])
                acc_vf.add_(stats["value_loss"])
                acc_ent.add_(stats["entropy"])
                acc_kl.add_(stats["approx_kl"])
                acc_cf.add_(stats["clip_frac"])
                acc_dist.add_(stats["distill_loss"])

        denom = float(max(1, n_grad_updates))
        return {
            "loss": float(acc_loss.item()) / denom,
            "policy_loss": float(acc_pg.item()) / denom,
            "value_loss": float(acc_vf.item()) / denom,
            "entropy": float(acc_ent.item()) / denom,
            "approx_kl": float(acc_kl.item()) / denom,
            "clip_frac": float(acc_cf.item()) / denom,
            "distill_loss": float(acc_dist.item()) / denom,
            "preserve_kl": float(acc_pres.item()) / denom,
            "grad_l2": float(acc_grad_l2.item()) / denom,
            "unique_samples": n_valid,
            "opt_samples": n_valid * self.cfg.ppo_epochs,
            "grad_updates": n_grad_updates,
        }

    def export_cvfc(self, path: Union[str, os.PathLike[str]]) -> Dict[str, Any]:
        """Export current inference weights directly to verified `.cvfc v1`."""
        return export_cvfc_binary(self.model, path)

    def run_update(self) -> Dict[str, Any]:
        """Execute ONE complete on-device Rollout + GAE + PPO/CISPO update + telemetry."""
        self.update_idx += 1
        c_before = self.env.counters()
        _sync_device(self.sim_device)
        _sync_device(self.device)
        t0 = time.perf_counter()

        sim_s, rollout_s, ovf_steps = self.collect_rollout()

        t_p0 = time.perf_counter()
        ppo_stats = self.ppo_update_from_buffer()
        _sync_device(self.device)
        ppo_s = time.perf_counter() - t_p0

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        c_after = self.env.counters()

        d_env_steps = c_after["env_steps"] - c_before["env_steps"]
        d_pol_dec = c_after["policy_decisions"] - c_before["policy_decisions"]
        d_eps = c_after["completed_episodes"] - c_before["completed_episodes"]
        d_ovf_eps = c_after["overflow_episodes"] - c_before["overflow_episodes"]
        valid_f = self.buffer.valid_mask.float()
        mean_reward = float((self.buffer.rewards * valid_f).sum().item() / valid_f.sum().clamp(min=1.0).item())

        unique_samples = int(ppo_stats["unique_samples"])
        opt_samples = int(ppo_stats["opt_samples"])
        grad_updates = int(ppo_stats["grad_updates"])

        # Aggregate throughput counters globally across DDP ranks when distributed
        if self.is_ddp:
            vec = torch.tensor(
                [d_env_steps, d_pol_dec, d_eps, d_ovf_eps, ovf_steps, unique_samples, opt_samples],
                dtype=torch.int64,
                device=self.device,
            )
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            d_env_steps, d_pol_dec, d_eps, d_ovf_eps, ovf_steps, unique_samples, opt_samples = [
                int(x) for x in vec.tolist()
            ]
            t_max = torch.tensor([elapsed_s], dtype=torch.float64, device=self.device)
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
            elapsed_s = max(1e-6, float(t_max.item()))

        # Update adaptive GPU-vs-Real-BNW curriculum tracker
        self.curriculum.record_gpu(decisions=unique_samples, grad_l2=ppo_stats["grad_l2"])
        self.curriculum.update_sampling_share()

        tot_acc = max(1e-9, sim_s + rollout_s + ppo_s)
        uniq_s = unique_samples / elapsed_s
        opt_s = opt_samples / elapsed_s
        grad_s = grad_updates / elapsed_s

        exported_path: Optional[str] = None
        if (
            self.output_dir is not None
            and self.rank == 0
            and self.cfg.export_every > 0
            and (self.update_idx % self.cfg.export_every == 0 or self.update_idx == self.cfg.num_updates)
        ):
            latest_p = self.output_dir / "checkpoints" / "latest.cvfc"
            step_p = self.output_dir / "checkpoints" / f"upd_{self.update_idx:06d}.cvfc"
            self.export_cvfc(step_p)
            self.export_cvfc(latest_p)
            exported_path = str(latest_p)

        record: Dict[str, Any] = {
            "update": self.update_idx,
            "scenario": self.env.scenario,
            "model_arch": self.cfg.model_arch,
            "policy_loss_type": self.cfg.policy_loss_type,
            "world_size": self.world_size,
            "batch_size_per_rank": self.env.B,
            "global_batch_size": self.env.B * self.world_size,
            "rollout_len": self.cfg.rollout_len,
            "ppo_epochs": self.cfg.ppo_epochs,
            "minibatch_size": self.minibatch_size,
            "compiled": self.compiled,
            "fused_adamw": self.fused_adamw,
            "elapsed_s": elapsed_s,
            "env_steps": d_env_steps,
            "policy_decisions": d_pol_dec,
            "completed_episodes": d_eps,
            "unique_env_samples": unique_samples,
            "opt_samples": opt_samples,
            "grad_updates": grad_updates,
            "ppo_smp/s": uniq_s,
            "unique_env_samples/s": uniq_s,
            "opt_samples/s": opt_s,
            "grad_updates/s": grad_s,
            "env_dec/s": d_env_steps / elapsed_s,
            "policy_dec/s": d_pol_dec / elapsed_s,
            "completed_eps/min": (d_eps / elapsed_s) * 60.0,
            "overflow_filtered": ovf_steps,
            "overflow_episodes": d_ovf_eps,
            "mean_reward": mean_reward,
            "loss": ppo_stats["loss"],
            "policy_loss": ppo_stats["policy_loss"],
            "value_loss": ppo_stats["value_loss"],
            "entropy": ppo_stats["entropy"],
            "approx_kl": ppo_stats["approx_kl"],
            "clip_frac": ppo_stats["clip_frac"],
            "distill_loss": ppo_stats["distill_loss"],
            "preserve_kl": ppo_stats.get("preserve_kl", 0.0),
            "grad_l2": ppo_stats["grad_l2"],
            "sim_pct": 100.0 * sim_s / tot_acc,
            "rollout_pct": 100.0 * rollout_s / tot_acc,
            "ppo_pct": 100.0 * ppo_s / tot_acc,
            "sim_s": sim_s,
            "rollout_s": rollout_s,
            "ppo_s": ppo_s,
            "usd_per_1m_ppo_1g": _usd_per_1m(uniq_s, COST_A2_HIGHGPU_1G_USD_HR),
            "usd_per_1m_ppo_2g": _usd_per_1m(uniq_s, COST_A2_HIGHGPU_2G_USD_HR),
            "curriculum": self.curriculum.snapshot(),
            "cvfc_exported_path": exported_path,
        }

        if self.telemetry_path is not None and self.rank == 0:
            with open(self.telemetry_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(record) + "\n")
        return record

    def train(self, num_updates: Optional[int] = None) -> List[Dict[str, Any]]:
        n = int(num_updates) if num_updates is not None else int(self.cfg.num_updates)
        history: List[Dict[str, Any]] = []
        for _ in range(n):
            history.append(self.run_update())
        return history


# ============================================================================
# Multi-GPU DDP Worker & Launcher (`nccl` on CUDA, `gloo` on CPU)
# ============================================================================

def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_ddp_worker(
    rank: int,
    world_size: int,
    cfg_dict: Dict[str, Any],
    master_port: int,
    use_cuda: bool,
    result_queue: Optional[Any] = None,
) -> None:
    """Single DDP worker process: owns its own `B` envs + DDP-synced `PureCivFormer`."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    backend = "nccl" if use_cuda else "gloo"
    if use_cuda:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device("cpu")

    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    try:
        cfg = GPURLConfig(**cfg_dict)
        cfg.rank = rank
        cfg.world_size = world_size
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        trainer = GPUOnDevicePPOTrainer(cfg, device=device)

        # Optional 1-update warmup for torch.compile graph capture before timed loop
        if cfg.use_compile and cfg.num_updates >= 2:
            trainer.collect_rollout()
            trainer.ppo_update_from_buffer()
            trainer.env.reset_counters()
            _sync_device(device)
            dist.barrier()

        t_wall0 = time.perf_counter()
        history = trainer.train(cfg.num_updates)
        _sync_device(device)
        dist.barrier()
        wall_s = max(1e-6, time.perf_counter() - t_wall0)

        local_vram_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if use_cuda
            else float(trainer.env.memory_bytes() + trainer.buffer.nbytes()) / (1024.0 * 1024.0)
        )
        vram_t = torch.tensor([local_vram_mb], dtype=torch.float64, device=device)
        dist.all_reduce(vram_t, op=dist.ReduceOp.SUM)
        total_vram_mb = float(vram_t.item())

        if rank == 0 and result_queue is not None:
            result_queue.put(
                {
                    "world_size": world_size,
                    "wall_s": wall_s,
                    "total_vram_mb": total_vram_mb,
                    "compiled": trainer.compiled,
                    "fused_adamw": trainer.fused_adamw,
                    "history": history,
                }
            )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def launch_ddp_training(
    cfg: GPURLConfig,
    *,
    world_size: Optional[int] = None,
    use_cuda: Optional[bool] = None,
) -> Dict[str, Any]:
    """Spawn `world_size` DDP processes (`nccl` on CUDA, `gloo` on CPU) and return rank-0 summary."""
    cuda_flag = torch.cuda.is_available() if use_cuda is None else bool(use_cuda)
    ws = int(world_size) if world_size is not None else (max(1, torch.cuda.device_count()) if cuda_flag else 2)
    port = _find_free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(
        run_ddp_worker,
        args=(ws, asdict(cfg), port, cuda_flag, q),
        nprocs=ws,
        join=True,
    )
    return q.get(timeout=30.0)


# ============================================================================
# CLI Entrypoint
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="CivRL On-Device GPU PPO/CISPO Trainer (Single-GPU & DDP)")
    ap.add_argument("--scenario", type=str, default="L2_SIEGE")
    ap.add_argument("--model", type=str, default="deep128", choices=("deep128", "lite64"))
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--rollout-len", type=int, default=16)
    ap.add_argument("--updates", type=int, default=10)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--minibatch-size", type=int, default=None)
    ap.add_argument("--loss", type=str, default="ppo", choices=("ppo", "cispo"))
    ap.add_argument("--value-head", type=str, default="hl_gauss", choices=("hl_gauss", "scalar"))
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--ddp", action="store_true")
    ap.add_argument("--world-size", type=int, default=None)
    ap.add_argument("--teacher-cvfc", type=str, default=None)
    ap.add_argument("--distill-coef", type=float, default=0.0)
    ap.add_argument("--distill-temp", type=float, default=1.0)
    ap.add_argument("--init-cvfc", type=str, default=None)
    ap.add_argument("--train-seat0-only", action="store_true", help="Train PPO only on Seat 0 decisions (useful against frozen --opp-cvfc)")
    ap.add_argument("--opp-cvfc", type=str, default=None, help="Optional frozen .cvfc opponent policy for seats != 0")
    ap.add_argument("--train-subsystems", type=str, default=None, help="Optional comma-separated sub_ids to restrict PPO policy loss (e.g. '4,11' for tactical-only; KL still anchors all subsystems)")
    ap.add_argument("--freeze-backbone", action="store_true", help="Freeze shared world-encoder backbone (strictly zero AdamW momentum/weight_decay); train only action-scoring + critic heads")
    ap.add_argument("--privileged-critic", action="store_true", help="Enable training-only omniscient Privileged Critic (zero deployed actor cost; strict human FoW actor)")
    ap.add_argument("--real-bnw-preserve-bank", type=str, default=None, help="Path to disjoint real-BNW .npz/.pt decision bank covering all 15 subsystems for KL preservation")
    ap.add_argument("--real-bnw-preserve-coef", type=float, default=0.0, help="Weight on real-BNW preservation bank KL(v20 || pi) per PPO minibatch")
    ap.add_argument("--real-bnw-preserve-batch", type=int, default=512, help="Minibatch size sampled from --real-bnw-preserve-bank per PPO step")
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--export-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strategic-mode", action="store_true", help="Enable Stage 2-3 strategic BNW subsystems (81-tech DAG, econ/bankruptcy, diplo, victories)")
    args = ap.parse_args()

    cfg = GPURLConfig(
        scenario=args.scenario,
        model_arch=args.model,
        batch_size=args.batch_size,
        rollout_len=args.rollout_len,
        num_updates=args.updates,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        policy_loss_type=args.loss,
        value_head_mode=args.value_head,
        lr=args.lr,
        use_bf16=not args.no_bf16,
        use_compile=not args.no_compile,
        teacher_cvfc_path=args.teacher_cvfc,
        distill_coef=args.distill_coef,
        distill_temp=args.distill_temp,
        init_cvfc_path=args.init_cvfc,
        train_seat0_only=args.train_seat0_only,
        opp_cvfc_path=args.opp_cvfc,
        train_subsystems=args.train_subsystems,
        freeze_backbone=args.freeze_backbone,
        privileged_critic=args.privileged_critic,
        real_bnw_preserve_bank=args.real_bnw_preserve_bank,
        real_bnw_preserve_coef=args.real_bnw_preserve_coef,
        real_bnw_preserve_batch=args.real_bnw_preserve_batch,
        output_dir=args.output_dir,
        export_every=args.export_every,
        seed=args.seed,
        strategic_mode=args.strategic_mode,
    )

    if args.ddp:
        use_cuda = (args.device != "cpu") and torch.cuda.is_available()
        res = launch_ddp_training(cfg, world_size=args.world_size, use_cuda=use_cuda)
        last = res["history"][-1] if res["history"] else {}
        print(
            f"[DDP x{res['world_size']}] {cfg.scenario} | uniq={last.get('unique_env_samples/s', 0):,.0f}/s | "
            f"opt={last.get('opt_samples/s', 0):,.0f}/s | grad={last.get('grad_updates/s', 0):.1f}/s | "
            f"VRAM={res['total_vram_mb']:.1f} MB"
        )
        return 0

    trainer = GPUOnDevicePPOTrainer(cfg, device=args.device)
    history = trainer.train(cfg.num_updates)
    for rec in history:
        print(
            f"[upd {rec['update']:>3}] {rec['scenario']} | uniq={rec['unique_env_samples/s']:>8,.0f}/s | "
            f"opt={rec['opt_samples/s']:>8,.0f}/s | grad={rec['grad_updates/s']:>5.1f}/s | "
            f"r={rec['mean_reward']:+.3f} | kl={rec['approx_kl']:.4f} | ent={rec['entropy']:.3f} | "
            f"sim/rol/ppo={rec['sim_pct']:.1f}/{rec['rollout_pct']:.1f}/{rec['ppo_pct']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
