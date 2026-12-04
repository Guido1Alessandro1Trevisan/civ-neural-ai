"""Civ V Neural Policy Network v2, .cvnn v2 binary export/load, and 10D archetypes.

Exact layout and math match docs/BINARY_CONTRACT_V2.md byte-for-byte:
  - CVNN_VERSION=2, NUM_HOOKS=7, NUM_CIVS=48, D_CIV=8, D_Z=10, D_M=16, D_S=48,
    D_C=24, D_H=112, D_P=56, ATTN_HEADS=4, ATTN_DIM=32
  - Persistent 16-float Turn Plan Memory GRU (b_mg init -2.2)
  - 2-layer FiLM residual state+memory+civ encoder
  - Shared Pre-RMSNorm Cross-Candidate Self-Attention with ReZero gamma_attn=0.0
  - 7 branchless hook heads
  - Training-only decoupled QDAC DecomposedValueHeadV2 taking
    concat(s, m, z, e_civ_detached, hook_onehot) -> (V_win, V_shape) with zero
    critic gradient leakage into any actor parameter.
"""
from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Binary Contract v2 Constants (docs/BINARY_CONTRACT_V2.md)
# ---------------------------------------------------------------------------
CVNN_MAGIC = 0x4E4E5643    # "CVNN" (little-endian)
CVNN_VERSION = 2
CVTRAJ_MAGIC = 0x54524132  # "TRA2" (little-endian)

NUM_HOOKS = 7
HOOK_CITY_PROD = 0
HOOK_TECH = 1
HOOK_POLICY = 2
HOOK_MILITARY_NAVAL_OP = 3
HOOK_WAR_DEC_PEACE = 4
HOOK_SETTLE = 5
HOOK_TACTICAL_TEMPO = 6
HOOK_NAMES = (
    "CITY_PROD",
    "TECH",
    "POLICY",
    "MILITARY_NAVAL_OP",
    "WAR_DEC_PEACE",
    "SETTLE",
    "TACTICAL_TEMPO",
)

NUM_CIVS = 48
D_CIV = 8
D_Z = 10
D_M = 16
D_S = 48
D_S_EMPIRE = 36  # First 36 empire + civ-trait/UU-power-spike dims of s
D_C = 24
D_H = 112
D_P = 56
ATTN_HEADS = 4
ATTN_DIM = 32
MAX_CANDS = 16

D_IN_M = D_S_EMPIRE + D_Z + D_CIV + D_M  # 70
D_IN_S = D_S + D_M + D_CIV               # 72

Z_DIMS_V2 = (
    "aggression",
    "science",
    "naval",
    "wide_expansion",
    "diplomacy_gold",
    "wonder_culture",
    "backstab_opportunism",
    "defensive_fortress",
    "religion_faith",
    "city_state_patronage",
)

# 52-byte little-endian header: 13 x uint32
HEADER_STRUCT_V2 = struct.Struct("<13I")
assert HEADER_STRUCT_V2.size == 52

# ---------------------------------------------------------------------------
# 10 Canonical Human-Like Leader Archetypes (L1-normalized, len == D_Z == 10)
# Order: [aggression, science, naval, wide_expansion, diplomacy_gold,
#         wonder_culture, backstab_opportunism, defensive_fortress,
#         religion_faith, city_state_patronage]
# ---------------------------------------------------------------------------
ARCHETYPES_10D: Dict[str, np.ndarray] = {
    "Warmonger": np.array(
        [0.36, 0.08, 0.08, 0.14, 0.05, 0.03, 0.12, 0.05, 0.05, 0.04], dtype=np.float32
    ),
    "ScienceTurtle": np.array(
        [0.04, 0.36, 0.05, 0.06, 0.10, 0.10, 0.03, 0.14, 0.06, 0.06], dtype=np.float32
    ),
    "NavalRaider": np.array(
        [0.16, 0.08, 0.36, 0.07, 0.10, 0.04, 0.07, 0.04, 0.04, 0.04], dtype=np.float32
    ),
    "WideExpander": np.array(
        [0.10, 0.10, 0.06, 0.36, 0.08, 0.05, 0.05, 0.06, 0.09, 0.05], dtype=np.float32
    ),
    "DiploGold": np.array(
        [0.04, 0.10, 0.08, 0.06, 0.34, 0.08, 0.04, 0.06, 0.04, 0.16], dtype=np.float32
    ),
    "WonderCulture": np.array(
        [0.04, 0.10, 0.04, 0.05, 0.08, 0.36, 0.03, 0.12, 0.10, 0.08], dtype=np.float32
    ),
    "OpportunistBackstabber": np.array(
        [0.16, 0.07, 0.06, 0.08, 0.10, 0.04, 0.34, 0.05, 0.04, 0.06], dtype=np.float32
    ),
    "DefensiveFortress": np.array(
        [0.05, 0.14, 0.05, 0.05, 0.08, 0.10, 0.03, 0.36, 0.08, 0.06], dtype=np.float32
    ),
    "FaithZealot": np.array(
        [0.08, 0.07, 0.04, 0.12, 0.06, 0.12, 0.04, 0.07, 0.35, 0.05], dtype=np.float32
    ),
    "CityStatePatron": np.array(
        [0.04, 0.09, 0.07, 0.05, 0.16, 0.10, 0.04, 0.06, 0.05, 0.34], dtype=np.float32
    ),
}

for _name, _vec in ARCHETYPES_10D.items():
    assert _vec.shape == (D_Z,), f"Archetype {_name} has wrong shape {_vec.shape}"
    ARCHETYPES_10D[_name] = (_vec / _vec.sum()).astype(np.float32)


def sample_archetype_z_v2(
    archetype: Optional[str] = None,
    concentration: float = 24.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[str, np.ndarray]:
    """Sample an L1-normalized 10D personality vector `z` with Dirichlet jitter."""
    gen = rng if rng is not None else np.random.default_rng()
    if archetype is None:
        names = list(ARCHETYPES_10D.keys())
        archetype = names[int(gen.integers(0, len(names)))]
    if archetype not in ARCHETYPES_10D:
        raise ValueError(f"Unknown archetype {archetype!r}; choose from {list(ARCHETYPES_10D)}")
    base = ARCHETYPES_10D[archetype].astype(np.float64)
    if concentration <= 0.0:
        return archetype, base.astype(np.float32)
    alpha = np.maximum(base * float(concentration), 1e-3)
    z = gen.dirichlet(alpha).astype(np.float32)
    z /= max(float(z.sum()), 1e-8)
    return archetype, z


def sample_ubcl_z_v2(
    archetype: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
    archetype_prob: float = 0.50,
    concentration: float = 24.0,
) -> np.ndarray:
    """UBCL continuous 10D simplex sampler: 50% jittered archetype + 50% uniform simplex."""
    gen = rng if rng is not None else np.random.default_rng()
    if float(gen.random()) < float(archetype_prob):
        _, z = sample_archetype_z_v2(archetype=archetype, concentration=concentration, rng=gen)
        return z
    z = gen.dirichlet(np.ones(D_Z, dtype=np.float64)).astype(np.float32)
    z /= max(float(z.sum()), 1e-8)
    return z


def format_z_env_v2(z: np.ndarray) -> str:
    """Format a 10D personality vector `z` as comma-separated floats for CIV5_NN_Z."""
    arr = np.asarray(z, dtype=np.float32).reshape(D_Z)
    return ",".join(f"{float(v):.4f}" for v in arr)


# ---------------------------------------------------------------------------
# HL-Gauss Distributional Value Helpers (Farebrother et al., ICML 2024)
# ---------------------------------------------------------------------------
def hl_gauss_targets(
    y: torch.Tensor,
    supports: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Project scalar targets `y` ([B]) onto `K` uniform bin centers `supports` ([K]).

    Uses truncated Gaussian CDF integration over bin edges derived from `supports`:
      edges = [supports[0] - bw/2, ..., supports[-1] + bw/2]  (length K + 1)
    Normalized over [edges[0], edges[-1]] so probabilities sum strictly to 1.
    """
    y_f = y.float()
    sup = supports.to(device=y_f.device, dtype=torch.float32)
    k = int(sup.numel())
    if k < 2:
        return torch.ones((*y_f.shape, max(k, 1)), device=y_f.device, dtype=torch.float32)
    bw = (sup[-1] - sup[0]) / float(k - 1)
    edges = torch.cat([sup - 0.5 * bw, sup[-1:] + 0.5 * bw], dim=0)  # [K + 1]
    y_clamped = y_f.clamp(min=sup[0], max=sup[-1])
    denom = math.sqrt(2.0) * max(float(sigma), 1e-6)
    cdf = torch.special.erf((edges.unsqueeze(0) - y_clamped.unsqueeze(-1)) / denom)
    z = (cdf[..., -1] - cdf[..., 0]).clamp(min=1e-8).unsqueeze(-1)
    probs = ((cdf[..., 1:] - cdf[..., :-1]) / z).clamp(min=0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def hl_gauss_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    supports: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Cross-entropy loss between categorical value `logits` ([B, K]) and HL-Gauss targets."""
    target_probs = hl_gauss_targets(y, supports, sigma)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Training-Only Decoupled QDAC Value Head (Zero Actor Gradient Leakage)
# ---------------------------------------------------------------------------
class DecomposedValueHeadV2(nn.Module):
    """Training-only decoupled QDAC value head: V_win and V_shape.

    Takes concat(s, m, z, e_civ_detached, hook_onehot) directly so noisy critic
    gradients NEVER leak into civ_emb, plan_gru, state encoder, FiLM, or attention.
    Supports both scalar MSE mode (`use_hl_gauss=False`) and HL-Gauss distributional
    categorical mode (`use_hl_gauss=True`, K=51 bins). Not exported to `.cvnn`.
    """

    def __init__(
        self,
        d_s: int = D_S,
        d_m: int = D_M,
        d_z: int = D_Z,
        d_civ: int = D_CIV,
        num_hooks: int = NUM_HOOKS,
        hidden: int = 192,
        use_hl_gauss: bool = False,
        hl_num_bins: int = 51,
        hl_win_range: Tuple[float, float] = (-1.5, 1.5),
        hl_shape_range: Tuple[float, float] = (-3.0, 3.0),
        hl_sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.d_s = d_s
        self.d_m = d_m
        self.d_z = d_z
        self.d_civ = d_civ
        self.num_hooks = num_hooks
        self.use_hl_gauss = bool(use_hl_gauss)
        self.hl_num_bins = int(hl_num_bins)
        self.hl_win_range = (float(hl_win_range[0]), float(hl_win_range[1]))
        self.hl_shape_range = (float(hl_shape_range[0]), float(hl_shape_range[1]))
        self.hl_sigma_ratio = float(hl_sigma_ratio)

        in_dim = d_s + d_m + d_z + d_civ + num_hooks
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        out_dim = self.hl_num_bins if self.use_hl_gauss else 1
        self.v_win = nn.Linear(hidden, out_dim)
        self.v_shape = nn.Linear(hidden, out_dim)
        nn.init.orthogonal_(self.v_win.weight, gain=0.1)
        nn.init.zeros_(self.v_win.bias)
        nn.init.orthogonal_(self.v_shape.weight, gain=0.1)
        nn.init.zeros_(self.v_shape.bias)

        if self.use_hl_gauss:
            win_edges = torch.linspace(
                self.hl_win_range[0], self.hl_win_range[1], self.hl_num_bins + 1, dtype=torch.float32
            )
            shape_edges = torch.linspace(
                self.hl_shape_range[0], self.hl_shape_range[1], self.hl_num_bins + 1, dtype=torch.float32
            )
            self.register_buffer("win_supports", 0.5 * (win_edges[:-1] + win_edges[1:]))
            self.register_buffer("shape_supports", 0.5 * (shape_edges[:-1] + shape_edges[1:]))
            self.win_sigma = self.hl_sigma_ratio * (self.hl_win_range[1] - self.hl_win_range[0]) / float(self.hl_num_bins)
            self.shape_sigma = self.hl_sigma_ratio * (self.hl_shape_range[1] - self.hl_shape_range[0]) / float(self.hl_num_bins)
        else:
            self.win_sigma = 0.0
            self.shape_sigma = 0.0

    def forward_with_logits(
        self,
        s: torch.Tensor,
        m: torch.Tensor,
        z: torch.Tensor,
        e_civ_detached: torch.Tensor,
        hook_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hook_oh = F.one_hot(hook_id.long(), num_classes=self.num_hooks).to(dtype=s.dtype)
        x = self.trunk(torch.cat([s, m, z, e_civ_detached.detach(), hook_oh], dim=-1))
        win_out = self.v_win(x)
        shape_out = self.v_shape(x)
        if self.use_hl_gauss:
            v_win = (F.softmax(win_out.float(), dim=-1) * self.win_supports).sum(dim=-1)
            v_shape = (F.softmax(shape_out.float(), dim=-1) * self.shape_supports).sum(dim=-1)
            return v_win, v_shape, win_out, shape_out
        return win_out.squeeze(-1), shape_out.squeeze(-1), win_out, shape_out

    def hl_gauss_loss(
        self,
        win_logits: torch.Tensor,
        shape_logits: torch.Tensor,
        target_win: torch.Tensor,
        target_shape: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_hl_gauss:
            raise RuntimeError("hl_gauss_loss called on scalar DecomposedValueHeadV2")
        loss_w = hl_gauss_loss(win_logits, target_win, self.win_supports, self.win_sigma)
        loss_s = hl_gauss_loss(shape_logits, target_shape, self.shape_supports, self.shape_sigma)
        return 0.5 * (loss_w + loss_s)

    def forward(
        self,
        s: torch.Tensor,
        m: torch.Tensor,
        z: torch.Tensor,
        e_civ_detached: torch.Tensor,
        hook_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v_win, v_shape, _, _ = self.forward_with_logits(s, m, z, e_civ_detached, hook_id)
        return v_win, v_shape


# ---------------------------------------------------------------------------
# Persistent Turn Plan Memory GRU (16 floats, b_mg=-2.2 init)
# ---------------------------------------------------------------------------
class PlanMemoryGRU(nn.Module):
    """Lightweight single-gate GRU updating per-player 16-float Plan Memory once per turn.

    Exact contract:
      x_m = concat(s[0:36], z, e_civ, m_prev)  # dim = 70
      g = sigmoid(W_mg @ x_m + b_mg)           # b_mg init -2.2 -> 15-30 turn horizon
      cand = tanh(W_mc @ x_m + b_mc)
      m_new = (1 - g) * m_prev + g * cand
    """

    def __init__(
        self,
        d_s_empire: int = D_S_EMPIRE,
        d_z: int = D_Z,
        d_civ: int = D_CIV,
        d_m: int = D_M,
        init_gate_bias: float = -2.2,
    ) -> None:
        super().__init__()
        self.d_s_empire = d_s_empire
        self.d_in = d_s_empire + d_z + d_civ + d_m
        self.d_m = d_m

        self.gate_proj = nn.Linear(self.d_in, d_m)  # W_mg [D_M, 70], b_mg [D_M]
        self.cand_proj = nn.Linear(self.d_in, d_m)  # W_mc [D_M, 70], b_mc [D_M]

        nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.5)
        nn.init.constant_(self.gate_proj.bias, float(init_gate_bias))
        nn.init.xavier_uniform_(self.cand_proj.weight, gain=0.5)
        nn.init.zeros_(self.cand_proj.bias)

    def forward(
        self,
        s_empire: torch.Tensor,
        z: torch.Tensor,
        e_civ: torch.Tensor,
        m_prev: torch.Tensor,
    ) -> torch.Tensor:
        x_m = torch.cat([s_empire[..., : self.d_s_empire], z, e_civ, m_prev], dim=-1)
        g = torch.sigmoid(self.gate_proj(x_m))
        cand = torch.tanh(self.cand_proj(x_m))
        return (1.0 - g) * m_prev + g * cand


# ---------------------------------------------------------------------------
# Shared Pre-RMSNorm Cross-Candidate Self-Attention (ReZero gamma_attn=0.0)
# ---------------------------------------------------------------------------
class CrossCandidateSelfAttention(nn.Module):
    """Shared Pre-RMSNorm multi-head self-attention across valid candidates with ReZero."""

    def __init__(
        self,
        d_h: int = D_H,
        attn_heads: int = ATTN_HEADS,
        attn_dim: int = ATTN_DIM,
    ) -> None:
        super().__init__()
        if attn_dim % attn_heads != 0:
            raise ValueError(f"attn_dim ({attn_dim}) must be divisible by attn_heads ({attn_heads})")
        self.d_h = d_h
        self.attn_heads = attn_heads
        self.attn_dim = attn_dim
        self.d_head = attn_dim // attn_heads
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        self.attn_rms = nn.Parameter(torch.ones(d_h, dtype=torch.float32))
        self.q_proj = nn.Linear(d_h, attn_dim, bias=False)  # W_q [ATTN_DIM, D_H]
        self.k_proj = nn.Linear(d_h, attn_dim, bias=False)  # W_k [ATTN_DIM, D_H]
        self.v_proj = nn.Linear(d_h, attn_dim, bias=False)  # W_v [ATTN_DIM, D_H]
        self.o_proj = nn.Linear(attn_dim, d_h, bias=False)  # W_o [D_H, ATTN_DIM]
        self.gamma_attn = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.xavier_uniform_(proj.weight, gain=0.5)

    def forward(
        self,
        h_c: torch.Tensor,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            h_c:       [B, K, D_H]
            cand_mask: [B, K] bool (True for valid candidates)
        Returns:
            h_c_out:   [B, K, D_H]
        """
        bsz, num_k, _ = h_c.shape
        rms = torch.sqrt(h_c.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        h_norm = ((h_c.float() / rms) * self.attn_rms.float()).to(h_c.dtype)

        q = self.q_proj(h_norm).view(bsz, num_k, self.attn_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h_norm).view(bsz, num_k, self.attn_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h_norm).view(bsz, num_k, self.attn_heads, self.d_head).transpose(1, 2)

        with torch.amp.autocast(device_type=h_c.device.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # [B, H, K, K]
            if cand_mask is not None:
                key_mask = cand_mask[:, None, None, :]  # [B, 1, 1, K]
                scores = scores.masked_fill(~key_mask, -1e9)
            weights = F.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(weights, v)  # [B, H, K, d_head]
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, num_k, self.attn_dim)
        out = self.o_proj(ctx)  # [B, K, D_H]
        return h_c + self.gamma_attn[0] * out


# ---------------------------------------------------------------------------
# Per-Hook Pairwise Candidate Scorer
# ---------------------------------------------------------------------------
class HookHeadV2(nn.Module):
    """Per-hook candidate scorer matching BINARY_CONTRACT_V2.md section 1.6."""

    def __init__(self, d_c: int = D_C, d_h: int = D_H, d_p: int = D_P) -> None:
        super().__init__()
        self.cand_proj = nn.Linear(d_c, d_h)      # W_c [D_H, D_C], b_c [D_H]
        self.pair_proj = nn.Linear(3 * d_h, d_p)  # W_p [D_P, 3*D_H], b_p [D_P]
        self.out_proj = nn.Linear(d_p, 1)         # w_out [1, D_P], b_out [1]

        nn.init.kaiming_uniform_(self.cand_proj.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.cand_proj.bias)
        nn.init.kaiming_uniform_(self.pair_proj.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.pair_proj.bias)
        nn.init.orthogonal_(self.out_proj.weight, gain=0.1)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        h_s: torch.Tensor,
        cands: torch.Tensor,
        shared_attn: CrossCandidateSelfAttention,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            h_s:         [B, D_H]
            cands:       [B, K, D_C]
            shared_attn: CrossCandidateSelfAttention
            cand_mask:   [B, K] bool
        Returns:
            delta:       [B, K]
        """
        h_c = F.silu(self.cand_proj(cands))                         # [B, K, D_H]
        h_c_att = shared_attn(h_c, cand_mask=cand_mask)             # [B, K, D_H]
        h_s_exp = h_s.unsqueeze(1).expand_as(h_c_att)               # [B, K, D_H]
        pair_in = torch.cat([h_s_exp, h_c_att, h_s_exp * h_c_att], dim=-1)  # [B, K, 3*D_H]
        h_p = F.silu(self.pair_proj(pair_in))                       # [B, K, D_P]
        return self.out_proj(h_p).squeeze(-1)                       # [B, K]


# ---------------------------------------------------------------------------
# Pre-Grouped Batched Plan Memory Index Structure (Zero Per-Step Python Loops)
# ---------------------------------------------------------------------------
@dataclass
class PlanMemoryGroup:
    """Pre-grouped batched trajectory turn indices for vectorized `unroll_plan_memory`.

    All index tensors live on the target device so repeated `unroll_plan_memory` calls
    incur zero GPU->CPU syncs and zero per-step Python loops.
    """

    num_steps: int
    num_traj: int
    max_len: int
    min_len: int
    step_idx: torch.Tensor                # [num_traj, max_len] int64 (row index of first step per turn)
    valid_mask: torch.Tensor              # [num_traj, max_len] bool
    step_traj_idx: torch.Tensor           # [num_covered] int64
    step_turn_slot: torch.Tensor          # [num_covered] int64
    step_src_idx: Optional[torch.Tensor]  # None if dense 0..num_steps-1 in row order, else [num_covered] int64
    seq_lens: Optional[torch.Tensor] = None  # CPU int64 [num_traj] for pack_padded_sequence

    def to(self, device: torch.device, non_blocking: bool = False) -> "PlanMemoryGroup":
        nb = bool(non_blocking and device.type == "cuda")
        return PlanMemoryGroup(
            num_steps=self.num_steps,
            num_traj=self.num_traj,
            max_len=self.max_len,
            min_len=self.min_len,
            step_idx=self.step_idx.to(device, non_blocking=nb),
            valid_mask=self.valid_mask.to(device, non_blocking=nb),
            step_traj_idx=self.step_traj_idx.to(device, non_blocking=nb),
            step_turn_slot=self.step_turn_slot.to(device, non_blocking=nb),
            step_src_idx=(
                self.step_src_idx.to(device, non_blocking=nb)
                if self.step_src_idx is not None
                else None
            ),
            seq_lens=self.seq_lens,
        )


def precompute_traj_turn_slots(
    turn_np: np.ndarray,
    pidx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-trajectory local first-step offsets and turn-slot ids in pure NumPy.

    Args:
        turn_np: Full batch turn array [N].
        pidx:    Chronologically ordered row indices for one `(game, player)` trajectory [L].

    Returns:
        local_first_offsets: [T_traj] int64 offsets in `0..L-1` where each new turn begins.
        local_turn_slots:    [L] int64 turn slot in `0..T_traj-1` for every step in the trajectory.
    """
    seg_len = int(pidx.shape[0])
    if seg_len == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    t_arr = turn_np[pidx]
    is_new = np.empty(seg_len, dtype=bool)
    is_new[0] = True
    if seg_len > 1:
        is_new[1:] = t_arr[1:] != t_arr[:-1]
    local_first_offsets = np.flatnonzero(is_new).astype(np.int64, copy=False)
    local_turn_slots = np.cumsum(is_new, dtype=np.int64) - 1
    return local_first_offsets, local_turn_slots


def build_plan_memory_group(
    turn_np: np.ndarray,
    traj_indices: Sequence[Union[torch.Tensor, np.ndarray]],
    num_steps: int,
    device: Optional[torch.device] = None,
    precomputed_slots: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
) -> Optional[PlanMemoryGroup]:
    """Vectorized NumPy builder for `PlanMemoryGroup` (zero per-step Python loops)."""
    if num_steps <= 0 or not traj_indices:
        return None

    first_step_arrays: List[np.ndarray] = []
    src_parts: List[np.ndarray] = []
    b_parts: List[np.ndarray] = []
    t_parts: List[np.ndarray] = []
    max_len = 0
    min_len = 1 << 30

    for t_i, idx_t in enumerate(traj_indices):
        idx_np = (
            idx_t.detach().to("cpu").numpy()
            if isinstance(idx_t, torch.Tensor)
            else np.asarray(idx_t, dtype=np.int64)
        )
        seg_len = int(idx_np.size)
        if seg_len == 0:
            continue
        b_idx = len(first_step_arrays)
        if precomputed_slots is not None:
            local_first, local_slots = precomputed_slots[t_i]
        else:
            local_first, local_slots = precompute_traj_turn_slots(turn_np, idx_np)
        fsteps = idx_np[local_first]
        seq_len = int(fsteps.shape[0])
        first_step_arrays.append(fsteps)
        src_parts.append(idx_np)
        b_parts.append(np.full(seg_len, b_idx, dtype=np.int64))
        t_parts.append(local_slots)
        if seq_len > max_len:
            max_len = seq_len
        if seq_len < min_len:
            min_len = seq_len

    if max_len == 0:
        return None

    num_b = len(first_step_arrays)
    step_idx_np = np.zeros((num_b, max_len), dtype=np.int64)
    valid_np = np.zeros((num_b, max_len), dtype=bool)
    seq_lens_np = np.empty(num_b, dtype=np.int64)
    for b_idx, fsteps in enumerate(first_step_arrays):
        seq_len = int(fsteps.shape[0])
        step_idx_np[b_idx, :seq_len] = fsteps
        valid_np[b_idx, :seq_len] = True
        seq_lens_np[b_idx] = seq_len

    src_all = np.concatenate(src_parts, axis=0)
    b_all = np.concatenate(b_parts, axis=0)
    t_all = np.concatenate(t_parts, axis=0)

    # If every row 0..num_steps-1 is covered, reorder into dense row order so
    # unroll_plan_memory can gather directly with m_grid[step_traj_idx, step_turn_slot]
    covered = np.zeros(num_steps, dtype=bool)
    covered[src_all] = True
    if bool(covered.all()):
        inv_b = np.empty(num_steps, dtype=np.int64)
        inv_t = np.empty(num_steps, dtype=np.int64)
        inv_b[src_all] = b_all
        inv_t[src_all] = t_all
        step_traj_t = torch.from_numpy(inv_b)
        step_turn_t = torch.from_numpy(inv_t)
        step_src_t: Optional[torch.Tensor] = None
    else:
        step_traj_t = torch.from_numpy(b_all)
        step_turn_t = torch.from_numpy(t_all)
        step_src_t = torch.from_numpy(src_all)

    grp = PlanMemoryGroup(
        num_steps=num_steps,
        num_traj=num_b,
        max_len=max_len,
        min_len=min_len,
        step_idx=torch.from_numpy(step_idx_np),
        valid_mask=torch.from_numpy(valid_np),
        step_traj_idx=step_traj_t,
        step_turn_slot=step_turn_t,
        step_src_idx=step_src_t,
        seq_lens=torch.from_numpy(seq_lens_np),
    )
    return grp.to(device) if device is not None else grp


def pack_minibatch_plan_group(
    seg_lens: Sequence[int],
    local_first_list: Sequence[np.ndarray],
    local_slots_list: Sequence[np.ndarray],
    device: Optional[torch.device] = None,
) -> Optional[PlanMemoryGroup]:
    """Build a dense in-order `PlanMemoryGroup` for a packed trajectory minibatch in O(N_traj)."""
    num_b = len(seg_lens)
    if num_b == 0:
        return None
    seq_lens = [int(f.shape[0]) for f in local_first_list]
    max_len = max(seq_lens)
    min_len = min(seq_lens)
    if max_len == 0:
        return None

    step_idx_np = np.zeros((num_b, max_len), dtype=np.int64)
    valid_np = np.zeros((num_b, max_len), dtype=bool)
    offset = 0
    for b_idx in range(num_b):
        f_off = local_first_list[b_idx]
        sl = int(f_off.shape[0])
        step_idx_np[b_idx, :sl] = f_off + offset
        valid_np[b_idx, :sl] = True
        offset += int(seg_lens[b_idx])

    step_traj_np = np.repeat(np.arange(num_b, dtype=np.int64), np.asarray(seg_lens, dtype=np.int64))
    step_turn_np = np.concatenate(local_slots_list, axis=0)
    grp = PlanMemoryGroup(
        num_steps=offset,
        num_traj=num_b,
        max_len=max_len,
        min_len=min_len,
        step_idx=torch.from_numpy(step_idx_np),
        valid_mask=torch.from_numpy(valid_np),
        step_traj_idx=torch.from_numpy(step_traj_np),
        step_turn_slot=torch.from_numpy(step_turn_np),
        step_src_idx=None,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
    )
    return grp.to(device) if device is not None else grp


# ---------------------------------------------------------------------------
# Full v2 Neural Policy Network
# ---------------------------------------------------------------------------
class CivNeuralPolicyNetV2(nn.Module):
    """Civ V v2 residual neural policy network + training-only decoupled QDAC critic."""

    def __init__(
        self,
        num_hooks: int = NUM_HOOKS,
        num_civs: int = NUM_CIVS,
        d_civ: int = D_CIV,
        d_z: int = D_Z,
        d_m: int = D_M,
        d_s: int = D_S,
        d_c: int = D_C,
        d_h: int = D_H,
        d_p: int = D_P,
        attn_heads: int = ATTN_HEADS,
        attn_dim: int = ATTN_DIM,
        init_beta: float = 1.0,
        init_gate_bias: float = -2.2,
        use_hl_gauss: bool = False,
        hl_num_bins: int = 51,
        hl_win_range: Tuple[float, float] = (-1.5, 1.5),
        hl_shape_range: Tuple[float, float] = (-3.0, 3.0),
        hl_sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.num_hooks = num_hooks
        self.num_civs = num_civs
        self.d_civ = d_civ
        self.d_z = d_z
        self.d_m = d_m
        self.d_s = d_s
        self.d_c = d_c
        self.d_h = d_h
        self.d_p = d_p
        self.attn_heads = attn_heads
        self.attn_dim = attn_dim
        self.d_in_s = d_s + d_m + d_civ
        self.use_hl_gauss = bool(use_hl_gauss)

        # 1. Residual scale per hook
        self.beta = nn.Parameter(torch.full((num_hooks,), float(init_beta), dtype=torch.float32))

        # 2. Learned per-civilization embedding
        self.civ_emb = nn.Embedding(num_civs, d_civ)
        nn.init.normal_(self.civ_emb.weight, mean=0.0, std=0.05)

        # 3. Persistent Turn Plan Memory GRU
        self.plan_gru = PlanMemoryGRU(
            d_s_empire=D_S_EMPIRE,
            d_z=d_z,
            d_civ=d_civ,
            d_m=d_m,
            init_gate_bias=init_gate_bias,
        )

        # 4. 2-layer FiLM residual State + Memory + Civ Encoder
        self.state_proj1 = nn.Linear(self.d_in_s, d_h)  # W_s1 [D_H, 72], b_s1 [D_H]
        self.film_proj1 = nn.Linear(d_z, 2 * d_h)       # W_film1 [2*D_H, D_Z], b_film1 [2*D_H]
        self.state_proj2 = nn.Linear(d_h, d_h)          # W_s2 [D_H, D_H], b_s2 [D_H]
        self.film_proj2 = nn.Linear(d_z, 2 * d_h)       # W_film2 [2*D_H, D_Z], b_film2 [2*D_H]

        for proj in (self.state_proj1, self.state_proj2):
            nn.init.kaiming_uniform_(proj.weight, a=0.0, nonlinearity="relu")
            nn.init.zeros_(proj.bias)
        for film in (self.film_proj1, self.film_proj2):
            nn.init.normal_(film.weight, mean=0.0, std=0.05)
            nn.init.zeros_(film.bias)

        # 5. Shared Pre-RMSNorm Cross-Candidate Self-Attention (ReZero)
        self.cand_attn = CrossCandidateSelfAttention(
            d_h=d_h,
            attn_heads=attn_heads,
            attn_dim=attn_dim,
        )

        # 6. Per-hook candidate heads (7 branchless heads)
        self.hooks = nn.ModuleList([HookHeadV2(d_c=d_c, d_h=d_h, d_p=d_p) for _ in range(num_hooks)])

        # 7. Training-only decoupled QDAC value head (NOT exported to .cvnn)
        self.value_head = DecomposedValueHeadV2(
            d_s=d_s,
            d_m=d_m,
            d_z=d_z,
            d_civ=d_civ,
            num_hooks=num_hooks,
            hidden=192,
            use_hl_gauss=self.use_hl_gauss,
            hl_num_bins=hl_num_bins,
            hl_win_range=hl_win_range,
            hl_shape_range=hl_shape_range,
            hl_sigma_ratio=hl_sigma_ratio,
        )

    def lookup_civ_emb(self, civ_id: torch.Tensor) -> torch.Tensor:
        """Clamp civ_id to [0, NUM_CIVS-1] and return e_civ [B, D_CIV]."""
        civ_idx = civ_id.long().clamp(0, self.num_civs - 1)
        return self.civ_emb(civ_idx)

    def update_memory(
        self,
        s: torch.Tensor,
        m_prev: torch.Tensor,
        z: torch.Tensor,
        civ_id: torch.Tensor,
    ) -> torch.Tensor:
        """Run one turn update of the persistent 16-float Plan Memory GRU."""
        e_civ = self.lookup_civ_emb(civ_id)
        return self.plan_gru(s[..., :D_S_EMPIRE], z, e_civ, m_prev)

    def unroll_plan_memory(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        civ_id: torch.Tensor,
        turn: Optional[torch.Tensor] = None,
        traj_indices: Optional[Sequence[Union[torch.Tensor, np.ndarray]]] = None,
        plan_group: Optional[PlanMemoryGroup] = None,
    ) -> torch.Tensor:
        """Vectorized batched unroll of `self.plan_gru` over all trajectories in parallel.

        Either pass a pre-computed `plan_group` (zero GPU->CPU sync, zero Python step
        loops) or `(turn, traj_indices)` where each element of `traj_indices` gives the
        chronologically ordered row indices for one `(game, player)` episode.

        Resets `m = 0` at episode start, steps `self.plan_gru` once per new turn across
        all `N_traj` trajectories in one batched matmul per turn slot `k in range(T_max)`,
        reuses that turn's `m` for all hooks on the same turn, and preserves exact
        autograd flow into `self.plan_gru` and `self.civ_emb`.
        """
        n = int(s.shape[0])
        dev = s.device
        dtype = s.dtype
        if n == 0:
            return torch.zeros((0, self.d_m), device=dev, dtype=dtype)

        grp = plan_group
        if grp is None:
            if not traj_indices or turn is None:
                return torch.zeros((n, self.d_m), device=dev, dtype=dtype)
            turn_cpu = turn.detach().to("cpu").numpy()
            grp = build_plan_memory_group(turn_cpu, traj_indices, num_steps=n, device=dev)
            if grp is None:
                return torch.zeros((n, self.d_m), device=dev, dtype=dtype)
        elif grp.step_idx.device != dev:
            grp = grp.to(dev)

        num_b = grp.num_traj
        max_len = grp.max_len
        min_len = grp.min_len
        flat_idx = grp.step_idx.reshape(-1)

        s_emp_seq = s[flat_idx, :D_S_EMPIRE].view(num_b, max_len, D_S_EMPIRE)
        z_seq = z[flat_idx].view(num_b, max_len, self.d_z)
        e_civ_seq = self.lookup_civ_emb(civ_id[flat_idx]).view(num_b, max_len, self.d_civ)

        # Pre-project the non-recurrent inputs [s_emp, z, e_civ] across all (N_traj, T_max)
        # in ONE fused GEMM so the turn loop only runs a single tiny [N_traj, D_M] -> [N_traj, 2*D_M]
        # matmul per turn step while preserving exact mathematical & autograd parity with PlanMemoryGRU.
        d_u = D_S_EMPIRE + self.d_z + self.d_civ
        u_seq = torch.cat([s_emp_seq, z_seq, e_civ_seq], dim=-1)  # [N_traj, T_max, 54]
        w_g = self.plan_gru.gate_proj.weight
        b_g = self.plan_gru.gate_proj.bias
        w_c = self.plan_gru.cand_proj.weight
        b_c = self.plan_gru.cand_proj.bias
        w_u = torch.cat([w_g[:, :d_u], w_c[:, :d_u]], dim=0)      # [2*D_M, 54]
        w_m = torch.cat([w_g[:, d_u:], w_c[:, d_u:]], dim=0)      # [2*D_M, D_M]
        b_both = torch.cat([b_g, b_c], dim=0)                     # [2*D_M]
        u_proj = F.linear(u_seq, w_u, b_both)                     # [N_traj, T_max, 2*D_M]

        m_curr = torch.zeros((num_b, self.d_m), device=dev, dtype=u_proj.dtype)
        u_proj_steps = u_proj.transpose(0, 1).contiguous().unbind(0)
        valid_steps = (
            grp.valid_mask.transpose(0, 1).unsqueeze(-1).contiguous().unbind(0)
            if min_len < max_len
            else ()
        )
        m_steps: List[torch.Tensor] = []
        for k in range(max_len):
            gc = u_proj_steps[k] + F.linear(m_curr, w_m)
            g_pre, c_pre = gc.chunk(2, dim=-1)
            g = torch.sigmoid(g_pre)
            cand = torch.tanh(c_pre)
            m_next = (1.0 - g) * m_curr + g * cand
            if k >= min_len:
                m_curr = torch.where(valid_steps[k], m_next, m_curr)
            else:
                m_curr = m_next
            m_steps.append(m_curr)

        m_grid = torch.stack(m_steps, dim=1)  # [N_traj, T_max, D_M]
        m_gathered = m_grid[grp.step_traj_idx, grp.step_turn_slot]
        if grp.step_src_idx is None:
            return m_gathered
        m_out = torch.zeros((n, self.d_m), device=dev, dtype=m_gathered.dtype)
        m_out.index_copy_(0, grp.step_src_idx, m_gathered)
        return m_out

    def encode_state(
        self,
        s: torch.Tensor,
        m: torch.Tensor,
        z: torch.Tensor,
        e_civ: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 2-layer FiLM residual state+memory+civ embedding h_s [B, D_H]."""
        x_s = torch.cat([s, m, e_civ], dim=-1)  # [B, 72]

        f1 = self.film_proj1(z)
        g1 = 1.0 + torch.tanh(f1[..., : self.d_h])
        b1 = f1[..., self.d_h :]
        h1 = F.silu(g1 * self.state_proj1(x_s) + b1)

        f2 = self.film_proj2(z)
        g2 = 1.0 + torch.tanh(f2[..., : self.d_h])
        b2 = f2[..., self.d_h :]
        h_s = h1 + F.silu(g2 * self.state_proj2(h1) + b2)
        return h_s

    def forward(
        self,
        hook_id: torch.Tensor,
        civ_id: torch.Tensor,
        z: torch.Tensor,
        m: torch.Tensor,
        s: torch.Tensor,
        base_scores: torch.Tensor,
        cands: torch.Tensor,
        cand_mask: Optional[torch.Tensor] = None,
        return_value_logits: bool = False,
        sparse_hooks: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        """Compute candidate logits and decoupled QDAC value estimates.

        When `sparse_hooks=False` (default, DDP-safe), evaluates all 7 hook heads
        branchlessly and selects by `hook_id`, ensuring every parameter participates
        in the autograd graph for DDP without needing `find_unused_parameters=True`.
        When `sparse_hooks=True` (single-GPU / inference), dispatches each hook head
        only on rows matching that `hook_id` (exact mathematical & gradient parity,
        2x-4x faster).

        Args:
            hook_id:     [B] int64 in 0..NUM_HOOKS-1
            civ_id:      [B] int64 in 0..NUM_CIVS-1 (clamped)
            z:           [B, D_Z] float32
            m:           [B, D_M] float32 (player's Plan Memory at this decision)
            s:           [B, D_S] float32
            base_scores: [B, K] float32
            cands:       [B, K, D_C] float32
            cand_mask:   [B, K] bool (True for valid candidates)

        Returns:
            logits:  [B, K] float32 (invalid positions masked to -1e9)
            v_win:   [B] float32
            v_shape: [B] float32
        """
        e_civ = self.lookup_civ_emb(civ_id)                   # [B, D_CIV]
        h_s = self.encode_state(s, m, z, e_civ)               # [B, D_H]

        use_sparse = sparse_hooks and not (
            hasattr(torch, "compiler") and torch.compiler.is_compiling()
        )
        if use_sparse:
            bsz, k_max = base_scores.shape
            delta = torch.empty((bsz, k_max), device=h_s.device, dtype=h_s.dtype)
            counts = torch.bincount(hook_id, minlength=self.num_hooks).cpu().tolist()
            order = torch.argsort(hook_id)
            off = 0
            for h_idx, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                idx_h = order[off : off + cnt]
                off += cnt
                d_h = self.hooks[h_idx](
                    h_s[idx_h],
                    cands[idx_h],
                    self.cand_attn,
                    cand_mask=cand_mask[idx_h] if cand_mask is not None else None,
                )
                delta[idx_h] = d_h.to(dtype=delta.dtype)
        else:
            # Branchless evaluation across all 7 hook heads: [B, NUM_HOOKS, K]
            all_deltas = torch.stack(
                [head(h_s, cands, self.cand_attn, cand_mask=cand_mask) for head in self.hooks],
                dim=1,
            )
            batch_idx = torch.arange(hook_id.shape[0], device=hook_id.device)
            delta = all_deltas[batch_idx, hook_id]            # [B, K]
        beta_h = self.beta[hook_id].unsqueeze(-1)             # [B, 1]

        # Center base_scores across valid candidates (idempotent if already centered)
        if cand_mask is not None:
            masked_base = base_scores.masked_fill(~cand_mask, -1e9)
            max_base = masked_base.max(dim=-1, keepdim=True).values
            base_centered = base_scores - max_base
            logits = base_centered + beta_h * delta
            logits = logits.masked_fill(~cand_mask, -1e9)
        else:
            max_base = base_scores.max(dim=-1, keepdim=True).values
            logits = (base_scores - max_base) + beta_h * delta

        # Strictly decoupled QDAC critic: m and e_civ are detached so zero critic grads leak to actor
        if return_value_logits:
            v_win, v_shape, win_logits, shape_logits = self.value_head.forward_with_logits(
                s, m.detach(), z, e_civ.detach(), hook_id
            )
            return logits, v_win, v_shape, win_logits, shape_logits
        v_win, v_shape = self.value_head(s, m.detach(), z, e_civ.detach(), hook_id)
        return logits, v_win, v_shape

    def actor_film_parameters(self) -> List[nn.Parameter]:
        """FiLM conditioning parameters (film_proj1/2): 1x LR with stronger weight decay (1e-2)."""
        params: List[nn.Parameter] = []
        params.extend(self.film_proj1.parameters())
        params.extend(self.film_proj2.parameters())
        return params

    def actor_trunk_parameters(self) -> List[nn.Parameter]:
        """Actor trunk parameters (state_proj1/2, plan_gru, per-hook heads): 1x LR."""
        params: List[nn.Parameter] = []
        params.extend(self.state_proj1.parameters())
        params.extend(self.state_proj2.parameters())
        params.extend(self.plan_gru.parameters())
        for head in self.hooks:
            params.extend(head.parameters())
        return params

    def actor_fast_parameters(self) -> List[nn.Parameter]:
        """Fast-adapting actor conditioning parameters (beta, civ_emb, attn): 2x LR."""
        params: List[nn.Parameter] = [self.beta]
        params.extend(self.civ_emb.parameters())
        params.extend(self.cand_attn.parameters())
        return params

    def critic_parameters(self) -> List[nn.Parameter]:
        """Decoupled training-only QDAC value head parameters: 3x LR."""
        return list(self.value_head.parameters())

    def policy_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return only the policy parameters (excluding value_head)."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("value_head.")}


# ---------------------------------------------------------------------------
# Binary .cvnn v2 Export / Load (exact match to docs/BINARY_CONTRACT_V2.md)
# ---------------------------------------------------------------------------
def expected_cvnn_v2_num_floats(
    num_hooks: int = NUM_HOOKS,
    num_civs: int = NUM_CIVS,
    d_civ: int = D_CIV,
    d_z: int = D_Z,
    d_m: int = D_M,
    d_s: int = D_S,
    d_c: int = D_C,
    d_h: int = D_H,
    d_p: int = D_P,
    attn_dim: int = ATTN_DIM,
) -> int:
    """Exact number of float32 weights in a v2 `.cvnn` file."""
    d_in_m = D_S_EMPIRE + d_z + d_civ + d_m
    d_in_s = d_s + d_m + d_civ

    beta_n = num_hooks
    civ_n = num_civs * d_civ
    gru_n = 2 * (d_m * d_in_m + d_m)
    enc_n = (
        d_h * d_in_s + d_h
        + (2 * d_h) * d_z + (2 * d_h)
        + d_h * d_h + d_h
        + (2 * d_h) * d_z + (2 * d_h)
    )
    attn_n = d_h + 3 * (attn_dim * d_h) + (d_h * attn_dim) + 1
    per_hook = d_h * d_c + d_h + d_p * (3 * d_h) + d_p + d_p + 1
    return beta_n + civ_n + gru_n + enc_n + attn_n + num_hooks * per_hook


def export_cvnn_v2(model: CivNeuralPolicyNetV2, path: Union[str, os.PathLike]) -> int:
    """Export policy weights of `model` to little-endian `.cvnn` v2 binary format.

    Atomic write via temp file + fsync + os.replace. Value head is NOT exported.
    Returns total bytes written.
    """
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    header = HEADER_STRUCT_V2.pack(
        CVNN_MAGIC,
        CVNN_VERSION,
        m.num_hooks,
        m.num_civs,
        m.d_civ,
        m.d_z,
        m.d_m,
        m.d_s,
        m.d_c,
        m.d_h,
        m.d_p,
        m.attn_heads,
        m.attn_dim,
    )

    arrays: List[np.ndarray] = []

    def push(t: torch.Tensor, expected_shape: Tuple[int, ...]) -> None:
        arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        if arr.shape != expected_shape:
            raise ValueError(f"Expected tensor shape {expected_shape}, got {arr.shape}")
        arrays.append(arr.reshape(-1))

    d_in_m = D_S_EMPIRE + m.d_z + m.d_civ + m.d_m
    d_in_s = m.d_s + m.d_m + m.d_civ

    # 1. beta [NUM_HOOKS]
    push(m.beta, (m.num_hooks,))
    # 2. civ_emb [NUM_CIVS, D_CIV]
    push(m.civ_emb.weight, (m.num_civs, m.d_civ))
    # 3. Turn Plan Memory GRU
    push(m.plan_gru.gate_proj.weight, (m.d_m, d_in_m))
    push(m.plan_gru.gate_proj.bias, (m.d_m,))
    push(m.plan_gru.cand_proj.weight, (m.d_m, d_in_m))
    push(m.plan_gru.cand_proj.bias, (m.d_m,))
    # 4. State + Memory + Civ 2-layer FiLM Encoder
    push(m.state_proj1.weight, (m.d_h, d_in_s))
    push(m.state_proj1.bias, (m.d_h,))
    push(m.film_proj1.weight, (2 * m.d_h, m.d_z))
    push(m.film_proj1.bias, (2 * m.d_h,))
    push(m.state_proj2.weight, (m.d_h, m.d_h))
    push(m.state_proj2.bias, (m.d_h,))
    push(m.film_proj2.weight, (2 * m.d_h, m.d_z))
    push(m.film_proj2.bias, (2 * m.d_h,))
    # 5. Shared Cross-Candidate Self-Attention (ReZero)
    push(m.cand_attn.attn_rms, (m.d_h,))
    push(m.cand_attn.q_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.k_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.v_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.o_proj.weight, (m.d_h, m.attn_dim))
    push(m.cand_attn.gamma_attn, (1,))
    # 6. Per hook h in 0..NUM_HOOKS-1
    for h in range(m.num_hooks):
        head = m.hooks[h]
        push(head.cand_proj.weight, (m.d_h, m.d_c))
        push(head.cand_proj.bias, (m.d_h,))
        push(head.pair_proj.weight, (m.d_p, 3 * m.d_h))
        push(head.pair_proj.bias, (m.d_p,))
        push(head.out_proj.weight.reshape(m.d_p), (m.d_p,))
        push(head.out_proj.bias.reshape(1), (1,))

    flat = np.concatenate(arrays).astype("<f4", copy=False)
    exp = expected_cvnn_v2_num_floats(
        m.num_hooks, m.num_civs, m.d_civ, m.d_z, m.d_m, m.d_s, m.d_c, m.d_h, m.d_p, m.attn_dim
    )
    assert flat.size == exp, f"Weight count mismatch: {flat.size} != {exp}"

    payload = header + flat.tobytes()
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return len(payload)


def load_cvnn_v2(model: CivNeuralPolicyNetV2, path: Union[str, os.PathLike]) -> CivNeuralPolicyNetV2:
    """Load policy weights from a `.cvnn` v2 binary file into `model` in-place."""
    m = model.module if hasattr(model, "module") else model
    data = Path(path).read_bytes()
    if len(data) < HEADER_STRUCT_V2.size:
        raise ValueError(f"File too small for CVNN v2 header: {len(data)} bytes")

    (
        magic,
        version,
        num_hooks,
        num_civs,
        d_civ,
        d_z,
        d_m,
        d_s,
        d_c,
        d_h,
        d_p,
        attn_heads,
        attn_dim,
    ) = HEADER_STRUCT_V2.unpack_from(data, 0)

    if magic != CVNN_MAGIC:
        raise ValueError(f"Bad CVNN magic: 0x{magic:08X} (expected 0x{CVNN_MAGIC:08X})")
    if version != CVNN_VERSION:
        raise ValueError(f"Unsupported CVNN version: {version} (expected {CVNN_VERSION})")

    file_cfg = (num_hooks, num_civs, d_civ, d_z, d_m, d_s, d_c, d_h, d_p, attn_heads, attn_dim)
    model_cfg = (
        m.num_hooks,
        m.num_civs,
        m.d_civ,
        m.d_z,
        m.d_m,
        m.d_s,
        m.d_c,
        m.d_h,
        m.d_p,
        m.attn_heads,
        m.attn_dim,
    )
    if file_cfg != model_cfg:
        raise ValueError(f"CVNN v2 shape mismatch: file={file_cfg} vs model={model_cfg}")

    exp_floats = expected_cvnn_v2_num_floats(
        num_hooks, num_civs, d_civ, d_z, d_m, d_s, d_c, d_h, d_p, attn_dim
    )
    body = data[HEADER_STRUCT_V2.size :]
    if len(body) != exp_floats * 4:
        raise ValueError(f"CVNN v2 payload size mismatch: {len(body)} bytes != {exp_floats * 4}")

    flat = np.frombuffer(body, dtype="<f4")
    offset = 0

    def pop(shape: Tuple[int, ...]) -> torch.Tensor:
        nonlocal offset
        n = int(np.prod(shape))
        arr = flat[offset : offset + n].reshape(shape).copy()
        offset += n
        return torch.from_numpy(arr)

    d_in_m = D_S_EMPIRE + m.d_z + m.d_civ + m.d_m
    d_in_s = m.d_s + m.d_m + m.d_civ

    with torch.no_grad():
        m.beta.copy_(pop((m.num_hooks,)))
        m.civ_emb.weight.copy_(pop((m.num_civs, m.d_civ)))
        m.plan_gru.gate_proj.weight.copy_(pop((m.d_m, d_in_m)))
        m.plan_gru.gate_proj.bias.copy_(pop((m.d_m,)))
        m.plan_gru.cand_proj.weight.copy_(pop((m.d_m, d_in_m)))
        m.plan_gru.cand_proj.bias.copy_(pop((m.d_m,)))
        m.state_proj1.weight.copy_(pop((m.d_h, d_in_s)))
        m.state_proj1.bias.copy_(pop((m.d_h,)))
        m.film_proj1.weight.copy_(pop((2 * m.d_h, m.d_z)))
        m.film_proj1.bias.copy_(pop((2 * m.d_h,)))
        m.state_proj2.weight.copy_(pop((m.d_h, m.d_h)))
        m.state_proj2.bias.copy_(pop((m.d_h,)))
        m.film_proj2.weight.copy_(pop((2 * m.d_h, m.d_z)))
        m.film_proj2.bias.copy_(pop((2 * m.d_h,)))
        m.cand_attn.attn_rms.copy_(pop((m.d_h,)))
        m.cand_attn.q_proj.weight.copy_(pop((m.attn_dim, m.d_h)))
        m.cand_attn.k_proj.weight.copy_(pop((m.attn_dim, m.d_h)))
        m.cand_attn.v_proj.weight.copy_(pop((m.attn_dim, m.d_h)))
        m.cand_attn.o_proj.weight.copy_(pop((m.d_h, m.attn_dim)))
        m.cand_attn.gamma_attn.copy_(pop((1,)))
        for h in range(m.num_hooks):
            head = m.hooks[h]
            head.cand_proj.weight.copy_(pop((m.d_h, m.d_c)))
            head.cand_proj.bias.copy_(pop((m.d_h,)))
            head.pair_proj.weight.copy_(pop((m.d_p, 3 * m.d_h)))
            head.pair_proj.bias.copy_(pop((m.d_p,)))
            head.out_proj.weight.copy_(pop((1, m.d_p)))
            head.out_proj.bias.copy_(pop((1,)))

    assert offset == exp_floats
    return m
