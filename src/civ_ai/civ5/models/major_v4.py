"""Civ V Neural Policy Network v4 CivFormer World-Entity Encoder (`CVN4` binary contract).

Plug-in upgrade to `CivNeuralPolicyNetV3` (`v3-SimBa`) supporting 1L-d64, 2L-d128, and 4L-d128
CivFormer configurations under ONE shared `CVN4` binary contract:
  - Per-type encoders (`W_city[d_e, 16], b_city, g_city`, `W_opp[d_e, 16], b_opp, g_opp`,
    `W_unit[d_e, 12], b_unit, g_unit`, `type_emb[3, d_e]`):
      `h = SiLU(RMSNorm(Linear(x))) + type_emb[type_id]`.
  - `n_ent_layers` Pre-RMSNorm Entity Transformer blocks (`n_ent_heads = 4`, `d_ffn = 2 * d_e`, SiLU):
      * Optional Relative Spatial Distance Bias (`ent_flags & 1`): adds
        `w_dist[h] * sqrt((dx_i - dx_j)^2 + (dy_i - dy_j)^2)` to `Q K^T / sqrt(d_head)` for pairs
        where both tokens are spatial (Cities: slots 14,15; Units: slots 10,11; Opponents: non-spatial),
        with `w_dist[n_ent_heads]` zero-initialized.
      * Optional GTrXL-style Sigmoid Residual Gate (`ent_flags & 2`): scales each block's attention
        and FFN residual updates by `sigmoid(gate_attn[d_e])` and `sigmoid(gate_ffn[d_e])`
        (initialized to `-1.0` -> `sigmoid(-1) ~ 0.2689`).
  - Set-Transformer PMA Pool (`n_pma_seeds = 4`):
      `Q = W_pma_q(RMSNorm(pma_seeds, g_pma_q))`,
      `K, V = split(W_pma_kv(RMSNorm(E, g_pma_kv)))`,
      `e_ctx = RMSNorm(W_pma_proj(flat(W_pma_o(SDPA(Q, K, V)))), g_ectx)` (exact 0.0 when L == 0).
  - Exact `0.0` Warm-Start from `CVN3` (`M12`/`M13`) with zero saddle points:
      * `W_ent_trunk [224, d_e] = 0` into SimBa trunk input.
      * `W_me_g, W_me_c [32, d_e] = 0` into `PlanMemoryGRUV3`.
      * ReZero `gamma_ce = 0.0` Candidate-to-Entity Cross-Attention
        (`W_ceq[d_e, 224], W_cekv[2*d_e, d_e], W_ceo[224, d_e]` non-zero so step-1 `dL/dgamma_ce != 0`).
      * Training-only detached `value_head.entity_val_proj [256, d_e] = 0` into `SimBaValueHeadV4`.
  - Deduplicated snapshot encoding (`encode_entities` + `ent_snap_idx`): encodes each unique
    `(game, player, turn)` snapshot ONCE per minibatch (~10x fewer encoder calls, <200 MB VRAM).
  - Binary Format `CVN4` (`magic=0x344E5643` "CVN4", 96B header = 64B CVN3 header + 8x uint32
    `[ent_version=1, d_e, n_ent_heads, n_ent_layers, n_pma_seeds, d_ffn, ent_flags, reserved=0]`).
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

from civ_ai.civ5.models.major_v3 import (
    ATTN_DIM,
    ATTN_HEADS,
    BETA_MAX,
    BETA_MIN,
    CVNN_V3_MAGIC,
    CVNN_V3_VERSION,
    D_C,
    D_CIV,
    D_FF,
    D_H,
    D_M,
    D_P,
    D_S,
    D_S_EMPIRE,
    D_SCENARIO_CTX,
    D_Z,
    EXPECTED_CVNN_V3_FLOATS,
    HEADER_STRUCT_V3,
    HOOK_NAMES,
    HOOK_NAMES_W13,
    HOOK_PEACE_TREATY,
    HOOK_WAR_DEC_PEACE,
    MAX_CANDS,
    MAX_HOOKS,
    NUM_BLOCKS,
    NUM_CIVS,
    NUM_HOOKS,
    NUM_HOOKS_W13,
    RMS_EPS,
    CivNeuralPolicyNetV3,
    DenseAuxHeadV3,
    PlanMemoryGroup,
    RMSNorm,
    SimBaValueHeadV3,
    build_hook_dispatch,
    build_plan_memory_group,
    expected_cvnn_v3_bytes,
    expected_cvnn_v3_num_floats,
    load_cvnn_v3,
    pack_minibatch_plan_group,
    precompute_traj_turn_slots,
    serialize_cvnn_v3_bytes,
    warm_start_split_peace_from_h4_,
)

# ---------------------------------------------------------------------------
# Binary Contract v4 Constants (CVN4 & ENT1)
# ---------------------------------------------------------------------------
CVNN_V4_MAGIC = 0x344E5643    # "CVN4" (little-endian)
CVNN_V4_VERSION = 4
ENT_BINARY_VERSION = 1
ENT1_MAGIC = 0x31544E45       # "ENT1" (little-endian)

K_CITY_MAX = 12
D_CITY = 16
K_OPP_MAX = 5
D_OPP = 16
K_UNIT_MAX = 16
D_UNIT = 12
L_ENT_MAX = K_CITY_MAX + K_OPP_MAX + K_UNIT_MAX  # 33

D_E = 64
H_E = 4
N_ENT_LAYERS = 1
PMA_SEEDS = 4
D_FF_E = 2 * D_E              # 128 for d_e=64, 256 for d_e=128

ENT_FLAG_SPATIAL_BIAS = 1 << 0   # bit 0: relative spatial distance bias w_dist[n_ent_heads]
ENT_FLAG_GTRXL_GATE = 1 << 1     # bit 1: GTrXL-style sigmoid residual gates gate_attn/gate_ffn[d_e]
DEFAULT_ENT_FLAGS = 0

# 96-byte little-endian header: exact 64B CVN3 header (16 x u32) + 8 x u32 extension:
# [ent_version(1), d_e, n_ent_heads, n_ent_layers, n_pma_seeds, d_ffn, ent_flags, reserved(0)]
HEADER_STRUCT_V4 = struct.Struct("<24I")
assert HEADER_STRUCT_V4.size == 96

MajorPolicyNetV3 = CivNeuralPolicyNetV3


# ---------------------------------------------------------------------------
# Deduplicated Encoded Entity Cache Structure
# ---------------------------------------------------------------------------
@dataclass
class EncodedEntityBatch:
    """Pre-encoded deduplicated world-entity snapshot representations for a batch/minibatch."""

    e_ctx: torch.Tensor      # [U, d_e]
    k_ce: torch.Tensor       # [U, L, d_e]
    v_ce: torch.Tensor       # [U, L, d_e]
    ent_mask: torch.Tensor   # [U, L] bool (True for valid entity tokens)
    has_any: torch.Tensor    # [U] bool (True iff snapshot has >= 1 valid entity)

    def detach(self) -> "EncodedEntityBatch":
        return EncodedEntityBatch(
            e_ctx=self.e_ctx.detach(),
            k_ce=self.k_ce.detach(),
            v_ce=self.v_ce.detach(),
            ent_mask=self.ent_mask,
            has_any=self.has_any,
        )


def _gather_e_ctx(
    e_ctx_u: torch.Tensor,
    ent_snap_idx: Optional[torch.Tensor],
    batch_size: int,
) -> torch.Tensor:
    """Gather per-decision `e_ctx [B, d_e]` from deduplicated `[U, d_e]` safely handling `-1`."""
    if ent_snap_idx is None:
        return e_ctx_u
    if e_ctx_u.shape[0] == 0:
        return torch.zeros((batch_size, e_ctx_u.shape[-1]), device=e_ctx_u.device, dtype=e_ctx_u.dtype)
    idx_l = ent_snap_idx.long()
    valid = idx_l >= 0
    idx_safe = idx_l.clamp(min=0)
    gathered = e_ctx_u[idx_safe]
    return gathered * valid.unsqueeze(-1).to(dtype=gathered.dtype)


# ---------------------------------------------------------------------------
# Single Pre-RMSNorm Entity Transformer Layer (+ Optional Spatial Bias & GTrXL Gate)
# ---------------------------------------------------------------------------
class EntityTransformerLayerV4(nn.Module):
    """Pre-RMSNorm Entity Transformer block with optional spatial bias & GTrXL sigmoid gates."""

    def __init__(
        self,
        d_e: int = D_E,
        n_ent_heads: int = H_E,
        d_ffn: int = D_FF_E,
        use_spatial_bias: bool = False,
        use_gtrxl_gate: bool = False,
    ) -> None:
        super().__init__()
        if d_e % n_ent_heads != 0:
            raise ValueError(f"d_e ({d_e}) must be divisible by n_ent_heads ({n_ent_heads})")
        self.d_e = int(d_e)
        self.n_ent_heads = int(n_ent_heads)
        self.d_head = self.d_e // self.n_ent_heads
        self.d_ffn = int(d_ffn)
        self.use_spatial_bias = bool(use_spatial_bias)
        self.use_gtrxl_gate = bool(use_gtrxl_gate)
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        self.ln1 = RMSNorm(self.d_e, eps=RMS_EPS)
        self.qkv_proj = nn.Linear(self.d_e, 3 * self.d_e, bias=False)   # W_qkv [3*d_e, d_e]
        self.o_proj = nn.Linear(self.d_e, self.d_e, bias=False)         # W_o   [d_e, d_e]
        self.ln2 = RMSNorm(self.d_e, eps=RMS_EPS)
        self.ff1 = nn.Linear(self.d_e, self.d_ffn)                      # W_ff1 [d_ffn, d_e], b_ff1 [d_ffn]
        self.ff2 = nn.Linear(self.d_ffn, self.d_e)                      # W_ff2 [d_e, d_ffn], b_ff2 [d_e]

        if self.use_spatial_bias:
            self.w_dist: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros((self.n_ent_heads,), dtype=torch.float32)
            )
        else:
            self.register_parameter("w_dist", None)

        if self.use_gtrxl_gate:
            self.gate_attn: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.d_e,), -1.0, dtype=torch.float32)
            )
            self.gate_ffn: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.d_e,), -1.0, dtype=torch.float32)
            )
        else:
            self.register_parameter("gate_attn", None)
            self.register_parameter("gate_ffn", None)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.qkv_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.o_proj.weight, gain=0.5)
        nn.init.kaiming_uniform_(self.ff1.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.ff1.bias)
        nn.init.xavier_uniform_(self.ff2.weight, gain=0.5)
        nn.init.zeros_(self.ff2.bias)

    def forward(
        self,
        e: torch.Tensor,
        safe_mask: torch.Tensor,
        dist_mat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            e:         [U, L, d_e]
            safe_mask: [U, L] bool (True for valid keys; all-True fallback if L==0)
            dist_mat:  Optional [U, L, L] float32 Euclidean distance (0 for non-spatial pairs)
        """
        u_sz, l_tot, _ = e.shape
        dev = e.device
        dt = e.dtype

        h = self.ln1(e)
        qkv = self.qkv_proj(h).view(u_sz, l_tot, 3, self.n_ent_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # [U, H, L, d_head]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            q_f = q.float()
            k_f = k.float()
            v_f = v.float()
            if self.use_spatial_bias and self.w_dist is not None and dist_mat is not None:
                # Exact scores = Q K^T / sqrt(d_head) + w_dist[h] * dist_ij (masked with -inf)
                scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * self.scale
                scores = scores + self.w_dist.float().view(1, self.n_ent_heads, 1, 1) * dist_mat.float().unsqueeze(1)
                scores = scores.masked_fill(~safe_mask[:, None, None, :], float("-inf"))
                attn_w = F.softmax(scores, dim=-1)
                sa_ctx = torch.matmul(attn_w, v_f).to(dt)
            else:
                attn_mask = safe_mask[:, None, None, :]
                sa_ctx = F.scaled_dot_product_attention(
                    q_f, k_f, v_f, attn_mask=attn_mask, scale=self.scale
                ).to(dt)

        sa_ctx = sa_ctx.transpose(1, 2).contiguous().view(u_sz, l_tot, self.d_e)
        attn_out = self.o_proj(sa_ctx)
        if self.use_gtrxl_gate and self.gate_attn is not None:
            e_a = e + torch.sigmoid(self.gate_attn.to(dtype=dt)) * attn_out
        else:
            e_a = e + attn_out

        ffn_out = self.ff2(F.silu(self.ff1(self.ln2(e_a))))
        if self.use_gtrxl_gate and self.gate_ffn is not None:
            return e_a + torch.sigmoid(self.gate_ffn.to(dtype=dt)) * ffn_out
        return e_a + ffn_out


# ---------------------------------------------------------------------------
# Compact World-Entity Encoder (CivFormer Stack + 4-Seed Set-Transformer PMA)
# ---------------------------------------------------------------------------
class WorldEntityEncoderV4(nn.Module):
    """CivFormer World-Entity Encoder (`1L/2L/4L`, `d_e=64/128`, optional spatial bias & GTrXL)."""

    def __init__(
        self,
        k_city_max: int = K_CITY_MAX,
        d_city: int = D_CITY,
        k_opp_max: int = K_OPP_MAX,
        d_opp: int = D_OPP,
        k_unit_max: int = K_UNIT_MAX,
        d_unit: int = D_UNIT,
        d_e: int = D_E,
        n_ent_heads: int = H_E,
        n_ent_layers: int = N_ENT_LAYERS,
        n_pma_seeds: int = PMA_SEEDS,
        d_ffn: Optional[int] = None,
        ent_flags: int = DEFAULT_ENT_FLAGS,
    ) -> None:
        super().__init__()
        if d_e % n_ent_heads != 0:
            raise ValueError(f"d_e ({d_e}) must be divisible by n_ent_heads ({n_ent_heads})")
        if n_ent_layers < 0:
            raise ValueError(f"n_ent_layers must be >= 0, got {n_ent_layers}")
        self.k_city_max = int(k_city_max)
        self.d_city = int(d_city)
        self.k_opp_max = int(k_opp_max)
        self.d_opp = int(d_opp)
        self.k_unit_max = int(k_unit_max)
        self.d_unit = int(d_unit)
        self.l_max = self.k_city_max + self.k_opp_max + self.k_unit_max
        self.d_e = int(d_e)
        self.n_ent_heads = int(n_ent_heads)
        self.d_head = self.d_e // self.n_ent_heads
        self.n_ent_layers = int(n_ent_layers)
        self.n_pma_seeds = int(n_pma_seeds)
        self.d_ffn = int(d_ffn) if d_ffn is not None else (2 * self.d_e)
        self.ent_flags = int(ent_flags)
        self.use_spatial_bias = bool(self.ent_flags & ENT_FLAG_SPATIAL_BIAS)
        self.use_gtrxl_gate = bool(self.ent_flags & ENT_FLAG_GTRXL_GATE)
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        # 1. Per-type encoders + type_emb[3, d_e]
        self.city_proj = nn.Linear(self.d_city, self.d_e)
        self.city_rms = RMSNorm(self.d_e, eps=RMS_EPS)
        self.opp_proj = nn.Linear(self.d_opp, self.d_e)
        self.opp_rms = RMSNorm(self.d_e, eps=RMS_EPS)
        self.unit_proj = nn.Linear(self.d_unit, self.d_e)
        self.unit_rms = RMSNorm(self.d_e, eps=RMS_EPS)
        self.type_emb = nn.Parameter(torch.empty((3, self.d_e), dtype=torch.float32))

        # 2. Stacked Pre-RMSNorm Entity Transformer Layers
        self.layers = nn.ModuleList(
            [
                EntityTransformerLayerV4(
                    d_e=self.d_e,
                    n_ent_heads=self.n_ent_heads,
                    d_ffn=self.d_ffn,
                    use_spatial_bias=self.use_spatial_bias,
                    use_gtrxl_gate=self.use_gtrxl_gate,
                )
                for _ in range(self.n_ent_layers)
            ]
        )

        # 3. Set-Transformer PMA Pool
        self.pma_seeds = nn.Parameter(torch.empty((self.n_pma_seeds, self.d_e), dtype=torch.float32))
        self.pma_q_rms = RMSNorm(self.d_e, eps=RMS_EPS)                         # g_pma_q  [d_e]
        self.pma_kv_rms = RMSNorm(self.d_e, eps=RMS_EPS)                        # g_pma_kv [d_e]
        self.pma_q_proj = nn.Linear(self.d_e, self.d_e, bias=False)             # W_pma_q  [d_e, d_e]
        self.pma_kv_proj = nn.Linear(self.d_e, 2 * self.d_e, bias=False)        # W_pma_kv [2*d_e, d_e]
        self.pma_o_proj = nn.Linear(self.d_e, self.d_e, bias=False)             # W_pma_o  [d_e, d_e]
        self.pma_out_proj = nn.Linear(self.n_pma_seeds * self.d_e, self.d_e, bias=False)  # W_pma_proj
        self.ectx_rms = RMSNorm(self.d_e, eps=RMS_EPS)                          # g_ectx   [d_e]

        self._init_weights()

    def _init_weights(self) -> None:
        # Non-zero Kaiming/Xavier init -> unit-RMS e_ctx at step 0 so step-1 grads flow into zero-init plug-ins!
        for lin in (self.city_proj, self.opp_proj, self.unit_proj):
            nn.init.kaiming_uniform_(lin.weight, a=0.0, nonlinearity="relu")
            nn.init.zeros_(lin.bias)
        nn.init.normal_(self.type_emb, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.pma_seeds, gain=0.5)
        for proj in (self.pma_q_proj, self.pma_kv_proj, self.pma_o_proj, self.pma_out_proj):
            nn.init.xavier_uniform_(proj.weight, gain=0.5)

    def _compute_spatial_dist_matrix(
        self,
        ent_city: torch.Tensor,
        ent_unit: torch.Tensor,
        c_mask: torch.Tensor,
        o_mask: torch.Tensor,
        u_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `[U, L, L]` Euclidean distance matrix for spatial pairs (City[14,15] & Unit[10,11])."""
        u_sz = int(ent_city.shape[0])
        k_o = int(o_mask.shape[1])
        dev = ent_city.device
        zeros_o = torch.zeros((u_sz, k_o), device=dev, dtype=torch.float32)

        dx = torch.cat([ent_city[:, :, 14].float(), zeros_o, ent_unit[:, :, 10].float()], dim=1)  # [U, L]
        dy = torch.cat([ent_city[:, :, 15].float(), zeros_o, ent_unit[:, :, 11].float()], dim=1)  # [U, L]
        is_spatial = torch.cat(
            [c_mask, torch.zeros_like(o_mask, dtype=torch.bool), u_mask], dim=1
        )  # [U, L]

        diff_x = dx.unsqueeze(2) - dx.unsqueeze(1)
        diff_y = dy.unsqueeze(2) - dy.unsqueeze(1)
        sq = diff_x * diff_x + diff_y * diff_y
        # Exact 0.0 when sq == 0 (matches C++ std::sqrt(0.0f) == 0.0f) with NaN-free backward!
        dist = torch.where(sq > 0.0, torch.sqrt(sq.clamp(min=1e-12)), torch.zeros_like(sq))
        both_spatial = is_spatial.unsqueeze(2) & is_spatial.unsqueeze(1)
        return torch.where(both_spatial, dist, torch.zeros_like(dist))

    def forward(
        self,
        ent_city: torch.Tensor,
        ent_opp: torch.Tensor,
        ent_unit: torch.Tensor,
        ent_counts: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `U` deduplicated world-entity snapshots.

        Returns:
            e_ctx:    [U, d_e]     pooled world context (exact 0.0 when L == 0)
            e_kv_in:  [U, L, d_e]  RMSNormed final entity tokens (`RMSNorm(E, g_pma_kv)`)
            ent_mask: [U, L] bool  True for valid entity tokens
            has_any:  [U] bool     True iff snapshot has >= 1 valid entity
        """
        u_sz = int(ent_city.shape[0])
        k_c = int(ent_city.shape[1])
        k_o = int(ent_opp.shape[1])
        k_u = int(ent_unit.shape[1])
        l_tot = k_c + k_o + k_u
        dev = ent_city.device
        dt = ent_city.dtype

        if u_sz == 0:
            return (
                torch.empty((0, self.d_e), device=dev, dtype=dt),
                torch.empty((0, l_tot, self.d_e), device=dev, dtype=dt),
                torch.empty((0, l_tot), device=dev, dtype=torch.bool),
                torch.empty((0,), device=dev, dtype=torch.bool),
            )

        counts_l = ent_counts.to(device=dev, dtype=torch.long)
        c_mask = torch.arange(k_c, device=dev).unsqueeze(0) < counts_l[:, 0:1]
        o_mask = torch.arange(k_o, device=dev).unsqueeze(0) < counts_l[:, 1:2]
        u_mask = torch.arange(k_u, device=dev).unsqueeze(0) < counts_l[:, 2:3]
        ent_mask = torch.cat([c_mask, o_mask, u_mask], dim=1)  # [U, L]
        has_any = ent_mask.any(dim=-1)                          # [U]
        safe_mask = ent_mask | (~has_any.unsqueeze(-1))         # avoids softmax(-inf)=NaN

        # 1. Per-type encoders + learned type_emb[3, d_e]
        te = self.type_emb.to(dtype=dt)
        h_city = F.silu(self.city_rms(self.city_proj(ent_city))) + te[0].view(1, 1, self.d_e)
        h_opp = F.silu(self.opp_rms(self.opp_proj(ent_opp))) + te[1].view(1, 1, self.d_e)
        h_unit = F.silu(self.unit_rms(self.unit_proj(ent_unit))) + te[2].view(1, 1, self.d_e)
        e = torch.cat([h_city, h_opp, h_unit], dim=1)  # [U, L, d_e]

        # Optional spatial distance matrix computed once and shared across all layers
        dist_mat: Optional[torch.Tensor] = (
            self._compute_spatial_dist_matrix(ent_city, ent_unit, c_mask, o_mask, u_mask)
            if self.use_spatial_bias
            else None
        )

        # 2. Stacked Entity Transformer Layers
        for layer in self.layers:
            e = layer(e, safe_mask, dist_mat=dist_mat)

        # 3. Set-Transformer PMA Pool
        e_kv_in = self.pma_kv_rms(e)  # [U, L, d_e]
        q_seed_n = self.pma_q_rms(self.pma_seeds.to(dtype=dt))  # [S, d_e]
        q_p = (
            self.pma_q_proj(q_seed_n)
            .unsqueeze(0)
            .expand(u_sz, -1, -1)
            .view(u_sz, self.n_pma_seeds, self.n_ent_heads, self.d_head)
            .transpose(1, 2)
        )  # [U, H, S, d_head]
        kv_p = self.pma_kv_proj(e_kv_in).view(u_sz, l_tot, 2, self.n_ent_heads, self.d_head)
        k_p = kv_p[:, :, 0].transpose(1, 2)  # [U, H, L, d_head]
        v_p = kv_p[:, :, 1].transpose(1, 2)  # [U, H, L, d_head]

        attn_mask = safe_mask[:, None, None, :]
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pma_ctx = F.scaled_dot_product_attention(
                q_p.float(), k_p.float(), v_p.float(), attn_mask=attn_mask, scale=self.scale
            ).to(dt)
        pma_ctx = pma_ctx.transpose(1, 2).contiguous().view(u_sz, self.n_pma_seeds, self.d_e)
        pma_o = (
            self.pma_seeds.to(dtype=dt).unsqueeze(0) + self.pma_o_proj(pma_ctx)
        ).reshape(u_sz, self.n_pma_seeds * self.d_e)
        e_ctx = self.ectx_rms(self.pma_out_proj(pma_o))
        e_ctx = e_ctx * has_any.unsqueeze(-1).to(dtype=e_ctx.dtype)
        return e_ctx, e_kv_in, ent_mask, has_any


# ---------------------------------------------------------------------------
# Candidate-to-Entity Cross-Attention (ReZero gamma_ce = 0.0)
# ---------------------------------------------------------------------------
class CandEntityCrossAttention(nn.Module):
    """Candidate-to-Entity Multi-Head Cross-Attention with ReZero `gamma_ce = 0.0`.

    Exact CVN4 tensors: `W_ceq[d_e, 224], W_cekv[2*d_e, d_e], W_ceo[224, d_e], gamma_ce[1]`.
    `W_cekv` is applied ONCE per unique snapshot `e_kv_in [U, L, d_e]`.
    `W_ceo` is strictly non-zero initialized so step-1 `dL/dgamma_ce != 0`.
    """

    def __init__(
        self,
        d_h: int = D_H,
        d_e: int = D_E,
        n_ent_heads: int = H_E,
        init_gamma_ce: float = 0.0,
    ) -> None:
        super().__init__()
        if d_e % n_ent_heads != 0:
            raise ValueError(f"d_e ({d_e}) must be divisible by n_ent_heads ({n_ent_heads})")
        self.d_h = int(d_h)
        self.d_e = int(d_e)
        self.n_ent_heads = int(n_ent_heads)
        self.d_head = self.d_e // self.n_ent_heads
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        self.q_proj = nn.Linear(self.d_h, self.d_e, bias=False)      # W_ceq  [d_e, 224]
        self.kv_proj = nn.Linear(self.d_e, 2 * self.d_e, bias=False) # W_cekv [2*d_e, d_e]
        self.o_proj = nn.Linear(self.d_e, self.d_h, bias=False)      # W_ceo  [224, d_e]
        self.gamma_ce = nn.Parameter(torch.full((1,), float(init_gamma_ce), dtype=torch.float32))

        for proj in (self.q_proj, self.kv_proj, self.o_proj):
            nn.init.xavier_uniform_(proj.weight, gain=0.5)

    def project_kv(self, e_kv_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project contextualized entity tokens `e_kv_in [U, L, d_e]` into `(K_ce, V_ce)` ONCE/snapshot."""
        kv = self.kv_proj(e_kv_in)
        k_ce, v_ce = kv.split(self.d_e, dim=-1)
        return k_ce, v_ce

    def bump_gamma_ce(self, min_abs: float = 0.05) -> float:
        """Nudge ReZero `gamma_ce` out of the near-zero saddle point while preserving sign."""
        thr = abs(float(min_abs))
        if thr <= 0.0:
            return float(self.gamma_ce[0].item())
        with torch.no_grad():
            cur = float(self.gamma_ce[0].item())
            if abs(cur) < thr:
                new_val = -thr if cur < 0.0 else thr
                self.gamma_ce.fill_(new_val)
                return new_val
            return cur

    def forward(
        self,
        h_c: torch.Tensor,
        k_ce_u: torch.Tensor,
        v_ce_u: torch.Tensor,
        ent_mask_u: torch.Tensor,
        has_any_u: torch.Tensor,
        ent_snap_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply Candidate-to-Entity Cross-Attention to `h_c [B, K, D_H]`."""
        bsz, num_k, _ = h_c.shape
        if bsz == 0 or k_ce_u.shape[0] == 0:
            return h_c + self.gamma_ce[0].to(dtype=h_c.dtype) * torch.zeros_like(h_c)

        l_tot = int(k_ce_u.shape[1])
        dt = h_c.dtype

        if ent_snap_idx is not None:
            idx_l = ent_snap_idx.long()
            valid_step = idx_l >= 0
            idx_safe = idx_l.clamp(min=0)
            k_b = k_ce_u[idx_safe]
            v_b = v_ce_u[idx_safe]
            mask_b = ent_mask_u[idx_safe]
            has_b = has_any_u[idx_safe] & valid_step
        else:
            k_b = k_ce_u
            v_b = v_ce_u
            mask_b = ent_mask_u
            has_b = has_any_u

        q = self.q_proj(h_c).view(bsz, num_k, self.n_ent_heads, self.d_head).transpose(1, 2)
        k = k_b.to(dtype=dt).view(bsz, l_tot, self.n_ent_heads, self.d_head).transpose(1, 2)
        v = v_b.to(dtype=dt).view(bsz, l_tot, self.n_ent_heads, self.d_head).transpose(1, 2)

        safe_mask = mask_b | (~has_b.unsqueeze(-1))
        attn_mask = safe_mask[:, None, None, :]
        with torch.amp.autocast(device_type=h_c.device.type, enabled=False):
            ctx = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=attn_mask, scale=self.scale
            ).to(dt)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, num_k, self.d_e)
        out = self.o_proj(ctx)
        out = out * has_b[:, None, None].to(dtype=out.dtype)
        return h_c + self.gamma_ce[0].to(dtype=out.dtype) * out


# ---------------------------------------------------------------------------
# Straight-Through Gradient Scaling for Value/Aux -> EntityEncoder Wakeup
# ---------------------------------------------------------------------------
class _GradScaleFn(torch.autograd.Function):
    """Identity in forward; multiplies backward gradients by `scale`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return grad_output * ctx.scale, None


def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Straight-through gradient scaler (`<= 0.0` detaches, `1.0` is identity)."""
    s = float(scale)
    if s <= 0.0:
        return x.detach()
    if s == 1.0:
        return x
    return _GradScaleFn.apply(x, s)


class GradScale(nn.Module):
    """Module wrapper around straight-through `grad_scale(x, scale)`."""

    def __init__(self, scale: float = 0.25) -> None:
        super().__init__()
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return grad_scale(x, self.scale)


# ---------------------------------------------------------------------------
# Training-Only Decoupled SimBa HL-Gauss Value Head v4 (+ Zero-Init Entity Proj)
# ---------------------------------------------------------------------------
class SimBaValueHeadV4(SimBaValueHeadV3):
    """Decoupled SimBaValueHeadV3 + training-only zero-init `entity_val_proj [256, d_e]`.

    Passes `e_ctx` through `grad_scale(e_ctx, ent_val_grad_scale)` (default `0.0` detaches;
    Wave 4 sets `0.25` so dense low-variance critic gradients wake up `WorldEntityEncoderV4`).
    """

    def __init__(self, *args, d_e: int = D_E, ent_val_grad_scale: float = 0.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.d_e = int(d_e)
        self.ent_val_grad_scale = max(0.0, float(ent_val_grad_scale))
        self.entity_val_proj = nn.Linear(self.d_e, self.d_v, bias=False)
        nn.init.zeros_(self.entity_val_proj.weight)

    def encode_trunk(
        self,
        s: torch.Tensor,
        m: torch.Tensor,
        z: torch.Tensor,
        e_civ_detached: torch.Tensor,
        hook_id: torch.Tensor,
        scenario_ctx: Optional[torch.Tensor] = None,
        e_ctx_detached: Optional[torch.Tensor] = None,
        ent_val_grad_scale: Optional[float] = None,
    ) -> torch.Tensor:
        hook_oh = F.one_hot(hook_id.long(), num_classes=self.num_hooks).to(dtype=s.dtype)
        x = self.in_proj(torch.cat([s, m.detach(), z, e_civ_detached.detach(), hook_oh], dim=-1))
        if scenario_ctx is not None:
            x = x + self.scenario_proj(scenario_ctx.to(device=x.device, dtype=x.dtype))
        if e_ctx_detached is not None:
            scale = self.ent_val_grad_scale if ent_val_grad_scale is None else max(0.0, float(ent_val_grad_scale))
            e_in = grad_scale(e_ctx_detached, scale).to(device=x.device, dtype=x.dtype)
            x = x + self.entity_val_proj(e_in)
        for blk in self.blocks:
            x = blk(x)
        return self.final_rms(x)

    def forward_with_logits(
        self,
        s: torch.Tensor,
        m: torch.Tensor,
        z: torch.Tensor,
        e_civ_detached: torch.Tensor,
        hook_id: torch.Tensor,
        scenario_ctx: Optional[torch.Tensor] = None,
        return_rank_logits: bool = False,
        compute_expectation: bool = True,
        e_ctx_detached: Optional[torch.Tensor] = None,
        ent_val_grad_scale: Optional[float] = None,
    ):
        x = self.encode_trunk(
            s,
            m,
            z,
            e_civ_detached,
            hook_id,
            scenario_ctx=scenario_ctx,
            e_ctx_detached=e_ctx_detached,
            ent_val_grad_scale=ent_val_grad_scale,
        )
        win_out = self.v_win(x)
        shape_out = self.v_shape(x)
        if self.use_hl_gauss:
            if compute_expectation:
                v_win = (F.softmax(win_out.float(), dim=-1) * self.win_supports).sum(dim=-1)
                v_shape = (F.softmax(shape_out.float(), dim=-1) * self.shape_supports).sum(dim=-1)
            else:
                v_win = None
                v_shape = None
        else:
            v_win = win_out.squeeze(-1)
            v_shape = shape_out.squeeze(-1)
        if return_rank_logits:
            rank_out = self.aux_rank_head(x) if self.aux_rank_head is not None else None
            return v_win, v_shape, win_out, shape_out, rank_out
        return v_win, v_shape, win_out, shape_out

    def forward(
        self,
        s: torch.Tensor,
        m: torch.Tensor,
        z: torch.Tensor,
        e_civ_detached: torch.Tensor,
        hook_id: torch.Tensor,
        scenario_ctx: Optional[torch.Tensor] = None,
        e_ctx_detached: Optional[torch.Tensor] = None,
        ent_val_grad_scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v_win, v_shape, _, _ = self.forward_with_logits(
            s,
            m,
            z,
            e_civ_detached,
            hook_id,
            scenario_ctx=scenario_ctx,
            e_ctx_detached=e_ctx_detached,
            ent_val_grad_scale=ent_val_grad_scale,
        )
        return v_win, v_shape


# ---------------------------------------------------------------------------
# Training-Only Dense Multi-Horizon Aux Head v4 (+ Zero-Init Entity Proj)
# ---------------------------------------------------------------------------
class DenseAuxHeadV4(DenseAuxHeadV3):
    """Training-only DenseAuxHeadV3 + zero-init `entity_aux_proj [hidden, d_e]`.

    Receives `e_ctx` through `grad_scale(e_ctx, ent_val_grad_scale)` so dense multi-horizon
    auxiliary targets accelerate `WorldEntityEncoderV4` wakeup at zero inference cost.
    """

    def __init__(
        self,
        *args,
        d_e: int = D_E,
        ent_val_grad_scale: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.d_e = int(d_e)
        self.ent_val_grad_scale = max(0.0, float(ent_val_grad_scale))
        hidden = int(self.fc.out_features)
        self.entity_aux_proj = nn.Linear(self.d_e, hidden, bias=False)
        nn.init.zeros_(self.entity_aux_proj.weight)

    def forward(
        self,
        h_s: torch.Tensor,
        m: torch.Tensor,
        e_ctx: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        pre = self.fc(self.in_rms(torch.cat([h_s, m], dim=-1)))
        if e_ctx is not None:
            e_in = grad_scale(e_ctx, self.ent_val_grad_scale).to(device=pre.device, dtype=pre.dtype)
            pre = pre + self.entity_aux_proj(e_in)
        x = F.silu(pre)
        return {
            "next_state_delta": self.next_state_head(x),
            "horizon_returns": self.horizon_head(x),
            "z_recon": self.z_recon_head(x),
        }


# ---------------------------------------------------------------------------
# Full v4 Neural Policy Network (v3-SimBa + CivFormer World-Entity Encoder)
# ---------------------------------------------------------------------------
class CivNeuralPolicyNetV4(CivNeuralPolicyNetV3):
    """Civ V v4 CivFormer neural policy network: exact v3-SimBa superset + World-Entity Encoder."""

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
        d_ff: int = D_FF,
        num_blocks: int = NUM_BLOCKS,
        d_p: int = D_P,
        attn_heads: int = ATTN_HEADS,
        attn_dim: int = ATTN_DIM,
        init_beta: float = 1.0,
        init_gate_bias: float = -2.2,
        init_gamma_attn: float = 0.05,
        d_v: int = 256,
        use_hl_gauss: bool = True,
        hl_num_bins: int = 51,
        hl_win_range: Tuple[float, float] = (-1.5, 1.5),
        hl_shape_range: Tuple[float, float] = (-1.5, 1.5),
        hl_sigma_ratio: float = 0.75,
        aux_horizons: int = 3,
        aux_horizon_dim: int = 1,
        value_rank_classes: int = 6,
        k_city_max: int = K_CITY_MAX,
        d_city: int = D_CITY,
        k_opp_max: int = K_OPP_MAX,
        d_opp: int = D_OPP,
        k_unit_max: int = K_UNIT_MAX,
        d_unit: int = D_UNIT,
        d_e: int = D_E,
        n_ent_heads: int = H_E,
        n_ent_layers: int = N_ENT_LAYERS,
        n_pma_seeds: int = PMA_SEEDS,
        d_ffn: Optional[int] = None,
        ent_flags: int = DEFAULT_ENT_FLAGS,
        ent_spatial_bias: Optional[bool] = None,
        ent_gtrxl_gate: Optional[bool] = None,
        ent_val_grad_scale: float = 0.0,
    ) -> None:
        super().__init__(
            num_hooks=num_hooks,
            num_civs=num_civs,
            d_civ=d_civ,
            d_z=d_z,
            d_m=d_m,
            d_s=d_s,
            d_c=d_c,
            d_h=d_h,
            d_ff=d_ff,
            num_blocks=num_blocks,
            d_p=d_p,
            attn_heads=attn_heads,
            attn_dim=attn_dim,
            init_beta=init_beta,
            init_gate_bias=init_gate_bias,
            init_gamma_attn=init_gamma_attn,
            d_v=d_v,
            use_hl_gauss=use_hl_gauss,
            hl_num_bins=hl_num_bins,
            hl_win_range=hl_win_range,
            hl_shape_range=hl_shape_range,
            hl_sigma_ratio=hl_sigma_ratio,
            aux_horizons=aux_horizons,
            aux_horizon_dim=aux_horizon_dim,
            value_rank_classes=value_rank_classes,
        )
        eff_flags = int(ent_flags)
        if ent_spatial_bias is not None:
            eff_flags = (eff_flags | ENT_FLAG_SPATIAL_BIAS) if ent_spatial_bias else (eff_flags & ~ENT_FLAG_SPATIAL_BIAS)
        if ent_gtrxl_gate is not None:
            eff_flags = (eff_flags | ENT_FLAG_GTRXL_GATE) if ent_gtrxl_gate else (eff_flags & ~ENT_FLAG_GTRXL_GATE)

        self.ent_version = ENT_BINARY_VERSION
        self.k_city_max = int(k_city_max)
        self.d_city = int(d_city)
        self.k_opp_max = int(k_opp_max)
        self.d_opp = int(d_opp)
        self.k_unit_max = int(k_unit_max)
        self.d_unit = int(d_unit)
        self.d_e = int(d_e)
        self.n_ent_heads = int(n_ent_heads)
        self.n_ent_layers = int(n_ent_layers)
        self.n_pma_seeds = int(n_pma_seeds)
        self.d_ffn = int(d_ffn) if d_ffn is not None else (2 * self.d_e)
        self.ent_flags = eff_flags
        self.ent_val_grad_scale = max(0.0, float(ent_val_grad_scale))

        # Replace value_head with SimBaValueHeadV4 (exact v3 superset + zero-init entity_val_proj)
        self.value_head = SimBaValueHeadV4(
            d_s=self.d_s,
            d_m=self.d_m,
            d_z=self.d_z,
            d_civ=self.d_civ,
            num_hooks=self.num_hooks,
            d_v=d_v,
            num_blocks=2,
            ff_mult=2.0,
            use_hl_gauss=self.use_hl_gauss,
            hl_num_bins=hl_num_bins,
            hl_win_range=hl_win_range,
            hl_shape_range=hl_shape_range,
            hl_sigma_ratio=hl_sigma_ratio,
            num_rank_classes=value_rank_classes,
            d_e=self.d_e,
            ent_val_grad_scale=self.ent_val_grad_scale,
        )

        # Replace aux_head with DenseAuxHeadV4 (exact v3 superset + zero-init entity_aux_proj)
        self.aux_head = DenseAuxHeadV4(
            d_h=self.d_h,
            d_m=self.d_m,
            d_s_empire=D_S_EMPIRE,
            d_z=self.d_z,
            num_horizons=aux_horizons,
            horizon_dim=aux_horizon_dim,
            d_e=self.d_e,
            ent_val_grad_scale=self.ent_val_grad_scale,
        )

        # 1. CivFormer World-Entity Encoder (non-zero init -> unit-RMS e_ctx at step 0)
        self.entity_encoder = WorldEntityEncoderV4(
            k_city_max=self.k_city_max,
            d_city=self.d_city,
            k_opp_max=self.k_opp_max,
            d_opp=self.d_opp,
            k_unit_max=self.k_unit_max,
            d_unit=self.d_unit,
            d_e=self.d_e,
            n_ent_heads=self.n_ent_heads,
            n_ent_layers=self.n_ent_layers,
            n_pma_seeds=self.n_pma_seeds,
            d_ffn=self.d_ffn,
            ent_flags=self.ent_flags,
        )

        # 2. Zero-init plug-in into SimBa trunk input: W_ent_trunk [D_H, d_e] = 0
        self.ent_trunk_proj = nn.Linear(self.d_e, self.d_h, bias=False)
        nn.init.zeros_(self.ent_trunk_proj.weight)

        # 3. Zero-init plug-ins into PlanMemoryGRU: W_me_g, W_me_c [D_M, d_e] = 0
        self.ent_gru_gate = nn.Linear(self.d_e, self.d_m, bias=False)
        self.ent_gru_cand = nn.Linear(self.d_e, self.d_m, bias=False)
        nn.init.zeros_(self.ent_gru_gate.weight)
        nn.init.zeros_(self.ent_gru_cand.weight)

        # 4. ReZero Candidate-to-Entity Cross-Attention (gamma_ce = 0.0, non-zero Q/KV/O)
        self.cand_ent_attn = CandEntityCrossAttention(
            d_h=self.d_h,
            d_e=self.d_e,
            n_ent_heads=self.n_ent_heads,
            init_gamma_ce=0.0,
        )

        # Non-persistent zero buffer for fused v4 cuDNN GRU (d_u_v4 = 62 + d_e)
        d_u_v4 = (self.plan_gru.d_in - self.d_m) + self.d_e
        self.register_buffer(
            "_gru_v4_w_ir",
            torch.zeros((self.d_m, d_u_v4), dtype=torch.float32),
            persistent=False,
        )

    def zero_entity_plugins_(self) -> None:
        """Reset all zero-init warm-start plug-in tensors to exact 0.0."""
        with torch.no_grad():
            self.ent_trunk_proj.weight.zero_()
            self.ent_gru_gate.weight.zero_()
            self.ent_gru_cand.weight.zero_()
            self.cand_ent_attn.gamma_ce.zero_()
            self.value_head.entity_val_proj.weight.zero_()
            if hasattr(self.aux_head, "entity_aux_proj"):
                self.aux_head.entity_aux_proj.weight.zero_()

    def bump_gamma_ce(self, min_abs: float = 0.05) -> float:
        """Nudge ReZero `gamma_ce` out of the near-zero saddle point while preserving sign."""
        return self.cand_ent_attn.bump_gamma_ce(min_abs=min_abs)

    def load_from_cvn3(self, path: Union[str, os.PathLike]) -> "CivNeuralPolicyNetV4":
        """Warm-start from a `CVN3` (`M12`/`M13`) `.cvnn` binary with exact 0.0 diff at step 0."""
        load_cvnn_v3(self, path)
        self.zero_entity_plugins_()
        return self

    def encode_entities(
        self,
        ent_city: torch.Tensor,
        ent_opp: torch.Tensor,
        ent_unit: torch.Tensor,
        ent_counts: torch.Tensor,
    ) -> EncodedEntityBatch:
        """Encode deduplicated unique snapshots ONCE into `(e_ctx, k_ce, v_ce, ent_mask, has_any)`."""
        e_ctx, e_kv_in, ent_mask, has_any = self.entity_encoder(
            ent_city, ent_opp, ent_unit, ent_counts
        )
        k_ce, v_ce = self.cand_ent_attn.project_kv(e_kv_in)
        return EncodedEntityBatch(
            e_ctx=e_ctx,
            k_ce=k_ce,
            v_ce=v_ce,
            ent_mask=ent_mask,
            has_any=has_any,
        )

    def encode_entity_context(
        self,
        ent_city: torch.Tensor,
        ent_opp: torch.Tensor,
        ent_unit: torch.Tensor,
        ent_counts: torch.Tensor,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """Compute only pooled `e_ctx [U, d_e]` (low-VRAM helper for full-batch GRU unroll / critic)."""
        u_sz = int(ent_city.shape[0])
        if u_sz == 0:
            return torch.empty((0, self.d_e), device=ent_city.device, dtype=ent_city.dtype)
        if u_sz <= chunk_size:
            e_ctx, _, _, _ = self.entity_encoder(ent_city, ent_opp, ent_unit, ent_counts)
            return e_ctx
        parts: List[torch.Tensor] = []
        for st in range(0, u_sz, chunk_size):
            en = min(st + chunk_size, u_sz)
            ec, _, _, _ = self.entity_encoder(
                ent_city[st:en], ent_opp[st:en], ent_unit[st:en], ent_counts[st:en]
            )
            parts.append(ec)
        return torch.cat(parts, dim=0)

    def update_memory(
        self,
        s: torch.Tensor,
        m_prev: torch.Tensor,
        z: torch.Tensor,
        civ_id: torch.Tensor,
        e_ctx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run one turn update of the persistent 32-float Plan Memory GRU (+ optional `e_ctx`)."""
        e_civ = self.lookup_civ_emb(civ_id)
        x_m = torch.cat([s[..., :D_S_EMPIRE], z, e_civ, m_prev], dim=-1)
        g_pre = self.plan_gru.gate_proj(x_m)
        c_pre = self.plan_gru.cand_proj(x_m)
        if e_ctx is not None:
            ec = e_ctx.to(dtype=g_pre.dtype)
            g_pre = g_pre + self.ent_gru_gate(ec)
            c_pre = c_pre + self.ent_gru_cand(ec)
        g = torch.sigmoid(g_pre)
        cand = torch.tanh(c_pre)
        return (1.0 - g) * m_prev + g * cand

    def _unroll_gru_v4_fused(
        self,
        u_seq_v4: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        max_len: int,
    ) -> torch.Tensor:
        """Exact FP32 fused cuDNN GRU unroll incorporating `W_me_g` and `W_me_c`."""
        dev = u_seq_v4.device
        num_b, _, d_u_v4 = u_seq_v4.shape
        d_u_base = self.plan_gru.d_in - self.d_m
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            u_f = u_seq_v4.float()
            w_g = self.plan_gru.gate_proj.weight.float()
            b_g = self.plan_gru.gate_proj.bias.float()
            w_c = self.plan_gru.cand_proj.weight.float()
            b_c = self.plan_gru.cand_proj.bias.float()
            w_eg = self.ent_gru_gate.weight.float()
            w_ec = self.ent_gru_cand.weight.float()

            w_gu = torch.cat([w_g[:, :d_u_base], w_eg], dim=1)
            w_cu = torch.cat([w_c[:, :d_u_base], w_ec], dim=1)
            w_ih = torch.cat([self._gru_v4_w_ir.float(), -w_gu, w_cu], dim=0).contiguous()
            w_hh = torch.cat(
                [self.plan_gru._gru_w_hr.float(), -w_g[:, d_u_base:], w_c[:, d_u_base:]], dim=0
            ).contiguous()
            b_ih = torch.cat([self.plan_gru._gru_b_ir.float(), -b_g, b_c], dim=0).contiguous()
            b_hh = self.plan_gru._gru_b_hh.float().clone().contiguous()
            flat_weights = [w_ih, w_hh, b_ih, b_hh]
            if (
                dev.type == "cuda"
                and torch.backends.cudnn.is_acceptable(w_ih)
                and torch._use_cudnn_rnn_flatten_weight()
                and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
            ):
                import torch.backends.cudnn.rnn as _cudnn_rnn

                with torch.cuda.device_of(w_ih), torch.no_grad():
                    torch._cudnn_rnn_flatten_weight(
                        flat_weights,
                        4,
                        d_u_v4,
                        _cudnn_rnn.get_cudnn_mode("GRU"),
                        self.d_m,
                        0,
                        1,
                        seq_lens_cpu is None,
                        False,
                    )
            hx = torch.zeros((1, num_b, self.d_m), device=dev, dtype=torch.float32)
            if seq_lens_cpu is not None:
                seq_lens_cpu = seq_lens_cpu.to(device="cpu", dtype=torch.int64)
                is_sorted = (
                    seq_lens_cpu.numel() <= 1
                    or bool((seq_lens_cpu[:-1] >= seq_lens_cpu[1:]).all())
                )
                packed = nn.utils.rnn.pack_padded_sequence(
                    u_f, seq_lens_cpu, batch_first=True, enforce_sorted=is_sorted
                )
                out_data, _ = torch._VF.gru(
                    packed.data,
                    packed.batch_sizes,
                    hx,
                    flat_weights,
                    True,
                    1,
                    0.0,
                    self.training,
                    False,
                )
                out_packed = nn.utils.rnn.PackedSequence(
                    out_data,
                    packed.batch_sizes,
                    packed.sorted_indices,
                    packed.unsorted_indices,
                )
                m_grid, _ = nn.utils.rnn.pad_packed_sequence(
                    out_packed, batch_first=True, total_length=max_len
                )
                return m_grid
            m_grid, _ = torch._VF.gru(
                u_f, hx, flat_weights, True, 1, 0.0, self.training, False, True
            )
            return m_grid

    def _unroll_gru_v4_loop(
        self,
        u_seq: torch.Tensor,
        e_ctx_seq: torch.Tensor,
        valid_mask: torch.Tensor,
        min_len: int,
    ) -> torch.Tensor:
        """Exact FP32 batched loop unroll incorporating `W_me_g`, `W_me_c` (0.0 diff vs v3 when 0)."""
        dev = u_seq.device
        num_b, max_len, d_u = u_seq.shape
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            u_f = u_seq.float()
            e_f = e_ctx_seq.float()
            w_g = self.plan_gru.gate_proj.weight.float()
            b_g = self.plan_gru.gate_proj.bias.float()
            w_c = self.plan_gru.cand_proj.weight.float()
            b_c = self.plan_gru.cand_proj.bias.float()
            w_u = torch.cat([w_g[:, :d_u], w_c[:, :d_u]], dim=0)
            w_m = torch.cat([w_g[:, d_u:], w_c[:, d_u:]], dim=0)
            b_both = torch.cat([b_g, b_c], dim=0)
            w_eu = torch.cat([self.ent_gru_gate.weight.float(), self.ent_gru_cand.weight.float()], dim=0)

            u_proj = F.linear(u_f, w_u, b_both) + F.linear(e_f, w_eu)

            m_curr = torch.zeros((num_b, self.d_m), device=dev, dtype=torch.float32)
            u_proj_steps = u_proj.transpose(0, 1).contiguous().unbind(0)
            valid_steps = (
                valid_mask.transpose(0, 1).unsqueeze(-1).contiguous().unbind(0)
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
            return torch.stack(m_steps, dim=1)

    def unroll_plan_memory(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        civ_id: torch.Tensor,
        turn: Optional[torch.Tensor] = None,
        traj_indices: Optional[Sequence[Union[torch.Tensor, np.ndarray]]] = None,
        plan_group: Optional[PlanMemoryGroup] = None,
        use_fused_gru: Optional[bool] = None,
        encoded_entities: Optional[EncodedEntityBatch] = None,
        e_ctx: Optional[torch.Tensor] = None,
        ent_snap_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Vectorized batched unroll of `plan_gru` (+ zero-init `W_me_g`, `W_me_c` on `e_ctx`)."""
        ec_src = e_ctx if e_ctx is not None else (encoded_entities.e_ctx if encoded_entities is not None else None)
        if ec_src is None:
            return super().unroll_plan_memory(
                s,
                z,
                civ_id,
                turn=turn,
                traj_indices=traj_indices,
                plan_group=plan_group,
                use_fused_gru=use_fused_gru,
            )

        n = int(s.shape[0])
        dev = s.device
        if n == 0:
            return torch.zeros((0, self.d_m), device=dev, dtype=torch.float32)

        grp = plan_group
        if grp is None:
            if not traj_indices or turn is None:
                return torch.zeros((n, self.d_m), device=dev, dtype=torch.float32)
            turn_cpu = turn.detach().to("cpu").numpy()
            grp = build_plan_memory_group(turn_cpu, traj_indices, num_steps=n, device=dev)
            if grp is None:
                return torch.zeros((n, self.d_m), device=dev, dtype=torch.float32)
        elif grp.step_idx.device != dev:
            grp = grp.to(dev)

        num_b = grp.num_traj
        max_len = grp.max_len
        min_len = grp.min_len
        flat_idx = grp.step_idx.reshape(-1)
        fused = (dev.type == "cuda") if use_fused_gru is None else bool(use_fused_gru)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_emp_seq = s[flat_idx, :D_S_EMPIRE].float().view(num_b, max_len, D_S_EMPIRE)
            z_seq = z[flat_idx].float().view(num_b, max_len, self.d_z)
            e_civ_seq = self.lookup_civ_emb(civ_id[flat_idx]).float().view(num_b, max_len, self.d_civ)
            u_seq = torch.cat([s_emp_seq, z_seq, e_civ_seq], dim=-1)  # [N_traj, T_max, 62]

            if ent_snap_idx is not None:
                flat_snap = ent_snap_idx[flat_idx]
                e_ctx_flat = _gather_e_ctx(ec_src, flat_snap, int(flat_idx.shape[0]))
            else:
                e_ctx_flat = ec_src[flat_idx]
            e_ctx_seq = e_ctx_flat.float().view(num_b, max_len, self.d_e)

            if fused:
                u_seq_v4 = torch.cat([u_seq, e_ctx_seq], dim=-1)
                if min_len < max_len:
                    seq_lens_cpu = getattr(grp, "seq_lens", None)
                    if seq_lens_cpu is None:
                        seq_lens_cpu = grp.valid_mask.sum(dim=1, dtype=torch.int64).cpu()
                    m_grid = self._unroll_gru_v4_fused(u_seq_v4, seq_lens_cpu=seq_lens_cpu, max_len=max_len)
                else:
                    m_grid = self._unroll_gru_v4_fused(u_seq_v4, seq_lens_cpu=None, max_len=max_len)
            else:
                m_grid = self._unroll_gru_v4_loop(u_seq, e_ctx_seq, grp.valid_mask, min_len)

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
        e_ctx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """SimBa Pre-RMSNorm residual trunk (+ zero-init `W_ent_trunk @ e_ctx`) + 10D FiLM."""
        x_s = torch.cat([s, m, z, e_civ], dim=-1)  # [B, 106]
        x = self.state_in(x_s)
        if e_ctx is not None:
            x = x + self.ent_trunk_proj(e_ctx.to(dtype=x.dtype))
        for blk in self.state_blocks:
            x = blk(x)
        h_norm = self.final_rms(x)

        film = self.film_proj(z)
        gamma = 1.0 + torch.tanh(film[..., : self.d_h])
        beta = film[..., self.d_h :]
        return gamma * h_norm + beta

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
        return_aux: bool = False,
        sparse_hooks: bool = False,
        scenario_ctx: Optional[torch.Tensor] = None,
        hook_dispatch: Optional[Tuple[torch.Tensor, torch.Tensor, Sequence[int]]] = None,
        compute_value: bool = True,
        compute_expectation: bool = True,
        encoded_entities: Optional[EncodedEntityBatch] = None,
        ent_city: Optional[torch.Tensor] = None,
        ent_opp: Optional[torch.Tensor] = None,
        ent_unit: Optional[torch.Tensor] = None,
        ent_counts: Optional[torch.Tensor] = None,
        ent_snap_idx: Optional[torch.Tensor] = None,
    ):
        """Compute candidate logits, decoupled HL-Gauss values, and optional aux predictions."""
        enc = encoded_entities
        if enc is None and ent_city is not None:
            if ent_opp is None or ent_unit is None or ent_counts is None:
                raise ValueError("ent_opp, ent_unit, and ent_counts must all be provided when ent_city is given")
            enc = self.encode_entities(ent_city, ent_opp, ent_unit, ent_counts)

        bsz, k_max = base_scores.shape
        e_civ = self.lookup_civ_emb(civ_id)
        e_ctx_step: Optional[torch.Tensor] = (
            _gather_e_ctx(enc.e_ctx, ent_snap_idx, bsz) if enc is not None else None
        )
        h_s = self.encode_state(s, m, z, e_civ, e_ctx=e_ctx_step)

        if sparse_hooks:
            if bsz == 0:
                delta = torch.empty((0, k_max), device=h_s.device, dtype=h_s.dtype)
            else:
                if hook_dispatch is not None:
                    order, inv_order, counts = hook_dispatch
                else:
                    counts = torch.bincount(hook_id, minlength=self.num_hooks).cpu().tolist()
                    order = torch.argsort(hook_id)
                    inv_order = torch.empty_like(order)
                    inv_order[order] = torch.arange(bsz, device=h_s.device, dtype=order.dtype)

                h_s_s = h_s[order]
                cands_s = cands[order]
                mask_s = cand_mask[order] if cand_mask is not None else None

                # 1. Per-hook cand_proj + hoisted RMSNorm + SiLU
                h_c_parts: List[torch.Tensor] = []
                off = 0
                for h_idx, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    head = self.hooks[h_idx]
                    h_c_parts.append(head.cand_proj(cands_s[off : off + cnt]))
                    off += cnt
                h_c_proj = h_c_parts[0] if len(h_c_parts) == 1 else torch.cat(h_c_parts, dim=0)
                rms_w_parts = [
                    self.hooks[h_idx].cand_rms.weight.float().unsqueeze(0).expand(cnt, -1)
                    for h_idx, cnt in enumerate(counts)
                    if cnt > 0
                ]
                rms_w_s = rms_w_parts[0] if len(rms_w_parts) == 1 else torch.cat(rms_w_parts, dim=0)
                with torch.amp.autocast(device_type=h_c_proj.device.type, enabled=False):
                    if hasattr(F, "rms_norm"):
                        h_c_unit = F.rms_norm(h_c_proj.float(), (self.d_h,), None, RMS_EPS)
                    else:
                        h_c_f = h_c_proj.float()
                        h_c_unit = h_c_f / torch.sqrt(h_c_f.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
                    h_c_pre = (h_c_unit * rms_w_s.unsqueeze(1)).to(h_c_proj.dtype)
                h_c_s = F.silu(h_c_pre)

                # 2. Hoisted State-Conditioned Cross-Candidate Self-Attention
                h_c_att_s = self.cand_attn(h_c_s, h_s_s, cand_mask=mask_s)

                # 2.5. Hoisted Candidate-to-Entity Cross-Attention (ReZero gamma_ce)
                if enc is not None:
                    snap_idx_s = ent_snap_idx[order] if ent_snap_idx is not None else order
                    h_c_att_s = self.cand_ent_attn(
                        h_c_att_s, enc.k_ce, enc.v_ce, enc.ent_mask, enc.has_any, ent_snap_idx=snap_idx_s
                    )

                # 3. Per-hook algebraically factored pairwise MLP
                delta_parts: List[torch.Tensor] = []
                off = 0
                for h_idx, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    head = self.hooks[h_idx]
                    h_s_sl = h_s_s[off : off + cnt]
                    h_c_sl = h_c_att_s[off : off + cnt]
                    w_p = head.pair_proj.weight
                    s_term = F.linear(h_s_sl, w_p[:, : self.d_h], head.pair_proj.bias).unsqueeze(1)
                    hc_in = torch.cat([h_c_sl, h_s_sl.unsqueeze(1) * h_c_sl], dim=-1)
                    h_p_sl = F.silu(s_term + F.linear(hc_in, w_p[:, self.d_h :]))
                    delta_parts.append(head.out_proj(h_p_sl).squeeze(-1))
                    off += cnt
                delta_s = delta_parts[0] if len(delta_parts) == 1 else torch.cat(delta_parts, dim=0)
                delta = delta_s[inv_order]
        else:
            # Dense evaluation across all 7 hooks
            head_deltas: List[torch.Tensor] = []
            for head in self.hooks:
                h_c = F.silu(head.cand_rms(head.cand_proj(cands)))
                h_c_att = self.cand_attn(h_c, h_s, cand_mask=cand_mask)
                if enc is not None:
                    h_c_att = self.cand_ent_attn(
                        h_c_att, enc.k_ce, enc.v_ce, enc.ent_mask, enc.has_any, ent_snap_idx=ent_snap_idx
                    )
                w_p = head.pair_proj.weight
                s_term = F.linear(h_s, w_p[:, : self.d_h], head.pair_proj.bias).unsqueeze(1)
                hc_in = torch.cat([h_c_att, h_s.unsqueeze(1) * h_c_att], dim=-1)
                h_p = F.silu(s_term + F.linear(hc_in, w_p[:, self.d_h :]))
                head_deltas.append(head.out_proj(h_p).squeeze(-1))
            all_deltas = torch.stack(head_deltas, dim=1)
            batch_idx = torch.arange(hook_id.shape[0], device=hook_id.device)
            delta = all_deltas[batch_idx, hook_id]

        beta_eff = self.beta.clamp(BETA_MIN, BETA_MAX)
        beta_h = beta_eff[hook_id].unsqueeze(-1)
        if cand_mask is not None:
            masked_base = base_scores.masked_fill(~cand_mask, -1e9)
            max_base = masked_base.max(dim=-1, keepdim=True).values
            base_centered = (base_scores - max_base).clamp(-3.5, 0.0)
            logits = base_centered + beta_h * delta
            logits = logits.masked_fill(~cand_mask, -1e9)
        else:
            max_base = base_scores.max(dim=-1, keepdim=True).values
            base_centered = (base_scores - max_base).clamp(-3.5, 0.0)
            logits = base_centered + beta_h * delta

        if not compute_value:
            if return_value_logits:
                if return_aux:
                    aux_out = self.aux_head(h_s, m, e_ctx=e_ctx_step)
                    aux_out["regime_logit"] = self.regime_head(h_s, m)
                    return logits, None, None, None, None, aux_out
                return logits, None, None, None, None
            if return_aux:
                aux_out = self.aux_head(h_s, m, e_ctx=e_ctx_step)
                aux_out["regime_logit"] = self.regime_head(h_s, m)
                return logits, None, None, aux_out
            return logits, None, None

        # Pass `e_ctx_step` into SimBaValueHeadV4 & DenseAuxHeadV4; each applies
        # `grad_scale(e_ctx, ent_val_grad_scale)` once (`<= 0.0` detaches cleanly).
        e_ctx_val = e_ctx_step if (e_ctx_step is not None and self.ent_val_grad_scale > 0.0) else (
            e_ctx_step.detach() if e_ctx_step is not None else None
        )
        if return_value_logits:
            v_win, v_shape, win_logits, shape_logits = self.value_head.forward_with_logits(
                s,
                m.detach(),
                z,
                e_civ.detach(),
                hook_id,
                scenario_ctx=scenario_ctx,
                compute_expectation=compute_expectation,
                e_ctx_detached=e_ctx_val,
            )
            if return_aux:
                aux_out = self.aux_head(h_s, m, e_ctx=e_ctx_step)
                aux_out["regime_logit"] = self.regime_head(h_s, m)
                return logits, v_win, v_shape, win_logits, shape_logits, aux_out
            return logits, v_win, v_shape, win_logits, shape_logits

        v_win, v_shape = self.value_head(
            s,
            m.detach(),
            z,
            e_civ.detach(),
            hook_id,
            scenario_ctx=scenario_ctx,
            e_ctx_detached=e_ctx_val,
        )
        if return_aux:
            aux_out = self.aux_head(h_s, m, e_ctx=e_ctx_step)
            aux_out["regime_logit"] = self.regime_head(h_s, m)
            return logits, v_win, v_shape, aux_out
        return logits, v_win, v_shape

    # ---- Optimizer Parameter Group Helpers ----
    def actor_entity_parameters(self) -> List[nn.Parameter]:
        """All exported v4 World-Entity Encoder + plug-in actor parameters."""
        params: List[nn.Parameter] = []
        params.extend(self.entity_encoder.parameters())
        params.extend(self.ent_trunk_proj.parameters())
        params.extend(self.ent_gru_gate.parameters())
        params.extend(self.ent_gru_cand.parameters())
        params.extend(self.cand_ent_attn.parameters())
        return params

    def actor_parameters(self) -> List[nn.Parameter]:
        """All exported inference actor parameters (v3 base + v4 CivFormer entity encoder)."""
        return super().actor_parameters() + self.actor_entity_parameters()


MajorPolicyNetV4 = CivNeuralPolicyNetV4


# ---------------------------------------------------------------------------
# Binary .cvnn v4 (CVN4) Exact Byte-for-Byte Export / Load + v3 Warm-Start
# ---------------------------------------------------------------------------
def expected_entity_v4_num_floats(
    d_city: int = D_CITY,
    d_opp: int = D_OPP,
    d_unit: int = D_UNIT,
    d_e: int = D_E,
    n_ent_heads: int = H_E,
    n_ent_layers: int = N_ENT_LAYERS,
    n_pma_seeds: int = PMA_SEEDS,
    d_ffn: Optional[int] = None,
    ent_flags: int = DEFAULT_ENT_FLAGS,
    d_h: int = D_H,
    d_m: int = D_M,
) -> int:
    """Exact number of float32 weights in the contiguous v4 CivFormer entity block."""
    ffn = int(d_ffn) if d_ffn is not None else (2 * int(d_e))
    # 1. Per-type encoders + type_emb[3, d_e]
    type_in_n = (
        (d_e * d_city + d_e + d_e)
        + (d_e * d_opp + d_e + d_e)
        + (d_e * d_unit + d_e + d_e)
        + (3 * d_e)
    )
    # 2. Per Transformer layer
    per_layer_n = (
        d_e                        # g_ln1
        + (3 * d_e * d_e)          # W_qkv
        + (d_e * d_e)              # W_o
        + d_e                      # g_ln2
        + (ffn * d_e + ffn)        # W_ff1, b_ff1
        + (d_e * ffn + d_e)        # W_ff2, b_ff2
    )
    if ent_flags & ENT_FLAG_SPATIAL_BIAS:
        per_layer_n += n_ent_heads  # w_dist
    if ent_flags & ENT_FLAG_GTRXL_GATE:
        per_layer_n += 2 * d_e      # gate_attn, gate_ffn
    layers_n = n_ent_layers * per_layer_n

    # 3. PMA pool
    pma_n = (
        (n_pma_seeds * d_e)             # pma_seeds
        + d_e                           # g_pma_q
        + d_e                           # g_pma_kv
        + (d_e * d_e)                   # W_pma_q
        + (2 * d_e * d_e)               # W_pma_kv
        + (d_e * d_e)                   # W_pma_o
        + (d_e * (n_pma_seeds * d_e))   # W_pma_proj
        + d_e                           # g_ectx
    )

    # 4. Zero-init plug-ins
    plugins_n = (d_h * d_e) + 2 * (d_m * d_e)

    # 5. Candidate-to-Entity cross-attn
    ce_n = (d_e * d_h) + (2 * d_e * d_e) + (d_h * d_e) + 1

    return type_in_n + layers_n + pma_n + plugins_n + ce_n


def expected_cvnn_v4_num_floats(
    num_hooks: int = NUM_HOOKS,
    num_civs: int = NUM_CIVS,
    d_civ: int = D_CIV,
    d_z: int = D_Z,
    d_m: int = D_M,
    d_s: int = D_S,
    d_c: int = D_C,
    d_h: int = D_H,
    d_ff: int = D_FF,
    num_blocks: int = NUM_BLOCKS,
    d_p: int = D_P,
    attn_dim: int = ATTN_DIM,
    d_city: int = D_CITY,
    d_opp: int = D_OPP,
    d_unit: int = D_UNIT,
    d_e: int = D_E,
    n_ent_heads: int = H_E,
    n_ent_layers: int = N_ENT_LAYERS,
    n_pma_seeds: int = PMA_SEEDS,
    d_ffn: Optional[int] = None,
    ent_flags: int = DEFAULT_ENT_FLAGS,
) -> int:
    """Exact number of float32 actor weights in a `CVN4` `.cvnn` file."""
    v3_n = expected_cvnn_v3_num_floats(
        num_hooks, num_civs, d_civ, d_z, d_m, d_s, d_c, d_h, d_ff, num_blocks, d_p, attn_dim
    )
    ent_n = expected_entity_v4_num_floats(
        d_city=d_city,
        d_opp=d_opp,
        d_unit=d_unit,
        d_e=d_e,
        n_ent_heads=n_ent_heads,
        n_ent_layers=n_ent_layers,
        n_pma_seeds=n_pma_seeds,
        d_ffn=d_ffn,
        ent_flags=ent_flags,
        d_h=d_h,
        d_m=d_m,
    )
    return v3_n + ent_n


def expected_cvnn_v4_bytes(
    d_e: int = D_E,
    n_ent_heads: int = H_E,
    n_ent_layers: int = N_ENT_LAYERS,
    n_pma_seeds: int = PMA_SEEDS,
    d_ffn: Optional[int] = None,
    ent_flags: int = DEFAULT_ENT_FLAGS,
    num_hooks: int = NUM_HOOKS,
) -> int:
    """Exact total byte size of a `CVN4` file for the given CivFormer + hook configuration."""
    return HEADER_STRUCT_V4.size + expected_cvnn_v4_num_floats(
        num_hooks=num_hooks,
        d_e=d_e,
        n_ent_heads=n_ent_heads,
        n_ent_layers=n_ent_layers,
        n_pma_seeds=n_pma_seeds,
        d_ffn=d_ffn,
        ent_flags=ent_flags,
    ) * 4


EXPECTED_ENTITY_V4_FLOATS = expected_entity_v4_num_floats()
EXPECTED_CVNN_V4_FLOATS = expected_cvnn_v4_num_floats()
EXPECTED_CVNN_V4_BYTES = HEADER_STRUCT_V4.size + EXPECTED_CVNN_V4_FLOATS * 4


def serialize_cvn4_bytes(model: CivNeuralPolicyNetV4) -> bytes:
    """Serialize policy actor weights of `model` into little-endian `CVN4` bytes.

    Exact shared Python <-> C++ binary layout:
      - Bytes 0..63: exact CVN3 64B header with `magic = 0x344E5643` ("CVN4")
      - Bytes 64..95: `<8I` `[ent_version=1, d_e, n_ent_heads, n_ent_layers, n_pma_seeds, d_ffn, ent_flags, reserved=0]`
      - Floats 0 .. 1,069,854: bit-identical `CVN3` actor weight block
      - Contiguous CivFormer float block:
          1. Per-type encoders: W_city, b_city, g_city, W_opp, b_opp, g_opp, W_unit, b_unit, g_unit, type_emb[3, d_e]
          2. For each layer l = 0..n_ent_layers-1:
               g_ln1, W_qkv, W_o, g_ln2, W_ff1, b_ff1, W_ff2, b_ff2
               [+ w_dist if ent_flags & 1]
               [+ gate_attn, gate_ffn if ent_flags & 2]
          3. PMA pool: pma_seeds, g_pma_q, g_pma_kv, W_pma_q, W_pma_kv, W_pma_o, W_pma_proj, g_ectx
          4. Zero-init plug-ins: W_ent_trunk, W_me_g, W_me_c
          5. Candidate-to-Entity cross-attn: W_ceq, W_cekv, W_ceo, gamma_ce
    """
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module

    header = HEADER_STRUCT_V4.pack(
        CVNN_V4_MAGIC,
        CVNN_V3_VERSION,  # Bytes 0..63 identical to CVN3 except magic='CVN4'
        m.num_hooks,
        m.num_civs,
        m.d_civ,
        m.d_z,
        m.d_m,
        m.d_s,
        m.d_c,
        m.d_h,
        m.d_ff,
        m.num_blocks,
        m.d_p,
        m.attn_heads,
        m.attn_dim,
        0,  # reserved
        m.ent_version,
        m.d_e,
        m.n_ent_heads,
        m.n_ent_layers,
        m.n_pma_seeds,
        m.d_ffn,
        m.ent_flags,
        0,  # reserved
    )

    # Bit-identical CVN3 actor float payload (skip its 64B header)
    v3_payload = serialize_cvnn_v3_bytes(m)[HEADER_STRUCT_V3.size :]

    arrays: List[np.ndarray] = []

    def push(t: torch.Tensor, expected_shape: Tuple[int, ...]) -> None:
        arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        if arr.shape != expected_shape:
            raise ValueError(f"Expected tensor shape {expected_shape}, got {arr.shape}")
        arrays.append(arr.reshape(-1))

    enc = m.entity_encoder
    ce = m.cand_ent_attn

    # 1. Per-type encoders + type_emb
    push(enc.city_proj.weight, (m.d_e, m.d_city))
    push(enc.city_proj.bias, (m.d_e,))
    push(enc.city_rms.weight, (m.d_e,))
    push(enc.opp_proj.weight, (m.d_e, m.d_opp))
    push(enc.opp_proj.bias, (m.d_e,))
    push(enc.opp_rms.weight, (m.d_e,))
    push(enc.unit_proj.weight, (m.d_e, m.d_unit))
    push(enc.unit_proj.bias, (m.d_e,))
    push(enc.unit_rms.weight, (m.d_e,))
    push(enc.type_emb, (3, m.d_e))

    # 2. Entity Transformer layers
    for layer in enc.layers:
        push(layer.ln1.weight, (m.d_e,))
        push(layer.qkv_proj.weight, (3 * m.d_e, m.d_e))
        push(layer.o_proj.weight, (m.d_e, m.d_e))
        push(layer.ln2.weight, (m.d_e,))
        push(layer.ff1.weight, (m.d_ffn, m.d_e))
        push(layer.ff1.bias, (m.d_ffn,))
        push(layer.ff2.weight, (m.d_e, m.d_ffn))
        push(layer.ff2.bias, (m.d_e,))
        if m.ent_flags & ENT_FLAG_SPATIAL_BIAS:
            assert layer.w_dist is not None
            push(layer.w_dist, (m.n_ent_heads,))
        if m.ent_flags & ENT_FLAG_GTRXL_GATE:
            assert layer.gate_attn is not None and layer.gate_ffn is not None
            push(layer.gate_attn, (m.d_e,))
            push(layer.gate_ffn, (m.d_e,))

    # 3. PMA pool
    push(enc.pma_seeds, (m.n_pma_seeds, m.d_e))
    push(enc.pma_q_rms.weight, (m.d_e,))
    push(enc.pma_kv_rms.weight, (m.d_e,))
    push(enc.pma_q_proj.weight, (m.d_e, m.d_e))
    push(enc.pma_kv_proj.weight, (2 * m.d_e, m.d_e))
    push(enc.pma_o_proj.weight, (m.d_e, m.d_e))
    push(enc.pma_out_proj.weight, (m.d_e, m.n_pma_seeds * m.d_e))
    push(enc.ectx_rms.weight, (m.d_e,))

    # 4. Zero-init plug-ins
    push(m.ent_trunk_proj.weight, (m.d_h, m.d_e))
    push(m.ent_gru_gate.weight, (m.d_m, m.d_e))
    push(m.ent_gru_cand.weight, (m.d_m, m.d_e))

    # 5. Candidate-to-Entity cross-attn
    push(ce.q_proj.weight, (m.d_e, m.d_h))
    push(ce.kv_proj.weight, (2 * m.d_e, m.d_e))
    push(ce.o_proj.weight, (m.d_h, m.d_e))
    push(ce.gamma_ce, (1,))

    ent_flat = np.concatenate(arrays).astype("<f4", copy=False)
    exp_ent = expected_entity_v4_num_floats(
        d_city=m.d_city,
        d_opp=m.d_opp,
        d_unit=m.d_unit,
        d_e=m.d_e,
        n_ent_heads=m.n_ent_heads,
        n_ent_layers=m.n_ent_layers,
        n_pma_seeds=m.n_pma_seeds,
        d_ffn=m.d_ffn,
        ent_flags=m.ent_flags,
        d_h=m.d_h,
        d_m=m.d_m,
    )
    assert ent_flat.size == exp_ent, f"EntityWeightsV4 float count mismatch: {ent_flat.size} != {exp_ent}"
    return header + v3_payload + ent_flat.tobytes()


def export_cvn4(model: CivNeuralPolicyNetV4, path: Union[str, os.PathLike]) -> int:
    """Export policy actor weights of `model` to little-endian `.cvnn` v4 (`CVN4`) binary."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_cvn4_bytes(model)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return len(payload)


def _load_v3_body_from_buffer(
    m: CivNeuralPolicyNetV3,
    body: bytes,
    exp_v3: int,
    *,
    file_num_hooks: Optional[int] = None,
    init_beta_peace: Optional[float] = 1.0,
    peace_init: str = "copy_h4",
) -> None:
    n_load_hooks = int(m.num_hooks) if file_num_hooks is None else int(file_num_hooks)
    is_7_to_8 = (n_load_hooks == NUM_HOOKS and m.num_hooks == NUM_HOOKS_W13)
    if n_load_hooks != m.num_hooks and not is_7_to_8:
        raise ValueError(f"Unsupported hook count load: file={n_load_hooks} -> model={m.num_hooks}")
    if len(body) != exp_v3 * 4:
        raise ValueError(f"CVN3 body size mismatch: {len(body)} bytes != {exp_v3 * 4}")
    flat = np.frombuffer(body, dtype="<f4")
    offset = 0

    def pop(shape: Tuple[int, ...]) -> torch.Tensor:
        nonlocal offset
        n = int(np.prod(shape))
        arr = flat[offset : offset + n].reshape(shape).copy()
        offset += n
        return torch.from_numpy(arr)

    d_in_m = D_S_EMPIRE + m.d_z + m.d_civ + m.d_m
    d_in_s = m.d_s + m.d_m + m.d_z + m.d_civ

    with torch.no_grad():
        m.beta[:n_load_hooks].copy_(pop((n_load_hooks,)))
        m.civ_emb.weight.copy_(pop((m.num_civs, m.d_civ)))
        m.plan_gru.gate_proj.weight.copy_(pop((m.d_m, d_in_m)))
        m.plan_gru.gate_proj.bias.copy_(pop((m.d_m,)))
        m.plan_gru.cand_proj.weight.copy_(pop((m.d_m, d_in_m)))
        m.plan_gru.cand_proj.bias.copy_(pop((m.d_m,)))

        m.state_in.weight.copy_(pop((m.d_h, d_in_s)))
        m.state_in.bias.copy_(pop((m.d_h,)))
        for blk in m.state_blocks:
            blk.rms.weight.copy_(pop((m.d_h,)))
            blk.fc1.weight.copy_(pop((m.d_ff, m.d_h)))
            blk.fc1.bias.copy_(pop((m.d_ff,)))
            blk.fc2.weight.copy_(pop((m.d_h, m.d_ff)))
            blk.fc2.bias.copy_(pop((m.d_h,)))
        m.final_rms.weight.copy_(pop((m.d_h,)))
        m.film_proj.weight.copy_(pop((2 * m.d_h, m.d_z)))
        m.film_proj.bias.copy_(pop((2 * m.d_h,)))

        m.cand_attn.attn_rms.copy_(pop((m.d_h,)))
        m.cand_attn.q_proj.weight.copy_(pop((m.attn_dim, m.d_h)))
        m.cand_attn.k_proj.weight.copy_(pop((m.attn_dim, m.d_h)))
        m.cand_attn.v_proj.weight.copy_(pop((m.attn_dim, m.d_h)))
        m.cand_attn.state_q_proj.weight.copy_(pop((m.attn_dim, m.d_h)))
        m.cand_attn.state_k_proj.weight.copy_(pop((m.attn_dim, m.d_h)))
        m.cand_attn.o_proj.weight.copy_(pop((m.d_h, m.attn_dim)))
        m.cand_attn.gamma_attn.copy_(pop((1,)))

        for h in range(n_load_hooks):
            head = m.hooks[h]
            head.cand_proj.weight.copy_(pop((m.d_h, m.d_c)))
            head.cand_proj.bias.copy_(pop((m.d_h,)))
            head.cand_rms.weight.copy_(pop((m.d_h,)))
            head.pair_proj.weight.copy_(pop((m.d_p, 3 * m.d_h)))
            head.pair_proj.bias.copy_(pop((m.d_p,)))
            head.out_proj.weight.copy_(pop((1, m.d_p)))
            head.out_proj.bias.copy_(pop((1,)))
    assert offset == exp_v3
    if is_7_to_8:
        warm_start_split_peace_from_h4_(m, init_beta_peace=init_beta_peace, peace_init=peace_init)


def load_cvn4_bytes(
    model: CivNeuralPolicyNetV4,
    data: Union[bytes, bytearray, memoryview],
    *,
    init_beta_peace: Optional[float] = 1.0,
    peace_init: str = "copy_h4",
) -> CivNeuralPolicyNetV4:
    """Load policy actor weights from raw `CVN4` (or `CVN3` warm-start) bytes into `model` in-place.

    Seamlessly supports `7 -> 8` hook warm-start (`HOOK_PEACE_TREATY` initialized from `H4`)
    from both 7-hook `CVN3` and 7-hook `CVN4` binaries.
    """
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module
    raw = bytes(data)
    if len(raw) < 8:
        raise ValueError(f"Buffer too small for CVN3/CVN4 header: {len(raw)} bytes")

    magic, version = struct.unpack_from("<2I", raw, 0)
    if magic == CVNN_V3_MAGIC and version == CVNN_V3_VERSION:
        if len(raw) < HEADER_STRUCT_V3.size:
            raise ValueError(f"Buffer too small for CVN3 header: {len(raw)} bytes")
        v3_hdr = HEADER_STRUCT_V3.unpack_from(raw, 0)
        file_num_hooks = int(v3_hdr[2])
        is_7_to_8 = (file_num_hooks == NUM_HOOKS and m.num_hooks == NUM_HOOKS_W13)
        if file_num_hooks != m.num_hooks and not is_7_to_8:
            raise ValueError(f"CVN3 hook mismatch: file={file_num_hooks} vs model={m.num_hooks}")
        exp_v3 = expected_cvnn_v3_num_floats(
            file_num_hooks, m.num_civs, m.d_civ, m.d_z, m.d_m, m.d_s, m.d_c, m.d_h, m.d_ff, m.num_blocks, m.d_p, m.attn_dim
        )
        _load_v3_body_from_buffer(
            m,
            raw[HEADER_STRUCT_V3.size :],
            exp_v3,
            file_num_hooks=file_num_hooks,
            init_beta_peace=init_beta_peace,
            peace_init=peace_init,
        )
        m.zero_entity_plugins_()
        return m

    if len(raw) < HEADER_STRUCT_V4.size:
        raise ValueError(f"Buffer too small for CVN4 header: {len(raw)} bytes")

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
        d_ff,
        num_blocks,
        d_p,
        attn_heads,
        attn_dim,
        _reserved0,
        ent_version,
        d_e,
        n_ent_heads,
        n_ent_layers,
        n_pma_seeds,
        d_ffn,
        ent_flags,
        _reserved1,
    ) = HEADER_STRUCT_V4.unpack_from(raw, 0)

    if magic != CVNN_V4_MAGIC:
        raise ValueError(f"Bad CVN4 magic: 0x{magic:08X} (expected 0x{CVNN_V4_MAGIC:08X})")
    if version not in (CVNN_V3_VERSION, CVNN_V4_VERSION):
        raise ValueError(f"Unsupported CVN4 base version: {version}")
    if ent_version != ENT_BINARY_VERSION:
        raise ValueError(f"Unsupported CVN4 ent_version: {ent_version} (expected {ENT_BINARY_VERSION})")

    is_7_to_8 = (num_hooks == NUM_HOOKS and m.num_hooks == NUM_HOOKS_W13)
    file_backbone = (
        num_civs, d_civ, d_z, d_m, d_s, d_c, d_h, d_ff, num_blocks, d_p, attn_heads, attn_dim,
        d_e, n_ent_heads, n_ent_layers, n_pma_seeds, d_ffn, ent_flags,
    )
    model_backbone = (
        m.num_civs, m.d_civ, m.d_z, m.d_m, m.d_s, m.d_c, m.d_h, m.d_ff, m.num_blocks, m.d_p, m.attn_heads, m.attn_dim,
        m.d_e, m.n_ent_heads, m.n_ent_layers, m.n_pma_seeds, m.d_ffn, m.ent_flags,
    )
    if file_backbone != model_backbone or (num_hooks != m.num_hooks and not is_7_to_8):
        raise ValueError(
            f"CVN4 config mismatch: file={(num_hooks,) + file_backbone} vs model={(m.num_hooks,) + model_backbone}"
        )

    exp_v3 = expected_cvnn_v3_num_floats(
        num_hooks, num_civs, d_civ, d_z, d_m, d_s, d_c, d_h, d_ff, num_blocks, d_p, attn_dim
    )
    exp_ent = expected_entity_v4_num_floats(
        d_city=m.d_city,
        d_opp=m.d_opp,
        d_unit=m.d_unit,
        d_e=d_e,
        n_ent_heads=n_ent_heads,
        n_ent_layers=n_ent_layers,
        n_pma_seeds=n_pma_seeds,
        d_ffn=d_ffn,
        ent_flags=ent_flags,
        d_h=d_h,
        d_m=d_m,
    )
    body = raw[HEADER_STRUCT_V4.size :]
    if len(body) != (exp_v3 + exp_ent) * 4:
        raise ValueError(f"CVN4 payload size mismatch: {len(body)} bytes != {(exp_v3 + exp_ent) * 4}")

    _load_v3_body_from_buffer(
        m,
        body[: exp_v3 * 4],
        exp_v3,
        file_num_hooks=num_hooks,
        init_beta_peace=init_beta_peace,
        peace_init=peace_init,
    )

    flat = np.frombuffer(body[exp_v3 * 4 :], dtype="<f4")
    offset = 0

    def pop(shape: Tuple[int, ...]) -> torch.Tensor:
        nonlocal offset
        n = int(np.prod(shape))
        arr = flat[offset : offset + n].reshape(shape).copy()
        offset += n
        return torch.from_numpy(arr)

    enc = m.entity_encoder
    ce = m.cand_ent_attn
    with torch.no_grad():
        # 1. Per-type encoders + type_emb
        enc.city_proj.weight.copy_(pop((m.d_e, m.d_city)))
        enc.city_proj.bias.copy_(pop((m.d_e,)))
        enc.city_rms.weight.copy_(pop((m.d_e,)))
        enc.opp_proj.weight.copy_(pop((m.d_e, m.d_opp)))
        enc.opp_proj.bias.copy_(pop((m.d_e,)))
        enc.opp_rms.weight.copy_(pop((m.d_e,)))
        enc.unit_proj.weight.copy_(pop((m.d_e, m.d_unit)))
        enc.unit_proj.bias.copy_(pop((m.d_e,)))
        enc.unit_rms.weight.copy_(pop((m.d_e,)))
        enc.type_emb.copy_(pop((3, m.d_e)))

        # 2. Entity Transformer layers
        for layer in enc.layers:
            layer.ln1.weight.copy_(pop((m.d_e,)))
            layer.qkv_proj.weight.copy_(pop((3 * m.d_e, m.d_e)))
            layer.o_proj.weight.copy_(pop((m.d_e, m.d_e)))
            layer.ln2.weight.copy_(pop((m.d_e,)))
            layer.ff1.weight.copy_(pop((m.d_ffn, m.d_e)))
            layer.ff1.bias.copy_(pop((m.d_ffn,)))
            layer.ff2.weight.copy_(pop((m.d_e, m.d_ffn)))
            layer.ff2.bias.copy_(pop((m.d_e,)))
            if m.ent_flags & ENT_FLAG_SPATIAL_BIAS:
                assert layer.w_dist is not None
                layer.w_dist.copy_(pop((m.n_ent_heads,)))
            if m.ent_flags & ENT_FLAG_GTRXL_GATE:
                assert layer.gate_attn is not None and layer.gate_ffn is not None
                layer.gate_attn.copy_(pop((m.d_e,)))
                layer.gate_ffn.copy_(pop((m.d_e,)))

        # 3. PMA pool
        enc.pma_seeds.copy_(pop((m.n_pma_seeds, m.d_e)))
        enc.pma_q_rms.weight.copy_(pop((m.d_e,)))
        enc.pma_kv_rms.weight.copy_(pop((m.d_e,)))
        enc.pma_q_proj.weight.copy_(pop((m.d_e, m.d_e)))
        enc.pma_kv_proj.weight.copy_(pop((2 * m.d_e, m.d_e)))
        enc.pma_o_proj.weight.copy_(pop((m.d_e, m.d_e)))
        enc.pma_out_proj.weight.copy_(pop((m.d_e, m.n_pma_seeds * m.d_e)))
        enc.ectx_rms.weight.copy_(pop((m.d_e,)))

        # 4. Zero-init plug-ins
        m.ent_trunk_proj.weight.copy_(pop((m.d_h, m.d_e)))
        m.ent_gru_gate.weight.copy_(pop((m.d_m, m.d_e)))
        m.ent_gru_cand.weight.copy_(pop((m.d_m, m.d_e)))

        # 5. Candidate-to-Entity cross-attn
        ce.q_proj.weight.copy_(pop((m.d_e, m.d_h)))
        ce.kv_proj.weight.copy_(pop((2 * m.d_e, m.d_e)))
        ce.o_proj.weight.copy_(pop((m.d_h, m.d_e)))
        ce.gamma_ce.copy_(pop((1,)))

    assert offset == exp_ent
    return m


def load_cvn4(
    model: CivNeuralPolicyNetV4,
    path: Union[str, os.PathLike],
    *,
    init_beta_peace: Optional[float] = 1.0,
    peace_init: str = "copy_h4",
) -> CivNeuralPolicyNetV4:
    """Load `CVN4` (or auto warm-start `CVN3` and/or `7 -> 8` hook upgrade) `.cvnn` into `model`."""
    return load_cvn4_bytes(
        model,
        Path(path).read_bytes(),
        init_beta_peace=init_beta_peace,
        peace_init=peace_init,
    )


def upgrade_state_dict_7_to_8_hooks_(
    model: CivNeuralPolicyNetV3,
    sd: Dict[str, torch.Tensor],
    *,
    init_beta_peace: Optional[float] = 1.0,
    peace_init: str = "copy_h4",
) -> bool:
    """Apply `7 -> 8` hook warm-start for `beta`, `hooks[7]`, and `value_head.in_proj` from a 7-hook `state_dict`.

    Returns `True` if a 7 -> 8 upgrade was applied, `False` otherwise.
    """
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module
    if m.num_hooks != NUM_HOOKS_W13:
        return False
    old_beta = sd.get("beta")
    if old_beta is None or int(old_beta.shape[0]) != NUM_HOOKS:
        return False

    with torch.no_grad():
        m.beta[:NUM_HOOKS].copy_(old_beta.to(device=m.beta.device, dtype=m.beta.dtype))
        warm_start_split_peace_from_h4_(m, init_beta_peace=init_beta_peace, peace_init=peace_init)

        # Also warm-start critic value_head.in_proj [d_v, d_in_s + 8] from [d_v, d_in_s + 7]
        # by copying hooks 0..6 verbatim and duplicating H4 one-hot column into H7_PEACE_TREATY!
        old_vh_in = sd.get("value_head.in_proj.weight")
        vh = getattr(m, "value_head", None)
        if (
            old_vh_in is not None
            and vh is not None
            and hasattr(vh, "in_proj")
            and old_vh_in.ndim == 2
            and vh.in_proj.weight.shape[0] == old_vh_in.shape[0]
            and vh.in_proj.weight.shape[1] == old_vh_in.shape[1] + 1
        ):
            d_in_s = old_vh_in.shape[1] - NUM_HOOKS
            w_dst = vh.in_proj.weight
            w_src = old_vh_in.to(device=w_dst.device, dtype=w_dst.dtype)
            w_dst[:, : old_vh_in.shape[1]].copy_(w_src)
            w_dst[:, d_in_s + HOOK_PEACE_TREATY].copy_(w_src[:, d_in_s + HOOK_WAR_DEC_PEACE])
    return True


def warm_start_split_peace_hook(
    src: Union[CivNeuralPolicyNetV4, CivNeuralPolicyNetV3, str, os.PathLike],
    dst: Optional[CivNeuralPolicyNetV4] = None,
    *,
    init_beta_peace: Optional[float] = 1.0,
    peace_init: str = "copy_h4",
    **v4_kwargs,
) -> CivNeuralPolicyNetV4:
    """Create or populate an 8-hook `CivNeuralPolicyNetV4` (`H7_PEACE_TREATY`) warm-started from a 7-hook model/file.

    Supports:
      - `CivNeuralPolicyNetV4` (7 hooks) -> exact copy of hooks 0..6, CivFormer encoder, and critic,
        plus `H7_PEACE_TREATY` initialized from `H4` (`copy_h4` or `zero`) with `beta[7] = init_beta_peace`
        (or `beta[4]` when `init_beta_peace=None` for exact 0.0 logit & value diff!).
      - `CivNeuralPolicyNetV3` (7 hooks) -> upgrades to 8-hook `CivNeuralPolicyNetV4` with zero-init entity plug-ins.
      - `.cvnn` (`CVN3` or `CVN4`, 7 or 8 hooks) or `.pt` PyTorch checkpoint.
    """
    v4_kw = dict(v4_kwargs)
    v4_kw["num_hooks"] = NUM_HOOKS_W13

    if isinstance(src, CivNeuralPolicyNetV3):
        m_src = src
        while hasattr(m_src, "_orig_mod") or hasattr(m_src, "module"):
            m_src = m_src._orig_mod if hasattr(m_src, "_orig_mod") else m_src.module
        if dst is None:
            extra_ent: Dict[str, object] = {}
            if isinstance(m_src, CivNeuralPolicyNetV4):
                extra_ent = dict(
                    d_e=m_src.d_e,
                    n_ent_heads=m_src.n_ent_heads,
                    n_ent_layers=m_src.n_ent_layers,
                    n_pma_seeds=m_src.n_pma_seeds,
                    d_ffn=m_src.d_ffn,
                    ent_flags=m_src.ent_flags,
                )
            extra_ent.update(v4_kw)
            dst = CivNeuralPolicyNetV4(
                num_civs=m_src.num_civs,
                d_civ=m_src.d_civ,
                d_z=m_src.d_z,
                d_m=m_src.d_m,
                d_s=m_src.d_s,
                d_c=m_src.d_c,
                d_h=m_src.d_h,
                d_ff=m_src.d_ff,
                num_blocks=m_src.num_blocks,
                d_p=m_src.d_p,
                attn_heads=m_src.attn_heads,
                attn_dim=m_src.attn_dim,
                d_v=m_src.value_head.d_v,
                use_hl_gauss=m_src.use_hl_gauss,
                hl_num_bins=m_src.value_head.hl_num_bins,
                hl_win_range=m_src.value_head.hl_win_range,
                hl_shape_range=m_src.value_head.hl_shape_range,
                hl_sigma_ratio=m_src.value_head.hl_sigma_ratio,
                value_rank_classes=m_src.value_head.num_rank_classes,
                **extra_ent,
            )
        sd = m_src.state_dict()
        cur_sd = dst.state_dict()
        filtered = {k: v for k, v in sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
        dst.load_state_dict(filtered, strict=False)
        upgrade_state_dict_7_to_8_hooks_(dst, sd, init_beta_peace=init_beta_peace, peace_init=peace_init)
        if not isinstance(m_src, CivNeuralPolicyNetV4):
            dst.zero_entity_plugins_()
        return dst

    p = Path(src)
    if dst is None:
        dst = CivNeuralPolicyNetV4(**v4_kw)
    if p.suffix == ".cvnn":
        return load_cvn4(dst, p, init_beta_peace=init_beta_peace, peace_init=peace_init)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    cur_sd = dst.state_dict()
    filtered = {k: v for k, v in sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
    dst.load_state_dict(filtered, strict=False)
    upgrade_state_dict_7_to_8_hooks_(dst, sd, init_beta_peace=init_beta_peace, peace_init=peace_init)
    if "ent_trunk_proj.weight" not in sd:
        dst.zero_entity_plugins_()
    return dst


def upgrade_v3_to_v4(
    src: Union[CivNeuralPolicyNetV3, str, os.PathLike],
    dst: Optional[CivNeuralPolicyNetV4] = None,
    **v4_kwargs,
) -> CivNeuralPolicyNetV4:
    """Create or populate a `CivNeuralPolicyNetV4` with exact 0.0 diff warm-start from v3."""
    if isinstance(src, CivNeuralPolicyNetV3):
        m_src = src
        while hasattr(m_src, "_orig_mod") or hasattr(m_src, "module"):
            m_src = m_src._orig_mod if hasattr(m_src, "_orig_mod") else m_src.module
        if dst is None:
            dst = CivNeuralPolicyNetV4(
                num_hooks=m_src.num_hooks,
                num_civs=m_src.num_civs,
                d_civ=m_src.d_civ,
                d_z=m_src.d_z,
                d_m=m_src.d_m,
                d_s=m_src.d_s,
                d_c=m_src.d_c,
                d_h=m_src.d_h,
                d_ff=m_src.d_ff,
                num_blocks=m_src.num_blocks,
                d_p=m_src.d_p,
                attn_heads=m_src.attn_heads,
                attn_dim=m_src.attn_dim,
                d_v=m_src.value_head.d_v,
                use_hl_gauss=m_src.use_hl_gauss,
                hl_num_bins=m_src.value_head.hl_num_bins,
                hl_win_range=m_src.value_head.hl_win_range,
                hl_shape_range=m_src.value_head.hl_shape_range,
                hl_sigma_ratio=m_src.value_head.hl_sigma_ratio,
                value_rank_classes=m_src.value_head.num_rank_classes,
                **v4_kwargs,
            )
        dst.load_state_dict(m_src.state_dict(), strict=False)
        dst.zero_entity_plugins_()
        return dst

    p = Path(src)
    if dst is None:
        dst = CivNeuralPolicyNetV4(**v4_kwargs)
    if p.suffix == ".cvnn":
        return load_cvn4(dst, p)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    cur_sd = dst.state_dict()
    filtered = {k: v for k, v in sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
    dst.load_state_dict(filtered, strict=False)
    dst.zero_entity_plugins_()
    return dst


# Convenience aliases matching spec naming
serialize_cvnn_v4_bytes = serialize_cvn4_bytes
export_cvnn_v4 = export_cvn4
load_cvnn_v4 = load_cvn4
