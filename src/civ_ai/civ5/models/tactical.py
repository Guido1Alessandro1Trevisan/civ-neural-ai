"""PyTorch Actor-Critic Mirror & Binary Codec for the Tactical Combat Micro Reranker.

Exact byte-for-byte mirror of `CivTacticalPolicy.h`:
  - `policy_tactical.cvnn`, magic "TMNN" (0x4E4E4D54) v3 (backwards-compatible with v1 & v2), 5 hooks + optional W_strat[48x32]:
      TH0_LAND_ASSIGN         (0): Land combat, retreat, siege, flank & city capture
      TH1_NAVAL_AMPHIB_ASSIGN (1): Naval, amphibious, embarked escort, carrier & submarine
      TH2_AIR_CARRIER_ASSIGN  (2): Air strike, bomber, missile, fighter sweep & interception
      TH3_POSITION_RERANK     (3): Tactical tile positioning, cover, flanking & danger avoidance
      TH4_CITY_BOMBARD        (4): City ranged-strike target selector (getBestRangedStrikeTarget)
  - v3+strat: 32,538 float32 actor weights + 32B header = 130,184 bytes (reserved=32).
  - v3 (no strat): 31,002 float32 + 32B header = 124,040 bytes (reserved=0).
  - v2: 25,512 float32 actor weights + 32B header = 102,080 bytes (M10/M10C, auto-loads with 0.0 ULP drift).
  - v1: 20,022 float32 actor weights + 32B header =  80,120 bytes (auto-loads).
  - `TTR1` / `TTR2` binary trajectory codec matching `CivTacticalNN::TrajHeader` (<IHBBBBBBff).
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
# Binary Contract Constants (matches CivTacticalPolicy.h byte-for-byte)
# ---------------------------------------------------------------------------
TMNN_MAGIC = 0x4E4E4D54   # "TMNN" (little-endian)
TMNN_VERSION_V1 = 1
TMNN_VERSION_V2 = 2
TMNN_VERSION_V3 = 3
TMNN_VERSION = TMNN_VERSION_V3
TTR1_MAGIC = 0x31525454   # "TTR1" (little-endian)
TTR2_MAGIC = 0x32525454   # "TTR2" (little-endian, appends strat_m[32] after outcome)

NUM_HOOKS_V1 = 3
NUM_HOOKS_V2 = 4
NUM_HOOKS = 5
TH0_LAND_ASSIGN = 0
TH1_NAVAL_AMPHIB_ASSIGN = 1
TH2_AIR_CARRIER_ASSIGN = 2
TH3_POSITION_RERANK = 3
TH4_CITY_BOMBARD = 4

HOOK_NAMES = {
    TH0_LAND_ASSIGN: "TH0_LAND_ASSIGN",
    TH1_NAVAL_AMPHIB_ASSIGN: "TH1_NAVAL_AMPHIB_ASSIGN",
    TH2_AIR_CARRIER_ASSIGN: "TH2_AIR_CARRIER_ASSIGN",
    TH3_POSITION_RERANK: "TH3_POSITION_RERANK",
    TH4_CITY_BOMBARD: "TH4_CITY_BOMBARD",
}

DOM_LAND = 1 << 0
DOM_SEA = 1 << 1
DOM_EMBARKED = 1 << 2
DOM_AIR = 1 << 3
DOM_CARRIER = 1 << 4
DOM_SUBMARINE = 1 << 5
DOM_MISSILE = 1 << 6
DOM_SIEGE_OR_RNG = 1 << 7

D_S = 24
D_C = 16
D_H = 48
D_P = 32
D_STRAT = 32
D_OUTCOME = 8
MAX_CANDS = 16

BASE_SCORE_SCALE = 500.0
BASE_SCORE_FLOOR = -10.0

HEADER_STRUCT = struct.Struct("<8I")
assert HEADER_STRUCT.size == 32

TRAJ_HEADER_STRUCT = struct.Struct("<IHBBBBBBff")
assert TRAJ_HEADER_STRUCT.size == 20

# Explicit feature index maps (matches CivTacticalPolicy.h & hooks_tactical_micro.diff)
CTX_IDX: Dict[str, int] = {
    "domain_land": 0,
    "domain_sea": 1,
    "is_embarked": 2,
    "is_air": 3,
    "unit_hp_frac": 4,
    "is_wounded": 5,
    "is_ranged": 6,
    "is_siege": 7,
    "is_melee": 8,
    "is_carrier_or_loaded": 9,
    "is_submarine": 10,
    "is_missile_or_bomber": 11,
    "air_sweep_or_intercept": 12,
    "unit_strength_norm": 13,
    "unit_moves_frac": 14,
    "unit_xp_norm": 15,
    "cur_plot_danger_norm": 16,
    "cur_plot_lethal": 17,
    "friendly_adj_norm": 18,
    "enemy_adj_norm": 19,
    "embarked_or_carrier_nearby": 20,
    "target_city_present": 21,
    "era_norm": 22,
    "aggression_norm": 23,
}

CAND_IDX: Dict[str, int] = {
    "is_attack": 0,
    "is_move_or_retreat": 1,
    "is_city_target": 2,
    "kill_confirm": 3,
    "dmg_dealt_norm": 4,
    "dmg_taken_norm": 5,
    "target_hp_frac": 6,
    "next_turn_danger_norm": 7,
    "next_turn_lethal": 8,
    "terrain_def_norm": 9,
    "flank_friendly_adj": 10,
    "enemy_adj_dest": 11,
    "coastal_or_escort_prox": 12,
    "anti_air_threat": 13,
    "air_sweep_or_intercept_cand": 14,
    "r3_score_norm": 15,
}

OUTCOME_IDX: Dict[str, int] = {
    "kills_confirmed": 0,
    "enemy_hp_stripped": 1,
    "self_hp_lost": 2,
    "survived_no_lethal": 3,
    "ranged_or_carrier_safe": 4,
    "embarked_escort_saved": 5,
    "city_pressure_or_capture": 6,
    "aa_avoided_or_swept": 7,
}


def expected_num_floats(
    num_hooks: int = NUM_HOOKS,
    d_s: int = D_S,
    d_c: int = D_C,
    d_h: int = D_H,
    d_p: int = D_P,
    d_strat: int = D_STRAT,
) -> int:
    beta_n = num_hooks
    enc_n = (d_h * d_s + d_h) + (d_h * d_h + d_h)
    per_hook = (d_h * d_c + d_h) + (d_p * (3 * d_h) + d_p) + d_p + 1
    strat_n = (d_h * d_strat) if d_strat > 0 else 0
    return beta_n + enc_n + num_hooks * per_hook + strat_n


def expected_cvnn_bytes(
    num_hooks: int = NUM_HOOKS,
    d_s: int = D_S,
    d_c: int = D_C,
    d_h: int = D_H,
    d_p: int = D_P,
    d_strat: int = D_STRAT,
) -> int:
    return HEADER_STRUCT.size + expected_num_floats(num_hooks, d_s, d_c, d_h, d_p, d_strat) * 4


EXPECTED_FLOATS_V1 = expected_num_floats(num_hooks=NUM_HOOKS_V1, d_strat=0)
EXPECTED_CVNN_BYTES_V1 = expected_cvnn_bytes(num_hooks=NUM_HOOKS_V1, d_strat=0)
EXPECTED_FLOATS_V2 = expected_num_floats(num_hooks=NUM_HOOKS_V2, d_strat=0)
EXPECTED_CVNN_BYTES_V2 = expected_cvnn_bytes(num_hooks=NUM_HOOKS_V2, d_strat=0)
EXPECTED_FLOATS_V3_NO_STRAT = expected_num_floats(num_hooks=NUM_HOOKS, d_strat=0)
EXPECTED_CVNN_BYTES_V3_NO_STRAT = expected_cvnn_bytes(num_hooks=NUM_HOOKS, d_strat=0)
EXPECTED_FLOATS = expected_num_floats(num_hooks=NUM_HOOKS, d_strat=D_STRAT)
EXPECTED_CVNN_BYTES = expected_cvnn_bytes(num_hooks=NUM_HOOKS, d_strat=D_STRAT)
assert EXPECTED_FLOATS_V1 == 20022, f"Expected 20022 v1 floats, got {EXPECTED_FLOATS_V1}"
assert EXPECTED_CVNN_BYTES_V1 == 80120, f"Expected 80120 v1 bytes, got {EXPECTED_CVNN_BYTES_V1}"
assert EXPECTED_FLOATS_V2 == 25512, f"Expected 25512 v2 floats, got {EXPECTED_FLOATS_V2}"
assert EXPECTED_CVNN_BYTES_V2 == 102080, f"Expected 102080 v2 bytes, got {EXPECTED_CVNN_BYTES_V2}"
assert EXPECTED_FLOATS_V3_NO_STRAT == 31002, f"Expected 31002 v3 no-strat floats, got {EXPECTED_FLOATS_V3_NO_STRAT}"
assert EXPECTED_FLOATS == 32538, f"Expected 32538 v3+strat floats, got {EXPECTED_FLOATS}"
assert EXPECTED_CVNN_BYTES == 130184, f"Expected 130184 v3+strat bytes, got {EXPECTED_CVNN_BYTES}"


def normalize_base_scores(raw_scores: np.ndarray) -> np.ndarray:
    """Exact mirror of CivTacticalPolicy.h::ScoreCandidates base_score normalization."""
    arr = np.asarray(raw_scores, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
    if arr.size == 0:
        return arr
    max_raw = np.max(arr, axis=-1, keepdims=True)
    return np.clip((arr - max_raw) / np.float32(BASE_SCORE_SCALE), np.float32(BASE_SCORE_FLOOR), np.float32(0.0))


# ---------------------------------------------------------------------------
# Decoupled Training-Only Critic (NOT exported to .cvnn)
# ---------------------------------------------------------------------------
class _RMSNorm(nn.Module):
    """Lightweight Pre-RMSNorm for critic stability (no mean-shift, unit-init scale)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class HLGaussValueHead21(nn.Module):
    """Lightweight 21-bin HL-Gauss distributional critic (Farebrother et al., ICML 2024).

    Uses Pre-RMSNorm input/output + Pre-LayerNorm residual hidden layers and projects
    scalar targets onto K=21 smooth truncated Gaussian bins over [v_min, v_max] = [-2, +2].
    """

    def __init__(
        self,
        in_dim: int,
        hidden: int = 96,
        num_bins: int = 21,
        v_min: float = -2.0,
        v_max: float = 2.0,
        sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.sigma_ratio = float(sigma_ratio)

        self.in_norm = _RMSNorm(self.in_dim)
        self.in_proj = nn.Linear(self.in_dim, self.hidden)
        self.ln1 = nn.LayerNorm(self.hidden)
        self.fc1 = nn.Linear(self.hidden, self.hidden)
        self.ln2 = nn.LayerNorm(self.hidden)
        self.fc2 = nn.Linear(self.hidden, self.hidden)
        self.out_norm = _RMSNorm(self.hidden)
        self.logits_proj = nn.Linear(self.hidden, self.num_bins)

        nn.init.kaiming_uniform_(self.in_proj.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.in_proj.bias)
        nn.init.orthogonal_(self.fc1.weight, gain=0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.5)
        nn.init.zeros_(self.fc2.bias)
        nn.init.orthogonal_(self.logits_proj.weight, gain=0.1)
        nn.init.zeros_(self.logits_proj.bias)

        edges = torch.linspace(self.v_min, self.v_max, self.num_bins + 1, dtype=torch.float32)
        self.register_buffer("edges", edges)
        self.register_buffer("supports", 0.5 * (edges[:-1] + edges[1:]))
        self.bin_width = (self.v_max - self.v_min) / float(self.num_bins)
        self.sigma = self.sigma_ratio * self.bin_width

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.in_proj(self.in_norm(h)))
        x = x + self.fc1(F.silu(self.ln1(x)))
        x = x + self.fc2(F.silu(self.ln2(x)))
        return self.out_norm(x)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.logits_proj(self.encode(h))

    def value_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        sup = self.supports.to(device=logits.device, dtype=torch.float32)
        return (probs * sup).sum(dim=-1)

    def value(self, h: torch.Tensor) -> torch.Tensor:
        return self.value_from_logits(self.logits(h))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.value(h)

    def target_probs(self, targets: torch.Tensor) -> torch.Tensor:
        y = targets.float().clamp(min=self.v_min, max=self.v_max)
        edges = self.edges.to(device=y.device, dtype=torch.float32)
        view_shape = (1,) * y.ndim + (-1,)
        denom = math.sqrt(2.0) * max(self.sigma, 1e-6)
        cdf = torch.special.erf((edges.view(view_shape) - y.unsqueeze(-1)) / denom)
        z = (cdf[..., -1] - cdf[..., 0]).clamp(min=1e-8).unsqueeze(-1)
        probs = ((cdf[..., 1:] - cdf[..., :-1]) / z).clamp(min=0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def loss_from_logits(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            t_probs = self.target_probs(targets)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            return -(t_probs * log_probs).sum(dim=-1).mean()

    def loss(self, h: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.loss_from_logits(self.logits(h), targets)


class TacticalValueHead(nn.Module):
    """Training-only decoupled critic conditioned on battle context + hook id."""

    def __init__(
        self,
        d_s: int = D_S,
        num_hooks: int = NUM_HOOKS,
        hidden: int = 96,
        use_hl_gauss: bool = False,
        hl_num_bins: int = 21,
        hl_v_min: float = -2.0,
        hl_v_max: float = 2.0,
        hl_sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.num_hooks = num_hooks
        self.use_hl_gauss = bool(use_hl_gauss)
        in_dim = d_s + num_hooks
        if self.use_hl_gauss:
            self.hl_head = HLGaussValueHead21(
                in_dim=in_dim,
                hidden=hidden,
                num_bins=hl_num_bins,
                v_min=hl_v_min,
                v_max=hl_v_max,
                sigma_ratio=hl_sigma_ratio,
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
            self.v_out = nn.Linear(hidden, 1)
            nn.init.orthogonal_(self.v_out.weight, gain=0.1)
            nn.init.zeros_(self.v_out.bias)

    def _concat_inputs(self, s: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        hook_oh = F.one_hot(hook_id.long().clamp(0, self.num_hooks - 1), num_classes=self.num_hooks).to(dtype=s.dtype)
        return torch.cat([s, hook_oh], dim=-1)

    def forward(self, s: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        x = self._concat_inputs(s, hook_id)
        if self.use_hl_gauss:
            return self.hl_head.value(x)
        h = self.net(x)
        return self.v_out(h).squeeze(-1)

    def value_logits(self, s: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        x = self._concat_inputs(s, hook_id)
        if self.use_hl_gauss:
            return self.hl_head.logits(x)
        return self.v_out(self.net(x))

    def loss(
        self,
        s: torch.Tensor,
        hook_id: torch.Tensor,
        targets: torch.Tensor,
        huber_beta: float = 1.0,
    ) -> torch.Tensor:
        x = self._concat_inputs(s, hook_id)
        if self.use_hl_gauss:
            return self.hl_head.loss(x, targets)
        v_pred = self.v_out(self.net(x)).squeeze(-1)
        return F.smooth_l1_loss(v_pred, targets, beta=float(huber_beta))


class TacticalHookHead(nn.Module):
    """Per-hook candidate encoder + pairwise interaction head matching CivTacticalPolicy.h."""

    def __init__(self, d_c: int = D_C, d_h: int = D_H, d_p: int = D_P) -> None:
        super().__init__()
        self.cand_proj = nn.Linear(d_c, d_h)
        self.pair_proj = nn.Linear(3 * d_h, d_p)
        self.out_proj = nn.Linear(d_p, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.cand_proj.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.cand_proj.bias)
        nn.init.kaiming_uniform_(self.pair_proj.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.pair_proj.bias)
        nn.init.orthogonal_(self.out_proj.weight, gain=0.05)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h_s: torch.Tensor, cands: torch.Tensor) -> torch.Tensor:
        # h_s: [B, D_H], cands: [B, K, D_C]
        h_c = F.silu(self.cand_proj(cands))
        h_s_exp = h_s.unsqueeze(1).expand_as(h_c)
        pair_in = torch.cat([h_s_exp, h_c, h_s_exp * h_c], dim=-1)
        h_p = F.silu(self.pair_proj(pair_in))
        return self.out_proj(h_p).squeeze(-1)


class TacticalMicroNet(nn.Module):
    """Actor-Critic Tactical Combat Micro Reranker (Land + Naval/Amphib + Air/Carrier + Position + City Bombard)."""

    def __init__(
        self,
        num_hooks: int = NUM_HOOKS,
        d_s: int = D_S,
        d_c: int = D_C,
        d_h: int = D_H,
        d_p: int = D_P,
        init_beta: float = 0.5,
        use_hl_gauss: bool = False,
        d_strat: int = D_STRAT,
    ) -> None:
        super().__init__()
        self.num_hooks = int(num_hooks)
        self.d_s = int(d_s)
        self.d_c = int(d_c)
        self.d_h = int(d_h)
        self.d_p = int(d_p)
        self.d_strat = int(d_strat)
        self.use_hl_gauss = bool(use_hl_gauss)

        self.beta = nn.Parameter(torch.full((self.num_hooks,), float(init_beta), dtype=torch.float32))
        self.s_fc1 = nn.Linear(self.d_s, self.d_h)
        self.s_fc2 = nn.Linear(self.d_h, self.d_h)
        nn.init.kaiming_uniform_(self.s_fc1.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.s_fc1.bias)
        nn.init.kaiming_uniform_(self.s_fc2.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.s_fc2.bias)

        self.hooks = nn.ModuleList([TacticalHookHead(self.d_c, self.d_h, self.d_p) for _ in range(self.num_hooks)])
        if self.d_strat > 0:
            self.strat_proj: Optional[nn.Linear] = nn.Linear(self.d_strat, self.d_h, bias=False)
            nn.init.zeros_(self.strat_proj.weight)
        else:
            self.strat_proj = None
        self.value_head = TacticalValueHead(self.d_s, self.num_hooks, use_hl_gauss=self.use_hl_gauss)

    def encode_state(
        self,
        s: torch.Tensor,
        strat_m: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h1 = F.silu(self.s_fc1(s))
        h_s = h1 + F.silu(self.s_fc2(h1))
        if self.strat_proj is not None and strat_m is not None:
            h_s = h_s + self.strat_proj(strat_m)
        return h_s

    def forward_hook(
        self,
        hook_id: int,
        s: torch.Tensor,
        cands: torch.Tensor,
        base_scores: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        strat_m: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (logits, deltas) for a single hook id on a batch [B, K, D_C]."""
        h_s = self.encode_state(s, strat_m=strat_m)
        raw_delta = self.hooks[hook_id](h_s, cands)
        deltas = self.beta[hook_id] * raw_delta
        logits = base_scores + deltas
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return logits, deltas

    def forward_mixed(
        self,
        hook_ids: torch.Tensor,
        s: torch.Tensor,
        cands: torch.Tensor,
        base_scores: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        strat_m: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (logits, deltas, values) for a batch containing mixed hook_ids."""
        bsz, k, _ = cands.shape
        device = s.device
        logits = torch.zeros((bsz, k), dtype=s.dtype, device=device)
        deltas = torch.zeros((bsz, k), dtype=s.dtype, device=device)

        h_s = self.encode_state(s, strat_m=strat_m)
        for h in range(self.num_hooks):
            idx = (hook_ids == h).nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            raw_d = self.hooks[h](h_s[idx], cands[idx])
            d = self.beta[h] * raw_d
            deltas[idx] = d
            logits[idx] = base_scores[idx] + d

        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)

        values = self.value_head(s, hook_ids)
        return logits, deltas, values

    def value(self, s: torch.Tensor, hook_ids: torch.Tensor) -> torch.Tensor:
        return self.value_head(s, hook_ids)

    def value_loss(
        self,
        s: torch.Tensor,
        hook_ids: torch.Tensor,
        targets: torch.Tensor,
        huber_beta: float = 1.0,
    ) -> torch.Tensor:
        return self.value_head.loss(s, hook_ids, targets, huber_beta=huber_beta)

    def actor_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.beta]
        params.extend(self.s_fc1.parameters())
        params.extend(self.s_fc2.parameters())
        for hook in self.hooks:
            params.extend(hook.parameters())
        if self.strat_proj is not None:
            params.extend(self.strat_proj.parameters())
        return params

    def critic_parameters(self) -> List[nn.Parameter]:
        return list(self.value_head.parameters())

    def actor_param_count(self) -> int:
        return expected_num_floats(self.num_hooks, self.d_s, self.d_c, self.d_h, self.d_p, self.d_strat)

    # -----------------------------------------------------------------------
    # Binary .cvnn Export / Import (TMNN v3 with v1/v2 backwards compatibility)
    # -----------------------------------------------------------------------
    def pack_actor_weights(self) -> np.ndarray:
        parts: List[np.ndarray] = [
            self.beta.detach().cpu().numpy().astype(np.float32).ravel(),
            self.s_fc1.weight.detach().cpu().numpy().astype(np.float32).ravel(),
            self.s_fc1.bias.detach().cpu().numpy().astype(np.float32).ravel(),
            self.s_fc2.weight.detach().cpu().numpy().astype(np.float32).ravel(),
            self.s_fc2.bias.detach().cpu().numpy().astype(np.float32).ravel(),
        ]
        for h in range(self.num_hooks):
            head: TacticalHookHead = self.hooks[h]  # type: ignore[assignment]
            parts.extend([
                head.cand_proj.weight.detach().cpu().numpy().astype(np.float32).ravel(),
                head.cand_proj.bias.detach().cpu().numpy().astype(np.float32).ravel(),
                head.pair_proj.weight.detach().cpu().numpy().astype(np.float32).ravel(),
                head.pair_proj.bias.detach().cpu().numpy().astype(np.float32).ravel(),
                head.out_proj.weight.detach().cpu().numpy().astype(np.float32).ravel(),
                head.out_proj.bias.detach().cpu().numpy().astype(np.float32).ravel(),
            ])
        if self.strat_proj is not None:
            parts.append(self.strat_proj.weight.detach().cpu().numpy().astype(np.float32).ravel())
        flat = np.concatenate(parts).astype(np.float32, copy=False)
        exp = self.actor_param_count()
        assert flat.size == exp, f"Packed float count {flat.size} != expected {exp}"
        return flat

    def unpack_actor_weights(
        self,
        flat: np.ndarray,
        src_num_hooks: Optional[int] = None,
        src_d_strat: Optional[int] = None,
        warm_start_beta: float = 0.0,
    ) -> None:
        flat = np.asarray(flat, dtype=np.float32).ravel()
        if src_num_hooks is None:
            exp_self = self.actor_param_count()
            exp_self_nostrat = expected_num_floats(self.num_hooks, self.d_s, self.d_c, self.d_h, self.d_p, 0)
            exp_v2 = expected_num_floats(NUM_HOOKS_V2, self.d_s, self.d_c, self.d_h, self.d_p, 0)
            exp_v1 = expected_num_floats(NUM_HOOKS_V1, self.d_s, self.d_c, self.d_h, self.d_p, 0)
            if flat.size == exp_self:
                src_hooks = self.num_hooks
                src_strat = self.d_strat
            elif self.d_strat > 0 and flat.size == exp_self_nostrat:
                src_hooks = self.num_hooks
                src_strat = 0
            elif self.num_hooks >= NUM_HOOKS_V2 and flat.size == exp_v2:
                src_hooks = NUM_HOOKS_V2
                src_strat = 0
            elif self.num_hooks >= NUM_HOOKS_V1 and flat.size == exp_v1:
                src_hooks = NUM_HOOKS_V1
                src_strat = 0
            else:
                raise ValueError(
                    f"Expected {exp_self} (or no-strat {exp_self_nostrat} / v2 {exp_v2} / v1 {exp_v1}) floats, got {flat.size}"
                )
        else:
            src_hooks = int(src_num_hooks)
            src_strat = 0 if src_d_strat is None else int(src_d_strat)
            if not (1 <= src_hooks <= self.num_hooks):
                raise ValueError(f"src_num_hooks={src_hooks} out of range for model num_hooks={self.num_hooks}")
            if src_strat not in (0, self.d_strat):
                raise ValueError(f"src_d_strat={src_strat} incompatible with model d_strat={self.d_strat}")
            exp_src = expected_num_floats(src_hooks, self.d_s, self.d_c, self.d_h, self.d_p, src_strat)
            if flat.size != exp_src:
                raise ValueError(f"Expected {exp_src} floats for {src_hooks} hooks / d_strat={src_strat}, got {flat.size}")

        pos = 0
        dev = self.beta.device
        dt = self.beta.dtype

        def take(shape: Tuple[int, ...]) -> torch.Tensor:
            nonlocal pos
            n = int(np.prod(shape))
            chunk = flat[pos : pos + n].reshape(shape)
            pos += n
            return torch.from_numpy(chunk.copy()).to(device=dev, dtype=dt)

        with torch.no_grad():
            beta_src = take((src_hooks,))
            self.beta[:src_hooks].copy_(beta_src)
            if src_hooks < self.num_hooks:
                self.beta[src_hooks:].fill_(float(warm_start_beta))
            self.s_fc1.weight.copy_(take((self.d_h, self.d_s)))
            self.s_fc1.bias.copy_(take((self.d_h,)))
            self.s_fc2.weight.copy_(take((self.d_h, self.d_h)))
            self.s_fc2.bias.copy_(take((self.d_h,)))
            for h in range(src_hooks):
                head: TacticalHookHead = self.hooks[h]  # type: ignore[assignment]
                head.cand_proj.weight.copy_(take((self.d_h, self.d_c)))
                head.cand_proj.bias.copy_(take((self.d_h,)))
                head.pair_proj.weight.copy_(take((self.d_p, 3 * self.d_h)))
                head.pair_proj.bias.copy_(take((self.d_p,)))
                head.out_proj.weight.copy_(take((1, self.d_p)))
                head.out_proj.bias.copy_(take((1,)))
            for h in range(src_hooks, self.num_hooks):
                head_new: TacticalHookHead = self.hooks[h]  # type: ignore[assignment]
                if float(warm_start_beta) == 0.0:
                    for p in head_new.parameters():
                        p.zero_()
                else:
                    head_new.reset_parameters()
            if self.strat_proj is not None:
                if src_strat > 0:
                    self.strat_proj.weight.copy_(take((self.d_h, src_strat)))
                else:
                    self.strat_proj.weight.zero_()
        assert pos == flat.size

    def serialize_cvnn_bytes(self, version: Optional[int] = None) -> bytes:
        if version is None:
            if self.num_hooks == NUM_HOOKS_V1 and self.d_strat == 0:
                ver = TMNN_VERSION_V1
            elif self.num_hooks == NUM_HOOKS_V2 and self.d_strat == 0:
                ver = TMNN_VERSION_V2
            else:
                ver = TMNN_VERSION_V3
        else:
            ver = int(version)
        hdr = HEADER_STRUCT.pack(
            TMNN_MAGIC,
            ver,
            self.num_hooks,
            self.d_s,
            self.d_c,
            self.d_h,
            self.d_p,
            self.d_strat,
        )
        flat = self.pack_actor_weights()
        return hdr + flat.astype("<f4").tobytes()

    def export_cvnn(self, path: Union[str, Path], version: Optional[int] = None) -> int:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.serialize_cvnn_bytes(version=version)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with open(tmp_path, "wb") as f:
            f.write(payload)
        os.replace(tmp_path, out_path)
        return len(payload)

    @classmethod
    def load_cvnn(
        cls,
        path: Union[str, Path],
        use_hl_gauss: bool = False,
        target_num_hooks: Optional[int] = None,
        target_d_strat: Optional[int] = None,
        warm_start_beta: float = 0.0,
    ) -> "TacticalMicroNet":
        data = Path(path).read_bytes()
        if len(data) < HEADER_STRUCT.size:
            raise ValueError(f"File too small for TMNN header: {len(data)} bytes")
        magic, version, num_hooks, d_s, d_c, d_h, d_p, d_strat = HEADER_STRUCT.unpack_from(data, 0)
        if magic != TMNN_MAGIC:
            raise ValueError(f"Bad TMNN magic: 0x{magic:08X} != 0x{TMNN_MAGIC:08X}")
        if version not in (TMNN_VERSION_V1, TMNN_VERSION_V2, TMNN_VERSION_V3):
            raise ValueError(f"Unsupported TMNN version: {version}")
        if num_hooks < 1:
            raise ValueError(f"Invalid TMNN num_hooks: {num_hooks}")
        if d_strat not in (0, D_STRAT):
            raise ValueError(f"Unsupported TMNN d_strat: {d_strat}")
        if version in (TMNN_VERSION_V1, TMNN_VERSION_V2) and d_strat != 0:
            raise ValueError(f"TMNN v{version} must have d_strat=0, got {d_strat}")
        exp_bytes = expected_cvnn_bytes(num_hooks, d_s, d_c, d_h, d_p, d_strat)
        if len(data) != exp_bytes:
            raise ValueError(f"Unexpected TMNN file size: {len(data)} != {exp_bytes}")
        out_hooks = NUM_HOOKS if target_num_hooks is None else int(target_num_hooks)
        if out_hooks < num_hooks:
            out_hooks = num_hooks
        out_d_strat = D_STRAT if target_d_strat is None else int(target_d_strat)
        if out_d_strat < d_strat:
            out_d_strat = d_strat
        net = cls(
            num_hooks=out_hooks,
            d_s=d_s,
            d_c=d_c,
            d_h=d_h,
            d_p=d_p,
            use_hl_gauss=use_hl_gauss,
            d_strat=out_d_strat,
        )
        flat = np.frombuffer(data, dtype="<f4", offset=HEADER_STRUCT.size)
        if not np.all(np.isfinite(flat)):
            raise ValueError("Non-finite weights found in TMNN file")
        net.unpack_actor_weights(
            flat,
            src_num_hooks=num_hooks,
            src_d_strat=d_strat,
            warm_start_beta=warm_start_beta,
        )
        return net


TacticalPolicyNet = TacticalMicroNet


def load_tactical_cvnn(
    path: Union[str, Path],
    model: Optional[TacticalMicroNet] = None,
    use_hl_gauss: bool = False,
    target_num_hooks: Optional[int] = None,
    target_d_strat: Optional[int] = None,
    warm_start_beta: float = 0.0,
) -> TacticalMicroNet:
    """Load a TMNN v1 (3-hook), v2 (4-hook, 102,080 B), or v3 (5-hook + optional W_strat) `.cvnn` file."""
    if model is None:
        return TacticalMicroNet.load_cvnn(
            path,
            use_hl_gauss=use_hl_gauss,
            target_num_hooks=target_num_hooks,
            target_d_strat=target_d_strat,
            warm_start_beta=warm_start_beta,
        )
    data = Path(path).read_bytes()
    if len(data) < HEADER_STRUCT.size:
        raise ValueError(f"File too small for TMNN header: {len(data)} bytes")
    magic, version, num_hooks, d_s, d_c, d_h, d_p, d_strat = HEADER_STRUCT.unpack_from(data, 0)
    if magic != TMNN_MAGIC:
        raise ValueError(f"Bad TMNN magic: 0x{magic:08X} != 0x{TMNN_MAGIC:08X}")
    if version not in (TMNN_VERSION_V1, TMNN_VERSION_V2, TMNN_VERSION_V3):
        raise ValueError(f"Unsupported TMNN version: {version}")
    if (d_s, d_c, d_h, d_p) != (model.d_s, model.d_c, model.d_h, model.d_p):
        raise ValueError(
            f"TMNN dim mismatch: file ({d_s},{d_c},{d_h},{d_p}) != model ({model.d_s},{model.d_c},{model.d_h},{model.d_p})"
        )
    if num_hooks < 1 or num_hooks > model.num_hooks:
        raise ValueError(f"TMNN file num_hooks={num_hooks} incompatible with model num_hooks={model.num_hooks}")
    if d_strat not in (0, model.d_strat):
        raise ValueError(f"TMNN file d_strat={d_strat} incompatible with model d_strat={model.d_strat}")
    exp_bytes = expected_cvnn_bytes(num_hooks, d_s, d_c, d_h, d_p, d_strat)
    if len(data) != exp_bytes:
        raise ValueError(f"Unexpected TMNN file size: {len(data)} != {exp_bytes}")
    flat = np.frombuffer(data, dtype="<f4", offset=HEADER_STRUCT.size)
    if not np.all(np.isfinite(flat)):
        raise ValueError("Non-finite weights found in TMNN file")
    model.unpack_actor_weights(
        flat,
        src_num_hooks=num_hooks,
        src_d_strat=d_strat,
        warm_start_beta=warm_start_beta,
    )
    return model


# ---------------------------------------------------------------------------
# TTR1 / TTR2 Trajectory Binary Codec
# ---------------------------------------------------------------------------
@dataclass
class TacticalTrajRecord:
    turn: int
    player_id: int
    domain_flags: int
    hook_id: int
    chosen_idx: int
    temp: float
    log_prob: float
    s: np.ndarray            # [D_S] float32
    outcome: np.ndarray      # [D_OUTCOME] float32
    base_scores: np.ndarray  # [num_cands] float32
    cands: np.ndarray        # [num_cands, D_C] float32
    strat_m: Optional[np.ndarray] = None  # [D_STRAT] float32 (TTR2 only)


def write_ttr1(path: Union[str, Path], records: Sequence[TacticalTrajRecord]) -> int:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_path, "wb") as f:
        for rec in records:
            num_cands = int(rec.cands.shape[0])
            has_strat = rec.strat_m is not None
            hdr = TRAJ_HEADER_STRUCT.pack(
                TTR2_MAGIC if has_strat else TTR1_MAGIC,
                int(rec.turn) & 0xFFFF,
                int(rec.player_id) & 0xFF,
                int(rec.domain_flags) & 0xFF,
                int(rec.hook_id) & 0xFF,
                num_cands & 0xFF,
                int(rec.chosen_idx) & 0xFF,
                0,
                float(rec.temp),
                float(rec.log_prob),
            )
            f.write(hdr)
            f.write(np.asarray(rec.s, dtype="<f4").reshape(D_S).tobytes())
            f.write(np.asarray(rec.outcome, dtype="<f4").reshape(D_OUTCOME).tobytes())
            if has_strat:
                f.write(np.asarray(rec.strat_m, dtype="<f4").reshape(D_STRAT).tobytes())
            f.write(np.asarray(rec.base_scores, dtype="<f4").reshape(num_cands).tobytes())
            f.write(np.asarray(rec.cands, dtype="<f4").reshape(num_cands, D_C).tobytes())
            written += 1
    return written


def write_ttr2(path: Union[str, Path], records: Sequence[TacticalTrajRecord]) -> int:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    zero_m = np.zeros(D_STRAT, dtype="<f4")
    with open(out_path, "wb") as f:
        for rec in records:
            num_cands = int(rec.cands.shape[0])
            hdr = TRAJ_HEADER_STRUCT.pack(
                TTR2_MAGIC,
                int(rec.turn) & 0xFFFF,
                int(rec.player_id) & 0xFF,
                int(rec.domain_flags) & 0xFF,
                int(rec.hook_id) & 0xFF,
                num_cands & 0xFF,
                int(rec.chosen_idx) & 0xFF,
                0,
                float(rec.temp),
                float(rec.log_prob),
            )
            f.write(hdr)
            f.write(np.asarray(rec.s, dtype="<f4").reshape(D_S).tobytes())
            f.write(np.asarray(rec.outcome, dtype="<f4").reshape(D_OUTCOME).tobytes())
            m_arr = zero_m if rec.strat_m is None else np.asarray(rec.strat_m, dtype="<f4").reshape(D_STRAT)
            f.write(m_arr.tobytes())
            f.write(np.asarray(rec.base_scores, dtype="<f4").reshape(num_cands).tobytes())
            f.write(np.asarray(rec.cands, dtype="<f4").reshape(num_cands, D_C).tobytes())
            written += 1
    return written


def load_ttr1_bytes(data: Union[bytes, bytearray, memoryview]) -> List[TacticalTrajRecord]:
    """Decode both TTR1 and TTR2 tactical trajectory streams seamlessly."""
    mv = memoryview(data)
    records: List[TacticalTrajRecord] = []
    off = 0
    total = len(mv)
    while off + TRAJ_HEADER_STRUCT.size <= total:
        magic, turn, pid, dom_flags, hook_id, num_cands, chosen_idx, _res, temp, log_prob = (
            TRAJ_HEADER_STRUCT.unpack_from(mv, off)
        )
        if magic not in (TTR1_MAGIC, TTR2_MAGIC):
            raise ValueError(f"Bad TTR1/TTR2 magic at byte {off}: 0x{magic:08X}")
        if num_cands <= 0 or num_cands > MAX_CANDS:
            raise ValueError(f"Invalid num_cands={num_cands} at byte {off}")
        has_strat = (magic == TTR2_MAGIC)
        off += TRAJ_HEADER_STRUCT.size
        n_floats = D_S + D_OUTCOME + (D_STRAT if has_strat else 0) + num_cands + num_cands * D_C
        byte_len = n_floats * 4
        if off + byte_len > total:
            break  # Gracefully stop on truncated trailing record
        buf = np.frombuffer(mv, dtype="<f4", count=n_floats, offset=off).copy()
        off += byte_len
        p0 = D_S
        p1 = p0 + D_OUTCOME
        if has_strat:
            p_m = p1 + D_STRAT
            strat_m = buf[p1:p_m]
            p2 = p_m + num_cands
            base_s = buf[p_m:p2]
        else:
            strat_m = None
            p2 = p1 + num_cands
            base_s = buf[p1:p2]
        records.append(
            TacticalTrajRecord(
                turn=turn,
                player_id=pid,
                domain_flags=dom_flags,
                hook_id=hook_id,
                chosen_idx=chosen_idx,
                temp=float(temp),
                log_prob=float(log_prob),
                s=buf[:p0],
                outcome=buf[p0:p1],
                base_scores=base_s,
                cands=buf[p2:].reshape(num_cands, D_C),
                strat_m=strat_m,
            )
        )
    return records


load_ttr2_bytes = load_ttr1_bytes


def load_ttr1(path: Union[str, Path]) -> List[TacticalTrajRecord]:
    return load_ttr1_bytes(Path(path).read_bytes())


load_ttr2 = load_ttr1
