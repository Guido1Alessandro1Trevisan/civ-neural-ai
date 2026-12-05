"""Civ V Neural Policy Network v3-SimBa (~1.07M actor params), CVN3 binary export/load.

Architecture (ICLR 2025 SimBa Pre-RMSNorm Residual Backbone):
  - Drop-in compatible with H0-H6 (7 hooks), D_S=48, D_C=24, D_Z=10, NUM_CIVS=48,
    MAX_CANDS=16, and CVT2 ("TRA2") trajectory format.
  - Doubled identity & memory capacity: D_CIV=16 (48-civ embedding), D_M=32 (Plan Memory GRU).
  - Pre-RMSNorm SimBa Residual State Trunk:
      [s(48), m(32), z(10), e_civ(16)] (106) -> Linear(106, 224)
      -> 3x SimBaBlock: x = x + W2(SiLU(W1(RMSNorm(x)))) with bottleneck D_FF=336 (1.5x D_H)
      -> Final RMSNorm(x) -> 10D Personality FiLM modulation: (1 + tanh(g(z))) * h_norm + b(z)
  - State-Conditioned Cross-Candidate Self-Attention (4 heads, ATTN_DIM=64, float32 softmax,
    ReZero gamma_attn=0.0): Q and K conditioned on lightweight projections of h_s.
  - 7 Branchless Per-Hook Pairwise Heads (D_P=96):
      h_c = SiLU(RMSNorm(cand_proj(c))) -> StateConditionedAttention ->
      [h_s, h_c, h_s * h_c] -> pair_proj(3*D_H, D_P) -> SiLU -> out_proj(D_P, 1)
      logits = (base_scores - max_base) + clamp(beta[h], 0.5, 3.0) * delta
  - Training-only Decoupled SimBa HL-Gauss Distributional Value Head (K=51 atoms, D_V=256)
    taking detached (s, m, z, e_civ, hook_onehot) -> zero critic gradient leakage into actor.
  - Training-only Dense Multi-Horizon Auxiliary Head on (h_s, m) -> rich trunk gradients at
    zero inference cost (NOT exported to .cvnn).
  - Binary Format CVN3 (magic=0x334E5643 "CVN3", version=3, 64-byte header + contiguous f32).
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
# Binary Contract v3 Constants (CVN3)
# ---------------------------------------------------------------------------
CVNN_V3_MAGIC = 0x334E5643    # "CVN3" (little-endian)
CVNN_V3_VERSION = 3
CVTRAJ_MAGIC = 0x54524132     # "TRA2" (little-endian, shared with CVT2)

NUM_HOOKS = 7
NUM_HOOKS_W13 = 8
MAX_HOOKS = 8
HOOK_CITY_PROD = 0
HOOK_TECH = 1
HOOK_POLICY = 2
HOOK_MILITARY_NAVAL_OP = 3
HOOK_WAR_DEC_PEACE = 4
HOOK_SETTLE = 5
HOOK_TACTICAL_TEMPO = 6
HOOK_PEACE_TREATY = 7
HOOK_NAMES = (
    "CITY_PROD",
    "TECH",
    "POLICY",
    "MILITARY_NAVAL_OP",
    "WAR_DEC_PEACE",
    "SETTLE",
    "TACTICAL_TEMPO",
)
HOOK_NAMES_W13 = HOOK_NAMES + ("PEACE_TREATY",)

NUM_CIVS = 48
D_CIV = 16
D_Z = 10
D_M = 32
TRAJ_D_M = 16       # CVT2 trajectory record stores m[0:16]; learner unrolls full D_M=32
D_S_EMPIRE = 36     # First 36 empire + civ-trait/UU-power-spike dims of s
D_S = 48
D_C = 24
D_SCENARIO_CTX = 4  # Training-only critic scenario context: [is_boss_raid, is_3v3_hard, start_era_norm, max_turns_norm]
D_H = 224
D_FF = 336          # 1.5x D_H bottleneck expansion -> ~1.07M actor params, < 0.5 ms C++ latency
NUM_BLOCKS = 3
D_P = 96
ATTN_HEADS = 4
ATTN_DIM = 64
MAX_CANDS = 16

D_IN_M = D_S_EMPIRE + D_Z + D_CIV + D_M     # 36 + 10 + 16 + 32 = 94
D_IN_S = D_S + D_M + D_Z + D_CIV            # 48 + 32 + 10 + 16 = 106

BETA_MIN = 0.5
BETA_MAX = 3.0
RMS_EPS = 1e-5

Z_DIMS_V3 = (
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

# 64-byte little-endian header: 16 x uint32
# (magic, version, num_hooks, num_civs, d_civ, d_z, d_m, d_s, d_c,
#  d_h, d_ff, num_blocks, d_p, attn_heads, attn_dim, reserved)
HEADER_STRUCT_V3 = struct.Struct("<16I")
assert HEADER_STRUCT_V3.size == 64

# ---------------------------------------------------------------------------
# 10 Canonical Human-Like Leader Archetypes (L1-normalized, len == D_Z == 10)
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


def sample_archetype_z_v3(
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


def sample_ubcl_z_v3(
    archetype: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
    archetype_prob: float = 0.50,
    concentration: float = 24.0,
) -> np.ndarray:
    """UBCL continuous 10D simplex sampler: 50% jittered archetype + 50% uniform simplex."""
    gen = rng if rng is not None else np.random.default_rng()
    if float(gen.random()) < float(archetype_prob):
        _, z = sample_archetype_z_v3(archetype=archetype, concentration=concentration, rng=gen)
        return z
    z = gen.dirichlet(np.ones(D_Z, dtype=np.float64)).astype(np.float32)
    z /= max(float(z.sum()), 1e-8)
    return z


def format_z_env_v3(z: np.ndarray) -> str:
    """Format a 10D personality vector `z` as comma-separated floats for CIV5_NN_Z."""
    arr = np.asarray(z, dtype=np.float32).reshape(D_Z)
    return ",".join(f"{float(v):.4f}" for v in arr)


# ---------------------------------------------------------------------------
# Core Building Blocks: RMSNorm & SimBa Pre-RMSNorm Residual Block (ICLR 2025)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Exact RMSNorm matching C++14 inference: (x / sqrt(mean(x^2) + eps)) * weight."""

    def __init__(self, dim: int, eps: float = RMS_EPS) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            if hasattr(F, "rms_norm"):
                return F.rms_norm(x.float(), (self.dim,), self.weight.float(), self.eps).to(x.dtype)
            rms = torch.sqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return ((x.float() / rms) * self.weight.float()).to(x.dtype)


class SimBaBlock(nn.Module):
    """ICLR 2025 SimBa Pre-RMSNorm residual MLP block: x = x + W2(SiLU(W1(RMSNorm(x))))."""

    def __init__(self, dim: int, hidden_dim: int, residual_gain: float = 0.5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.rms = RMSNorm(self.dim)
        self.fc1 = nn.Linear(self.dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.dim)

        nn.init.kaiming_uniform_(self.fc1.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=float(residual_gain))
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.rms(x)
        h = F.silu(self.fc1(h))
        return x + self.fc2(h)


# ---------------------------------------------------------------------------
# HL-Gauss Distributional Value Helpers (Farebrother et al., ICML 2024)
# ---------------------------------------------------------------------------
def hl_gauss_targets(
    y: torch.Tensor,
    supports: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Project scalar targets `y` ([B]) onto `K` uniform bin centers `supports` ([K])."""
    y_f = y.float()
    sup = supports.to(device=y_f.device, dtype=torch.float32)
    k = int(sup.numel())
    if k < 2:
        return torch.ones((*y_f.shape, max(k, 1)), device=y_f.device, dtype=torch.float32)
    bw = (sup[-1] - sup[0]) / float(k - 1)
    edges = torch.cat([sup - 0.5 * bw, sup[-1:] + 0.5 * bw], dim=0)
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
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        target_probs = hl_gauss_targets(y, supports, sigma)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()


def hl_gauss_cvar(
    logits: torch.Tensor,
    supports: torch.Tensor,
    q: float = 0.25,
) -> torch.Tensor:
    """Compute exact lower-tail CVaR_q from categorical HL-Gauss `logits` ([..., K]).

    For ascending atom centers `z_0 < ... < z_{K-1}` and softmax probabilities `p`:
      CVaR_q(Z) = (1 / q) * integral_0^q F_Z^{-1}(u) du
                = sum_k clamp(q - cdf_prev_k, 0, p_k) * z_k / sum_k clamp(q - cdf_prev_k, 0, p_k)
    Guarantees `z_0 <= CVaR_q(Z) <= E[Z]` for all `q in (0, 1]`, with exact equality
    `CVaR_1(Z) == E[Z]`.
    """
    q_val = float(q)
    if not (0.0 < q_val <= 1.0):
        raise ValueError(f"CVaR quantile q must be in (0, 1], got {q}")
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        probs = F.softmax(logits.float(), dim=-1)
        sup = supports.to(device=logits.device, dtype=torch.float32)
        cdf = torch.cumsum(probs, dim=-1)
        cdf_prev = cdf - probs
        tail_mass = (q_val - cdf_prev).clamp(min=0.0).minimum(probs)
        denom = tail_mass.sum(dim=-1).clamp(min=1e-8)
        return (tail_mass * sup).sum(dim=-1) / denom


class _HLCvarMethod:
    """Descriptor allowing both `vh.hl_cvar(logits, q=0.25)` and `SimBaValueHeadV3.hl_cvar(logits, q=0.25)`."""

    def __get__(self, obj: Optional["SimBaValueHeadV3"], objtype=None):
        if obj is None:
            def _static_hl_cvar(
                logits: torch.Tensor,
                q: float = 0.25,
                supports: Optional[torch.Tensor] = None,
                hl_range: Tuple[float, float] = (-1.5, 1.5),
            ) -> torch.Tensor:
                if supports is None:
                    k = int(logits.shape[-1])
                    edges = torch.linspace(
                        float(hl_range[0]),
                        float(hl_range[1]),
                        k + 1,
                        device=logits.device,
                        dtype=torch.float32,
                    )
                    supports = 0.5 * (edges[:-1] + edges[1:])
                return hl_gauss_cvar(logits, supports, q=q)

            return _static_hl_cvar

        def _bound_hl_cvar(
            logits: torch.Tensor,
            q: float = 0.25,
            supports: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if supports is None:
                if not obj.use_hl_gauss:
                    raise RuntimeError("hl_cvar called on scalar SimBaValueHeadV3 without explicit supports")
                supports = obj.win_supports
            return hl_gauss_cvar(logits, supports, q=q)

        return _bound_hl_cvar


# ---------------------------------------------------------------------------
# Training-Only Decoupled SimBa HL-Gauss Value Head (NOT exported to .cvnn)
# ---------------------------------------------------------------------------
class SimBaValueHeadV3(nn.Module):
    """Training-only decoupled SimBa Pre-RMSNorm HL-Gauss Distributional Value Head.

    Takes concat(s, m_detached, z, e_civ_detached, hook_onehot) so noisy critic
    gradients NEVER leak into any actor parameter. Default: K=51 HL-Gauss atoms,
    SimBa Pre-RMSNorm critic trunk with D_V=256 and 2 residual blocks.
    """

    def __init__(
        self,
        d_s: int = D_S,
        d_m: int = D_M,
        d_z: int = D_Z,
        d_civ: int = D_CIV,
        num_hooks: int = NUM_HOOKS,
        d_v: int = 256,
        num_blocks: int = 2,
        ff_mult: float = 2.0,
        use_hl_gauss: bool = True,
        hl_num_bins: int = 51,
        hl_win_range: Tuple[float, float] = (-1.5, 1.5),
        hl_shape_range: Tuple[float, float] = (-1.5, 1.5),
        hl_sigma_ratio: float = 0.75,
        d_scenario_ctx: int = D_SCENARIO_CTX,
        num_rank_classes: int = 0,
    ) -> None:
        super().__init__()
        self.d_s = int(d_s)
        self.d_m = int(d_m)
        self.d_z = int(d_z)
        self.d_civ = int(d_civ)
        self.num_hooks = int(num_hooks)
        self.d_v = int(d_v)
        self.d_scenario_ctx = int(d_scenario_ctx)
        self.use_hl_gauss = bool(use_hl_gauss)
        self.hl_num_bins = int(hl_num_bins)
        self.hl_win_range = (float(hl_win_range[0]), float(hl_win_range[1]))
        self.hl_shape_range = (float(hl_shape_range[0]), float(hl_shape_range[1]))
        self.hl_sigma_ratio = float(hl_sigma_ratio)
        self.num_rank_classes = int(num_rank_classes)

        in_dim = self.d_s + self.d_m + self.d_z + self.d_civ + self.num_hooks
        ff_dim = int(round(self.d_v * float(ff_mult)))
        self.in_proj = nn.Linear(in_dim, self.d_v)
        nn.init.kaiming_uniform_(self.in_proj.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.in_proj.bias)

        # Training-only zero-initialized projection for 4-float scenario_ctx so Wave 5 .pt
        # checkpoints (without scenario_proj) load cleanly with zero shift on existing weights.
        self.scenario_proj = nn.Linear(self.d_scenario_ctx, self.d_v, bias=False)
        nn.init.zeros_(self.scenario_proj.weight)

        res_gain = 1.0 / math.sqrt(max(2.0 * float(num_blocks), 1.0))
        self.blocks = nn.ModuleList(
            [SimBaBlock(self.d_v, ff_dim, residual_gain=res_gain) for _ in range(num_blocks)]
        )
        self.final_rms = RMSNorm(self.d_v)

        out_dim = self.hl_num_bins if self.use_hl_gauss else 1
        self.v_win = nn.Linear(self.d_v, out_dim)
        self.v_shape = nn.Linear(self.d_v, out_dim)
        nn.init.orthogonal_(self.v_win.weight, gain=0.1)
        nn.init.zeros_(self.v_win.bias)
        nn.init.orthogonal_(self.v_shape.weight, gain=0.1)
        nn.init.zeros_(self.v_shape.bias)

        # Optional training-only 6-way finish-rank auxiliary critic head (0 exported bytes,
        # strict=False compatible with Wave 5/6/7 checkpoints).
        self.aux_rank_head: Optional[nn.Linear] = (
            nn.Linear(self.d_v, self.num_rank_classes) if self.num_rank_classes > 0 else None
        )
        if self.aux_rank_head is not None:
            nn.init.orthogonal_(self.aux_rank_head.weight, gain=0.1)
            nn.init.zeros_(self.aux_rank_head.bias)

        if self.use_hl_gauss:
            win_edges = torch.linspace(
                self.hl_win_range[0], self.hl_win_range[1], self.hl_num_bins + 1, dtype=torch.float32
            )
            shape_edges = torch.linspace(
                self.hl_shape_range[0], self.hl_shape_range[1], self.hl_num_bins + 1, dtype=torch.float32
            )
            self.register_buffer("win_supports", 0.5 * (win_edges[:-1] + win_edges[1:]))
            self.register_buffer("shape_supports", 0.5 * (shape_edges[:-1] + shape_edges[1:]))
            self.win_sigma = (
                self.hl_sigma_ratio
                * (self.hl_win_range[1] - self.hl_win_range[0])
                / float(self.hl_num_bins)
            )
            self.shape_sigma = (
                self.hl_sigma_ratio
                * (self.hl_shape_range[1] - self.hl_shape_range[0])
                / float(self.hl_num_bins)
            )
        else:
            self.win_sigma = 0.0
            self.shape_sigma = 0.0

    hl_cvar = _HLCvarMethod()

    def encode_trunk(
        self,
        s: torch.Tensor,
        m: torch.Tensor,
        z: torch.Tensor,
        e_civ_detached: torch.Tensor,
        hook_id: torch.Tensor,
        scenario_ctx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hook_oh = F.one_hot(hook_id.long(), num_classes=self.num_hooks).to(dtype=s.dtype)
        x = self.in_proj(torch.cat([s, m.detach(), z, e_civ_detached.detach(), hook_oh], dim=-1))
        if scenario_ctx is not None:
            x = x + self.scenario_proj(scenario_ctx.to(device=x.device, dtype=x.dtype))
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
    ):
        x = self.encode_trunk(s, m, z, e_civ_detached, hook_id, scenario_ctx=scenario_ctx)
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

    def rank_loss(
        self,
        rank_logits: torch.Tensor,
        target_rank: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-entropy loss for 6-way finish-rank supervision (0=winner .. 5=last)."""
        if self.aux_rank_head is None:
            raise RuntimeError("rank_loss called when aux_rank_head is disabled")
        with torch.amp.autocast(device_type=rank_logits.device.type, enabled=False):
            tgt = target_rank.long().clamp(0, self.num_rank_classes - 1)
            per_elem = F.cross_entropy(rank_logits.float(), tgt, reduction="none")
            if valid_mask is not None:
                vm = valid_mask.float()
                denom = vm.sum()
                return torch.where(
                    denom > 0.0,
                    (per_elem * vm).sum() / denom.clamp(min=1.0),
                    per_elem.sum() * 0.0,
                )
            return per_elem.mean()

    def hl_gauss_loss(
        self,
        win_logits: torch.Tensor,
        shape_logits: torch.Tensor,
        target_win: torch.Tensor,
        target_shape: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_hl_gauss:
            raise RuntimeError("hl_gauss_loss called on scalar SimBaValueHeadV3")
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
        scenario_ctx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v_win, v_shape, _, _ = self.forward_with_logits(
            s, m, z, e_civ_detached, hook_id, scenario_ctx=scenario_ctx
        )
        return v_win, v_shape


DecoupledValueHeadV3 = SimBaValueHeadV3


# ---------------------------------------------------------------------------
# Training-Only Dense Multi-Horizon Auxiliary Head (NOT exported to .cvnn)
# ---------------------------------------------------------------------------
class DenseAuxHeadV3(nn.Module):
    """Training-only dense multi-horizon auxiliary prediction head on (h_s, m).

    Provides dense representation gradients into the SimBa trunk, FiLM, civ_emb,
    and Plan Memory GRU during RL/distillation training at ZERO C++ inference cost.
    Predicts:
      - next_state_delta: [B, D_S_EMPIRE] next-turn / future empire feature delta
      - horizon_returns:  [B, num_horizons] multi-horizon score/yield trajectory targets
      - z_recon:          [B, D_Z] personality alignment / latent consistency
    """

    def __init__(
        self,
        d_h: int = D_H,
        d_m: int = D_M,
        d_s_empire: int = D_S_EMPIRE,
        d_z: int = D_Z,
        num_horizons: int = 3,
        horizon_dim: int = 1,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.d_in = int(d_h) + int(d_m)
        self.d_s_empire = int(d_s_empire)
        self.d_z = int(d_z)
        self.num_horizons = int(num_horizons)
        self.horizon_dim = int(horizon_dim)
        self.horizon_out_dim = self.num_horizons * self.horizon_dim

        self.in_rms = RMSNorm(self.d_in)
        self.fc = nn.Linear(self.d_in, hidden)
        self.next_state_head = nn.Linear(hidden, self.d_s_empire)
        self.horizon_head = nn.Linear(hidden, self.horizon_out_dim)
        self.z_recon_head = nn.Linear(hidden, self.d_z)

        nn.init.kaiming_uniform_(self.fc.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.fc.bias)
        for head in (self.next_state_head, self.horizon_head, self.z_recon_head):
            nn.init.orthogonal_(head.weight, gain=0.1)
            nn.init.zeros_(head.bias)

    def forward(self, h_s: torch.Tensor, m: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = F.silu(self.fc(self.in_rms(torch.cat([h_s, m], dim=-1))))
        return {
            "next_state_delta": self.next_state_head(x),
            "horizon_returns": self.horizon_head(x),
            "z_recon": self.z_recon_head(x),
        }

    def compute_loss(
        self,
        aux_out: Dict[str, torch.Tensor],
        target_state_delta: Optional[torch.Tensor] = None,
        target_horizon_returns: Optional[torch.Tensor] = None,
        target_z: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        state_delta_mask: Optional[torch.Tensor] = None,
        horizon_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute weighted Smooth-L1 auxiliary loss across available targets."""
        losses: List[torch.Tensor] = []
        if target_state_delta is not None:
            per_elem = F.smooth_l1_loss(
                aux_out["next_state_delta"].float(),
                target_state_delta.float(),
                reduction="none",
            ).mean(dim=-1)
            s_mask = state_delta_mask if state_delta_mask is not None else valid_mask
            if s_mask is not None:
                vm = s_mask.float()
                denom = vm.sum()
                losses.append(
                    torch.where(
                        denom > 0.0,
                        (per_elem * vm).sum() / denom.clamp(min=1.0),
                        per_elem.sum() * 0.0,
                    )
                )
            else:
                losses.append(per_elem.mean())
        if target_horizon_returns is not None:
            pred_h = aux_out["horizon_returns"].float()
            tgt_h = target_horizon_returns.float()
            if tgt_h.ndim == 3 and pred_h.ndim == 2:
                tgt_h = tgt_h.reshape(tgt_h.shape[0], -1)
            if pred_h.ndim == 2 and tgt_h.ndim == 2 and pred_h.shape[-1] != tgt_h.shape[-1]:
                cols = min(int(pred_h.shape[-1]), int(tgt_h.shape[-1]))
                pred_h = pred_h[:, :cols]
                tgt_h = tgt_h[:, :cols]
            per_h = F.smooth_l1_loss(pred_h, tgt_h, reduction="none")
            if horizon_mask is not None:
                hm = horizon_mask.float()
                if hm.ndim == 2 and hm.shape[-1] != per_h.shape[-1]:
                    if self.horizon_dim > 1 and hm.shape[-1] * self.horizon_dim == per_h.shape[-1]:
                        hm = hm.repeat_interleave(self.horizon_dim, dim=-1)
                    else:
                        hm = hm[:, : per_h.shape[-1]]
                denom = hm.sum()
                losses.append(
                    torch.where(
                        denom > 0.0,
                        (per_h * hm).sum() / denom.clamp(min=1.0),
                        per_h.sum() * 0.0,
                    )
                )
            elif valid_mask is not None:
                vm = valid_mask.float()
                denom = vm.sum()
                losses.append(
                    torch.where(
                        denom > 0.0,
                        (per_h.mean(dim=-1) * vm).sum() / denom.clamp(min=1.0),
                        per_h.sum() * 0.0,
                    )
                )
            else:
                losses.append(per_h.mean())
        if target_z is not None:
            losses.append(
                0.25 * F.mse_loss(aux_out["z_recon"].float(), target_z.float())
            )
        if not losses:
            return aux_out["next_state_delta"].sum() * 0.0
        return sum(losses)


# ---------------------------------------------------------------------------
# Training-Only Fair-Signal Regime Head (NOT exported to .cvnn, 0.00 ms test-time)
# ---------------------------------------------------------------------------
class RegimeHeadV3(nn.Module):
    """Training-only 2-layer MLP predicting difficulty/regime logit from fair `(h_s, m)`.

    Trained against continuous `handicap_strength in [0, 1]` (BCE-with-logits) so `plan_gru`
    and the SimBa trunk learn online Deity-vs-Prince detection from fair observations only.
    NOT exported to `.cvnn` (0 exported bytes, 0.00 ms C++ inference cost).
    """

    def __init__(self, d_h: int = D_H, d_m: int = D_M, hidden: int = 64) -> None:
        super().__init__()
        self.d_in = int(d_h) + int(d_m)
        self.hidden = int(hidden)
        self.fc1 = nn.Linear(self.d_in, self.hidden)
        self.fc2 = nn.Linear(self.hidden, 1)

        nn.init.kaiming_uniform_(self.fc1.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.1)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h_s: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h_s, m], dim=-1)
        return self.fc2(F.silu(self.fc1(x))).squeeze(-1)

    @staticmethod
    def compute_loss(
        logits: torch.Tensor,
        target_handicap_strength: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """BCE-with-logits loss against continuous `handicap_strength in [0, 1]`."""
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            per_elem = F.binary_cross_entropy_with_logits(
                logits.float(),
                target_handicap_strength.float().clamp(0.0, 1.0),
                reduction="none",
            )
            if valid_mask is not None:
                vm = valid_mask.float()
                denom = vm.sum()
                return torch.where(
                    denom > 0.0,
                    (per_elem * vm).sum() / denom.clamp(min=1.0),
                    per_elem.sum() * 0.0,
                )
            return per_elem.mean()


# ---------------------------------------------------------------------------
# Persistent Turn Plan Memory GRU (D_M=32, D_CIV=16, b_mg=-2.2 init)
# ---------------------------------------------------------------------------
class PlanMemoryGRUV3(nn.Module):
    """Single-gate GRU updating per-player 32-float Plan Memory once per turn.

    Exact contract:
      x_m = concat(s[0:36], z[10], e_civ[16], m_prev[32])  # dim = 94
      g = sigmoid(W_mg @ x_m + b_mg)                       # b_mg init -2.2 -> 15-30 turn horizon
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
        self.d_s_empire = int(d_s_empire)
        self.d_in = int(d_s_empire) + int(d_z) + int(d_civ) + int(d_m)
        self.d_m = int(d_m)

        self.gate_proj = nn.Linear(self.d_in, self.d_m)  # W_mg [D_M, 94], b_mg [D_M]
        self.cand_proj = nn.Linear(self.d_in, self.d_m)  # W_mc [D_M, 94], b_mc [D_M]

        nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.5)
        nn.init.constant_(self.gate_proj.bias, float(init_gate_bias))
        nn.init.xavier_uniform_(self.cand_proj.weight, gain=0.5)
        nn.init.zeros_(self.cand_proj.bias)

        # Non-persistent constant buffers for exact cuDNN fused GRU mapping:
        # r = sigmoid(0*u + 0*m + 30.0 + 0) == 1.0 exact in FP32 (not saved in state_dict).
        d_u = self.d_in - self.d_m
        self.register_buffer("_gru_w_ir", torch.zeros((self.d_m, d_u), dtype=torch.float32), persistent=False)
        self.register_buffer("_gru_w_hr", torch.zeros((self.d_m, self.d_m), dtype=torch.float32), persistent=False)
        self.register_buffer("_gru_b_ir", torch.full((self.d_m,), 30.0, dtype=torch.float32), persistent=False)
        self.register_buffer("_gru_b_hh", torch.zeros((3 * self.d_m,), dtype=torch.float32), persistent=False)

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

    def unroll_sequence_fused(
        self,
        u_seq: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor] = None,
        max_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Exact FP32 fused cuDNN persistent GRU unroll via `torch._VF.gru` (+ `pack_padded_sequence`).

        Maps single-gate PlanMemoryGRUV3:
          g = sigmoid(W_g [u, m] + b_g), cand = tanh(W_c [u, m] + b_c), m_new = (1-g)*m + g*cand
        onto standard PyTorch GRU (r, z, n):
          r = sigmoid(+30.0) == 1.0 (exact FP32), z = 1 - g = sigmoid(-W_gu u - W_gm m - b_g),
          n = cand = tanh(W_cu u + W_cm m + b_c), h_new = (1-z)*n + z*h == g*cand + (1-g)*m.
        """
        dev = u_seq.device
        num_b, t_max, d_u = u_seq.shape
        total_len = int(max_len) if max_len is not None else t_max
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            u_f = u_seq.float()
            w_g = self.gate_proj.weight.float()
            b_g = self.gate_proj.bias.float()
            w_c = self.cand_proj.weight.float()
            b_c = self.cand_proj.bias.float()
            w_ih = torch.cat([self._gru_w_ir.float(), -w_g[:, :d_u], w_c[:, :d_u]], dim=0).contiguous()
            w_hh = torch.cat([self._gru_w_hr.float(), -w_g[:, d_u:], w_c[:, d_u:]], dim=0).contiguous()
            b_ih = torch.cat([self._gru_b_ir.float(), -b_g, b_c], dim=0).contiguous()
            b_hh = self._gru_b_hh.float().clone().contiguous()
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
                        d_u,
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
                    out_packed, batch_first=True, total_length=total_len
                )
                return m_grid
            m_grid, _ = torch._VF.gru(
                u_f,
                hx,
                flat_weights,
                True,
                1,
                0.0,
                self.training,
                False,
                True,
            )
            return m_grid

    def unroll_sequence_loop(
        self,
        u_seq: torch.Tensor,
        valid_mask: torch.Tensor,
        min_len: int,
    ) -> torch.Tensor:
        """Exact FP32 batched loop unroll (used on CPU/MPS and as parity reference)."""
        dev = u_seq.device
        num_b, max_len, d_u = u_seq.shape
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            u_f = u_seq.float()
            w_g = self.gate_proj.weight.float()
            b_g = self.gate_proj.bias.float()
            w_c = self.cand_proj.weight.float()
            b_c = self.cand_proj.bias.float()
            w_u = torch.cat([w_g[:, :d_u], w_c[:, :d_u]], dim=0)
            w_m = torch.cat([w_g[:, d_u:], w_c[:, d_u:]], dim=0)
            b_both = torch.cat([b_g, b_c], dim=0)
            u_proj = F.linear(u_f, w_u, b_both)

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


# ---------------------------------------------------------------------------
# State-Conditioned Cross-Candidate Self-Attention (4 heads, ATTN_DIM=64, ReZero)
# ---------------------------------------------------------------------------
class StateConditionedCrossCandidateAttention(nn.Module):
    """Pre-RMSNorm multi-head cross-candidate self-attention with state-conditioned Q/K & ReZero.

    State conditioning:
      s_q = W_sq @ h_s  ([B, ATTN_DIM])
      s_k = W_sk @ h_s  ([B, ATTN_DIM])
      q_i = W_q @ h_norm_i + s_q
      k_j = W_k @ h_norm_j + s_k
      v_j = W_v @ h_norm_j
    Float32 scaled dot-product softmax + output projection + ReZero residual `gamma_attn`.
    """

    def __init__(
        self,
        d_h: int = D_H,
        attn_heads: int = ATTN_HEADS,
        attn_dim: int = ATTN_DIM,
        init_gamma_attn: float = 0.05,
    ) -> None:
        super().__init__()
        if attn_dim % attn_heads != 0:
            raise ValueError(f"attn_dim ({attn_dim}) must be divisible by attn_heads ({attn_heads})")
        self.d_h = int(d_h)
        self.attn_heads = int(attn_heads)
        self.attn_dim = int(attn_dim)
        self.d_head = self.attn_dim // self.attn_heads
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        self.attn_rms = nn.Parameter(torch.ones(self.d_h, dtype=torch.float32))
        self.q_proj = nn.Linear(self.d_h, self.attn_dim, bias=False)        # W_q  [ATTN_DIM, D_H]
        self.k_proj = nn.Linear(self.d_h, self.attn_dim, bias=False)        # W_k  [ATTN_DIM, D_H]
        self.v_proj = nn.Linear(self.d_h, self.attn_dim, bias=False)        # W_v  [ATTN_DIM, D_H]
        self.state_q_proj = nn.Linear(self.d_h, self.attn_dim, bias=False)  # W_sq [ATTN_DIM, D_H]
        self.state_k_proj = nn.Linear(self.d_h, self.attn_dim, bias=False)  # W_sk [ATTN_DIM, D_H]
        self.o_proj = nn.Linear(self.attn_dim, self.d_h, bias=False)        # W_o  [D_H, ATTN_DIM]
        self.gamma_attn = nn.Parameter(torch.full((1,), float(init_gamma_attn), dtype=torch.float32))

        for proj in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.state_q_proj,
            self.state_k_proj,
            self.o_proj,
        ):
            nn.init.xavier_uniform_(proj.weight, gain=0.5)

    def bump_gamma_attn(self, min_abs: float = 0.05) -> float:
        """Nudge ReZero `gamma_attn` out of the near-zero saddle point while preserving sign."""
        thr = abs(float(min_abs))
        with torch.no_grad():
            cur = float(self.gamma_attn[0].item())
            if abs(cur) < thr:
                new_val = -thr if cur < 0.0 else thr
                self.gamma_attn.fill_(new_val)
                return new_val
            return cur

    def forward(
        self,
        h_c: torch.Tensor,
        h_s: torch.Tensor,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            h_c:       [B, K, D_H]
            h_s:       [B, D_H]
            cand_mask: [B, K] bool (True for valid candidates)
        Returns:
            h_c_out:   [B, K, D_H]
        """
        bsz, num_k, _ = h_c.shape
        with torch.amp.autocast(device_type=h_c.device.type, enabled=False):
            if hasattr(F, "rms_norm"):
                h_norm = F.rms_norm(h_c.float(), (self.d_h,), self.attn_rms.float(), RMS_EPS).to(h_c.dtype)
            else:
                rms = torch.sqrt(h_c.float().pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
                h_norm = ((h_c.float() / rms) * self.attn_rms.float()).to(h_c.dtype)

        s_q = self.state_q_proj(h_s).unsqueeze(1)  # [B, 1, ATTN_DIM]
        s_k = self.state_k_proj(h_s).unsqueeze(1)  # [B, 1, ATTN_DIM]

        q = (self.q_proj(h_norm) + s_q).view(bsz, num_k, self.attn_heads, self.d_head).transpose(1, 2)
        k = (self.k_proj(h_norm) + s_k).view(bsz, num_k, self.attn_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h_norm).view(bsz, num_k, self.attn_heads, self.d_head).transpose(1, 2)

        with torch.amp.autocast(device_type=h_c.device.type, enabled=False):
            if cand_mask is not None:
                # Boolean mask avoids [B, 1, 1, K] float32 alloc; guard any all-False row against softmax(-inf)=NaN
                safe_mask = cand_mask | (~cand_mask.any(dim=-1, keepdim=True))
                attn_mask = safe_mask[:, None, None, :]
            else:
                attn_mask = None
            ctx = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=attn_mask, scale=self.scale
            ).to(v.dtype)  # [B, H, K, d_head]
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, num_k, self.attn_dim)
        out = self.o_proj(ctx)  # [B, K, D_H]
        return h_c + self.gamma_attn[0] * out


# ---------------------------------------------------------------------------
# Per-Hook Pairwise Candidate Scorer (RMSNorm + State-Conditioned Attn + D_P=96)
# ---------------------------------------------------------------------------
class HookHeadV3(nn.Module):
    """Per-hook candidate scorer: SiLU(RMSNorm(cand_proj(c))) -> Attn -> Pairwise MLP."""

    def __init__(self, d_c: int = D_C, d_h: int = D_H, d_p: int = D_P) -> None:
        super().__init__()
        self.cand_proj = nn.Linear(d_c, d_h)      # W_c [D_H, D_C], b_c [D_H]
        self.cand_rms = RMSNorm(d_h)              # cand_rms [D_H]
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
        shared_attn: StateConditionedCrossCandidateAttention,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            h_s:         [B, D_H]
            cands:       [B, K, D_C]
            shared_attn: StateConditionedCrossCandidateAttention
            cand_mask:   [B, K] bool
        Returns:
            delta:       [B, K]
        """
        h_c = F.silu(self.cand_rms(self.cand_proj(cands)))             # [B, K, D_H]
        h_c_att = shared_attn(h_c, h_s, cand_mask=cand_mask)           # [B, K, D_H]
        d_h = h_s.shape[-1]
        w_p = self.pair_proj.weight                                    # [D_P, 3*D_H]
        s_term = F.linear(h_s, w_p[:, :d_h], self.pair_proj.bias).unsqueeze(1)  # [B, 1, D_P]
        hc_in = torch.cat([h_c_att, h_s.unsqueeze(1) * h_c_att], dim=-1)        # [B, K, 2*D_H]
        h_p = F.silu(s_term + F.linear(hc_in, w_p[:, d_h:]))                    # [B, K, D_P]
        return self.out_proj(h_p).squeeze(-1)                          # [B, K]


# ---------------------------------------------------------------------------
# Pre-Grouped Batched Plan Memory Index Structure (Drop-in parity with v2)
# ---------------------------------------------------------------------------
@dataclass
class PlanMemoryGroup:
    """Pre-grouped batched trajectory turn indices for vectorized `unroll_plan_memory`."""

    num_steps: int
    num_traj: int
    max_len: int
    min_len: int
    step_idx: torch.Tensor
    valid_mask: torch.Tensor
    step_traj_idx: torch.Tensor
    step_turn_slot: torch.Tensor
    step_src_idx: Optional[torch.Tensor]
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


def build_hook_dispatch(
    hook_id_np: np.ndarray,
    num_hooks: int = NUM_HOOKS,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Pre-sort hook indices on CPU so sparse hook forward incurs zero GPU->CPU syncs."""
    h_arr = np.asarray(hook_id_np, dtype=np.int64)
    counts = np.bincount(h_arr, minlength=int(num_hooks)).tolist()
    order_np = np.argsort(h_arr, kind="stable").astype(np.int64, copy=False)
    inv_np = np.empty_like(order_np)
    inv_np[order_np] = np.arange(order_np.shape[0], dtype=np.int64)
    order_t = torch.from_numpy(order_np)
    inv_t = torch.from_numpy(inv_np)
    if device is not None:
        nb = (device.type == "cuda")
        order_t = order_t.to(device, non_blocking=nb)
        inv_t = inv_t.to(device, non_blocking=nb)
    return order_t, inv_t, counts


def precompute_traj_turn_slots(
    turn_np: np.ndarray,
    pidx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-trajectory local first-step offsets and turn-slot ids in pure NumPy."""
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
# Full v3-SimBa Neural Policy Network (~1.07M Actor Params)
# ---------------------------------------------------------------------------
class CivNeuralPolicyNetV3(nn.Module):
    """Civ V v3-SimBa neural policy network + decoupled SimBa HL-Gauss critic + aux head."""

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
    ) -> None:
        super().__init__()
        self.num_hooks = int(num_hooks)
        self.num_civs = int(num_civs)
        self.d_civ = int(d_civ)
        self.d_z = int(d_z)
        self.d_m = int(d_m)
        self.d_s = int(d_s)
        self.d_c = int(d_c)
        self.d_h = int(d_h)
        self.d_ff = int(d_ff)
        self.num_blocks = int(num_blocks)
        self.d_p = int(d_p)
        self.attn_heads = int(attn_heads)
        self.attn_dim = int(attn_dim)
        self.d_in_s = self.d_s + self.d_m + self.d_z + self.d_civ
        self.use_hl_gauss = bool(use_hl_gauss)

        # 1. Residual override strength per hook (clamped to [0.5, 3.0])
        init_b = float(max(BETA_MIN, min(BETA_MAX, init_beta)))
        self.beta = nn.Parameter(torch.full((self.num_hooks,), init_b, dtype=torch.float32))

        # 2. Learned per-civilization embedding (48 x 16)
        self.civ_emb = nn.Embedding(self.num_civs, self.d_civ)
        nn.init.normal_(self.civ_emb.weight, mean=0.0, std=0.05)

        # 3. Persistent Turn Plan Memory GRU (D_M=32)
        self.plan_gru = PlanMemoryGRUV3(
            d_s_empire=D_S_EMPIRE,
            d_z=self.d_z,
            d_civ=self.d_civ,
            d_m=self.d_m,
            init_gate_bias=init_gate_bias,
        )

        # 4. Pre-RMSNorm SimBa Residual State Trunk
        self.state_in = nn.Linear(self.d_in_s, self.d_h)
        nn.init.kaiming_uniform_(self.state_in.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.state_in.bias)

        res_gain = 1.0 / math.sqrt(max(2.0 * float(self.num_blocks), 1.0))
        self.state_blocks = nn.ModuleList(
            [SimBaBlock(self.d_h, self.d_ff, residual_gain=res_gain) for _ in range(self.num_blocks)]
        )
        self.final_rms = RMSNorm(self.d_h)

        # 10D Personality FiLM modulation: (1 + tanh(g(z))) * h_norm + b(z)
        self.film_proj = nn.Linear(self.d_z, 2 * self.d_h)
        nn.init.normal_(self.film_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.film_proj.bias)

        # 5. State-Conditioned Cross-Candidate Self-Attention (4 heads, ATTN_DIM=64, ReZero)
        self.cand_attn = StateConditionedCrossCandidateAttention(
            d_h=self.d_h,
            attn_heads=self.attn_heads,
            attn_dim=self.attn_dim,
            init_gamma_attn=init_gamma_attn,
        )

        # 6. Per-Hook Pairwise Candidate Heads (7 branchless heads, D_P=96)
        self.hooks = nn.ModuleList(
            [HookHeadV3(d_c=self.d_c, d_h=self.d_h, d_p=self.d_p) for _ in range(self.num_hooks)]
        )

        # 7. Training-Only Decoupled SimBa HL-Gauss Value Head (NOT exported to .cvnn)
        self.value_head = SimBaValueHeadV3(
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
        )

        # 8. Training-Only Dense Multi-Horizon Aux Head (NOT exported to .cvnn)
        self.aux_head = DenseAuxHeadV3(
            d_h=self.d_h,
            d_m=self.d_m,
            d_s_empire=D_S_EMPIRE,
            d_z=self.d_z,
            num_horizons=aux_horizons,
            horizon_dim=aux_horizon_dim,
            hidden=128,
        )

        # 9. Training-Only Fair-Signal Regime Head (NOT exported to .cvnn, 0.00 ms test-time)
        self.regime_head = RegimeHeadV3(
            d_h=self.d_h,
            d_m=self.d_m,
            hidden=64,
        )

    def clamp_beta_(self) -> None:
        """In-place clamp of `beta` to `[BETA_MIN, BETA_MAX]` ([0.5, 3.0])."""
        with torch.no_grad():
            self.beta.clamp_(BETA_MIN, BETA_MAX)

    def bump_gamma_attn(self, min_abs: float = 0.05) -> float:
        """Nudge `cand_attn.gamma_attn` out of the near-zero ReZero saddle point (sign-preserving)."""
        return self.cand_attn.bump_gamma_attn(min_abs=min_abs)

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
        """Run one turn update of the persistent 32-float Plan Memory GRU."""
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
        use_fused_gru: Optional[bool] = None,
    ) -> torch.Tensor:
        """Vectorized batched unroll of `self.plan_gru` over all trajectories in parallel (exact FP32)."""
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

            if fused:
                if min_len < max_len:
                    seq_lens_cpu = getattr(grp, "seq_lens", None)
                    if seq_lens_cpu is None:
                        seq_lens_cpu = grp.valid_mask.sum(dim=1, dtype=torch.int64).cpu()
                    m_grid = self.plan_gru.unroll_sequence_fused(
                        u_seq, seq_lens_cpu=seq_lens_cpu, max_len=max_len
                    )
                else:
                    m_grid = self.plan_gru.unroll_sequence_fused(
                        u_seq, seq_lens_cpu=None, max_len=max_len
                    )
            else:
                m_grid = self.plan_gru.unroll_sequence_loop(u_seq, grp.valid_mask, min_len)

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
        """Compute SimBa Pre-RMSNorm residual trunk + 10D FiLM state embedding h_s [B, D_H]."""
        x_s = torch.cat([s, m, z, e_civ], dim=-1)  # [B, 106]
        x = self.state_in(x_s)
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
    ):
        """Compute candidate logits, decoupled HL-Gauss values, and optional aux predictions.

        Default return signature matches `CivNeuralPolicyNetV2.forward` for drop-in
        compatibility with `coev_learner_server.py`:
          - `return_value_logits=False, return_aux=False` -> `(logits, v_win, v_shape)`
          - `return_value_logits=True,  return_aux=False` -> `(logits, v_win, v_shape, win_logits, shape_logits)`
          - `return_aux=True` appends `aux_dict` as the final tuple element.
        When `sparse_hooks=True` (eager single-GPU / inference), dispatches each hook
        head only on rows matching that `hook_id`, hoisting shared `cand_attn` ONCE across
        the full batch and using CPU pre-sorted `hook_dispatch=(order, inv_order, counts)`
        if supplied (zero GPU->CPU syncs, exact mathematical & gradient parity).
        When `compute_value=False` (e.g. frozen KL anchors), skips `value_head` and
        returns `None` for value slots.
        """
        e_civ = self.lookup_civ_emb(civ_id)                   # [B, D_CIV]
        h_s = self.encode_state(s, m, z, e_civ)               # [B, D_H]

        is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
        if sparse_hooks:
            bsz, k_max = base_scores.shape
            if bsz == 0:
                delta = torch.empty((0, k_max), device=h_s.device, dtype=h_s.dtype)
            elif is_compiling:
                # Compiled sparse path: NEVER fall back to 7x dense FLOPs under torch.compile.
                # Tier 1 (CUDA bf16/fp16 + _grouped_mm + 8-aligned dims): grouped GEMM with device offs.
                # Tier 2 (CPU/MPS/FP32): hoisted RMSNorm/cand_attn/pair_in + indexed bmm (1x FLOPs, fullgraph).
                dev = h_s.device
                mm_dtype = (
                    torch.get_autocast_dtype(dev.type)
                    if torch.is_autocast_enabled(dev.type)
                    else cands.dtype
                )
                can_grouped_mm = (
                    dev.type == "cuda"
                    and mm_dtype in (torch.bfloat16, torch.float16)
                    and hasattr(torch, "_grouped_mm")
                    and (k_max % 8 == 0)
                    and (self.d_c % 8 == 0)
                    and (self.d_h % 8 == 0)
                    and (self.d_p % 8 == 0)
                )
                w_c_all = torch.stack([h.cand_proj.weight for h in self.hooks], dim=0)
                b_c_all = torch.stack([h.cand_proj.bias for h in self.hooks], dim=0)
                rms_w_all = torch.stack([h.cand_rms.weight.float() for h in self.hooks], dim=0)
                w_p_all = torch.stack([h.pair_proj.weight for h in self.hooks], dim=0)
                b_p_all = torch.stack([h.pair_proj.bias for h in self.hooks], dim=0)
                w_o_all = torch.stack([h.out_proj.weight.squeeze(0) for h in self.hooks], dim=0)
                b_o_all = torch.stack([h.out_proj.bias.squeeze(0) for h in self.hooks], dim=0)

                if can_grouped_mm:
                    if hook_dispatch is not None:
                        order, inv_order, _counts = hook_dispatch
                    else:
                        order = torch.argsort(hook_id)
                        inv_order = torch.empty_like(order)
                        inv_order[order] = torch.arange(bsz, device=dev, dtype=order.dtype)
                    counts_t = torch.zeros(self.num_hooks, dtype=torch.int32, device=dev)
                    counts_t.scatter_add_(0, hook_id.long(), torch.ones_like(hook_id, dtype=torch.int32))
                    offs = torch.cumsum(counts_t, dim=0, dtype=torch.int32) * k_max

                    h_s_s = h_s[order]
                    cands_s = cands[order]
                    mask_s = cand_mask[order] if cand_mask is not None else None
                    hook_s = hook_id[order]

                    h_c_proj = (
                        torch._grouped_mm(
                            cands_s.reshape(bsz * k_max, self.d_c).to(mm_dtype),
                            w_c_all.to(mm_dtype).transpose(-2, -1),
                            offs=offs,
                        ).view(bsz, k_max, self.d_h)
                        + b_c_all.to(mm_dtype)[hook_s].unsqueeze(1)
                    )
                    with torch.amp.autocast(device_type=dev.type, enabled=False):
                        if hasattr(F, "rms_norm"):
                            h_c_unit = F.rms_norm(h_c_proj.float(), (self.d_h,), None, RMS_EPS)
                        else:
                            h_c_f = h_c_proj.float()
                            h_c_unit = h_c_f / torch.sqrt(h_c_f.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
                        h_c_pre = (h_c_unit * rms_w_all[hook_s].unsqueeze(1)).to(h_c_proj.dtype)
                    h_c_s = F.silu(h_c_pre)
                    h_c_att_s = self.cand_attn(h_c_s, h_s_s, cand_mask=mask_s)
                    w_p_mm = w_p_all.to(mm_dtype)
                    b_p_mm = b_p_all.to(mm_dtype)
                    s_all_h = F.linear(
                        h_s_s.to(mm_dtype),
                        w_p_mm[:, :, : self.d_h].contiguous().view(self.num_hooks * self.d_p, self.d_h),
                    ).view(bsz, self.num_hooks, self.d_p)
                    s_term = (
                        s_all_h.gather(1, hook_s.view(bsz, 1, 1).expand(bsz, 1, self.d_p))
                        + b_p_mm[hook_s].unsqueeze(1)
                    )
                    hc_in_s = torch.cat([h_c_att_s, h_s_s.unsqueeze(1) * h_c_att_s], dim=-1)
                    h_p_s = F.silu(
                        torch._grouped_mm(
                            hc_in_s.reshape(bsz * k_max, 2 * self.d_h).to(mm_dtype),
                            w_p_mm[:, :, self.d_h :].contiguous().transpose(-2, -1),
                            offs=offs,
                        ).view(bsz, k_max, self.d_p)
                        + s_term
                    )
                    delta_s = (
                        (h_p_s * w_o_all.to(h_p_s.dtype)[hook_s].unsqueeze(1)).sum(dim=-1)
                        + b_o_all.to(h_p_s.dtype)[hook_s].unsqueeze(1)
                    )
                    delta = delta_s[inv_order]
                else:
                    h_c_proj = (
                        torch.bmm(cands, w_c_all.transpose(-2, -1)[hook_id])
                        + b_c_all[hook_id].unsqueeze(1)
                    )
                    with torch.amp.autocast(device_type=dev.type, enabled=False):
                        if hasattr(F, "rms_norm"):
                            h_c_unit = F.rms_norm(h_c_proj.float(), (self.d_h,), None, RMS_EPS)
                        else:
                            h_c_f = h_c_proj.float()
                            h_c_unit = h_c_f / torch.sqrt(h_c_f.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
                        h_c_pre = (h_c_unit * rms_w_all[hook_id].unsqueeze(1)).to(h_c_proj.dtype)
                    h_c = F.silu(h_c_pre)
                    h_c_att = self.cand_attn(h_c, h_s, cand_mask=cand_mask)
                    s_all_h = F.linear(
                        h_s,
                        w_p_all[:, :, : self.d_h].contiguous().view(self.num_hooks * self.d_p, self.d_h),
                    ).view(bsz, self.num_hooks, self.d_p)
                    s_term = (
                        s_all_h.gather(1, hook_id.view(bsz, 1, 1).expand(bsz, 1, self.d_p))
                        + b_p_all[hook_id].unsqueeze(1)
                    )
                    hc_in = torch.cat([h_c_att, h_s.unsqueeze(1) * h_c_att], dim=-1)
                    h_p = F.silu(
                        torch.bmm(hc_in, w_p_all[:, :, self.d_h :].transpose(-2, -1)[hook_id])
                        + s_term
                    )
                    delta = (
                        (h_p * w_o_all.to(h_p.dtype)[hook_id].unsqueeze(1)).sum(dim=-1)
                        + b_o_all.to(h_p.dtype)[hook_id].unsqueeze(1)
                    )
            else:
                if hook_dispatch is not None:
                    order, inv_order, counts = hook_dispatch
                else:
                    counts = torch.bincount(hook_id, minlength=self.num_hooks).cpu().tolist()
                    order = torch.argsort(hook_id)
                    inv_order = torch.empty_like(order)
                    inv_order[order] = torch.arange(bsz, device=h_s.device, dtype=order.dtype)

                # Permute inputs ONCE so every hook sees contiguous zero-copy slices
                h_s_s = h_s[order]
                cands_s = cands[order]
                mask_s = cand_mask[order] if cand_mask is not None else None

                # 1. Per-hook cand_proj on zero-copy slices + SINGLE hoisted RMSNorm + single F.silu
                h_c_parts: List[torch.Tensor] = []
                off = 0
                for h_idx, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    head = self.hooks[h_idx]
                    c_sl = cands_s[off : off + cnt]
                    h_c_parts.append(head.cand_proj(c_sl))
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

                # 2. Hoist shared cross-candidate attention ONCE on full [B, K, D_H] batch
                h_c_att_s = self.cand_attn(h_c_s, h_s_s, cand_mask=mask_s)

                # 3. Per-hook algebraically factored pair_proj -> silu -> out_proj on zero-copy slices
                #    (avoids materializing [B, K, 3*D_H] pair_in_s and 16x redundant h_s matmul!)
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

                # 5. Un-permute ONCE
                delta = delta_s[inv_order]
        else:
            # Branchless evaluation across all 7 hook heads: [B, NUM_HOOKS, K]
            all_deltas = torch.stack(
                [head(h_s, cands, self.cand_attn, cand_mask=cand_mask) for head in self.hooks],
                dim=1,
            )
            batch_idx = torch.arange(hook_id.shape[0], device=hook_id.device)
            delta = all_deltas[batch_idx, hook_id]            # [B, K]
        beta_eff = self.beta.clamp(BETA_MIN, BETA_MAX)
        beta_h = beta_eff[hook_id].unsqueeze(-1)              # [B, 1]

        # Center base_scores across valid candidates (idempotent if already centered)
        # and clamp to [-3.5, 0.0] to match C++ CivNeuralPolicyV3.h ScoreCandidates.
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
                    aux_out = self.aux_head(h_s, m)
                    aux_out["regime_logit"] = self.regime_head(h_s, m)
                    return logits, None, None, None, None, aux_out
                return logits, None, None, None, None
            if return_aux:
                aux_out = self.aux_head(h_s, m)
                aux_out["regime_logit"] = self.regime_head(h_s, m)
                return logits, None, None, aux_out
            return logits, None, None

        # Strictly decoupled SimBa HL-Gauss critic (zero critic grads leak to actor)
        if return_value_logits:
            v_win, v_shape, win_logits, shape_logits = self.value_head.forward_with_logits(
                s,
                m.detach(),
                z,
                e_civ.detach(),
                hook_id,
                scenario_ctx=scenario_ctx,
                compute_expectation=compute_expectation,
            )
            if return_aux:
                aux_out = self.aux_head(h_s, m)
                aux_out["regime_logit"] = self.regime_head(h_s, m)
                return logits, v_win, v_shape, win_logits, shape_logits, aux_out
            return logits, v_win, v_shape, win_logits, shape_logits

        v_win, v_shape = self.value_head(
            s, m.detach(), z, e_civ.detach(), hook_id, scenario_ctx=scenario_ctx
        )
        if return_aux:
            aux_out = self.aux_head(h_s, m)
            aux_out["regime_logit"] = self.regime_head(h_s, m)
            return logits, v_win, v_shape, aux_out
        return logits, v_win, v_shape

    # ---- Optimizer Parameter Group Helpers ----
    def actor_film_parameters(self) -> List[nn.Parameter]:
        """FiLM conditioning parameters: 1x LR with stronger weight decay."""
        return list(self.film_proj.parameters())

    def actor_trunk_parameters(self) -> List[nn.Parameter]:
        """Actor SimBa trunk, Plan Memory GRU, and per-hook head parameters."""
        params: List[nn.Parameter] = []
        params.extend(self.state_in.parameters())
        params.extend(self.state_blocks.parameters())
        params.extend(self.final_rms.parameters())
        params.extend(self.plan_gru.parameters())
        for head in self.hooks:
            params.extend(head.parameters())
        return params

    def actor_fast_parameters(self) -> List[nn.Parameter]:
        """Fast-adapting actor conditioning parameters (beta, civ_emb, state-cond attn)."""
        params: List[nn.Parameter] = [self.beta]
        params.extend(self.civ_emb.parameters())
        params.extend(self.cand_attn.parameters())
        return params

    def actor_parameters(self) -> List[nn.Parameter]:
        """All exported inference actor parameters (excluding value_head & aux_head)."""
        return (
            self.actor_fast_parameters()
            + self.actor_film_parameters()
            + self.actor_trunk_parameters()
        )

    def critic_parameters(self) -> List[nn.Parameter]:
        """Decoupled training-only SimBa HL-Gauss value head parameters."""
        return list(self.value_head.parameters())

    def aux_parameters(self) -> List[nn.Parameter]:
        """Training-only dense multi-horizon auxiliary head parameters."""
        return list(self.aux_head.parameters())

    def regime_parameters(self) -> List[nn.Parameter]:
        """Training-only fair-signal regime head parameters."""
        return list(self.regime_head.parameters())

    def policy_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return only exported actor policy parameters (excluding training-only heads)."""
        return {
            k: v
            for k, v in self.state_dict().items()
            if not k.startswith("value_head.")
            and not k.startswith("aux_head.")
            and not k.startswith("regime_head.")
        }

    def count_actor_params(self) -> int:
        return sum(p.numel() for p in self.actor_parameters())

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Binary .cvnn v3 (CVN3) Export / Load (Exact Byte-for-Byte Contract)
# ---------------------------------------------------------------------------
def expected_cvnn_v3_num_floats(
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
) -> int:
    """Exact number of float32 actor weights in a v3 (`CVN3`) `.cvnn` file."""
    d_in_m = D_S_EMPIRE + d_z + d_civ + d_m
    d_in_s = d_s + d_m + d_z + d_civ

    beta_n = num_hooks
    civ_n = num_civs * d_civ
    gru_n = 2 * (d_m * d_in_m + d_m)
    trunk_in_n = d_h * d_in_s + d_h
    per_block_n = d_h + (d_ff * d_h + d_ff) + (d_h * d_ff + d_h)
    blocks_n = num_blocks * per_block_n
    final_film_n = d_h + (2 * d_h * d_z) + (2 * d_h)
    attn_n = d_h + 5 * (attn_dim * d_h) + (d_h * attn_dim) + 1
    per_hook_n = (d_h * d_c + d_h) + d_h + (d_p * 3 * d_h + d_p) + (d_p + 1)
    return beta_n + civ_n + gru_n + trunk_in_n + blocks_n + final_film_n + attn_n + num_hooks * per_hook_n


def expected_cvnn_v3_bytes(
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
) -> int:
    """Exact total byte size of a `CVN3` file for the given hook/backbone configuration."""
    return HEADER_STRUCT_V3.size + expected_cvnn_v3_num_floats(
        num_hooks, num_civs, d_civ, d_z, d_m, d_s, d_c, d_h, d_ff, num_blocks, d_p, attn_dim
    ) * 4


EXPECTED_CVNN_V3_FLOATS = expected_cvnn_v3_num_floats()
EXPECTED_CVNN_V3_BYTES = HEADER_STRUCT_V3.size + EXPECTED_CVNN_V3_FLOATS * 4


def warm_start_split_peace_from_h4_(
    model: CivNeuralPolicyNetV3,
    *,
    init_beta_peace: Optional[float] = 1.0,
    peace_init: str = "copy_h4",
) -> CivNeuralPolicyNetV3:
    """Initialize 8th hook `H7_PEACE_TREATY` from `H4_WAR_DEC_PEACE` in-place.

    Args:
        model: `CivNeuralPolicyNetV3` (or `V4` subclass) with `num_hooks == 8`.
        init_beta_peace: Value for `beta[7]`. If `None`, copies `beta[4]` for exact 0.0
            logit parity with a 7-hook checkpoint on PeaceTreaty decisions.
        peace_init:
            - `"copy_h4"` (default): copy full `H4` head (`cand_proj`, `cand_rms`,
              `pair_proj`, `out_proj`) into `hooks[7]`.
            - `"zero"`: copy `H4` feature layers (`cand_proj`, `cand_rms`, `pair_proj`)
              and zero `out_proj` (`weight=0, bias=0`) for exact 0.0 residual delta at step 0
              with non-zero step-1 gradient flow.
    """
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module
    if m.num_hooks <= HOOK_PEACE_TREATY:
        raise ValueError(f"warm_start_split_peace_from_h4_ requires num_hooks >= 8, got {m.num_hooks}")
    if peace_init not in ("copy_h4", "zero"):
        raise ValueError(f"Unsupported peace_init={peace_init!r}; expected 'copy_h4' or 'zero'")

    src_head = m.hooks[HOOK_WAR_DEC_PEACE]
    dst_head = m.hooks[HOOK_PEACE_TREATY]
    with torch.no_grad():
        dst_head.cand_proj.weight.copy_(src_head.cand_proj.weight)
        dst_head.cand_proj.bias.copy_(src_head.cand_proj.bias)
        dst_head.cand_rms.weight.copy_(src_head.cand_rms.weight)
        dst_head.pair_proj.weight.copy_(src_head.pair_proj.weight)
        dst_head.pair_proj.bias.copy_(src_head.pair_proj.bias)
        if peace_init == "zero":
            dst_head.out_proj.weight.zero_()
            dst_head.out_proj.bias.zero_()
        else:
            dst_head.out_proj.weight.copy_(src_head.out_proj.weight)
            dst_head.out_proj.bias.copy_(src_head.out_proj.bias)
        if init_beta_peace is None:
            m.beta[HOOK_PEACE_TREATY].copy_(m.beta[HOOK_WAR_DEC_PEACE])
        else:
            m.beta[HOOK_PEACE_TREATY].fill_(float(init_beta_peace))
    return m


def serialize_cvnn_v3_bytes(model: CivNeuralPolicyNetV3) -> bytes:
    """Serialize policy actor weights of `model` into little-endian `CVN3` bytes."""
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module

    header = HEADER_STRUCT_V3.pack(
        CVNN_V3_MAGIC,
        CVNN_V3_VERSION,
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
    )

    arrays: List[np.ndarray] = []

    def push(t: torch.Tensor, expected_shape: Tuple[int, ...]) -> None:
        arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        if arr.shape != expected_shape:
            raise ValueError(f"Expected tensor shape {expected_shape}, got {arr.shape}")
        arrays.append(arr.reshape(-1))

    d_in_m = D_S_EMPIRE + m.d_z + m.d_civ + m.d_m
    d_in_s = m.d_s + m.d_m + m.d_z + m.d_civ

    # 1. beta [NUM_HOOKS] (clamped to [0.5, 3.0] on export for contract hygiene)
    push(m.beta.clamp(BETA_MIN, BETA_MAX), (m.num_hooks,))
    # 2. civ_emb [NUM_CIVS, D_CIV]
    push(m.civ_emb.weight, (m.num_civs, m.d_civ))
    # 3. Turn Plan Memory GRU
    push(m.plan_gru.gate_proj.weight, (m.d_m, d_in_m))
    push(m.plan_gru.gate_proj.bias, (m.d_m,))
    push(m.plan_gru.cand_proj.weight, (m.d_m, d_in_m))
    push(m.plan_gru.cand_proj.bias, (m.d_m,))
    # 4. SimBa Pre-RMSNorm Residual State Trunk + Final RMSNorm + 10D FiLM
    push(m.state_in.weight, (m.d_h, d_in_s))
    push(m.state_in.bias, (m.d_h,))
    for blk in m.state_blocks:
        push(blk.rms.weight, (m.d_h,))
        push(blk.fc1.weight, (m.d_ff, m.d_h))
        push(blk.fc1.bias, (m.d_ff,))
        push(blk.fc2.weight, (m.d_h, m.d_ff))
        push(blk.fc2.bias, (m.d_h,))
    push(m.final_rms.weight, (m.d_h,))
    push(m.film_proj.weight, (2 * m.d_h, m.d_z))
    push(m.film_proj.bias, (2 * m.d_h,))
    # 5. State-Conditioned Cross-Candidate Self-Attention (ReZero)
    push(m.cand_attn.attn_rms, (m.d_h,))
    push(m.cand_attn.q_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.k_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.v_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.state_q_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.state_k_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.o_proj.weight, (m.d_h, m.attn_dim))
    push(m.cand_attn.gamma_attn, (1,))
    # 6. Per-Hook Candidate & Pairwise Heads
    for h in range(m.num_hooks):
        head = m.hooks[h]
        push(head.cand_proj.weight, (m.d_h, m.d_c))
        push(head.cand_proj.bias, (m.d_h,))
        push(head.cand_rms.weight, (m.d_h,))
        push(head.pair_proj.weight, (m.d_p, 3 * m.d_h))
        push(head.pair_proj.bias, (m.d_p,))
        push(head.out_proj.weight.reshape(m.d_p), (m.d_p,))
        push(head.out_proj.bias.reshape(1), (1,))

    flat = np.concatenate(arrays).astype("<f4", copy=False)
    exp = expected_cvnn_v3_num_floats(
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
        m.attn_dim,
    )
    assert flat.size == exp, f"CVN3 weight count mismatch: {flat.size} != {exp}"
    return header + flat.tobytes()


def export_cvnn_v3(model: CivNeuralPolicyNetV3, path: Union[str, os.PathLike]) -> int:
    """Export policy actor weights of `model` to little-endian `.cvnn` v3 (`CVN3`) binary.

    Atomic write via temp file + fsync + os.replace. Value head & aux head are NOT exported.
    Returns total bytes written.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_cvnn_v3_bytes(model)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return len(payload)


def load_cvnn_v3(
    model: CivNeuralPolicyNetV3,
    path: Union[str, os.PathLike],
    *,
    init_beta_peace: Optional[float] = 1.0,
    peace_init: str = "copy_h4",
) -> CivNeuralPolicyNetV3:
    """Load policy actor weights from a `.cvnn` v3 (`CVN3`) binary file into `model` in-place.

    Supports exact same-hook load AND `7 -> 8` hook warm-start (`HOOK_PEACE_TREATY` initialized
    from `HOOK_WAR_DEC_PEACE` via `warm_start_split_peace_from_h4_`).
    """
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module
    data = Path(path).read_bytes()
    if len(data) < HEADER_STRUCT_V3.size:
        raise ValueError(f"File too small for CVN3 header: {len(data)} bytes")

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
        _reserved,
    ) = HEADER_STRUCT_V3.unpack_from(data, 0)

    if magic != CVNN_V3_MAGIC:
        raise ValueError(f"Bad CVN3 magic: 0x{magic:08X} (expected 0x{CVNN_V3_MAGIC:08X})")
    if version != CVNN_V3_VERSION:
        raise ValueError(f"Unsupported CVN3 version: {version} (expected {CVNN_V3_VERSION})")

    is_7_to_8 = (num_hooks == NUM_HOOKS and m.num_hooks == NUM_HOOKS_W13)
    file_backbone = (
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
    )
    model_backbone = (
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
    )
    if file_backbone != model_backbone or (num_hooks != m.num_hooks and not is_7_to_8):
        raise ValueError(
            f"CVN3 shape mismatch: file={(num_hooks,) + file_backbone} vs model={(m.num_hooks,) + model_backbone}"
        )

    exp_floats = expected_cvnn_v3_num_floats(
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
        attn_dim,
    )
    body = data[HEADER_STRUCT_V3.size :]
    if len(body) != exp_floats * 4:
        raise ValueError(f"CVN3 payload size mismatch: {len(body)} bytes != {exp_floats * 4}")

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
        m.beta[:num_hooks].copy_(pop((num_hooks,)))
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

        for h in range(num_hooks):
            head = m.hooks[h]
            head.cand_proj.weight.copy_(pop((m.d_h, m.d_c)))
            head.cand_proj.bias.copy_(pop((m.d_h,)))
            head.cand_rms.weight.copy_(pop((m.d_h,)))
            head.pair_proj.weight.copy_(pop((m.d_p, 3 * m.d_h)))
            head.pair_proj.bias.copy_(pop((m.d_p,)))
            head.out_proj.weight.copy_(pop((1, m.d_p)))
            head.out_proj.bias.copy_(pop((1,)))

    assert offset == exp_floats
    if is_7_to_8:
        warm_start_split_peace_from_h4_(m, init_beta_peace=init_beta_peace, peace_init=peace_init)
    return m
