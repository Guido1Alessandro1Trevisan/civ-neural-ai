"""Independent City-State & Barbarian Neural Policy Networks for 3-Role Co-Evolution.

Exact byte-for-byte mirror of `CivCoEvMinorPolicy.h`:
  1. `CityStatePolicyNet` (`policy_citystate.cvnn`, magic "CSNN" v1, 2 hooks):
       - CSH0_PROD (0): City-State production
       - CSH1_TACTICAL (1): City-State tactical posture
       - 14,532 float32 actor weights + 32B header = 58,160 bytes
  2. `BarbarianPolicyNet` (`policy_barbarian.cvnn`, magic "BRNN" v1, 1 hook):
       - BH0_BARB_TACTICAL (0): Barbarian tactical doctrine
       - 9,042 float32 actor weights + 32B header = 36,200 bytes

Zero shared weights or gradients between City-States, Barbarians, and Major Civs.
"""
from __future__ import annotations

import csv
import math
import os
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Binary Contract Constants (matches CivCoEvMinorPolicy.h byte-for-byte)
# ---------------------------------------------------------------------------
CSNN_MAGIC = 0x4E4E5343   # "CSNN" (little-endian)
BRNN_MAGIC = 0x4E4E5242   # "BRNN" (little-endian)
COEV_VERSION = 1
MTR1_MAGIC = 0x3152544D   # "MTR1" (little-endian)

CS_NUM_HOOKS = 2
CSH0_PROD = 0
CSH1_TACTICAL = 1

BARB_NUM_HOOKS = 1
BH0_BARB_TACTICAL = 0

ROLE_CITY_STATE = 0
ROLE_BARBARIAN = 1

D_S = 24
D_C = 16
D_H = 48
D_P = 32
D_OUTCOME = 8
MAX_CANDS = 16

HEADER_STRUCT_ROLE = struct.Struct("<8I")
assert HEADER_STRUCT_ROLE.size == 32

TRAJ_HEADER_STRUCT_MINOR = struct.Struct("<IHBBBBBBff")
assert TRAJ_HEADER_STRUCT_MINOR.size == 20


def expected_role_num_floats(
    num_hooks: int,
    d_s: int = D_S,
    d_c: int = D_C,
    d_h: int = D_H,
    d_p: int = D_P,
) -> int:
    beta_n = num_hooks
    enc_n = (d_h * d_s + d_h) + (d_h * d_h + d_h)
    per_hook = (d_h * d_c + d_h) + (d_p * (3 * d_h) + d_p) + d_p + 1
    return beta_n + enc_n + num_hooks * per_hook


def expected_role_cvnn_bytes(
    num_hooks: int,
    d_s: int = D_S,
    d_c: int = D_C,
    d_h: int = D_H,
    d_p: int = D_P,
) -> int:
    return HEADER_STRUCT_ROLE.size + expected_role_num_floats(num_hooks, d_s, d_c, d_h, d_p) * 4


EXPECTED_CS_FLOATS = expected_role_num_floats(CS_NUM_HOOKS)
EXPECTED_CS_BYTES = expected_role_cvnn_bytes(CS_NUM_HOOKS)
assert EXPECTED_CS_FLOATS == 14532
assert EXPECTED_CS_BYTES == 58160

EXPECTED_BARB_FLOATS = expected_role_num_floats(BARB_NUM_HOOKS)
EXPECTED_BARB_BYTES = expected_role_cvnn_bytes(BARB_NUM_HOOKS)
assert EXPECTED_BARB_FLOATS == 9042
assert EXPECTED_BARB_BYTES == 36200


# ---------------------------------------------------------------------------
# Pre-RMSNorm & 51-Bin HL-Gauss Distributional Helpers for Minor Critics
# ---------------------------------------------------------------------------
class _RoleRMSNorm(nn.Module):
    """FP32 RMSNorm for training-only minor-role critics (never exported to .cvnn)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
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


def role_hl_gauss_targets(
    y: torch.Tensor,
    supports: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Project scalar minor-role returns `y` ([B]) onto `K` uniform bin centers `supports` ([K])."""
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


def role_hl_gauss_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    supports: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Cross-entropy loss between minor critic categorical `logits` ([B, K]) and HL-Gauss targets."""
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        target_probs = role_hl_gauss_targets(y, supports, sigma)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()


def role_hl_gauss_cvar(
    logits: torch.Tensor,
    supports: torch.Tensor,
    q: float = 0.25,
) -> torch.Tensor:
    """Exact lower-tail CVaR_q from categorical minor-critic HL-Gauss `logits` ([..., K])."""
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


# ---------------------------------------------------------------------------
# Decoupled Training-Only Value Head (Zero Actor Gradient Leakage)
# ---------------------------------------------------------------------------
class RoleValueHead(nn.Module):
    """Training-only decoupled critic for a single minor role (NOT exported to .cvnn).

    - `use_hl_gauss=False` (default): Legacy LayerNorm MLP + scalar value output for 100%
      exact checkpoint compatibility with existing Wave 5/6/7 checkpoints.
    - `use_hl_gauss=True` (Wave 8): Pre-RMSNorm residual critic trunk + 51-bin HL-Gauss
      distributional head so CS & Barbarian critics stay bounded inside `hl_range` and never
      suffer scalar `MaxAbs = 4.09` explosions.
    """

    def __init__(
        self,
        d_s: int = D_S,
        num_hooks: int = 2,
        hidden: int = 96,
        use_hl_gauss: bool = False,
        hl_num_bins: int = 51,
        hl_range: Tuple[float, float] = (-20.0, 20.0),
        hl_sigma_ratio: float = 0.75,
        use_pre_rmsnorm: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.d_s = int(d_s)
        self.num_hooks = int(num_hooks)
        self.hidden = int(hidden)
        self.use_hl_gauss = bool(use_hl_gauss)
        self.hl_num_bins = int(hl_num_bins)
        self.hl_range = (float(hl_range[0]), float(hl_range[1]))
        self.hl_sigma_ratio = float(hl_sigma_ratio)
        self.use_pre_rmsnorm = bool(use_hl_gauss) if use_pre_rmsnorm is None else bool(use_pre_rmsnorm)

        in_dim = self.d_s + self.num_hooks
        if self.use_pre_rmsnorm:
            self.in_proj = nn.Linear(in_dim, self.hidden)
            self.pre_rms1 = _RoleRMSNorm(self.hidden)
            self.fc1 = nn.Linear(self.hidden, self.hidden)
            self.pre_rms2 = _RoleRMSNorm(self.hidden)
            self.fc2 = nn.Linear(self.hidden, self.hidden)
            self.final_rms = _RoleRMSNorm(self.hidden)
            nn.init.kaiming_uniform_(self.in_proj.weight, a=0.0, nonlinearity="relu")
            nn.init.zeros_(self.in_proj.bias)
            nn.init.kaiming_uniform_(self.fc1.weight, a=0.0, nonlinearity="relu")
            nn.init.zeros_(self.fc1.bias)
            nn.init.orthogonal_(self.fc2.weight, gain=0.5)
            nn.init.zeros_(self.fc2.bias)
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.SiLU(),
                nn.Linear(self.hidden, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.SiLU(),
            )

        out_dim = self.hl_num_bins if self.use_hl_gauss else 1
        self.v_out = nn.Linear(self.hidden, out_dim)
        nn.init.orthogonal_(self.v_out.weight, gain=0.1)
        nn.init.zeros_(self.v_out.bias)

        if self.use_hl_gauss:
            edges = torch.linspace(
                self.hl_range[0], self.hl_range[1], self.hl_num_bins + 1, dtype=torch.float32
            )
            self.register_buffer("supports", 0.5 * (edges[:-1] + edges[1:]))
            self.hl_sigma = (
                self.hl_sigma_ratio
                * (self.hl_range[1] - self.hl_range[0])
                / float(self.hl_num_bins)
            )
        else:
            self.hl_sigma = 0.0

    def _encode(self, s: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        hook_oh = F.one_hot(hook_id.long().clamp(0, self.num_hooks - 1), num_classes=self.num_hooks).to(dtype=s.dtype)
        inp = torch.cat([s, hook_oh], dim=-1)
        if self.use_pre_rmsnorm:
            x = self.in_proj(inp)
            x = x + F.silu(self.fc1(self.pre_rms1(x)))
            x = x + self.fc2(F.silu(self.pre_rms2(x)))
            return self.final_rms(x)
        return self.net(inp)

    def forward_with_logits(
        self, s: torch.Tensor, hook_id: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._encode(s, hook_id)
        out = self.v_out(h)
        if self.use_hl_gauss:
            val = (F.softmax(out.float(), dim=-1) * self.supports).sum(dim=-1)
            return val, out
        return out.squeeze(-1), out

    def forward(self, s: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        val, _ = self.forward_with_logits(s, hook_id)
        return val

    def hl_gauss_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.use_hl_gauss:
            raise RuntimeError("hl_gauss_loss called on scalar RoleValueHead (use_hl_gauss=False)")
        return role_hl_gauss_loss(logits, target, self.supports, self.hl_sigma)

    def hl_cvar(self, logits: torch.Tensor, q: float = 0.25) -> torch.Tensor:
        if not self.use_hl_gauss:
            raise RuntimeError("hl_cvar called on scalar RoleValueHead (use_hl_gauss=False)")
        return role_hl_gauss_cvar(logits, self.supports, q=q)


class RoleHookHead(nn.Module):
    """Per-hook candidate encoder + pairwise interaction head matching CivCoEvMinorPolicy.h."""

    def __init__(self, d_c: int = D_C, d_h: int = D_H, d_p: int = D_P) -> None:
        super().__init__()
        self.cand_proj = nn.Linear(d_c, d_h)
        self.pair_proj = nn.Linear(3 * d_h, d_p)
        self.out_proj = nn.Linear(d_p, 1)

        nn.init.kaiming_uniform_(self.cand_proj.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.cand_proj.bias)
        nn.init.kaiming_uniform_(self.pair_proj.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.pair_proj.bias)
        nn.init.orthogonal_(self.out_proj.weight, gain=0.1)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h_s: torch.Tensor, cands: torch.Tensor) -> torch.Tensor:
        h_c = F.silu(self.cand_proj(cands))
        h_s_exp = h_s.unsqueeze(1).expand_as(h_c)
        pair_in = torch.cat([h_s_exp, h_c, h_s_exp * h_c], dim=-1)
        h_p = F.silu(self.pair_proj(pair_in))
        return self.out_proj(h_p).squeeze(-1)


class CoEvRolePolicyNet(nn.Module):
    """Base independent actor-critic network for a single minor role."""

    MAGIC: int = 0

    def __init__(
        self,
        num_hooks: int,
        magic: int,
        d_s: int = D_S,
        d_c: int = D_C,
        d_h: int = D_H,
        d_p: int = D_P,
        init_beta: float = 1.0,
        use_hl_gauss: bool = False,
        hl_num_bins: int = 51,
        hl_range: Tuple[float, float] = (-20.0, 20.0),
        hl_sigma_ratio: float = 0.75,
        use_pre_rmsnorm: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.num_hooks = int(num_hooks)
        self.magic = int(magic)
        self.d_s = int(d_s)
        self.d_c = int(d_c)
        self.d_h = int(d_h)
        self.d_p = int(d_p)
        self.use_hl_gauss = bool(use_hl_gauss)

        self.beta = nn.Parameter(torch.full((self.num_hooks,), float(init_beta), dtype=torch.float32))
        self.state_proj1 = nn.Linear(self.d_s, self.d_h)
        self.state_proj2 = nn.Linear(self.d_h, self.d_h)
        for proj in (self.state_proj1, self.state_proj2):
            nn.init.kaiming_uniform_(proj.weight, a=0.0, nonlinearity="relu")
            nn.init.zeros_(proj.bias)

        self.hooks = nn.ModuleList([RoleHookHead(d_c=self.d_c, d_h=self.d_h, d_p=self.d_p) for _ in range(self.num_hooks)])
        self.value_head = RoleValueHead(
            d_s=self.d_s,
            num_hooks=self.num_hooks,
            hidden=96,
            use_hl_gauss=self.use_hl_gauss,
            hl_num_bins=hl_num_bins,
            hl_range=hl_range,
            hl_sigma_ratio=hl_sigma_ratio,
            use_pre_rmsnorm=use_pre_rmsnorm,
        )

    def encode_state(self, s: torch.Tensor) -> torch.Tensor:
        h1 = F.silu(self.state_proj1(s))
        return h1 + F.silu(self.state_proj2(h1))

    def forward(
        self,
        hook_id: torch.Tensor,
        s: torch.Tensor,
        base_scores: torch.Tensor,
        cands: torch.Tensor,
        cand_mask: Optional[torch.Tensor] = None,
        return_value_logits: bool = False,
    ):
        h_s = self.encode_state(s)
        all_deltas = torch.stack([head(h_s, cands) for head in self.hooks], dim=1)  # [B, H, K]
        batch_idx = torch.arange(hook_id.shape[0], device=hook_id.device)
        hid = hook_id.long().clamp(0, self.num_hooks - 1)
        delta = all_deltas[batch_idx, hid]
        beta_h = self.beta[hid].unsqueeze(-1)

        if cand_mask is not None:
            masked_base = base_scores.masked_fill(~cand_mask, -1e9)
            max_base = masked_base.max(dim=-1, keepdim=True).values
            logits = (base_scores - max_base) + beta_h * delta
            logits = logits.masked_fill(~cand_mask, -1e9)
        else:
            max_base = base_scores.max(dim=-1, keepdim=True).values
            logits = (base_scores - max_base) + beta_h * delta

        if return_value_logits:
            value, value_logits = self.value_head.forward_with_logits(s, hid)
            return logits, value, value_logits
        value = self.value_head(s, hid)
        return logits, value

    def actor_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.beta]
        params.extend(self.state_proj1.parameters())
        params.extend(self.state_proj2.parameters())
        for head in self.hooks:
            params.extend(head.parameters())
        return params

    def critic_parameters(self) -> List[nn.Parameter]:
        return list(self.value_head.parameters())

    def num_actor_floats(self) -> int:
        return sum(p.numel() for p in self.actor_parameters())


class CityStatePolicyNet(CoEvRolePolicyNet):
    """Dedicated City-State Policy Network (CSNN v1, 2 hooks, 58,160 bytes)."""

    MAGIC = CSNN_MAGIC

    def __init__(
        self,
        init_beta: float = 1.0,
        use_hl_gauss: bool = False,
        hl_num_bins: int = 51,
        hl_range: Tuple[float, float] = (-20.0, 20.0),
        hl_sigma_ratio: float = 0.75,
        use_pre_rmsnorm: Optional[bool] = None,
    ) -> None:
        super().__init__(
            num_hooks=CS_NUM_HOOKS,
            magic=CSNN_MAGIC,
            init_beta=init_beta,
            use_hl_gauss=use_hl_gauss,
            hl_num_bins=hl_num_bins,
            hl_range=hl_range,
            hl_sigma_ratio=hl_sigma_ratio,
            use_pre_rmsnorm=use_pre_rmsnorm,
        )


class BarbarianPolicyNet(CoEvRolePolicyNet):
    """Dedicated Barbarian Policy Network (BRNN v1, 1 hook, 36,200 bytes)."""

    MAGIC = BRNN_MAGIC

    def __init__(
        self,
        init_beta: float = 1.0,
        use_hl_gauss: bool = False,
        hl_num_bins: int = 51,
        hl_range: Tuple[float, float] = (-20.0, 20.0),
        hl_sigma_ratio: float = 0.75,
        use_pre_rmsnorm: Optional[bool] = None,
    ) -> None:
        super().__init__(
            num_hooks=BARB_NUM_HOOKS,
            magic=BRNN_MAGIC,
            init_beta=init_beta,
            use_hl_gauss=use_hl_gauss,
            hl_num_bins=hl_num_bins,
            hl_range=hl_range,
            hl_sigma_ratio=hl_sigma_ratio,
            use_pre_rmsnorm=use_pre_rmsnorm,
        )


# ---------------------------------------------------------------------------
# Binary .cvnn Serialization / Deserialization (CSNN v1 & BRNN v1)
# ---------------------------------------------------------------------------
def serialize_cvnn_role_bytes(model: CoEvRolePolicyNet) -> bytes:
    m = model.module if hasattr(model, "module") else model
    header = HEADER_STRUCT_ROLE.pack(
        m.magic,
        COEV_VERSION,
        m.num_hooks,
        m.d_s,
        m.d_c,
        m.d_h,
        m.d_p,
        0,
    )
    arrays: List[np.ndarray] = []

    def push(t: torch.Tensor, expected_shape: Tuple[int, ...]) -> None:
        arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        if arr.shape != expected_shape:
            raise ValueError(f"Expected tensor shape {expected_shape}, got {arr.shape}")
        arrays.append(arr.reshape(-1))

    push(m.beta, (m.num_hooks,))
    push(m.state_proj1.weight, (m.d_h, m.d_s))
    push(m.state_proj1.bias, (m.d_h,))
    push(m.state_proj2.weight, (m.d_h, m.d_h))
    push(m.state_proj2.bias, (m.d_h,))
    for h in range(m.num_hooks):
        head = m.hooks[h]
        push(head.cand_proj.weight, (m.d_h, m.d_c))
        push(head.cand_proj.bias, (m.d_h,))
        push(head.pair_proj.weight, (m.d_p, 3 * m.d_h))
        push(head.pair_proj.bias, (m.d_p,))
        push(head.out_proj.weight.reshape(m.d_p), (m.d_p,))
        push(head.out_proj.bias.reshape(1), (1,))

    flat = np.concatenate(arrays).astype("<f4", copy=False)
    exp = expected_role_num_floats(m.num_hooks, m.d_s, m.d_c, m.d_h, m.d_p)
    if flat.size != exp:
        raise ValueError(f"Weight count mismatch: {flat.size} != {exp}")
    return header + flat.tobytes()


def export_cvnn_role(model: CoEvRolePolicyNet, path: Union[str, os.PathLike]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_cvnn_role_bytes(model)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return len(payload)


def load_cvnn_role_bytes(model: CoEvRolePolicyNet, data: bytes) -> CoEvRolePolicyNet:
    m = model.module if hasattr(model, "module") else model
    if len(data) < HEADER_STRUCT_ROLE.size:
        raise ValueError(f"Buffer too small for role .cvnn header: {len(data)} bytes")
    magic, version, num_hooks, d_s, d_c, d_h, d_p, _reserved = HEADER_STRUCT_ROLE.unpack_from(data, 0)
    if magic != m.magic:
        raise ValueError(f"Bad role magic: 0x{magic:08X} (expected 0x{m.magic:08X})")
    if version != COEV_VERSION:
        raise ValueError(f"Unsupported version: {version} (expected {COEV_VERSION})")
    if (num_hooks, d_s, d_c, d_h, d_p) != (m.num_hooks, m.d_s, m.d_c, m.d_h, m.d_p):
        raise ValueError(
            f"Shape mismatch: file={(num_hooks, d_s, d_c, d_h, d_p)} vs model={(m.num_hooks, m.d_s, m.d_c, m.d_h, m.d_p)}"
        )

    exp_floats = expected_role_num_floats(num_hooks, d_s, d_c, d_h, d_p)
    body = data[HEADER_STRUCT_ROLE.size :]
    if len(body) != exp_floats * 4:
        raise ValueError(f"Payload size mismatch: {len(body)} != {exp_floats * 4}")

    flat = np.frombuffer(body, dtype="<f4")
    offset = 0

    def pop(shape: Tuple[int, ...]) -> torch.Tensor:
        nonlocal offset
        n = int(np.prod(shape))
        arr = flat[offset : offset + n].reshape(shape).copy()
        offset += n
        return torch.from_numpy(arr)

    with torch.no_grad():
        m.beta.copy_(pop((m.num_hooks,)))
        m.state_proj1.weight.copy_(pop((m.d_h, m.d_s)))
        m.state_proj1.bias.copy_(pop((m.d_h,)))
        m.state_proj2.weight.copy_(pop((m.d_h, m.d_h)))
        m.state_proj2.bias.copy_(pop((m.d_h,)))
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


def load_cvnn_role(model: CoEvRolePolicyNet, path: Union[str, os.PathLike]) -> CoEvRolePolicyNet:
    return load_cvnn_role_bytes(model, Path(path).read_bytes())


# Convenience aliases
serialize_cvnn_cs_bytes = serialize_cvnn_role_bytes
export_cvnn_cs = export_cvnn_role
load_cvnn_cs = load_cvnn_role

serialize_cvnn_barb_bytes = serialize_cvnn_role_bytes
export_cvnn_barb = export_cvnn_role
load_cvnn_barb = load_cvnn_role


# ---------------------------------------------------------------------------
# Binary Trajectory Reader & Writer (MTR1 format)
# ---------------------------------------------------------------------------
@dataclass
class MinorTrajRecord:
    turn: int
    player_id: int
    role: int
    hook_id: int
    num_cands: int
    chosen_idx: int
    temp: float
    log_prob: float
    s: np.ndarray            # [D_S] float32
    outcome: np.ndarray      # [D_OUTCOME] float32
    base_scores: np.ndarray  # [num_cands] float32
    cands: np.ndarray        # [num_cands, D_C] float32
    episode_id: str = ""


def read_minor_traj_bytes(data: bytes, episode_id: str = "") -> List[MinorTrajRecord]:
    records: List[MinorTrajRecord] = []
    hdr_sz = TRAJ_HEADER_STRUCT_MINOR.size
    nbytes = len(data)
    pos = 0
    while pos + hdr_sz <= nbytes:
        (
            magic,
            turn,
            player_id,
            role,
            hook_id,
            num_cands,
            chosen_idx,
            _reserved,
            temp,
            log_prob,
        ) = TRAJ_HEADER_STRUCT_MINOR.unpack_from(data, pos)
        if magic != MTR1_MAGIC:
            raise ValueError(f"Corrupt MTR1 magic 0x{magic:08X} at byte {pos}")
        if num_cands == 0 or num_cands > MAX_CANDS:
            raise ValueError(f"Invalid num_cands={num_cands} at byte {pos}")

        pos += hdr_sz
        n_floats = D_S + D_OUTCOME + num_cands + num_cands * D_C
        payload_bytes = n_floats * 4
        if pos + payload_bytes > nbytes:
            break

        arr = np.frombuffer(data, dtype="<f4", count=n_floats, offset=pos).copy()
        pos += payload_bytes

        off = 0
        s = arr[off : off + D_S]
        off += D_S
        outcome = arr[off : off + D_OUTCOME]
        off += D_OUTCOME
        base_scores = arr[off : off + num_cands]
        off += num_cands
        cands = arr[off : off + num_cands * D_C].reshape(num_cands, D_C)

        records.append(
            MinorTrajRecord(
                turn=int(turn),
                player_id=int(player_id),
                role=int(role),
                hook_id=int(hook_id),
                num_cands=int(num_cands),
                chosen_idx=int(chosen_idx),
                temp=float(temp),
                log_prob=float(log_prob),
                s=s,
                outcome=outcome,
                base_scores=base_scores,
                cands=cands,
                episode_id=episode_id,
            )
        )
    return records


def pack_minor_traj_record(rec: MinorTrajRecord) -> bytes:
    hdr = TRAJ_HEADER_STRUCT_MINOR.pack(
        MTR1_MAGIC,
        int(rec.turn),
        int(rec.player_id),
        int(rec.role),
        int(rec.hook_id),
        int(rec.num_cands),
        int(rec.chosen_idx),
        0,
        float(rec.temp),
        float(rec.log_prob),
    )
    parts = [
        hdr,
        np.asarray(rec.s, dtype="<f4").reshape(D_S).tobytes(),
        np.asarray(rec.outcome, dtype="<f4").reshape(D_OUTCOME).tobytes(),
        np.asarray(rec.base_scores, dtype="<f4").reshape(rec.num_cands).tobytes(),
        np.asarray(rec.cands, dtype="<f4").reshape(rec.num_cands, D_C).tobytes(),
    ]
    return b"".join(parts)


def load_minor_trajectories(paths: Iterable[Union[str, os.PathLike]]) -> List[MinorTrajRecord]:
    out: List[MinorTrajRecord] = []
    for raw_path in paths:
        p = Path(raw_path)
        if p.exists():
            out.extend(read_minor_traj_bytes(p.read_bytes(), episode_id=p.stem))
    return out


# ---------------------------------------------------------------------------
# Role-Specific Reward Shaping & GAE
# ---------------------------------------------------------------------------
def parse_cs_survival_from_csvs(
    summary_csv: Optional[Union[str, Path, bytes, bytearray, memoryview]],
    events_csv: Optional[Union[str, Path, bytes, bytearray, memoryview]] = None,
) -> Tuple[Dict[int, bool], int]:
    """Derive City-State true end-of-game survival from summary.csv and events.csv.

    Returns (alive_at_end_by_pid, max_game_turn).
    - If a player appears at `max_turn` in `summary.csv`, survival is `alive > 0.5 and cities > 0`.
    - If a player's city is captured in `events.csv` (and not later liberated), mark `False`.
    """
    import io as _io
    alive_at_end: Dict[int, bool] = {}
    max_turn = 0

    def _open_src(src):
        if isinstance(src, (bytes, bytearray, memoryview)):
            return _io.StringIO(bytes(src).decode("utf-8", errors="replace"))
        return open(src, "r", newline="", encoding="utf-8")

    def _has_src(src) -> bool:
        if src is None:
            return False
        if isinstance(src, (bytes, bytearray, memoryview)):
            return len(src) > 0
        return Path(src).exists()

    summary_pids: set = set()
    if _has_src(summary_csv):
        rows_by_turn: Dict[int, List[Dict[str, str]]] = defaultdict(list)
        with _open_src(summary_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    t = int(float(row.get("turn") or 0))
                except ValueError:
                    continue
                if t > max_turn:
                    max_turn = t
                rows_by_turn[t].append(row)
        for row in rows_by_turn.get(max_turn, []):
            try:
                pid = int(float(row.get("player") or -1))
                alive_v = float(row.get("alive") or 0.0)
                cities_v = float(row.get("cities") or 1.0)
            except ValueError:
                continue
            if pid >= 0:
                alive_at_end[pid] = (alive_v > 0.5) and (cities_v > 0.0)
                summary_pids.add(pid)

    if _has_src(events_csv):
        with _open_src(events_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                etype = (row.get("type") or "").strip().lower()
                try:
                    pb = int(float(row.get("b") or -1))
                except ValueError:
                    pb = -1
                if pb < 0 or pb in summary_pids:
                    continue
                if etype == "capture":
                    alive_at_end[pb] = False
                elif etype in ("liberate", "liberated"):
                    alive_at_end[pb] = True

    return alive_at_end, max_turn


def compute_city_state_rewards(
    traj: Sequence[MinorTrajRecord],
    alive_at_end: Optional[Dict[int, bool]] = None,
    max_game_turn: Optional[int] = None,
) -> np.ndarray:
    """City-State rewards: survival, pop growth, walls/trait progress, invader kills,
    threatened-only siege defense, and active ally war-partnering.

    - Groups same-turn decisions (e.g. multiple CSH1_TACTICAL zones on the same turn) so
      every decision on turn T shares the true next-turn delta instead of getting zero delta.
    - Uses end-of-game `alive_at_end` (derived from summary.csv / events.csv) so a conquered
      City-State never receives the +1.50 survival bonus from its last live decision!
    """
    n = len(traj)
    rewards = np.zeros(n, dtype=np.float32)
    if n == 0:
        return rewards

    next_turn_outcome: List[np.ndarray] = [traj[t].outcome for t in range(n)]
    i = 0
    while i < n:
        j = i + 1
        while j < n and traj[j].turn == traj[i].turn:
            j += 1
        nxt_out = traj[j].outcome if j < n else traj[j - 1].outcome
        for k in range(i, j):
            next_turn_outcome[k] = nxt_out
        i = j

    for t in range(n):
        cur = traj[t].outcome
        nxt = next_turn_outcome[t]
        ally_at_war = float(traj[t].s[11]) > 0.5
        under_siege = float(traj[t].s[15]) > 0.5

        alive = float(nxt[0])
        d_pop = float(nxt[1] - cur[1])
        d_hp = float(nxt[2] - cur[2])
        hp_frac = float(nxt[2])
        d_mil = float(nxt[3] - cur[3])
        d_city_str = float(nxt[4] - cur[4])
        d_xp = max(0.0, float(nxt[5] - cur[5]))
        ally_war_contrib = float(nxt[6])
        siege_def_sig = float(nxt[7])

        r = 0.0
        r += 0.05 * alive
        r += 1.20 * d_hp
        r -= 0.40 * max(0.0, 1.0 - hp_frac)
        r += 0.35 * np.clip(d_pop, -3.0, 3.0)
        r += 1.20 * np.clip(d_city_str, -1.0, 2.0)
        r += 0.08 * min(d_xp, 25.0)
        if ally_at_war:
            r += 0.06 * min(d_xp, 25.0)
        r += 0.12 * np.clip(d_mil, -3.0, 3.0)
        r += 0.35 * siege_def_sig
        if under_siege and d_hp >= 0.0:
            r += 0.25
        r += 0.45 * ally_war_contrib
        rewards[t] = float(np.clip(r, -5.0, 5.0))

    pid = int(traj[-1].player_id)
    if alive_at_end is not None and pid in alive_at_end:
        survived = bool(alive_at_end[pid])
    elif (
        max_game_turn is not None
        and max_game_turn > 0
        and int(traj[-1].turn) < max_game_turn - 25
        and float(traj[-1].outcome[2]) < 0.5
    ):
        survived = False
    else:
        survived = float(traj[-1].outcome[0]) > 0.5
    rewards[-1] += 1.50 if survived else -2.00
    return rewards


def compute_barbarian_rewards(traj: Sequence[MinorTrajRecord]) -> np.ndarray:
    """Barbarian rewards: mayhem (pillaging, escorting captured civilians safely into camps,
    ambushing isolated units, camp persistence without passive turtling, anti-suicide).
    """
    n = len(traj)
    rewards = np.zeros(n, dtype=np.float32)
    if n == 0:
        return rewards

    for t in range(n):
        cur = traj[t].outcome
        nxt = traj[t + 1].outcome if (t + 1) < n else cur

        camps_now = float(nxt[0])
        d_camps = float(nxt[0] - cur[0])
        cur_units = float(cur[1])
        nxt_units = float(nxt[1])
        d_units = nxt_units - cur_units
        civs_now = float(nxt[2])
        d_civs = float(nxt[2] - cur[2])
        cur_pillage_tgts = float(cur[3])
        nxt_pillage_tgts = float(nxt[3])
        cur_hp = float(cur[4])
        hp_now = float(nxt[4])
        d_hp = hp_now - cur_hp
        enemy_engaged = float(nxt[5])
        d_xp = max(0.0, float(nxt[6] - cur[6]))
        civs_in_camp_now = float(nxt[7])
        d_civs_in_camp = float(nxt[7] - cur[7])

        r = 0.0
        # 1. Capturing & safely escorting exposed workers/settlers into barbarian camps
        if d_civs > 0.0:
            r += 0.80 * min(d_civs, 4.0)
        elif d_civs < 0.0:
            r -= 0.60 * min(-d_civs, 4.0)
        if d_civs_in_camp > 0.0:
            r += 2.20 * min(d_civs_in_camp, 4.0)
        elif d_civs_in_camp < 0.0:
            r -= 1.80 * min(-d_civs_in_camp, 4.0)
        r += 0.18 * min(civs_in_camp_now, 6.0)
        r += 0.04 * min(max(0.0, civs_now - civs_in_camp_now), 6.0)

        # 2. Pillaging improvements & trade routes:
        # Require d_units == 0 for HP-heal corroboration so new full-HP camp spawns cannot
        # trigger phantom pillage rewards, while crediting full-HP pillage/trade plunders
        # when cur_hp >= 0.95 and d_units >= 0.
        pillage_drop = max(0.0, cur_pillage_tgts - nxt_pillage_tgts)
        hp_heal_corroborated = (
            (d_hp > 0.01)
            and (d_units == 0.0)
            and (nxt_units * hp_now > cur_units * cur_hp + 0.01)
        )
        full_hp_plunder = (cur_hp >= 0.95) and (d_units >= 0.0)
        pillage_corroborated = hp_heal_corroborated or full_hp_plunder or (d_xp > 0.0) or (d_civs > 0.0)
        pillage_consumed = (
            pillage_drop
            if (pillage_drop > 0.0 and d_units >= 0.0 and pillage_corroborated)
            else 0.0
        )
        if pillage_consumed > 0.0:
            r += 0.65 * min(pillage_consumed, 3.0)

        # 3. Ambushing isolated units & combat disruption
        r += 0.16 * min(d_xp, 25.0)
        r += 0.08 * min(enemy_engaged, 6.0) * hp_now

        # 4. Camp persistence WITHOUT passive turtling
        active_mayhem = (
            (d_civs > 0.0)
            or (d_civs_in_camp > 0.0)
            or (pillage_consumed > 0.0)
            or (d_xp > 0.0)
            or (enemy_engaged > 0.0)
        )
        if active_mayhem:
            r += 0.22 * min(camps_now, 8.0) / 8.0
        elif cur_pillage_tgts > 0.0 and nxt_units >= 2.0:
            # Targets available and units healthy, but zero engagement -> passive turtling penalty
            r -= 0.18
        else:
            r += 0.08 * min(camps_now, 8.0) / 8.0

        if d_camps < 0.0:
            r -= 1.20 * min(-d_camps, 3.0)
        elif d_camps > 0.0:
            r += 0.60 * min(d_camps, 2.0)

        # 5. Anti-suicide into city bombardment
        if d_hp < -0.05:
            r -= 1.50 * min(-d_hp, 1.0)
        if d_units < 0.0:
            mayhem_offset = 0.5 * min(d_xp, 10.0) / 10.0 + min(max(0.0, d_civs_in_camp), 2.0)
            uncompensated_loss = max(0.0, (-d_units) - mayhem_offset)
            r -= 0.80 * min(uncompensated_loss, 4.0)

        rewards[t] = float(np.clip(r, -6.0, 6.0))

    final_camps = float(traj[-1].outcome[0])
    final_civs = float(traj[-1].outcome[2])
    final_civs_in_camp = float(traj[-1].outcome[7])
    rewards[-1] += (
        0.40 * min(final_camps, 5.0)
        + 0.60 * min(final_civs_in_camp, 4.0)
        + 0.15 * min(max(0.0, final_civs - final_civs_in_camp), 4.0)
    )
    return rewards


def group_role_trajectories(
    records: Sequence[MinorTrajRecord],
) -> Dict[Tuple[str, int], List[MinorTrajRecord]]:
    groups: Dict[Tuple[str, int], List[MinorTrajRecord]] = defaultdict(list)
    for rec in records:
        groups[(rec.episode_id, rec.player_id)].append(rec)
    for key in groups:
        groups[key].sort(key=lambda r: r.turn)
    return groups


def compute_role_returns(
    records: Sequence[MinorTrajRecord],
    role: int,
    gamma: float = 0.97,
    alive_at_end: Optional[Dict[int, bool]] = None,
    max_game_turn: Optional[int] = None,
) -> Tuple[List[MinorTrajRecord], np.ndarray]:
    """Compute discounted Monte-Carlo returns for a role's records in one episode."""
    groups = group_role_trajectories(records)
    ordered: List[MinorTrajRecord] = []
    returns_list: List[np.ndarray] = []
    for _key, traj in groups.items():
        if not traj:
            continue
        rews = (
            compute_city_state_rewards(traj, alive_at_end=alive_at_end, max_game_turn=max_game_turn)
            if role == ROLE_CITY_STATE
            else compute_barbarian_rewards(traj)
        )
        # Group traj (sorted by turn) into contiguous turn buckets T_0 < ... < T_{M-1},
        # take ONE turn reward per bucket (eliminating K-fold same-turn CS reward duplication),
        # discount backward once per turn via gamma ** max(1, T_{m+1} - T_m), and broadcast G_m
        # to all records on turn T_m.
        n_traj = len(traj)
        buckets: List[Tuple[int, int, int]] = []
        i = 0
        while i < n_traj:
            t_val = int(traj[i].turn)
            j = i + 1
            while j < n_traj and int(traj[j].turn) == t_val:
                j += 1
            buckets.append((t_val, i, j))
            i = j

        m_turns = len(buckets)
        turn_rets = np.zeros(m_turns, dtype=np.float32)
        running = 0.0
        for m in reversed(range(m_turns)):
            t_m, _s_idx, e_idx = buckets[m]
            r_m = float(rews[e_idx - 1])
            if m + 1 < m_turns:
                dt = max(1, buckets[m + 1][0] - t_m)
                running = r_m + (gamma ** dt) * running
            else:
                running = r_m
            turn_rets[m] = running

        rets = np.zeros(n_traj, dtype=np.float32)
        for m, (_t_m, s_idx, e_idx) in enumerate(buckets):
            rets[s_idx:e_idx] = turn_rets[m]
        ordered.extend(traj)
        returns_list.append(rets)
    if not ordered:
        return [], np.zeros(0, dtype=np.float32)
    return ordered, np.concatenate(returns_list, axis=0)
