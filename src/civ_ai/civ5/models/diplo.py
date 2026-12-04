"""Diplomacy & Alliance Collaboration Reranker (`policy_diplo.cvnn`, magic 'DPNN' v1).

Exact byte-for-byte PyTorch mirror of `CivDiploPolicy.h`:
  - `DiploCollabNet` (`policy_diplo.cvnn`, magic "DPNN" v1, 3 hooks):
      - DH0_ALLY_PACT (0): Declarations of Friendship, Defensive Pacts, Research Agreements
      - DH1_COOP_WAR  (1): Co-op War coalition join/propose
      - DH2_DEAL_EVAL (2): Trade & peace deal valuation modulation (5 discrete buckets)
  - Inputs: 24D empire state (`s`) + 10D personality (`z`) -> 34D context; 16D partner/proposal (`cands`)
  - Exported actor size: 36B header + 20,502 float32s = 82,044 bytes (~80.1 KB)
  - Decoupled training-only value head (`DiploValueHead`) NOT exported to `.cvnn`
  - Trajectory binary format: `DTR1` (20B packed header `<IHBBBBBBff` + float32 payloads)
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
# Binary Contract Constants (matches CivDiploPolicy.h byte-for-byte)
# ---------------------------------------------------------------------------
DPNN_MAGIC = 0x4E4E5044   # "DPNN" (little-endian)
DPNN_VERSION = 1
DTR1_MAGIC = 0x31525444   # "DTR1" (little-endian)

NUM_HOOKS = 3
DH0_ALLY_PACT = 0
DH1_COOP_WAR = 1
DH2_DEAL_EVAL = 2

PACT_DOF = 0
PACT_DP = 1
PACT_RA = 2

COOP_RESPOND = 0
COOP_PROPOSE = 1

DEAL_BUYING = 0
DEAL_SELLING = 1

D_S = 24
D_Z = 10
D_CTX = D_S + D_Z  # 34
D_C = 16
D_H = 48
D_P = 32
D_OUTCOME = 10
MAX_CANDS = 8
DEAL_NUM_BUCKETS = 5

WEIGHT_HEADER_STRUCT = struct.Struct("<9I")
assert WEIGHT_HEADER_STRUCT.size == 36

TRAJ_HEADER_STRUCT = struct.Struct("<IHBBBBBBff")
assert TRAJ_HEADER_STRUCT.size == 20


def expected_diplo_num_floats(
    num_hooks: int = NUM_HOOKS,
    d_s: int = D_S,
    d_z: int = D_Z,
    d_c: int = D_C,
    d_h: int = D_H,
    d_p: int = D_P,
) -> int:
    d_ctx = d_s + d_z
    beta_n = num_hooks
    enc_n = (d_h * d_ctx + d_h) + (d_h * d_h + d_h)
    per_hook = (d_h * d_c + d_h) + (d_p * (3 * d_h) + d_p) + d_p + 1
    return beta_n + enc_n + num_hooks * per_hook


def expected_diplo_cvnn_bytes(
    num_hooks: int = NUM_HOOKS,
    d_s: int = D_S,
    d_z: int = D_Z,
    d_c: int = D_C,
    d_h: int = D_H,
    d_p: int = D_P,
) -> int:
    return WEIGHT_HEADER_STRUCT.size + expected_diplo_num_floats(num_hooks, d_s, d_z, d_c, d_h, d_p) * 4


EXPECTED_FLOATS = expected_diplo_num_floats()
EXPECTED_CVNN_BYTES = expected_diplo_cvnn_bytes()
assert EXPECTED_FLOATS == 20502
assert EXPECTED_CVNN_BYTES == 82044


# ---------------------------------------------------------------------------
# Decoupled Training-Only Value Head (NOT exported to .cvnn)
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
    Eliminates unbounded scalar MSE explosions (e.g. Wave 6 diplo net.4 MaxAbs = 3.764).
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


class DiploValueHead(nn.Module):
    """Training-only decoupled critic taking (s, z, hook_id) -> scalar V(s, z, h)."""

    def __init__(
        self,
        d_s: int = D_S,
        d_z: int = D_Z,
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
        in_dim = d_s + d_z + num_hooks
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

    def _concat_inputs(self, s: torch.Tensor, z: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        hook_oh = F.one_hot(hook_id.long().clamp(0, self.num_hooks - 1), num_classes=self.num_hooks).to(dtype=s.dtype)
        return torch.cat([s, z, hook_oh], dim=-1)

    def forward(self, s: torch.Tensor, z: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        x = self._concat_inputs(s, z, hook_id)
        if self.use_hl_gauss:
            return self.hl_head.value(x)
        h = self.net(x)
        return self.v_out(h).squeeze(-1)

    def value_logits(self, s: torch.Tensor, z: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        x = self._concat_inputs(s, z, hook_id)
        if self.use_hl_gauss:
            return self.hl_head.logits(x)
        return self.v_out(self.net(x))

    def loss(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        hook_id: torch.Tensor,
        targets: torch.Tensor,
        huber_beta: float = 1.0,
    ) -> torch.Tensor:
        x = self._concat_inputs(s, z, hook_id)
        if self.use_hl_gauss:
            return self.hl_head.loss(x, targets)
        v_pred = self.v_out(self.net(x)).squeeze(-1)
        return F.smooth_l1_loss(v_pred, targets, beta=float(huber_beta))


class DiploHookHead(nn.Module):
    """Per-hook candidate encoder + pairwise interaction head matching CivDiploPolicy.h."""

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
        # h_s: [B, D_H], cands: [B, K, D_C]
        h_c = F.silu(self.cand_proj(cands))
        h_s_exp = h_s.unsqueeze(1).expand_as(h_c)
        pair_in = torch.cat([h_s_exp, h_c, h_s_exp * h_c], dim=-1)
        h_p = F.silu(self.pair_proj(pair_in))
        return self.out_proj(h_p).squeeze(-1)


class DiploCollabNet(nn.Module):
    """Actor-Critic Diplomacy & Alliance Collaboration Reranker (`DPNN` v1)."""

    def __init__(
        self,
        num_hooks: int = NUM_HOOKS,
        d_s: int = D_S,
        d_z: int = D_Z,
        d_c: int = D_C,
        d_h: int = D_H,
        d_p: int = D_P,
        init_beta: float = 1.0,
        use_hl_gauss: bool = False,
    ) -> None:
        super().__init__()
        self.num_hooks = int(num_hooks)
        self.d_s = int(d_s)
        self.d_z = int(d_z)
        self.d_ctx = self.d_s + self.d_z
        self.d_c = int(d_c)
        self.d_h = int(d_h)
        self.d_p = int(d_p)
        self.use_hl_gauss = bool(use_hl_gauss)

        self.beta = nn.Parameter(torch.full((self.num_hooks,), float(init_beta), dtype=torch.float32))
        self.state_proj1 = nn.Linear(self.d_ctx, self.d_h)
        self.state_proj2 = nn.Linear(self.d_h, self.d_h)
        for proj in (self.state_proj1, self.state_proj2):
            nn.init.kaiming_uniform_(proj.weight, a=0.0, nonlinearity="relu")
            nn.init.zeros_(proj.bias)

        self.hooks = nn.ModuleList(
            [DiploHookHead(d_c=self.d_c, d_h=self.d_h, d_p=self.d_p) for _ in range(self.num_hooks)]
        )
        self.value_head = DiploValueHead(
            d_s=self.d_s,
            d_z=self.d_z,
            num_hooks=self.num_hooks,
            hidden=96,
            use_hl_gauss=self.use_hl_gauss,
        )

    def encode_context(self, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        ctx = torch.cat([s, z], dim=-1)
        h1 = F.silu(self.state_proj1(ctx))
        return h1 + F.silu(self.state_proj2(h1))

    def score_hook(
        self,
        hook_id: int,
        s: torch.Tensor,
        z: torch.Tensor,
        base_scores: torch.Tensor,
        cands: torch.Tensor,
    ) -> torch.Tensor:
        """Compute reranked logits for a homogeneous batch of hook_id.

        Args:
            hook_id: 0 (DH0_ALLY_PACT), 1 (DH1_COOP_WAR), or 2 (DH2_DEAL_EVAL)
            s: [B, 24]
            z: [B, 10]
            base_scores: [B, K] (centered internally to match C++ ScoreCandidates)
            cands: [B, K, 16]
        Returns:
            logits: [B, K]
        """
        centered = base_scores - base_scores.max(dim=-1, keepdim=True).values
        h_s = self.encode_context(s, z)
        delta = self.hooks[hook_id](h_s, cands)
        return centered + self.beta[hook_id] * delta

    def value(self, s: torch.Tensor, z: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        return self.value_head(s, z, hook_id)

    def value_loss(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        hook_id: torch.Tensor,
        targets: torch.Tensor,
        huber_beta: float = 1.0,
    ) -> torch.Tensor:
        return self.value_head.loss(s, z, hook_id, targets, huber_beta=huber_beta)

    def actor_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.beta]
        params.extend(self.state_proj1.parameters())
        params.extend(self.state_proj2.parameters())
        for hook in self.hooks:
            params.extend(hook.parameters())
        return params

    def critic_parameters(self) -> List[nn.Parameter]:
        return list(self.value_head.parameters())

    def actor_param_count(self) -> int:
        return sum(p.numel() for p in self.actor_parameters())

    def pack_actor_weights(self) -> np.ndarray:
        """Pack actor weights into the exact flat float32 array expected by CivDiploPolicy.h."""
        parts: List[np.ndarray] = [
            self.beta.detach().cpu().numpy().astype(np.float32).reshape(-1),
            self.state_proj1.weight.detach().cpu().numpy().astype(np.float32).reshape(-1),
            self.state_proj1.bias.detach().cpu().numpy().astype(np.float32).reshape(-1),
            self.state_proj2.weight.detach().cpu().numpy().astype(np.float32).reshape(-1),
            self.state_proj2.bias.detach().cpu().numpy().astype(np.float32).reshape(-1),
        ]
        for hook in self.hooks:
            parts.extend([
                hook.cand_proj.weight.detach().cpu().numpy().astype(np.float32).reshape(-1),
                hook.cand_proj.bias.detach().cpu().numpy().astype(np.float32).reshape(-1),
                hook.pair_proj.weight.detach().cpu().numpy().astype(np.float32).reshape(-1),
                hook.pair_proj.bias.detach().cpu().numpy().astype(np.float32).reshape(-1),
                hook.out_proj.weight.detach().cpu().numpy().astype(np.float32).reshape(-1),
                hook.out_proj.bias.detach().cpu().numpy().astype(np.float32).reshape(-1),
            ])
        flat = np.concatenate(parts, axis=0)
        assert flat.dtype == np.float32
        assert flat.size == expected_diplo_num_floats(
            self.num_hooks, self.d_s, self.d_z, self.d_c, self.d_h, self.d_p
        )
        return flat

    def unpack_actor_weights(self, flat: np.ndarray) -> None:
        """Load flat float32 array from .cvnn into actor parameters."""
        arr = np.asarray(flat, dtype=np.float32).reshape(-1)
        exp = expected_diplo_num_floats(self.num_hooks, self.d_s, self.d_z, self.d_c, self.d_h, self.d_p)
        if arr.size != exp:
            raise ValueError(f"Expected {exp} floats, got {arr.size}")

        off = 0

        def take(shape: Tuple[int, ...]) -> torch.Tensor:
            nonlocal off
            n = int(np.prod(shape))
            t = torch.from_numpy(arr[off : off + n].copy()).view(*shape)
            off += n
            return t

        with torch.no_grad():
            self.beta.copy_(take((self.num_hooks,)))
            self.state_proj1.weight.copy_(take((self.d_h, self.d_ctx)))
            self.state_proj1.bias.copy_(take((self.d_h,)))
            self.state_proj2.weight.copy_(take((self.d_h, self.d_h)))
            self.state_proj2.bias.copy_(take((self.d_h,)))
            for hook in self.hooks:
                hook.cand_proj.weight.copy_(take((self.d_h, self.d_c)))
                hook.cand_proj.bias.copy_(take((self.d_h,)))
                hook.pair_proj.weight.copy_(take((self.d_p, 3 * self.d_h)))
                hook.pair_proj.bias.copy_(take((self.d_p,)))
                hook.out_proj.weight.copy_(take((1, self.d_p)))
                hook.out_proj.bias.copy_(take((1,)))
        assert off == exp


DiploPolicyNet = DiploCollabNet


# ---------------------------------------------------------------------------
# Binary .cvnn Export / Load ("DPNN" v1)
# ---------------------------------------------------------------------------
def save_diplo_cvnn(model: DiploCollabNet, path: Union[str, os.PathLike]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = WEIGHT_HEADER_STRUCT.pack(
        DPNN_MAGIC,
        DPNN_VERSION,
        model.num_hooks,
        model.d_s,
        model.d_z,
        model.d_c,
        model.d_h,
        model.d_p,
        0,
    )
    payload = model.pack_actor_weights().tobytes()
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(payload)
    os.replace(tmp_path, out_path)
    return out_path


def load_diplo_cvnn(
    path: Union[str, os.PathLike],
    model: Optional[DiploCollabNet] = None,
    use_hl_gauss: bool = False,
) -> DiploCollabNet:
    data = Path(path).read_bytes()
    if len(data) < WEIGHT_HEADER_STRUCT.size:
        raise ValueError(f"File too short for DPNN header: {len(data)} bytes")
    magic, version, num_hooks, d_s, d_z, d_c, d_h, d_p, _reserved = WEIGHT_HEADER_STRUCT.unpack_from(data, 0)
    if magic != DPNN_MAGIC:
        raise ValueError(f"Bad DPNN magic: 0x{magic:08X} (expected 0x{DPNN_MAGIC:08X})")
    if version != DPNN_VERSION:
        raise ValueError(f"Unsupported DPNN version: {version}")

    exp_bytes = expected_diplo_cvnn_bytes(num_hooks, d_s, d_z, d_c, d_h, d_p)
    if len(data) != exp_bytes:
        raise ValueError(f"DPNN byte size mismatch: got {len(data)}, expected {exp_bytes}")

    if model is None:
        model = DiploCollabNet(
            num_hooks=num_hooks, d_s=d_s, d_z=d_z, d_c=d_c, d_h=d_h, d_p=d_p, use_hl_gauss=use_hl_gauss
        )
    flat = np.frombuffer(data, dtype="<f4", offset=WEIGHT_HEADER_STRUCT.size)
    if not np.all(np.isfinite(flat)):
        raise ValueError("Non-finite weights found in DPNN file")
    model.unpack_actor_weights(flat)
    return model


# ---------------------------------------------------------------------------
# DTR1 Binary Trajectory Records
# ---------------------------------------------------------------------------
@dataclass
class DiploTrajRecord:
    turn: int
    player_id: int
    partner_id: int
    hook_id: int
    num_cands: int
    chosen_idx: int
    subtype: int
    temp: float
    log_prob: float
    s: np.ndarray            # [D_S] float32
    z: np.ndarray            # [D_Z] float32
    outcome: np.ndarray      # [D_OUTCOME] float32
    base_scores: np.ndarray  # [K] float32
    cands: np.ndarray        # [K, D_C] float32
    episode_id: str = ""


def write_dtr1_records(records: Sequence[DiploTrajRecord], path: Union[str, os.PathLike]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for r in records:
            hdr = TRAJ_HEADER_STRUCT.pack(
                DTR1_MAGIC,
                int(r.turn) & 0xFFFF,
                int(r.player_id) & 0xFF,
                int(r.partner_id) & 0xFF,
                int(r.hook_id) & 0xFF,
                int(r.num_cands) & 0xFF,
                int(r.chosen_idx) & 0xFF,
                int(r.subtype) & 0xFF,
                float(r.temp),
                float(r.log_prob),
            )
            f.write(hdr)
            f.write(np.asarray(r.s, dtype="<f4").reshape(D_S).tobytes())
            f.write(np.asarray(r.z, dtype="<f4").reshape(D_Z).tobytes())
            f.write(np.asarray(r.outcome, dtype="<f4").reshape(D_OUTCOME).tobytes())
            f.write(np.asarray(r.base_scores, dtype="<f4").reshape(r.num_cands).tobytes())
            f.write(np.asarray(r.cands, dtype="<f4").reshape(r.num_cands, D_C).tobytes())
    return out_path


def load_dtr1_bytes(
    data: Union[bytes, bytearray, memoryview], base_ep: str = "<bytes>"
) -> List[DiploTrajRecord]:
    mv = memoryview(data)
    n = len(mv)
    off = 0
    out: List[DiploTrajRecord] = []
    ep_idx = 0
    last_turn: Dict[int, int] = {}

    while off + TRAJ_HEADER_STRUCT.size <= n:
        magic, turn, pid, partner_id, hook_id, num_cands, chosen_idx, subtype, temp, log_prob = (
            TRAJ_HEADER_STRUCT.unpack_from(mv, off)
        )
        if magic != DTR1_MAGIC:
            raise ValueError(f"Bad DTR1 magic at offset {off}: 0x{magic:08X}")
        off += TRAJ_HEADER_STRUCT.size

        if num_cands <= 0 or num_cands > MAX_CANDS:
            raise ValueError(f"Invalid num_cands={num_cands} at offset {off}")

        payload_floats = D_S + D_Z + D_OUTCOME + num_cands + num_cands * D_C
        payload_bytes = payload_floats * 4
        if off + payload_bytes > n:
            break  # tolerate truncated tail record from abrupt shutdown

        arr = np.frombuffer(mv, dtype="<f4", count=payload_floats, offset=off).copy()
        off += payload_bytes

        p = 0
        s = arr[p : p + D_S]; p += D_S
        z = arr[p : p + D_Z]; p += D_Z
        outcome = arr[p : p + D_OUTCOME]; p += D_OUTCOME
        base_scores = arr[p : p + num_cands]; p += num_cands
        cands = arr[p : p + num_cands * D_C].reshape(num_cands, D_C)

        pid_i = int(pid)
        turn_i = int(turn)
        if pid_i in last_turn and turn_i < last_turn[pid_i]:
            ep_idx += 1
            last_turn.clear()
        last_turn[pid_i] = turn_i
        episode_id = f"{base_ep}#ep{ep_idx}"

        out.append(
            DiploTrajRecord(
                turn=turn_i,
                player_id=pid_i,
                partner_id=int(partner_id),
                hook_id=int(hook_id),
                num_cands=int(num_cands),
                chosen_idx=int(chosen_idx),
                subtype=int(subtype),
                temp=float(temp),
                log_prob=float(log_prob),
                s=s,
                z=z,
                outcome=outcome,
                base_scores=base_scores,
                cands=cands,
                episode_id=episode_id,
            )
        )
    return out


def load_dtr1_records(path: Union[str, os.PathLike]) -> List[DiploTrajRecord]:
    p_obj = Path(path)
    return load_dtr1_bytes(p_obj.read_bytes(), base_ep=str(p_obj))
