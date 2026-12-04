"""Economic & Great Person Reranker (`policy_econ.cvnn`, magic 'ECNN' v1).

Exact byte-for-byte PyTorch mirror of `CivEconPolicy.h`:
  - `EconPolicyNet` (`policy_econ.cvnn`, magic "ECNN" v1, 3 hooks):
      - EH0_TRADE_ROUTE      (0): International vs internal food/prod/wonder trade route reranker
      - EH1_GOLD_FAITH_ALLOC (1): Gold hurry/investment priority & Faith GP purchase allocation
      - EH2_GREAT_PERSON     (2): Great Person bulb vs tile improvement vs Great Work / Golden Age
  - Inputs: 24D empire economy state (`s`) + 10D personality (`z`) -> 34D context; 16D candidate (`cands`)
  - Exported actor size: 36B header + 16,998 float32s = 68,028 bytes (~66.4 KiB / ~68.0 KB < 80 KB)
  - Decoupled training-only HL-Gauss distributional value head (`EconValueHead`) NOT exported to `.cvnn`
  - Trajectory binary format: `ETR1` (20B packed header `<IHBBBBBBff` + float32 payloads)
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
# Binary Contract Constants (matches CivEconPolicy.h byte-for-byte)
# ---------------------------------------------------------------------------
ECNN_MAGIC = 0x4E4E4345   # "ECNN" (little-endian)
ECNN_VERSION = 1
ETR1_MAGIC = 0x31525445   # "ETR1" (little-endian)

NUM_HOOKS = 3
EH0_TRADE_ROUTE = 0
EH1_GOLD_FAITH_ALLOC = 1
EH2_GREAT_PERSON = 2

ALLOC_GOLD_HURRY = 0
ALLOC_FAITH_GP = 1

GP_SCIENTIST = 0
GP_ENGINEER = 1
GP_MERCHANT = 2
GP_WRITER = 3
GP_ARTIST = 4
GP_MUSICIAN = 5
GP_GENERAL = 6
GP_ADMIRAL = 7
GP_PROPHET = 8
GP_DIPLOMAT = 9

D_S = 24
D_Z = 10
D_CTX = D_S + D_Z  # 34
D_C = 16
D_H = 48
D_P = 24
D_OUTCOME = 10
MAX_CANDS = 16

WEIGHT_HEADER_STRUCT = struct.Struct("<9I")
assert WEIGHT_HEADER_STRUCT.size == 36

TRAJ_HEADER_STRUCT = struct.Struct("<IHBBBBBBff")
assert TRAJ_HEADER_STRUCT.size == 20


def expected_econ_num_floats(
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


def expected_econ_cvnn_bytes(
    num_hooks: int = NUM_HOOKS,
    d_s: int = D_S,
    d_z: int = D_Z,
    d_c: int = D_C,
    d_h: int = D_H,
    d_p: int = D_P,
) -> int:
    return WEIGHT_HEADER_STRUCT.size + expected_econ_num_floats(num_hooks, d_s, d_z, d_c, d_h, d_p) * 4


EXPECTED_FLOATS = expected_econ_num_floats()
EXPECTED_CVNN_BYTES = expected_econ_cvnn_bytes()
assert EXPECTED_FLOATS == 16998
assert EXPECTED_CVNN_BYTES == 68028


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
    target_probs = hl_gauss_targets(y, supports, sigma)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Decoupled Training-Only HL-Gauss Value Head (NOT exported to .cvnn)
# ---------------------------------------------------------------------------
class EconValueHead(nn.Module):
    """Training-only decoupled HL-Gauss critic taking (s, z, hook_id) -> logits [B, K] / E[V]."""

    def __init__(
        self,
        d_s: int = D_S,
        d_z: int = D_Z,
        num_hooks: int = NUM_HOOKS,
        hidden: int = 96,
        hl_num_bins: int = 51,
        v_min: float = -20.0,
        v_max: float = 20.0,
        sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.num_hooks = int(num_hooks)
        self.hl_num_bins = int(hl_num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        bin_width = (self.v_max - self.v_min) / max(1, self.hl_num_bins - 1)
        self.hl_sigma = float(sigma_ratio * bin_width)
        self.register_buffer(
            "supports",
            torch.linspace(self.v_min, self.v_max, self.hl_num_bins, dtype=torch.float32),
            persistent=False,
        )

        in_dim = d_s + d_z + self.num_hooks
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.v_logits = nn.Linear(hidden, self.hl_num_bins)
        nn.init.orthogonal_(self.v_logits.weight, gain=0.1)
        nn.init.zeros_(self.v_logits.bias)

    def forward_logits(self, s: torch.Tensor, z: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        hook_oh = F.one_hot(hook_id.long().clamp(0, self.num_hooks - 1), num_classes=self.num_hooks).to(dtype=s.dtype)
        h = self.net(torch.cat([s, z, hook_oh], dim=-1))
        return self.v_logits(h)

    def forward(self, s: torch.Tensor, z: torch.Tensor, hook_id: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(s, z, hook_id)
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.supports.to(device=logits.device)).sum(dim=-1)

    def loss(self, s: torch.Tensor, z: torch.Tensor, hook_id: torch.Tensor, returns: torch.Tensor, use_hl_gauss: bool = True) -> torch.Tensor:
        logits = self.forward_logits(s, z, hook_id)
        if use_hl_gauss:
            return hl_gauss_loss(logits, returns, self.supports, self.hl_sigma)
        probs = F.softmax(logits.float(), dim=-1)
        v_pred = (probs * self.supports.to(device=logits.device)).sum(dim=-1)
        return F.mse_loss(v_pred, returns.float())


class EconHookHead(nn.Module):
    """Per-hook candidate encoder + pairwise interaction head matching CivEconPolicy.h."""

    def __init__(self, d_c: int = D_C, d_h: int = D_H, d_p: int = D_P) -> None:
        super().__init__()
        self.cand_proj = nn.Linear(d_c, d_h)
        self.pair_proj = nn.Linear(3 * d_h, d_p)
        self.out_proj = nn.Linear(d_p, 1)

        nn.init.kaiming_uniform_(self.cand_proj.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.cand_proj.bias)
        nn.init.kaiming_uniform_(self.pair_proj.weight, a=0.0, nonlinearity="relu")
        nn.init.zeros_(self.pair_proj.bias)
        nn.init.orthogonal_(self.out_proj.weight, gain=0.5)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h_s: torch.Tensor, cands: torch.Tensor) -> torch.Tensor:
        # h_s: [B, D_H], cands: [B, K, D_C]
        h_c = F.silu(self.cand_proj(cands))
        h_s_exp = h_s.unsqueeze(1).expand_as(h_c)
        pair_in = torch.cat([h_s_exp, h_c, h_s_exp * h_c], dim=-1)
        h_p = F.silu(self.pair_proj(pair_in))
        return self.out_proj(h_p).squeeze(-1)


class EconPolicyNet(nn.Module):
    """Actor-Critic Economic & Great Person Reranker (`ECNN` v1)."""

    def __init__(
        self,
        num_hooks: int = NUM_HOOKS,
        d_s: int = D_S,
        d_z: int = D_Z,
        d_c: int = D_C,
        d_h: int = D_H,
        d_p: int = D_P,
        init_beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_hooks = int(num_hooks)
        self.d_s = int(d_s)
        self.d_z = int(d_z)
        self.d_ctx = self.d_s + self.d_z
        self.d_c = int(d_c)
        self.d_h = int(d_h)
        self.d_p = int(d_p)

        self.beta = nn.Parameter(torch.full((self.num_hooks,), float(init_beta), dtype=torch.float32))
        self.state_proj1 = nn.Linear(self.d_ctx, self.d_h)
        self.state_proj2 = nn.Linear(self.d_h, self.d_h)
        for proj in (self.state_proj1, self.state_proj2):
            nn.init.kaiming_uniform_(proj.weight, a=0.0, nonlinearity="relu")
            nn.init.zeros_(proj.bias)

        self.hooks = nn.ModuleList(
            [EconHookHead(d_c=self.d_c, d_h=self.d_h, d_p=self.d_p) for _ in range(self.num_hooks)]
        )
        self.value_head = EconValueHead(d_s=self.d_s, d_z=self.d_z, num_hooks=self.num_hooks, hidden=96)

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
            hook_id: 0 (EH0_TRADE_ROUTE), 1 (EH1_GOLD_FAITH_ALLOC), 2 (EH2_GREAT_PERSON)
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
        """Pack actor weights into the exact flat float32 array expected by CivEconPolicy.h."""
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
        assert flat.size == expected_econ_num_floats(
            self.num_hooks, self.d_s, self.d_z, self.d_c, self.d_h, self.d_p
        )
        return flat

    def unpack_actor_weights(self, flat: np.ndarray) -> None:
        """Load flat float32 array from .cvnn into actor parameters."""
        arr = np.asarray(flat, dtype=np.float32).reshape(-1)
        exp = expected_econ_num_floats(self.num_hooks, self.d_s, self.d_z, self.d_c, self.d_h, self.d_p)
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


# ---------------------------------------------------------------------------
# Binary .cvnn Export / Load ("ECNN" v1)
# ---------------------------------------------------------------------------
def save_econ_cvnn(model: EconPolicyNet, path: Union[str, os.PathLike]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flat = model.pack_actor_weights()
    if not np.all(np.isfinite(flat)):
        raise ValueError("Refusing to export non-finite weights to ECNN file")
    header = WEIGHT_HEADER_STRUCT.pack(
        ECNN_MAGIC,
        ECNN_VERSION,
        model.num_hooks,
        model.d_s,
        model.d_z,
        model.d_c,
        model.d_h,
        model.d_p,
        0,
    )
    payload = flat.astype("<f4", copy=False).tobytes()
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(payload)
    os.replace(tmp_path, out_path)
    return out_path


def load_econ_cvnn(
    path: Union[str, os.PathLike],
    model: Optional[EconPolicyNet] = None,
) -> EconPolicyNet:
    data = Path(path).read_bytes()
    if len(data) < WEIGHT_HEADER_STRUCT.size:
        raise ValueError(f"File too short for ECNN header: {len(data)} bytes")
    magic, version, num_hooks, d_s, d_z, d_c, d_h, d_p, _reserved = WEIGHT_HEADER_STRUCT.unpack_from(data, 0)
    if magic != ECNN_MAGIC:
        raise ValueError(f"Bad ECNN magic: 0x{magic:08X} (expected 0x{ECNN_MAGIC:08X})")
    if version != ECNN_VERSION:
        raise ValueError(f"Unsupported ECNN version: {version}")

    exp_bytes = expected_econ_cvnn_bytes(num_hooks, d_s, d_z, d_c, d_h, d_p)
    if len(data) != exp_bytes:
        raise ValueError(f"ECNN byte size mismatch: got {len(data)}, expected {exp_bytes}")

    if model is None:
        model = EconPolicyNet(num_hooks=num_hooks, d_s=d_s, d_z=d_z, d_c=d_c, d_h=d_h, d_p=d_p)
    flat = np.frombuffer(data, dtype="<f4", offset=WEIGHT_HEADER_STRUCT.size)
    if not np.all(np.isfinite(flat)):
        raise ValueError("Non-finite weights found in ECNN file")
    model.unpack_actor_weights(flat)
    return model


# ---------------------------------------------------------------------------
# ETR1 Binary Trajectory Records
# ---------------------------------------------------------------------------
@dataclass
class EconTrajRecord:
    turn: int
    player_id: int
    hook_id: int
    subtype: int
    num_cands: int
    chosen_idx: int
    temp: float
    log_prob: float
    s: np.ndarray            # [D_S] float32
    z: np.ndarray            # [D_Z] float32
    outcome: np.ndarray      # [D_OUTCOME] float32
    base_scores: np.ndarray  # [K] float32
    cands: np.ndarray        # [K, D_C] float32
    episode_id: str = ""


def write_etr1_records(records: Sequence[EconTrajRecord], path: Union[str, os.PathLike]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for r in records:
            hdr = TRAJ_HEADER_STRUCT.pack(
                ETR1_MAGIC,
                int(r.turn) & 0xFFFF,
                int(r.player_id) & 0xFF,
                int(r.hook_id) & 0xFF,
                int(r.subtype) & 0xFF,
                int(r.num_cands) & 0xFF,
                int(r.chosen_idx) & 0xFF,
                0,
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


def load_etr1_bytes(
    data: Union[bytes, bytearray, memoryview], base_ep: str = "<bytes>"
) -> List[EconTrajRecord]:
    mv = memoryview(data)
    n = len(mv)
    off = 0
    out: List[EconTrajRecord] = []
    ep_idx = 0
    last_turn: Dict[int, int] = {}

    while off + TRAJ_HEADER_STRUCT.size <= n:
        magic, turn, pid, hook_id, subtype, num_cands, chosen_idx, _reserved, temp, log_prob = (
            TRAJ_HEADER_STRUCT.unpack_from(mv, off)
        )
        if magic != ETR1_MAGIC:
            raise ValueError(f"Bad ETR1 magic at offset {off}: 0x{magic:08X}")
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
            EconTrajRecord(
                turn=turn_i,
                player_id=pid_i,
                hook_id=int(hook_id),
                subtype=int(subtype),
                num_cands=int(num_cands),
                chosen_idx=int(chosen_idx),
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


def load_etr1_records(path: Union[str, os.PathLike]) -> List[EconTrajRecord]:
    p = Path(path)
    return load_etr1_bytes(p.read_bytes(), base_ep=p.name)
