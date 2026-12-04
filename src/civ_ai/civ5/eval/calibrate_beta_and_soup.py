#!/usr/bin/env python3
"""Free-Lunch `beta[0..6]` Calibrator & Same-Basin EMA Soup Tool for CVN3 (v3-SimBa).

Standalone, zero-dependency (NumPy + struct + stdlib only) binary inspector and
manipulator for Civ 5 Neural Policy v3-SimBa `.cvnn` (`CVN3`, 4,279,484 B) files.

Binary layout matches `v3/model_v3.py` and `v3/CivNeuralPolicyV3.h` byte-for-byte:
  - 64-byte little-endian header: `<16I` (magic=0x334E5643 "CVN3", version=3, dims...)
  - 1,069,855 contiguous little-endian float32 weights (4,279,420 B, 83 tensors)
  - Total canonical file size: 4,279,484 B
  - `beta[0..6]`           : float offset [0..7),         byte offset [64..92)
  - `cand_attn.gamma_attn` : float offset [576151..576152), byte offset [2304668..2304672)

Subcommands:
  inspect     Print exact `beta[0..6]`, `gamma_attn`, L2 weight norm, SHA-256,
              and optional full 83-tensor offset/norm table.
  soup        Linearly interpolate 2+ same-basin `CVN3` files with normalized
              weights (`sum(w_i * tensor_i)`), strict header/size/finite checks.
  scale-beta  Scale or override `beta[0..6]` (clamped safely to `[0.0, 3.0]`,
              all other 1,069,848 floats bit-identical) OR generate a 7-candidate
              calibration grid via `--generate-grid <out_dir>` ready for parallel
              GCP evaluation (0.00 ms runtime overhead).

Examples:
  python calibrate_beta_and_soup.py inspect policy_ema.cvnn
  python calibrate_beta_and_soup.py inspect policy_ema.cvnn --tensors --json

  python calibrate_beta_and_soup.py soup policy_ema.cvnn policy_live.cvnn -o soup_50_50.cvnn
  python calibrate_beta_and_soup.py soup a.cvnn b.cvnn c.cvnn --weights 0.5 0.3 0.2 -o soup.cvnn

  python calibrate_beta_and_soup.py scale-beta policy_ema.cvnn -o scaled.cvnn --scale 0.85
  python calibrate_beta_and_soup.py scale-beta policy_ema.cvnn -o cons.cvnn --scale-hook H4=0.70 H5=0.70
  python calibrate_beta_and_soup.py scale-beta policy_ema.cvnn -o set.cvnn --set 1.2,1.2,1.2,1.0,0.75,0.75,1.0
  python calibrate_beta_and_soup.py scale-beta policy_ema.cvnn --soup-with policy_live.cvnn --generate-grid ./grid_out
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Exact CVN3 Binary Contract Constants (matching v3/model_v3.py & CivNeuralPolicyV3.h)
# ---------------------------------------------------------------------------
CVNN_V3_MAGIC = 0x334E5643  # "CVN3" (little-endian)
CVNN_V3_VERSION = 3

HEADER_STRUCT_V3 = struct.Struct("<16I")
HEADER_BYTES = HEADER_STRUCT_V3.size  # 64 bytes
assert HEADER_BYTES == 64

HEADER_FIELD_NAMES: Tuple[str, ...] = (
    "magic",
    "version",
    "num_hooks",
    "num_civs",
    "d_civ",
    "d_z",
    "d_m",
    "d_s",
    "d_c",
    "d_h",
    "d_ff",
    "num_blocks",
    "d_p",
    "attn_heads",
    "attn_dim",
    "reserved",
)

# Canonical v3-SimBa dimensions
NUM_HOOKS = 7
NUM_CIVS = 48
D_CIV = 16
D_Z = 10
D_M = 32
D_S_EMPIRE = 36
D_S = 48
D_C = 24
D_H = 224
D_FF = 336
NUM_BLOCKS = 3
D_P = 96
ATTN_HEADS = 4
ATTN_DIM = 64

HOOK_NAMES: Tuple[str, ...] = (
    "H0_CITY_PROD",
    "H1_TECH",
    "H2_POLICY",
    "H3_MILITARY_NAVAL_OP",
    "H4_WAR_DEC_PEACE",
    "H5_SETTLE",
    "H6_TACTICAL_TEMPO",
)

HOOK_SHORT_NAMES: Tuple[str, ...] = (
    "CITY_PROD",
    "TECH",
    "POLICY",
    "MILITARY_NAVAL_OP",
    "WAR_DEC_PEACE",
    "SETTLE",
    "TACTICAL_TEMPO",
)

# Hard safety clamp for `scale-beta`
SAFE_BETA_MIN = 0.0
SAFE_BETA_MAX = 3.0
# Runtime clamp enforced by CivNeuralPolicyV3.h (`ClampF(w.beta[h], 0.5f, 3.0f)`) & export_cvnn_v3
RUNTIME_BETA_MIN = 0.5
RUNTIME_BETA_MAX = 3.0

CANONICAL_CVNN_V3_FLOATS = 1_069_855
CANONICAL_CVNN_V3_NON_BETA_FLOATS = CANONICAL_CVNN_V3_FLOATS - NUM_HOOKS  # 1,069,848
CANONICAL_CVNN_V3_BYTES = HEADER_BYTES + CANONICAL_CVNN_V3_FLOATS * 4    # 4,279,484
CANONICAL_BETA_FLOAT_OFFSET = 0
CANONICAL_BETA_BYTE_OFFSET = 64
CANONICAL_GAMMA_ATTN_FLOAT_OFFSET = 576_151
CANONICAL_GAMMA_ATTN_BYTE_OFFSET = HEADER_BYTES + CANONICAL_GAMMA_ATTN_FLOAT_OFFSET * 4  # 2,304,668


@dataclass(frozen=True)
class CVN3Header:
    magic: int
    version: int
    num_hooks: int
    num_civs: int
    d_civ: int
    d_z: int
    d_m: int
    d_s: int
    d_c: int
    d_h: int
    d_ff: int
    num_blocks: int
    d_p: int
    attn_heads: int
    attn_dim: int
    reserved: int

    def as_tuple(self) -> Tuple[int, ...]:
        return (
            self.magic,
            self.version,
            self.num_hooks,
            self.num_civs,
            self.d_civ,
            self.d_z,
            self.d_m,
            self.d_s,
            self.d_c,
            self.d_h,
            self.d_ff,
            self.num_blocks,
            self.d_p,
            self.attn_heads,
            self.attn_dim,
            self.reserved,
        )

    def as_dict(self) -> Dict[str, int]:
        return dict(zip(HEADER_FIELD_NAMES, self.as_tuple()))

    def pack(self) -> bytes:
        return HEADER_STRUCT_V3.pack(*self.as_tuple())

    @classmethod
    def unpack(cls, raw: bytes) -> "CVN3Header":
        if len(raw) < HEADER_BYTES:
            raise ValueError(f"Buffer too small for CVN3 header: {len(raw)} B < {HEADER_BYTES} B")
        fields = HEADER_STRUCT_V3.unpack_from(raw, 0)
        hdr = cls(*fields)
        if hdr.magic != CVNN_V3_MAGIC:
            raise ValueError(
                f"Bad CVN3 magic: 0x{hdr.magic:08X} (expected 0x{CVNN_V3_MAGIC:08X} 'CVN3')"
            )
        if hdr.version != CVNN_V3_VERSION:
            raise ValueError(
                f"Unsupported CVN3 version: {hdr.version} (expected {CVNN_V3_VERSION})"
            )
        if hdr.attn_heads == 0 or (hdr.attn_dim % hdr.attn_heads) != 0:
            raise ValueError(
                f"Invalid attention dims in header: attn_dim={hdr.attn_dim}, attn_heads={hdr.attn_heads}"
            )
        return hdr

    def expected_num_floats(self) -> int:
        d_in_m = D_S_EMPIRE + self.d_z + self.d_civ + self.d_m
        d_in_s = self.d_s + self.d_m + self.d_z + self.d_civ

        beta_n = self.num_hooks
        civ_n = self.num_civs * self.d_civ
        gru_n = 2 * (self.d_m * d_in_m + self.d_m)
        trunk_in_n = self.d_h * d_in_s + self.d_h
        per_block_n = (
            self.d_h
            + (self.d_ff * self.d_h + self.d_ff)
            + (self.d_h * self.d_ff + self.d_h)
        )
        blocks_n = self.num_blocks * per_block_n
        final_film_n = self.d_h + (2 * self.d_h * self.d_z) + (2 * self.d_h)
        attn_n = self.d_h + 5 * (self.attn_dim * self.d_h) + (self.d_h * self.attn_dim) + 1
        per_hook_n = (
            (self.d_h * self.d_c + self.d_h)
            + self.d_h
            + (self.d_p * 3 * self.d_h + self.d_p)
            + (self.d_p + 1)
        )
        return (
            beta_n
            + civ_n
            + gru_n
            + trunk_in_n
            + blocks_n
            + final_film_n
            + attn_n
            + self.num_hooks * per_hook_n
        )

    def expected_num_bytes(self) -> int:
        return HEADER_BYTES + self.expected_num_floats() * 4

    def is_canonical(self) -> bool:
        return (
            self.magic == CVNN_V3_MAGIC
            and self.version == CVNN_V3_VERSION
            and self.num_hooks == NUM_HOOKS
            and self.num_civs == NUM_CIVS
            and self.d_civ == D_CIV
            and self.d_z == D_Z
            and self.d_m == D_M
            and self.d_s == D_S
            and self.d_c == D_C
            and self.d_h == D_H
            and self.d_ff == D_FF
            and self.num_blocks == NUM_BLOCKS
            and self.d_p == D_P
            and self.attn_heads == ATTN_HEADS
            and self.attn_dim == ATTN_DIM
        )


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: Tuple[int, ...]
    float_offset: int
    numel: int

    @property
    def byte_offset(self) -> int:
        return HEADER_BYTES + self.float_offset * 4

    @property
    def byte_size(self) -> int:
        return self.numel * 4


def build_cvn3_tensor_layout(header: CVN3Header) -> List[TensorSpec]:
    """Return exact ordered list of every float32 tensor in `CVN3` matching `v3/model_v3.py`."""
    d_in_m = D_S_EMPIRE + header.d_z + header.d_civ + header.d_m
    d_in_s = header.d_s + header.d_m + header.d_z + header.d_civ

    specs: List[TensorSpec] = []
    offset = 0

    def add(name: str, shape: Tuple[int, ...]) -> None:
        nonlocal offset
        numel = 1
        for dim in shape:
            numel *= int(dim)
        specs.append(TensorSpec(name=name, shape=shape, float_offset=offset, numel=numel))
        offset += numel

    # 1. beta [NUM_HOOKS]
    add("beta", (header.num_hooks,))
    # 2. civ_emb [NUM_CIVS, D_CIV]
    add("civ_emb.weight", (header.num_civs, header.d_civ))
    # 3. Turn Plan Memory GRU
    add("plan_gru.gate_proj.weight", (header.d_m, d_in_m))
    add("plan_gru.gate_proj.bias", (header.d_m,))
    add("plan_gru.cand_proj.weight", (header.d_m, d_in_m))
    add("plan_gru.cand_proj.bias", (header.d_m,))
    # 4. SimBa Pre-RMSNorm Residual State Trunk + Final RMSNorm + 10D FiLM
    add("state_in.weight", (header.d_h, d_in_s))
    add("state_in.bias", (header.d_h,))
    for b in range(header.num_blocks):
        add(f"state_blocks.{b}.rms.weight", (header.d_h,))
        add(f"state_blocks.{b}.fc1.weight", (header.d_ff, header.d_h))
        add(f"state_blocks.{b}.fc1.bias", (header.d_ff,))
        add(f"state_blocks.{b}.fc2.weight", (header.d_h, header.d_ff))
        add(f"state_blocks.{b}.fc2.bias", (header.d_h,))
    add("final_rms.weight", (header.d_h,))
    add("film_proj.weight", (2 * header.d_h, header.d_z))
    add("film_proj.bias", (2 * header.d_h,))
    # 5. State-Conditioned Cross-Candidate Self-Attention (ReZero)
    add("cand_attn.attn_rms", (header.d_h,))
    add("cand_attn.q_proj.weight", (header.attn_dim, header.d_h))
    add("cand_attn.k_proj.weight", (header.attn_dim, header.d_h))
    add("cand_attn.v_proj.weight", (header.attn_dim, header.d_h))
    add("cand_attn.state_q_proj.weight", (header.attn_dim, header.d_h))
    add("cand_attn.state_k_proj.weight", (header.attn_dim, header.d_h))
    add("cand_attn.o_proj.weight", (header.d_h, header.attn_dim))
    add("cand_attn.gamma_attn", (1,))
    # 6. Per-Hook Candidate & Pairwise Heads
    for h in range(header.num_hooks):
        add(f"hooks.{h}.cand_proj.weight", (header.d_h, header.d_c))
        add(f"hooks.{h}.cand_proj.bias", (header.d_h,))
        add(f"hooks.{h}.cand_rms.weight", (header.d_h,))
        add(f"hooks.{h}.pair_proj.weight", (header.d_p, 3 * header.d_h))
        add(f"hooks.{h}.pair_proj.bias", (header.d_p,))
        add(f"hooks.{h}.out_proj.weight", (1, header.d_p))
        add(f"hooks.{h}.out_proj.bias", (1,))

    exp = header.expected_num_floats()
    if offset != exp:
        raise RuntimeError(f"Internal layout mismatch: {offset} != {exp}")
    return specs


# Sanity check canonical layout at import time
_CANONICAL_HEADER = CVN3Header(
    CVNN_V3_MAGIC,
    CVNN_V3_VERSION,
    NUM_HOOKS,
    NUM_CIVS,
    D_CIV,
    D_Z,
    D_M,
    D_S,
    D_C,
    D_H,
    D_FF,
    NUM_BLOCKS,
    D_P,
    ATTN_HEADS,
    ATTN_DIM,
    0,
)
_CANONICAL_LAYOUT = build_cvn3_tensor_layout(_CANONICAL_HEADER)
_CANONICAL_BY_NAME = {spec.name: spec for spec in _CANONICAL_LAYOUT}
assert _CANONICAL_HEADER.expected_num_floats() == CANONICAL_CVNN_V3_FLOATS
assert _CANONICAL_HEADER.expected_num_bytes() == CANONICAL_CVNN_V3_BYTES
assert _CANONICAL_BY_NAME["beta"].float_offset == CANONICAL_BETA_FLOAT_OFFSET
assert _CANONICAL_BY_NAME["beta"].byte_offset == CANONICAL_BETA_BYTE_OFFSET
assert _CANONICAL_BY_NAME["cand_attn.gamma_attn"].float_offset == CANONICAL_GAMMA_ATTN_FLOAT_OFFSET
assert _CANONICAL_BY_NAME["cand_attn.gamma_attn"].byte_offset == CANONICAL_GAMMA_ATTN_BYTE_OFFSET


@dataclass
class CVN3ModelData:
    header: CVN3Header
    weights: np.ndarray  # 1D contiguous little-endian float32 (<f4)
    sha256: str
    path: Optional[Path] = None

    @property
    def num_bytes(self) -> int:
        return HEADER_BYTES + int(self.weights.size) * 4

    def layout(self) -> List[TensorSpec]:
        return build_cvn3_tensor_layout(self.header)

    def layout_by_name(self) -> Dict[str, TensorSpec]:
        return {spec.name: spec for spec in self.layout()}

    def tensor_view(self, name: str) -> np.ndarray:
        spec = self.layout_by_name()[name]
        return self.weights[spec.float_offset : spec.float_offset + spec.numel].reshape(spec.shape)

    @property
    def beta(self) -> np.ndarray:
        return self.weights[0 : self.header.num_hooks]

    @property
    def gamma_attn(self) -> float:
        spec = self.layout_by_name()["cand_attn.gamma_attn"]
        return float(self.weights[spec.float_offset])

    def l2_norm(self) -> float:
        return float(np.linalg.norm(self.weights.astype(np.float64)))


def load_cvn3(
    path: Union[str, os.PathLike],
    *,
    require_canonical: bool = True,
    require_finite: bool = True,
) -> CVN3ModelData:
    """Read and strictly validate a `CVN3` binary file."""
    p = Path(path)
    raw = p.read_bytes()
    header = CVN3Header.unpack(raw)

    if require_canonical and not header.is_canonical():
        raise ValueError(f"{p}: non-canonical CVN3 header: {header.as_dict()}")

    exp_bytes = header.expected_num_bytes()
    if len(raw) != exp_bytes:
        raise ValueError(
            f"{p}: CVN3 byte size mismatch: got {len(raw):,} B, expected {exp_bytes:,} B"
        )
    if require_canonical and len(raw) != CANONICAL_CVNN_V3_BYTES:
        raise ValueError(
            f"{p}: canonical CVN3 byte size mismatch: got {len(raw):,} B, expected {CANONICAL_CVNN_V3_BYTES:,} B"
        )

    weights = np.frombuffer(raw, dtype="<f4", offset=HEADER_BYTES).copy()
    if require_finite and not bool(np.isfinite(weights).all()):
        n_nan = int(np.isnan(weights).sum())
        n_inf = int(np.isinf(weights).sum())
        raise ValueError(f"{p}: non-finite weights detected (NaNs={n_nan}, Infs={n_inf})")

    digest = hashlib.sha256(raw).hexdigest()
    return CVN3ModelData(header=header, weights=weights, sha256=digest, path=p)


def write_cvn3_atomic(
    path: Union[str, os.PathLike],
    header: CVN3Header,
    weights: np.ndarray,
    *,
    require_canonical: bool = True,
) -> Tuple[int, str]:
    """Validate and atomically write a `CVN3` binary file (temp + fsync + os.replace)."""
    arr = np.ascontiguousarray(weights, dtype="<f4").reshape(-1)
    exp_floats = header.expected_num_floats()
    if arr.size != exp_floats:
        raise ValueError(f"Weight float count mismatch: got {arr.size:,}, expected {exp_floats:,}")
    if not bool(np.isfinite(arr).all()):
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        raise ValueError(f"Refusing to write non-finite weights (NaNs={n_nan}, Infs={n_inf})")

    payload = header.pack() + arr.tobytes()
    exp_bytes = header.expected_num_bytes()
    if len(payload) != exp_bytes:
        raise ValueError(f"Serialized byte length mismatch: {len(payload):,} != {exp_bytes:,}")
    if require_canonical and len(payload) != CANONICAL_CVNN_V3_BYTES:
        raise ValueError(
            f"Canonical CVN3 byte size mismatch: {len(payload):,} != {CANONICAL_CVNN_V3_BYTES:,}"
        )

    digest = hashlib.sha256(payload).hexdigest()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return len(payload), digest


# ---------------------------------------------------------------------------
# Core Operations: inspect, soup, scale-beta, generate-grid
# ---------------------------------------------------------------------------
def inspect_cvn3_data(
    model: CVN3ModelData,
    *,
    include_tensors: bool = False,
) -> Dict[str, Any]:
    """Build structured inspection report for a `CVN3` file."""
    layout = model.layout()
    by_name = {spec.name: spec for spec in layout}
    beta_spec = by_name["beta"]
    gamma_spec = by_name["cand_attn.gamma_attn"]

    w = model.weights
    n_nan = int(np.isnan(w).sum())
    n_inf = int(np.isinf(w).sum())
    l2 = float(np.linalg.norm(w.astype(np.float64)))
    non_beta_l2 = float(np.linalg.norm(w[model.header.num_hooks :].astype(np.float64)))

    beta_entries: List[Dict[str, Any]] = []
    for h in range(model.header.num_hooks):
        val = float(w[beta_spec.float_offset + h])
        eff = float(min(RUNTIME_BETA_MAX, max(RUNTIME_BETA_MIN, val)))
        name = HOOK_NAMES[h] if h < len(HOOK_NAMES) else f"H{h}"
        beta_entries.append(
            {
                "hook_id": h,
                "name": name,
                "value": val,
                "runtime_clamped": eff,
                "float_offset": beta_spec.float_offset + h,
                "byte_offset": beta_spec.byte_offset + h * 4,
            }
        )

    report: Dict[str, Any] = {
        "path": str(model.path) if model.path is not None else None,
        "bytes": model.num_bytes,
        "num_floats": int(w.size),
        "num_tensors": len(layout),
        "magic": f"0x{model.header.magic:08X}",
        "version": model.header.version,
        "canonical": model.header.is_canonical(),
        "sha256": model.sha256,
        "finite": (n_nan == 0 and n_inf == 0),
        "nan_count": n_nan,
        "inf_count": n_inf,
        "l2_norm": l2,
        "non_beta_l2_norm": non_beta_l2,
        "max_abs": float(np.max(np.abs(w))) if (n_nan == 0 and n_inf == 0) else float("nan"),
        "beta": beta_entries,
        "gamma_attn": {
            "value": float(w[gamma_spec.float_offset]),
            "float_offset": gamma_spec.float_offset,
            "byte_offset": gamma_spec.byte_offset,
        },
        "header": model.header.as_dict(),
    }

    if include_tensors:
        tensors_info: List[Dict[str, Any]] = []
        for spec in layout:
            seg = w[spec.float_offset : spec.float_offset + spec.numel]
            tensors_info.append(
                {
                    "name": spec.name,
                    "shape": list(spec.shape),
                    "numel": spec.numel,
                    "float_offset": spec.float_offset,
                    "byte_offset": spec.byte_offset,
                    "byte_size": spec.byte_size,
                    "l2_norm": float(np.linalg.norm(seg.astype(np.float64))),
                    "min": float(np.min(seg)),
                    "max": float(np.max(seg)),
                    "max_abs": float(np.max(np.abs(seg))),
                }
            )
        report["tensors"] = tensors_info

    return report


def soup_cvn3_models(
    models: Sequence[CVN3ModelData],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[CVN3Header, np.ndarray, List[float], Dict[str, Any]]:
    """Linearly interpolate 2+ same-basin `CVN3` models with normalized weights.

    Computes `sum(w_i * tensor_i)` cleanly:
      - Validates >= 2 inputs, identical magic/version/header/byte-size, zero NaNs/Infs.
      - Normalizes positive non-negative weights to sum to 1.0.
      - Uses exact float32 weighted accumulation matching PyTorch `(w_0 * A + w_1 * B)`
        when weights are exact dyadic powers of 2 (e.g. 0.5/0.5), and float64
        accumulation cast to `<f4` otherwise to prevent precision drift across many checkpoints.
    """
    if len(models) < 2:
        raise ValueError(f"soup requires at least 2 CVN3 inputs, got {len(models)}")

    ref_hdr = models[0].header
    ref_bytes = models[0].num_bytes
    for i, m in enumerate(models[1:], start=1):
        if m.header != ref_hdr:
            raise ValueError(
                f"Header mismatch between input 0 ({models[0].path}) and input {i} ({m.path}): "
                f"{ref_hdr.as_dict()} != {m.header.as_dict()}"
            )
        if m.num_bytes != ref_bytes:
            raise ValueError(
                f"Byte size mismatch between input 0 ({ref_bytes:,} B) and input {i} ({m.num_bytes:,} B)"
            )

    if weights is None:
        raw_w = [1.0 / float(len(models))] * len(models)
    else:
        if len(weights) != len(models):
            raise ValueError(
                f"Expected {len(models)} weights matching inputs, got {len(weights)}"
            )
        raw_w = [float(x) for x in weights]

    if any((not math.isfinite(x)) or x < 0.0 for x in raw_w):
        raise ValueError(f"Soup weights must be finite and non-negative, got {raw_w}")
    w_sum = sum(raw_w)
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        raise ValueError(f"Sum of soup weights must be > 0, got {w_sum}")
    norm_w = [x / w_sum for x in raw_w]

    # Exact float32 dyadic check (e.g., 2 models at 0.5/0.5) guarantees 0.0 exact equality with
    # PyTorch `0.5 * A + 0.5 * B` even on extreme exponent edge cases; general case uses float64
    # accumulation to avoid precision drift across many checkpoints.
    def _is_exact_pow2(val: float) -> bool:
        if val <= 0.0:
            return True
        mant, _ = math.frexp(val)
        return mant == 0.5

    if len(models) == 2 and all(_is_exact_pow2(w) for w in norm_w):
        w0 = np.float32(norm_w[0])
        w1 = np.float32(norm_w[1])
        out = (w0 * models[0].weights + w1 * models[1].weights).astype("<f4", copy=False)
    else:
        acc = np.zeros(models[0].weights.shape, dtype=np.float64)
        for wi, m in zip(norm_w, models):
            acc += wi * m.weights.astype(np.float64)
        out = acc.astype("<f4")

    if not bool(np.isfinite(out).all()):
        raise ValueError("Soup output contains non-finite values (NaN/Inf)")

    # Same-basin diagnostics: pairwise cosine similarity & L2 distance relative to model 0
    w0_f64 = models[0].weights.astype(np.float64)
    n0 = float(np.linalg.norm(w0_f64))
    basin_diag: List[Dict[str, Any]] = []
    for i, m in enumerate(models[1:], start=1):
        wi_f64 = m.weights.astype(np.float64)
        ni = float(np.linalg.norm(wi_f64))
        cos = float(np.dot(w0_f64, wi_f64) / max(n0 * ni, 1e-12))
        l2_dist = float(np.linalg.norm(w0_f64 - wi_f64))
        rel_dist = l2_dist / max(0.5 * (n0 + ni), 1e-12)
        basin_diag.append(
            {
                "pair": f"0:{i}",
                "cosine_similarity": cos,
                "l2_distance": l2_dist,
                "relative_l2_distance": rel_dist,
            }
        )

    out_f64 = out.astype(np.float64)
    gamma_off = {s.name: s for s in build_cvn3_tensor_layout(ref_hdr)}[
        "cand_attn.gamma_attn"
    ].float_offset
    stats = {
        "normalized_weights": norm_w,
        "output_l2_norm": float(np.linalg.norm(out_f64)),
        "output_beta": [float(v) for v in out[: ref_hdr.num_hooks]],
        "output_gamma_attn": float(out[gamma_off]),
        "basin_diagnostics": basin_diag,
    }
    return ref_hdr, out, norm_w, stats


def parse_hook_id(token: str, num_hooks: int = NUM_HOOKS) -> int:
    """Parse a hook specifier like '4', 'H4', 'H4_WAR_DEC_PEACE', or 'WAR_DEC_PEACE'."""
    t = token.strip().upper()
    if t.isdigit():
        idx = int(t)
        if 0 <= idx < num_hooks:
            return idx
        raise ValueError(f"Hook index {idx} out of range [0, {num_hooks - 1}]")
    if t.startswith("H") and t[1:].isdigit():
        idx = int(t[1:])
        if 0 <= idx < num_hooks:
            return idx
        raise ValueError(f"Hook index {idx} out of range [0, {num_hooks - 1}]")
    for idx, name in enumerate(HOOK_NAMES[:num_hooks]):
        if t == name or t == HOOK_SHORT_NAMES[idx]:
            return idx
    raise ValueError(
        f"Unknown hook identifier {token!r}; valid: 0..{num_hooks - 1}, H0..H{num_hooks - 1}, "
        f"or {', '.join(HOOK_NAMES[:num_hooks])}"
    )


def apply_beta_transform(
    model: CVN3ModelData,
    *,
    uniform_scale: Optional[float] = None,
    per_hook_scales: Optional[Dict[int, float]] = None,
    per_hook_overrides: Optional[Dict[int, float]] = None,
    min_beta: float = SAFE_BETA_MIN,
    max_beta: float = SAFE_BETA_MAX,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(new_weights, old_beta, new_beta)` modifying ONLY `beta[0..num_hooks-1]`.

    All other `1,069,848` floats remain bit-for-bit identical.
    Order of operations:
      1. Start from `old_beta`.
      2. If `uniform_scale` is set: `new_beta = old_beta * uniform_scale`.
      3. For each `(h, mult)` in `per_hook_scales`: `new_beta[h] *= mult`.
      4. For each `(h, val)` in `per_hook_overrides`: `new_beta[h] = val`.
      5. Clamp to `[max(0.0, min_beta), min(3.0, max_beta)]` and assert zero NaNs/Infs.
    """
    lo = float(min_beta)
    hi = float(max_beta)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"Non-finite beta bounds: [{lo}, {hi}]")
    if lo < SAFE_BETA_MIN or hi > SAFE_BETA_MAX or lo > hi:
        raise ValueError(
            f"Beta bounds [{lo}, {hi}] must satisfy {SAFE_BETA_MIN} <= min <= max <= {SAFE_BETA_MAX}"
        )

    n_hooks = model.header.num_hooks
    out = model.weights.copy()
    old_beta = out[:n_hooks].copy()
    new_beta_f64 = old_beta.astype(np.float64).copy()

    if uniform_scale is not None:
        s = float(uniform_scale)
        if not math.isfinite(s) or s < 0.0:
            raise ValueError(f"Invalid uniform scale {uniform_scale!r}: must be finite and >= 0")
        new_beta_f64 *= s

    if per_hook_scales:
        for h, mult in per_hook_scales.items():
            if not (0 <= h < n_hooks):
                raise ValueError(f"Hook index {h} out of range [0, {n_hooks - 1}]")
            m = float(mult)
            if not math.isfinite(m) or m < 0.0:
                raise ValueError(f"Invalid scale {mult!r} for hook {h}: must be finite and >= 0")
            new_beta_f64[h] *= m

    if per_hook_overrides:
        for h, val in per_hook_overrides.items():
            if not (0 <= h < n_hooks):
                raise ValueError(f"Hook index {h} out of range [0, {n_hooks - 1}]")
            v = float(val)
            if not math.isfinite(v):
                raise ValueError(f"Invalid override {val!r} for hook {h}: must be finite")
            new_beta_f64[h] = v

    new_beta_f64 = np.clip(new_beta_f64, lo, hi)
    new_beta = new_beta_f64.astype("<f4")
    if not bool(np.isfinite(new_beta).all()):
        raise ValueError("Resulting beta contains non-finite values")

    out[:n_hooks] = new_beta
    # Strict bit-identity verification on all non-beta floats
    if not np.array_equal(out[n_hooks:].view(np.uint32), model.weights[n_hooks:].view(np.uint32)):
        raise RuntimeError("Internal safety check failed: non-beta bytes were modified!")
    return out, old_beta, new_beta


def generate_calibration_grid(
    base_model: CVN3ModelData,
    out_dir: Union[str, os.PathLike],
    *,
    soup_model: Optional[CVN3ModelData] = None,
    soup_weight: float = 0.5,
    min_beta: float = RUNTIME_BETA_MIN,
    max_beta: float = SAFE_BETA_MAX,
) -> Dict[str, Any]:
    """Generate a 7-candidate free-lunch calibration sweep ready for parallel GCP eval.

    Candidates (0.00 ms real-game inference overhead):
      1. `01_baseline.cvnn`              : Unmodified baseline (`1.0x` bit-identical copy)
      2. `02_conservative_h4_h5.cvnn`    : Conservative war/settle (`H4 *= 0.70, H5 *= 0.70`)
      3. `03_aggressive_h0_h1_h2.cvnn`   : Aggressive macro econ (`H0 *= 1.25, H1 *= 1.25, H2 *= 1.25`)
      4. `04_balanced_085x.cvnn`         : Uniform `0.85x` across `H0..H6`
      5. `05_balanced_115x.cvnn`         : Uniform `1.15x` across `H0..H6`
      6. `06_soup_ema_live_50_50.cvnn`   : 50/50 EMA+Live same-basin soup (when `--soup-with` is
                                           supplied), otherwise `06_combo_macro120_h4h5_075.cvnn`
                                           combining macro boost + conservative H4/H5.
      7. `07_deity_macro_h6_muted.cvnn`  : Deity macro-boosted / H6-muted (`H0..H2 *= 1.25,
                                           H3 *= 1.00, H4 *= 0.85, H5 *= 0.90, H6 *= 0.30`;
                                           clamped to `[0.0, max_beta]` so H6 muting is preserved).
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    candidates: List[Dict[str, Any]] = []

    def _emit_beta_candidate(
        filename: str,
        label: str,
        description: str,
        *,
        uniform_scale: Optional[float] = None,
        per_hook_scales: Optional[Dict[int, float]] = None,
        min_beta_override: Optional[float] = None,
    ) -> None:
        if uniform_scale is None and not per_hook_scales:
            weights_out = base_model.weights.copy()
            new_beta = base_model.beta.copy()
        else:
            eff_min_beta = min_beta if min_beta_override is None else float(min_beta_override)
            weights_out, _, new_beta = apply_beta_transform(
                base_model,
                uniform_scale=uniform_scale,
                per_hook_scales=per_hook_scales,
                min_beta=eff_min_beta,
                max_beta=max_beta,
            )
        dest = out_path / filename
        nbytes, sha = write_cvn3_atomic(
            dest,
            base_model.header,
            weights_out,
            require_canonical=base_model.header.is_canonical(),
        )
        candidates.append(
            {
                "id": label,
                "filename": filename,
                "path": str(dest.resolve()),
                "description": description,
                "bytes": nbytes,
                "sha256": sha,
                "beta": [float(v) for v in new_beta],
                "gamma_attn": float(base_model.gamma_attn),
                "l2_norm": float(np.linalg.norm(weights_out.astype(np.float64))),
            }
        )

    _emit_beta_candidate(
        "01_baseline.cvnn",
        "baseline",
        "Unmodified 1.0x baseline control (bit-identical to input)",
    )
    _emit_beta_candidate(
        "02_conservative_h4_h5.cvnn",
        "conservative_h4_h5",
        "Conservative H4_WAR_DEC_PEACE (0.70x) & H5_SETTLE (0.70x); H0..H3,H6 unchanged",
        per_hook_scales={4: 0.70, 5: 0.70},
    )
    _emit_beta_candidate(
        "03_aggressive_h0_h1_h2.cvnn",
        "aggressive_h0_h1_h2",
        "Aggressive macro H0_CITY_PROD, H1_TECH, H2_POLICY (1.25x); H3..H6 unchanged",
        per_hook_scales={0: 1.25, 1: 1.25, 2: 1.25},
    )
    _emit_beta_candidate(
        "04_balanced_085x.cvnn",
        "balanced_085x",
        "Uniform 0.85x residual trust across all hooks H0..H6",
        uniform_scale=0.85,
    )
    _emit_beta_candidate(
        "05_balanced_115x.cvnn",
        "balanced_115x",
        "Uniform 1.15x residual trust across all hooks H0..H6",
        uniform_scale=1.15,
    )

    if soup_model is not None:
        w_a = float(soup_weight)
        w_b = 1.0 - w_a
        if not (0.0 < w_a < 1.0):
            raise ValueError(f"soup_weight must be in (0, 1), got {soup_weight}")
        hdr, soup_weights, norm_w, soup_stats = soup_cvn3_models(
            [base_model, soup_model], weights=[w_a, w_b]
        )
        pct_a = int(round(norm_w[0] * 100))
        pct_b = int(round(norm_w[1] * 100))
        fname = f"06_soup_ema_live_{pct_a}_{pct_b}.cvnn"
        dest = out_path / fname
        nbytes, sha = write_cvn3_atomic(
            dest,
            hdr,
            soup_weights,
            require_canonical=hdr.is_canonical(),
        )
        candidates.append(
            {
                "id": f"soup_{pct_a}_{pct_b}",
                "filename": fname,
                "path": str(dest.resolve()),
                "description": (
                    f"Same-basin {pct_a}/{pct_b} linear soup of "
                    f"{base_model.path.name if base_model.path else 'base'} + "
                    f"{soup_model.path.name if soup_model.path else 'live'}"
                ),
                "bytes": nbytes,
                "sha256": sha,
                "beta": soup_stats["output_beta"],
                "gamma_attn": soup_stats["output_gamma_attn"],
                "l2_norm": soup_stats["output_l2_norm"],
                "soup_weights": norm_w,
                "basin_diagnostics": soup_stats["basin_diagnostics"],
            }
        )
    else:
        _emit_beta_candidate(
            "06_combo_macro120_h4h5_075.cvnn",
            "combo_macro120_h4h5_075",
            (
                "Combined macro boost (H0/H1/H2 1.20x) + conservative H4/H5 (0.75x) "
                "[pass --soup-with <live.cvnn> to generate EMA+Live 50/50 soup as #6]"
            ),
            per_hook_scales={0: 1.20, 1: 1.20, 2: 1.20, 4: 0.75, 5: 0.75},
        )

    _emit_beta_candidate(
        "07_deity_macro_h6_muted.cvnn",
        "deity_macro_h6_muted",
        (
            "Deity macro-boosted / H6-muted: H0/H1/H2 1.25x, H3 1.00x, "
            "H4 0.85x, H5 0.90x, H6_TACTICAL_TEMPO 0.30x"
        ),
        per_hook_scales={0: 1.25, 1: 1.25, 2: 1.25, 3: 1.0, 4: 0.85, 5: 0.90, 6: 0.30},
        min_beta_override=SAFE_BETA_MIN,
    )

    manifest = {
        "format": "CVN3",
        "source_base": str(base_model.path.resolve()) if base_model.path else None,
        "source_base_sha256": base_model.sha256,
        "source_soup_with": str(soup_model.path.resolve()) if (soup_model and soup_model.path) else None,
        "source_soup_with_sha256": soup_model.sha256 if soup_model else None,
        "beta_clamp_range": [float(min_beta), float(max_beta)],
        "num_candidates": len(candidates),
        "candidates": candidates,
    }
    manifest_path = out_path / "grid_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path.resolve())
    return manifest


# ---------------------------------------------------------------------------
# CLI Helpers & Formatting
# ---------------------------------------------------------------------------
def _parse_csv_floats(raw: str, expected_len: int, flag_name: str) -> List[float]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != expected_len:
        raise ValueError(f"{flag_name} expects {expected_len} comma-separated floats, got {len(parts)}")
    vals = [float(p) for p in parts]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError(f"{flag_name} contains non-finite value(s): {raw}")
    return vals


def _parse_hook_kv_list(items: Sequence[str], num_hooks: int) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected HOOK=VALUE syntax, got {item!r}")
        k, v = item.split("=", 1)
        h = parse_hook_id(k, num_hooks=num_hooks)
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite value in {item!r}")
        out[h] = fv
    return out


def _print_inspect_report(rep: Dict[str, Any], *, show_tensors: bool) -> None:
    print(f"File       : {rep['path']}")
    print(
        f"Format     : CVN3 (magic={rep['magic']}, version={rep['version']}, "
        f"canonical={rep['canonical']})"
    )
    print(f"Size       : {rep['bytes']:,} B ({rep['num_floats']:,} float32s across {rep['num_tensors']} tensors)")
    print(f"SHA-256    : {rep['sha256']}")
    print(
        f"Health     : finite={rep['finite']} (NaNs={rep['nan_count']}, Infs={rep['inf_count']}) | "
        f"L2={rep['l2_norm']:.6f} | non-beta L2={rep['non_beta_l2_norm']:.6f} | max|w|={rep['max_abs']:.6f}"
    )
    g = rep["gamma_attn"]
    print(
        f"gamma_attn : {g['value']:+.8f}  "
        f"(float_offset={g['float_offset']:,}, byte_offset={g['byte_offset']:,})"
    )
    print("beta[0..6] :")
    below_floor = False
    for b in rep["beta"]:
        note = ""
        if b["value"] < RUNTIME_BETA_MIN:
            below_floor = True
            note = f"  [C++ runtime clamps to {b['runtime_clamped']:.4f}]"
        print(
            f"  [{b['hook_id']}] {b['name']:<21s} = {b['value']:8.6f}  "
            f"(float={b['float_offset']}, byte={b['byte_offset']}){note}"
        )
    if below_floor:
        print(
            f"  Note: CivNeuralPolicyV3.h clamps runtime beta to [{RUNTIME_BETA_MIN}, {RUNTIME_BETA_MAX}]."
        )
    if show_tensors and "tensors" in rep:
        print(f"\nAll {len(rep['tensors'])} CVN3 Tensors:")
        print(
            f"  {'#':>2s}  {'Tensor':<30s} {'Shape':<14s} {'ByteOff':>10s} "
            f"{'Numel':>8s} {'L2':>10s} {'Min':>10s} {'Max':>10s}"
        )
        for i, t in enumerate(rep["tensors"]):
            shape_str = "x".join(str(d) for d in t["shape"])
            print(
                f"  {i:2d}  {t['name']:<30s} {shape_str:<14s} {t['byte_offset']:10,d} "
                f"{t['numel']:8,d} {t['l2_norm']:10.5f} {t['min']:10.5f} {t['max']:10.5f}"
            )


def _cmd_inspect(args: argparse.Namespace) -> int:
    reports: List[Dict[str, Any]] = []
    for path in args.inputs:
        m = load_cvn3(
            path,
            require_canonical=not args.allow_non_canonical,
            require_finite=False,
        )
        reports.append(inspect_cvn3_data(m, include_tensors=args.tensors))

    if args.json:
        payload = reports[0] if len(reports) == 1 else reports
        print(json.dumps(payload, indent=2))
        return 0

    for idx, rep in enumerate(reports):
        if idx > 0:
            print("-" * 76)
        _print_inspect_report(rep, show_tensors=args.tensors)
    return 0


def _cmd_soup(args: argparse.Namespace) -> int:
    if len(args.inputs) < 2:
        raise SystemExit("soup requires at least 2 input .cvnn files.")

    weights: Optional[List[float]] = None
    if args.weights is not None:
        flat_tokens: List[str] = []
        for tok in args.weights:
            flat_tokens.extend(p.strip() for p in tok.split(",") if p.strip())
        weights = [float(t) for t in flat_tokens]

    models = [
        load_cvn3(p, require_canonical=not args.allow_non_canonical, require_finite=True)
        for p in args.inputs
    ]
    hdr, out_w, norm_w, stats = soup_cvn3_models(models, weights=weights)
    nbytes, sha = write_cvn3_atomic(
        args.output,
        hdr,
        out_w,
        require_canonical=not args.allow_non_canonical,
    )

    result = {
        "output": str(Path(args.output).resolve()),
        "bytes": nbytes,
        "sha256": sha,
        "inputs": [
            {"path": str(m.path), "sha256": m.sha256, "weight": w}
            for m, w in zip(models, norm_w)
        ],
        **stats,
    }
    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"Wrote CVN3 soup : {args.output} ({nbytes:,} B)")
    print(f"SHA-256         : {sha}")
    for i, (m, w) in enumerate(zip(models, norm_w)):
        print(f"  input[{i}] w={w:.6f}  {m.path}  (sha={m.sha256[:12]}...)")
    for diag in stats["basin_diagnostics"]:
        print(
            f"  basin[{diag['pair']}] cos={diag['cosine_similarity']:.6f}  "
            f"L2_dist={diag['l2_distance']:.6f}  rel_dist={diag['relative_l2_distance']:.6f}"
        )
    print(f"Output L2 norm  : {stats['output_l2_norm']:.6f}")
    print(f"Output gamma    : {stats['output_gamma_attn']:+.8f}")
    print("Output beta     : " + ", ".join(f"{v:.5f}" for v in stats["output_beta"]))
    return 0


def _cmd_scale_beta(args: argparse.Namespace) -> int:
    base_model = load_cvn3(
        args.input,
        require_canonical=not args.allow_non_canonical,
        require_finite=True,
    )
    n_hooks = base_model.header.num_hooks

    if args.generate_grid:
        soup_model: Optional[CVN3ModelData] = None
        if args.soup_with:
            soup_model = load_cvn3(
                args.soup_with,
                require_canonical=not args.allow_non_canonical,
                require_finite=True,
            )
        grid_min = args.min_beta if args.min_beta is not None else RUNTIME_BETA_MIN
        grid_max = args.max_beta if args.max_beta is not None else SAFE_BETA_MAX
        manifest = generate_calibration_grid(
            base_model,
            args.generate_grid,
            soup_model=soup_model,
            soup_weight=args.soup_weight,
            min_beta=grid_min,
            max_beta=grid_max,
        )
        if args.json:
            print(json.dumps(manifest, indent=2))
            return 0
        print(f"Generated {manifest['num_candidates']}-candidate CVN3 calibration grid in: {args.generate_grid}")
        print(f"Manifest : {manifest['manifest_path']}")
        for c in manifest["candidates"]:
            b_str = ", ".join(f"{v:.4f}" for v in c["beta"])
            print(
                f"  {c['filename']:<32s}  {c['bytes']:,} B  sha={c['sha256'][:12]}  beta=[{b_str}]"
            )
        return 0

    if not args.output:
        raise SystemExit("scale-beta requires -o/--output unless --generate-grid <out_dir> is set.")

    per_hook_scales: Dict[int, float] = {}
    if args.scales:
        vals = _parse_csv_floats(args.scales, n_hooks, "--scales")
        for h, v in enumerate(vals):
            per_hook_scales[h] = v
    if args.scale_hook:
        for h, v in _parse_hook_kv_list(args.scale_hook, n_hooks).items():
            per_hook_scales[h] = per_hook_scales.get(h, 1.0) * v

    per_hook_overrides: Dict[int, float] = {}
    if args.set:
        vals = _parse_csv_floats(args.set, n_hooks, "--set")
        for h, v in enumerate(vals):
            per_hook_overrides[h] = v
    if args.set_hook:
        per_hook_overrides.update(_parse_hook_kv_list(args.set_hook, n_hooks))

    min_b = args.min_beta if args.min_beta is not None else SAFE_BETA_MIN
    max_b = args.max_beta if args.max_beta is not None else SAFE_BETA_MAX

    new_w, old_beta, new_beta = apply_beta_transform(
        base_model,
        uniform_scale=args.scale,
        per_hook_scales=per_hook_scales or None,
        per_hook_overrides=per_hook_overrides or None,
        min_beta=min_b,
        max_beta=max_b,
    )
    nbytes, sha = write_cvn3_atomic(
        args.output,
        base_model.header,
        new_w,
        require_canonical=not args.allow_non_canonical,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "input": str(Path(args.input).resolve()),
                    "output": str(Path(args.output).resolve()),
                    "bytes": nbytes,
                    "sha256": sha,
                    "old_beta": [float(v) for v in old_beta],
                    "new_beta": [float(v) for v in new_beta],
                    "clamp_range": [float(min_b), float(max_b)],
                    "non_beta_floats_unchanged": int(new_w.size - n_hooks),
                },
                indent=2,
            )
        )
        return 0

    print(f"Wrote CVN3      : {args.output} ({nbytes:,} B)")
    print(f"SHA-256         : {sha}")
    print(f"Non-beta floats : {new_w.size - n_hooks:,} bit-identical")
    print("beta[0..6] delta:")
    below_floor = False
    for h in range(n_hooks):
        name = HOOK_NAMES[h] if h < len(HOOK_NAMES) else f"H{h}"
        ov, nv = float(old_beta[h]), float(new_beta[h])
        note = ""
        if nv < RUNTIME_BETA_MIN:
            below_floor = True
            note = f"  [WARNING: C++ runtime clamps <{RUNTIME_BETA_MIN} to {RUNTIME_BETA_MIN}]"
        print(f"  [{h}] {name:<21s} : {ov:8.6f} -> {nv:8.6f}  (delta={nv - ov:+.6f}){note}")
    if below_floor:
        print(
            f"Note: CivNeuralPolicyV3.h enforces runtime ClampF(beta, {RUNTIME_BETA_MIN}, {RUNTIME_BETA_MAX})."
        )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="calibrate_beta_and_soup.py",
        description=(
            "Zero-dependency CVN3 (4,279,484 B) inspector, same-basin linear weight souper, "
            "and free-lunch beta[0..6] calibrator."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- inspect ---
    p_ins = sub.add_parser("inspect", help="Inspect beta[0..6], gamma_attn, L2 norm, and SHA-256.")
    p_ins.add_argument("inputs", nargs="+", help="One or more CVN3 .cvnn files to inspect.")
    p_ins.add_argument(
        "--tensors",
        "-v",
        action="store_true",
        help="Also print exact byte offsets, shapes, and stats for all 83 CVN3 tensors.",
    )
    p_ins.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_ins.add_argument(
        "--allow-non-canonical",
        action="store_true",
        help="Allow valid CVN3 headers with non-default dimensions.",
    )
    p_ins.set_defaults(func=_cmd_inspect)

    # --- soup ---
    p_soup = sub.add_parser(
        "soup",
        help="Linearly interpolate 2+ same-basin CVN3 .cvnn files with normalized weights.",
    )
    p_soup.add_argument("inputs", nargs="+", help="2 or more same-basin CVN3 .cvnn files.")
    p_soup.add_argument("-o", "--output", required=True, help="Output CVN3 .cvnn path.")
    p_soup.add_argument(
        "--weights",
        "-w",
        nargs="+",
        default=None,
        help="Optional non-negative weights (auto-normalized), space or comma-separated (default: uniform).",
    )
    p_soup.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_soup.add_argument(
        "--allow-non-canonical",
        action="store_true",
        help="Allow valid CVN3 headers with non-default dimensions.",
    )
    p_soup.set_defaults(func=_cmd_soup)

    # --- scale-beta ---
    p_sb = sub.add_parser(
        "scale-beta",
        help="Scale/override beta[0..6] (clamped to [0.0, 3.0]) or generate a 7-candidate eval grid.",
    )
    p_sb.add_argument("input", help="Input CVN3 .cvnn file.")
    p_sb.add_argument("-o", "--output", default=None, help="Output CVN3 .cvnn path.")
    p_sb.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Uniform multiplier applied to all 7 beta[0..6] values.",
    )
    p_sb.add_argument(
        "--scales",
        type=str,
        default=None,
        help="7 comma-separated multipliers for beta[0..6] (e.g. 1.2,1.2,1.2,1.0,0.7,0.7,1.0).",
    )
    p_sb.add_argument(
        "--scale-hook",
        nargs="+",
        default=None,
        metavar="HOOK=MULT",
        help="Per-hook multiplier(s), e.g. --scale-hook H4=0.70 H5=0.70 or WAR_DEC_PEACE=0.75.",
    )
    p_sb.add_argument(
        "--set",
        type=str,
        default=None,
        help="7 comma-separated absolute overrides for beta[0..6].",
    )
    p_sb.add_argument(
        "--set-hook",
        nargs="+",
        default=None,
        metavar="HOOK=VAL",
        help="Per-hook absolute override(s), e.g. --set-hook H4=0.75 H5=0.75.",
    )
    p_sb.add_argument(
        "--min-beta",
        type=float,
        default=None,
        help="Minimum beta clamp within [0.0, 3.0] (default: 0.0 for scale-beta, 0.5 for --generate-grid).",
    )
    p_sb.add_argument(
        "--max-beta",
        type=float,
        default=None,
        help="Maximum beta clamp within [0.0, 3.0] (default: 3.0).",
    )
    p_sb.add_argument(
        "--generate-grid",
        type=str,
        default=None,
        metavar="OUT_DIR",
        help=(
            "Generate a 7-candidate free-lunch calibration grid in OUT_DIR "
            "(baseline, conservative H4/H5, aggressive H0/H1/H2, 0.85x, 1.15x, "
            "EMA+Live 50/50 soup, and Deity macro-boosted / H6-muted)."
        ),
    )
    p_sb.add_argument(
        "--soup-with",
        type=str,
        default=None,
        metavar="LIVE_CVNN",
        help="Optional second same-basin CVN3 file (e.g. Live checkpoint) for candidate #6 soup in --generate-grid.",
    )
    p_sb.add_argument(
        "--soup-weight",
        type=float,
        default=0.5,
        help="Weight on primary input in --generate-grid soup candidate (default: 0.5 for 50/50).",
    )
    p_sb.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_sb.add_argument(
        "--allow-non-canonical",
        action="store_true",
        help="Allow valid CVN3 headers with non-default dimensions.",
    )
    p_sb.set_defaults(func=_cmd_scale_beta)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
