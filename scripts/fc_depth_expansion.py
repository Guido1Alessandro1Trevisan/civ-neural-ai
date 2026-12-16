#!/usr/bin/env python3
"""Identity-Initialized +1 Transformer Block Depth-Expansion Prep (Preserves Checkpoint Width).

Prep-only tooling for Priority 3: safely test depth expansion (+1 Transformer block at fixed
checkpoint width) without touching C++ or triggering premature compute spend.

Verified `.cvfc v1` & C++ `CivFullControlNet.h` dynamic layer support (ZERO C++ recompile):
  - `world_layers` (CVFCHeader[5]): dynamic in [1, MAX_WORLD_LAYERS=8] (base=4 -> expanded=5)
  - `action_layers` (CVFCHeader[6]): dynamic in [1, MAX_ACTION_LAYERS=4] (base=2 -> expanded=3)
  - Both stacks are looped dynamically in `ExpectedCVFCFloats`, `BindWeightPointers`,
    `EncodeWorldWithScratch` (including `K_ca`/`V_ca` pre-projection), and
    `ScoreActionsWithScratch`.
  - Default `--target-stack` is `world` (runs once per dirty epoch in Tier-1 world cache,
    minimizing native CPU `ms/turn` overhead relative to per-decision `action` layers).

Capabilities:
  1. Exact Identity Warm-Start Expander (`expand_model_add_one_block`,
     `expand_cvfc_add_one_block`): keeps `d_model` unchanged, inserts +1 Transformer block
     whose residual outputs (`out_proj` / `sa_out` / `ca_out` and `ffn.w_down`) are strictly
     zero-initialized while RMSNorm scales are 1.0 and attention Q/K/V + FFN gate/up projections
     use non-zero initialization for immediate step-1 gradient flow without NaNs.
  2. Dual Action-Probability Parity Verifier:
     - Python Parity Gate (`verify_python_action_prob_parity`): checks all 15 subsystems on
       synthetic batches + optional real `.npz`/`.fct1` states, asserting
       `max |P_expanded(a|s) - P_orig(a|s)| < 1e-5` and 100% argmax agreement before step 0.
     - Native C++ Game Parity & CPU `ms/turn` Verifier (`verify_native_game_parity`): runs
       `civ5-headless` (or an injectable mock runner in tests) on the exact same seed/save,
       asserting identical decisions & outcomes and reporting `expanded_ms_per_turn / base_ms_per_turn`.
  3. Map-Held-Out Equal-Compute Comparison Harness (`plan_depth_ab_comparison`):
     - Strict `(difficulty, map_name, map_seed)` map-group holdout split (zero map leakage).
     - Spend Gate Guard refusing live compute spend unless
       `n_verified_outcome_flip_maps >= min_verified_maps` (default 5) AND `--allow-spend`.
     - Reports held-out plan-choice accuracy, fresh-map official wins, and native `ms/turn`.
"""
from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    ARCH_DEEPSETS_POOL,
    ARCH_PURE_CIVFORMER,
    CVFC_HEADER_BYTES,
    CVFC_HEADER_FMT,
    CVFC_MAGIC,
    CVFC_VERSION,
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_MODEL,
    D_WORLD_IN,
    SUPPORTED_D_WORLD_IN,
    L_WORLD,
    N_DIR_BUCKETS,
    N_DIST_BUCKETS,
    N_PLANS,
    N_REL_BUCKETS,
    N_SUBSYSTEMS,
    N_VERBS,
    NON_SPATIAL_REL_SENTINEL,
    NUM_WORLD_TYPES,
    PMA_SEEDS,
    SUBSYSTEM_NAMES,
    WORLD_TYPE_RANGES,
    ActionDecoderBlock,
    PureCivFormer,
    WorldSelfAttentionBlock,
    export_cvfc_binary,
    load_cvfc_binary,
)


# ============================================================================
# C++ CivFullControlNet.h Static Limits (Read-Only Mirror for Zero-Recompile Validation)
# ============================================================================

CPP_MAX_D_MODEL: int = 256
CPP_MAX_D_FFN: int = 1024
CPP_MAX_D_MEM: int = 128
CPP_MAX_N_HEADS: int = 8
CPP_MAX_WORLD_LAYERS: int = 8
CPP_MAX_ACTION_LAYERS: int = 4
CPP_BILINEAR_DIM: int = 32

DEFAULT_TARGET_STACK: str = "world"
VALID_TARGET_STACKS: Tuple[str, ...] = ("world", "action")
DEFAULT_D_MODEL: int = D_MODEL  # 128
DEFAULT_PARITY_TOL: float = 1e-5
DEFAULT_MIN_VERIFIED_MAPS: int = 5


class SpendGateBlockedError(RuntimeError):
    """Raised when live training/eval spend is attempted while the spend gate is closed."""


# ============================================================================
# 1. `.cvfc v1` Header Parsing & C++ Compatibility Validation
# ============================================================================

CVFC_HEADER_FIELDS: Tuple[str, ...] = (
    "magic",
    "version",
    "arch_type",
    "d_model",
    "n_heads",
    "world_layers",
    "action_layers",
    "d_ffn_world",
    "d_ffn_action",
    "l_world",
    "d_world_in",
    "d_mem",
    "n_plans",
    "n_subsystems",
    "n_verbs",
    "total_floats",
)


def read_cvfc_header(path: Union[str, os.PathLike[str]]) -> Dict[str, int]:
    """Read and unpack the 64-byte `.cvfc v1` header into a dict."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(CVFC_HEADER_BYTES)
    if len(raw) != CVFC_HEADER_BYTES:
        raise ValueError(
            f"Truncated .cvfc header in {p}: expected {CVFC_HEADER_BYTES} bytes, got {len(raw)}"
        )
    vals = struct.unpack(CVFC_HEADER_FMT, raw)
    return {name: int(v) for name, v in zip(CVFC_HEADER_FIELDS, vals)}


def expected_cpp_cvfc_floats(header: Dict[str, int]) -> int:
    """Exact replica of `CivFCNet::ExpectedCVFCFloats` in `cpp/policy/CivFullControlNet.h`."""
    d = int(header["d_model"])
    nh = int(header["n_heads"])
    nw = int(header["world_layers"])
    na = int(header["action_layers"])
    dfw = int(header["d_ffn_world"])
    dfa = int(header["d_ffn_action"])
    dw = int(header["d_world_in"])
    dm = int(header["d_mem"])
    np_ = int(header["n_plans"])
    nsub = int(header["n_subsystems"])
    nv = int(header["n_verbs"])
    arch = int(header["arch_type"])

    n = 0
    # 1. World input & memory/plan embeddings
    n += d * dw + d
    n += d * d + d
    n += NUM_WORLD_TYPES * d
    n += d
    n += d * dm + d
    n += d * (d + dm) + d
    n += np_ * d + np_
    n += np_ * d
    if arch == ARCH_DEEPSETS_POOL:
        n += (N_DIST_BUCKETS * N_DIR_BUCKETS) * d

    # 2. World Encoder (nw layers)
    if arch == ARCH_PURE_CIVFORMER:
        per_world = (
            d
            + (3 * d) * d
            + d * d
            + nh * N_DIST_BUCKETS * N_DIR_BUCKETS
            + nh * N_REL_BUCKETS
            + d
            + 3 * dfw * d
        )
        n += nw * per_world
    else:
        per_world = d + (d + 1) + d * (3 * d) + d + 3 * dfw * d
        n += nw * per_world

    # 3. World Final Norm + Summary/PMA + GRU
    n += d
    if arch == ARCH_PURE_CIVFORMER:
        n += PMA_SEEDS * d + d + d + d * d + (2 * d) * d + d * d + d * (PMA_SEEDS * d) + d
    else:
        n += d * (2 * d) + d
    n += (3 * dm) * (2 * d) + (3 * dm) * dm + (3 * dm) + (3 * dm)

    # 4. Live [ACT] & Candidate Tokenization
    n += d * D_ACT_IN + d
    n += d * d + d
    n += d
    n += d * D_CAND_IN + d
    n += d * d + d
    n += nsub * d
    n += nv * d
    n += (N_DIST_BUCKETS * N_DIR_BUCKETS) * d
    n += d * d
    n += d
    n += d
    n += nsub * d
    n += nsub * d

    # 5. Unified Action Decoder (na layers)
    if arch == ARCH_PURE_CIVFORMER:
        per_action = (
            d
            + (3 * d) * d
            + d * d
            + d
            + d
            + d * d
            + (2 * d) * d
            + d * d
            + nh * N_DIST_BUCKETS * N_DIR_BUCKETS
            + d
            + 3 * dfa * d
        )
        n += na * per_action
    else:
        per_action = d + d * (6 * d) + d + 3 * dfa * d
        n += na * per_action

    # 6. Shared Scalar Logit Head & Calibrated Domain Temperature Scale
    n += d
    n += d * d + d
    n += d + 1
    n += CPP_BILINEAR_DIM * d
    n += CPP_BILINEAR_DIM * d
    n += nsub
    return n


def validate_cpp_cvfc_header(header: Dict[str, int]) -> Tuple[bool, List[str]]:
    """Validate header against `CVFCHeader::IsShapeValid()` + `ExpectedCVFCFloats()` in C++."""
    errors: List[str] = []
    if header.get("magic") != CVFC_MAGIC:
        errors.append(f"Invalid magic: 0x{header.get('magic', 0):08X} != 0x{CVFC_MAGIC:08X}")
    if header.get("version") != CVFC_VERSION:
        errors.append(f"Unsupported version: {header.get('version')} != {CVFC_VERSION}")
    if header.get("arch_type") not in (ARCH_PURE_CIVFORMER, ARCH_DEEPSETS_POOL):
        errors.append(f"Invalid arch_type: {header.get('arch_type')}")
    d_model = header.get("d_model", 0)
    n_heads = header.get("n_heads", 0)
    if not (1 <= d_model <= CPP_MAX_D_MODEL):
        errors.append(f"d_model={d_model} outside C++ [1, {CPP_MAX_D_MODEL}]")
    if not (1 <= n_heads <= CPP_MAX_N_HEADS):
        errors.append(f"n_heads={n_heads} outside C++ [1, {CPP_MAX_N_HEADS}]")
    if n_heads > 0 and (d_model % n_heads != 0):
        errors.append(f"d_model={d_model} not divisible by n_heads={n_heads}")
    wl = header.get("world_layers", 0)
    al = header.get("action_layers", 0)
    if not (1 <= wl <= CPP_MAX_WORLD_LAYERS):
        errors.append(f"world_layers={wl} outside C++ [1, {CPP_MAX_WORLD_LAYERS}]")
    if not (1 <= al <= CPP_MAX_ACTION_LAYERS):
        errors.append(f"action_layers={al} outside C++ [1, {CPP_MAX_ACTION_LAYERS}]")
    if not (1 <= header.get("d_ffn_world", 0) <= CPP_MAX_D_FFN):
        errors.append(f"d_ffn_world={header.get('d_ffn_world')} outside C++ [1, {CPP_MAX_D_FFN}]")
    if not (1 <= header.get("d_ffn_action", 0) <= CPP_MAX_D_FFN):
        errors.append(f"d_ffn_action={header.get('d_ffn_action')} outside C++ [1, {CPP_MAX_D_FFN}]")
    if header.get("l_world") != L_WORLD:
        errors.append(f"l_world={header.get('l_world')} != {L_WORLD}")
    if header.get("d_world_in") not in SUPPORTED_D_WORLD_IN:
        errors.append(f"d_world_in={header.get('d_world_in')} outside {SUPPORTED_D_WORLD_IN}")
    if not (1 <= header.get("d_mem", 0) <= CPP_MAX_D_MEM):
        errors.append(f"d_mem={header.get('d_mem')} outside C++ [1, {CPP_MAX_D_MEM}]")
    if header.get("n_plans") != N_PLANS:
        errors.append(f"n_plans={header.get('n_plans')} != {N_PLANS}")
    if header.get("n_subsystems") != N_SUBSYSTEMS:
        errors.append(f"n_subsystems={header.get('n_subsystems')} != {N_SUBSYSTEMS}")
    if header.get("n_verbs") != N_VERBS:
        errors.append(f"n_verbs={header.get('n_verbs')} != {N_VERBS}")
    if not errors:
        expected = expected_cpp_cvfc_floats(header)
        if header.get("total_floats") != expected:
            errors.append(
                f"total_floats={header.get('total_floats')} != ExpectedCVFCFloats={expected}"
            )
    return (len(errors) == 0), errors


# ============================================================================
# 2. Exact Identity Warm-Start Expander (+1 Transformer Block at d_model=128)
# ============================================================================

def _zero_linear(layer: nn.Linear) -> None:
    """Strictly zero-initialize linear weight (and bias if present) for exact 0 residual."""
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def _init_identity_world_block(
    block: WorldSelfAttentionBlock,
    *,
    init_seed: int = 0,
) -> None:
    """Initialize a `WorldSelfAttentionBlock` so its residual delta is strictly 0.0
    while RMSNorm scales are 1.0 and inner QKV / FFN gate+up weights are non-zero
    for clean, NaN-free gradient flow starting on step 1.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
    with torch.no_grad():
        # Safe non-zero RMSNorm scales (= 1.0)
        block.norm1.weight.fill_(1.0)
        block.norm2.weight.fill_(1.0)

        # Standard non-zero attention QKV & FFN gate/up so activations entering
        # zero-initialized output projections are non-zero -> non-zero step-1 grads!
        d_model = float(block.d_model)
        block.qkv.weight.copy_(
            torch.randn(block.qkv.weight.shape, generator=gen, dtype=torch.float32)
            * math.sqrt(1.5 / d_model)
        )
        block.ffn.w_gate.weight.copy_(
            torch.randn(block.ffn.w_gate.weight.shape, generator=gen, dtype=torch.float32)
            * (1.0 / math.sqrt(d_model))
        )
        block.ffn.w_up.weight.copy_(
            torch.randn(block.ffn.w_up.weight.shape, generator=gen, dtype=torch.float32)
            * (1.0 / math.sqrt(d_model))
        )

        # Strictly zero residual output projections -> exact 0.0 residual contribution!
        _zero_linear(block.out_proj)
        _zero_linear(block.ffn.w_down)


def _init_identity_action_block(
    block: ActionDecoderBlock,
    *,
    init_seed: int = 0,
) -> None:
    """Initialize an `ActionDecoderBlock` so its residual delta is strictly 0.0
    while RMSNorm scales are 1.0 and inner SA/CA/FFN projections are non-zero
    for clean, NaN-free gradient flow starting on step 1.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
    with torch.no_grad():
        # Safe non-zero RMSNorm scales (= 1.0)
        block.norm_sa.weight.fill_(1.0)
        block.norm_ca_q.weight.fill_(1.0)
        block.norm_ca_kv.weight.fill_(1.0)
        block.norm_ffn.weight.fill_(1.0)

        d_model = float(block.d_model)
        qk_std = math.sqrt(1.5 / d_model)
        inv_d = 1.0 / math.sqrt(d_model)

        block.sa_qkv.weight.copy_(
            torch.randn(block.sa_qkv.weight.shape, generator=gen, dtype=torch.float32) * qk_std
        )
        block.ca_q.weight.copy_(
            torch.randn(block.ca_q.weight.shape, generator=gen, dtype=torch.float32) * qk_std
        )
        block.ca_kv.weight.copy_(
            torch.randn(block.ca_kv.weight.shape, generator=gen, dtype=torch.float32) * qk_std
        )
        block.ffn.w_gate.weight.copy_(
            torch.randn(block.ffn.w_gate.weight.shape, generator=gen, dtype=torch.float32) * inv_d
        )
        block.ffn.w_up.weight.copy_(
            torch.randn(block.ffn.w_up.weight.shape, generator=gen, dtype=torch.float32) * inv_d
        )

        # Strictly zero all three residual output projections -> exact 0.0 residual!
        _zero_linear(block.sa_out)
        _zero_linear(block.ca_out)
        _zero_linear(block.ffn.w_down)


def _resolve_insert_index(insert_position: Union[str, int], current_layers: int) -> int:
    if isinstance(insert_position, str):
        pos = insert_position.strip().lower()
        if pos == "end":
            return current_layers
        if pos == "start":
            return 0
        try:
            idx = int(pos)
        except ValueError as exc:
            raise ValueError(
                f"Invalid insert_position={insert_position!r}; expected 'end', 'start', or int"
            ) from exc
    else:
        idx = int(insert_position)
    if idx < 0:
        idx = current_layers + 1 + idx
    if not (0 <= idx <= current_layers):
        raise ValueError(
            f"insert_position={insert_position!r} out of bounds for {current_layers} existing layers"
        )
    return idx


def expand_model_add_one_block(
    base_model: PureCivFormer,
    *,
    target_stack: str = DEFAULT_TARGET_STACK,
    insert_position: Union[str, int] = "end",
    init_seed: int = 0,
    expected_d_model: Optional[int] = DEFAULT_D_MODEL,
) -> Tuple[PureCivFormer, Dict[str, Any]]:
    """Return a NEW `PureCivFormer` with +1 identity-initialized Transformer block.

    Does NOT mutate `base_model`. Strictly preserves `d_model` (default enforced = 128)
    and enforces C++ `CivFullControlNet.h` dynamic layer caps (`world_layers <= 8`,
    `action_layers <= 4`) so the exported `.cvfc v1` runs natively with zero C++ recompile.
    """
    if not isinstance(base_model, PureCivFormer):
        raise TypeError(
            f"expand_model_add_one_block requires PureCivFormer, got {type(base_model).__name__}"
        )
    stack = str(target_stack).strip().lower()
    if stack not in VALID_TARGET_STACKS:
        raise ValueError(
            f"Invalid target_stack={target_stack!r}; expected one of {VALID_TARGET_STACKS}"
        )
    if expected_d_model is not None and int(base_model.d_model) != int(expected_d_model):
        raise ValueError(
            f"Depth-only expansion requires d_model={expected_d_model}, got d_model={base_model.d_model}"
        )

    new_world_layers = int(base_model.world_layers) + (1 if stack == "world" else 0)
    new_action_layers = int(base_model.action_layers) + (1 if stack == "action" else 0)

    if new_world_layers > CPP_MAX_WORLD_LAYERS:
        raise ValueError(
            f"Expanded world_layers={new_world_layers} exceeds C++ MAX_WORLD_LAYERS={CPP_MAX_WORLD_LAYERS}"
        )
    if new_action_layers > CPP_MAX_ACTION_LAYERS:
        raise ValueError(
            f"Expanded action_layers={new_action_layers} exceeds C++ MAX_ACTION_LAYERS={CPP_MAX_ACTION_LAYERS}"
        )

    current_stack_len = int(base_model.world_layers) if stack == "world" else int(base_model.action_layers)
    insert_idx = _resolve_insert_index(insert_position, current_stack_len)

    expanded = PureCivFormer(
        d_model=int(base_model.d_model),
        n_heads=int(base_model.n_heads),
        world_layers=new_world_layers,
        action_layers=new_action_layers,
        d_ffn_world=int(base_model.d_ffn_world),
        d_ffn_action=int(base_model.d_ffn_action),
        l_world=int(base_model.l_world),
        d_world_in=int(base_model.d_world_in),
        d_mem=int(base_model.d_mem),
        n_plans=int(base_model.n_plans),
        n_subsystems=int(base_model.n_subsystems),
        n_verbs=int(base_model.n_verbs),
    )

    base_state = base_model.state_dict()
    exp_state = expanded.state_dict()
    prefix = "world_blocks." if stack == "world" else "action_blocks."

    with torch.no_grad():
        for name, tensor in base_state.items():
            if name.startswith(prefix):
                rest = name[len(prefix) :]
                idx_str, suffix = rest.split(".", 1)
                old_idx = int(idx_str)
                new_idx = old_idx if old_idx < insert_idx else old_idx + 1
                target_key = f"{prefix}{new_idx}.{suffix}"
                exp_state[target_key].copy_(tensor.detach())
            else:
                if name in exp_state:
                    exp_state[name].copy_(tensor.detach())

        expanded.load_state_dict(exp_state, strict=True)

        if stack == "world":
            new_blk = expanded.world_blocks[insert_idx]
            assert isinstance(new_blk, WorldSelfAttentionBlock)
            _init_identity_world_block(new_blk, init_seed=init_seed)
            added_block_name = f"world_blocks.{insert_idx}"
            zeroed_tensors = [
                f"{added_block_name}.out_proj.weight",
                f"{added_block_name}.ffn.w_down.weight",
            ]
        else:
            new_blk = expanded.action_blocks[insert_idx]
            assert isinstance(new_blk, ActionDecoderBlock)
            _init_identity_action_block(new_blk, init_seed=init_seed)
            added_block_name = f"action_blocks.{insert_idx}"
            zeroed_tensors = [
                f"{added_block_name}.sa_out.weight",
                f"{added_block_name}.ca_out.weight",
                f"{added_block_name}.ffn.w_down.weight",
            ]

    # Match device / eval mode of base_model
    base_param = next(base_model.parameters())
    expanded = expanded.to(device=base_param.device, dtype=base_param.dtype)
    expanded.train(base_model.training)

    base_inf_params = base_model.count_inference_params()
    exp_inf_params = expanded.count_inference_params()
    meta: Dict[str, Any] = {
        "target_stack": stack,
        "insert_index": insert_idx,
        "added_block_name": added_block_name,
        "zeroed_tensors": zeroed_tensors,
        "init_seed": int(init_seed),
        "d_model": int(expanded.d_model),
        "base_world_layers": int(base_model.world_layers),
        "expanded_world_layers": int(expanded.world_layers),
        "base_action_layers": int(base_model.action_layers),
        "expanded_action_layers": int(expanded.action_layers),
        "base_inference_params": int(base_inf_params),
        "expanded_inference_params": int(exp_inf_params),
        "added_inference_params": int(exp_inf_params - base_inf_params),
        "param_increase_pct": round(100.0 * (exp_inf_params - base_inf_params) / max(base_inf_params, 1), 3),
    }
    return expanded, meta


def expand_cvfc_add_one_block(
    base_cvfc_path: Union[str, os.PathLike[str]],
    out_cvfc_path: Union[str, os.PathLike[str]],
    *,
    target_stack: str = DEFAULT_TARGET_STACK,
    insert_position: Union[str, int] = "end",
    init_seed: int = 0,
    expected_d_model: Optional[int] = None,
) -> Dict[str, Any]:
    """Load a `.cvfc v1` checkpoint, add +1 identity-initialized Transformer block at fixed
    checkpoint width, and export a C++-compatible `.cvfc v1` checkpoint.
    """
    base_path = Path(base_cvfc_path)
    out_path = Path(out_cvfc_path)

    base_header = read_cvfc_header(base_path)
    base_valid, base_errs = validate_cpp_cvfc_header(base_header)
    if not base_valid:
        raise ValueError(f"Base .cvfc failed C++ header validation: {base_errs}")
    if base_header["arch_type"] != ARCH_PURE_CIVFORMER:
        raise ValueError(
            f"Only PureCivFormer (arch_type=0) is supported, got arch_type={base_header['arch_type']}"
        )

    base_model = load_cvfc_binary(base_path, device="cpu")
    if not isinstance(base_model, PureCivFormer):
        raise ValueError(f"Loaded model is {type(base_model).__name__}, expected PureCivFormer")

    expanded_model, expand_meta = expand_model_add_one_block(
        base_model,
        target_stack=target_stack,
        insert_position=insert_position,
        init_seed=init_seed,
        expected_d_model=expected_d_model,
    )
    export_meta = export_cvfc_binary(expanded_model, out_path)
    expanded_header = read_cvfc_header(out_path)
    exp_valid, exp_errs = validate_cpp_cvfc_header(expanded_header)
    if not exp_valid:
        raise RuntimeError(f"Exported expanded .cvfc failed C++ header validation: {exp_errs}")

    return {
        "base_cvfc": str(base_path),
        "expanded_cvfc": str(out_path),
        "base_header": base_header,
        "expanded_header": expanded_header,
        "cpp_header_valid": exp_valid,
        "export": export_meta,
        **expand_meta,
    }


# ============================================================================
# 3. Dual Action-Probability Parity Verifier (Python + Native C++ Game)
# ============================================================================

def _make_synthetic_subsystem_batch(
    *,
    k_cands: int,
    map_w: int,
    seed: int,
    d_world_in: int = D_WORLD_IN,
) -> Dict[str, Any]:
    """Create a deterministic batch covering ALL 15 subsystems (`sub_id = 0..14`)."""
    rng = np.random.default_rng(seed)
    B = N_SUBSYSTEMS
    K = int(k_cands)

    world_feat = rng.uniform(-1.0, 1.0, size=(B, L_WORLD, d_world_in)).astype(np.float32)
    world_type = np.zeros((B, L_WORLD), dtype=np.int64)
    for t_id, s, e in WORLD_TYPE_RANGES:
        world_type[:, s:e] = t_id

    world_mask = np.zeros((B, L_WORLD), dtype=bool)
    world_hex_qr = np.full((B, L_WORLD, 2), -1, dtype=np.int64)
    world_rel = np.full((B, L_WORLD, L_WORLD), 3, dtype=np.int64)

    active_slots = [
        0, 1, 2, 3, 4, 5, 6, 15, 16, 17, 23, 24, 28, 29,
        32, 33, 34, 35, 36, 46, 47, 48, 49, 57, 58, 59, 62,
    ]
    for b in range(B):
        for s in active_slots:
            world_mask[b, s] = True
            if s not in (0, 1, 2, 23, 24, 57, 62):
                world_hex_qr[b, s, 0] = int(rng.integers(-12, 64))
                world_hex_qr[b, s, 1] = int(rng.integers(0, 40))
        for i in active_slots:
            for j in active_slots:
                world_rel[b, i, j] = int(rng.integers(0, N_REL_BUCKETS))

    mem_prev = rng.uniform(-0.5, 0.5, size=(B, D_MEM)).astype(np.float32)
    act_feat = rng.uniform(-1.0, 1.0, size=(B, D_ACT_IN)).astype(np.float32)
    act_qr = np.full((B, 2), -1, dtype=np.int64)
    for b in range(B):
        if b % 2 == 0:
            act_qr[b, 0] = int(rng.integers(0, 40))
            act_qr[b, 1] = int(rng.integers(0, 30))

    cand_feat = rng.uniform(-1.0, 1.0, size=(B, K, D_CAND_IN)).astype(np.float32)
    cand_verb = rng.integers(0, N_VERBS, size=(B, K), dtype=np.int64)
    cand_ptr = np.full((B, K), -1, dtype=np.int64)
    cand_rel_qr = np.full((B, K, 2), NON_SPATIAL_REL_SENTINEL, dtype=np.int64)
    cand_mask = np.ones((B, K), dtype=bool)

    for b in range(B):
        for k in range(K):
            if k % 3 == 0:
                cand_ptr[b, k] = active_slots[(b + k) % len(active_slots)]
            elif k % 5 == 0:
                cand_ptr[b, k] = 10  # Dead slot -> tests dead-entity guard
            if k % 4 != 3:
                cand_rel_qr[b, k, 0] = int(rng.integers(-8, 9))
                cand_rel_qr[b, k, 1] = int(rng.integers(-8, 9))
        if K >= 4:
            cand_mask[b, -1] = False

    return {
        "source": f"synthetic_K{K}_mapw{map_w}_seed{seed}",
        "world_feat": torch.from_numpy(world_feat),
        "world_type": torch.from_numpy(world_type),
        "world_mask": torch.from_numpy(world_mask),
        "world_hex_qr": torch.from_numpy(world_hex_qr),
        "world_rel": torch.from_numpy(world_rel),
        "mem_prev": torch.from_numpy(mem_prev),
        "act_feat": torch.from_numpy(act_feat),
        "act_qr": torch.from_numpy(act_qr),
        "sub_id": torch.arange(B, dtype=torch.long),
        "cand_feat": torch.from_numpy(cand_feat),
        "cand_verb": torch.from_numpy(cand_verb),
        "cand_ptr": torch.from_numpy(cand_ptr),
        "cand_rel_qr": torch.from_numpy(cand_rel_qr),
        "cand_mask": torch.from_numpy(cand_mask),
        "map_w": int(map_w),
    }


def _native_trace_batches(path: Path, limit: int) -> Optional[List[Dict[str, Any]]]:
    """Return None for BC shards. Native records have per-decision K and per-world L."""
    from civ_ai.civ5.training.fct1_stream_reader import _read_raw_bytes, read_cpp_fct1_stream

    raw, _ = _read_raw_bytes(path)
    # Word 4 is world length (64) for BC and feature dtype (0/1) for the recorder.
    if len(raw) >= 20 and struct.unpack_from("<I", raw, 16)[0] == L_WORLD:
        return None
    stream = read_cpp_fct1_stream(raw, allow_truncated=False)
    batches = []
    for dec in stream.decisions[:limit]:
        key = (dec.seat, dec.world_epoch_id)
        if key not in stream.world_index_by_seat_epoch or not dec.num_cands:
            raise ValueError(f"Invalid native decision in {path} at {key}")
        world = stream.worlds[stream.world_index_by_seat_epoch[key]]
        batches.append({
            "source": f"native:{path.name}",
            "world_feat": torch.from_numpy(world.feat)[None],
            "world_type": torch.from_numpy(world.type_id).long()[None],
            "world_mask": torch.from_numpy(world.mask)[None],
            "world_hex_qr": torch.from_numpy(world.hex_qr).long()[None],
            "world_rel": torch.from_numpy(world.get_rel_id()).long()[None],
            "mem_prev": torch.from_numpy(world.mem)[None] if world.mem is not None else torch.zeros(1, D_MEM),
            "plan_probs": torch.from_numpy(world.plan_probs)[None] if world.plan_probs is not None else None,
            "act_feat": torch.from_numpy(dec.act_feat)[None],
            "act_qr": torch.from_numpy(dec.act_qr).long()[None],
            "sub_id": torch.tensor([dec.sub_id]),
            "cand_feat": torch.from_numpy(dec.cand_feat)[None],
            "cand_verb": torch.from_numpy(dec.cand_verb).long()[None],
            "cand_ptr": torch.from_numpy(dec.cand_ptr).long()[None],
            "cand_rel_qr": torch.from_numpy(dec.cand_rel_qr).long()[None],
            "cand_mask": torch.ones(1, dec.num_cands, dtype=torch.bool),
            "map_w": world.effective_map_w,
        })
    if not batches:
        raise ValueError(f"No native decisions to compare in {path}")
    return batches


def _load_real_state_batches(
    state_paths: Sequence[Union[str, os.PathLike[str]]],
    *,
    max_samples_per_file: int = 128,
) -> List[Dict[str, Any]]:
    """Load real `.npz` and/or `.fct1` state files into model-ready batches."""
    batches: List[Dict[str, Any]] = []
    for raw_path in state_paths:
        p = Path(raw_path)
        if not p.exists():
            raise FileNotFoundError(f"State file not found: {p}")
        suffix = p.suffix.lower()
        name_lower = p.name.lower()

        if suffix == ".npz":
            with np.load(p, allow_pickle=False) as data:
                keys = set(data.files)
                wf = np.asarray(data["world_feat"], dtype=np.float32)
                if wf.ndim == 2:
                    # Single sample -> add batch dim
                    def _as_batch(arr: np.ndarray) -> np.ndarray:
                        return np.expand_dims(arr, axis=0)
                else:
                    def _as_batch(arr: np.ndarray) -> np.ndarray:
                        return arr[:max_samples_per_file]

                wf = _as_batch(wf)
                B = int(wf.shape[0])
                wt = _as_batch(np.asarray(data["world_type"], dtype=np.int64))
                wm = _as_batch(np.asarray(data["world_mask"], dtype=bool))
                wh = _as_batch(np.asarray(data["world_hex_qr"], dtype=np.int64))
                wr = _as_batch(np.asarray(data["world_rel"], dtype=np.int64)) if "world_rel" in keys else None
                ws = _as_batch(np.asarray(data["world_side"], dtype=np.int64)) if "world_side" in keys else None
                mp = (
                    _as_batch(np.asarray(data["mem_prev"], dtype=np.float32))
                    if "mem_prev" in keys
                    else np.zeros((B, D_MEM), dtype=np.float32)
                )
                af = _as_batch(np.asarray(data["act_feat"], dtype=np.float32))
                aqr = _as_batch(np.asarray(data["act_qr"], dtype=np.int64))
                sub_arr = np.asarray(data["sub_id"], dtype=np.int64)
                if sub_arr.ndim == 0:
                    sub_arr = np.full((B,), int(sub_arr.item()), dtype=np.int64)
                else:
                    sub_arr = sub_arr[:B]
                cf = _as_batch(np.asarray(data["cand_feat"], dtype=np.float32))
                cv = _as_batch(np.asarray(data["cand_verb"], dtype=np.int64))
                cp = _as_batch(np.asarray(data["cand_ptr"], dtype=np.int64))
                cr = _as_batch(np.asarray(data["cand_rel_qr"], dtype=np.int64))
                cm_key = "cand_mask" if "cand_mask" in keys else "legal_mask"
                cm = _as_batch(np.asarray(data[cm_key], dtype=bool))
                map_w = int(np.asarray(data["map_w"]).reshape(-1)[0]) if "map_w" in keys else 0

                batch: Dict[str, Any] = {
                    "source": f"npz:{p.name}",
                    "world_feat": torch.from_numpy(wf.copy()),
                    "world_type": torch.from_numpy(wt.copy()),
                    "world_mask": torch.from_numpy(wm.copy()),
                    "world_hex_qr": torch.from_numpy(wh.copy()),
                    "world_rel": torch.from_numpy(wr.copy()) if wr is not None else None,
                    "world_side": torch.from_numpy(ws.copy()) if ws is not None else None,
                    "mem_prev": torch.from_numpy(mp.copy()),
                    "act_feat": torch.from_numpy(af.copy()),
                    "act_qr": torch.from_numpy(aqr.copy()),
                    "sub_id": torch.from_numpy(sub_arr.copy()),
                    "cand_feat": torch.from_numpy(cf.copy()),
                    "cand_verb": torch.from_numpy(cv.copy()),
                    "cand_ptr": torch.from_numpy(cp.copy()),
                    "cand_rel_qr": torch.from_numpy(cr.copy()),
                    "cand_mask": torch.from_numpy(cm.copy()),
                    "map_w": map_w,
                }
                batches.append(batch)

        elif name_lower.endswith((".fct1", ".fct1.zst", ".fct1.gz", ".jsonl")):
            from civ_ai.civ5.training.pure_civformer_bc import (
                collate_bc_batch,
                load_bc_dataset,
            )

            if not name_lower.endswith(".jsonl"):
                native = _native_trace_batches(p, max_samples_per_file)
                if native is not None:
                    batches.extend(native)
                    continue
            ds = load_bc_dataset([p])
            n_take = min(len(ds), int(max_samples_per_file))
            if n_take <= 0:
                continue
            idxs = list(range(n_take))
            collated = collate_bc_batch(ds, idxs, device="cpu", permute_entities=False)
            mem_rows = []
            map_w = 0
            for dec_i in idxs:
                ep = ds.epochs[ds.decisions[dec_i].epoch_idx]
                if map_w == 0 and getattr(ep, "map_w", 0):
                    map_w = int(ep.map_w)
                ep_mem = getattr(ep, "mem_prev", None)
                if ep_mem is not None:
                    mem_rows.append(np.asarray(ep_mem, dtype=np.float32).reshape(D_MEM))
                else:
                    mem_rows.append(np.zeros((D_MEM,), dtype=np.float32))
            mem_prev_t = torch.from_numpy(np.stack(mem_rows, axis=0))
            batches.append(
                {
                    "source": f"fct1:{p.name}",
                    "world_feat": collated["world_feat"],
                    "world_type": collated["world_type"],
                    "world_mask": collated["world_mask"],
                    "world_hex_qr": collated["world_hex_qr"],
                    "world_rel": collated["world_rel"],
                    "world_side": None,
                    "mem_prev": mem_prev_t,
                    "act_feat": collated["act_feat"],
                    "act_qr": collated["act_qr"],
                    "sub_id": collated["sub_id"],
                    "cand_feat": collated["cand_feat"],
                    "cand_verb": collated["cand_verb"],
                    "cand_ptr": collated["cand_ptr"],
                    "cand_rel_qr": collated["cand_rel_qr"],
                    "cand_mask": collated["cand_mask"],
                    "map_w": map_w,
                }
            )
        else:
            raise ValueError(f"Unsupported state file format for {p}; expected .npz or .fct1/.jsonl")
    return batches


def _masked_action_probs(logits: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
    """Compute legal-action softmax probabilities `P(a|s)` with illegal slots strictly 0.0."""
    legal = cand_mask.to(device=logits.device, dtype=torch.bool)
    any_legal = legal.any(dim=-1, keepdim=True)
    safe_legal = torch.where(any_legal, legal, torch.ones_like(legal))
    masked = logits.float().masked_fill(~safe_legal, -1e9)
    probs = F.softmax(masked, dim=-1)
    return torch.where(legal, probs, torch.zeros_like(probs))


def verify_python_action_prob_parity(
    base: Union[PureCivFormer, str, os.PathLike[str]],
    expanded: Union[PureCivFormer, str, os.PathLike[str]],
    *,
    state_paths: Optional[Sequence[Union[str, os.PathLike[str]]]] = None,
    synthetic_configs: Sequence[Tuple[int, int, int]] = (
        (2, 66, 101),
        (8, 66, 202),
        (24, 66, 303),
        (64, 0, 404),
    ),
    prob_tol: float = DEFAULT_PARITY_TOL,
    device: str = "cpu",
    max_real_samples_per_file: int = 128,
    strict: bool = True,
) -> Dict[str, Any]:
    """Verify Python action-probability parity BEFORE training step 0.

    Asserts `max |P_expanded(a|s) - P_orig(a|s)| < prob_tol` (default `1e-5`) and
    `100%` argmax agreement across all 15 subsystems (+ any provided real `.npz`/`.fct1` states).
    """
    dev = torch.device(device)
    base_model = load_cvfc_binary(base, device=dev) if isinstance(base, (str, os.PathLike)) else base.to(dev)
    exp_model = load_cvfc_binary(expanded, device=dev) if isinstance(expanded, (str, os.PathLike)) else expanded.to(dev)

    if not isinstance(base_model, PureCivFormer) or not isinstance(exp_model, PureCivFormer):
        raise TypeError("Both base and expanded models must be PureCivFormer instances")

    base_model.eval()
    exp_model.eval()

    batches: List[Dict[str, Any]] = [
        _make_synthetic_subsystem_batch(k_cands=k, map_w=mw, seed=sd, d_world_in=base_model.d_world_in)
        for (k, mw, sd) in synthetic_configs
    ]
    real_sources: List[str] = []
    if state_paths:
        real_batches = _load_real_state_batches(
            state_paths, max_samples_per_file=max_real_samples_per_file
        )
        real_sources = list(dict.fromkeys(b["source"] for b in real_batches))
        batches.extend(real_batches)

    max_prob_diff = 0.0
    max_logit_diff = 0.0
    max_h_world_diff = 0.0
    max_mem_diff = 0.0
    max_plan_diff = 0.0
    total_decisions = 0
    argmax_matches = 0
    per_sub_max_prob_diff: Dict[int, float] = {}
    per_sub_counts: Dict[int, int] = {}

    with torch.no_grad():
        for batch in batches:
            wf = batch["world_feat"].to(dev)
            wt = batch["world_type"].to(dev)
            wm = batch["world_mask"].to(dev)
            wh = batch["world_hex_qr"].to(dev)
            wr = batch["world_rel"].to(dev) if batch.get("world_rel") is not None else None
            ws = batch["world_side"].to(dev) if batch.get("world_side") is not None else None
            mp = batch["mem_prev"].to(dev)
            af = batch["act_feat"].to(dev)
            aqr = batch["act_qr"].to(dev)
            sub_id = batch["sub_id"].to(dev)
            cf = batch["cand_feat"].to(dev)
            cv = batch["cand_verb"].to(dev)
            cp = batch["cand_ptr"].to(dev)
            cr = batch["cand_rel_qr"].to(dev)
            cm = batch["cand_mask"].to(dev)
            map_w = int(batch["map_w"])

            plan = batch.get("plan_probs")

            def evaluate(model: PureCivFormer) -> Dict[str, torch.Tensor]:
                h, mem, probs = model.encode_world(
                    wf, wt, wm, wh, wr, mp, map_w=map_w, world_side=ws, use_sdpa=False,
                    plan_probs_override=plan.to(dev) if plan is not None else None,
                )
                logits = model.score_actions(
                    h, wm, wh, af, aqr, sub_id, cf, cv, cp, cr, cm, map_w=map_w, use_sdpa=False,
                )
                return dict(logits=logits, H_world=h, mem_next=mem, plan_probs=probs)

            out_b, out_e = evaluate(base_model), evaluate(exp_model)
            p_b = _masked_action_probs(out_b["logits"], cm)
            p_e = _masked_action_probs(out_e["logits"], cm)

            prob_abs = (p_e - p_b).abs()
            batch_max_prob = float(prob_abs.max().item()) if prob_abs.numel() > 0 else 0.0
            max_prob_diff = max(max_prob_diff, batch_max_prob)

            legal = cm.to(dtype=torch.bool)
            if legal.any():
                logit_abs = (out_e["logits"][legal] - out_b["logits"][legal]).abs()
                max_logit_diff = max(max_logit_diff, float(logit_abs.max().item()))

            max_h_world_diff = max(
                max_h_world_diff, float((out_e["H_world"] - out_b["H_world"]).abs().max().item())
            )
            max_mem_diff = max(
                max_mem_diff, float((out_e["mem_next"] - out_b["mem_next"]).abs().max().item())
            )
            max_plan_diff = max(
                max_plan_diff, float((out_e["plan_probs"] - out_b["plan_probs"]).abs().max().item())
            )

            # Argmax agreement on rows with >= 1 legal candidate
            has_legal = legal.any(dim=-1)
            if has_legal.any():
                arg_b = p_b[has_legal].argmax(dim=-1)
                arg_e = p_e[has_legal].argmax(dim=-1)
                argmax_matches += int((arg_b == arg_e).sum().item())
                total_decisions += int(has_legal.sum().item())

            row_max_prob = prob_abs.max(dim=-1).values.cpu().tolist()
            sub_list = sub_id.cpu().tolist()
            for sid, rdiff in zip(sub_list, row_max_prob):
                s_int = int(sid)
                per_sub_counts[s_int] = per_sub_counts.get(s_int, 0) + 1
                per_sub_max_prob_diff[s_int] = max(per_sub_max_prob_diff.get(s_int, 0.0), float(rdiff))

    argmax_agreement = float(argmax_matches) / float(max(total_decisions, 1))
    covered_subsystems = sorted(per_sub_counts.keys())
    all_15_covered = covered_subsystems == list(range(N_SUBSYSTEMS))
    passed = (
        (max_prob_diff < float(prob_tol))
        and (argmax_agreement == 1.0)
        and all_15_covered
    )

    report: Dict[str, Any] = {
        "passed": passed,
        "prob_tol": float(prob_tol),
        "max_prob_diff": max_prob_diff,
        "max_logit_diff": max_logit_diff,
        "max_h_world_diff": max_h_world_diff,
        "max_mem_diff": max_mem_diff,
        "max_plan_diff": max_plan_diff,
        "total_decisions": total_decisions,
        "argmax_matches": argmax_matches,
        "argmax_agreement": argmax_agreement,
        "all_15_subsystems_covered": all_15_covered,
        "subsystems_covered": covered_subsystems,
        "per_subsystem_max_prob_diff": {
            SUBSYSTEM_NAMES[s] if 0 <= s < len(SUBSYSTEM_NAMES) else str(s): per_sub_max_prob_diff[s]
            for s in covered_subsystems
        },
        "real_state_sources": real_sources,
        "base_dims": {
            "d_model": int(base_model.d_model),
            "world_layers": int(base_model.world_layers),
            "action_layers": int(base_model.action_layers),
        },
        "expanded_dims": {
            "d_model": int(exp_model.d_model),
            "world_layers": int(exp_model.world_layers),
            "action_layers": int(exp_model.action_layers),
        },
    }

    if strict and not passed:
        raise AssertionError(
            f"Python parity gate FAILED: max_prob_diff={max_prob_diff:.3e} (tol={prob_tol:.1e}), "
            f"argmax_agreement={argmax_agreement:.6f}, all_15_covered={all_15_covered}"
        )
    return report


@dataclasses.dataclass(frozen=True)
class NativeGameRunSpec:
    """Parameters for a single deterministic `civ5-headless` parity game run."""

    arm_name: str
    weights_path: str
    binary_path: str
    db_path: str = ""
    map_script: str = "Pangaea.lua"
    size: str = "WORLDSIZE_SMALL"
    speed: str = "GAMESPEED_QUICK"
    players: int = 6
    turns: int = 120
    seed: int = 1001
    save_path: str = ""
    seat: int = 0
    lua_flags: Tuple[str, ...] = ()
    timeout_s: int = 900
    work_dir: str = ""


@dataclasses.dataclass(frozen=True)
class NativeGameRunResult:
    """Parsed outcome, executed decision trace, and CPU timing from a native game run."""

    arm_name: str
    returncode: int
    elapsed_ms: float
    turns_played: int
    winner: int
    victory_type: str
    official_ended: bool
    decisions: Tuple[Tuple[int, int, int], ...]  # Sequence of (turn, sub_id, chosen_idx)
    summary_sha256: str = ""

    @property
    def ms_per_turn(self) -> float:
        return float(self.elapsed_ms) / float(max(int(self.turns_played), 1))


def _parse_summary_end_turn(summary_csv: Path) -> int:
    if not summary_csv.exists():
        return 0
    end_turn = 0
    with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            raw_t = row.get("turn") or row.get("Turn") or "0"
            try:
                end_turn = max(end_turn, int(float(raw_t)))
            except ValueError:
                pass
    return end_turn


def _parse_events_outcome(events_csv: Path) -> Tuple[bool, int, str]:
    if not events_csv.exists():
        return False, -1, "NONE"
    official_ended = False
    winner = -1
    victory_type = "NONE"
    with open(events_csv, "r", encoding="utf-8", errors="replace") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            ev = (row.get("event") or row.get("type") or "").strip().upper()
            if "GAME_OVER" in ev or "VICTORY" in ev:
                official_ended = True
                raw_w = row.get("winner") or row.get("player") or row.get("seat") or "-1"
                try:
                    winner = int(float(raw_w))
                except ValueError:
                    winner = -1
                victory_type = (row.get("victory") or row.get("victory_type") or row.get("detail") or "UNKNOWN").strip()
    return official_ended, winner, victory_type


def _default_native_game_runner(spec: NativeGameRunSpec) -> NativeGameRunResult:
    """Execute one deterministic (`CIV5_FC_TEMP=0.000`) `civ5-headless` game and collect
    its recorded `.fct1` decisions, outcome, and exact wall-clock `ms/turn`.
    """
    tmp_root = Path(spec.work_dir) if spec.work_dir else Path(tempfile.mkdtemp(prefix="fc_depth_parity_"))
    gdir = tmp_root / f"{spec.arm_name}_s{spec.seed}_p{spec.seat}_{os.getpid()}"
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)

    sum_csv = gdir / "summary.csv"
    ev_csv = gdir / "events.csv"
    wars_csv = gdir / "wars.csv"
    audit_path = gdir / "audit.json"
    fct1_path = gdir / "g.fct1"

    cmd: List[str] = [spec.binary_path]
    if spec.db_path:
        local_db = gdir / "equal.db"
        shutil.copyfile(spec.db_path, local_db)
        cmd.extend(["--db", str(local_db)])
    cmd.extend([
        "--text-db", "",
        "--logs", "",
        *list(spec.lua_flags),
        "--map", spec.map_script,
        "--size", spec.size,
        "--speed", spec.speed,
        "--handicap", "HANDICAP_PRINCE",
        "--players", str(int(spec.players)),
        "--turns", str(int(spec.turns)),
        "--seed", str(int(spec.seed)),
        "--summary", str(sum_csv),
        "--events", str(ev_csv),
        "--wars", str(wars_csv),
    ])
    if spec.save_path:
        cmd.extend(["--load-save", str(spec.save_path)])

    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    env["CIV5_FULL_CONTROL_MASK"] = str(1 << int(spec.seat))
    env["CIV5_FC_WEIGHTS"] = str(spec.weights_path)
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.000"
    env["CIV5_FC_AUDIT_PATH"] = str(audit_path)
    env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
    env["CIV5_NN_MASK"] = "0"

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=int(spec.timeout_s),
        check=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    turns_played = _parse_summary_end_turn(sum_csv)
    official_ended, winner, victory_type = _parse_events_outcome(ev_csv)
    summary_sha = hashlib.sha256(sum_csv.read_bytes()).hexdigest() if sum_csv.exists() else ""

    decisions: List[Tuple[int, int, int]] = []
    if fct1_path.exists() and fct1_path.stat().st_size > 0:
        from civ_ai.civ5.training.pure_civformer_bc import read_fct1_shard

        epochs, decs = read_fct1_shard(fct1_path)
        for d in decs:
            turn_val = int(epochs[d.epoch_idx].turn) if 0 <= d.epoch_idx < len(epochs) else -1
            decisions.append((turn_val, int(d.sub_id), int(d.chosen_idx)))

    return NativeGameRunResult(
        arm_name=spec.arm_name,
        returncode=int(proc.returncode),
        elapsed_ms=elapsed_ms,
        turns_played=turns_played,
        winner=winner,
        victory_type=victory_type,
        official_ended=official_ended,
        decisions=tuple(decisions),
        summary_sha256=summary_sha,
    )


def verify_native_game_parity(
    base_cvfc: Union[str, os.PathLike[str]],
    expanded_cvfc: Union[str, os.PathLike[str]],
    *,
    binary_path: Optional[str] = None,
    db_path: str = "",
    map_script: str = "Pangaea.lua",
    size: str = "WORLDSIZE_SMALL",
    speed: str = "GAMESPEED_QUICK",
    players: int = 6,
    turns: int = 120,
    seed: int = 1001,
    save_path: str = "",
    seat: int = 0,
    lua_flags: Sequence[str] = (),
    timeout_s: int = 900,
    work_dir: str = "",
    runner: Optional[Callable[[NativeGameRunSpec], NativeGameRunResult]] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Run original `.cvfc` vs expanded `+1 block` `.cvfc` through `civ5-headless` on the
    exact same seed/save, asserting identical decisions/outcomes and measuring CPU `ms/turn`
    overhead (`expanded_ms_per_turn / base_ms_per_turn`).
    """
    if runner is None and not binary_path:
        return {
            "status": "skipped_no_binary",
            "passed": None,
            "reason": "No --binary provided for native civ5-headless verification.",
        }

    exec_fn = runner if runner is not None else _default_native_game_runner
    common = dict(
        binary_path=str(binary_path or ""),
        db_path=str(db_path),
        map_script=str(map_script),
        size=str(size),
        speed=str(speed),
        players=int(players),
        turns=int(turns),
        seed=int(seed),
        save_path=str(save_path),
        seat=int(seat),
        lua_flags=tuple(lua_flags),
        timeout_s=int(timeout_s),
        work_dir=str(work_dir),
    )

    base_res = exec_fn(NativeGameRunSpec(arm_name="base", weights_path=str(base_cvfc), **common))
    exp_res = exec_fn(NativeGameRunSpec(arm_name="expanded_plus1", weights_path=str(expanded_cvfc), **common))

    rc_ok = (base_res.returncode == 0) and (exp_res.returncode == 0)
    outcome_match = (
        (base_res.winner == exp_res.winner)
        and (base_res.victory_type == exp_res.victory_type)
        and (base_res.turns_played == exp_res.turns_played)
        and (base_res.official_ended == exp_res.official_ended)
    )
    summary_match = (
        True
        if (not base_res.summary_sha256 and not exp_res.summary_sha256)
        else (base_res.summary_sha256 == exp_res.summary_sha256)
    )

    n_base_dec = len(base_res.decisions)
    n_exp_dec = len(exp_res.decisions)
    min_len = min(n_base_dec, n_exp_dec)
    first_mismatch_idx: Optional[int] = None
    matched_decisions = 0
    for i in range(min_len):
        if base_res.decisions[i] == exp_res.decisions[i]:
            matched_decisions += 1
        elif first_mismatch_idx is None:
            first_mismatch_idx = i
    if first_mismatch_idx is None and n_base_dec != n_exp_dec:
        first_mismatch_idx = min_len

    total_cmp = max(n_base_dec, n_exp_dec, 1)
    decision_match_rate = float(matched_decisions) / float(total_cmp) if (n_base_dec > 0 or n_exp_dec > 0) else 1.0
    decisions_exact = (n_base_dec == n_exp_dec) and (matched_decisions == n_base_dec)

    base_ms_pt = base_res.ms_per_turn
    exp_ms_pt = exp_res.ms_per_turn
    ms_ratio = (exp_ms_pt / base_ms_pt) if base_ms_pt > 0.0 else float("inf")
    overhead_pct = (ms_ratio - 1.0) * 100.0 if math.isfinite(ms_ratio) else float("inf")

    passed = rc_ok and outcome_match and summary_match and decisions_exact

    report: Dict[str, Any] = {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "seed": int(seed),
        "save_path": str(save_path),
        "base": {
            "returncode": base_res.returncode,
            "elapsed_ms": round(base_res.elapsed_ms, 3),
            "turns_played": base_res.turns_played,
            "ms_per_turn": round(base_ms_pt, 4),
            "winner": base_res.winner,
            "victory_type": base_res.victory_type,
            "official_ended": base_res.official_ended,
            "num_decisions": n_base_dec,
            "summary_sha256": base_res.summary_sha256,
        },
        "expanded": {
            "returncode": exp_res.returncode,
            "elapsed_ms": round(exp_res.elapsed_ms, 3),
            "turns_played": exp_res.turns_played,
            "ms_per_turn": round(exp_ms_pt, 4),
            "winner": exp_res.winner,
            "victory_type": exp_res.victory_type,
            "official_ended": exp_res.official_ended,
            "num_decisions": n_exp_dec,
            "summary_sha256": exp_res.summary_sha256,
        },
        "parity": {
            "returncode_ok": rc_ok,
            "outcome_match": outcome_match,
            "summary_match": summary_match,
            "decisions_exact": decisions_exact,
            "decision_match_rate": decision_match_rate,
            "first_mismatch_idx": first_mismatch_idx,
        },
        "cpu_overhead": {
            "base_ms_per_turn": round(base_ms_pt, 4),
            "expanded_ms_per_turn": round(exp_ms_pt, 4),
            "ms_per_turn_ratio": round(ms_ratio, 6) if math.isfinite(ms_ratio) else None,
            "overhead_pct": round(overhead_pct, 3) if math.isfinite(overhead_pct) else None,
        },
    }

    if strict and not passed:
        raise AssertionError(
            f"Native C++ game parity FAILED: rc_ok={rc_ok}, outcome_match={outcome_match}, "
            f"summary_match={summary_match}, decisions_exact={decisions_exact} "
            f"(first_mismatch_idx={first_mismatch_idx})"
        )
    return report


# ============================================================================
# 4. Map-Held-Out Equal-Compute Comparison Harness + Spend Gate Guard
# ============================================================================

MapGroupKey = Tuple[str, str, int]


def extract_map_group_key(record: Dict[str, Any]) -> MapGroupKey:
    """Extract canonical `(difficulty, map_name, map_seed)` map-group key from a dataset record."""
    difficulty = str(record.get("difficulty") or record.get("handicap") or "UNKNOWN").strip()
    map_name = str(record.get("map_name") or record.get("map") or "UNKNOWN").strip()
    raw_seed = record.get("map_seed")
    if raw_seed is None:
        raw_seed = record.get("seed")
    if raw_seed is None:
        raise ValueError(f"Record missing map_seed/seed field: {record}")
    return (difficulty, map_name, int(raw_seed))


def is_verified_outcome_flip_record(record: Dict[str, Any]) -> bool:
    """Return True iff record represents a verified outcome-flipping contrastive example."""
    if bool(record.get("verified_outcome_flip", False)):
        return True
    if bool(record.get("flip_verified", False)):
        return True
    if bool(record.get("outcome_flip", False)) and bool(record.get("verified", False)):
        return True
    return False


def count_verified_outcome_flip_maps(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Count distinct `(difficulty, map_name, map_seed)` maps with >=1 verified outcome flip."""
    all_maps = sorted({extract_map_group_key(r) for r in records})
    verified_flip_maps = sorted(
        {extract_map_group_key(r) for r in records if is_verified_outcome_flip_record(r)}
    )
    return {
        "n_total_records": len(records),
        "n_total_maps": len(all_maps),
        "n_verified_outcome_flip_records": sum(1 for r in records if is_verified_outcome_flip_record(r)),
        "n_verified_outcome_flip_maps": len(verified_flip_maps),
        "verified_outcome_flip_maps": [
            {"difficulty": d, "map_name": m, "map_seed": s} for (d, m, s) in verified_flip_maps
        ],
    }


def split_by_map_group(
    records: Sequence[Dict[str, Any]],
    *,
    holdout_frac: float = 0.25,
    split_seed: int = 42,
    min_holdout_maps: int = 1,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Strictly split contrastive dataset by `(difficulty, map_name, map_seed)` map groups.

    Guarantees ZERO map-group overlap between `train_records` and `holdout_records`.
    """
    if not (0.0 < float(holdout_frac) < 1.0):
        raise ValueError(f"holdout_frac must be in (0, 1), got {holdout_frac}")

    grouped: Dict[MapGroupKey, List[Dict[str, Any]]] = {}
    for rec in records:
        k = extract_map_group_key(rec)
        grouped.setdefault(k, []).append(rec)

    unique_keys = sorted(grouped.keys())
    n_maps = len(unique_keys)
    if n_maps < 2:
        # Cannot form a non-empty disjoint train+holdout split with <2 distinct maps
        return list(records), [], {
            "n_total_maps": n_maps,
            "n_train_maps": n_maps,
            "n_holdout_maps": 0,
            "n_train_records": len(records),
            "n_holdout_records": 0,
            "disjoint_verified": True,
            "train_map_keys": [list(k) for k in unique_keys],
            "holdout_map_keys": [],
        }

    # Deterministic seeded shuffle over canonical sorted keys
    rng = np.random.default_rng(int(split_seed))
    perm = rng.permutation(n_maps).tolist()
    shuffled = [unique_keys[i] for i in perm]

    n_holdout = max(int(min_holdout_maps), int(round(n_maps * float(holdout_frac))))
    n_holdout = min(n_holdout, n_maps - 1)  # Always leave >=1 map in train

    holdout_keys = set(shuffled[:n_holdout])
    train_keys = set(shuffled[n_holdout:])
    assert train_keys.isdisjoint(holdout_keys), "Map-group holdout leakage detected!"

    train_records: List[Dict[str, Any]] = []
    holdout_records: List[Dict[str, Any]] = []
    for rec in records:
        k = extract_map_group_key(rec)
        if k in holdout_keys:
            holdout_records.append(rec)
        else:
            train_records.append(rec)

    split_meta = {
        "n_total_maps": n_maps,
        "n_train_maps": len(train_keys),
        "n_holdout_maps": len(holdout_keys),
        "n_train_records": len(train_records),
        "n_holdout_records": len(holdout_records),
        "disjoint_verified": train_keys.isdisjoint(holdout_keys),
        "train_map_keys": [list(k) for k in sorted(train_keys)],
        "holdout_map_keys": [list(k) for k in sorted(holdout_keys)],
    }
    return train_records, holdout_records, split_meta


def check_spend_gate(
    n_verified_outcome_flip_maps: int,
    *,
    min_verified_maps: int = DEFAULT_MIN_VERIFIED_MAPS,
    allow_spend: bool = False,
) -> Dict[str, Any]:
    """Evaluate the Priority 3 Spend Gate Guard.

    Live spend is authorized ONLY when:
      1. `n_verified_outcome_flip_maps >= min_verified_maps` (default 5), AND
      2. `allow_spend` (`--allow-spend`) is explicitly True.
    """
    reasons: List[str] = []
    if int(n_verified_outcome_flip_maps) < int(min_verified_maps):
        reasons.append(
            f"verified_outcome_flip_maps={n_verified_outcome_flip_maps} < "
            f"min_verified_maps={min_verified_maps}"
        )
    if not bool(allow_spend):
        reasons.append("--allow-spend not explicitly enabled (prep-only zero-spend default)")

    authorized = len(reasons) == 0
    return {
        "spend_authorized": authorized,
        "n_verified_outcome_flip_maps": int(n_verified_outcome_flip_maps),
        "min_verified_maps": int(min_verified_maps),
        "allow_spend": bool(allow_spend),
        "block_reasons": reasons,
    }


def load_contrastive_dataset(path: Union[str, os.PathLike[str]]) -> List[Dict[str, Any]]:
    """Load a verified contrastive dataset from `.json` or `.jsonl`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Contrastive dataset not found: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if p.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    parsed = json.loads(text)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in ("records", "examples", "pairs", "items"):
            if isinstance(parsed.get(key), list):
                return list(parsed[key])
    raise ValueError(f"Unrecognized dataset JSON structure in {p}")


def _estimate_relative_step_cost(
    base_header: Optional[Dict[str, int]],
    expanded_header: Optional[Dict[str, int]],
    native_ms_ratio: Optional[float] = None,
) -> float:
    """Estimate expanded / base per-step compute ratio for equal-compute step budgeting."""
    if native_ms_ratio is not None and math.isfinite(native_ms_ratio) and native_ms_ratio > 0.0:
        return float(native_ms_ratio)
    if base_header and expanded_header:
        bf = float(base_header.get("total_floats", 0))
        ef = float(expanded_header.get("total_floats", 0))
        if bf > 0.0 and ef > 0.0:
            return ef / bf
    return 1.15  # Conservative fallback estimate for +1 block at d_model=128


def plan_depth_ab_comparison(
    records: Sequence[Dict[str, Any]],
    *,
    base_cvfc: Union[str, os.PathLike[str]] = "",
    expanded_cvfc: Union[str, os.PathLike[str]] = "",
    min_verified_maps: int = DEFAULT_MIN_VERIFIED_MAPS,
    allow_spend: bool = False,
    dry_run: bool = True,
    holdout_frac: float = 0.25,
    split_seed: int = 42,
    base_compute_steps: int = 1000,
    native_parity_report: Optional[Dict[str, Any]] = None,
    ab_executor: Optional[
        Callable[[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]], Dict[str, Any]]
    ] = None,
) -> Dict[str, Any]:
    """Plan (or, when spend gate is open and `dry_run=False`, execute) a map-held-out
    equal-compute A/B comparison between `base` (d_model=128) and `+1 block` (d_model=128).

    Strictly enforces:
      - Map-group holdout split by `(difficulty, map_name, map_seed)`
      - Spend Gate Guard (`n_verified_outcome_flip_maps >= min_verified_maps` AND `allow_spend`)
      - Equal total compute step scaling between `base` and `expanded_plus1`
      - Structured reporting of held-out plan-choice accuracy, fresh-map official wins,
        and native `ms/turn` CPU cost.
    """
    flip_summary = count_verified_outcome_flip_maps(records)
    gate = check_spend_gate(
        flip_summary["n_verified_outcome_flip_maps"],
        min_verified_maps=min_verified_maps,
        allow_spend=allow_spend,
    )
    train_records, holdout_records, split_meta = split_by_map_group(
        records, holdout_frac=holdout_frac, split_seed=split_seed
    )

    base_hdr = read_cvfc_header(base_cvfc) if (base_cvfc and Path(base_cvfc).exists()) else None
    exp_hdr = read_cvfc_header(expanded_cvfc) if (expanded_cvfc and Path(expanded_cvfc).exists()) else None

    native_ratio: Optional[float] = None
    base_ms_pt: Optional[float] = None
    exp_ms_pt: Optional[float] = None
    if native_parity_report and isinstance(native_parity_report.get("cpu_overhead"), dict):
        co = native_parity_report["cpu_overhead"]
        native_ratio = co.get("ms_per_turn_ratio")
        base_ms_pt = co.get("base_ms_per_turn")
        exp_ms_pt = co.get("expanded_ms_per_turn")

    rel_cost = _estimate_relative_step_cost(base_hdr, exp_hdr, native_ms_ratio=native_ratio)
    expanded_steps = max(1, int(round(float(base_compute_steps) / max(rel_cost, 1e-6))))

    equal_compute_schedule = {
        "relative_step_cost_expanded_over_base": round(rel_cost, 6),
        "base_steps": int(base_compute_steps),
        "expanded_plus1_steps": int(expanded_steps),
        "equal_total_compute_units": round(float(base_compute_steps), 2),
        "expanded_total_compute_units": round(float(expanded_steps) * rel_cost, 2),
    }

    comparison_metrics: Dict[str, Any] = {
        "held_out_plan_choice_accuracy": {"base": None, "expanded_plus1": None, "delta": None},
        "fresh_map_official_wins": {"base": None, "expanded_plus1": None, "delta": None},
        "native_ms_per_turn": {
            "base": base_ms_pt,
            "expanded_plus1": exp_ms_pt,
            "ratio": native_ratio,
        },
    }

    if not dry_run and not gate["spend_authorized"]:
        raise SpendGateBlockedError(
            "Spend gate blocked live depth A/B execution: " + "; ".join(gate["block_reasons"])
        )

    execution_status = "dry_run_planned" if dry_run else "authorized_ready"
    if not dry_run and gate["spend_authorized"] and ab_executor is not None:
        exec_metrics = ab_executor(train_records, holdout_records, equal_compute_schedule)
        if "held_out_plan_choice_accuracy" in exec_metrics:
            acc = exec_metrics["held_out_plan_choice_accuracy"]
            b_acc = acc.get("base")
            e_acc = acc.get("expanded_plus1")
            comparison_metrics["held_out_plan_choice_accuracy"] = {
                "base": b_acc,
                "expanded_plus1": e_acc,
                "delta": (round(e_acc - b_acc, 6) if (b_acc is not None and e_acc is not None) else None),
            }
        if "fresh_map_official_wins" in exec_metrics:
            wins = exec_metrics["fresh_map_official_wins"]
            b_w = wins.get("base")
            e_w = wins.get("expanded_plus1")
            comparison_metrics["fresh_map_official_wins"] = {
                "base": b_w,
                "expanded_plus1": e_w,
                "delta": ((e_w - b_w) if (b_w is not None and e_w is not None) else None),
            }
        if "native_ms_per_turn" in exec_metrics:
            nm = exec_metrics["native_ms_per_turn"]
            b_ms = nm.get("base", base_ms_pt)
            e_ms = nm.get("expanded_plus1", exp_ms_pt)
            ratio = (round(e_ms / b_ms, 6) if (b_ms and e_ms) else native_ratio)
            comparison_metrics["native_ms_per_turn"] = {
                "base": b_ms,
                "expanded_plus1": e_ms,
                "ratio": ratio,
            }
        execution_status = "completed"

    return {
        "execution_status": execution_status,
        "dry_run": bool(dry_run),
        "base_cvfc": str(base_cvfc),
        "expanded_cvfc": str(expanded_cvfc),
        "spend_gate": gate,
        "verified_flip_summary": flip_summary,
        "map_holdout_split": split_meta,
        "equal_compute_schedule": equal_compute_schedule,
        "metrics": comparison_metrics,
    }


# ============================================================================
# 5. CLI Entrypoint (`expand`, `verify-parity`, `compare-plan`)
# ============================================================================

def _write_optional_json(path: Optional[str], payload: Dict[str, Any]) -> None:
    if not path:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _cmd_expand(args: argparse.Namespace) -> int:
    report = expand_cvfc_add_one_block(
        args.base_cvfc,
        args.out_cvfc,
        target_stack=args.target_stack,
        insert_position=args.insert_position,
        init_seed=args.init_seed,
        expected_d_model=args.expected_d_model,
    )
    _write_optional_json(args.json_out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_verify_parity(args: argparse.Namespace) -> int:
    py_report = verify_python_action_prob_parity(
        args.base_cvfc,
        args.expanded_cvfc,
        state_paths=args.states or None,
        prob_tol=args.prob_tol,
        device=args.device,
        strict=True,
    )
    native_report = verify_native_game_parity(
        args.base_cvfc,
        args.expanded_cvfc,
        binary_path=args.binary or None,
        db_path=args.db or "",
        map_script=args.map,
        turns=args.turns,
        seed=args.seed,
        save_path=args.save or "",
        seat=args.seat,
        strict=True,
    )
    if args.require_native and native_report.get("status") == "skipped_no_binary":
        raise RuntimeError("--require-native specified but --binary was not provided")

    full = {
        "python_parity": py_report,
        "native_parity": native_report,
    }
    _write_optional_json(args.json_out, full)
    print(json.dumps(full, indent=2, sort_keys=True))
    return 0


def _cmd_compare_plan(args: argparse.Namespace) -> int:
    records = load_contrastive_dataset(args.dataset) if args.dataset else []
    native_report = None
    if args.native_parity_json:
        native_report = json.loads(Path(args.native_parity_json).read_text(encoding="utf-8"))
    report = plan_depth_ab_comparison(
        records,
        base_cvfc=args.base_cvfc or "",
        expanded_cvfc=args.expanded_cvfc or "",
        min_verified_maps=args.min_verified_maps,
        allow_spend=args.allow_spend,
        dry_run=args.dry_run,
        holdout_frac=args.holdout_frac,
        split_seed=args.split_seed,
        base_compute_steps=args.base_compute_steps,
        native_parity_report=native_report,
    )
    _write_optional_json(args.json_out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Identity-initialized +1 Transformer block depth-expansion prep (preserves checkpoint width)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # expand
    p_exp = sub.add_parser("expand", help="Add +1 identity-initialized Transformer block to a .cvfc v1 checkpoint.")
    p_exp.add_argument("--base-cvfc", required=True, help="Input base .cvfc v1 checkpoint path")
    p_exp.add_argument("--out-cvfc", required=True, help="Output expanded .cvfc v1 checkpoint path")
    p_exp.add_argument(
        "--target-stack",
        choices=VALID_TARGET_STACKS,
        default=DEFAULT_TARGET_STACK,
        help="Dynamic Transformer stack to expand (default: world; C++ supports world<=8 and action<=4)",
    )
    p_exp.add_argument(
        "--insert-position",
        default="end",
        help="Where to insert the new block: 'end' (default), 'start', or 0-based index",
    )
    p_exp.add_argument("--init-seed", type=int, default=0, help="Deterministic seed for non-output projections")
    p_exp.add_argument(
        "--expected-d-model",
        type=int,
        default=None,
        help="Optional width check (default: inherit checkpoint width)",
    )
    p_exp.add_argument("--json-out", default="", help="Optional path to write JSON report")
    p_exp.set_defaults(func=_cmd_expand)

    # verify-parity
    p_ver = sub.add_parser(
        "verify-parity",
        help="Verify Python 15-subsystem action-prob parity (<1e-5) and optional native civ5-headless parity.",
    )
    p_ver.add_argument("--base-cvfc", required=True, help="Base .cvfc v1 checkpoint path")
    p_ver.add_argument("--expanded-cvfc", required=True, help="Expanded +1 block .cvfc v1 checkpoint path")
    p_ver.add_argument("--states", nargs="*", default=[], help="Optional real .npz/.fct1 state files")
    p_ver.add_argument("--prob-tol", type=float, default=DEFAULT_PARITY_TOL, help="Max |P_exp - P_orig| tolerance")
    p_ver.add_argument("--device", default="cpu", help="Torch device (default: cpu)")
    p_ver.add_argument("--binary", default="", help="Optional civ5-headless binary for native parity & ms/turn")
    p_ver.add_argument("--db", default="", help="Optional equal.db path for civ5-headless")
    p_ver.add_argument("--map", default="Pangaea.lua", help="Map script for native parity")
    p_ver.add_argument("--turns", type=int, default=120, help="Turn cap for native parity")
    p_ver.add_argument("--seed", type=int, default=1001, help="Seed for native parity")
    p_ver.add_argument("--save", default="", help="Optional save path (--load-save) for native parity")
    p_ver.add_argument("--seat", type=int, default=0, help="Seat index (default: 0)")
    p_ver.add_argument("--require-native", action="store_true", help="Fail if --binary is omitted")
    p_ver.add_argument("--json-out", default="", help="Optional path to write JSON report")
    p_ver.set_defaults(func=_cmd_verify_parity)

    # compare-plan
    p_cmp = sub.add_parser(
        "compare-plan",
        help="Plan map-held-out equal-compute A/B comparison with Priority-3 Spend Gate Guard.",
    )
    p_cmp.add_argument("--dataset", default="", help="Path to verified contrastive dataset (.json/.jsonl)")
    p_cmp.add_argument("--base-cvfc", default="", help="Base .cvfc v1 checkpoint path")
    p_cmp.add_argument("--expanded-cvfc", default="", help="Expanded +1 block .cvfc v1 checkpoint path")
    p_cmp.add_argument(
        "--min-verified-maps",
        type=int,
        default=DEFAULT_MIN_VERIFIED_MAPS,
        help="Minimum distinct verified outcome-flip maps required to unlock spend (default: 5)",
    )
    p_cmp.add_argument("--holdout-frac", type=float, default=0.25, help="Fraction of map groups held out")
    p_cmp.add_argument("--split-seed", type=int, default=42, help="Seed for map-group holdout split")
    p_cmp.add_argument("--base-compute-steps", type=int, default=1000, help="Base arm step budget")
    p_cmp.add_argument("--native-parity-json", default="", help="Optional JSON from verify-parity for ms/turn ratio")
    p_cmp.add_argument(
        "--allow-spend",
        action="store_true",
        help="Explicitly authorize live compute spend (still requires >= min-verified-maps)",
    )
    p_cmp.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plan, map split, and spend-gate decision without launching live compute",
    )
    p_cmp.add_argument("--json-out", default="", help="Optional path to write JSON report")
    p_cmp.set_defaults(func=_cmd_compare_plan)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
