#!/usr/bin/env python3
"""Weight Interpretability & Lobotomy Health Inspector for Civ 5 Neural AI v2 & v3-SimBa.

Standalone CLI that inspects ANY `.pt` checkpoint or `.cvnn` binary across all 7 Civ 5 neural models:
  - `policy_major_v3`  (CivNeuralPolicyNetV3 / CVN3: 3 SimBa blocks, 16D civ_emb, 32D plan_gru, FiLM, state-cond cand_attn, 7 heads)
  - `policy_major`     (CivNeuralPolicyNetV2: 7 hooks, civ_emb, plan_gru, FiLM, cand_attn, QDAC value_head)
  - `policy_tactical`  (TacticalMicroNet / TMNN: 3 hooks, s_fc1/2, value_head)
  - `policy_diplo`     (DiploCollabNet / DPNN: 3 hooks, state_proj1/2 with 24D s + 10D z, d_p=32, value_head)
  - `policy_civics`    (CivicsFaithNet / CFNN: 2 hooks, state_proj1/2 with 24D s + 10D z, d_p=32, value_head)
  - `policy_econ`      (EconPolicyNet / ECNN: 3 hooks, state_proj1/2 with 24D s + 10D z, d_p=24, HL-Gauss value_head)
  - `policy_citystate` (MinorPolicyNet role=CS / CSNN: 2 hooks, state_proj1/2, value_head)
  - `policy_barbarian` (MinorPolicyNet role=Barb / BRNN: 1 hook, state_proj1/2, value_head)

Detects & flags lobotomy / training health red flags:
  - FROZEN MODULE   : RelChg < 0.005 between --base and --target (e.g. plan_gru)
  - NORM EXPLOSION  : Norm > 2.0x base OR MaxAbs > 3.0 (e.g. film_proj, value_head)
  - DEAD NEURONS    : Zero% > 10% (|w| < 1e-6 on weight matrices / multi-unit params, or >10% dead rows)
  - NaN / Inf       : Any non-finite value in any parameter
  - SATURATED GATES : |bias| > 3.5 on any bias tensor
  - BETA DRIFT      : beta < 0.1 or beta > 3.0 on any hook

Also extracts interpretable weight structure:
  - Civ embedding (`civ_emb`) norms, effective rank, and cosine nearest neighbors
  - 10D personality (`film_proj` / diplo `z`) L2 sensitivities (gamma, beta, combined)
  - Per-hook `beta` and `cand_proj` / `pair_proj` / `out_proj` norms
  - `plan_gru` gate bias open-rate & `cand_attn.gamma_attn` ReZero magnitude

Examples:
  # Single checkpoint
  python weight_forensics.py weights/v2_live/async_run01/final.pt --out-md report.md

  # Pairwise base vs target comparison
  python weight_forensics.py --base iter5.pt --target async_v15.pt --out-md diff.md --out-json diff.json

  # Multi-checkpoint suite + pairwise comparisons
  python weight_forensics.py \
    --suite iter5=iter5.pt async_v15=final.pt coev_major=policy_major.pt cs=policy_citystate.pt barb=policy_barbarian.pt \
    --compare iter5:async_v15 iter5:coev_major async_v15:coev_major \
    --out-md weight_forensics.md --out-json weight_forensics.json
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Canonical Civ 5 Neural AI Constants (standalone, zero repo import required)
# ---------------------------------------------------------------------------
CIV_ID_TO_NAME: Dict[int, str] = {
    0: "America", 1: "Arabia", 2: "Aztec", 3: "China", 4: "Egypt",
    5: "England", 6: "France", 7: "Germany", 8: "Greece", 9: "India",
    10: "Iroquois", 11: "Japan", 12: "Ottoman", 13: "Persia", 14: "Rome",
    15: "Russia", 16: "Siam", 17: "Songhai", 18: "Minor", 19: "Barbarian",
    20: "Mongolia", 21: "Inca", 22: "Spain", 23: "Polynesia", 24: "Denmark",
    25: "Korea", 26: "Babylon", 27: "Austria", 28: "Byzantium", 29: "Carthage",
    30: "Celts", 31: "Ethiopia", 32: "Huns", 33: "Maya", 34: "Netherlands",
    35: "Sweden", 36: "Assyria", 37: "Brazil", 38: "Indonesia", 39: "Morocco",
    40: "Poland", 41: "Portugal", 42: "Shoshone", 43: "Venice", 44: "Zulu",
}

Z_DIMS_V2: Tuple[str, ...] = (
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

HOOK_NAMES_BY_TYPE: Dict[str, Tuple[str, ...]] = {
    "policy_major_v3": (
        "H0_CITY_PROD",
        "H1_TECH",
        "H2_POLICY",
        "H3_MILITARY_NAVAL_OP",
        "H4_WAR_DEC_PEACE",
        "H5_SETTLE",
        "H6_TACTICAL_TEMPO",
    ),
    "policy_major": (
        "H0_CITY_PROD",
        "H1_TECH",
        "H2_POLICY",
        "H3_MILITARY_NAVAL_OP",
        "H4_WAR_DEC_PEACE",
        "H5_SETTLE",
        "H6_TACTICAL_TEMPO",
    ),
    "policy_citystate": (
        "MH0_CS_PROD",
        "MH1_CS_TACTICAL",
    ),
    "policy_barbarian": (
        "MH2_BARB_TACTICAL",
    ),
    "policy_tactical": (
        "TH0_LAND_ASSIGN",
        "TH1_NAVAL_AMPHIB_ASSIGN",
        "TH2_AIR_CARRIER_ASSIGN",
    ),
    "policy_diplo": (
        "DH0_ALLY_PACT",
        "DH1_COOP_WAR",
        "DH2_DEAL_EVAL",
    ),
    "policy_civics": (
        "CFH0_PANTHEON_BELIEF",
        "CFH1_WORLD_CONGRESS",
    ),
    "policy_econ": (
        "EH0_TRADE_ROUTE",
        "EH1_GOLD_FAITH_ALLOC",
        "EH2_GREAT_PERSON",
    ),
}

# Health / lobotomy thresholds
THRESH_FROZEN_REL_CHG = 0.005
THRESH_NORM_EXPLOSION_RATIO = 2.0
THRESH_NORM_EXPLOSION_TINY_BASE = 0.05
THRESH_NORM_EXPLOSION_TINY_TGT = 0.25
THRESH_MAX_ABS = 3.0
THRESH_DEAD_ZERO_PCT = 10.0
THRESH_ZERO_EPS = 1e-6
THRESH_SATURATED_BIAS = 3.5
THRESH_BETA_MIN = 0.1
THRESH_BETA_MAX = 3.0


# Binary contract constants across all 7 brains
CVNN_V3_MAGIC = 0x334E5643
CVNN_V3_VERSION = 3
CVNN_V3_HEADER_STRUCT = struct.Struct("<16I")
CVNN_V3_D_S_EMPIRE = 36

CFNN_MAGIC = 0x4E4E4643  # "CFNN" — policy_civics (<9I)
ECNN_MAGIC = 0x4E4E4345  # "ECNN" — policy_econ (<9I)
DPNN_MAGIC = 0x4E4E5044  # "DPNN" — policy_diplo (<9I)
TMNN_MAGIC = 0x4E4E4D54  # "TMNN" — policy_tactical (<8I)
CSNN_MAGIC = 0x4E4E5343  # "CSNN" — policy_citystate (<8I)
BRNN_MAGIC = 0x4E4E5242  # "BRNN" — policy_barbarian (<8I)

MINOR_Z_HEADER_STRUCT = struct.Struct("<9I")   # 36 bytes: magic, ver, nh, ds, dz, dc, dh, dp, res
MINOR_NOZ_HEADER_STRUCT = struct.Struct("<8I") # 32 bytes: magic, ver, nh, ds, dc, dh, dp, res

# magic -> (format_tag, model_type, has_z_header, enc_prefix)
MINOR_CVNN_SPECS: Dict[int, Tuple[str, str, bool, str]] = {
    CFNN_MAGIC: ("CFNN", "policy_civics", True, "state_proj"),
    ECNN_MAGIC: ("ECNN", "policy_econ", True, "state_proj"),
    DPNN_MAGIC: ("DPNN", "policy_diplo", True, "state_proj"),
    TMNN_MAGIC: ("TMNN", "policy_tactical", False, "s_fc"),
    CSNN_MAGIC: ("CSNN", "policy_citystate", False, "state_proj"),
    BRNN_MAGIC: ("BRNN", "policy_barbarian", False, "state_proj"),
}


# ---------------------------------------------------------------------------
# Checkpoint Loading & Model Type Detection
# ---------------------------------------------------------------------------
def _load_cvnn_v3_binary(path: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Parse a CVN3 (v3-SimBa) .cvnn binary into a canonical PyTorch state_dict."""
    data = path.read_bytes()
    if len(data) < CVNN_V3_HEADER_STRUCT.size:
        raise ValueError(f"File too small for CVN3 header: {len(data)} bytes ({path})")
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
    ) = CVNN_V3_HEADER_STRUCT.unpack_from(data, 0)

    if magic != CVNN_V3_MAGIC or version != CVNN_V3_VERSION:
        raise ValueError(
            f"Unsupported .cvnn binary in {path}: magic=0x{magic:08X} version={version} "
            f"(expected CVN3 0x{CVNN_V3_MAGIC:08X} v{CVNN_V3_VERSION})"
        )

    d_in_m = CVNN_V3_D_S_EMPIRE + d_z + d_civ + d_m
    d_in_s = d_s + d_m + d_z + d_civ
    exp_floats = (
        num_hooks
        + num_civs * d_civ
        + 2 * (d_m * d_in_m + d_m)
        + (d_h * d_in_s + d_h)
        + num_blocks * (d_h + (d_ff * d_h + d_ff) + (d_h * d_ff + d_h))
        + d_h + (2 * d_h * d_z) + (2 * d_h)
        + d_h + 5 * (attn_dim * d_h) + (d_h * attn_dim) + 1
        + num_hooks * ((d_h * d_c + d_h) + d_h + (d_p * 3 * d_h + d_p) + (d_p + 1))
    )
    body = data[CVNN_V3_HEADER_STRUCT.size :]
    if len(body) != exp_floats * 4:
        raise ValueError(
            f"CVN3 payload size mismatch in {path}: got {len(body)} bytes, expected {exp_floats * 4}"
        )

    flat = np.frombuffer(body, dtype="<f4")
    offset = 0

    def pop(shape: Tuple[int, ...]) -> torch.Tensor:
        nonlocal offset
        n = int(np.prod(shape))
        arr = flat[offset : offset + n].reshape(shape).copy()
        offset += n
        return torch.from_numpy(arr)

    sd: Dict[str, torch.Tensor] = {}
    sd["beta"] = pop((num_hooks,))
    sd["civ_emb.weight"] = pop((num_civs, d_civ))
    sd["plan_gru.gate_proj.weight"] = pop((d_m, d_in_m))
    sd["plan_gru.gate_proj.bias"] = pop((d_m,))
    sd["plan_gru.cand_proj.weight"] = pop((d_m, d_in_m))
    sd["plan_gru.cand_proj.bias"] = pop((d_m,))

    sd["state_in.weight"] = pop((d_h, d_in_s))
    sd["state_in.bias"] = pop((d_h,))
    for b in range(num_blocks):
        sd[f"state_blocks.{b}.rms.weight"] = pop((d_h,))
        sd[f"state_blocks.{b}.fc1.weight"] = pop((d_ff, d_h))
        sd[f"state_blocks.{b}.fc1.bias"] = pop((d_ff,))
        sd[f"state_blocks.{b}.fc2.weight"] = pop((d_h, d_ff))
        sd[f"state_blocks.{b}.fc2.bias"] = pop((d_h,))
    sd["final_rms.weight"] = pop((d_h,))
    sd["film_proj.weight"] = pop((2 * d_h, d_z))
    sd["film_proj.bias"] = pop((2 * d_h,))

    sd["cand_attn.attn_rms"] = pop((d_h,))
    sd["cand_attn.q_proj.weight"] = pop((attn_dim, d_h))
    sd["cand_attn.k_proj.weight"] = pop((attn_dim, d_h))
    sd["cand_attn.v_proj.weight"] = pop((attn_dim, d_h))
    sd["cand_attn.state_q_proj.weight"] = pop((attn_dim, d_h))
    sd["cand_attn.state_k_proj.weight"] = pop((attn_dim, d_h))
    sd["cand_attn.o_proj.weight"] = pop((d_h, attn_dim))
    sd["cand_attn.gamma_attn"] = pop((1,))

    for h in range(num_hooks):
        sd[f"hooks.{h}.cand_proj.weight"] = pop((d_h, d_c))
        sd[f"hooks.{h}.cand_proj.bias"] = pop((d_h,))
        sd[f"hooks.{h}.cand_rms.weight"] = pop((d_h,))
        sd[f"hooks.{h}.pair_proj.weight"] = pop((d_p, 3 * d_h))
        sd[f"hooks.{h}.pair_proj.bias"] = pop((d_p,))
        sd[f"hooks.{h}.out_proj.weight"] = pop((1, d_p))
        sd[f"hooks.{h}.out_proj.bias"] = pop((1,))

    assert offset == exp_floats
    meta: Dict[str, Any] = {
        "path": str(path),
        "file_size_bytes": len(data),
        "format": "CVN3",
        "version": version,
        "arch": {
            "num_hooks": num_hooks,
            "num_civs": num_civs,
            "d_civ": d_civ,
            "d_z": d_z,
            "d_m": d_m,
            "d_s": d_s,
            "d_c": d_c,
            "d_h": d_h,
            "d_ff": d_ff,
            "num_blocks": num_blocks,
            "d_p": d_p,
            "attn_heads": attn_heads,
            "attn_dim": attn_dim,
        },
    }
    return sd, meta


def _load_minor_cvnn_binary(path: Path, magic: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Parse any specialist/minor .cvnn binary (CFNN, ECNN, DPNN, TMNN, CSNN, BRNN)."""
    fmt_tag, model_type, has_z, enc_prefix = MINOR_CVNN_SPECS[magic]
    data = path.read_bytes()
    hdr_struct = MINOR_Z_HEADER_STRUCT if has_z else MINOR_NOZ_HEADER_STRUCT
    if len(data) < hdr_struct.size:
        raise ValueError(f"File too small for {fmt_tag} header: {len(data)} bytes ({path})")

    if has_z:
        _, version, num_hooks, d_s, d_z, d_c, d_h, d_p, _reserved = hdr_struct.unpack_from(data, 0)
        d_ctx = d_s + d_z
    else:
        _, version, num_hooks, d_s, d_c, d_h, d_p, _reserved = hdr_struct.unpack_from(data, 0)
        d_z = 0
        d_ctx = d_s

    exp_floats = (
        num_hooks
        + (d_h * d_ctx + d_h)
        + (d_h * d_h + d_h)
        + num_hooks * ((d_h * d_c + d_h) + (d_p * 3 * d_h + d_p) + d_p + 1)
    )
    body = data[hdr_struct.size :]
    if len(body) != exp_floats * 4:
        raise ValueError(
            f"{fmt_tag} payload size mismatch in {path}: got {len(body)} bytes, expected {exp_floats * 4}"
        )

    flat = np.frombuffer(body, dtype="<f4")
    offset = 0

    def pop(shape: Tuple[int, ...]) -> torch.Tensor:
        nonlocal offset
        n = int(np.prod(shape))
        arr = flat[offset : offset + n].reshape(shape).copy()
        offset += n
        return torch.from_numpy(arr)

    sd: Dict[str, torch.Tensor] = {}
    sd["beta"] = pop((num_hooks,))
    sd[f"{enc_prefix}1.weight"] = pop((d_h, d_ctx))
    sd[f"{enc_prefix}1.bias"] = pop((d_h,))
    sd[f"{enc_prefix}2.weight"] = pop((d_h, d_h))
    sd[f"{enc_prefix}2.bias"] = pop((d_h,))
    for h in range(num_hooks):
        sd[f"hooks.{h}.cand_proj.weight"] = pop((d_h, d_c))
        sd[f"hooks.{h}.cand_proj.bias"] = pop((d_h,))
        sd[f"hooks.{h}.pair_proj.weight"] = pop((d_p, 3 * d_h))
        sd[f"hooks.{h}.pair_proj.bias"] = pop((d_p,))
        sd[f"hooks.{h}.out_proj.weight"] = pop((1, d_p))
        sd[f"hooks.{h}.out_proj.bias"] = pop((1,))

    assert offset == exp_floats
    meta: Dict[str, Any] = {
        "path": str(path),
        "file_size_bytes": len(data),
        "format": fmt_tag,
        "model_type_hint": model_type,
        "version": version,
        "arch": {
            "num_hooks": num_hooks,
            "d_s": d_s,
            "d_z": d_z,
            "d_c": d_c,
            "d_h": d_h,
            "d_p": d_p,
        },
    }
    return sd, meta


def load_checkpoint(path: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load any .pt checkpoint or .cvnn binary (CVN3/CFNN/ECNN/DPNN/TMNN/CSNN/BRNN)."""
    with open(path, "rb") as f:
        magic_bytes = f.read(4)
    if len(magic_bytes) == 4:
        magic = struct.unpack("<I", magic_bytes)[0]
        if magic == CVNN_V3_MAGIC:
            return _load_cvnn_v3_binary(path)
        if magic in MINOR_CVNN_SPECS:
            return _load_minor_cvnn_binary(path, magic)

    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    meta: Dict[str, Any] = {
        "path": str(path),
        "file_size_bytes": path.stat().st_size,
    }
    if isinstance(raw, dict):
        for k in ("version", "policy_version", "epoch", "step", "role"):
            if k in raw and raw[k] is not None:
                meta[k] = raw[k]
        sd_candidate = (
            raw.get("model_state_dict")
            or raw.get("state_dict")
            or raw.get("model")
            or raw
        )
        if not isinstance(sd_candidate, dict):
            raise ValueError(f"Unsupported checkpoint structure in {path}")
        sd = {k: v.detach().cpu().float() for k, v in sd_candidate.items() if isinstance(v, torch.Tensor)}
    else:
        raise ValueError(f"Checkpoint {path} is not a dict/state_dict (got {type(raw).__name__})")

    if not sd:
        raise ValueError(f"No tensors found in checkpoint {path}")
    return sd, meta


def detect_model_type(
    sd: Dict[str, torch.Tensor],
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Auto-detect which Civ 5 neural architecture a state_dict belongs to (all 7 brains)."""
    if meta:
        hint = meta.get("model_type_hint")
        if isinstance(hint, str) and hint in HOOK_NAMES_BY_TYPE:
            return hint
        fmt = str(meta.get("format") or "").upper()
        fmt_map = {
            "CVN3": "policy_major_v3",
            "CFNN": "policy_civics",
            "ECNN": "policy_econ",
            "DPNN": "policy_diplo",
            "TMNN": "policy_tactical",
            "CSNN": "policy_citystate",
            "BRNN": "policy_barbarian",
        }
        if fmt in fmt_map:
            return fmt_map[fmt]

    keys = set(sd.keys())
    beta = sd.get("beta")
    n_hooks = int(beta.numel()) if beta is not None else 0

    if "state_blocks.0.fc1.weight" in keys or "state_in.weight" in keys:
        return "policy_major_v3"
    if "civ_emb.weight" in keys or "plan_gru.gate_proj.weight" in keys or n_hooks == 7:
        return "policy_major"
    if "s_fc1.weight" in keys:
        return "policy_tactical"
    if "state_proj1.weight" in keys and "film_proj1.weight" not in keys:
        in_dim = int(sd["state_proj1.weight"].shape[1])
        pair_p = int(sd["hooks.0.pair_proj.weight"].shape[0]) if "hooks.0.pair_proj.weight" in sd else 0
        if n_hooks == 3 and in_dim == 34:
            if "value_head.v_logits.weight" in keys or pair_p == 24:
                return "policy_econ"
            return "policy_diplo"
        if n_hooks == 2 and in_dim == 34:
            return "policy_civics"
        if n_hooks == 2:
            return "policy_citystate"
        if n_hooks == 1:
            return "policy_barbarian"
    return "unknown"


def get_module_group(param_name: str) -> str:
    """Map a parameter name to its logical module group for module-level health checks."""
    if param_name == "beta":
        return "beta"
    if param_name.startswith("civ_emb."):
        return "civ_emb"
    if param_name.startswith("plan_gru."):
        return "plan_gru"
    if param_name.startswith("film_proj"):
        return "film_proj"
    if param_name.startswith("state_blocks."):
        parts = param_name.split(".")
        if len(parts) >= 2:
            return f"state_blocks.{parts[1]}"
        return "state_blocks"
    if param_name.startswith("state_in.") or param_name.startswith("final_rms."):
        return "state_encoder"
    if param_name.startswith("state_proj") or param_name.startswith("s_fc"):
        return "state_encoder"
    if param_name.startswith("cand_attn."):
        return "cand_attn"
    if param_name.startswith("hooks."):
        parts = param_name.split(".")
        if len(parts) >= 2:
            return f"hooks.{parts[1]}"
        return "hooks"
    if param_name.startswith("value_head."):
        return "value_head"
    if param_name.startswith("aux_head."):
        return "aux_head"
    return param_name.split(".")[0]


def get_hook_name(model_type: str, hook_idx: int) -> str:
    names = HOOK_NAMES_BY_TYPE.get(model_type, ())
    if 0 <= hook_idx < len(names):
        return names[hook_idx]
    return f"H{hook_idx}"


# ---------------------------------------------------------------------------
# Tensor & Module Diagnostics
# ---------------------------------------------------------------------------
def tensor_stats(t: torch.Tensor) -> Dict[str, Any]:
    arr = t.numpy().astype(np.float64, copy=False)
    flat = arr.ravel()
    numel = int(flat.size)
    nan_count = int(np.isnan(flat).sum())
    inf_count = int(np.isinf(flat).sum())
    finite = flat[np.isfinite(flat)]

    if finite.size > 0:
        l2_norm = float(np.linalg.norm(finite))
        rms = float(np.sqrt(np.mean(finite * finite)))
        mean = float(np.mean(finite))
        std = float(np.std(finite))
        max_abs = float(np.max(np.abs(finite)))
        min_val = float(np.min(finite))
        max_val = float(np.max(finite))
        zero_pct = float(100.0 * np.mean(np.abs(finite) < THRESH_ZERO_EPS))
    else:
        l2_norm = rms = mean = std = max_abs = min_val = max_val = float("nan")
        zero_pct = 100.0

    dead_row_pct: Optional[float] = None
    dead_in_cols: Optional[List[int]] = None
    dead_in_col_pct: Optional[float] = None
    if arr.ndim == 2:
        if arr.shape[0] > 1:
            row_norms = np.linalg.norm(arr, axis=1)
            dead_row_pct = float(100.0 * np.mean(row_norms < THRESH_ZERO_EPS))
        if arr.shape[1] > 0:
            col_norms = np.linalg.norm(arr, axis=0)
            dead_in_cols = [int(i) for i in range(arr.shape[1]) if col_norms[i] < THRESH_ZERO_EPS]
            dead_in_col_pct = float(100.0 * len(dead_in_cols) / arr.shape[1])

    return {
        "shape": list(t.shape),
        "numel": numel,
        "l2_norm": l2_norm,
        "rms": rms,
        "mean": mean,
        "std": std,
        "min": min_val,
        "max": max_val,
        "max_abs": max_abs,
        "zero_pct": zero_pct,
        "dead_row_pct": dead_row_pct,
        "dead_in_cols": dead_in_cols,
        "dead_in_col_pct": dead_in_col_pct,
        "nan_count": nan_count,
        "inf_count": inf_count,
    }


def _is_constant_support_buffer(name: str) -> bool:
    """True for constant HL-Gauss support/edge buffers that should not trigger weight alerts."""
    return name.endswith("_supports") or name.endswith(".supports") or name.endswith(".edges")


def _is_expected_zero_init_param(name: str, stats: Dict[str, Any]) -> bool:
    """Avoid false DEAD NEURONS flags on 1-element biases, ReZero gamma_attn, or HL-Gauss support buffers."""
    if name.endswith("gamma_attn") or _is_constant_support_buffer(name):
        return True
    if name.endswith(".bias") and stats["numel"] <= 4:
        return True
    return False


def _format_dead_in_cols(dead_cols: Optional[Sequence[int]]) -> str:
    if not dead_cols:
        return ""
    if len(dead_cols) <= 16:
        return f", dead_in_cols={list(dead_cols)}"
    head = ", ".join(str(c) for c in dead_cols[:16])
    return f", dead_in_cols=[{head}, ... ({len(dead_cols)} total)]"


def analyze_single_checkpoint(
    path: Path,
    label: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full single-checkpoint health & interpretability forensics."""
    sd, meta = load_checkpoint(path)
    model_type = detect_model_type(sd, meta)
    lbl = label or path.stem

    total_params = sum(int(t.numel()) for t in sd.values())
    actor_params = sum(
        int(t.numel())
        for k, t in sd.items()
        if not k.startswith("value_head.") and not k.startswith("aux_head.")
    )
    critic_params = sum(int(t.numel()) for k, t in sd.items() if k.startswith("value_head."))
    aux_params = sum(int(t.numel()) for k, t in sd.items() if k.startswith("aux_head."))

    tensors: Dict[str, Dict[str, Any]] = {}
    module_norms: Dict[str, float] = {}
    module_sq_acc: Dict[str, float] = {}
    module_param_counts: Dict[str, int] = {}
    flags: List[Dict[str, Any]] = []

    for name, t in sd.items():
        st = tensor_stats(t)
        tensors[name] = st
        grp = get_module_group(name)
        module_param_counts[grp] = module_param_counts.get(grp, 0) + st["numel"]
        if math.isfinite(st["l2_norm"]):
            module_sq_acc[grp] = module_sq_acc.get(grp, 0.0) + st["l2_norm"] ** 2

        # 1. NaN / Inf
        if st["nan_count"] > 0 or st["inf_count"] > 0:
            flags.append({
                "severity": "CRITICAL",
                "code": "NAN_INF",
                "target": name,
                "module": grp,
                "detail": f"nan={st['nan_count']}, inf={st['inf_count']}",
            })

        # 2. NORM EXPLOSION (single-checkpoint MaxAbs > 3.0; |gamma_attn| > 2.0; skip constant HL-Gauss support buffers)
        if name.endswith("gamma_attn"):
            if math.isfinite(st["max_abs"]) and st["max_abs"] > 2.0:
                flags.append({
                    "severity": "WARN",
                    "code": "NORM_EXPLOSION",
                    "target": name,
                    "module": grp,
                    "detail": f"|gamma_attn|={st['max_abs']:.3f} > 2.0",
                })
        elif not _is_constant_support_buffer(name) and math.isfinite(st["max_abs"]) and st["max_abs"] > THRESH_MAX_ABS:
            flags.append({
                "severity": "WARN",
                "code": "NORM_EXPLOSION",
                "target": name,
                "module": grp,
                "detail": f"MaxAbs={st['max_abs']:.3f} > {THRESH_MAX_ABS} (L2={st['l2_norm']:.3f})",
            })

        # 3. SATURATED GATES (|bias| > 3.5)
        if name.endswith(".bias") and math.isfinite(st["max_abs"]) and st["max_abs"] > THRESH_SATURATED_BIAS:
            flags.append({
                "severity": "WARN",
                "code": "SATURATED_GATES",
                "target": name,
                "module": grp,
                "detail": f"|bias|_max={st['max_abs']:.3f} > {THRESH_SATURATED_BIAS} (min={st['min']:.3f}, max={st['max']:.3f})",
            })

        # 4. DEAD NEURONS (Zero% > 10%, dead rows > 10%, or dead input cols > 10% on 2D weights)
        if not _is_expected_zero_init_param(name, st):
            is_weight = name.endswith(".weight") or t.ndim >= 2
            dead_cols = st.get("dead_in_cols") or []
            col_suffix = _format_dead_in_cols(dead_cols)
            if is_weight and st["zero_pct"] > THRESH_DEAD_ZERO_PCT:
                flag_entry: Dict[str, Any] = {
                    "severity": "WARN",
                    "code": "DEAD_NEURONS",
                    "target": name,
                    "module": grp,
                    "detail": f"Zero%={st['zero_pct']:.1f}% > {THRESH_DEAD_ZERO_PCT}%{col_suffix}",
                }
                if dead_cols:
                    flag_entry["dead_in_cols"] = dead_cols
                flags.append(flag_entry)
            elif is_weight and st["dead_row_pct"] is not None and st["dead_row_pct"] > THRESH_DEAD_ZERO_PCT:
                flag_entry = {
                    "severity": "WARN",
                    "code": "DEAD_NEURONS",
                    "target": name,
                    "module": grp,
                    "detail": f"DeadRows={st['dead_row_pct']:.1f}% > {THRESH_DEAD_ZERO_PCT}%{col_suffix}",
                }
                if dead_cols:
                    flag_entry["dead_in_cols"] = dead_cols
                flags.append(flag_entry)
            elif is_weight and st["dead_in_col_pct"] is not None and st["dead_in_col_pct"] > THRESH_DEAD_ZERO_PCT:
                flags.append({
                    "severity": "WARN",
                    "code": "DEAD_NEURONS",
                    "target": name,
                    "module": grp,
                    "detail": f"DeadInCols={st['dead_in_col_pct']:.1f}% > {THRESH_DEAD_ZERO_PCT}%{col_suffix}",
                    "dead_in_cols": dead_cols,
                })

    for grp, sq in module_sq_acc.items():
        module_norms[grp] = math.sqrt(sq)

    # 5. BETA DRIFT (beta < 0.1 or beta > 3.0; tactical uses beta_min=0.0, warn active hooks beta[0..1] < 0.05)
    per_hook: List[Dict[str, Any]] = []
    beta_t = sd.get("beta")
    if beta_t is not None:
        beta_vals = beta_t.numpy().tolist()
        for h_idx, b_val in enumerate(beta_vals):
            h_name = get_hook_name(model_type, h_idx)
            if model_type == "policy_tactical":
                h_beta_min = 0.05 if h_idx in (0, 1) else 0.0
            else:
                h_beta_min = THRESH_BETA_MIN
            if not math.isfinite(b_val) or b_val < h_beta_min or b_val > THRESH_BETA_MAX:
                flags.append({
                    "severity": "WARN",
                    "code": "BETA_DRIFT",
                    "target": f"beta[{h_idx}] ({h_name})",
                    "module": f"hooks.{h_idx}",
                    "detail": f"beta={b_val:.4f} outside [{h_beta_min}, {THRESH_BETA_MAX}]",
                })
            entry: Dict[str, Any] = {
                "hook_idx": h_idx,
                "hook_name": h_name,
                "beta": float(b_val),
            }
            for sub in ("cand_proj.weight", "cand_rms.weight", "pair_proj.weight", "out_proj.weight", "out_proj.bias"):
                k = f"hooks.{h_idx}.{sub}"
                if k in tensors:
                    key_short = sub.replace(".", "_")
                    entry[f"{key_short}_l2"] = tensors[k]["l2_norm"]
                    if sub == "out_proj.bias":
                        entry["out_proj_bias_val"] = tensors[k]["mean"]
            per_hook.append(entry)

    # Interpretable weight structures
    civ_analysis = analyze_civ_embeddings(sd)
    film_analysis = analyze_personality_sensitivity(sd, model_type)
    gru_attn_analysis = analyze_gru_and_attention(sd)

    return {
        "label": lbl,
        "meta": meta,
        "model_type": model_type,
        "param_counts": {
            "total": total_params,
            "actor": actor_params,
            "critic": critic_params,
            "aux": aux_params,
            "num_tensors": len(sd),
        },
        "module_norms": module_norms,
        "module_param_counts": module_param_counts,
        "per_hook": per_hook,
        "civ_embeddings": civ_analysis,
        "personality_sensitivity": film_analysis,
        "gru_and_attention": gru_attn_analysis,
        "flags": flags,
        "tensors": tensors,
    }


def analyze_civ_embeddings(sd: Dict[str, torch.Tensor]) -> Optional[Dict[str, Any]]:
    """Inspect civ_emb.weight: norms, effective rank, nearest & furthest civ pairs."""
    w = sd.get("civ_emb.weight")
    if w is None or w.ndim != 2:
        return None

    mat = w.numpy().astype(np.float64)
    n_civs, d_civ = mat.shape
    norms = np.linalg.norm(mat, axis=1)

    # Focus on real playable major civs (0..44 excluding Minor=18, Barbarian=19)
    major_ids = [i for i in range(min(n_civs, 45)) if i not in (18, 19)]
    all_named_ids = [i for i in range(min(n_civs, 45))]

    ranked_major = sorted(major_ids, key=lambda i: norms[i], reverse=True)
    top_distinct = [
        {"civ_id": i, "civ": CIV_ID_TO_NAME.get(i, f"Civ_{i}"), "l2_norm": float(norms[i])}
        for i in ranked_major[:10]
    ]
    bottom_distinct = [
        {"civ_id": i, "civ": CIV_ID_TO_NAME.get(i, f"Civ_{i}"), "l2_norm": float(norms[i])}
        for i in ranked_major[-5:][::-1]
    ]

    # Effective rank via SVD entropy on major civ rows
    sub = mat[major_ids]
    svals = np.linalg.svd(sub - sub.mean(axis=0, keepdims=True), compute_uv=False)
    p = svals / (svals.sum() + 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))

    # Cosine similarity matrix among major civs
    safe_norms = np.maximum(norms[major_ids], 1e-12)
    unit = mat[major_ids] / safe_norms[:, None]
    cos_mat = unit @ unit.T

    pairs: List[Tuple[float, int, int]] = []
    for a_pos in range(len(major_ids)):
        for b_pos in range(a_pos + 1, len(major_ids)):
            pairs.append((float(cos_mat[a_pos, b_pos]), major_ids[a_pos], major_ids[b_pos]))
    pairs.sort(key=lambda x: x[0], reverse=True)

    nearest_pairs = [
        {
            "civ_a": CIV_ID_TO_NAME.get(a, f"Civ_{a}"),
            "civ_b": CIV_ID_TO_NAME.get(b, f"Civ_{b}"),
            "cosine": float(c),
        }
        for c, a, b in pairs[:8]
    ]
    most_opposite_pairs = [
        {
            "civ_a": CIV_ID_TO_NAME.get(a, f"Civ_{a}"),
            "civ_b": CIV_ID_TO_NAME.get(b, f"Civ_{b}"),
            "cosine": float(c),
        }
        for c, a, b in pairs[-5:][::-1]
    ]

    # Unused/special slots (Minor=18, Barbarian=19, 45..47)
    special_norms = {
        CIV_ID_TO_NAME.get(i, f"Slot_{i}"): float(norms[i])
        for i in [18, 19] + list(range(45, n_civs))
        if i < n_civs
    }

    return {
        "shape": [n_civs, d_civ],
        "major_norm_mean": float(np.mean(norms[major_ids])),
        "major_norm_std": float(np.std(norms[major_ids])),
        "effective_rank": eff_rank,
        "singular_values": [float(x) for x in svals],
        "top_distinct_civs": top_distinct,
        "bottom_distinct_civs": bottom_distinct,
        "nearest_pairs": nearest_pairs,
        "most_opposite_pairs": most_opposite_pairs,
        "special_slot_norms": special_norms,
        "num_named": len(all_named_ids),
    }


def analyze_personality_sensitivity(
    sd: Dict[str, torch.Tensor],
    model_type: str,
) -> Optional[Dict[str, Any]]:
    """Compute per-trait L2 sensitivity for 10D personality `z` in FiLM (v2/v3) or diplo s_fc1."""
    if "film_proj.weight" in sd:
        f = sd["film_proj.weight"]
        d_z = int(f.shape[1])
        traits_v3: List[Dict[str, Any]] = []
        for idx in range(d_z):
            name = Z_DIMS_V2[idx] if idx < len(Z_DIMS_V2) else f"z_{idx}"
            col = f[:, idx].numpy().astype(np.float64)
            half = col.size // 2
            l_g = float(np.linalg.norm(col[:half]))
            l_b = float(np.linalg.norm(col[half:]))
            l_tot = float(np.linalg.norm(col))
            traits_v3.append({
                "z_idx": idx,
                "trait": name,
                "film_gamma_l2": l_g,
                "film_beta_l2": l_b,
                "total_l2": l_tot,
            })
        traits_v3.sort(key=lambda x: x["total_l2"], reverse=True)
        strongest = traits_v3[0]["total_l2"] if traits_v3 else 0.0
        weakest = traits_v3[-1]["total_l2"] if traits_v3 else 0.0
        return {
            "source": "film_proj",
            "max_to_min_ratio": float(strongest / (weakest + 1e-12)),
            "traits": traits_v3,
        }

    if "film_proj1.weight" in sd or "film_proj2.weight" in sd:
        f1 = sd.get("film_proj1.weight")
        f2 = sd.get("film_proj2.weight")
        d_z = int(f1.shape[1]) if f1 is not None else int(f2.shape[1])
        traits: List[Dict[str, Any]] = []
        for idx in range(d_z):
            name = Z_DIMS_V2[idx] if idx < len(Z_DIMS_V2) else f"z_{idx}"
            l1_g = l1_b = l1_tot = 0.0
            l2_g = l2_b = l2_tot = 0.0
            if f1 is not None:
                col = f1[:, idx].numpy().astype(np.float64)
                half = col.size // 2
                l1_g = float(np.linalg.norm(col[:half]))
                l1_b = float(np.linalg.norm(col[half:]))
                l1_tot = float(np.linalg.norm(col))
            if f2 is not None:
                col = f2[:, idx].numpy().astype(np.float64)
                half = col.size // 2
                l2_g = float(np.linalg.norm(col[:half]))
                l2_b = float(np.linalg.norm(col[half:]))
                l2_tot = float(np.linalg.norm(col))
            total = math.sqrt(l1_tot * l1_tot + l2_tot * l2_tot)
            traits.append({
                "z_idx": idx,
                "trait": name,
                "film1_gamma_l2": l1_g,
                "film1_beta_l2": l1_b,
                "film1_l2": l1_tot,
                "film2_gamma_l2": l2_g,
                "film2_beta_l2": l2_b,
                "film2_l2": l2_tot,
                "total_l2": total,
            })
        traits.sort(key=lambda x: x["total_l2"], reverse=True)
        strongest = traits[0]["total_l2"] if traits else 0.0
        weakest = traits[-1]["total_l2"] if traits else 0.0
        return {
            "source": "film_proj1+film_proj2",
            "max_to_min_ratio": float(strongest / (weakest + 1e-12)),
            "traits": traits,
        }

    if model_type in ("policy_diplo", "policy_civics", "policy_econ"):
        w_key = "state_proj1.weight" if "state_proj1.weight" in sd else "s_fc1.weight"
        if w_key in sd and sd[w_key].shape[1] == 34:
            w_z = sd[w_key][:, 24:34].numpy().astype(np.float64)
            traits = []
            for idx in range(10):
                col_l2 = float(np.linalg.norm(w_z[:, idx]))
                traits.append({
                    "z_idx": idx,
                    "trait": Z_DIMS_V2[idx],
                    "z_col_l2": col_l2,
                    "total_l2": col_l2,
                })
            traits.sort(key=lambda x: x["total_l2"], reverse=True)
            strongest = traits[0]["total_l2"]
            weakest = traits[-1]["total_l2"]
            return {
                "source": f"{w_key}[:, 24:34]",
                "max_to_min_ratio": float(strongest / (weakest + 1e-12)),
                "traits": traits,
            }

    return None


def analyze_gru_and_attention(sd: Dict[str, torch.Tensor]) -> Optional[Dict[str, Any]]:
    """Inspect plan_gru gate open-rate and cand_attn ReZero gamma_attn."""
    out: Dict[str, Any] = {}
    if "plan_gru.gate_proj.bias" in sd:
        b = sd["plan_gru.gate_proj.bias"].numpy().astype(np.float64)
        sig = 1.0 / (1.0 + np.exp(-np.clip(b, -30.0, 30.0)))
        out["plan_gru"] = {
            "d_m": int(b.size),
            "gate_bias_mean": float(np.mean(b)),
            "gate_bias_min": float(np.min(b)),
            "gate_bias_max": float(np.max(b)),
            "gate_open_rate_mean": float(np.mean(sig)),
            "gate_weight_l2": float(torch.linalg.norm(sd["plan_gru.gate_proj.weight"]).item())
            if "plan_gru.gate_proj.weight" in sd else None,
            "cand_weight_l2": float(torch.linalg.norm(sd["plan_gru.cand_proj.weight"]).item())
            if "plan_gru.cand_proj.weight" in sd else None,
        }
    if "cand_attn.gamma_attn" in sd:
        g = float(sd["cand_attn.gamma_attn"].reshape(-1)[0].item())
        out["cand_attn"] = {
            "gamma_attn": g,
            "attn_rms_mean": float(sd["cand_attn.attn_rms"].mean().item())
            if "cand_attn.attn_rms" in sd else None,
            "q_l2": float(torch.linalg.norm(sd["cand_attn.q_proj.weight"]).item())
            if "cand_attn.q_proj.weight" in sd else None,
            "k_l2": float(torch.linalg.norm(sd["cand_attn.k_proj.weight"]).item())
            if "cand_attn.k_proj.weight" in sd else None,
            "v_l2": float(torch.linalg.norm(sd["cand_attn.v_proj.weight"]).item())
            if "cand_attn.v_proj.weight" in sd else None,
            "state_q_l2": float(torch.linalg.norm(sd["cand_attn.state_q_proj.weight"]).item())
            if "cand_attn.state_q_proj.weight" in sd else None,
            "state_k_l2": float(torch.linalg.norm(sd["cand_attn.state_k_proj.weight"]).item())
            if "cand_attn.state_k_proj.weight" in sd else None,
            "o_l2": float(torch.linalg.norm(sd["cand_attn.o_proj.weight"]).item())
            if "cand_attn.o_proj.weight" in sd else None,
        }
    return out or None


# ---------------------------------------------------------------------------
# Pairwise Comparison (--base vs --target)
# ---------------------------------------------------------------------------
def compare_checkpoints(
    base_path: Path,
    target_path: Path,
    base_label: Optional[str] = None,
    target_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare two compatible checkpoints and detect FROZEN MODULE & NORM EXPLOSION."""
    sd_base, meta_base = load_checkpoint(base_path)
    sd_tgt, meta_tgt = load_checkpoint(target_path)
    mtype_base = detect_model_type(sd_base, meta_base)
    mtype_tgt = detect_model_type(sd_tgt, meta_tgt)

    b_lbl = base_label or base_path.stem
    t_lbl = target_label or target_path.stem

    shared_keys = [k for k in sd_base.keys() if k in sd_tgt and sd_base[k].shape == sd_tgt[k].shape]
    missing_in_tgt = [k for k in sd_base.keys() if k not in sd_tgt]
    extra_in_tgt = [k for k in sd_tgt.keys() if k not in sd_base]
    shape_mismatch = [k for k in sd_base.keys() if k in sd_tgt and sd_base[k].shape != sd_tgt[k].shape]

    mod_base_sq: Dict[str, float] = {}
    mod_tgt_sq: Dict[str, float] = {}
    mod_diff_sq: Dict[str, float] = {}
    mod_max_abs_tgt: Dict[str, float] = {}

    tensor_diffs: Dict[str, Dict[str, Any]] = {}
    flags: List[Dict[str, Any]] = []

    for k in shared_keys:
        tb = sd_base[k].numpy().astype(np.float64)
        tt = sd_tgt[k].numpy().astype(np.float64)
        diff = tt - tb

        nb = float(np.linalg.norm(tb))
        nt = float(np.linalg.norm(tt))
        nd = float(np.linalg.norm(diff))
        rel_chg = float(nd / (nb + 1e-12))
        norm_ratio = float(nt / (nb + 1e-12)) if nb > 1e-9 else (1.0 if nt <= 1e-9 else float("inf"))
        max_abs_diff = float(np.max(np.abs(diff)))
        max_abs_tgt = float(np.max(np.abs(tt)))

        tensor_diffs[k] = {
            "base_l2": nb,
            "target_l2": nt,
            "diff_l2": nd,
            "rel_chg": rel_chg,
            "norm_ratio": norm_ratio,
            "max_abs_diff": max_abs_diff,
            "target_max_abs": max_abs_tgt,
        }

        grp = get_module_group(k)
        mod_base_sq[grp] = mod_base_sq.get(grp, 0.0) + nb * nb
        mod_tgt_sq[grp] = mod_tgt_sq.get(grp, 0.0) + nt * nt
        mod_diff_sq[grp] = mod_diff_sq.get(grp, 0.0) + nd * nd
        mod_max_abs_tgt[grp] = max(mod_max_abs_tgt.get(grp, 0.0), max_abs_tgt)

        # Tensor-level norm explosion (>2.0x base) for non-zero-init tensors
        # Exempt scalar ReZero gamma_attn from relative 2.0x check (use |gamma_attn| > 2.0 instead).
        if k.endswith("gamma_attn"):
            if max_abs_tgt > 2.0:
                flags.append({
                    "severity": "ALERT",
                    "code": "NORM_EXPLOSION",
                    "target": k,
                    "module": grp,
                    "detail": f"|gamma_attn|={max_abs_tgt:.3f} > 2.0 (base={nb:.3f})",
                })
        else:
            # Suppress false positives on tiny near-zero init scalars (e.g. out_proj.bias)
            is_tiny_init_scalar = (
                nb < THRESH_NORM_EXPLOSION_TINY_BASE and nt < THRESH_NORM_EXPLOSION_TINY_TGT
            )
            if nb > 1e-4 and norm_ratio > THRESH_NORM_EXPLOSION_RATIO and not is_tiny_init_scalar:
                flags.append({
                    "severity": "ALERT",
                    "code": "NORM_EXPLOSION",
                    "target": k,
                    "module": grp,
                    "detail": f"Norm={nt:.3f} is {norm_ratio:.2f}x base ({nb:.3f}) > {THRESH_NORM_EXPLOSION_RATIO}x",
                })

    module_diffs: List[Dict[str, Any]] = []
    for grp in sorted(mod_base_sq.keys()):
        nb = math.sqrt(mod_base_sq[grp])
        nt = math.sqrt(mod_tgt_sq[grp])
        nd = math.sqrt(mod_diff_sq[grp])
        rel_chg = float(nd / (nb + 1e-12))
        norm_ratio = float(nt / (nb + 1e-12)) if nb > 1e-9 else 1.0
        entry = {
            "module": grp,
            "base_l2": nb,
            "target_l2": nt,
            "diff_l2": nd,
            "rel_chg": rel_chg,
            "norm_ratio": norm_ratio,
            "target_max_abs": mod_max_abs_tgt[grp],
        }
        module_diffs.append(entry)

        # Module-level FROZEN MODULE check
        if rel_chg < THRESH_FROZEN_REL_CHG:
            flags.append({
                "severity": "ALERT",
                "code": "FROZEN_MODULE",
                "target": grp,
                "module": grp,
                "detail": f"RelChg={rel_chg:.6f} < {THRESH_FROZEN_REL_CHG} (diff_l2={nd:.6f}, base_l2={nb:.3f})",
            })

        # Module-level NORM EXPLOSION check (suppress tiny near-zero init scalars)
        is_tiny_mod = nb < THRESH_NORM_EXPLOSION_TINY_BASE and nt < THRESH_NORM_EXPLOSION_TINY_TGT
        if nb > 1e-4 and norm_ratio > THRESH_NORM_EXPLOSION_RATIO and not is_tiny_mod:
            flags.append({
                "severity": "ALERT",
                "code": "NORM_EXPLOSION_MODULE",
                "target": grp,
                "module": grp,
                "detail": f"Module L2={nt:.3f} is {norm_ratio:.2f}x base ({nb:.3f}) > {THRESH_NORM_EXPLOSION_RATIO}x",
            })

    # Per-hook beta delta
    beta_deltas: List[Dict[str, Any]] = []
    if "beta" in shared_keys:
        b0 = sd_base["beta"].numpy().tolist()
        b1 = sd_tgt["beta"].numpy().tolist()
        for idx, (v0, v1) in enumerate(zip(b0, b1)):
            beta_deltas.append({
                "hook_idx": idx,
                "hook_name": get_hook_name(mtype_tgt, idx),
                "base_beta": float(v0),
                "target_beta": float(v1),
                "delta": float(v1 - v0),
            })

    # Global actor & critic RelChg
    actor_keys = [k for k in shared_keys if not k.startswith("value_head.") and not k.startswith("aux_head.")]
    critic_keys = [k for k in shared_keys if k.startswith("value_head.")]

    def _agg_rel(keys_sub: Sequence[str]) -> float:
        if not keys_sub:
            return 0.0
        b_sq = sum(tensor_diffs[k]["base_l2"] ** 2 for k in keys_sub)
        d_sq = sum(tensor_diffs[k]["diff_l2"] ** 2 for k in keys_sub)
        return float(math.sqrt(d_sq) / (math.sqrt(b_sq) + 1e-12))

    return {
        "base_label": b_lbl,
        "target_label": t_lbl,
        "base_path": str(base_path),
        "target_path": str(target_path),
        "base_model_type": mtype_base,
        "target_model_type": mtype_tgt,
        "actor_rel_chg": _agg_rel(actor_keys),
        "critic_rel_chg": _agg_rel(critic_keys),
        "shared_tensors": len(shared_keys),
        "missing_in_target": missing_in_tgt,
        "extra_in_target": extra_in_tgt,
        "shape_mismatch": shape_mismatch,
        "module_diffs": module_diffs,
        "beta_deltas": beta_deltas,
        "flags": flags,
        "tensor_diffs": tensor_diffs,
    }


# ---------------------------------------------------------------------------
# Markdown Report Rendering
# ---------------------------------------------------------------------------
def _fmt_flag_badge(code: str) -> str:
    badges = {
        "NAN_INF": "🔴 **NaN/Inf**",
        "FROZEN_MODULE": "🧊 **FROZEN MODULE**",
        "NORM_EXPLOSION": "💥 **NORM EXPLOSION**",
        "NORM_EXPLOSION_MODULE": "💥 **NORM EXPLOSION (MODULE)**",
        "DEAD_NEURONS": "💀 **DEAD NEURONS**",
        "SATURATED_GATES": "⚡ **SATURATED GATES**",
        "BETA_DRIFT": "📈 **BETA DRIFT**",
    }
    return badges.get(code, f"⚠️ **{code}**")


def render_markdown(
    inspections: Sequence[Dict[str, Any]],
    comparisons: Sequence[Dict[str, Any]],
) -> str:
    lines: List[str] = []
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.append("# Civ 5 Neural AI v2/v3 — Weight Forensics & Lobotomy Health Report")
    lines.append("")
    lines.append(f"_Generated: {now_str} by `v2/eval/weight_forensics.py`_")
    lines.append("")

    # 1. Executive Health Summary Table
    lines.append("## 1. Executive Health Summary")
    lines.append("")
    lines.append("| Checkpoint | Model Type | Params (Actor / Critic) | Red Flags | Health Verdict |")
    lines.append("| :--- | :--- | ---: | ---: | :--- |")
    for ins in inspections:
        n_flags = len(ins["flags"])
        crit = sum(1 for f in ins["flags"] if f["severity"] == "CRITICAL")
        codes = sorted({f["code"] for f in ins["flags"]})
        if crit > 0:
            verdict = "🔴 CRITICAL (" + ", ".join(codes) + ")"
        elif n_flags > 0:
            verdict = "⚠️ WARN (" + ", ".join(codes) + ")"
        else:
            verdict = "✅ HEALTHY"
        pc = ins["param_counts"]
        lines.append(
            f"| `{ins['label']}` | `{ins['model_type']}` | "
            f"{pc['total']:,} ({pc['actor']:,} / {pc['critic']:,}) | {n_flags} | {verdict} |"
        )
    lines.append("")

    # 2. Pairwise Comparisons (Lobotomy / Drift / Norm Explosion)
    if comparisons:
        lines.append("## 2. Checkpoint Trajectory & Lobotomy Comparisons (`--base` → `--target`)")
        lines.append("")
        for cmp in comparisons:
            lines.append(f"### `{cmp['base_label']}` → `{cmp['target_label']}`")
            lines.append(
                f"- **Global RelChg**: Actor = `{cmp['actor_rel_chg']:.4f}` | "
                f"Critic (`value_head`) = `{cmp['critic_rel_chg']:.4f}` | "
                f"Shared tensors = `{cmp['shared_tensors']}`"
            )
            if cmp["flags"]:
                lines.append("- **Comparison Red Flags:**")
                for fl in cmp["flags"]:
                    lines.append(f"  - {_fmt_flag_badge(fl['code'])} `{fl['target']}`: {fl['detail']}")
            else:
                lines.append("- **Comparison Red Flags:** ✅ None")
            lines.append("")

            lines.append("| Module | Base L2 | Target L2 | Ratio | Diff L2 | RelChg | Target MaxAbs | Status |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
            for md in cmp["module_diffs"]:
                status_tags: List[str] = []
                if md["rel_chg"] < THRESH_FROZEN_REL_CHG:
                    status_tags.append("🧊 FROZEN")
                is_tiny_mod = (
                    md["base_l2"] < THRESH_NORM_EXPLOSION_TINY_BASE
                    and md["target_l2"] < THRESH_NORM_EXPLOSION_TINY_TGT
                )
                if md["base_l2"] > 1e-4 and md["norm_ratio"] > THRESH_NORM_EXPLOSION_RATIO and not is_tiny_mod:
                    status_tags.append("💥 NORM>2x")
                if md["target_max_abs"] > THRESH_MAX_ABS:
                    status_tags.append("⚠️ MaxAbs>3")
                status = ", ".join(status_tags) if status_tags else "✅ OK"
                lines.append(
                    f"| `{md['module']}` | {md['base_l2']:.4f} | {md['target_l2']:.4f} | "
                    f"{md['norm_ratio']:.2f}× | {md['diff_l2']:.4f} | {md['rel_chg']:.5f} | "
                    f"{md['target_max_abs']:.3f} | {status} |"
                )
            lines.append("")

            if cmp["beta_deltas"]:
                lines.append("| Hook | Base β | Target β | Δβ |")
                lines.append("| :--- | ---: | ---: | ---: |")
                for bd in cmp["beta_deltas"]:
                    lines.append(
                        f"| `{bd['hook_name']}` | {bd['base_beta']:.4f} | "
                        f"{bd['target_beta']:.4f} | {bd['delta']:+.4f} |"
                    )
                lines.append("")

    # 3. Per-Checkpoint Detailed Forensics & Interpretability
    lines.append("## 3. Per-Checkpoint Forensics & Interpretable Weight Structure")
    lines.append("")
    for ins in inspections:
        lines.append(f"### `{ins['label']}` (`{ins['model_type']}`)")
        lines.append(f"- **File**: `{ins['meta']['path']}` ({ins['meta']['file_size_bytes']:,} bytes)")
        meta_bits = [
            f"{k}={ins['meta'][k]}"
            for k in ("version", "policy_version", "epoch", "step", "role")
            if k in ins["meta"]
        ]
        if meta_bits:
            lines.append(f"- **Metadata**: {', '.join(meta_bits)}")

        if ins["flags"]:
            lines.append("- **Single-Checkpoint Red Flags:**")
            for fl in ins["flags"]:
                lines.append(f"  - {_fmt_flag_badge(fl['code'])} `{fl['target']}`: {fl['detail']}")
        else:
            lines.append("- **Single-Checkpoint Red Flags:** ✅ None")
        lines.append("")

        # Per-hook beta & output norms
        if ins["per_hook"]:
            lines.append("#### Per-Hook `beta` & Head Weight Norms")
            lines.append("| Hook | `beta` | `cand_proj` L2 | `pair_proj` L2 | `out_proj` L2 | `out_proj` bias |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            for h in ins["per_hook"]:
                lines.append(
                    f"| `{h['hook_name']}` | {h['beta']:.4f} | "
                    f"{h.get('cand_proj_weight_l2', 0.0):.4f} | "
                    f"{h.get('pair_proj_weight_l2', 0.0):.4f} | "
                    f"{h.get('out_proj_weight_l2', 0.0):.4f} | "
                    f"{h.get('out_proj_bias_val', 0.0):+.4f} |"
                )
            lines.append("")

        # Plan GRU & Cross-Candidate Attention
        ga = ins.get("gru_and_attention")
        if ga:
            lines.append("#### Plan Memory GRU & Cross-Candidate Attention")
            if "plan_gru" in ga:
                pg = ga["plan_gru"]
                dm_str = f"D_M={pg['d_m']}, " if pg.get("d_m") is not None else ""
                lines.append(
                    f"- **`plan_gru`** ({dm_str}gate bias mean=`{pg['gate_bias_mean']:+.4f}`, "
                    f"min=`{pg['gate_bias_min']:+.4f}`, max=`{pg['gate_bias_max']:+.4f}`): "
                    f"mean sigmoid open-rate=`{pg['gate_open_rate_mean']:.4f}`, "
                    f"`gate_proj` L2=`{pg['gate_weight_l2']:.4f}`, `cand_proj` L2=`{pg['cand_weight_l2']:.4f}`"
                )
            if "cand_attn" in ga:
                ca = ga["cand_attn"]
                sc_str = (
                    f", State Q/K L2=`{ca['state_q_l2']:.3f} / {ca['state_k_l2']:.3f}`"
                    if ca.get("state_q_l2") is not None and ca.get("state_k_l2") is not None
                    else ""
                )
                lines.append(
                    f"- **`cand_attn`**: ReZero `gamma_attn`=`{ca['gamma_attn']:+.5f}`, "
                    f"`attn_rms` mean=`{ca['attn_rms_mean']:.4f}`, "
                    f"Q/K/V/O L2=`{ca['q_l2']:.3f} / {ca['k_l2']:.3f} / {ca['v_l2']:.3f} / {ca['o_l2']:.3f}`{sc_str}"
                )
            lines.append("")

        # 10D Personality FiLM Sensitivity
        ps = ins.get("personality_sensitivity")
        if ps:
            lines.append(
                f"#### 10D Personality Trait Sensitivity (`{ps['source']}`, "
                f"strongest/weakest ratio = `{ps['max_to_min_ratio']:.2f}×`)"
            )
            if ps["source"] == "film_proj1+film_proj2":
                lines.append("| Rank | Trait (`z`) | Total L2 | FiLM1 L2 (γ / β) | FiLM2 L2 (γ / β) |")
                lines.append("| ---: | :--- | ---: | ---: | ---: |")
                for rank, tr in enumerate(ps["traits"], 1):
                    lines.append(
                        f"| {rank} | `{tr['trait']}` | **{tr['total_l2']:.4f}** | "
                        f"{tr['film1_l2']:.4f} ({tr['film1_gamma_l2']:.3f} / {tr['film1_beta_l2']:.3f}) | "
                        f"{tr['film2_l2']:.4f} ({tr['film2_gamma_l2']:.3f} / {tr['film2_beta_l2']:.3f}) |"
                    )
            elif ps["source"] == "film_proj":
                lines.append("| Rank | Trait (`z`) | Total L2 | FiLM γ L2 | FiLM β L2 |")
                lines.append("| ---: | :--- | ---: | ---: | ---: |")
                for rank, tr in enumerate(ps["traits"], 1):
                    lines.append(
                        f"| {rank} | `{tr['trait']}` | **{tr['total_l2']:.4f}** | "
                        f"{tr['film_gamma_l2']:.4f} | {tr['film_beta_l2']:.4f} |"
                    )
            else:
                lines.append("| Rank | Trait (`z`) | Total L2 |")
                lines.append("| ---: | :--- | ---: |")
                for rank, tr in enumerate(ps["traits"], 1):
                    lines.append(f"| {rank} | `{tr['trait']}` | **{tr['total_l2']:.4f}** |")
            lines.append("")

        # Civ Embedding Interpretability
        ce = ins.get("civ_embeddings")
        if ce:
            lines.append(
                f"#### Civ Embedding Structure (`civ_emb`, shape `{ce['shape'][0]}×{ce['shape'][1]}`, "
                f"effective rank = `{ce['effective_rank']:.2f} / {ce['shape'][1]}`, "
                f"major L2 = `{ce['major_norm_mean']:.4f} ± {ce['major_norm_std']:.4f}`)"
            )
            top_str = ", ".join(f"{c['civ']} (`{c['l2_norm']:.3f}`)" for c in ce["top_distinct_civs"][:8])
            bot_str = ", ".join(f"{c['civ']} (`{c['l2_norm']:.3f}`)" for c in ce["bottom_distinct_civs"])
            lines.append(f"- **Most distinct civs (highest L2 norm)**: {top_str}")
            lines.append(f"- **Least distinct civs (lowest L2 norm)**: {bot_str}")
            nn_str = ", ".join(f"{p['civ_a']}↔{p['civ_b']} (`{p['cosine']:+.3f}`)" for p in ce["nearest_pairs"][:6])
            opp_str = ", ".join(f"{p['civ_a']}↔{p['civ_b']} (`{p['cosine']:+.3f}`)" for p in ce["most_opposite_pairs"][:4])
            lines.append(f"- **Nearest-neighbor civ pairs (cosine)**: {nn_str}")
            lines.append(f"- **Most opposite civ pairs (cosine)**: {opp_str}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def _parse_labeled_path(spec: str) -> Tuple[str, Path]:
    if "=" in spec:
        lbl, p = spec.split("=", 1)
        return lbl.strip(), Path(p.strip())
    p_obj = Path(spec.strip())
    return p_obj.stem, p_obj


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Weight Interpretability & Lobotomy Health Inspector for Civ 5 Neural AI v2"
    )
    ap.add_argument(
        "checkpoints",
        nargs="*",
        help="Optional positional checkpoint path(s) (or label=path) to inspect.",
    )
    ap.add_argument("--base", type=str, default=None, help="Base checkpoint path (or label=path) for comparison.")
    ap.add_argument("--target", type=str, default=None, help="Target checkpoint path (or label=path) for comparison.")
    ap.add_argument(
        "--suite",
        nargs="+",
        default=None,
        help="Multiple labeled checkpoints to inspect (label=path.pt ...).",
    )
    ap.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="Pairs of suite labels to compare (base_label:target_label ...).",
    )
    ap.add_argument("--out-md", type=str, default=None, help="Output Markdown report path.")
    ap.add_argument("--out-json", type=str, default=None, help="Output JSON report path.")
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout summary.")

    args = ap.parse_args(argv)

    registry: Dict[str, Path] = {}
    ordered_labels: List[str] = []

    def _register(spec: str) -> str:
        lbl, path = _parse_labeled_path(spec)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        if lbl not in registry:
            registry[lbl] = path
            ordered_labels.append(lbl)
        return lbl

    compare_pairs: List[Tuple[str, str]] = []

    if args.base and args.target:
        b_lbl = _register(args.base)
        t_lbl = _register(args.target)
        compare_pairs.append((b_lbl, t_lbl))
    elif args.base or args.target:
        ap.error("--base and --target must be provided together.")

    if args.suite:
        for spec in args.suite:
            _register(spec)

    for spec in args.checkpoints:
        _register(spec)

    if args.compare:
        for pair_spec in args.compare:
            if ":" not in pair_spec:
                ap.error(f"--compare entry must be 'base_label:target_label', got: {pair_spec}")
            b_lbl, t_lbl = pair_spec.split(":", 1)
            if b_lbl not in registry or t_lbl not in registry:
                ap.error(f"--compare references unknown label(s): {b_lbl}, {t_lbl} (known: {list(registry.keys())})")
            compare_pairs.append((b_lbl, t_lbl))

    if not ordered_labels:
        ap.error("Provide at least one checkpoint, --base/--target, or --suite.")

    inspections = [analyze_single_checkpoint(registry[lbl], label=lbl) for lbl in ordered_labels]
    comparisons = [
        compare_checkpoints(registry[b], registry[t], base_label=b, target_label=t)
        for b, t in compare_pairs
    ]

    md_text = render_markdown(inspections, comparisons)

    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "inspections": inspections,
            "comparisons": comparisons,
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.quiet:
        if not args.out_md:
            print(md_text)
        else:
            print(f"[weight_forensics] Inspected {len(inspections)} checkpoints, {len(comparisons)} comparisons.")
            for ins in inspections:
                print(
                    f"  - {ins['label']} ({ins['model_type']}): "
                    f"{ins['param_counts']['total']:,} params, {len(ins['flags'])} flags"
                )
            for cmp in comparisons:
                print(
                    f"  - {cmp['base_label']} -> {cmp['target_label']}: "
                    f"actor_rel_chg={cmp['actor_rel_chg']:.4f}, critic_rel_chg={cmp['critic_rel_chg']:.4f}, "
                    f"{len(cmp['flags'])} flags"
                )
            print(f"[weight_forensics] Markdown report -> {args.out_md}")
            if args.out_json:
                print(f"[weight_forensics] JSON report     -> {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
