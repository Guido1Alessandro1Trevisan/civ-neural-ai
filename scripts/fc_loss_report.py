#!/usr/bin/env python3
"""Per-Loss Forensic Report, Four Core Civ Telemetry Summaries & Opportunity-Impact Prioritizer.

Zero-torch (stdlib + NumPy only; Python 3.9+ and 3.12 compatible) diagnostic and
prioritization suite for Civ 5 Full-Control neural evaluations:

  1. Per-Loss Report (`analyze` subcommand):
     - Starting with Deity capital losses and generalizing to all losses.
     - Emits a structured Per-Loss Card for each loss game with the exact 3 required entries:
         (1) Earliest Visible Warning (strict Fog-of-War, Seat 0 only)
         (2) First Decision Where a Tested Alternative Helped (or ready-to-run fork spec)
         (3) Copy-pasteable `./scripts/lab inspect --game <path> --turn <T> --seat 0`
             command + Turn-by-Turn Branch Diff table
     - Enforces strict independent-map counting grouped by unique `(difficulty, map_seed)`
       so N counterfactual branches from 1 save always count as `n_independent_maps = 1`.

  2. Four Core Civ Telemetry Diagnostic Summaries:
     - City Defense
     - Civ & Specialist Adaptation (grouped by `SLOT_CIV_TRAIT`)
     - Diplomacy & Relations
     - Multi-Victory & Rival Interruption (using the fixed `verb==59, f0~=4.0, f2~=3.0`
       Spaceship part delivery definition!)

  3. Opportunity-Frequency x Causal-Impact Backlog Ranker (`rank` subcommand):
     - Computes `priority_score = opportunity_rate_turn0 * mean_causal_lift`
       strictly grouped by unique `(difficulty, map_seed)` with 95% bootstrap/Wilson
       confidence intervals via `src/civ_ai/civ5/eval/stats_ci.py`.

Usage:
  PYTHONPATH=src python3 scripts/fc_loss_report.py analyze \\
      --eval-dir runs/deity_eval --cf-dir runs/cf_deity --difficulty deity \\
      --out-md reports/deity_losses.md --out-json reports/deity_losses.json

  PYTHONPATH=src python3 scripts/fc_loss_report.py rank \\
      --opportunities runs/opportunities.json --out-md reports/backlog_roi.md
"""
from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import gzip
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from civ_ai.civ5.eval import stats_ci  # noqa: E402

# ============================================================================
# Canonical C++ Constants (cpp/policy/CivFullControlNet.h & Core.h)
# ============================================================================

CPP_FCT1_MAGIC: int = 0x31544346  # Little-endian ASCII "FCT1"
CPP_FCT1_VERSION: int = 1
CPP_FCT1_DTYPE_FP32: int = 0
CPP_FCT1_DTYPE_FP16: int = 1

FCT1_FRAME_WORLD: int = 1
FCT1_FRAME_DECISION: int = 2
FCT1_FRAME_OUTCOME: int = 3

L_WORLD: int = 64
D_WORLD_IN: int = 24
D_CAND_IN: int = 16
D_ACT_IN: int = 16
D_MEM: int = 64
N_PLANS: int = 10
MAX_CANDS: int = 64

_HEADER_STRUCT = struct.Struct("<6I")
_FRAME_TYPE_STRUCT = struct.Struct("<I")
_WORLD_META_STRUCT = struct.Struct("<Iii2h4B")
_DEC_META_STRUCT = struct.Struct("<2i4BI4h2f")
_OUTCOME_STRUCT = struct.Struct("<2i4Bf")
_REL_PACKED_BYTES: int = (L_WORLD * L_WORLD) // 4  # 1024 bytes
_HEX_QR_BYTES: int = L_WORLD * 2 * 2               # 256 bytes

# Subsystems
SUB_RESEARCH = 0
SUB_CITY_PRODUCTION = 1
SUB_CITY_CITIZENS = 2
SUB_CITY_PURCHASE = 3
SUB_CITY_COMBAT = 4
SUB_CITY_CONQUEST = 5
SUB_POLICY_CIVICS = 6
SUB_RELIGION = 7
SUB_TRADE_ROUTE = 8
SUB_SETTLER_WORKER = 9
SUB_MILITARY_OP = 10
SUB_UNIT_ORDER = 11
SUB_DIPLOMACY_PROACTIVE = 12
SUB_ESPIONAGE_CONGRESS = 13
SUB_GREAT_PEOPLE = 14

SUBSYSTEM_NAMES: Dict[int, str] = {
    0: "SUB_RESEARCH",
    1: "SUB_CITY_PRODUCTION",
    2: "SUB_CITY_CITIZENS",
    3: "SUB_CITY_PURCHASE",
    4: "SUB_CITY_COMBAT",
    5: "SUB_CITY_CONQUEST",
    6: "SUB_POLICY_CIVICS",
    7: "SUB_RELIGION",
    8: "SUB_TRADE_ROUTE",
    9: "SUB_SETTLER_WORKER",
    10: "SUB_MILITARY_OP",
    11: "SUB_UNIT_ORDER",
    12: "SUB_DIPLOMACY_PROACTIVE",
    13: "SUB_ESPIONAGE_CONGRESS",
    14: "SUB_GREAT_PEOPLE",
}
SUBSYSTEM_NAME_TO_ID: Dict[str, int] = {v: k for k, v in SUBSYSTEM_NAMES.items()}

DEFENSE_SUBSYSTEMS = frozenset(
    {
        SUB_CITY_PRODUCTION,
        SUB_CITY_PURCHASE,
        SUB_CITY_COMBAT,
        SUB_MILITARY_OP,
        SUB_UNIT_ORDER,
    }
)

# World token slot map (CivFullControlNet.h:98-110)
SLOT_EMP = 0
SLOT_MEM = 1
SLOT_PLAN = 2
SLOT_OWN_CITY_START = 3
COUNT_OWN_CITY = 12        # 3..14
SLOT_ENEMY_CITY_START = 15
COUNT_ENEMY_CITY = 8       # 15..22
SLOT_OPP_START = 23
COUNT_OPP = 5              # 23..27
SLOT_CS_START = 28
COUNT_CS = 4               # 28..31
SLOT_OWN_UNIT_START = 32
COUNT_OWN_UNIT = 14        # 32..45
SLOT_ENEMY_UNIT_START = 46
COUNT_ENEMY_UNIT = 11      # 46..56
SLOT_CIV_TRAIT = 57
SLOT_SETTLE_START = 58
SLOT_OVF_OWN = 62
SLOT_OVF_ENEMY = 63

# Empire feature indices (SLOT_EMP)
EF_TURN_NORM = 0
EF_ERA_NORM = 1
EF_CITIES_LOG = 2
EF_POP_LOG = 3
EF_GOLD_LOG = 4
EF_GPT_NORM = 5
EF_SCIENCE_LOG = 6
EF_CULTURE_LOG = 7
EF_FAITH_LOG = 8
EF_PROD_LOG = 9
EF_HAPPINESS_NORM = 10
EF_MIL_STR_LOG = 11
EF_NUM_MIL_LOG = 12
EF_AT_WAR_COUNT = 15
EF_NUM_TECHS_NORM = 16
EF_NUM_CS_ALLIES = 22

# Civ trait feature indices (SLOT_CIV_TRAIT)
CIV_TRAIT_GS_RATE_IDX = 0
CIV_TRAIT_GP_RATE_IDX = 1
CIV_TRAIT_FREE_POLICY_IDX = 2
CIV_TRAIT_SPEC_SCI_IDX = 3  # Korea = 1.0 (specSci / 2.0)
CIV_TRAIT_TR_MOD_IDX = 4
CIV_TRAIT_WONDER_MOD_IDX = 9

# Canonical verbs (CivFullControlNet.h:3503-3623)
VERB_PROD_TRAIN = 4
VERB_PROD_CONSTRUCT = 5
VERB_PROD_CREATE = 6
VERB_PROD_MAINTAIN = 7

VERB_PURCHASE_HOLD = 12
VERB_PURCHASE_UNIT = 13
VERB_PURCHASE_BUILDING = 14
VERB_PURCHASE_PLOT = 15

VERB_CITY_COMBAT_HOLD = 16
VERB_CITY_COMBAT_FIRE = (17, 18, 19)

VERB_MIL_OP_WITHDRAW = 2
VERB_MIL_OP_NONE = 40
VERB_MIL_OP_ACTIVE = (41, 42, 43)

VERB_UNIT_ATTACK = (44, 45, 46, 47)
VERB_UNIT_MOVE = 60
VERB_UNIT_HEAL = 61
VERB_UNIT_FORTIFY = 62
VERB_UNIT_SKIP = 63

VERB_DIPLO_WAIT_REJECT = 48
VERB_DIPLO_PEACE_ACCEPT = 49
VERB_DIPLO_HOSTILE = 50
VERB_DIPLO_COOP_TRADE = 51

VERB_ESP_HOLD = 52
VERB_ESP_DEFEND = 53
VERB_ESP_INTEL = 54
VERB_ESP_CONGRESS = 55

VERB_GP_SKIP = 56
VERB_GP_MOVE = 57
VERB_GP_BUILD_IMP = 58
VERB_GP_ACTIVE = 59

INT_MAX_SENTINEL = 2147483647

DIFFICULTY_ALIASES: Dict[str, str] = {
    "fp": "prince",
    "fair_prince": "prince",
    "prince": "prince",
    "handicap_prince": "prince",
    "king": "king",
    "king_100": "king",
    "handicap_king": "king",
    "emp": "emperor",
    "emperor": "emperor",
    "emperor_100": "emperor",
    "handicap_emperor": "emperor",
    "imm": "immortal",
    "immortal": "immortal",
    "immortal_100": "immortal",
    "handicap_immortal": "immortal",
    "deity": "deity",
    "deity_100": "deity",
    "handicap_deity": "deity",
    "vs_m13": "vs_m13",
    "m13": "vs_m13",
}

VICTORY_ID_TO_NAME: Dict[int, str] = {
    0: "TIME",
    1: "SPACE",
    2: "DOMINATION",
    3: "CULTURAL",
    4: "DIPLOMATIC",
}

_SEED_IN_NAME_RE = re.compile(r"(?:^|[_\-/])(?:s|seed[_-]?)(\d{3,10})(?:$|[_\-/.])", re.IGNORECASE)


def normalize_difficulty(diff: Any) -> str:
    if diff is None:
        return "unknown"
    raw = str(diff).strip().lower()
    if not raw:
        return "unknown"
    return DIFFICULTY_ALIASES.get(raw, raw)


def normalize_sub_id(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    s = str(val or "").strip().upper()
    if s in SUBSYSTEM_NAME_TO_ID:
        return SUBSYSTEM_NAME_TO_ID[s]
    try:
        return int(s)
    except (TypeError, ValueError):
        return -1


def _inv_log1p_norm(val: float, scale: float) -> float:
    x = float(val)
    if not math.isfinite(x) or x <= 0.0:
        return 0.0
    return float(math.expm1(min(x * scale, 18.0)))


def _safe_rate(num: int, denom: int) -> Optional[float]:
    if denom <= 0:
        return None
    return float(num) / float(denom)


def _fmt_pct(val: Optional[float]) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val * 100.0:.1f}%"


def wilson_ci_95(k: float, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact 95% Wilson score interval for proportion `k / n` over independent maps."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = max(0.0, min(1.0, float(k) / float(n)))
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# ============================================================================
# Strict Independent-Map Keying (NEVER inflate N across branches of 1 save!)
# ============================================================================

def independent_map_key(difficulty: Any, map_seed: Any) -> Tuple[str, str]:
    """Canonical independent-map key `(normalized_difficulty, canonical_seed_str)`."""
    d = normalize_difficulty(difficulty)
    if map_seed is None or map_seed == "":
        s = "unknown"
    elif isinstance(map_seed, (int, np.integer)) and not isinstance(map_seed, bool):
        s = str(int(map_seed))
    elif isinstance(map_seed, float) and math.isfinite(map_seed) and float(map_seed).is_integer():
        s = str(int(map_seed))
    else:
        s = str(map_seed).strip()
    return (d, s)


def extract_map_key_from_record(rec: Mapping[str, Any], fallback_idx: int = 0) -> Tuple[str, str]:
    diff = rec.get("difficulty", rec.get("handicap", "unknown"))
    seed = None
    for k in ("map_seed", "seed", "seed_id"):
        if k in rec and rec[k] not in (None, ""):
            seed = rec[k]
            break
    if seed is None:
        save_id = str(rec.get("save_id", "") or "")
        m = _SEED_IN_NAME_RE.search(save_id)
        if m:
            seed = int(m.group(1))
        elif save_id:
            seed = save_id
        else:
            seed = f"row_{fallback_idx}"
    return independent_map_key(diff, seed)


def count_independent_maps(records: Sequence[Mapping[str, Any]]) -> int:
    """Count unique independent `(difficulty, map_seed)` maps across records."""
    return len({extract_map_key_from_record(r, i) for i, r in enumerate(records)})


def group_by_independent_map(
    records: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for i, r in enumerate(records):
        key = extract_map_key_from_record(r, i)
        groups.setdefault(key, []).append(dict(r))
    return groups


# ============================================================================
# Zero-Torch C++ FCT1 Binary Stream Reader & Writer (.fct1 / .fct1.gz)
# ============================================================================

@dataclasses.dataclass
class FCT1Header:
    magic: int
    version: int
    d_w: int
    d_cand: int
    feat_dtype: int
    reserved: int


@dataclasses.dataclass
class FCT1WorldFrame:
    world_epoch_id: int
    turn: int
    seat: int
    map_w: int
    map_h: int
    wrap_x: bool
    n_active: int
    has_mem_plan: bool
    type_id: np.ndarray              # [64] uint8
    mask: np.ndarray                 # [64] bool
    hex_qr: np.ndarray               # [64, 2] int16
    feat: np.ndarray                 # [64, 24] float32
    mem: Optional[np.ndarray] = None
    plan_probs: Optional[np.ndarray] = None


@dataclasses.dataclass
class FCT1DecisionFrame:
    turn: int
    seat: int
    sub_id: int
    is_teacher: bool
    origin_code: int
    num_cands: int
    world_epoch_id: int
    act_qr: np.ndarray               # [2] int16
    chosen_idx: int
    log_prob: float
    value_est: float
    act_feat: np.ndarray             # [16] float32
    cand_verb: np.ndarray            # [K] uint8
    cand_ptr: np.ndarray             # [K] int8
    cand_rel_qr: np.ndarray          # [K, 2] int16
    cand_feat: np.ndarray            # [K, 16] float32


@dataclasses.dataclass
class FCT1OutcomeFrame:
    seat: int
    final_turn: int
    final_rank: int
    won_flag: bool
    victory_type: int
    real_vts: float


@dataclasses.dataclass
class FCT1Stream:
    header: FCT1Header
    worlds: List[FCT1WorldFrame]
    decisions: List[FCT1DecisionFrame]
    outcomes: List[FCT1OutcomeFrame]
    world_index_by_seat_epoch: Dict[Tuple[int, int], int] = dataclasses.field(default_factory=dict)
    outcome_by_seat: Dict[int, FCT1OutcomeFrame] = dataclasses.field(default_factory=dict)
    non_target_seat_frames_skipped: int = 0

    def get_world(self, seat: int, world_epoch_id: int) -> Optional[FCT1WorldFrame]:
        idx = self.world_index_by_seat_epoch.get((int(seat), int(world_epoch_id)))
        return self.worlds[idx] if idx is not None else None


def read_fct1_stream(
    path: Union[str, os.PathLike[str]],
    *,
    seat: Optional[int] = 0,
    allow_truncated: bool = True,
) -> FCT1Stream:
    """Zero-torch binary parser for C++ `CivFCNet::FCT1Recorder` `.fct1` / `.fct1.gz` files.

    When `seat` is set (default `0`), strictly skips all frames for other seats so
    analysis enforces exact single-seat Fog-of-War isolation.
    """
    p = Path(path)
    if str(p).endswith(".gz"):
        with gzip.open(p, "rb") as fp:
            raw = fp.read()
    else:
        raw = p.read_bytes()

    mv = memoryview(raw)
    n_bytes = len(mv)
    if n_bytes < _HEADER_STRUCT.size:
        raise ValueError(f"Truncated FCT1 header ({n_bytes}B < 24B) in {p}")

    magic, version, d_w, d_cand, feat_dtype, reserved = _HEADER_STRUCT.unpack_from(mv, 0)
    if magic != CPP_FCT1_MAGIC:
        raise ValueError(f"Invalid FCT1 magic 0x{magic:08x} in {p}")
    if version != CPP_FCT1_VERSION:
        raise ValueError(f"Unsupported FCT1 version {version} in {p}")
    if d_w != D_WORLD_IN or d_cand != D_CAND_IN:
        raise ValueError(f"Unexpected FCT1 dims ({d_w}, {d_cand}) in {p}")
    if feat_dtype not in (CPP_FCT1_DTYPE_FP32, CPP_FCT1_DTYPE_FP16):
        raise ValueError(f"Unsupported FCT1 feat_dtype={feat_dtype} in {p}")

    header = FCT1Header(
        magic=int(magic),
        version=int(version),
        d_w=int(d_w),
        d_cand=int(d_cand),
        feat_dtype=int(feat_dtype),
        reserved=int(reserved),
    )

    is_fp16 = feat_dtype == CPP_FCT1_DTYPE_FP16
    f_dtype = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_elem_bytes = 2 if is_fp16 else 4

    pos = _HEADER_STRUCT.size
    worlds: List[FCT1WorldFrame] = []
    decisions: List[FCT1DecisionFrame] = []
    outcomes: List[FCT1OutcomeFrame] = []
    world_idx_map: Dict[Tuple[int, int], int] = {}
    outcome_map: Dict[int, FCT1OutcomeFrame] = {}
    skipped = 0

    world_fixed_tail = L_WORLD + L_WORLD + _HEX_QR_BYTES + _REL_PACKED_BYTES  # 1408B
    mem_plan_bytes = (D_MEM + N_PLANS) * f_elem_bytes
    act_feat_bytes = D_ACT_IN * f_elem_bytes

    while pos < n_bytes:
        if pos + 4 > n_bytes:
            if allow_truncated:
                break
            raise ValueError(f"Truncated frame header at offset {pos}/{n_bytes} in {p}")
        (ftype,) = _FRAME_TYPE_STRUCT.unpack_from(mv, pos)
        pos += 4

        if ftype == FCT1_FRAME_WORLD:
            if pos + _WORLD_META_STRUCT.size + world_fixed_tail > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated WORLD frame header at offset {pos}/{n_bytes} in {p}")
            (
                world_epoch_id,
                turn,
                f_seat,
                map_w,
                map_h,
                wrap_x,
                n_active_meta,
                has_mem_plan,
                _w_res,
            ) = _WORLD_META_STRUCT.unpack_from(mv, pos)
            pos += _WORLD_META_STRUCT.size

            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=L_WORLD, offset=pos + L_WORLD)
            n_active_mask = int(np.count_nonzero(mask_u8))
            feat_bytes = n_active_mask * D_WORLD_IN * f_elem_bytes
            extra_mp_bytes = mem_plan_bytes if has_mem_plan != 0 else 0
            total_tail = world_fixed_tail + feat_bytes + extra_mp_bytes
            if pos + total_tail > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated WORLD payload at offset {pos}/{n_bytes} in {p}")

            if seat is not None and int(f_seat) != int(seat):
                skipped += 1
                pos += total_tail
                continue

            type_id = np.frombuffer(mv, dtype=np.uint8, count=L_WORLD, offset=pos).copy()
            pos += L_WORLD
            mask = (np.frombuffer(mv, dtype=np.uint8, count=L_WORLD, offset=pos) != 0).copy()
            pos += L_WORLD
            hex_qr = np.frombuffer(mv, dtype="<i2", count=L_WORLD * 2, offset=pos).reshape(L_WORLD, 2).copy()
            pos += _HEX_QR_BYTES
            pos += _REL_PACKED_BYTES  # 2-bit pairwise rel_id skipped for speed

            feat = np.zeros((L_WORLD, D_WORLD_IN), dtype=np.float32)
            if n_active_mask > 0:
                active_vals = np.frombuffer(
                    mv, dtype=f_dtype, count=n_active_mask * D_WORLD_IN, offset=pos
                )
                feat[mask] = active_vals.astype(np.float32, copy=False).reshape(n_active_mask, D_WORLD_IN)
                pos += feat_bytes

            mem_vec: Optional[np.ndarray] = None
            plan_vec: Optional[np.ndarray] = None
            if has_mem_plan != 0:
                mem_vec = np.frombuffer(mv, dtype=f_dtype, count=D_MEM, offset=pos).astype(np.float32).copy()
                pos += D_MEM * f_elem_bytes
                plan_vec = np.frombuffer(mv, dtype=f_dtype, count=N_PLANS, offset=pos).astype(np.float32).copy()
                pos += N_PLANS * f_elem_bytes

            wf = FCT1WorldFrame(
                world_epoch_id=int(world_epoch_id),
                turn=int(turn),
                seat=int(f_seat),
                map_w=int(map_w),
                map_h=int(map_h),
                wrap_x=bool(wrap_x != 0),
                n_active=int(n_active_meta),
                has_mem_plan=bool(has_mem_plan != 0),
                type_id=type_id,
                mask=mask,
                hex_qr=hex_qr,
                feat=feat,
                mem=mem_vec,
                plan_probs=plan_vec,
            )
            world_idx_map[(wf.seat, wf.world_epoch_id)] = len(worlds)
            worlds.append(wf)

        elif ftype == FCT1_FRAME_DECISION:
            if pos + _DEC_META_STRUCT.size + act_feat_bytes > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated DECISION header at offset {pos}/{n_bytes} in {p}")
            (
                turn,
                f_seat,
                sub_id,
                is_teacher,
                origin_code,
                num_cands,
                world_epoch_id,
                act_q,
                act_r,
                chosen_idx,
                _d_res,
                log_prob,
                value_est,
            ) = _DEC_META_STRUCT.unpack_from(mv, pos)
            pos += _DEC_META_STRUCT.size

            k = int(num_cands)
            if k > MAX_CANDS:
                raise ValueError(f"Invalid num_cands={k} > {MAX_CANDS} at offset {pos} in {p}")
            cands_bytes = k * (1 + 1 + 4 + D_CAND_IN * f_elem_bytes)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated DECISION payload at offset {pos}/{n_bytes} in {p}")

            if seat is not None and int(f_seat) != int(seat):
                skipped += 1
                pos += act_feat_bytes + cands_bytes
                continue

            act_feat = np.frombuffer(mv, dtype=f_dtype, count=D_ACT_IN, offset=pos).astype(np.float32).copy()
            pos += act_feat_bytes

            if k > 0:
                cand_verb = np.frombuffer(mv, dtype=np.uint8, count=k, offset=pos).copy()
                pos += k
                cand_ptr = np.frombuffer(mv, dtype=np.int8, count=k, offset=pos).copy()
                pos += k
                cand_rel_qr = np.frombuffer(mv, dtype="<i2", count=k * 2, offset=pos).reshape(k, 2).copy()
                pos += k * 4
                cand_feat = (
                    np.frombuffer(mv, dtype=f_dtype, count=k * D_CAND_IN, offset=pos)
                    .astype(np.float32)
                    .reshape(k, D_CAND_IN)
                    .copy()
                )
                pos += k * D_CAND_IN * f_elem_bytes
            else:
                cand_verb = np.empty((0,), dtype=np.uint8)
                cand_ptr = np.empty((0,), dtype=np.int8)
                cand_rel_qr = np.empty((0, 2), dtype=np.int16)
                cand_feat = np.empty((0, D_CAND_IN), dtype=np.float32)

            decisions.append(
                FCT1DecisionFrame(
                    turn=int(turn),
                    seat=int(f_seat),
                    sub_id=int(sub_id),
                    is_teacher=bool(is_teacher != 0),
                    origin_code=int(origin_code),
                    num_cands=k,
                    world_epoch_id=int(world_epoch_id),
                    act_qr=np.array([act_q, act_r], dtype=np.int16),
                    chosen_idx=int(chosen_idx),
                    log_prob=float(log_prob),
                    value_est=float(value_est),
                    act_feat=act_feat,
                    cand_verb=cand_verb,
                    cand_ptr=cand_ptr,
                    cand_rel_qr=cand_rel_qr,
                    cand_feat=cand_feat,
                )
            )

        elif ftype == FCT1_FRAME_OUTCOME:
            if pos + _OUTCOME_STRUCT.size > n_bytes:
                if allow_truncated:
                    break
                raise ValueError(f"Truncated OUTCOME frame at offset {pos}/{n_bytes} in {p}")
            f_seat, final_turn, final_rank, won_flag, victory_type, _o_res, real_vts = (
                _OUTCOME_STRUCT.unpack_from(mv, pos)
            )
            pos += _OUTCOME_STRUCT.size
            if seat is not None and int(f_seat) != int(seat):
                skipped += 1
                continue
            oc = FCT1OutcomeFrame(
                seat=int(f_seat),
                final_turn=int(final_turn),
                final_rank=int(final_rank),
                won_flag=bool(won_flag != 0),
                victory_type=int(victory_type),
                real_vts=float(real_vts),
            )
            outcomes.append(oc)
            outcome_map[oc.seat] = oc
        else:
            if allow_truncated:
                break
            raise ValueError(f"Unknown FCT1 frame type {ftype} at offset {pos - 4} in {p}")

    return FCT1Stream(
        header=header,
        worlds=worlds,
        decisions=decisions,
        outcomes=outcomes,
        world_index_by_seat_epoch=world_idx_map,
        outcome_by_seat=outcome_map,
        non_target_seat_frames_skipped=skipped,
    )


def write_fct1_stream(
    path: Union[str, os.PathLike[str]],
    worlds: Sequence[FCT1WorldFrame],
    decisions: Sequence[FCT1DecisionFrame],
    outcomes: Sequence[FCT1OutcomeFrame] = (),
    *,
    feat_dtype: int = CPP_FCT1_DTYPE_FP32,
) -> Path:
    """Write a byte-exact C++ FCT1Recorder stream (`.fct1` or `.fct1.gz`)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    f_dtype = np.dtype("<f2") if feat_dtype == CPP_FCT1_DTYPE_FP16 else np.dtype("<f4")
    chunks: List[bytes] = [
        _HEADER_STRUCT.pack(CPP_FCT1_MAGIC, CPP_FCT1_VERSION, D_WORLD_IN, D_CAND_IN, int(feat_dtype), 0)
    ]
    zero_rel = bytes(_REL_PACKED_BYTES)

    for w in worlds:
        mask_u8 = np.asarray(w.mask, dtype=np.uint8).reshape(L_WORLD)
        n_active = int(np.count_nonzero(mask_u8))
        has_mp = 1 if (w.has_mem_plan and w.mem is not None and w.plan_probs is not None) else 0
        chunks.append(_FRAME_TYPE_STRUCT.pack(FCT1_FRAME_WORLD))
        chunks.append(
            _WORLD_META_STRUCT.pack(
                int(w.world_epoch_id),
                int(w.turn),
                int(w.seat),
                int(w.map_w),
                int(w.map_h),
                1 if w.wrap_x else 0,
                n_active,
                has_mp,
                0,
            )
        )
        chunks.append(np.asarray(w.type_id, dtype=np.uint8).reshape(L_WORLD).tobytes())
        chunks.append(mask_u8.tobytes())
        chunks.append(np.asarray(w.hex_qr, dtype="<i2").reshape(L_WORLD, 2).tobytes())
        chunks.append(zero_rel)
        if n_active > 0:
            active_f = np.asarray(w.feat, dtype=np.float32).reshape(L_WORLD, D_WORLD_IN)[mask_u8 != 0]
            chunks.append(active_f.astype(f_dtype).tobytes())
        if has_mp:
            chunks.append(np.asarray(w.mem, dtype=f_dtype).reshape(D_MEM).tobytes())
            chunks.append(np.asarray(w.plan_probs, dtype=f_dtype).reshape(N_PLANS).tobytes())

    for d in decisions:
        k = int(d.num_cands)
        chunks.append(_FRAME_TYPE_STRUCT.pack(FCT1_FRAME_DECISION))
        chunks.append(
            _DEC_META_STRUCT.pack(
                int(d.turn),
                int(d.seat),
                int(d.sub_id),
                1 if d.is_teacher else 0,
                int(d.origin_code),
                k,
                int(d.world_epoch_id),
                int(d.act_qr[0]),
                int(d.act_qr[1]),
                int(d.chosen_idx),
                0,
                float(d.log_prob),
                float(d.value_est),
            )
        )
        chunks.append(np.asarray(d.act_feat, dtype=f_dtype).reshape(D_ACT_IN).tobytes())
        if k > 0:
            chunks.append(np.asarray(d.cand_verb, dtype=np.uint8).reshape(k).tobytes())
            chunks.append(np.asarray(d.cand_ptr, dtype=np.int8).reshape(k).tobytes())
            chunks.append(np.asarray(d.cand_rel_qr, dtype="<i2").reshape(k, 2).tobytes())
            chunks.append(np.asarray(d.cand_feat, dtype=f_dtype).reshape(k, D_CAND_IN).tobytes())

    for oc in outcomes:
        chunks.append(_FRAME_TYPE_STRUCT.pack(FCT1_FRAME_OUTCOME))
        chunks.append(
            _OUTCOME_STRUCT.pack(
                int(oc.seat),
                int(oc.final_turn),
                int(oc.final_rank),
                1 if oc.won_flag else 0,
                int(oc.victory_type),
                0,
                float(oc.real_vts),
            )
        )

    payload = b"".join(chunks)
    if str(p).endswith(".gz"):
        with gzip.open(p, "wb") as fp:
            fp.write(payload)
    else:
        p.write_bytes(payload)
    return p


# ============================================================================
# Action Labelers & Semantic Decoders (Strict FoW, Canonical Verbs/Features)
# ============================================================================

def _is_prod_wonder(verb: int, feat: np.ndarray) -> bool:
    return verb == VERB_PROD_CONSTRUCT and float(feat[12]) > 0.75


def _is_prod_apollo(verb: int, feat: np.ndarray) -> bool:
    return verb == VERB_PROD_CREATE and float(feat[12]) > 0.75


def _is_prod_ss_part(verb: int, feat: np.ndarray) -> bool:
    return verb == VERB_PROD_TRAIN and float(feat[12]) > 0.75


def _is_prod_defensive(verb: int, feat: np.ndarray) -> bool:
    # Combat unit (verb 4, feat[9] > 0.5) or Walls/Castle defense building (verb 5, feat[3]>0.65 or feat[4]>=0.45)
    if verb == VERB_PROD_TRAIN and float(feat[9]) > 0.5 and float(feat[12]) <= 0.75:
        return True
    if verb == VERB_PROD_CONSTRUCT and float(feat[12]) <= 0.75 and (
        float(feat[3]) > 0.65 or float(feat[4]) >= 0.45
    ):
        return True
    return False


def _is_purchase_defensive(verb: int, feat: np.ndarray) -> bool:
    return verb in (VERB_PURCHASE_UNIT, VERB_PURCHASE_BUILDING)


def _is_unit_defensive_move(verb: int, feat: np.ndarray) -> bool:
    return verb in VERB_UNIT_ATTACK or verb in (VERB_UNIT_MOVE, VERB_UNIT_FORTIFY)


def _is_gp_true_ss_delivery(verb: int, feat: np.ndarray) -> bool:
    """Fixed exact SS part delivery definition (excludes Wonder hurry & SS move steps!)."""
    f0 = float(feat[0])
    f2 = float(feat[2])
    f12 = float(feat[12])
    return verb == VERB_GP_ACTIVE and f12 > 0.75 and (3.9 <= f0 <= 4.15) and (2.9 <= f2 <= 3.15)


def describe_candidate_action(sub_id: int, verb: int, feat: np.ndarray) -> str:
    """Human-readable label for a canonical FCT1 candidate `(sub_id, verb, feat)`."""
    if sub_id == SUB_CITY_PRODUCTION:
        if _is_prod_apollo(verb, feat):
            return "BUILD_APOLLO_PROGRAM"
        if _is_prod_ss_part(verb, feat):
            return "BUILD_SS_PART"
        if _is_prod_wonder(verb, feat):
            return "BUILD_WORLD_WONDER"
        if verb == VERB_PROD_TRAIN and float(feat[8]) > 0.75:
            return "TRAIN_SETTLER"
        if verb == VERB_PROD_TRAIN and float(feat[9]) > 0.5:
            return "TRAIN_COMBAT_DEFENDER"
        if verb == VERB_PROD_CONSTRUCT and (float(feat[3]) > 0.65 or float(feat[4]) >= 0.45):
            return "CONSTRUCT_DEFENSE_BLDG"
        if verb == VERB_PROD_CONSTRUCT and float(feat[8]) > 0.75:
            return "CONSTRUCT_SCIENCE_BLDG"
        if verb == VERB_PROD_MAINTAIN:
            return "MAINTAIN_PROCESS"
        return f"PROD_VERB_{verb}"

    if sub_id == SUB_CITY_PURCHASE:
        if verb == VERB_PURCHASE_HOLD:
            return "PURCHASE_HOLD"
        if verb == VERB_PURCHASE_UNIT:
            return "PURCHASE_DEFENDER_UNIT"
        if verb == VERB_PURCHASE_BUILDING:
            return "PURCHASE_DEFENSE_BLDG"
        if verb == VERB_PURCHASE_PLOT:
            return "PURCHASE_PLOT"
        return f"PURCHASE_VERB_{verb}"

    if sub_id == SUB_CITY_COMBAT:
        if verb == VERB_CITY_COMBAT_HOLD:
            return "CITY_HOLD_FIRE"
        if verb == 18:
            return "CITY_LETHAL_BOMBARD"
        if verb == 19:
            return "CITY_PRIORITY_BOMBARD"
        if verb == 17:
            return "CITY_BOMBARD"
        return f"CITY_COMBAT_VERB_{verb}"

    if sub_id == SUB_UNIT_ORDER:
        if verb == 44:
            return "UNIT_RANGED_ATTACK"
        if verb == 45:
            return "UNIT_AIR_STRIKE"
        if verb == 46:
            return "UNIT_MELEE_ATTACK"
        if verb == 47:
            return "UNIT_PILLAGE"
        if verb == VERB_UNIT_MOVE:
            return "UNIT_MOVE"
        if verb == VERB_UNIT_HEAL:
            return "UNIT_HEAL"
        if verb == VERB_UNIT_FORTIFY:
            return "UNIT_FORTIFY"
        if verb == VERB_UNIT_SKIP:
            return "UNIT_SKIP"
        if verb == 3:
            return "UNIT_PROMOTE_OR_UPGRADE"
        return f"UNIT_VERB_{verb}"

    if sub_id == SUB_MILITARY_OP:
        if verb == VERB_MIL_OP_WITHDRAW:
            return "MIL_OP_WITHDRAW"
        if verb == VERB_MIL_OP_NONE:
            return "MIL_OP_NONE"
        return f"MIL_OP_ACTIVE_{verb}"

    if sub_id == SUB_CITY_CITIZENS:
        if float(feat[13]) > 0.5:
            return "STAFF_SPECIALIST"
        return f"CITIZEN_WORK_VERB_{verb}"

    if sub_id == SUB_DIPLOMACY_PROACTIVE:
        if verb == VERB_DIPLO_WAIT_REJECT:
            return "DIPLO_WAIT_OR_REJECT"
        if verb == VERB_DIPLO_PEACE_ACCEPT:
            return "DIPLO_PEACE_OR_ACCEPT"
        if verb == VERB_DIPLO_HOSTILE:
            return "DIPLO_HOSTILE"
        if verb == VERB_DIPLO_COOP_TRADE:
            return "DIPLO_COOP_OR_TRADE"
        return f"DIPLO_VERB_{verb}"

    if sub_id == SUB_GREAT_PEOPLE:
        if _is_gp_true_ss_delivery(verb, feat):
            return "GP_DELIVER_SS_PART"
        if verb == VERB_GP_ACTIVE:
            return "GP_ACTIVE_ABILITY"
        if verb == VERB_GP_BUILD_IMP:
            return "GP_BUILD_IMPROVEMENT"
        if verb == VERB_GP_MOVE:
            return "GP_MOVE"
        if verb == VERB_GP_SKIP:
            return "GP_SKIP"
        return f"GP_VERB_{verb}"

    return f"{SUBSYSTEM_NAMES.get(sub_id, f'SUB_{sub_id}')}_V{verb}"


def classify_civ_trait_profile(world: Optional[FCT1WorldFrame], explicit_civ: str = "") -> str:
    """Classify civilization specialist profile from `SLOT_CIV_TRAIT` (or explicit civ name)."""
    if explicit_civ:
        up = explicit_civ.strip().upper()
        if "KOREA" in up:
            return "Korea (SLOT_CIV_TRAIT spec_sci)"
        if "BABYLON" in up:
            return "Babylon (SLOT_CIV_TRAIT gs_rate)"
        return explicit_civ.strip()

    if world is None or not bool(world.mask[SLOT_CIV_TRAIT]):
        return "unknown_civ_trait"
    tf = world.feat[SLOT_CIV_TRAIT]
    if float(tf[CIV_TRAIT_SPEC_SCI_IDX]) > 0.5:
        return "spec_sci_bonus (e.g. Korea)"
    if float(tf[CIV_TRAIT_GS_RATE_IDX]) > 0.25:
        return "gs_rate_bonus (e.g. Babylon)"
    if float(tf[CIV_TRAIT_GP_RATE_IDX]) > 0.25:
        return "gp_rate_bonus"
    if float(tf[CIV_TRAIT_WONDER_MOD_IDX]) > 0.25:
        return "wonder_prod_bonus (e.g. Egypt)"
    if float(tf[CIV_TRAIT_FREE_POLICY_IDX]) > 0.5:
        return "free_policy_era (e.g. Poland)"
    return "standard_civ"


# ============================================================================
# File & Artifact Loaders (eval_games.jsonl, override_trace.jsonl, CF outputs)
# ============================================================================

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        return list(csv.DictReader(fh))


def _find_first_file(directory: Path, patterns: Sequence[str]) -> Optional[Path]:
    if not directory.is_dir():
        return None
    for pat in patterns:
        matches = sorted(directory.glob(pat))
        if matches:
            return matches[0]
    return None


def _resolve_maybe_relative(base_dir: Path, raw_path: Any) -> Optional[Path]:
    if not raw_path:
        return None
    p = Path(str(raw_path))
    if p.is_file() or p.is_dir():
        return p
    rel = base_dir / p
    if rel.is_file() or rel.is_dir():
        return rel
    return None


def discover_game_artifacts(
    eval_dir: Path,
    game_row: Mapping[str, Any],
) -> Dict[str, Optional[Path]]:
    """Locate `.fct1`/`.fct1.gz`, `override_trace.jsonl`, `summary.csv`, `events.csv`, `.Civ5Save`."""
    artifacts: Dict[str, Optional[Path]] = {
        "game_dir": None,
        "fct1_path": None,
        "override_trace_path": None,
        "summary_csv_path": None,
        "events_csv_path": None,
        "save_path": None,
    }

    # 1. Explicit fields on eval_games.jsonl row
    gdir = _resolve_maybe_relative(eval_dir, game_row.get("game_dir") or game_row.get("replay_dir"))
    artifacts["fct1_path"] = _resolve_maybe_relative(eval_dir, game_row.get("fct1_path"))
    artifacts["override_trace_path"] = _resolve_maybe_relative(
        eval_dir, game_row.get("override_trace_path") or game_row.get("trace_path")
    )
    artifacts["summary_csv_path"] = _resolve_maybe_relative(eval_dir, game_row.get("summary_csv"))
    artifacts["events_csv_path"] = _resolve_maybe_relative(eval_dir, game_row.get("events_csv"))
    artifacts["save_path"] = _resolve_maybe_relative(eval_dir, game_row.get("save_path"))

    # 2. Match subdirectory inside eval_dir by seed / save_id / difficulty
    seed = game_row.get("seed", game_row.get("map_seed"))
    diff = normalize_difficulty(game_row.get("difficulty", ""))
    save_id = str(game_row.get("save_id", "") or "")

    candidate_dirs: List[Path] = []
    if gdir is not None and gdir.is_dir():
        candidate_dirs.append(gdir)
    if artifacts["fct1_path"] is not None:
        candidate_dirs.append(artifacts["fct1_path"].parent)

    if eval_dir.is_dir():
        # Direct subdirs matching save_id or seed
        seed_str = str(seed) if seed not in (None, "") else ""
        matched_dirs: List[Tuple[int, Path]] = []
        for sub in sorted(eval_dir.iterdir()):
            if not sub.is_dir():
                continue
            name_low = sub.name.lower()
            score = 0
            if save_id and save_id.lower() in name_low:
                score += 10
            if seed_str and seed_str in name_low:
                score += 5
                if diff != "unknown" and diff in name_low:
                    score += 3
            if score > 0:
                matched_dirs.append((score, sub))
        matched_dirs.sort(key=lambda x: (-x[0], x[1].name))
        for _, d in matched_dirs:
            candidate_dirs.append(d)
        # Also allow flat eval_dir when only 1 game or direct files exist
        candidate_dirs.append(eval_dir)

    seen_dirs: set[Path] = set()
    for d in candidate_dirs:
        if d in seen_dirs or not d.is_dir():
            continue
        seen_dirs.add(d)
        if artifacts["game_dir"] is None and d != eval_dir:
            artifacts["game_dir"] = d
        if artifacts["fct1_path"] is None:
            artifacts["fct1_path"] = _find_first_file(d, ("g.fct1", "g.fct1.gz", "*.fct1", "*.fct1.gz"))
        if artifacts["override_trace_path"] is None:
            artifacts["override_trace_path"] = _find_first_file(
                d, ("override_trace.jsonl", "*override*.jsonl")
            )
        if artifacts["summary_csv_path"] is None:
            artifacts["summary_csv_path"] = _find_first_file(d, ("summary.csv",))
        if artifacts["events_csv_path"] is None:
            artifacts["events_csv_path"] = _find_first_file(d, ("events.csv",))
        if artifacts["save_path"] is None:
            artifacts["save_path"] = _find_first_file(d, ("*.Civ5Save", "*.civ5save"))

    if artifacts["game_dir"] is None:
        if artifacts["fct1_path"] is not None:
            artifacts["game_dir"] = artifacts["fct1_path"].parent
        else:
            artifacts["game_dir"] = eval_dir
    return artifacts


def load_eval_directory(
    eval_dir: Path,
    *,
    difficulty_filter: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load all games (and any global override traces) from an eval / save-replay directory.

    Supports both:
      - `eval_games.jsonl` inside `eval_dir`
      - Save-replay directories containing per-game subdirs (`*.fct1`/`*.fct1.gz`,
        `override_trace.jsonl`, `game_meta.json`, `summary.csv`) even without `eval_games.jsonl`.
    """
    eval_games_path = eval_dir / "eval_games.jsonl"
    raw_games: List[Dict[str, Any]] = []
    if eval_games_path.is_file():
        raw_games = load_jsonl(eval_games_path)
    else:
        # Auto-discover game dirs containing .fct1/.fct1.gz or game_meta.json
        fct1_files = sorted(list(eval_dir.rglob("*.fct1")) + list(eval_dir.rglob("*.fct1.gz")))
        seen_parents: set[Path] = set()
        for fpath in fct1_files:
            parent = fpath.parent
            if parent in seen_parents:
                continue
            seen_parents.add(parent)
            meta_p = parent / "game_meta.json"
            meta: Dict[str, Any] = {}
            if meta_p.is_file():
                try:
                    loaded = json.loads(meta_p.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        meta = loaded
                except json.JSONDecodeError:
                    pass
            if "seed" not in meta:
                m = _SEED_IN_NAME_RE.search(parent.name + "_" + fpath.name)
                if m:
                    meta["seed"] = int(m.group(1))
            if "difficulty" not in meta:
                low_name = (parent.name + "_" + fpath.name).lower()
                for cand_diff in ("deity", "immortal", "emperor", "king", "prince"):
                    if cand_diff in low_name:
                        meta["difficulty"] = cand_diff
                        break
            meta.setdefault("difficulty", "unknown")
            meta.setdefault("map", "unknown")
            meta.setdefault("seat", 0)
            meta["fct1_path"] = str(fpath)
            meta["game_dir"] = str(parent)
            raw_games.append(meta)

    diff_norm = normalize_difficulty(difficulty_filter) if difficulty_filter and difficulty_filter.lower() != "all" else None
    filtered: List[Dict[str, Any]] = []
    for g in raw_games:
        if int(g.get("rc", 0) or 0) != 0:
            continue
        gd = normalize_difficulty(g.get("difficulty", "unknown"))
        if diff_norm is not None and gd != diff_norm:
            continue
        row = dict(g)
        row["difficulty"] = gd
        filtered.append(row)

    global_traces: List[Dict[str, Any]] = []
    top_trace = eval_dir / "override_trace.jsonl"
    if top_trace.is_file():
        global_traces = load_jsonl(top_trace)
    return filtered, global_traces


def load_cf_directory(cf_dir: Optional[Path]) -> Dict[str, Any]:
    """Load matched counterfactual branch outputs from `fc_cf_engine.py` output directory."""
    out: Dict[str, Any] = {
        "branches": [],
        "summary": {},
        "manifest": {},
        "cf_dir": str(cf_dir) if cf_dir is not None else None,
    }
    if cf_dir is None or not cf_dir.exists():
        return out

    branches_path = cf_dir / "cf_branches.jsonl"
    if branches_path.is_file():
        out["branches"] = load_jsonl(branches_path)
    else:
        for jp in sorted(cf_dir.glob("*branches*.jsonl")):
            out["branches"].extend(load_jsonl(jp))

    summary_path = cf_dir / "cf_summary.json"
    if summary_path.is_file():
        try:
            out["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    manifest_path = cf_dir / "cf_manifest_resolved.json"
    if manifest_path.is_file():
        try:
            out["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    return out


# ============================================================================
# Entry 1: Earliest Visible Warning (Strict Fog-of-War, Seat 0 Only)
# ============================================================================

def _extract_world_turn_snapshot(world: FCT1WorldFrame) -> Dict[str, Any]:
    """Extract strict Seat-0 FoW metrics from one FCT1WorldFrame."""
    ef = world.feat[SLOT_EMP]
    science_pt = _inv_log1p_norm(float(ef[EF_SCIENCE_LOG]), 6.0)
    gold_treasury = _inv_log1p_norm(float(ef[EF_GOLD_LOG]), 8.0)
    net_gpt = float(ef[EF_GPT_NORM]) * 100.0
    at_war_cnt = int(round(float(ef[EF_AT_WAR_COUNT]) * 4.0))
    num_cities = int(round(_inv_log1p_norm(float(ef[EF_CITIES_LOG]), 3.0)))
    total_pop = int(round(_inv_log1p_norm(float(ef[EF_POP_LOG]), 5.0)))

    cap_hp: Optional[float] = None
    cap_dmg_last: float = 0.0
    cap_garrisoned: bool = False
    cap_food: float = 0.0
    any_own_city_damaged = False
    min_own_city_hp: Optional[float] = None
    own_cities_present = 0

    for slot in range(SLOT_OWN_CITY_START, SLOT_OWN_CITY_START + COUNT_OWN_CITY):
        if not bool(world.mask[slot]):
            continue
        own_cities_present += 1
        cf = world.feat[slot]
        hp = float(cf[7])
        dmg_lt = float(cf[17])
        if min_own_city_hp is None or hp < min_own_city_hp:
            min_own_city_hp = hp
        if hp < 0.995 or dmg_lt > 0.005:
            any_own_city_damaged = True
        if float(cf[11]) > 0.5:  # isCapital
            cap_hp = hp
            cap_dmg_last = dmg_lt
            cap_garrisoned = bool(float(cf[18]) > 0.5)
            cap_food = _inv_log1p_norm(float(cf[1]), 4.0)

    defenders_total = 0
    defenders_near_cap = 0
    for slot in range(SLOT_OWN_UNIT_START, SLOT_OWN_UNIT_START + COUNT_OWN_UNIT):
        if not bool(world.mask[slot]):
            continue
        uf = world.feat[slot]
        if float(uf[0]) > 0.5:  # IsCombatUnit
            defenders_total += 1
            dist_cap = float(uf[14]) * 30.0
            if dist_cap <= 6.0:
                defenders_near_cap += 1

    vis_enemy_combat_near = 0
    vis_enemy_at_war_near = 0
    vis_major_border_stack = 0
    min_enemy_dist: Optional[float] = None
    for slot in range(SLOT_ENEMY_UNIT_START, SLOT_ENEMY_UNIT_START + COUNT_ENEMY_UNIT):
        if not bool(world.mask[slot]):
            continue
        ef_u = world.feat[slot]
        is_barb = float(ef_u[0]) > 0.5
        at_war = float(ef_u[1]) > 0.5
        is_combat = float(ef_u[2]) > 0.5
        dist_own = float(ef_u[7]) * 25.0
        if is_combat:
            if min_enemy_dist is None or dist_own < min_enemy_dist:
                min_enemy_dist = dist_own
            if dist_own <= 8.0:
                vis_enemy_combat_near += 1
            if at_war and dist_own <= 8.0:
                vis_enemy_at_war_near += 1
            if (not is_barb) and dist_own <= 6.0:
                vis_major_border_stack += 1

    max_rival_mil_tier = 0.0
    rival_vic_threats: List[str] = []
    max_rival_ss_parts = 0
    max_rival_wc_ratio = 0.0
    max_rival_inf = 0.0
    max_rival_extra_caps = 0.0
    dof_count = 0
    denounced_count = 0
    neutral_count = 0
    at_war_opps = 0

    for slot in range(SLOT_OPP_START, SLOT_OPP_START + COUNT_OPP):
        if not bool(world.mask[slot]):
            continue
        of = world.feat[slot]
        if float(of[1]) > 0.5:
            at_war_opps += 1
        mil_t = float(of[5])
        if mil_t > max_rival_mil_tier:
            max_rival_mil_tier = mil_t
        rel = float(of[16])
        if rel > 0.5:
            dof_count += 1
        elif rel < -0.5:
            denounced_count += 1
        else:
            neutral_count += 1
        ss_p = int(round(float(of[12]) * 6.0))
        if ss_p > max_rival_ss_parts:
            max_rival_ss_parts = ss_p
        if float(of[14]) > max_rival_inf:
            max_rival_inf = float(of[14])
        if float(of[15]) > max_rival_wc_ratio:
            max_rival_wc_ratio = float(of[15])
        if float(of[19]) > max_rival_extra_caps:
            max_rival_extra_caps = float(of[19])
        if float(of[18]) > 0.5 or ss_p >= 2 or float(of[14]) >= 0.60 or float(of[15]) >= 0.70:
            if ss_p >= 2 or float(of[13]) > 0.5:
                rival_vic_threats.append("space")
            if float(of[14]) >= 0.60:
                rival_vic_threats.append("cultural")
            if float(of[15]) >= 0.70:
                rival_vic_threats.append("diplomatic")
            if float(of[19]) > 0.25:
                rival_vic_threats.append("domination")

    pivotal_cs_gaps: List[float] = []
    for slot in range(SLOT_CS_START, SLOT_CS_START + COUNT_CS):
        if not bool(world.mask[slot]):
            continue
        csf = world.feat[slot]
        if float(csf[7]) > 0.5:
            pivotal_cs_gaps.append(float(csf[9]) * 100.0)

    return {
        "turn": int(world.turn),
        "science_pt": round(science_pt, 2),
        "gold_treasury": round(gold_treasury, 1),
        "net_gpt": round(net_gpt, 1),
        "at_war_cnt": at_war_cnt,
        "num_cities": max(num_cities, own_cities_present),
        "total_pop": total_pop,
        "cap_hp": round(cap_hp, 3) if cap_hp is not None else None,
        "cap_dmg_last": round(cap_dmg_last, 3),
        "cap_garrisoned": cap_garrisoned,
        "cap_food": round(cap_food, 2),
        "min_own_city_hp": round(min_own_city_hp, 3) if min_own_city_hp is not None else None,
        "any_own_city_damaged": any_own_city_damaged,
        "defenders_total": defenders_total,
        "defenders_near_cap": defenders_near_cap,
        "vis_enemy_combat_near": vis_enemy_combat_near,
        "vis_enemy_at_war_near": vis_enemy_at_war_near,
        "vis_major_border_stack": vis_major_border_stack,
        "min_enemy_dist": round(min_enemy_dist, 1) if min_enemy_dist is not None else None,
        "max_rival_mil_tier": round(max_rival_mil_tier, 2),
        "dof_count": dof_count,
        "denounced_count": denounced_count,
        "neutral_count": neutral_count,
        "at_war_opps": at_war_opps,
        "max_rival_ss_parts": max_rival_ss_parts,
        "max_rival_wc_ratio": round(max_rival_wc_ratio, 3),
        "max_rival_inf": round(max_rival_inf, 3),
        "max_rival_extra_caps": round(max_rival_extra_caps, 3),
        "rival_vic_threats": sorted(set(rival_vic_threats)),
        "pivotal_cs_gaps": pivotal_cs_gaps,
    }


def _classify_city_outcome(
    game_row: Mapping[str, Any],
    stream: Optional[FCT1Stream],
    events_rows: Sequence[Mapping[str, str]],
) -> str:
    cap_lost = bool(game_row.get("cap_lost", False))
    snaps = game_row.get("snapshots") if isinstance(game_row.get("snapshots"), Mapping) else {}
    term = snaps.get("terminal") if isinstance(snaps.get("terminal"), Mapping) else {}
    alive_end = bool(term.get("alive", game_row.get("alive_end", True)))
    cities_lost = int(game_row.get("cities_lost", 0) or 0)
    rival_win = bool(game_row.get("rival_win", False))
    vtype = str(game_row.get("victory_type", "NONE") or "NONE").upper()

    # Check FCT1 outcome / final world frame if game_row was minimal
    if stream is not None and stream.worlds:
        last_w = max(stream.worlds, key=lambda w: w.turn)
        has_cap_at_end = any(
            bool(last_w.mask[s]) and float(last_w.feat[s, 11]) > 0.5
            for s in range(SLOT_OWN_CITY_START, SLOT_OWN_CITY_START + COUNT_OWN_CITY)
        )
        had_cap_earlier = any(
            any(
                bool(w.mask[s]) and float(w.feat[s, 11]) > 0.5
                for s in range(SLOT_OWN_CITY_START, SLOT_OWN_CITY_START + COUNT_OWN_CITY)
            )
            for w in stream.worlds
        )
        if had_cap_earlier and not has_cap_at_end:
            cap_lost = True
        oc = stream.outcome_by_seat.get(0)
        if oc is not None and vtype in ("NONE", ""):
            vtype = VICTORY_ID_TO_NAME.get(oc.victory_type, f"VT_{oc.victory_type}")

    for ev in events_rows:
        et = str(ev.get("event", ev.get("type", ""))).lower()
        if "capital" in et and ("lost" in et or "captured" in et):
            cap_lost = True
        if "eliminated" in et and str(ev.get("seat", ev.get("player", "0"))) == "0":
            alive_end = False

    if not alive_end:
        return "eliminated (capital_captured)" if cap_lost else "eliminated"
    if cap_lost:
        return "capital_captured"
    if cities_lost > 0:
        return f"city_lost_survived (lost={cities_lost})"
    if rival_win and vtype not in ("TIME", "NONE", "CUTOFF", "HARNESS_CUTOFF"):
        return f"rival_victory ({vtype})"
    if vtype in ("TIME", "CUTOFF", "HARNESS_CUTOFF"):
        return f"time_or_cutoff_loss ({vtype})"
    return f"loss ({game_row.get('loss_cause', vtype)})"


def extract_earliest_visible_warning(
    *,
    stream: Optional[FCT1Stream],
    override_traces: Sequence[Mapping[str, Any]],
    game_row: Mapping[str, Any],
    events_rows: Sequence[Mapping[str, str]] = (),
    seat: int = 0,
) -> Dict[str, Any]:
    """Entry 1: Strict Fog-of-War Earliest Visible Warning from Seat-0 records only."""
    seat_traces = [
        dict(r) for r in override_traces
        if int(r.get("seat", seat) if r.get("seat") is not None else seat) == seat
    ]
    non_seat_traces_ignored = len(override_traces) - len(seat_traces)

    # Index Seat-0 world snapshots by turn
    snaps_by_turn: Dict[int, Dict[str, Any]] = {}
    if stream is not None:
        for w in stream.worlds:
            if w.seat != seat:
                continue
            snaps_by_turn[int(w.turn)] = _extract_world_turn_snapshot(w)

    # Collect per-turn FoW threat signals
    threat_signals_by_turn: Dict[int, List[str]] = collections.defaultdict(list)
    first_attack_or_damage_turn: Optional[int] = None

    for t in sorted(snaps_by_turn.keys()):
        sn = snaps_by_turn[t]
        if sn["vis_enemy_at_war_near"] > 0:
            threat_signals_by_turn[t].append(
                f"visible_war_enemy_units={sn['vis_enemy_at_war_near']} (min_dist={sn['min_enemy_dist']})"
            )
        if sn["vis_major_border_stack"] > 0:
            threat_signals_by_turn[t].append(
                f"visible_major_border_stack={sn['vis_major_border_stack']} (min_dist={sn['min_enemy_dist']})"
            )
        if sn["any_own_city_damaged"]:
            threat_signals_by_turn[t].append(
                f"own_city_damaged (cap_hp={sn['cap_hp']}, dmg_last={sn['cap_dmg_last']})"
            )
            if first_attack_or_damage_turn is None:
                first_attack_or_damage_turn = t

    seat_decisions: List[FCT1DecisionFrame] = []
    if stream is not None:
        seat_decisions = [d for d in stream.decisions if d.seat == seat]

    for d in seat_decisions:
        t = int(d.turn)
        if d.num_cands <= 0:
            continue
        if d.sub_id in (SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE):
            if float(np.max(d.cand_feat[:, 15])) > 0.2:
                threat_signals_by_turn[t].append(
                    f"{SUBSYSTEM_NAMES[d.sub_id]}_threat_flag={float(np.max(d.cand_feat[:, 15])):.2f}"
                )
        elif d.sub_id == SUB_CITY_COMBAT:
            if bool(np.any(np.isin(d.cand_verb, VERB_CITY_COMBAT_FIRE))):
                threat_signals_by_turn[t].append("SUB_CITY_COMBAT_enemy_in_range")
                if first_attack_or_damage_turn is None:
                    first_attack_or_damage_turn = t

    first_visible_threat_turn: Optional[int] = (
        min(threat_signals_by_turn.keys()) if threat_signals_by_turn else None
    )

    # Determine loss turn
    loss_turn = int(game_row.get("end_turn", 0) or 0)
    if stream is not None:
        oc = stream.outcome_by_seat.get(seat)
        if oc is not None and oc.final_turn > 0:
            loss_turn = max(loss_turn, int(oc.final_turn))
        elif stream.worlds:
            loss_turn = max(loss_turn, max(int(w.turn) for w in stream.worlds))

    # Check if capital was lost before end_turn
    cap_lost_turn: Optional[int] = None
    if stream is not None and snaps_by_turn:
        saw_cap = False
        for t in sorted(snaps_by_turn.keys()):
            if snaps_by_turn[t]["cap_hp"] is not None:
                saw_cap = True
            elif saw_cap and cap_lost_turn is None:
                cap_lost_turn = t
    for ev in events_rows:
        et = str(ev.get("event", ev.get("type", ""))).lower()
        if "capital" in et and ("lost" in et or "captured" in et):
            try:
                cap_lost_turn = int(float(ev.get("turn", loss_turn)))
            except (TypeError, ValueError):
                pass
    effective_loss_turn = cap_lost_turn if cap_lost_turn is not None else loss_turn

    turns_until_attack_or_loss: Optional[int] = None
    turns_until_loss: Optional[int] = None
    if first_visible_threat_turn is not None:
        target_event_turn = (
            first_attack_or_damage_turn
            if (first_attack_or_damage_turn is not None and first_attack_or_damage_turn >= first_visible_threat_turn)
            else effective_loss_turn
        )
        if target_event_turn > 0:
            turns_until_attack_or_loss = max(0, int(target_event_turn - first_visible_threat_turn))
        if effective_loss_turn > 0:
            turns_until_loss = max(0, int(effective_loss_turn - first_visible_threat_turn))

    # Defenders available at first visible warning
    defenders_available = 0
    defenders_near_capital = 0
    if first_visible_threat_turn is not None and snaps_by_turn:
        # Closest snapshot at or before first_visible_threat_turn, else at first_visible_threat_turn
        cand_turns = [t for t in snaps_by_turn if t <= first_visible_threat_turn]
        ref_t = max(cand_turns) if cand_turns else min(snaps_by_turn.keys())
        defenders_available = int(snaps_by_turn[ref_t]["defenders_total"])
        defenders_near_capital = int(snaps_by_turn[ref_t]["defenders_near_cap"])

    # Threat window: [first_visible_threat_turn, min(effective_loss_turn, first_visible_threat_turn + 20)]
    win_lo = first_visible_threat_turn if first_visible_threat_turn is not None else 0
    win_hi = (
        min(effective_loss_turn, win_lo + 20)
        if (first_visible_threat_turn is not None and effective_loss_turn > 0)
        else (win_lo + 20 if first_visible_threat_turn is not None else max(effective_loss_turn, 999))
    )

    defensive_moves_legal = 0
    defensive_moves_offered_in_stream = 0
    defensive_moves_chosen = 0
    built_wonder_while_threatened = False
    stayed_put_or_skipped = False
    actual_actions: List[Dict[str, Any]] = []

    for d in seat_decisions:
        t = int(d.turn)
        if d.sub_id not in DEFENSE_SUBSYSTEMS or d.num_cands <= 0:
            continue
        if first_visible_threat_turn is not None and not (win_lo <= t <= win_hi):
            continue

        # Count legal defensive options in this decision
        n_def_here = 0
        for j in range(d.num_cands):
            v = int(d.cand_verb[j])
            f = d.cand_feat[j]
            if d.sub_id == SUB_CITY_PRODUCTION and _is_prod_defensive(v, f):
                n_def_here += 1
            elif d.sub_id == SUB_CITY_PURCHASE and _is_purchase_defensive(v, f):
                n_def_here += 1
            elif d.sub_id == SUB_CITY_COMBAT and v in VERB_CITY_COMBAT_FIRE:
                n_def_here += 1
            elif d.sub_id == SUB_UNIT_ORDER and _is_unit_defensive_move(v, f):
                n_def_here += 1
            elif d.sub_id == SUB_MILITARY_OP and v in VERB_MIL_OP_ACTIVE:
                n_def_here += 1
        if n_def_here > 0:
            defensive_moves_offered_in_stream += n_def_here
            defensive_moves_legal += n_def_here

        ch = int(d.chosen_idx)
        if 0 <= ch < d.num_cands:
            ch_v = int(d.cand_verb[ch])
            ch_f = d.cand_feat[ch]
            label = describe_candidate_action(d.sub_id, ch_v, ch_f)
            is_def_pick = (
                (d.sub_id == SUB_CITY_PRODUCTION and _is_prod_defensive(ch_v, ch_f))
                or (d.sub_id == SUB_CITY_PURCHASE and _is_purchase_defensive(ch_v, ch_f))
                or (d.sub_id == SUB_CITY_COMBAT and ch_v in VERB_CITY_COMBAT_FIRE)
                or (d.sub_id == SUB_UNIT_ORDER and _is_unit_defensive_move(ch_v, ch_f))
                or (d.sub_id == SUB_MILITARY_OP and ch_v in VERB_MIL_OP_ACTIVE)
            )
            if is_def_pick:
                defensive_moves_chosen += 1
            if d.sub_id == SUB_CITY_PRODUCTION and _is_prod_wonder(ch_v, ch_f):
                built_wonder_while_threatened = True
            if (
                (d.sub_id == SUB_UNIT_ORDER and ch_v in (VERB_UNIT_SKIP, VERB_UNIT_HEAL))
                or (d.sub_id == SUB_CITY_COMBAT and ch_v == VERB_CITY_COMBAT_HOLD and n_def_here > 0)
                or (d.sub_id == SUB_MILITARY_OP and ch_v in (VERB_MIL_OP_NONE, VERB_MIL_OP_WITHDRAW))
            ):
                stayed_put_or_skipped = True
            actual_actions.append(
                {
                    "turn": t,
                    "sub_id": int(d.sub_id),
                    "subsystem": SUBSYSTEM_NAMES.get(d.sub_id, f"SUB_{d.sub_id}"),
                    "verb": ch_v,
                    "action": label,
                    "is_defensive": bool(is_def_pick),
                    "defensive_options_legal": int(n_def_here),
                }
            )

    # Check override_trace.jsonl for K>64 truncation & EmergencyInterruptFilter pruning
    pruned_by_k64 = 0
    pruned_by_emergency = 0
    other_discards = 0
    pruning_events: List[Dict[str, Any]] = []

    for ov in seat_traces:
        t = int(ov.get("turn", 0) or 0)
        sid = normalize_sub_id(ov.get("sub_id", ov.get("subsystem", -1)))
        if sid not in DEFENSE_SUBSYSTEMS:
            continue
        if first_visible_threat_turn is not None and not (win_lo <= t <= win_hi):
            continue
        ob = str(ov.get("overridden_by", "") or "")
        rsn = str(ov.get("override_reason", "") or "")
        executed = bool(ov.get("executed", True))
        delta = ov.get("state_delta") if isinstance(ov.get("state_delta"), Mapping) else {}
        low = f"{ob} {rsn}".lower()

        if "truncate" in low or "raw_k>64" in low or "k>64" in low:
            raw_k = int(delta.get("raw_k", ov.get("raw_k", 65)) or 65)
            kept_k = int(delta.get("kept_k", ov.get("kept_k", 64)) or 64)
            dropped = max(1, raw_k - kept_k)
            pruned_by_k64 += dropped
            defensive_moves_legal += dropped
            pruning_events.append(
                {
                    "turn": t,
                    "subsystem": SUBSYSTEM_NAMES.get(sid, f"SUB_{sid}"),
                    "kind": "k64_truncation",
                    "overridden_by": ob,
                    "override_reason": rsn,
                    "dropped": dropped,
                }
            )
        elif "emergencyinterrupt" in low:
            pruned_by_emergency += 1
            pruning_events.append(
                {
                    "turn": t,
                    "subsystem": SUBSYSTEM_NAMES.get(sid, f"SUB_{sid}"),
                    "kind": "emergency_interrupt_filter",
                    "overridden_by": ob,
                    "override_reason": rsn,
                    "dropped": 1,
                }
            )
        elif (not executed) or ob:
            other_discards += 1
            pruning_events.append(
                {
                    "turn": t,
                    "subsystem": SUBSYSTEM_NAMES.get(sid, f"SUB_{sid}"),
                    "kind": "override_discard",
                    "overridden_by": ob,
                    "override_reason": rsn,
                    "dropped": 1,
                }
            )

    defensive_moves_survived_pruning = max(
        0, defensive_moves_offered_in_stream - pruned_by_emergency - other_discards
    )
    city_outcome = _classify_city_outcome(game_row, stream, events_rows)

    first_signals = (
        sorted(set(threat_signals_by_turn[first_visible_threat_turn]))
        if first_visible_threat_turn is not None
        else []
    )

    return {
        "fow_strict": True,
        "seat": int(seat),
        "non_seat_records_ignored": int(
            (stream.non_target_seat_frames_skipped if stream is not None else 0) + non_seat_traces_ignored
        ),
        "first_visible_threat_turn": first_visible_threat_turn,
        "threat_signals_at_first_warning": first_signals,
        "first_attack_or_damage_turn": first_attack_or_damage_turn,
        "loss_turn": effective_loss_turn,
        "turns_until_loss_or_attack": turns_until_attack_or_loss,
        "turns_until_loss": turns_until_loss,
        "defenders_available": defenders_available,
        "defenders_near_capital": defenders_near_capital,
        "defensive_moves_legal": defensive_moves_legal,
        "defensive_moves_survived_pruning": defensive_moves_survived_pruning,
        "pruned_by_k64_truncation": pruned_by_k64,
        "pruned_by_emergency_interrupt": pruned_by_emergency,
        "other_override_discards": other_discards,
        "pruning_events": pruning_events,
        "defensive_moves_chosen": defensive_moves_chosen,
        "built_wonder_while_threatened": built_wonder_while_threatened,
        "stayed_put_or_skipped_while_threatened": stayed_put_or_skipped,
        "actual_actions_taken": actual_actions[:16],
        "city_outcome": city_outcome,
    }


# ============================================================================
# Entry 2: First Decision Where a Tested Alternative Helped
# ============================================================================

def _diff_streams_first_divergence(
    base_stream: Optional[FCT1Stream],
    alt_stream: Optional[FCT1Stream],
    *,
    min_turn: int = 0,
    seat: int = 0,
) -> Optional[Dict[str, Any]]:
    """Find the earliest `(turn, sub_id)` where alt stream chose a different legal action than baseline."""
    if base_stream is None or alt_stream is None:
        return None
    base_decs = [d for d in base_stream.decisions if d.seat == seat and d.turn >= min_turn]
    alt_decs = [d for d in alt_stream.decisions if d.seat == seat and d.turn >= min_turn]
    if not base_decs or not alt_decs:
        return None

    # Index alt decisions by (turn, sub_id) preserving order
    alt_by_key: Dict[Tuple[int, int], List[FCT1DecisionFrame]] = collections.defaultdict(list)
    for d in alt_decs:
        alt_by_key[(int(d.turn), int(d.sub_id))].append(d)

    seen_counts: Dict[Tuple[int, int], int] = collections.defaultdict(int)
    for bd in sorted(base_decs, key=lambda x: (x.turn, x.sub_id)):
        key = (int(bd.turn), int(bd.sub_id))
        idx_k = seen_counts[key]
        seen_counts[key] += 1
        alist = alt_by_key.get(key, [])
        if idx_k >= len(alist):
            continue
        ad = alist[idx_k]
        if not (0 <= bd.chosen_idx < bd.num_cands and 0 <= ad.chosen_idx < ad.num_cands):
            continue
        b_v = int(bd.cand_verb[bd.chosen_idx])
        b_f = bd.cand_feat[bd.chosen_idx]
        a_v = int(ad.cand_verb[ad.chosen_idx])
        a_f = ad.cand_feat[ad.chosen_idx]
        b_label = describe_candidate_action(bd.sub_id, b_v, b_f)
        a_label = describe_candidate_action(ad.sub_id, a_v, a_f)
        if b_label != a_label or int(bd.chosen_idx) != int(ad.chosen_idx):
            return {
                "turn": int(bd.turn),
                "sub_id": int(bd.sub_id),
                "subsystem": SUBSYSTEM_NAMES.get(bd.sub_id, f"SUB_{bd.sub_id}"),
                "chosen_action": b_label,
                "alt_action": a_label,
            }
    return None


def _branch_science_metric(branch: Mapping[str, Any]) -> Optional[float]:
    m = branch.get("metrics") if isinstance(branch.get("metrics"), Mapping) else {}
    for k in ("science", "t200_sci", "science_pt", "final_sci"):
        if k in m and m[k] is not None:
            return float(m[k])
    snaps = branch.get("horizon_snapshots") if isinstance(branch.get("horizon_snapshots"), Mapping) else {}
    if snaps:
        last_key = sorted(snaps.keys())[-1]
        sm = snaps[last_key]
        if isinstance(sm, Mapping) and "science" in sm:
            return float(sm["science"])
    return None


def _branch_vts_metric(branch: Mapping[str, Any]) -> Optional[float]:
    m = branch.get("metrics") if isinstance(branch.get("metrics"), Mapping) else {}
    for k in ("zero_wonder_vts", "real_vts", "vts"):
        if k in m and m[k] is not None:
            return float(m[k])
    return None


def _branch_capital_retained(branch: Mapping[str, Any]) -> bool:
    if "cap_lost" in branch:
        return not bool(branch["cap_lost"])
    m = branch.get("metrics") if isinstance(branch.get("metrics"), Mapping) else {}
    if "cap_lost" in m:
        return not bool(m["cap_lost"])
    if "capital_retained" in m:
        return bool(m["capital_retained"])
    return bool(branch.get("alive", True))


def _resolve_branch_fct1(
    branch: Mapping[str, Any],
    cf_dir: Optional[Path],
) -> Optional[Path]:
    raw = branch.get("fct1_path")
    if raw:
        p = Path(str(raw))
        if p.is_file():
            return p
        if cf_dir is not None and (cf_dir / p).is_file():
            return cf_dir / p
    if cf_dir is None:
        return None
    save_id = str(branch.get("save_id", "") or "")
    iv = str(branch.get("intervention", "") or "")
    bidx = int(branch.get("branch_idx", 0) or 0)
    candidates = [
        cf_dir / "branches" / save_id / iv / f"b{bidx}" / "g.fct1",
        cf_dir / "branches" / save_id / iv / f"b{bidx}" / "g.fct1.gz",
        cf_dir / f"{save_id}_{iv}_b{bidx}.fct1",
        cf_dir / f"{save_id}_{iv}_b{bidx}.fct1.gz",
        cf_dir / f"{iv}_b{bidx}.fct1",
        cf_dir / f"{iv}_b{bidx}.fct1.gz",
    ]
    for cp in candidates:
        if cp.is_file():
            return cp
    return None


def find_first_helpful_alternative(
    *,
    game_row: Mapping[str, Any],
    warning: Mapping[str, Any],
    cf_data: Mapping[str, Any],
    baseline_stream: Optional[FCT1Stream],
    seat: int = 0,
) -> Tuple[Dict[str, Any], Optional[FCT1Stream], Optional[Dict[str, Any]]]:
    """Entry 2: Identify earliest tested legal alternative with positive causal delta, or fork spec."""
    game_key = extract_map_key_from_record(game_row)
    cf_dir = Path(cf_data["cf_dir"]) if cf_data.get("cf_dir") else None
    all_branches = cf_data.get("branches", [])
    manifest = cf_data.get("manifest", {})

    matched = [b for b in all_branches if extract_map_key_from_record(b) == game_key]

    # Build ready-to-run fork spec for untested (or follow-up) cases
    cand_fork_turn = warning.get("first_visible_threat_turn")
    if cand_fork_turn is None:
        end_t = int(warning.get("loss_turn") or game_row.get("end_turn") or 100)
        cand_fork_turn = max(1, end_t - 20)
    target_sub = (
        "SUB_CITY_PRODUCTION"
        if warning.get("built_wonder_while_threatened")
        else (
            "SUB_UNIT_ORDER"
            if warning.get("stayed_put_or_skipped_while_threatened")
            else "SUB_CITY_PRODUCTION"
        )
    )
    ready_fork_spec = {
        "schema": "fc_cf_engine_fork_v1",
        "save_id": str(game_row.get("save_id") or f"{game_key[0]}_s{game_key[1]}_t{cand_fork_turn}"),
        "difficulty": game_key[0],
        "seed": int(game_key[1]) if game_key[1].isdigit() else game_key[1],
        "map": str(game_row.get("map", "Pangaea.lua")),
        "fork_turn": int(cand_fork_turn),
        "target_subsystem": target_sub,
        "paired_seeds": True,
        "branching": {"initial": 2, "maximum": 16, "adaptive": True},
        "candidate_interventions": [
            {"name": "baseline", "is_baseline": True},
            {
                "name": f"cf_{target_sub.lower()}_defense_alt",
                "forced_probe": False,
                "subsystem_focus": target_sub,
            },
        ],
    }

    if not matched:
        return (
            {
                "status": "untested_candidate_fork",
                "tested_branches_found": 0,
                "untested_candidate_fork_turn": int(cand_fork_turn),
                "ready_to_run_fork_spec": ready_fork_spec,
            },
            None,
            None,
        )

    # Separate baseline branches and alternative branches, matching by (save_id, save_t, branch_idx)
    base_branches = [b for b in matched if bool(b.get("is_baseline", False)) or str(b.get("intervention", "")) == "baseline"]
    alt_branches = [b for b in matched if b not in base_branches]

    base_by_pair: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for bb in base_branches:
        pk = (str(bb.get("save_id", "")), int(bb.get("save_t", 0) or 0), int(bb.get("branch_idx", 0) or 0))
        base_by_pair[pk] = bb

    # Fallback baseline from eval game_row if cf_branches only logged alt arms
    fallback_base = {
        "save_id": str(game_row.get("save_id", "")),
        "save_t": int(cand_fork_turn),
        "official_win": bool(game_row.get("official_win", False)),
        "alive": not ("eliminated" in str(warning.get("city_outcome", ""))),
        "cap_lost": "capital_captured" in str(warning.get("city_outcome", "")) or bool(game_row.get("cap_lost", False)),
        "end_turn": int(warning.get("loss_turn") or game_row.get("end_turn") or 0),
        "metrics": {
            "science": float(game_row.get("t200_sci", 0.0) or 0.0),
            "zero_wonder_vts": float(game_row.get("zero_wonder_vts", 0.0) or 0.0),
        },
        "weights": game_row.get("checkpoint", ""),
        "binary": game_row.get("engine_hash", ""),
    }

    helpful_candidates: List[Tuple[Tuple[int, int, int, float], Dict[str, Any], Optional[FCT1Stream], Dict[str, Any]]] = []

    manifest_inner = manifest.get("manifest") if isinstance(manifest.get("manifest"), Mapping) else manifest
    manifest_weights = str(manifest_inner.get("champion", "") or "")
    manifest_binary = str(manifest_inner.get("binary", "") or "")

    for ab in alt_branches:
        save_id = str(ab.get("save_id", ""))
        save_t = int(ab.get("save_t", 0) or 0)
        bidx = int(ab.get("branch_idx", 0) or 0)
        bb = base_by_pair.get((save_id, save_t, bidx))
        if bb is None and base_branches:
            # Same save_t fallback
            same_t = [x for x in base_branches if int(x.get("save_t", 0) or 0) == save_t]
            bb = same_t[0] if same_t else base_branches[0]
        if bb is None:
            bb = fallback_base

        # Parity check: same seed, difficulty, save_t, weights, binary
        b_weights = str(bb.get("weights", manifest_weights) or "")
        a_weights = str(ab.get("weights", manifest_weights) or "")
        b_bin = str(bb.get("binary", manifest_binary) or "")
        a_bin = str(ab.get("binary", manifest_binary) or "")
        parity = {
            "same_seed": extract_map_key_from_record(bb) == extract_map_key_from_record(ab)
            if bb is not fallback_base
            else True,
            "same_save_t": int(bb.get("save_t", save_t) or save_t) == save_t,
            "same_weights": (b_weights == a_weights) or (not b_weights) or (not a_weights),
            "same_binary": (b_bin == a_bin) or (not b_bin) or (not a_bin),
        }

        base_win = bool(bb.get("official_win", False))
        alt_win = bool(ab.get("official_win", False))
        outcome_flip = (not base_win) and alt_win

        base_cap_ret = _branch_capital_retained(bb)
        alt_cap_ret = _branch_capital_retained(ab)
        capital_retained_gain = (not base_cap_ret) and alt_cap_ret

        base_alive = bool(bb.get("alive", True))
        alt_alive = bool(ab.get("alive", True))
        survival_flip = (not base_alive) and alt_alive

        base_end = int(bb.get("end_turn", 0) or 0)
        alt_end = int(ab.get("end_turn", 0) or 0)
        survival_delta_turns = alt_end - base_end

        b_sci = _branch_science_metric(bb)
        a_sci = _branch_science_metric(ab)
        science_delta = round(a_sci - b_sci, 2) if (b_sci is not None and a_sci is not None) else None

        b_vts = _branch_vts_metric(bb)
        a_vts = _branch_vts_metric(ab)
        vts_delta = round(a_vts - b_vts, 2) if (b_vts is not None and a_vts is not None) else None

        helped = (
            outcome_flip
            or capital_retained_gain
            or survival_flip
            or (survival_delta_turns >= 10)
            or (science_delta is not None and science_delta >= 5.0 and alt_cap_ret)
            or (vts_delta is not None and vts_delta >= 25.0 and alt_cap_ret)
        )
        if not helped:
            continue

        alt_fct1_p = _resolve_branch_fct1(ab, cf_dir)
        base_fct1_p = _resolve_branch_fct1(bb, cf_dir)
        alt_stream = read_fct1_stream(alt_fct1_p, seat=seat) if alt_fct1_p is not None else None
        eff_base_stream = (
            read_fct1_stream(base_fct1_p, seat=seat) if base_fct1_p is not None else baseline_stream
        )

        div = _diff_streams_first_divergence(eff_base_stream, alt_stream, min_turn=save_t, seat=seat)
        if div is not None:
            dec_turn = int(div["turn"])
            dec_sub_id = int(div["sub_id"])
            dec_sub = str(div["subsystem"])
            chosen_act = str(div["chosen_action"])
            alt_act = str(div["alt_action"])
        else:
            dec_turn = int(ab.get("fork_turn", ab.get("save_t", cand_fork_turn)) or cand_fork_turn)
            raw_sub = ab.get("subsystem", ab.get("sub_id", target_sub))
            dec_sub_id = normalize_sub_id(raw_sub)
            dec_sub = SUBSYSTEM_NAMES.get(dec_sub_id, str(raw_sub))
            chosen_act = str(
                ab.get("baseline_action")
                or ab.get("chosen_action")
                or (
                    warning["actual_actions_taken"][0]["action"]
                    if warning.get("actual_actions_taken")
                    else "BASELINE_POLICY"
                )
            )
            alt_act = str(ab.get("alt_action") or ab.get("intervention") or "ALT_ACTION")

        entry = {
            "status": "tested_helpful",
            "tested_branches_found": len(alt_branches),
            "turn": dec_turn,
            "sub_id": dec_sub_id,
            "subsystem": dec_sub,
            "chosen_action": chosen_act,
            "alt_action": alt_act,
            "transition": f"{chosen_act} -> {alt_act}",
            "intervention": str(ab.get("intervention", "alt")),
            "save_id": save_id,
            "save_t": save_t,
            "branch_idx": bidx,
            "parity_verified": parity,
            "causal_deltas": {
                "outcome_flip": outcome_flip,
                "capital_retained": capital_retained_gain or alt_cap_ret,
                "capital_saved_from_loss": capital_retained_gain,
                "survival_flip": survival_flip,
                "survival_delta_turns": survival_delta_turns,
                "science_delta": science_delta,
                "vts_delta": vts_delta,
                "baseline_outcome": "WIN" if base_win else ("CAPITAL_LOST" if not base_cap_ret else "LOSS"),
                "alt_outcome": "WIN" if alt_win else ("SURVIVED_CAP_HELD" if alt_cap_ret else "LOSS"),
            },
        }
        # Earliest helpful turn first; break ties by biggest causal improvement
        sort_key = (
            dec_turn,
            0 if outcome_flip else 1,
            0 if capital_retained_gain else 1,
            -(science_delta or 0.0),
        )
        helpful_candidates.append((sort_key, entry, alt_stream, ab))

    if not helpful_candidates:
        return (
            {
                "status": "tested_no_positive_alt",
                "tested_branches_found": len(alt_branches),
                "untested_candidate_fork_turn": int(cand_fork_turn),
                "ready_to_run_fork_spec": ready_fork_spec,
            },
            None,
            None,
        )

    helpful_candidates.sort(key=lambda item: item[0])
    _, best_entry, best_alt_stream, best_alt_branch = helpful_candidates[0]
    return best_entry, best_alt_stream, best_alt_branch


# ============================================================================
# Entry 3: Replay Link & Turn-by-Turn Branch Diff
# ============================================================================

def _turn_action_summary(stream: Optional[FCT1Stream], seat: int = 0) -> Dict[int, str]:
    out: Dict[int, List[str]] = collections.defaultdict(list)
    if stream is None:
        return {}
    for d in stream.decisions:
        if d.seat != seat or d.num_cands <= 0 or not (0 <= d.chosen_idx < d.num_cands):
            continue
        if d.sub_id not in (SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE, SUB_CITY_COMBAT, SUB_UNIT_ORDER, SUB_GREAT_PEOPLE):
            continue
        v = int(d.cand_verb[d.chosen_idx])
        f = d.cand_feat[d.chosen_idx]
        lbl = describe_candidate_action(d.sub_id, v, f)
        if lbl not in out[int(d.turn)]:
            out[int(d.turn)].append(lbl)
    return {t: ", ".join(acts[:2]) for t, acts in out.items()}


def build_replay_and_branch_diff(
    *,
    game_row: Mapping[str, Any],
    artifacts: Mapping[str, Optional[Path]],
    warning: Mapping[str, Any],
    first_alt: Mapping[str, Any],
    baseline_stream: Optional[FCT1Stream],
    alt_stream: Optional[FCT1Stream],
    alt_branch: Optional[Mapping[str, Any]],
    seat: int = 0,
) -> Dict[str, Any]:
    """Entry 3: Exact `./scripts/lab inspect` command + Turn-by-Turn Branch Diff table."""
    inspect_target = (
        artifacts.get("fct1_path")
        or artifacts.get("save_path")
        or artifacts.get("game_dir")
        or Path(str(game_row.get("fct1_path") or game_row.get("save_path") or game_row.get("game_dir") or "unknown"))
    )
    inspect_turn = (
        first_alt.get("turn")
        if first_alt.get("status") == "tested_helpful"
        else (warning.get("first_visible_threat_turn") or first_alt.get("untested_candidate_fork_turn") or 1)
    )
    inspect_cmd = f"./scripts/lab inspect --game {inspect_target} --turn {int(inspect_turn)} --seat {int(seat)}"

    base_snaps: Dict[int, Dict[str, Any]] = {}
    if baseline_stream is not None:
        for w in baseline_stream.worlds:
            if w.seat == seat:
                base_snaps[int(w.turn)] = _extract_world_turn_snapshot(w)
    alt_snaps: Dict[int, Dict[str, Any]] = {}
    if alt_stream is not None:
        for w in alt_stream.worlds:
            if w.seat == seat:
                alt_snaps[int(w.turn)] = _extract_world_turn_snapshot(w)

    base_acts = _turn_action_summary(baseline_stream, seat=seat)
    alt_acts = _turn_action_summary(alt_stream, seat=seat)

    # Also ingest horizon_snapshots from alt_branch when no alt .fct1 stream exists
    alt_horizon_by_turn: Dict[int, Mapping[str, Any]] = {}
    if alt_branch is not None and isinstance(alt_branch.get("horizon_snapshots"), Mapping):
        for hk, hv in alt_branch["horizon_snapshots"].items():
            if not isinstance(hv, Mapping):
                continue
            m = re.search(r"(\d+)", str(hk))
            if m:
                t_val = int(m.group(1))
                if str(hk).startswith("+"):
                    t_val = int(alt_branch.get("save_t", inspect_turn) or inspect_turn) + t_val
                alt_horizon_by_turn[t_val] = hv

    all_turns = sorted(
        set(base_snaps.keys())
        | set(alt_snaps.keys())
        | set(base_acts.keys())
        | set(alt_acts.keys())
        | set(alt_horizon_by_turn.keys())
    )

    # Focus turn window around inspect_turn .. loss_turn (keep concise <= 12 rows)
    start_t = max(0, int(inspect_turn) - 2)
    focused = [t for t in all_turns if t >= start_t]
    if not focused:
        focused = all_turns[-10:]
    if len(focused) > 12:
        # Keep first 6 around fork + evenly spaced + last 3
        head = focused[:6]
        tail = focused[-3:]
        mid = focused[6:-3]
        step = max(1, len(mid) // 3)
        focused = sorted(set(head + mid[::step][:3] + tail))

    diff_rows: List[Dict[str, Any]] = []
    for t in focused:
        bs = base_snaps.get(t)
        as_ = alt_snaps.get(t)
        ah = alt_horizon_by_turn.get(t)

        base_hp = bs["cap_hp"] if bs is not None else None
        alt_hp = as_["cap_hp"] if as_ is not None else (ah.get("cap_hp") if ah else None)

        base_thr = (
            f"en={bs['vis_enemy_combat_near']},war={bs['at_war_cnt']}" if bs is not None else "n/a"
        )
        alt_thr = (
            f"en={as_['vis_enemy_combat_near']},war={as_['at_war_cnt']}"
            if as_ is not None
            else ("— (untested)" if first_alt.get("status") != "tested_helpful" else "n/a")
        )

        base_act = base_acts.get(t, "—")
        alt_act = alt_acts.get(t)
        if alt_act is None:
            if first_alt.get("status") == "tested_helpful" and t == int(first_alt.get("turn", -1)):
                alt_act = str(first_alt.get("alt_action", "ALT"))
            elif first_alt.get("status") != "tested_helpful":
                alt_act = "— (untested)"
            else:
                alt_act = "—"

        base_sci = bs["science_pt"] if bs is not None else None
        alt_sci = (
            as_["science_pt"]
            if as_ is not None
            else (float(ah["science"]) if (ah and "science" in ah) else None)
        )

        notes: List[str] = []
        if t == warning.get("first_visible_threat_turn"):
            notes.append("FIRST_VISIBLE_WARNING")
        if first_alt.get("status") == "tested_helpful" and t == int(first_alt.get("turn", -1)):
            notes.append("FORK_DECISION")
        if bs is not None and bs["cap_hp"] is None and t >= int(warning.get("loss_turn") or 0):
            notes.append("BASE_CAP_LOST")
        if as_ is not None and as_["cap_hp"] is not None and (bs is None or bs["cap_hp"] is None):
            notes.append("ALT_CAP_HELD")

        diff_rows.append(
            {
                "turn": t,
                "base_hp": base_hp,
                "alt_hp": alt_hp,
                "base_threat": base_thr,
                "alt_threat": alt_thr,
                "base_action": base_act,
                "alt_action": alt_act,
                "base_sci": base_sci,
                "alt_sci": alt_sci,
                "outcome_note": "; ".join(notes) if notes else "",
            }
        )

    # Render concise Markdown table
    md_lines = [
        "| Turn | Base HP | Alt HP | Base Threat | Alt Threat | Base Prod/Action | Alt Prod/Action | Base Sci | Alt Sci | Outcome / Notes |",
        "|---:|---:|---:|---|---|---|---|---:|---:|---|",
    ]
    for r in diff_rows:
        bh = f"{r['base_hp']:.2f}" if isinstance(r["base_hp"], (int, float)) else "—"
        ah_s = f"{r['alt_hp']:.2f}" if isinstance(r["alt_hp"], (int, float)) else "—"
        bs_s = f"{r['base_sci']:.1f}" if isinstance(r["base_sci"], (int, float)) else "—"
        as_s = f"{r['alt_sci']:.1f}" if isinstance(r["alt_sci"], (int, float)) else "—"
        md_lines.append(
            f"| T{r['turn']} | {bh} | {ah_s} | {r['base_threat']} | {r['alt_threat']} | "
            f"{r['base_action']} | {r['alt_action']} | {bs_s} | {as_s} | {r['outcome_note'] or '—'} |"
        )
    if not diff_rows:
        md_lines.append("| — | — | — | — | — | — | — | — | — | No turn frames available |")

    return {
        "replay_command": inspect_cmd,
        "inspect_game_path": str(inspect_target),
        "inspect_turn": int(inspect_turn),
        "seat": int(seat),
        "turn_diff_rows": diff_rows,
        "turn_diff_markdown": "\n".join(md_lines),
    }


def build_per_loss_card(
    *,
    game_row: Mapping[str, Any],
    eval_dir: Path,
    global_traces: Sequence[Mapping[str, Any]],
    cf_data: Mapping[str, Any],
    seat: int = 0,
) -> Tuple[Dict[str, Any], Optional[FCT1Stream], List[Dict[str, Any]]]:
    """Assemble a complete 3-entry Per-Loss Card for one loss game."""
    artifacts = discover_game_artifacts(eval_dir, game_row)
    stream: Optional[FCT1Stream] = None
    if artifacts["fct1_path"] is not None and artifacts["fct1_path"].is_file():
        stream = read_fct1_stream(artifacts["fct1_path"], seat=seat, allow_truncated=True)

    traces: List[Dict[str, Any]] = []
    if artifacts["override_trace_path"] is not None and artifacts["override_trace_path"].is_file():
        traces = load_jsonl(artifacts["override_trace_path"])
    elif global_traces:
        traces = [dict(r) for r in global_traces]

    events_rows = (
        load_csv_rows(artifacts["events_csv_path"])
        if (artifacts["events_csv_path"] is not None and artifacts["events_csv_path"].is_file())
        else []
    )

    warning = extract_earliest_visible_warning(
        stream=stream,
        override_traces=traces,
        game_row=game_row,
        events_rows=events_rows,
        seat=seat,
    )
    first_alt, alt_stream, alt_branch = find_first_helpful_alternative(
        game_row=game_row,
        warning=warning,
        cf_data=cf_data,
        baseline_stream=stream,
        seat=seat,
    )
    replay_diff = build_replay_and_branch_diff(
        game_row=game_row,
        artifacts=artifacts,
        warning=warning,
        first_alt=first_alt,
        baseline_stream=stream,
        alt_stream=alt_stream,
        alt_branch=alt_branch,
        seat=seat,
    )

    mkey = extract_map_key_from_record(game_row)
    is_cap_loss = (
        bool(game_row.get("cap_lost", False))
        or "capital_captured" in str(warning.get("city_outcome", ""))
        or str(game_row.get("loss_cause", "")) in ("early_cap_fall", "military_collapse")
    )

    card = {
        "map_key": f"{mkey[0]}:{mkey[1]}",
        "difficulty": mkey[0],
        "map_seed": int(mkey[1]) if mkey[1].isdigit() else mkey[1],
        "map": str(game_row.get("map", "unknown")),
        "checkpoint": str(game_row.get("checkpoint", "")),
        "loss_cause": str(game_row.get("loss_cause", "unknown")),
        "is_capital_loss": is_cap_loss,
        "end_turn": int(warning.get("loss_turn") or game_row.get("end_turn") or 0),
        "earliest_visible_warning": warning,
        "first_helpful_alternative": first_alt,
        "replay_and_branch_diff": replay_diff,
    }
    return card, stream, traces


# ============================================================================
# Four Core Civ Telemetry Diagnostic Summaries
# ============================================================================

def compute_four_core_telemetry_summaries(
    *,
    game_records: Sequence[Mapping[str, Any]],
    streams_by_game: Sequence[Optional[FCT1Stream]],
    traces_by_game: Sequence[Sequence[Mapping[str, Any]]],
    loss_cards: Sequence[Mapping[str, Any]],
    seat: int = 0,
) -> Dict[str, Any]:
    """Compute the 4 Core Civ Telemetry Diagnostic Summaries across all analyzed games."""
    n_indep_maps = count_independent_maps(game_records) if game_records else 0

    # --- 1. City Defense ---
    warn_turns: List[float] = []
    turns_to_atk: List[float] = []
    defenders_avail_list: List[float] = []
    def_moves_legal_tot = 0
    def_moves_survived_tot = 0
    k64_pruned_tot = 0
    emerg_pruned_tot = 0
    def_prod_picks = 0
    wonder_under_threat_picks = 0
    unit_skip_under_threat = 0
    unit_def_moves_tot = 0
    unit_def_tile_moves = 0
    unit_move_opps_under_threat = 0
    city_fire_cnt = 0
    city_hold_cnt = 0
    city_outcomes: collections.Counter[str] = collections.Counter()

    for card in loss_cards:
        w = card["earliest_visible_warning"]
        if w["first_visible_threat_turn"] is not None:
            warn_turns.append(float(w["first_visible_threat_turn"]))
        if w["turns_until_loss_or_attack"] is not None:
            turns_to_atk.append(float(w["turns_until_loss_or_attack"]))
        defenders_avail_list.append(float(w["defenders_available"]))
        def_moves_legal_tot += int(w["defensive_moves_legal"])
        def_moves_survived_tot += int(w["defensive_moves_survived_pruning"])
        k64_pruned_tot += int(w["pruned_by_k64_truncation"])
        emerg_pruned_tot += int(w["pruned_by_emergency_interrupt"])
        city_outcomes[str(w["city_outcome"])] += 1

    # Also scan all streams for fine-grained defensive movement & actual moves under threat
    for stream in streams_by_game:
        if stream is None:
            continue
        snaps = {int(w.turn): _extract_world_turn_snapshot(w) for w in stream.worlds if w.seat == seat}
        for d in stream.decisions:
            if d.seat != seat or d.num_cands <= 0 or not (0 <= d.chosen_idx < d.num_cands):
                continue
            sn = snaps.get(int(d.turn))
            threat_now = bool(
                (sn is not None and (sn["vis_enemy_at_war_near"] > 0 or sn["vis_major_border_stack"] > 0 or sn["any_own_city_damaged"]))
                or (d.sub_id in (SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE) and float(np.max(d.cand_feat[:, 15])) > 0.2)
            )
            ch_v = int(d.cand_verb[d.chosen_idx])
            ch_f = d.cand_feat[d.chosen_idx]
            if d.sub_id == SUB_CITY_PRODUCTION and threat_now:
                if _is_prod_defensive(ch_v, ch_f):
                    def_prod_picks += 1
                if _is_prod_wonder(ch_v, ch_f):
                    wonder_under_threat_picks += 1
            elif d.sub_id == SUB_CITY_COMBAT:
                if bool(np.any(np.isin(d.cand_verb, VERB_CITY_COMBAT_FIRE))):
                    if ch_v in VERB_CITY_COMBAT_FIRE:
                        city_fire_cnt += 1
                    elif ch_v == VERB_CITY_COMBAT_HOLD:
                        city_hold_cnt += 1
            elif d.sub_id == SUB_UNIT_ORDER and threat_now:
                unit_move_opps_under_threat += 1
                if ch_v == VERB_UNIT_SKIP:
                    unit_skip_under_threat += 1
                elif _is_unit_defensive_move(ch_v, ch_f):
                    unit_def_moves_tot += 1
                    # Moving onto/holding defensive tile near threatened city (move/fortify/attack)
                    if ch_v in (VERB_UNIT_MOVE, VERB_UNIT_FORTIFY) or ch_v in VERB_UNIT_ATTACK:
                        unit_def_tile_moves += 1

    city_defense = {
        "games_analyzed": len(game_records),
        "n_independent_maps": n_indep_maps,
        "games_with_visible_threat": len(warn_turns),
        "mean_first_visible_threat_turn": round(float(np.mean(warn_turns)), 2) if warn_turns else None,
        "mean_turns_to_attack_or_loss": round(float(np.mean(turns_to_atk)), 2) if turns_to_atk else None,
        "mean_defenders_available": round(float(np.mean(defenders_avail_list)), 2) if defenders_avail_list else None,
        "defenders_reaching_defensive_tile": unit_def_tile_moves,
        "defenders_reaching_defensive_tile_rate": _safe_rate(unit_def_tile_moves, unit_move_opps_under_threat),
        "defensive_moves_legal": def_moves_legal_tot,
        "defensive_moves_survived_pruning": def_moves_survived_tot,
        "pruning_survival_rate": _safe_rate(def_moves_survived_tot, def_moves_legal_tot),
        "pruned_by_k64_truncation": k64_pruned_tot,
        "pruned_by_emergency_interrupt": emerg_pruned_tot,
        "actual_moves": {
            "defensive_prod_picks_under_threat": def_prod_picks,
            "wonder_picks_under_threat": wonder_under_threat_picks,
            "unit_defensive_moves_under_threat": unit_def_moves_tot,
            "unit_skips_under_threat": unit_skip_under_threat,
            "city_combat_fire": city_fire_cnt,
            "city_combat_hold_when_fire_legal": city_hold_cnt,
        },
        "city_outcomes": dict(city_outcomes),
    }

    # --- 2. Civ & Specialist Adaptation ---
    civ_buckets: Dict[str, Dict[str, Any]] = {}
    spec_total_decs = 0
    spec_open_total = 0
    spec_staffed_total = 0
    spec_strip_overrides = 0
    staffed_sci_deltas: List[float] = []
    unstaffed_sci_deltas: List[float] = []
    staffed_growth_deltas: List[float] = []
    unstaffed_growth_deltas: List[float] = []

    for g_idx, stream in enumerate(streams_by_game):
        g_row = game_records[g_idx] if g_idx < len(game_records) else {}
        g_traces = traces_by_game[g_idx] if g_idx < len(traces_by_game) else []
        explicit_civ = str(g_row.get("civ", "") or "")

        for ov in g_traces:
            sid = normalize_sub_id(ov.get("sub_id", ov.get("subsystem", -1)))
            if sid == SUB_CITY_CITIZENS:
                low = f"{ov.get('overridden_by', '')} {ov.get('override_reason', '')}".lower()
                if any(tok in low for tok in ("fixd", "specialist", "strip", "starvation")):
                    spec_strip_overrides += 1

        if stream is None:
            continue
        snaps_by_t = {int(w.turn): _extract_world_turn_snapshot(w) for w in stream.worlds if w.seat == seat}
        sorted_ts = sorted(snaps_by_t.keys())

        for d in stream.decisions:
            if d.seat != seat or d.sub_id != SUB_CITY_CITIZENS or d.num_cands <= 0:
                continue
            if not (0 <= d.chosen_idx < d.num_cands):
                continue
            spec_total_decs += 1
            wf = stream.get_world(seat, d.world_epoch_id)
            civ_lbl = classify_civ_trait_profile(wf, explicit_civ=explicit_civ)
            b = civ_buckets.setdefault(
                civ_lbl,
                {
                    "decisions": 0,
                    "open_slot_decisions": 0,
                    "staffed_decisions": 0,
                    "under_threat_decisions": 0,
                    "food_surplus_vals": [],
                    "sci_deltas_staffed": [],
                    "growth_deltas_staffed": [],
                },
            )
            b["decisions"] += 1

            has_open_slot = bool(np.any(d.cand_feat[:, 13] > 0.5)) or bool(np.any(d.cand_feat[:, 5] > 0.05))
            picked_staff = float(d.cand_feat[d.chosen_idx, 13]) > 0.5
            sn = snaps_by_t.get(int(d.turn))
            threat_now = bool(sn is not None and (sn["vis_enemy_at_war_near"] > 0 or sn["any_own_city_damaged"]))
            if threat_now:
                b["under_threat_decisions"] += 1
            food_proxy = float(sn["cap_food"]) if sn is not None else float(d.cand_feat[d.chosen_idx, 1]) * 10.0
            b["food_surplus_vals"].append(food_proxy)

            # Next-turn science & population growth delta (strictly from subsequent Seat-0 world frame)
            sci_d: Optional[float] = None
            pop_d: Optional[float] = None
            if sn is not None:
                later = [t2 for t2 in sorted_ts if t2 > int(d.turn)]
                if later:
                    sn_next = snaps_by_t[later[0]]
                    sci_d = float(sn_next["science_pt"] - sn["science_pt"])
                    pop_d = float(sn_next["total_pop"] - sn["total_pop"])

            if has_open_slot:
                spec_open_total += 1
                b["open_slot_decisions"] += 1
                if picked_staff:
                    spec_staffed_total += 1
                    b["staffed_decisions"] += 1
                    if sci_d is not None:
                        b["sci_deltas_staffed"].append(sci_d)
                        staffed_sci_deltas.append(sci_d)
                    if pop_d is not None:
                        b["growth_deltas_staffed"].append(pop_d)
                        staffed_growth_deltas.append(pop_d)
                else:
                    if sci_d is not None:
                        unstaffed_sci_deltas.append(sci_d)
                    if pop_d is not None:
                        unstaffed_growth_deltas.append(pop_d)

    by_civ_summary: Dict[str, Any] = {}
    for civ_lbl, b in sorted(civ_buckets.items()):
        by_civ_summary[civ_lbl] = {
            "decisions": b["decisions"],
            "open_slot_decisions": b["open_slot_decisions"],
            "staffed_decisions": b["staffed_decisions"],
            "staff_rate": _safe_rate(b["staffed_decisions"], b["open_slot_decisions"]),
            "mean_food_surplus": round(float(np.mean(b["food_surplus_vals"])), 2) if b["food_surplus_vals"] else None,
            "under_threat_decisions": b["under_threat_decisions"],
            "mean_science_delta_staffed": (
                round(float(np.mean(b["sci_deltas_staffed"])), 2) if b["sci_deltas_staffed"] else None
            ),
            "mean_growth_delta_staffed": (
                round(float(np.mean(b["growth_deltas_staffed"])), 2) if b["growth_deltas_staffed"] else None
            ),
        }

    mean_sci_delta = (
        round(float(np.mean(staffed_sci_deltas)) - (float(np.mean(unstaffed_sci_deltas)) if unstaffed_sci_deltas else 0.0), 2)
        if staffed_sci_deltas
        else None
    )
    mean_growth_delta = (
        round(float(np.mean(staffed_growth_deltas)) - (float(np.mean(unstaffed_growth_deltas)) if unstaffed_growth_deltas else 0.0), 2)
        if staffed_growth_deltas
        else None
    )

    civ_specialist = {
        "n_decisions": spec_total_decs,
        "open_slot_decisions": spec_open_total,
        "staffed_decisions": spec_staffed_total,
        "overall_staff_rate": _safe_rate(spec_staffed_total, spec_open_total),
        "specialist_strip_overrides": spec_strip_overrides,
        "science_delta_staffed_vs_unstaffed": mean_sci_delta,
        "growth_delta_staffed_vs_unstaffed": mean_growth_delta,
        "by_civ_trait": by_civ_summary,
    }

    # --- 3. Diplomacy & Relations ---
    diplo_decs = 0
    deals_offered = 0
    deals_accepted = 0
    deals_rejected_waited = 0
    hostile_picks = 0
    peace_offered = 0
    peace_accepted = 0
    int_max_kills = 0
    dof_turns = 0
    denounced_turns = 0
    neutral_turns = 0
    war_turns = 0
    gpt_vals: List[float] = []
    gold_vals: List[float] = []
    deal_gold_deltas: List[float] = []
    mil_warning_turns: List[int] = []
    mil_warning_responses: collections.Counter[str] = collections.Counter()

    for g_idx, stream in enumerate(streams_by_game):
        g_traces = traces_by_game[g_idx] if g_idx < len(traces_by_game) else []
        for ov in g_traces:
            sid = normalize_sub_id(ov.get("sub_id", ov.get("subsystem", -1)))
            if sid == SUB_DIPLOMACY_PROACTIVE and "int_max" in str(ov.get("override_reason", "")).lower():
                int_max_kills += 1

        if stream is None:
            continue
        snaps_by_t = {int(w.turn): _extract_world_turn_snapshot(w) for w in stream.worlds if w.seat == seat}
        sorted_ts = sorted(snaps_by_t.keys())

        first_mil_warn_t: Optional[int] = None
        for t in sorted_ts:
            sn = snaps_by_t[t]
            dof_turns += int(sn["dof_count"])
            denounced_turns += int(sn["denounced_count"])
            neutral_turns += int(sn["neutral_count"])
            war_turns += int(sn["at_war_opps"])
            gpt_vals.append(float(sn["net_gpt"]))
            gold_vals.append(float(sn["gold_treasury"]))
            if first_mil_warn_t is None and (
                sn["max_rival_mil_tier"] >= 1.35 or sn["vis_major_border_stack"] > 0 or sn["at_war_opps"] > 0
            ):
                first_mil_warn_t = t

        if first_mil_warn_t is not None:
            mil_warning_turns.append(first_mil_warn_t)
            responded_def = False
            responded_peace = False
            for d in stream.decisions:
                if d.seat != seat or d.num_cands <= 0 or not (0 <= d.chosen_idx < d.num_cands):
                    continue
                if not (first_mil_warn_t <= int(d.turn) <= first_mil_warn_t + 10):
                    continue
                cv = int(d.cand_verb[d.chosen_idx])
                cf = d.cand_feat[d.chosen_idx]
                if (d.sub_id == SUB_CITY_PRODUCTION and _is_prod_defensive(cv, cf)) or (
                    d.sub_id == SUB_CITY_PURCHASE and _is_purchase_defensive(cv, cf)
                ):
                    responded_def = True
                if d.sub_id == SUB_DIPLOMACY_PROACTIVE and cv == VERB_DIPLO_PEACE_ACCEPT:
                    responded_peace = True
            if responded_def and responded_peace:
                mil_warning_responses["defense_and_peace"] += 1
            elif responded_def:
                mil_warning_responses["pivoted_to_defense"] += 1
            elif responded_peace:
                mil_warning_responses["sought_peace_or_deal"] += 1
            else:
                mil_warning_responses["no_defensive_or_diplo_response"] += 1

        for d in stream.decisions:
            if d.seat != seat or d.sub_id != SUB_DIPLOMACY_PROACTIVE or d.num_cands <= 0:
                continue
            if not (0 <= d.chosen_idx < d.num_cands):
                continue
            diplo_decs += 1
            verbs = d.cand_verb
            ch_v = int(d.cand_verb[d.chosen_idx])
            has_deal = bool(np.any((verbs == VERB_DIPLO_COOP_TRADE) | (verbs == VERB_DIPLO_PEACE_ACCEPT)))
            if has_deal:
                deals_offered += 1
                if ch_v in (VERB_DIPLO_COOP_TRADE, VERB_DIPLO_PEACE_ACCEPT):
                    deals_accepted += 1
                    sn_now = snaps_by_t.get(int(d.turn))
                    later = [t2 for t2 in sorted_ts if t2 > int(d.turn)]
                    if sn_now is not None and later:
                        sn_next = snaps_by_t[later[0]]
                        deal_gold_deltas.append(float(sn_next["net_gpt"] - sn_now["net_gpt"]))
                elif ch_v == VERB_DIPLO_WAIT_REJECT:
                    deals_rejected_waited += 1
            if bool(np.any(verbs == VERB_DIPLO_PEACE_ACCEPT)):
                peace_offered += 1
                if ch_v == VERB_DIPLO_PEACE_ACCEPT:
                    peace_accepted += 1
            if ch_v == VERB_DIPLO_HOSTILE:
                hostile_picks += 1

    min_gpts_eval = [float(g["min_gpt"]) for g in game_records if g.get("min_gpt") is not None]
    bankrupt_eval = [int(g["bankrupt_turns"]) for g in game_records if g.get("bankrupt_turns") is not None]

    diplomacy_relations = {
        "n_decisions": diplo_decs,
        "deals_offered": deals_offered,
        "deals_accepted": deals_accepted,
        "deals_rejected_or_waited": deals_rejected_waited,
        "deal_acceptance_rate": _safe_rate(deals_accepted, deals_offered),
        "peace_offered": peace_offered,
        "peace_accepted": peace_accepted,
        "hostile_actions": hostile_picks,
        "int_max_sentinel_kills": int_max_kills,
        "relationship_status": {
            "dof_rival_turns": dof_turns,
            "denounced_rival_turns": denounced_turns,
            "neutral_rival_turns": neutral_turns,
            "at_war_rival_turns": war_turns,
        },
        "realized_gold": {
            "mean_gpt": round(float(np.mean(gpt_vals)), 2) if gpt_vals else None,
            "mean_treasury": round(float(np.mean(gold_vals)), 1) if gold_vals else None,
            "mean_deal_gpt_delta": round(float(np.mean(deal_gold_deltas)), 2) if deal_gold_deltas else None,
            "eval_mean_min_gpt": round(float(np.mean(min_gpts_eval)), 2) if min_gpts_eval else None,
            "eval_mean_bankrupt_turns": round(float(np.mean(bankrupt_eval)), 2) if bankrupt_eval else None,
        },
        "first_visible_military_warning_turn_mean": (
            round(float(np.mean(mil_warning_turns)), 2) if mil_warning_turns else None
        ),
        "military_warning_responses": dict(mil_warning_responses),
    }

    # --- 4. Multi-Victory & Rival Interruption ---
    apollo_offered = 0
    apollo_picked = 0
    ss_parts_offered = 0
    ss_parts_built = 0
    ss_parts_delivered = 0
    gp_hurry_wonder_fp = 0
    gp_ss_move_fp = 0
    rival_threat_counts: collections.Counter[str] = collections.Counter()
    rival_threat_turns: List[int] = []
    seat0_interruption_responses: collections.Counter[str] = collections.Counter()
    max_rival_wc_ratio_seen = 0.0
    pivotal_cs_gap_vals: List[float] = []
    max_rival_extra_caps = 0.0
    cap_retained_games = 0
    cap_checked_games = 0

    for g_idx, g_row in enumerate(game_records):
        cap_checked_games += 1
        if not bool(g_row.get("cap_lost", False)):
            cap_retained_games += 1
        stream = streams_by_game[g_idx] if g_idx < len(streams_by_game) else None
        if stream is None:
            apollo_offered += int(g_row.get("apollo_offered", 0) or 0)
            apollo_picked += int(g_row.get("apollo_picked", 0) or 0)
            ss_parts_offered += int(g_row.get("ss_parts_offered", 0) or 0)
            ss_parts_built += int(g_row.get("ss_parts_picked", 0) or 0)
            continue

        snaps_by_t = {int(w.turn): _extract_world_turn_snapshot(w) for w in stream.worlds if w.seat == seat}
        first_rv_t: Optional[int] = None
        seen_rv_types: set[str] = set()
        for t in sorted(snaps_by_t.keys()):
            sn = snaps_by_t[t]
            if sn["max_rival_wc_ratio"] > max_rival_wc_ratio_seen:
                max_rival_wc_ratio_seen = sn["max_rival_wc_ratio"]
            if sn["max_rival_extra_caps"] > max_rival_extra_caps:
                max_rival_extra_caps = sn["max_rival_extra_caps"]
            pivotal_cs_gap_vals.extend(sn["pivotal_cs_gaps"])
            if sn["rival_vic_threats"]:
                if first_rv_t is None:
                    first_rv_t = t
                seen_rv_types.update(sn["rival_vic_threats"])
        for rt in seen_rv_types:
            rival_threat_counts[rt] += 1
        if first_rv_t is not None:
            rival_threat_turns.append(first_rv_t)

        responded_space = False
        responded_war = False
        responded_congress = False

        for d in stream.decisions:
            if d.seat != seat or d.num_cands <= 0 or not (0 <= d.chosen_idx < d.num_cands):
                continue
            ch_v = int(d.cand_verb[d.chosen_idx])
            ch_f = d.cand_feat[d.chosen_idx]
            if d.sub_id == SUB_CITY_PRODUCTION:
                has_ap = any(_is_prod_apollo(int(d.cand_verb[j]), d.cand_feat[j]) for j in range(d.num_cands))
                has_ss = any(_is_prod_ss_part(int(d.cand_verb[j]), d.cand_feat[j]) for j in range(d.num_cands))
                if has_ap:
                    apollo_offered += 1
                    if _is_prod_apollo(ch_v, ch_f):
                        apollo_picked += 1
                if has_ss:
                    ss_parts_offered += 1
                    if _is_prod_ss_part(ch_v, ch_f):
                        ss_parts_built += 1
                        if first_rv_t is not None and int(d.turn) >= first_rv_t:
                            responded_space = True
            elif d.sub_id == SUB_GREAT_PEOPLE:
                f0 = float(ch_f[0])
                f2 = float(ch_f[2])
                f12 = float(ch_f[12])
                if _is_gp_true_ss_delivery(ch_v, ch_f):
                    ss_parts_delivered += 1
                    if first_rv_t is not None and int(d.turn) >= first_rv_t:
                        responded_space = True
                elif f12 > 0.75 and ch_v == VERB_GP_ACTIVE and f0 >= 9.0 and f2 >= 3.9:
                    gp_hurry_wonder_fp += 1
                elif f12 > 0.75 and ch_v == VERB_GP_MOVE and 3.7 <= f0 <= 3.9 and 2.7 <= f2 <= 2.9:
                    gp_ss_move_fp += 1
            elif first_rv_t is not None and int(d.turn) >= first_rv_t:
                if d.sub_id == SUB_DIPLOMACY_PROACTIVE and ch_v == VERB_DIPLO_HOSTILE:
                    responded_war = True
                elif d.sub_id == SUB_ESPIONAGE_CONGRESS and ch_v in (VERB_ESP_CONGRESS, VERB_ESP_INTEL):
                    responded_congress = True

        if first_rv_t is not None:
            if responded_war:
                seat0_interruption_responses["war_interruption"] += 1
            elif responded_congress:
                seat0_interruption_responses["congress_or_cs_counterplay"] += 1
            elif responded_space:
                seat0_interruption_responses["space_race_acceleration"] += 1
            else:
                seat0_interruption_responses["passive_no_interruption"] += 1

    delegate_gaps_eval = [float(g["delegate_gap"]) for g in game_records if g.get("delegate_gap") is not None]
    caps_captured_tot = sum(int(g.get("cities_captured", 0) or 0) for g in game_records)

    multi_victory = {
        "ss_delivery_definition": "SUB_GREAT_PEOPLE(14) verb==59 AND f12>0.75 AND 3.9<=f0<=4.15 AND 2.9<=f2<=3.15",
        "apollo_offered": apollo_offered,
        "apollo_picked": apollo_picked,
        "ss_parts_offered": ss_parts_offered,
        "ss_parts_built": ss_parts_built,
        "ss_parts_delivered": ss_parts_delivered,
        "ss_delivery_ratio": _safe_rate(ss_parts_delivered, ss_parts_built),
        "ss_false_positives_filtered": {
            "gp_hurry_wonder_excluded": gp_hurry_wonder_fp,
            "gp_ss_move_excluded": gp_ss_move_fp,
        },
        "capitals_held": {
            "seat0_capital_retained_games": cap_retained_games,
            "seat0_capital_checked_games": cap_checked_games,
            "seat0_capital_retained_rate": _safe_rate(cap_retained_games, cap_checked_games),
            "cities_captured_total": caps_captured_tot,
            "rival_max_extra_capitals_frac_seen": round(max_rival_extra_caps, 3),
        },
        "delegate_gap": {
            "max_rival_wc_vote_ratio": round(max_rival_wc_ratio_seen, 3),
            "estimated_delegate_gap_ratio": round(max(0.0, 1.0 - max_rival_wc_ratio_seen), 3)
            if max_rival_wc_ratio_seen > 0.0
            else None,
            "mean_pivotal_cs_influence_gap": (
                round(float(np.mean(pivotal_cs_gap_vals)), 1) if pivotal_cs_gap_vals else None
            ),
            "eval_mean_delegate_gap": (
                round(float(np.mean(delegate_gaps_eval)), 2) if delegate_gaps_eval else None
            ),
        },
        "rival_victory_progress_vs_response": {
            "rival_victory_threats_by_type": dict(rival_threat_counts),
            "first_rival_threat_turn_mean": (
                round(float(np.mean(rival_threat_turns)), 2) if rival_threat_turns else None
            ),
            "seat0_responses": dict(seat0_interruption_responses),
        },
    }

    return {
        "city_defense": city_defense,
        "civ_specialist_adaptation": civ_specialist,
        "diplomacy_relations": diplomacy_relations,
        "multi_victory_rival_interruption": multi_victory,
    }


# ============================================================================
# Top-Level Analyze Orchestrator & Markdown Renderer
# ============================================================================

def analyze_eval_directory(
    *,
    eval_dir: Path,
    cf_dir: Optional[Path] = None,
    difficulty: Optional[str] = None,
    seat: int = 0,
) -> Dict[str, Any]:
    """Run full Per-Loss Report + 4 Core Civ Telemetry Diagnostic Summaries."""
    all_games, global_traces = load_eval_directory(eval_dir, difficulty_filter=difficulty)
    cf_data = load_cf_directory(cf_dir)

    loss_cards: List[Dict[str, Any]] = []
    streams_by_game: List[Optional[FCT1Stream]] = []
    traces_by_game: List[List[Dict[str, Any]]] = []

    for g in all_games:
        is_win = bool(g.get("official_win", False))
        # If official_win is absent (e.g. standalone .fct1 dir), inspect outcome frame
        artifacts = discover_game_artifacts(eval_dir, g)
        if "official_win" not in g and artifacts["fct1_path"] is not None:
            st_check = read_fct1_stream(artifacts["fct1_path"], seat=seat, allow_truncated=True)
            oc = st_check.outcome_by_seat.get(seat)
            if oc is not None:
                is_win = bool(oc.won_flag)

        if not is_win:
            card, stream, traces = build_per_loss_card(
                game_row=g,
                eval_dir=eval_dir,
                global_traces=global_traces,
                cf_data=cf_data,
                seat=seat,
            )
            loss_cards.append(card)
            streams_by_game.append(stream)
            traces_by_game.append(traces)
        else:
            stream = (
                read_fct1_stream(artifacts["fct1_path"], seat=seat, allow_truncated=True)
                if (artifacts["fct1_path"] is not None and artifacts["fct1_path"].is_file())
                else None
            )
            traces = (
                load_jsonl(artifacts["override_trace_path"])
                if (artifacts["override_trace_path"] is not None and artifacts["override_trace_path"].is_file())
                else list(global_traces)
            )
            streams_by_game.append(stream)
            traces_by_game.append(traces)

    # Sort loss cards: Deity capital losses FIRST, then other capital losses, then by end_turn ascending
    loss_cards.sort(
        key=lambda c: (
            0 if (c["difficulty"] == "deity" and c["is_capital_loss"]) else (1 if c["is_capital_loss"] else 2),
            int(c["end_turn"] or 9999),
            str(c["map_key"]),
        )
    )

    telemetry = compute_four_core_telemetry_summaries(
        game_records=all_games,
        streams_by_game=streams_by_game,
        traces_by_game=traces_by_game,
        loss_cards=loss_cards,
        seat=seat,
    )

    cf_branches = cf_data.get("branches", [])
    return {
        "eval_dir": str(eval_dir),
        "cf_dir": str(cf_dir) if cf_dir is not None else None,
        "difficulty_filter": normalize_difficulty(difficulty) if difficulty and difficulty.lower() != "all" else "all",
        "seat": int(seat),
        "summary": {
            "n_game_records": len(all_games),
            "n_independent_maps": count_independent_maps(all_games),
            "n_loss_records": len(loss_cards),
            "n_unique_loss_maps": len({c["map_key"] for c in loss_cards}),
            "n_capital_losses": sum(1 for c in loss_cards if c["is_capital_loss"]),
            "n_tested_helpful_alternatives": sum(
                1 for c in loss_cards if c["first_helpful_alternative"].get("status") == "tested_helpful"
            ),
            "n_untested_candidate_forks": sum(
                1 for c in loss_cards if c["first_helpful_alternative"].get("status") == "untested_candidate_fork"
            ),
            "cf_branch_records": len(cf_branches),
            "cf_independent_maps": count_independent_maps(cf_branches) if cf_branches else 0,
        },
        "loss_cards": loss_cards,
        "telemetry_summaries": telemetry,
    }


def render_analyze_markdown(report: Mapping[str, Any]) -> str:
    s = report["summary"]
    t = report["telemetry_summaries"]
    lines: List[str] = [
        f"# Per-Loss Forensic Report (`difficulty={report['difficulty_filter']}`)",
        "",
        (
            f"- **Independent Maps:** `{s['n_independent_maps']}` (`{s['n_game_records']}` game records) | "
            f"**Losses:** `{s['n_loss_records']}` across `{s['n_unique_loss_maps']}` unique maps "
            f"(`{s['n_capital_losses']}` capital losses)"
        ),
        (
            f"- **Counterfactual Coverage:** `{s['n_tested_helpful_alternatives']}` losses with verified helpful alternative | "
            f"`{s['n_untested_candidate_forks']}` untested (ready-to-run fork specs emitted) | "
            f"CF branches=`{s['cf_branch_records']}` across `{s['cf_independent_maps']}` independent maps"
        ),
        "",
        "## Four Core Civ Telemetry Diagnostic Summaries",
        "",
        "### 1. City Defense",
    ]
    cd = t["city_defense"]
    lines.append(
        f"- Visible threat games: `{cd['games_with_visible_threat']}/{cd['games_analyzed']}` | "
        f"Mean first warning: `T{cd['mean_first_visible_threat_turn']}` | "
        f"Mean turns to attack/loss: `{cd['mean_turns_to_attack_or_loss']}` | "
        f"Mean defenders available: `{cd['mean_defenders_available']}`"
    )
    lines.append(
        f"- Defensive moves legal: `{cd['defensive_moves_legal']}` | "
        f"Survived pruning: `{cd['defensive_moves_survived_pruning']}` ({_fmt_pct(cd['pruning_survival_rate'])}) | "
        f"`K>64` pruned: `{cd['pruned_by_k64_truncation']}` | "
        f"`EmergencyInterruptFilter` pruned: `{cd['pruned_by_emergency_interrupt']}`"
    )
    lines.append(
        f"- Defenders reaching defensive tile: `{cd['defenders_reaching_defensive_tile']}` "
        f"({_fmt_pct(cd['defenders_reaching_defensive_tile_rate'])}) | "
        f"Wonder picks under threat: `{cd['actual_moves']['wonder_picks_under_threat']}` | "
        f"Outcomes: `{cd['city_outcomes']}`"
    )

    cs = t["civ_specialist_adaptation"]
    lines.extend(
        [
            "",
            "### 2. Civ & Specialist Adaptation (`SLOT_CIV_TRAIT`)",
            (
                f"- Open-slot decisions: `{cs['open_slot_decisions']}` | "
                f"Staffed: `{cs['staffed_decisions']}` ({_fmt_pct(cs['overall_staff_rate'])}) | "
                f"Strip overrides: `{cs['specialist_strip_overrides']}` | "
                f"Sci delta: `{cs['science_delta_staffed_vs_unstaffed']}` | "
                f"Growth delta: `{cs['growth_delta_staffed_vs_unstaffed']}`"
            ),
        ]
    )
    for civ_lbl, cb in cs["by_civ_trait"].items():
        lines.append(
            f"  - `{civ_lbl}`: staffed `{cb['staffed_decisions']}/{cb['open_slot_decisions']}` "
            f"({_fmt_pct(cb['staff_rate'])}), food_surplus=`{cb['mean_food_surplus']}`, "
            f"under_threat=`{cb['under_threat_decisions']}`"
        )

    dp = t["diplomacy_relations"]
    lines.extend(
        [
            "",
            "### 3. Diplomacy & Relations",
            (
                f"- Deals offered: `{dp['deals_offered']}` | Accepted: `{dp['deals_accepted']}` "
                f"({_fmt_pct(dp['deal_acceptance_rate'])}) | Rejected/Waited: `{dp['deals_rejected_or_waited']}` | "
                f"Hostile: `{dp['hostile_actions']}` | `INT_MAX` kills: `{dp['int_max_sentinel_kills']}`"
            ),
            (
                f"- Relations (rival-turns): DoF=`{dp['relationship_status']['dof_rival_turns']}`, "
                f"Denounced=`{dp['relationship_status']['denounced_rival_turns']}`, "
                f"War=`{dp['relationship_status']['at_war_rival_turns']}` | "
                f"Realized GPT=`{dp['realized_gold']['mean_gpt']}` | "
                f"First mil warning: `T{dp['first_visible_military_warning_turn_mean']}` "
                f"responses=`{dp['military_warning_responses']}`"
            ),
        ]
    )

    mv = t["multi_victory_rival_interruption"]
    lines.extend(
        [
            "",
            "### 4. Multi-Victory & Rival Interruption",
            (
                f"- Spaceship funnel (fixed `verb==59, f0~=4.0, f2~=3.0`): "
                f"Apollo `{mv['apollo_picked']}/{mv['apollo_offered']}`, "
                f"SS built `{mv['ss_parts_built']}/{mv['ss_parts_offered']}`, "
                f"SS delivered `{mv['ss_parts_delivered']}` ({_fmt_pct(mv['ss_delivery_ratio'])}) | "
                f"Filtered false positives: `{mv['ss_false_positives_filtered']}`"
            ),
            (
                f"- Capitals retained: `{mv['capitals_held']['seat0_capital_retained_games']}/"
                f"{mv['capitals_held']['seat0_capital_checked_games']}` | "
                f"Max rival UN vote ratio: `{mv['delegate_gap']['max_rival_wc_vote_ratio']}` | "
                f"Rival threats: `{mv['rival_victory_progress_vs_response']['rival_victory_threats_by_type']}` | "
                f"Seat-0 responses: `{mv['rival_victory_progress_vs_response']['seat0_responses']}`"
            ),
            "",
            "## Per-Loss Cards",
        ]
    )

    for idx, card in enumerate(report["loss_cards"], start=1):
        w = card["earliest_visible_warning"]
        alt = card["first_helpful_alternative"]
        rep = card["replay_and_branch_diff"]
        lines.append("")
        lines.append(
            f"### Loss #{idx}: `{card['difficulty'].upper()}` Seed `{card['map_seed']}` "
            f"(`{card['map']}`, `{card['loss_cause']}`, T{card['end_turn']})"
        )
        lines.append("")
        lines.append("1. **Earliest Visible Warning (Strict FoW, Seat 0 only):**")
        lines.append(
            f"   - `first_visible_threat_turn`: `T{w['first_visible_threat_turn']}` | "
            f"`turns_until_loss_or_attack`: `{w['turns_until_loss_or_attack']}` | "
            f"`city_outcome`: `{w['city_outcome']}`"
        )
        lines.append(
            f"   - `defenders_available`: `{w['defenders_available']}` (near cap: `{w['defenders_near_capital']}`) | "
            f"`defensive_moves_legal`: `{w['defensive_moves_legal']}` | "
            f"`defensive_moves_survived_pruning`: `{w['defensive_moves_survived_pruning']}` "
            f"(K>64 pruned=`{w['pruned_by_k64_truncation']}`, EmergencyInterrupt=`{w['pruned_by_emergency_interrupt']}`)"
        )
        act_preview = ", ".join(
            f"T{a['turn']} {a['subsystem']}:{a['action']}" for a in w["actual_actions_taken"][:5]
        ) or "none"
        lines.append(
            f"   - `actual_actions_taken`: {act_preview} | "
            f"`built_wonder_while_threatened={w['built_wonder_while_threatened']}` | "
            f"`stayed_put_or_skipped={w['stayed_put_or_skipped_while_threatened']}`"
        )

        lines.append("2. **First Decision Where a Tested Alternative Helped:**")
        if alt["status"] == "tested_helpful":
            dlt = alt["causal_deltas"]
            lines.append(
                f"   - `T{alt['turn']}` `{alt['subsystem']}`: **`{alt['chosen_action']} -> {alt['alt_action']}`** "
                f"(arm=`{alt['intervention']}`)"
            )
            lines.append(
                f"   - Causal delta: `outcome_flip={dlt['outcome_flip']}`, "
                f"`capital_retained={dlt['capital_retained']}`, "
                f"`survival_delta_turns={dlt['survival_delta_turns']:+d}`, "
                f"`science_delta={dlt['science_delta']}` "
                f"(`{dlt['baseline_outcome']} -> {dlt['alt_outcome']}`)"
            )
        else:
            lines.append(
                f"   - Status: `{alt['status']}` | "
                f"`untested_candidate_fork_turn`: `T{alt['untested_candidate_fork_turn']}` | "
                f"Ready fork target: `{alt['ready_to_run_fork_spec']['target_subsystem']}`"
            )

        lines.append("3. **Replay Link & Turn-by-Turn Branch Diff:**")
        lines.append(f"   - Inspect command: `{rep['replay_command']}`")
        lines.append("")
        lines.append(rep["turn_diff_markdown"])

    return "\n".join(lines) + "\n"


# ============================================================================
# Opportunity-Frequency x Causal-Impact Backlog Ranker
# ============================================================================

def _aggregate_turn0_opportunity_by_map(
    item: Mapping[str, Any],
) -> Tuple[Dict[Tuple[str, str], List[float]], int]:
    """Group Turn-0 opportunity records strictly by `(difficulty, map_seed)`.

    Returns `(map_to_single_map_value, n_raw_records)` where EACH unique independent
    `(difficulty, map_seed)` contributes EXACTLY ONE cluster entry `[map_indicator]`,
    so 16 branches from 1 save count as `N_independent_maps = 1`.
    """
    obs = item.get("turn0_observations") or item.get("opportunity_observations")
    if isinstance(obs, list) and obs:
        grouped: Dict[Tuple[str, str], List[float]] = {}
        for i, row in enumerate(obs):
            if not isinstance(row, Mapping):
                continue
            key = extract_map_key_from_record(row, i)
            val_raw = row.get("occurred", row.get("opportunity", row.get("hit", row.get("value", 0.0))))
            val = 1.0 if (isinstance(val_raw, bool) and val_raw) else (0.0 if isinstance(val_raw, bool) else float(val_raw))
            grouped.setdefault(key, []).append(val)
        # Collapse branches within each independent map to 1 map-level rate so weight == 1 per map!
        collapsed = {k: [float(np.mean(vs))] for k, vs in grouped.items()}
        return collapsed, len(obs)

    # Compact summary fallback: explicit counts `n_opp_hits` / `n_independent_maps`
    n_maps = int(item.get("n_independent_maps", item.get("n_maps", 0)) or 0)
    if n_maps > 0:
        if "n_opp_hits" in item:
            hits = int(item["n_opp_hits"])
        else:
            rate = float(item.get("opportunity_rate_turn0", item.get("opportunity_rate", 0.0)) or 0.0)
            hits = int(round(rate * n_maps))
        hits = max(0, min(n_maps, hits))
        diff = normalize_difficulty(item.get("difficulty", "deity"))
        collapsed = {
            (diff, f"map_{i}"): [1.0 if i < hits else 0.0]
            for i in range(n_maps)
        }
        return collapsed, n_maps

    return {}, 0


def _aggregate_causal_lift_by_map(
    item: Mapping[str, Any],
) -> Tuple[Dict[Tuple[str, str], List[float]], Dict[Tuple[str, str], List[float]], Dict[Tuple[str, str], List[float]], int]:
    """Group matched-replay causal lift records strictly by `(difficulty, map_seed)`."""
    obs = item.get("causal_observations") or item.get("matched_replays") or item.get("lift_observations")
    if isinstance(obs, list) and obs:
        lifts_raw: Dict[Tuple[str, str], List[float]] = {}
        base_raw: Dict[Tuple[str, str], List[float]] = {}
        cand_raw: Dict[Tuple[str, str], List[float]] = {}
        for i, row in enumerate(obs):
            if not isinstance(row, Mapping):
                continue
            key = extract_map_key_from_record(row, i)
            if "lift" in row or "delta" in row:
                lift_v = float(row.get("lift", row.get("delta", 0.0)))
                lifts_raw.setdefault(key, []).append(lift_v)
                if "baseline" in row and "candidate" in row:
                    base_raw.setdefault(key, []).append(float(row["baseline"]))
                    cand_raw.setdefault(key, []).append(float(row["candidate"]))
            elif "baseline" in row and "candidate" in row:
                b_v = float(row["baseline"])
                c_v = float(row["candidate"])
                base_raw.setdefault(key, []).append(b_v)
                cand_raw.setdefault(key, []).append(c_v)
                lifts_raw.setdefault(key, []).append(c_v - b_v)
        # Collapse branches within each independent map to 1 map-level lift!
        lifts_col = {k: [float(np.mean(vs))] for k, vs in lifts_raw.items()}
        base_col = {k: [float(np.mean(vs))] for k, vs in base_raw.items()}
        cand_col = {k: [float(np.mean(vs))] for k, vs in cand_raw.items()}
        return lifts_col, base_col, cand_col, len(obs)

    by_map = item.get("causal_lifts_by_map")
    if isinstance(by_map, Mapping) and by_map:
        diff = normalize_difficulty(item.get("difficulty", "deity"))
        lifts_col = {}
        raw_cnt = 0
        for mk, mv in by_map.items():
            key = independent_map_key(diff, mk)
            if isinstance(mv, (list, tuple)):
                raw_cnt += len(mv)
                lifts_col[key] = [float(np.mean([float(x) for x in mv]))] if mv else [0.0]
            else:
                raw_cnt += 1
                lifts_col[key] = [float(mv)]
        return lifts_col, {}, {}, raw_cnt

    if "mean_causal_lift" in item:
        n_l = max(1, int(item.get("n_lift_maps", item.get("n_independent_maps", 1)) or 1))
        diff = normalize_difficulty(item.get("difficulty", "deity"))
        v = float(item["mean_causal_lift"])
        lifts_col = {(diff, f"lift_map_{i}"): [v] for i in range(n_l)}
        return lifts_col, {}, {}, n_l

    return {}, {}, {}, 0


def rank_opportunities(
    opportunities: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Rank training ideas by `priority_score = opportunity_rate_turn0 * mean_causal_lift` with 95% CIs."""
    ranked: List[Dict[str, Any]] = []
    rng = np.random.default_rng(int(rng_seed))

    for idx, item in enumerate(opportunities):
        name = str(item.get("name", item.get("id", f"idea_{idx}")))
        description = str(item.get("description", ""))
        subsystem = str(item.get("subsystem", "unknown"))

        opp_by_map, n_raw_opp = _aggregate_turn0_opportunity_by_map(item)
        lift_by_map, base_by_map, cand_by_map, n_raw_lift = _aggregate_causal_lift_by_map(item)

        n_maps_opp = len(opp_by_map)
        n_maps_lift = len(lift_by_map)

        # Opportunity rate + 95% Wilson CI & clustered bootstrap CI via stats_ci
        opp_mean, opp_boot_lo, opp_boot_hi, _, _ = stats_ci.clustered_bootstrap_ci(
            opp_by_map, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed + idx
        )
        if not math.isfinite(opp_mean):
            opp_mean = float(item.get("opportunity_rate_turn0", item.get("opportunity_rate", 0.0)) or 0.0)
        opp_hits = sum(vs[0] for vs in opp_by_map.values()) if n_maps_opp > 0 else 0.0
        w_lo, w_hi = wilson_ci_95(opp_hits, n_maps_opp) if n_maps_opp > 0 else (opp_mean, opp_mean)

        # Causal lift + 95% bootstrap CI via stats_ci
        mcnemar_p: Optional[float] = None
        if base_by_map and cand_by_map and len(base_by_map) == len(cand_by_map):
            paired_res = stats_ci.paired_delta_bootstrap_ci(
                base_by_map, cand_by_map, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed + 1000 + idx
            )
            lift_mean = float(paired_res["delta"])
            lift_lo = float(paired_res["ci_lo"])
            lift_hi = float(paired_res["ci_hi"])
            mcnemar_p = paired_res["mcnemar_p"]
        else:
            lift_mean, lift_lo, lift_hi, _, _ = stats_ci.clustered_bootstrap_ci(
                lift_by_map, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed + 1000 + idx
            )
        if not math.isfinite(lift_mean):
            lift_mean = float(item.get("mean_causal_lift", 0.0) or 0.0)
            lift_lo = lift_hi = lift_mean

        priority_score = float(opp_mean * lift_mean)

        # Priority score 95% CI: coupled bootstrap over independent maps when >= 2 maps each,
        # else conservative Wilson x lift interval!
        if n_maps_opp >= 2 and n_maps_lift >= 2:
            opp_keys = sorted(opp_by_map.keys())
            lift_keys = sorted(lift_by_map.keys())
            opp_arr = np.array([opp_by_map[k][0] for k in opp_keys], dtype=np.float64)
            lift_arr = np.array([lift_by_map[k][0] for k in lift_keys], dtype=np.float64)
            if opp_keys == lift_keys:
                boot_idx = rng.integers(0, n_maps_opp, size=(int(n_boot), n_maps_opp))
                boot_opp = opp_arr[boot_idx].mean(axis=1)
                boot_lift = lift_arr[boot_idx].mean(axis=1)
            else:
                opp_idx = rng.integers(0, n_maps_opp, size=(int(n_boot), n_maps_opp))
                lift_idx = rng.integers(0, n_maps_lift, size=(int(n_boot), n_maps_lift))
                boot_opp = opp_arr[opp_idx].mean(axis=1)
                boot_lift = lift_arr[lift_idx].mean(axis=1)
            boot_prio = boot_opp * boot_lift
            prio_lo = float(np.quantile(boot_prio, alpha / 2.0))
            prio_hi = float(np.quantile(boot_prio, 1.0 - alpha / 2.0))
        else:
            corners = [w_lo * lift_lo, w_lo * lift_hi, w_hi * lift_lo, w_hi * lift_hi]
            finite_c = [c for c in corners if math.isfinite(c)]
            prio_lo = float(min(finite_c)) if finite_c else priority_score
            prio_hi = float(max(finite_c)) if finite_c else priority_score

        ranked.append(
            {
                "name": name,
                "subsystem": subsystem,
                "description": description,
                "priority_score": round(priority_score, 6),
                "priority_ci_lo": round(prio_lo, 6),
                "priority_ci_hi": round(prio_hi, 6),
                "priority_formatted": stats_ci.format_metric_ci(
                    priority_score, prio_lo, prio_hi, as_pct=True, signed=True
                ),
                "opportunity_rate_turn0": round(opp_mean, 6),
                "opportunity_wilson_ci95": [round(w_lo, 6), round(w_hi, 6)],
                "opportunity_bootstrap_ci95": [
                    round(opp_boot_lo, 6) if math.isfinite(opp_boot_lo) else round(w_lo, 6),
                    round(opp_boot_hi, 6) if math.isfinite(opp_boot_hi) else round(w_hi, 6),
                ],
                "opportunity_formatted": stats_ci.format_metric_ci(opp_mean, w_lo, w_hi, as_pct=True),
                "mean_causal_lift": round(lift_mean, 6),
                "causal_lift_ci95": [round(lift_lo, 6), round(lift_hi, 6)],
                "causal_lift_formatted": stats_ci.format_metric_ci(
                    lift_mean, lift_lo, lift_hi, as_pct=True, signed=True
                ),
                "mcnemar_p": round(float(mcnemar_p), 5) if mcnemar_p is not None else None,
                "n_independent_maps_opp": n_maps_opp,
                "n_raw_opp_records": n_raw_opp,
                "n_independent_maps_lift": n_maps_lift,
                "n_raw_lift_records": n_raw_lift,
            }
        )

    ranked.sort(
        key=lambda r: (
            -float(r["priority_score"]),
            -float(r["priority_ci_lo"]),
            -float(r["opportunity_rate_turn0"]),
            str(r["name"]),
        )
    )
    for rank_i, row in enumerate(ranked, start=1):
        row["rank"] = rank_i

    return {
        "n_ideas": len(ranked),
        "formula": "priority_score = opportunity_rate_turn0 * mean_causal_lift (grouped strictly by unique (difficulty, map_seed))",
        "ranked_backlog": ranked,
    }


def render_rank_markdown(rank_report: Mapping[str, Any]) -> str:
    lines = [
        "# Opportunity-Frequency x Causal-Impact Backlog Ranking",
        "",
        f"> `{rank_report['formula']}`",
        "",
        "| Rank | Training Idea | Subsystem | Opp Rate (Turn-0, 95% Wilson CI) | Causal Lift (95% CI) | Priority ROI (95% CI) | Indep Maps (Opp / Lift) |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for r in rank_report["ranked_backlog"]:
        lines.append(
            f"| {r['rank']} | **{r['name']}** | `{r['subsystem']}` | "
            f"{r['opportunity_formatted']} | {r['causal_lift_formatted']} | "
            f"**{r['priority_formatted']}** | "
            f"{r['n_independent_maps_opp']} ({r['n_raw_opp_records']} raw) / "
            f"{r['n_independent_maps_lift']} ({r['n_raw_lift_records']} raw) |"
        )
    return "\n".join(lines) + "\n"


# ============================================================================
# CLI Entrypoint
# ============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Per-Loss Forensic Report & Opportunity-Impact Backlog Prioritizer"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: analyze
    p_an = subparsers.add_parser(
        "analyze",
        help="Generate Per-Loss Report (3 required entries) + 4 Core Civ Telemetry Summaries",
    )
    p_an.add_argument("--eval-dir", required=True, help="Directory with eval_games.jsonl and/or replay subdirs")
    p_an.add_argument("--cf-dir", default="", help="Optional fc_cf_engine.py output directory for paired forks")
    p_an.add_argument("--difficulty", default="all", help="Filter difficulty (e.g. deity, immortal, all)")
    p_an.add_argument("--seat", type=int, default=0, help="Target seat for strict FoW analysis (default: 0)")
    p_an.add_argument("--out-md", default="", help="Optional output path for Markdown report")
    p_an.add_argument("--out-json", default="", help="Optional output path for JSON report")

    # Subcommand: rank
    p_rk = subparsers.add_parser(
        "rank",
        help="Rank training ideas by Turn-0 Opportunity Frequency x Causal Impact with 95%% CIs",
    )
    p_rk.add_argument("--opportunities", required=True, help="JSON file of opportunity & causal lift records")
    p_rk.add_argument("--out-md", default="", help="Optional output path for Markdown ROI ranking")
    p_rk.add_argument("--out-json", default="", help="Optional output path for JSON ROI ranking")
    p_rk.add_argument("--n-boot", type=int, default=2000, help="Bootstrap replicates (default: 2000)")
    p_rk.add_argument("--rng-seed", type=int, default=42, help="Bootstrap RNG seed (default: 42)")

    args = parser.parse_args(argv)

    if args.command == "analyze":
        report = analyze_eval_directory(
            eval_dir=Path(args.eval_dir),
            cf_dir=Path(args.cf_dir) if args.cf_dir else None,
            difficulty=args.difficulty,
            seat=int(args.seat),
        )
        md_text = render_analyze_markdown(report)
        if args.out_json:
            jp = Path(args.out_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.out_md:
            mp = Path(args.out_md)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(md_text, encoding="utf-8")
        else:
            print(md_text)
        return 0

    if args.command == "rank":
        raw_obj = json.loads(Path(args.opportunities).read_text(encoding="utf-8"))
        if isinstance(raw_obj, dict):
            items = raw_obj.get("opportunities", raw_obj.get("ideas", []))
        elif isinstance(raw_obj, list):
            items = raw_obj
        else:
            raise ValueError("Opportunities JSON must be a list or dict containing 'opportunities'")

        rank_report = rank_opportunities(
            items,
            n_boot=int(args.n_boot),
            rng_seed=int(args.rng_seed),
        )
        md_text = render_rank_markdown(rank_report)
        if args.out_json:
            jp = Path(args.out_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(rank_report, indent=2) + "\n", encoding="utf-8")
        if args.out_md:
            mp = Path(args.out_md)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(md_text, encoding="utf-8")
        else:
            print(md_text)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
