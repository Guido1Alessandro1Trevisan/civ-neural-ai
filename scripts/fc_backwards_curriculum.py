#!/usr/bin/env python3
"""Breakthrough #4: Backwards Curriculum Engine (`scripts/fc_backwards_curriculum.py`).

Implements a 3-stage backwards short-horizon curriculum for 100% exact native `v22`
Civ V: BNW (`cp_leak = 0`, zero-cheat strict Seat-0 Fog-of-War):

    Stage E (Endgame Space)        : T210..T250 -> T320  (~70-110 turns, 3.3x-5.1x shorter)
      Focus: SUB_RESEARCH (0) | SUB_CITY_PRODUCTION (1) | SUB_CITY_CITIZENS (2) | SUB_GREAT_PEOPLE (14)
      Goal : Apollo + 6 SS Parts + Spaceship Launch, solvency-guarded (`delta_bankr <= 0`),
             strict Non-Time Space Win scoring + exact `verb==59` SS-part parsing.

    Stage M (Midgame Rationalism)  : T110..T160 -> T220  (~60-110 turns, 3.3x-6.0x shorter)
      Focus: SUB_CITY_PRODUCTION (1) | SUB_CITY_CITIZENS (2) | SUB_POLICY_CIVICS (6) | SUB_GREAT_PEOPLE (14)
      Goal : Scientist staffing, Rationalism, and handing off high-science solvent T220 states
             (with optional Stage-E critic value handoff).

    Stage O (Opening Deity Surv.)  : T15..T75   -> T120  (~45-105 turns, 3.4x-8.0x shorter)
      Focus: SUB_RESEARCH (0) | SUB_CITY_PRODUCTION (1) | SUB_CITY_PURCHASE (3) | SUB_MILITARY_OP (10) | SUB_UNIT_ORDER (11)
      Goal : Survive early Deity rushes (`capital_alive == 1`), 3-4 cities, Workers,
             National College, and T120 science velocity without bankruptcy.

Also provides:
  - Exact horizon math (`sim_turns = max(1, target_turn - save_t)`) that NEVER overshoots T360/T425.
  - Exact `.fct1` `ss_parts_added` parsing (`verb == 59 and 3.9 <= f0 <= 4.15 and 2.9 <= f2 <= 3.15 and f12 > 0.75`).
  - Strict map-level disjointness (`MapLeakageError` on any overlap with held-out eval seeds
    or reserved `898xxx` / `899xxx` / `900xxx` blocked/virgin/sealed ranges).
  - Solvency guard (`delta_bankr <= 0`) + strict `cp_leak == 0` Stage Gate & Replay Stitcher
    (`stitch_curriculum_batches`) producing stage-balanced compact `.npz` replay datasets ready
    for `fc_gpu_batch_triage.py` / `fc_fast_loop.py` / `fc_real_bnw_rl.py train`.
  - `--dry-run` local zero-VM full pipeline validation AND real multi-VM Spot execution with
    unconditional `finally:` VM auto-stop (`$0.00/hr`).

Zero `torch` dependency at import time.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
import gzip
import hashlib
import json
import math
import os
import shlex
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_build_preserve_bank as bm  # noqa: E402
import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_loss_report as loss_rep  # noqa: E402


# ============================================================================
# Exact C++ v22 Subsystem Enum IDs (`cpp/policy/CivFullControlCore.h:61-78`)
# ============================================================================
SUB_RESEARCH: int = loss_rep.SUB_RESEARCH                        # 0 (Tech)
SUB_TECH: int = SUB_RESEARCH                                     # Alias for readability
SUB_CITY_PRODUCTION: int = loss_rep.SUB_CITY_PRODUCTION          # 1
SUB_CITY_CITIZENS: int = loss_rep.SUB_CITY_CITIZENS              # 2
SUB_CITY_PURCHASE: int = loss_rep.SUB_CITY_PURCHASE              # 3
SUB_CITY_COMBAT: int = loss_rep.SUB_CITY_COMBAT                  # 4
SUB_CITY_CONQUEST: int = loss_rep.SUB_CITY_CONQUEST              # 5
SUB_POLICY_CIVICS: int = loss_rep.SUB_POLICY_CIVICS              # 6
SUB_RELIGION: int = loss_rep.SUB_RELIGION                        # 7
SUB_TRADE_ROUTE: int = loss_rep.SUB_TRADE_ROUTE                  # 8
SUB_SETTLER_WORKER: int = loss_rep.SUB_SETTLER_WORKER            # 9
SUB_MILITARY_OP: int = loss_rep.SUB_MILITARY_OP                  # 10
SUB_UNIT_ORDER: int = loss_rep.SUB_UNIT_ORDER                    # 11
SUB_DIPLOMACY_PROACTIVE: int = loss_rep.SUB_DIPLOMACY_PROACTIVE  # 12
SUB_ESPIONAGE_CONGRESS: int = loss_rep.SUB_ESPIONAGE_CONGRESS    # 13
SUB_GREAT_PEOPLE: int = loss_rep.SUB_GREAT_PEOPLE                # 14
N_SUBSYSTEMS: int = bm.N_SUBSYSTEMS                              # 15

# C++ v22 Finite-Window Plan Env Controls (`cpp/policy/CivFullControlCore.h:2443-2447`)
ENV_PLAN_START_TURN: str = "CIV5_FC_PLAN_START_TURN"
ENV_PLAN_END_TURN: str = "CIV5_FC_PLAN_END_TURN"
ENV_PLAN_SUB_MASK: str = "CIV5_FC_PLAN_SUB_MASK"
ENV_PLAN_BIAS: str = "CIV5_FC_PLAN_BIAS"
ENV_PLAN_BIAS_STRENGTH: str = "CIV5_FC_PLAN_BIAS_STRENGTH"

ALLOWED_PLAN_BIASES: FrozenSet[str] = frozenset(
    {"none", "buy_defender", "reposition_units", "buy_and_reposition"}
)
FORBIDDEN_CHEAT_OR_PROBE_ENV_KEYS: FrozenSet[str] = frozenset(
    {
        "CIV5_FC_TEACHER_MASK",
        "CIV5_FC_PROBE1_FORCE_MODE",
        "CIV5_FC_PROBE_TURN",
        "CIV5_FC_REPLAY_SCRIPT",
        "CIV5_DEBUG_REVEAL_MAP",
        "CIV5_REVEAL_ALL",
        "CIV5_OMNISCIENT",
    }
)

# Runtime & Fleet Defaults
DEFAULT_BINARY: str = os.environ.get(
    "CIV5_HEADLESS_BIN",
    "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2",
)
DEFAULT_DB: str = fleet.DEFAULT_DB
DEFAULT_LUA: str = fleet.DEFAULT_LUA
DEFAULT_CHECKPOINT: str = "weights/milestones/cf_trade_plus_sci_safe_c6.cvfc"
DEFAULT_PRESERVE_BANK: str = "data/real_bnw_v20_bank/preserve_bank_820001_820012.npz"
DEFAULT_MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

# Hard turn cap & reference full-game Turn-0 horizon
MAX_OFFICIAL_TURN: int = 360
FULL_GAME_HORIZON_TURNS: int = 360

# Strictly blocked / virgin / sealed evaluation seed ranges (NEVER allowed in training!)
BLOCKED_898_RANGE: Tuple[int, int] = (898000, 898999)
VIRGIN_899_RANGE: Tuple[int, int] = (899000, 899999)
SEALED_900_RANGE: Tuple[int, int] = (900000, 900999)
RESERVED_SEED_RANGES: Tuple[Tuple[str, int, int], ...] = (
    ("blocked_898xxx", BLOCKED_898_RANGE[0], BLOCKED_898_RANGE[1]),
    ("virgin_899xxx", VIRGIN_899_RANGE[0], VIRGIN_899_RANGE[1]),
    ("sealed_900xxx", SEALED_900_RANGE[0], SEALED_900_RANGE[1]),
)

# Safe default training seed block (strictly disjoint from 898xxx / 899xxx / 900xxx)
DEFAULT_CURRICULUM_SEED_START: int = 892001

DIFFICULTY_TO_HANDICAP: Dict[str, str] = {
    "prince": "HANDICAP_PRINCE",
    "king": "HANDICAP_KING",
    "emperor": "HANDICAP_EMPEROR",
    "immortal": "HANDICAP_IMMORTAL",
    "deity": "HANDICAP_DEITY",
}
DIFFICULTY_TO_ID: Dict[str, int] = {
    "prince": 0,
    "king": 1,
    "emperor": 2,
    "immortal": 3,
    "deity": 4,
    "selfplay": 5,
}

# Outcome encoding matching `fc_real_bnw_rl.py` & `run_discovery_wave_equal_budget.py`
OUTCOME_OFFICIAL_NON_TIME_WIN: int = 2
OUTCOME_OFFICIAL_TIME_WIN: int = 1
OUTCOME_SURVIVED_LOSS: int = 0
OUTCOME_ELIMINATED: int = -1

# Exact `.fct1` binary record structs (aligned with `fc_eval.py`)
_FCT1_HDR = struct.Struct("<6I")
_FCT1_FTYPE = struct.Struct("<I")
_FCT1_WMETA = struct.Struct("<Iii2h4B")
_FCT1_DMETA = struct.Struct("<2i4BI4h2f")
FCT1_FLAG_VARLEN_WORLD: int = 1
VALID_WORLD_BUCKETS: Tuple[int, ...] = (64, 96, 128, 192)

# Canonical v23..v26 engine profiles & 8 `v26_space_conv` env flags forwarded to remote workers
VALID_ENGINE_PROFILES: Tuple[str, ...] = (
    "auto",
    "v22",
    "v24",
    "v25",
    "v25_2",
    "v25_3",
    "v26_varlen",
    "v26_space_conv",
    "v26_space_conv_r5",
)
V26_SPACE_CONV_ENV_KEYS: Tuple[str, ...] = (
    "CIV5_FC_V23_INTERFACE",
    "CIV5_FC_V24_PLAN_PERSIST",
    "CIV5_FC_V24_PLAN_EMA",
    "CIV5_FC_V24_RIVAL_OBS",
    "CIV5_FC_V25_NAVAL_ECON",
    "CIV5_FC_V25_SAFE_EMERG_SS",
    "CIV5_FC_VARLEN_WORLD",
    "CIV5_FC_V26_SPACE_CONV",
)
V26_SPACE_CONV_ENV_DEFAULTS: Dict[str, str] = {
    "CIV5_FC_V23_INTERFACE": "1",
    "CIV5_FC_V24_PLAN_PERSIST": "1",
    "CIV5_FC_V24_PLAN_EMA": "0.15",
    "CIV5_FC_V24_RIVAL_OBS": "1",
    "CIV5_FC_V25_NAVAL_ECON": "1",
    "CIV5_FC_V25_SAFE_EMERG_SS": "0",
    "CIV5_FC_VARLEN_WORLD": "1",
    "CIV5_FC_V26_SPACE_CONV": "1",
}
V26_VARLEN_ENV_DEFAULTS: Dict[str, str] = {
    **V26_SPACE_CONV_ENV_DEFAULTS,
    "CIV5_FC_V26_SPACE_CONV": "0",
}
ENGINE_PROFILE_ENV_DEFAULTS: Dict[str, Dict[str, str]] = {
    "v22": {},
    "v24": {
        "CIV5_FC_V23_INTERFACE": "1",
        "CIV5_FC_V24_PLAN_PERSIST": "1",
        "CIV5_FC_V24_PLAN_EMA": "0.15",
        "CIV5_FC_V24_RIVAL_OBS": "1",
    },
    "v25": {
        "CIV5_FC_V23_INTERFACE": "1",
        "CIV5_FC_V24_PLAN_PERSIST": "1",
        "CIV5_FC_V24_PLAN_EMA": "0.15",
        "CIV5_FC_V24_RIVAL_OBS": "1",
        "CIV5_FC_V25_NAVAL_ECON": "1",
    },
    "v25_2": {
        "CIV5_FC_V23_INTERFACE": "1",
        "CIV5_FC_V24_PLAN_PERSIST": "1",
        "CIV5_FC_V24_PLAN_EMA": "0.15",
        "CIV5_FC_V24_RIVAL_OBS": "1",
        "CIV5_FC_V25_NAVAL_ECON": "1",
        "CIV5_FC_V25_SAFE_EMERG_SS": "0",
    },
    "v25_3": {
        "CIV5_FC_V23_INTERFACE": "1",
        "CIV5_FC_V24_PLAN_PERSIST": "1",
        "CIV5_FC_V24_PLAN_EMA": "0.15",
        "CIV5_FC_V24_RIVAL_OBS": "1",
        "CIV5_FC_V25_NAVAL_ECON": "1",
        "CIV5_FC_V25_SAFE_EMERG_SS": "0",
    },
    "v26_varlen": dict(V26_VARLEN_ENV_DEFAULTS),
    "v26_space_conv": dict(V26_SPACE_CONV_ENV_DEFAULTS),
    "v26_space_conv_r5": {
        **V26_SPACE_CONV_ENV_DEFAULTS,
        "CIV5_FC_REWARD_V5_SURV": "1",
    },
}

# Canonical backwards execution order
BACKWARDS_STAGE_ORDER: Tuple[str, ...] = ("E", "M", "O")
STAGE_CODE_TO_ID: Dict[str, int] = {"E": 0, "M": 1, "O": 2}
STAGE_ID_TO_CODE: Dict[int, str] = {0: "E", 1: "M", 2: "O"}

# Exact base 21 `.npz` arrays expected by `scripts/fc_real_bnw_rl.py train`
BASE_NPZ_KEYS: Tuple[str, ...] = (
    "world_feat",
    "world_type",
    "world_mask",
    "world_hex_qr",
    "world_rel_packed",
    "mem_prev",
    "act_feat",
    "act_qr",
    "sub_id",
    "cand_feat",
    "cand_verb",
    "cand_ptr",
    "cand_rel_qr",
    "cand_mask",
    "chosen_idx",
    "old_logp",
    "returns",
    "map_w",
    "seed",
    "turn",
    "diff_id",
)


# ============================================================================
# Exceptions
# ============================================================================
class MapLeakageError(ValueError):
    """Raised when any training map seed overlaps held-out or blocked/virgin/sealed ranges."""


class HorizonMathError(ValueError):
    """Raised when save_t / target_turn / sim_turns violates valid bounds or overshoots T360."""


class CurriculumIntegrityError(RuntimeError):
    """Raised on `cp_leak != 0`, FoW env violation, or solvency/schema integrity failure."""


# ============================================================================
# Bitmask, Seed Hygiene, Horizon Math, & Exact `ss_parts_added` Parsers
# ============================================================================
def subsystems_to_bitmask(subsystems: Iterable[int]) -> int:
    """Convert subsystem IDs `(0..14)` to exact C++ `CIV5_FC_PLAN_SUB_MASK` uint32 bitmask."""
    mask = 0
    for s in subsystems:
        si = int(s)
        if si < 0 or si >= N_SUBSYSTEMS:
            raise ValueError(f"Subsystem id {si} out of range [0, {N_SUBSYSTEMS - 1}]")
        mask |= (1 << si)
    return int(mask)


def bitmask_to_subsystems(mask: int) -> Tuple[int, ...]:
    """Decode a C++ `CIV5_FC_PLAN_SUB_MASK` uint32 bitmask to sorted subsystem IDs."""
    m = int(mask)
    if m < 0 or m >= (1 << N_SUBSYSTEMS):
        raise ValueError(f"Subsystem bitmask {m} out of valid range [0, {(1 << N_SUBSYSTEMS) - 1}]")
    return tuple(i for i in range(N_SUBSYSTEMS) if (m >> i) & 1)


def _deterministic_u64_seed(*parts: Any) -> int:
    raw = ":".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(raw.encode("utf-8")).digest()[:8], "little") & 0xFFFFFFFFFFFFFFFF


def is_reserved_eval_seed(seed: int) -> Optional[str]:
    """Return reserved range label if `seed` lies in `898xxx`/`899xxx`/`900xxx`, else `None`."""
    si = int(seed)
    for label, lo, hi in RESERVED_SEED_RANGES:
        if lo <= si <= hi:
            return label
    return None


def validate_map_seed_disjointness(
    train_seeds: Iterable[int],
    *,
    held_out_seeds: Iterable[int] = (),
    extra_blocked_seeds: Iterable[int] = (),
    check_reserved_ranges: bool = True,
) -> Dict[str, Any]:
    """Strictly enforce zero map-seed leakage between train and held-out/virgin/sealed ranges.

    Raises `MapLeakageError` if:
      - Any training seed falls inside `898000..898999`, `899000..899999`, or `900000..900999`.
      - Any training seed overlaps `held_out_seeds` or `extra_blocked_seeds`.
    """
    train_set: Set[int] = {int(s) for s in train_seeds}
    held_set: Set[int] = {int(s) for s in held_out_seeds}
    blocked_set: Set[int] = {int(s) for s in extra_blocked_seeds}

    violations: List[str] = []

    if check_reserved_ranges:
        by_range: Dict[str, List[int]] = {}
        for s in sorted(train_set):
            lbl = is_reserved_eval_seed(s)
            if lbl is not None:
                by_range.setdefault(lbl, []).append(s)
        for lbl, offending in sorted(by_range.items()):
            violations.append(f"train_in_{lbl}={offending[:10]}")

    overlap_held = sorted(train_set & held_set)
    if overlap_held:
        violations.append(f"train_vs_held_out_overlap={overlap_held[:10]}")

    overlap_blocked = sorted(train_set & blocked_set)
    if overlap_blocked:
        violations.append(f"train_vs_extra_blocked_overlap={overlap_blocked[:10]}")

    if violations:
        raise MapLeakageError("Strict map-seed disjointness violation: " + "; ".join(violations))

    return {
        "disjoint_verified": True,
        "n_train_seeds": len(train_set),
        "n_held_out_seeds": len(held_set),
        "train_seed_min": (min(train_set) if train_set else None),
        "train_seed_max": (max(train_set) if train_set else None),
        "reserved_ranges_checked": [lbl for lbl, _, _ in RESERVED_SEED_RANGES] if check_reserved_ranges else [],
        "overlap_count": 0,
    }


def compute_sim_turns(
    save_t: int,
    target_turn: int,
    *,
    max_turn_cap: int = MAX_OFFICIAL_TURN,
) -> int:
    """Compute exact `--turns` delta for `civ5-headless --load-save`: `max(1, target_turn - save_t)`.

    Enforces strict anti-overshoot bounds so a loaded save NEVER runs past `max_turn_cap`
    (preventing the classic T250 + 360 = T610 / T425 overshoot bug!).
    """
    st = int(save_t)
    tt = int(target_turn)
    cap = int(max_turn_cap)
    if st < 0:
        raise HorizonMathError(f"save_t must be >= 0, got {st}")
    if tt <= 0:
        raise HorizonMathError(f"target_turn must be > 0, got {tt}")
    if cap <= 0:
        raise HorizonMathError(f"max_turn_cap must be > 0, got {cap}")
    if tt > cap:
        raise HorizonMathError(
            f"target_turn ({tt}) exceeds max_turn_cap ({cap}); refusing overshoot past T{cap}"
        )
    if st >= cap:
        raise HorizonMathError(f"save_t ({st}) >= max_turn_cap ({cap}); cannot simulate past T{cap}")
    sim_turns = max(1, tt - st)
    if st + sim_turns > cap:
        raise HorizonMathError(
            f"Projected end turn save_t + sim_turns ({st} + {sim_turns} = {st + sim_turns}) exceeds T{cap}"
        )
    return int(sim_turns)


def compute_stage_speedup_vs_turn0(
    save_t: int,
    target_turn: int,
    *,
    full_horizon: int = FULL_GAME_HORIZON_TURNS,
) -> float:
    """Return horizon compression ratio (`full_horizon / sim_turns`) vs. 360T Turn-0."""
    sim_t = compute_sim_turns(save_t, target_turn, max_turn_cap=max(MAX_OFFICIAL_TURN, int(full_horizon)))
    return round(float(full_horizon) / float(sim_t), 3)


def is_true_ss_part_added_candidate(verb: int, f0: float, f2: float, f12: float) -> bool:
    """Exact predicate for a true Spaceship part addition (`GP_SPACESHIP`, `SUB_GREAT_PEOPLE`).

    Matches C++ `CivFullControlNet` & `fc_eval.py:778`:
      - Accepts: `verb == 59 and 3.9 <= f0 <= 4.15 and 2.9 <= f2 <= 3.15 and f12 > 0.75`
      - Rejects: World Wonder `GP_HURRY` (`f0 ~= 9.8, f2 ~= 4.0`), `verb 57`
        `GP_SPACESHIP_TO_CAPITAL` move steps (`f0 ~= 3.8, f2 ~= 2.8`), and non-SS GP actions.
    """
    return bool(
        int(verb) == 59
        and 3.9 <= float(f0) <= 4.15
        and 2.9 <= float(f2) <= 3.15
        and float(f12) > 0.75
    )


def count_ss_parts_added_from_decisions(
    decisions: Sequence[loss_rep.FCT1DecisionFrame],
    *,
    seat: int = 0,
) -> Dict[str, int]:
    """Count exact `ss_parts_added` and rejected non-SS GP actions from in-memory decision frames."""
    added_raw = 0
    rejected_gp = 0
    for d in decisions:
        if int(d.seat) != int(seat) or int(d.sub_id) != SUB_GREAT_PEOPLE:
            continue
        ch = int(d.chosen_idx)
        if ch < 0 or ch >= int(d.num_cands):
            continue
        verb = int(d.cand_verb[ch])
        feat = d.cand_feat[ch]
        f0 = float(feat[0])
        f2 = float(feat[2])
        f12 = float(feat[12])
        if is_true_ss_part_added_candidate(verb, f0, f2, f12):
            added_raw += 1
        elif verb in (57, 59, 60) or f12 > 0.75:
            rejected_gp += 1
    return {
        "ss_parts_added": min(6, added_raw),
        "ss_parts_added_raw": added_raw,
        "rejected_non_ss_gp_actions": rejected_gp,
    }


def parse_fct1_space_funnel_strict(fct1_path: Path, *, seat: int = 0) -> Dict[str, Any]:
    """Exact streaming binary `.fct1` / `.fct1.gz` Space funnel parser (legacy L=64 & varlen L in {64,96,128,192})."""
    res: Dict[str, Any] = {
        "rocketry_turn": None,
        "apollo_offered": 0,
        "apollo_picked": 0,
        "apollo_done_turn": None,
        "ss_parts_offered": 0,
        "ss_parts_picked": 0,
        "ss_parts_added": 0,
        "ss_parts_added_raw": 0,
        "rejected_non_ss_gp_actions": 0,
    }
    p = Path(fct1_path)
    if not p.is_file():
        return res

    raw = gzip.open(p, "rb").read() if str(p).endswith(".gz") else p.read_bytes()
    n_bytes = len(raw)
    if n_bytes < 24:
        return res

    magic, ver, dw, dc, fdtype, flags = _FCT1_HDR.unpack_from(raw, 0)
    if magic != loss_rep.CPP_FCT1_MAGIC or ver != loss_rep.CPP_FCT1_VERSION or dc < 13:
        return res

    is_varlen = (int(flags) & FCT1_FLAG_VARLEN_WORLD) != 0
    ptr_sz = 2 if is_varlen else 1
    ffmt = "e" if fdtype == 1 else "f"
    fsz = 2 if fdtype == 1 else 4
    pos = 24

    while pos + 4 <= n_bytes:
        (ft,) = _FCT1_FTYPE.unpack_from(raw, pos)
        pos += 4
        if ft == 1:
            if pos + 20 > n_bytes:
                break
            _weid, _turn, _s, _mw, _mh, _wx, _n_act, has_mp, l_world_byte = _FCT1_WMETA.unpack_from(raw, pos)
            l_w = int(l_world_byte) if (is_varlen and int(l_world_byte) in VALID_WORLD_BUCKETS) else 64
            rel_packed_bytes = (l_w * l_w + 3) // 4
            world_fixed_tail = l_w + l_w + (l_w * 4) + rel_packed_bytes
            if pos + 20 + world_fixed_tail > n_bytes:
                break
            mask_start = pos + 20 + l_w
            mask_bytes = raw[mask_start : mask_start + l_w]
            n_act = l_w - mask_bytes.count(0)
            world_total = 20 + world_fixed_tail + (n_act * dw * fsz) + ((64 + 10) * fsz if has_mp else 0)
            if pos + world_total > n_bytes:
                break
            pos += world_total
        elif ft == 2:
            if pos + 32 > n_bytes:
                break
            turn, s_id, sub_id, _ist, _orig, k_cands, _weid, _q0, _r0, ch, _pad, _lp, _val = (
                _FCT1_DMETA.unpack_from(raw, pos)
            )
            pos += 32 + 16 * fsz
            if pos + k_cands * (1 + ptr_sz + 4 + dc * fsz) > n_bytes:
                break
            c_verb = raw[pos : pos + k_cands]
            pos += k_cands * (1 + ptr_sz + 4)
            c_feat = struct.unpack_from(f"<{k_cands * dc}{ffmt}", raw, pos)
            pos += k_cands * dc * fsz

            if int(s_id) != int(seat):
                continue

            if int(sub_id) == SUB_CITY_PRODUCTION:
                has_apollo = False
                has_ss = False
                for k in range(k_cands):
                    v = c_verb[k]
                    f12 = float(c_feat[k * dc + 12])
                    if v == 6 and f12 > 0.75:
                        has_apollo = True
                    elif v == 4 and f12 > 0.75:
                        has_ss = True
                if has_apollo:
                    res["apollo_offered"] += 1
                    if res["rocketry_turn"] is None:
                        res["rocketry_turn"] = int(turn)
                    if 0 <= ch < k_cands and c_verb[ch] == 6 and float(c_feat[ch * dc + 12]) > 0.75:
                        res["apollo_picked"] += 1
                if has_ss:
                    res["ss_parts_offered"] += 1
                    if res["apollo_done_turn"] is None:
                        res["apollo_done_turn"] = int(turn)
                    if 0 <= ch < k_cands and c_verb[ch] == 4 and float(c_feat[ch * dc + 12]) > 0.75:
                        res["ss_parts_picked"] += 1
            elif int(sub_id) == SUB_GREAT_PEOPLE and 0 <= ch < k_cands:
                base = ch * dc
                verb = int(c_verb[ch])
                f0 = float(c_feat[base + 0])
                f2 = float(c_feat[base + 2])
                f12 = float(c_feat[base + 12])
                if is_true_ss_part_added_candidate(verb, f0, f2, f12):
                    res["ss_parts_added_raw"] += 1
                    res["ss_parts_added"] = min(6, res["ss_parts_added_raw"])
                elif verb in (57, 59, 60) or f12 > 0.75:
                    res["rejected_non_ss_gp_actions"] += 1
        elif ft == 3:
            pos += 16
        else:
            break
    return res


def resolve_curriculum_engine_profile(
    engine_profile: Optional[str] = "auto",
    *,
    binary: str = "",
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve active curriculum engine profile from explicit profile, binary name, or host env."""
    raw = str(engine_profile or "auto").strip().lower()
    if raw in ENGINE_PROFILE_ENV_DEFAULTS:
        return raw
    if raw and raw != "auto":
        raise ValueError(f"Unsupported engine_profile {engine_profile!r}; expected one of {VALID_ENGINE_PROFILES}")
    src = os.environ if environ is None else environ
    name = Path(str(binary or "")).name.lower()
    env_space_conv = str(src.get("CIV5_FC_V26_SPACE_CONV", "") or "").strip().lower() in ("1", "true", "yes", "on")
    env_varlen = str(src.get("CIV5_FC_VARLEN_WORLD", "") or "").strip().lower() in ("1", "true", "yes", "on")
    env_r5 = str(src.get("CIV5_FC_REWARD_V5_SURV", "") or "").strip().lower() in ("1", "true", "yes", "on")
    if "v26_space_conv_r5" in name or (env_space_conv and env_r5):
        return "v26_space_conv_r5"
    if "v26_space_conv" in name or env_space_conv:
        return "v26_space_conv"
    if "v26_varlen" in name or "varlen" in name or env_varlen:
        return "v26_varlen"
    if "v25_3" in name or "v25.3" in name:
        return "v25_3"
    if "v25_2" in name or "v25.2" in name:
        return "v25_2"
    if "v25" in name:
        return "v25"
    if "v24" in name:
        return "v24"
    return "v22"


def resolve_curriculum_engine_env(
    engine_profile: Optional[str] = "auto",
    *,
    binary: str = "",
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Return engine feature env flags to forward to local/remote workers.

    Whenever `v26_varlen`, `v26_space_conv`, or `v26_space_conv_r5` is active (explicitly,
    via binary filename, or via `os.environ`), all 8 `V26_SPACE_CONV_ENV_KEYS` are populated
    and forwarded, while respecting explicit overrides from `environ`.
    """
    prof = resolve_curriculum_engine_profile(engine_profile, binary=binary, environ=environ)
    env_out: Dict[str, str] = dict(ENGINE_PROFILE_ENV_DEFAULTS.get(prof, {}))
    forwarded = fleet.collect_forwarded_engine_env(environ)
    env_out.update(forwarded)
    if prof in ("v26_varlen", "v26_space_conv", "v26_space_conv_r5"):
        defaults = ENGINE_PROFILE_ENV_DEFAULTS[prof]
        for k in V26_SPACE_CONV_ENV_KEYS:
            if k not in env_out:
                env_out[k] = defaults[k]
    return env_out


def verify_curriculum_fow_env(env: Mapping[str, str], *, require_bias_none: bool = False) -> None:
    """Verify strict Seat-0 FoW, zero cheat keys, and valid C++ v22 finite-window env vars."""
    for bad_k in FORBIDDEN_CHEAT_OR_PROBE_ENV_KEYS:
        if bad_k in env and str(env[bad_k]).strip() not in ("", "0", "false", "False"):
            raise CurriculumIntegrityError(f"Forbidden cheat/probe env key active: {bad_k}={env[bad_k]!r}")
    if str(env.get("CIV5_FC_STRICT_AUDIT", "")) != "1":
        raise CurriculumIntegrityError("CIV5_FC_STRICT_AUDIT=1 is mandatory for backwards curriculum runs")
    if str(env.get("CIV5_FULL_CONTROL_MASK", "")) != "1":
        raise CurriculumIntegrityError("CIV5_FULL_CONTROL_MASK=1 is mandatory for native v22 full-control")
    bias = str(env.get(ENV_PLAN_BIAS, "none")).strip().lower()
    if bias not in ALLOWED_PLAN_BIASES:
        raise CurriculumIntegrityError(f"Invalid {ENV_PLAN_BIAS}={bias!r}; allowed={sorted(ALLOWED_PLAN_BIASES)}")
    if require_bias_none and bias != "none":
        raise CurriculumIntegrityError(f"Pure-FoW stage plan requires {ENV_PLAN_BIAS}=none, got {bias!r}")
    if ENV_PLAN_START_TURN in env and ENV_PLAN_END_TURN in env:
        st = int(env[ENV_PLAN_START_TURN])
        en = int(env[ENV_PLAN_END_TURN])
        if en < st:
            raise CurriculumIntegrityError(f"{ENV_PLAN_END_TURN} ({en}) < {ENV_PLAN_START_TURN} ({st})")
        if en > MAX_OFFICIAL_TURN:
            raise CurriculumIntegrityError(f"{ENV_PLAN_END_TURN} ({en}) > MAX_OFFICIAL_TURN ({MAX_OFFICIAL_TURN})")
    if ENV_PLAN_SUB_MASK in env:
        mask = int(str(env[ENV_PLAN_SUB_MASK]), 0)
        if mask < 0 or mask >= (1 << N_SUBSYSTEMS):
            raise CurriculumIntegrityError(f"Invalid {ENV_PLAN_SUB_MASK}={mask}")


# ============================================================================
# Backwards Curriculum Stage & Plan Specifications (E -> M -> O)
# ============================================================================
@dataclasses.dataclass(frozen=True)
class StagePlanArm:
    """One finite-window subsystem-focused plan arm inside a curriculum stage."""

    plan_id: int
    name: str
    is_baseline: bool
    subsystems: Tuple[int, ...]
    sub_mask: int
    plan_window_turns: int  # 0 => spans [save_t, target_turn]
    temp: float
    macro_eps: float
    seed_salt: int
    plan_bias: str = "none"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CurriculumStageSpec:
    """Specification of one short-horizon stage in the backwards curriculum (`E`, `M`, or `O`)."""

    stage_id: int
    code: str  # "E" | "M" | "O"
    name: str  # "endgame_space" | "midgame_rationalism" | "opening_deity_survival"
    save_t_min: int
    save_t_max: int
    target_turn: int
    max_turn_cap: int
    focus_subsystems: Tuple[int, ...]
    focus_sub_mask: int
    default_difficulties: Tuple[str, ...]
    solvency_max_delta_bankr: float
    max_allowed_bankrupt_turns: int
    require_capital_alive: bool
    default_weight_share: float
    plans: Tuple[StagePlanArm, ...]
    description: str

    def sim_turns_for(self, save_t: int) -> int:
        return compute_sim_turns(save_t, self.target_turn, max_turn_cap=self.max_turn_cap)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "code": self.code,
            "name": self.name,
            "save_t_min": self.save_t_min,
            "save_t_max": self.save_t_max,
            "target_turn": self.target_turn,
            "max_turn_cap": self.max_turn_cap,
            "sim_turns_range": [
                self.sim_turns_for(self.save_t_max),
                self.sim_turns_for(self.save_t_min),
            ],
            "focus_subsystems": list(self.focus_subsystems),
            "focus_subsystem_names": [loss_rep.SUBSYSTEM_NAMES[s] for s in self.focus_subsystems],
            "focus_sub_mask": self.focus_sub_mask,
            "focus_sub_mask_hex": hex(self.focus_sub_mask),
            "default_difficulties": list(self.default_difficulties),
            "solvency_max_delta_bankr": self.solvency_max_delta_bankr,
            "max_allowed_bankrupt_turns": self.max_allowed_bankrupt_turns,
            "require_capital_alive": self.require_capital_alive,
            "default_weight_share": self.default_weight_share,
            "plans": [p.to_dict() for p in self.plans],
            "description": self.description,
        }


def _make_plan(
    plan_id: int,
    name: str,
    *,
    is_baseline: bool,
    subsystems: Sequence[int],
    plan_window_turns: int,
    temp: float,
    macro_eps: float,
    seed_salt: int,
    plan_bias: str = "none",
    description: str = "",
) -> StagePlanArm:
    subs_tuple = tuple(sorted(set(int(s) for s in subsystems)))
    return StagePlanArm(
        plan_id=int(plan_id),
        name=str(name),
        is_baseline=bool(is_baseline),
        subsystems=subs_tuple,
        sub_mask=subsystems_to_bitmask(subs_tuple),
        plan_window_turns=int(plan_window_turns),
        temp=float(temp),
        macro_eps=float(macro_eps),
        seed_salt=int(seed_salt),
        plan_bias=str(plan_bias),
        description=str(description),
    )


def build_curriculum_stages() -> Dict[str, CurriculumStageSpec]:
    """Build the 3 canonical backwards-curriculum stage specs (`E`, `M`, `O`)."""
    # Stage E: Endgame Space (T210..T250 -> T320)
    e_subs = (SUB_RESEARCH, SUB_CITY_PRODUCTION, SUB_CITY_CITIZENS, SUB_GREAT_PEOPLE)
    stage_e = CurriculumStageSpec(
        stage_id=STAGE_CODE_TO_ID["E"],
        code="E",
        name="endgame_space",
        save_t_min=210,
        save_t_max=250,
        target_turn=320,
        max_turn_cap=MAX_OFFICIAL_TURN,
        focus_subsystems=e_subs,
        focus_sub_mask=subsystems_to_bitmask(e_subs),
        default_difficulties=("prince", "king", "emperor"),
        solvency_max_delta_bankr=0.0,
        max_allowed_bankrupt_turns=8,
        require_capital_alive=True,
        default_weight_share=1.0 / 3.0,
        plans=(
            _make_plan(
                0,
                "baseline",
                is_baseline=True,
                subsystems=(),
                plan_window_turns=0,
                temp=0.0,
                macro_eps=0.0,
                seed_salt=1001,
                description="Frozen deterministic base checkpoint control",
            ),
            _make_plan(
                1,
                "e_apollo_ss_prod_gp",
                is_baseline=False,
                subsystems=(SUB_CITY_PRODUCTION, SUB_GREAT_PEOPLE),
                plan_window_turns=40,
                temp=0.22,
                macro_eps=0.0,
                seed_salt=1103,
                description="Focused Apollo + SS part production & GP spaceship assembly",
            ),
            _make_plan(
                2,
                "e_space_full_focus",
                is_baseline=False,
                subsystems=e_subs,
                plan_window_turns=50,
                temp=0.24,
                macro_eps=0.0,
                seed_salt=1207,
                description="Full Stage-E subsystem mask (Research|Prod|Citizens|GP)",
            ),
            _make_plan(
                3,
                "e_sci_beeline_gp",
                is_baseline=False,
                subsystems=(SUB_RESEARCH, SUB_CITY_CITIZENS, SUB_GREAT_PEOPLE),
                plan_window_turns=35,
                temp=0.20,
                macro_eps=0.0,
                seed_salt=1309,
                description="Rocketry/Satellites/Particle Physics research + Scientist/GP burn",
            ),
            _make_plan(
                4,
                "e_space_wide_explore",
                is_baseline=False,
                subsystems=e_subs,
                plan_window_turns=60,
                temp=0.30,
                macro_eps=0.04,
                seed_salt=1411,
                description="Broader endgame space exploration within solvency guard",
            ),
        ),
        description=(
            "Endgame Space closing stage (T210..T250 -> T320): Apollo + 6 SS parts + launch, "
            "solvency-guarded (delta_bankr <= 0), strict Non-Time Space Win scoring."
        ),
    )

    # Stage M: Midgame Rationalism & Scientist Handoff (T110..T160 -> T220)
    m_subs = (SUB_CITY_PRODUCTION, SUB_CITY_CITIZENS, SUB_POLICY_CIVICS, SUB_GREAT_PEOPLE)
    stage_m = CurriculumStageSpec(
        stage_id=STAGE_CODE_TO_ID["M"],
        code="M",
        name="midgame_rationalism",
        save_t_min=110,
        save_t_max=160,
        target_turn=220,
        max_turn_cap=MAX_OFFICIAL_TURN,
        focus_subsystems=m_subs,
        focus_sub_mask=subsystems_to_bitmask(m_subs),
        default_difficulties=("prince", "king", "emperor"),
        solvency_max_delta_bankr=0.0,
        max_allowed_bankrupt_turns=10,
        require_capital_alive=True,
        default_weight_share=1.0 / 3.0,
        plans=(
            _make_plan(
                0,
                "baseline",
                is_baseline=True,
                subsystems=(),
                plan_window_turns=0,
                temp=0.0,
                macro_eps=0.0,
                seed_salt=2001,
                description="Frozen deterministic base checkpoint control",
            ),
            _make_plan(
                1,
                "m_scientist_staffing_gp",
                is_baseline=False,
                subsystems=(SUB_CITY_CITIZENS, SUB_GREAT_PEOPLE),
                plan_window_turns=45,
                temp=0.22,
                macro_eps=0.0,
                seed_salt=2103,
                description="University/Public School scientist slot staffing + Academy/Bulb timing",
            ),
            _make_plan(
                2,
                "m_rationalism_civics",
                is_baseline=False,
                subsystems=(SUB_CITY_CITIZENS, SUB_POLICY_CIVICS),
                plan_window_turns=50,
                temp=0.22,
                macro_eps=0.0,
                seed_salt=2207,
                description="Rationalism opener/Secularism/Free Thought + citizen focus",
            ),
            _make_plan(
                3,
                "m_full_midgame_handoff",
                is_baseline=False,
                subsystems=m_subs,
                plan_window_turns=60,
                temp=0.25,
                macro_eps=0.0,
                seed_salt=2309,
                description="Full Stage-M subsystem mask (Prod|Citizens|Policy|GP) for T220 handoff",
            ),
            _make_plan(
                4,
                "m_infra_sci_accel",
                is_baseline=False,
                subsystems=(SUB_CITY_PRODUCTION, SUB_CITY_CITIZENS, SUB_POLICY_CIVICS),
                plan_window_turns=55,
                temp=0.28,
                macro_eps=0.04,
                seed_salt=2411,
                description="Public School/Research Lab build cadence + Rationalism",
            ),
        ),
        description=(
            "Midgame Rationalism stage (T110..T160 -> T220): Scientist staffing, Rationalism, "
            "and high-science solvent T220 handoff (with optional Stage-E critic value handoff)."
        ),
    )

    # Stage O: Opening Deity Survival & National College Velocity (T15..T75 -> T120)
    o_subs = (SUB_RESEARCH, SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE, SUB_MILITARY_OP, SUB_UNIT_ORDER)
    stage_o = CurriculumStageSpec(
        stage_id=STAGE_CODE_TO_ID["O"],
        code="O",
        name="opening_deity_survival",
        save_t_min=15,
        save_t_max=75,
        target_turn=120,
        max_turn_cap=MAX_OFFICIAL_TURN,
        focus_subsystems=o_subs,
        focus_sub_mask=subsystems_to_bitmask(o_subs),
        default_difficulties=("king", "emperor", "deity"),
        solvency_max_delta_bankr=0.0,
        max_allowed_bankrupt_turns=6,
        require_capital_alive=True,
        default_weight_share=1.0 / 3.0,
        plans=(
            _make_plan(
                0,
                "baseline",
                is_baseline=True,
                subsystems=(),
                plan_window_turns=0,
                temp=0.0,
                macro_eps=0.0,
                seed_salt=3001,
                description="Frozen deterministic base checkpoint control",
            ),
            _make_plan(
                1,
                "o_deity_defense_coord",
                is_baseline=False,
                subsystems=(SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE, SUB_MILITARY_OP, SUB_UNIT_ORDER),
                plan_window_turns=30,
                temp=0.22,
                macro_eps=0.0,
                seed_salt=3103,
                description="Coordinated defender production/purchase + tactical repositioning",
            ),
            _make_plan(
                2,
                "o_full_opening_survival",
                is_baseline=False,
                subsystems=o_subs,
                plan_window_turns=45,
                temp=0.24,
                macro_eps=0.0,
                seed_salt=3207,
                description="Full Stage-O mask (Research|Prod|Purchase|MilOp|UnitOrder)",
            ),
            _make_plan(
                3,
                "o_nc_core_expand",
                is_baseline=False,
                subsystems=(SUB_RESEARCH, SUB_CITY_PRODUCTION, SUB_SETTLER_WORKER),
                plan_window_turns=40,
                temp=0.22,
                macro_eps=0.0,
                seed_salt=3309,
                description="3-4 city core, Workers, and Philosophy/National College timing",
            ),
            _make_plan(
                4,
                "o_tactical_crisis_hold",
                is_baseline=False,
                subsystems=(SUB_CITY_PURCHASE, SUB_CITY_COMBAT, SUB_MILITARY_OP, SUB_UNIT_ORDER),
                plan_window_turns=25,
                temp=0.26,
                macro_eps=0.04,
                seed_salt=3411,
                description="High-intensity early Deity rush hold (capital_alive==1 priority)",
            ),
        ),
        description=(
            "Opening Deity Survival stage (T15..T55 -> T120): Survive early Deity rushes "
            "(capital_alive == 1), 3-4 cities, Workers, National College, T120 science velocity "
            "without bankruptcy."
        ),
    )

    return {"E": stage_e, "M": stage_m, "O": stage_o}


CURRICULUM_STAGES: Dict[str, CurriculumStageSpec] = build_curriculum_stages()


# ============================================================================
# Stage Positions, Rollout Tasks, Outcomes, & Runtime Env Builder
# ============================================================================
@dataclasses.dataclass(frozen=True)
class CurriculumPosition:
    """One starting save state for a backwards curriculum stage."""

    stage_code: str
    save_id: str
    seed: int
    map_name: str
    difficulty: str
    handicap: str
    save_t: int
    target_turn: int
    sim_turns: int
    group_id: int
    save_path: Optional[str] = None
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CurriculumRolloutTask:
    """One executable `(position, plan_arm, rng_seed)` rollout job."""

    stage_code: str
    position: CurriculumPosition
    plan: StagePlanArm
    rng_seed: int
    fc_seed: int
    game_seed: int
    sim_turns: int
    plan_start_turn: int
    plan_end_turn: int
    env: Dict[str, str]


@dataclasses.dataclass
class CurriculumRolloutOutcome:
    """Verified outcome of one short-horizon curriculum rollout."""

    stage_code: str
    save_id: str
    seed: int
    map_name: str
    difficulty: str
    save_t: int
    target_turn: int
    sim_turns: int
    end_turn: int
    plan_id: int
    plan_name: str
    is_baseline: bool
    rng_seed: int
    rc: int = 0
    cp_leak: int = 0
    fow_violations: int = 0
    strict_audit_enabled: bool = True
    official_ended: bool = False
    won: bool = False
    non_time_win: bool = False
    victory_type: str = "NONE"
    alive: bool = True
    capital_alive: int = 1
    cities: int = 1
    pop: int = 1
    science: float = 0.0
    production: float = 0.0
    techs: int = 0
    workers: int = 0
    military: float = 0.0
    gpt: float = 0.0
    treasury: float = 0.0
    happiness: float = 0.0
    bankrupt_turns: int = 0
    vts_rank: int = 3
    apollo_done_turn: Optional[int] = None
    ss_parts_picked: int = 0
    ss_parts_added: int = 0
    rejected_non_ss_gp_actions: int = 0
    stage_e_critic_value: Optional[float] = None
    fct1_path: Optional[str] = None
    mock_decisions: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    wall_s: float = 0.0
    loaded_from_save: bool = True
    actual_start_turn: Optional[int] = None

    def __post_init__(self) -> None:
        if self.actual_start_turn is None:
            self.actual_start_turn = int(self.save_t) if bool(self.loaded_from_save) else 0
        else:
            self.actual_start_turn = int(self.actual_start_turn)

    @property
    def is_t0_fallback(self) -> bool:
        """True when a mid-game continuation (`save_t > 0`) fell back to Turn 0 instead of loading a save."""
        req_t = int(self.save_t)
        act_t = int(self.actual_start_turn) if self.actual_start_turn is not None else (req_t if self.loaded_from_save else 0)
        return bool(req_t > 0 and ((not bool(self.loaded_from_save)) or act_t < req_t))

    @property
    def is_clean(self) -> bool:
        return (
            int(self.rc) == 0
            and int(self.cp_leak) == 0
            and int(self.fow_violations) == 0
            and bool(self.strict_audit_enabled)
            and not self.is_t0_fallback
        )

    @property
    def is_space_non_time_win(self) -> bool:
        vt = str(self.victory_type or "").upper()
        return bool(self.won and self.non_time_win and ("SPACE" in vt or "SCIENCE" in vt or self.ss_parts_added >= 6))

    def to_summary_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d.pop("mock_decisions", None)
        return d


def build_stage_runtime_env(
    pos: CurriculumPosition,
    plan: StagePlanArm,
    *,
    checkpoint: str,
    rng_seed: int,
    fct1_path: Optional[str] = None,
    audit_path: Optional[str] = None,
    engine_profile: str = "auto",
    binary: str = "",
    environ: Optional[Mapping[str, str]] = None,
) -> Tuple[Dict[str, str], int, int, int]:
    """Build exact verified C++ `v22`..`v26_space_conv` runtime env for one curriculum rollout.

    Returns `(env, fc_seed, plan_start_turn, plan_end_turn)`.
    """
    fc_seed = _deterministic_u64_seed(
        "bcurr", pos.stage_code, pos.save_id, pos.seed, pos.save_t, plan.plan_id, plan.seed_salt, int(rng_seed)
    )
    plan_start = int(pos.save_t)
    if plan.plan_window_turns > 0:
        plan_end = min(int(pos.target_turn), plan_start + int(plan.plan_window_turns))
    else:
        plan_end = int(pos.target_turn)

    env: Dict[str, str] = {
        "CIV5_FC_WEIGHTS": str(checkpoint),
        "CIV5_FC_FEAT_SCHEMA": "2",
        "CIV5_FC_TEMP": f"{plan.temp:.4f}",
        "CIV5_FC_SEED": str(fc_seed),
        "CIV5_FC_STRICT_AUDIT": "1",
        "CIV5_FC_RECORD_SEAT0_ONLY": "1",
        "CIV5_FULL_CONTROL_MASK": "1",
        ENV_PLAN_START_TURN: str(plan_start),
        ENV_PLAN_END_TURN: str(plan_end),
        ENV_PLAN_SUB_MASK: str(int(plan.sub_mask)),
        ENV_PLAN_BIAS: str(plan.plan_bias),
    }
    engine_env = resolve_curriculum_engine_env(engine_profile, binary=binary, environ=environ)
    env.update(engine_env)
    if plan.macro_eps > 0.0:
        env["CIV5_FC_MACRO_EPS"] = f"{plan.macro_eps:.4f}"
    if pos.handicap != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = str(pos.handicap)
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"
    if fct1_path:
        env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
    if audit_path:
        env["CIV5_FC_AUDIT_PATH"] = str(audit_path)

    verify_curriculum_fow_env(env, require_bias_none=(plan.plan_bias == "none"))
    return env, fc_seed, plan_start, plan_end


def build_stage_positions(
    stage: CurriculumStageSpec,
    *,
    n_positions: int = 18,
    seed_start: int = DEFAULT_CURRICULUM_SEED_START,
    save_bank_manifest: Optional[Path] = None,
    maps: Sequence[str] = DEFAULT_MAPS,
    held_out_seeds: Iterable[int] = (),
    extra_blocked_seeds: Iterable[int] = (),
) -> List[CurriculumPosition]:
    """Select or synthesize stage-aligned positions with strict map-seed disjointness."""
    held_set: Set[int] = {int(s) for s in held_out_seeds} | {int(s) for s in extra_blocked_seeds}
    positions: List[CurriculumPosition] = []
    used_seeds: Set[int] = set()

    if save_bank_manifest is not None and Path(save_bank_manifest).is_file():
        raw = json.loads(Path(save_bank_manifest).read_text(encoding="utf-8"))
        entries = raw.get("saves", raw if isinstance(raw, list) else [])
        save_dir = Path(save_bank_manifest).parent / "saves"
        for idx, item in enumerate(entries):
            if len(positions) >= int(n_positions):
                break
            seed_i = int(item.get("seed", -1))
            if seed_i <= 0 or seed_i in used_seeds or seed_i in held_set or is_reserved_eval_seed(seed_i) is not None:
                continue
            save_t = int(item.get("save_t", item.get("turn", -1)))
            if not (stage.save_t_min <= save_t <= stage.save_t_max):
                continue
            diff = str(item.get("diff", item.get("difficulty", stage.default_difficulties[0]))).strip().lower()
            if diff not in DIFFICULTY_TO_HANDICAP:
                continue
            mp = str(item.get("map", maps[idx % len(maps)]))
            sf = item.get("save_file") or item.get("save_path")
            spath: Optional[str] = None
            if sf:
                sf_p = Path(sf)
                if sf_p.is_absolute():
                    spath = str(sf_p)
                elif (save_dir / sf_p).is_file():
                    spath = str(save_dir / sf_p)
                elif (Path(save_bank_manifest).parent / sf_p).is_file():
                    spath = str(Path(save_bank_manifest).parent / sf_p)
                else:
                    spath = str(save_dir / sf_p)
            sim_t = stage.sim_turns_for(save_t)
            sid = str(item.get("tag", f"stage{stage.code}_{diff}_s{seed_i}_t{save_t}"))
            gid = 100_000 + int(_deterministic_u64_seed(stage.code, sid, seed_i, save_t) % 899_999)
            positions.append(
                CurriculumPosition(
                    stage_code=stage.code,
                    save_id=sid,
                    seed=seed_i,
                    map_name=mp,
                    difficulty=diff,
                    handicap=str(item.get("oh", DIFFICULTY_TO_HANDICAP[diff])),
                    save_t=save_t,
                    target_turn=stage.target_turn,
                    sim_turns=sim_t,
                    group_id=gid,
                    save_path=spath,
                    metadata={"source": "save_bank_manifest"},
                )
            )
            used_seeds.add(seed_i)

    # Top up with deterministic synthetic positions (non-overlapping per stage code)
    stage_seed_offset = stage.stage_id * 1000
    cur_seed = int(seed_start) + stage_seed_offset
    span = max(1, stage.save_t_max - stage.save_t_min)
    while len(positions) < int(n_positions):
        while cur_seed in used_seeds or cur_seed in held_set or is_reserved_eval_seed(cur_seed) is not None:
            cur_seed += 1
        idx = len(positions)
        diff = stage.default_difficulties[idx % len(stage.default_difficulties)]
        mp = maps[idx % len(maps)]
        # Spread save_t cleanly across [save_t_min, save_t_max] in 5-turn increments
        raw_t = stage.save_t_min + int(round((idx / max(1, int(n_positions) - 1)) * span)) if n_positions > 1 else stage.save_t_min
        save_t = max(stage.save_t_min, min(stage.save_t_max, (raw_t // 5) * 5))
        sim_t = stage.sim_turns_for(save_t)
        sid = f"stage{stage.code}_{diff}_s{cur_seed}_t{save_t}"
        gid = 100_000 + int(_deterministic_u64_seed(stage.code, sid, cur_seed, save_t) % 899_999)
        positions.append(
            CurriculumPosition(
                stage_code=stage.code,
                save_id=sid,
                seed=cur_seed,
                map_name=mp,
                difficulty=diff,
                handicap=DIFFICULTY_TO_HANDICAP[diff],
                save_t=save_t,
                target_turn=stage.target_turn,
                sim_turns=sim_t,
                group_id=gid,
                save_path=None,
                metadata={"source": "synthetic_curriculum_pool"},
            )
        )
        used_seeds.add(cur_seed)
        cur_seed += 1

    # Hard verification pass (raises MapLeakageError if anything slipped through)
    validate_map_seed_disjointness(
        [p.seed for p in positions],
        held_out_seeds=held_out_seeds,
        extra_blocked_seeds=extra_blocked_seeds,
        check_reserved_ranges=True,
    )
    return positions


def build_stage_tasks(
    stage: CurriculumStageSpec,
    positions: Sequence[CurriculumPosition],
    *,
    checkpoint: str = DEFAULT_CHECKPOINT,
    rng_seeds: Sequence[int] = (101, 102),
    engine_profile: str = "auto",
    binary: str = "",
    environ: Optional[Mapping[str, str]] = None,
) -> List[CurriculumRolloutTask]:
    """Expand `(positions x plans x rng_seeds)` into verified `CurriculumRolloutTask`s."""
    tasks: List[CurriculumRolloutTask] = []
    for pos in positions:
        sim_t = stage.sim_turns_for(pos.save_t)
        for rng_s in rng_seeds:
            for plan in stage.plans:
                env, fc_seed, p_start, p_end = build_stage_runtime_env(
                    pos,
                    plan,
                    checkpoint=checkpoint,
                    rng_seed=int(rng_s),
                    engine_profile=engine_profile,
                    binary=binary,
                    environ=environ,
                )
                game_seed = int(pos.seed) + 101 * (int(rng_s) % 997 + 1)
                tasks.append(
                    CurriculumRolloutTask(
                        stage_code=stage.code,
                        position=pos,
                        plan=plan,
                        rng_seed=int(rng_s),
                        fc_seed=fc_seed,
                        game_seed=game_seed,
                        sim_turns=sim_t,
                        plan_start_turn=p_start,
                        plan_end_turn=p_end,
                        env=env,
                    )
                )
    return tasks


def shard_curriculum_tasks(
    tasks: Sequence[CurriculumRolloutTask],
    n_vms: int,
) -> List[List[CurriculumRolloutTask]]:
    """LPT bin-pack whole `save_id` groups across `n_vms` so paired baseline+plan jobs stay co-located."""
    n = max(1, int(n_vms))
    shards: List[List[CurriculumRolloutTask]] = [[] for _ in range(n)]
    if not tasks:
        return shards
    order: List[str] = []
    groups: Dict[str, List[CurriculumRolloutTask]] = {}
    for t in tasks:
        key = t.position.save_id
        if key not in groups:
            order.append(key)
            groups[key] = []
        groups[key].append(t)
    indexed = sorted(enumerate(order), key=lambda ik: (-len(groups[ik[1]]), ik[0]))
    loads = [0] * n
    for _, key in indexed:
        best_vm = min(range(n), key=lambda idx: (loads[idx], idx))
        shards[best_vm].extend(groups[key])
        loads[best_vm] += len(groups[key])
    return shards


# ============================================================================
# Stage-E -> Stage-M Critic Value Handoff (Zero-Torch Seat-0 FoW Linear Ridge)
# ============================================================================
class StageECriticHandoff:
    """Zero-torch Seat-0 FoW value estimator trained on Stage-E outcomes to score Stage-M T220 handoffs."""

    FEATURE_NAMES: Tuple[str, ...] = (
        "science_norm",
        "techs_norm",
        "cities_norm",
        "pop_norm",
        "prod_norm",
        "solvency_ratio",
        "happiness_norm",
        "military_norm",
        "bias",
    )

    def __init__(self, weights: Optional[np.ndarray] = None) -> None:
        if weights is None:
            # Sensible prior weights before Stage-E fitting (high science/tech/prod + solvency)
            self.weights = np.array([0.45, 0.20, 0.10, 0.12, 0.15, 0.25, 0.05, 0.05, -0.25], dtype=np.float64)
            self.fitted = False
            self.n_fit_samples = 0
        else:
            self.weights = np.asarray(weights, dtype=np.float64).reshape(-1)
            self.fitted = True
            self.n_fit_samples = 0

    @classmethod
    def extract_state_vector(cls, outcome: CurriculumRolloutOutcome) -> np.ndarray:
        sci_norm = min(2.0, max(0.0, float(outcome.science) / 500.0))
        tech_norm = min(1.5, max(0.0, float(outcome.techs) / 60.0))
        cities_norm = min(1.5, max(0.0, float(outcome.cities) / 5.0))
        pop_norm = min(2.0, max(0.0, float(outcome.pop) / 80.0))
        prod_norm = min(2.0, max(0.0, float(outcome.production) / 250.0))
        solv_ratio = max(0.0, 1.0 - float(outcome.bankrupt_turns) / 20.0)
        hap_norm = max(-1.0, min(1.0, float(outcome.happiness) / 20.0))
        mil_norm = min(1.5, max(0.0, float(outcome.military) / 400.0))
        return np.array(
            [sci_norm, tech_norm, cities_norm, pop_norm, prod_norm, solv_ratio, hap_norm, mil_norm, 1.0],
            dtype=np.float64,
        )

    def fit_from_stage_e(
        self,
        outcomes: Sequence[CurriculumRolloutOutcome],
        *,
        l2_reg: float = 1.0,
    ) -> Dict[str, Any]:
        clean = [o for o in outcomes if o.stage_code == "E" and o.is_clean]
        if len(clean) < 4:
            return {"fitted": False, "n_samples": len(clean)}
        X = np.stack([self.extract_state_vector(o) for o in clean], axis=0)
        y = np.array(
            [
                1.0
                if o.is_space_non_time_win
                else (
                    0.12 * float(o.ss_parts_added)
                    + (0.15 if o.apollo_done_turn is not None else 0.0)
                    - 0.04 * float(o.bankrupt_turns)
                )
                for o in clean
            ],
            dtype=np.float64,
        )
        d = X.shape[1]
        reg = np.eye(d, dtype=np.float64) * float(l2_reg)
        reg[-1, -1] = 1e-4  # Don't shrink bias
        self.weights = np.linalg.solve(X.T @ X + reg, X.T @ y)
        self.fitted = True
        self.n_fit_samples = len(clean)
        preds = np.clip(X @ self.weights, -1.0, 1.5)
        mse = float(np.mean((preds - y) ** 2))
        return {
            "fitted": True,
            "n_samples": len(clean),
            "mse": round(mse, 5),
            "weights": {k: round(float(v), 5) for k, v in zip(self.FEATURE_NAMES, self.weights)},
        }

    def predict(self, outcome: CurriculumRolloutOutcome) -> float:
        x = self.extract_state_vector(outcome)
        val = float(np.dot(x, self.weights))
        return round(float(max(-1.0, min(1.5, val))), 5)


# ============================================================================
# Stage Scoring, Solvency Guard, & Gate Evaluator
# ============================================================================
def score_stage_outcome(
    stage: CurriculumStageSpec,
    outcome: CurriculumRolloutOutcome,
    *,
    stage_e_critic_value: Optional[float] = None,
    stage_e_critic_weight: float = 0.35,
) -> float:
    """Compute canonical scalar objective for one stage rollout.

    - Stage E: Strict Non-Time Space Win >> SS parts added (`verb==59`) >> Apollo >> Science - Insolvency.
    - Stage M: T220 science velocity + science efficiency + techs + solvency + optional Stage-E critic handoff.
    - Stage O: Hard `capital_alive == 1` survival + 3-4 city core + Workers + T120 science velocity - Insolvency.
    """
    if not outcome.is_clean:
        return -10.0

    bankr_pen = 0.08 * float(max(0, outcome.bankrupt_turns))
    hap_pen = 0.04 * float(max(0.0, -float(outcome.happiness)))

    if stage.code == "E":
        if not outcome.alive or int(outcome.capital_alive) == 0:
            return round(-4.0 - bankr_pen, 5)
        if outcome.is_space_non_time_win:
            speed_bonus = max(0.0, float(stage.target_turn - outcome.end_turn) / 60.0)
            return round(5.0 + speed_bonus + 0.05 * float(outcome.ss_parts_added) - bankr_pen, 5)
        # Non-Space or incomplete launch: strictly below a real Space Win (max < 3.0)
        ss_score = 0.32 * float(min(6, outcome.ss_parts_added))
        apollo_bonus = 0.40 if outcome.apollo_done_turn is not None else 0.0
        time_penalty = -0.35 if (outcome.won and not outcome.non_time_win) else 0.0
        sci_term = 0.0012 * min(1200.0, float(outcome.science))
        return round(ss_score + apollo_bonus + sci_term + time_penalty - bankr_pen - hap_pen, 5)

    if stage.code == "M":
        if not outcome.alive or int(outcome.capital_alive) == 0:
            return round(-4.0 - bankr_pen, 5)
        c_eff = 1.0 + 0.05 * max(0.0, float(outcome.cities) - 1.0)
        sci_eff = float(outcome.science) / c_eff
        base_score = (
            0.0045 * min(900.0, sci_eff)
            + 0.025 * min(65.0, float(outcome.techs))
            + 0.006 * min(160.0, float(outcome.pop))
            + 0.002 * min(300.0, float(outcome.production))
            - bankr_pen
            - hap_pen
        )
        critic_v = stage_e_critic_value if stage_e_critic_value is not None else outcome.stage_e_critic_value
        if critic_v is not None:
            base_score += float(stage_e_critic_weight) * float(critic_v)
        return round(base_score, 5)

    # Stage O: Opening Deity Survival
    if not outcome.alive or int(outcome.capital_alive) != 1:
        return round(-5.0 - bankr_pen, 5)
    cities = int(outcome.cities)
    # Peak reward for 3-4 city National College core; gently penalize under-expansion or reckless ICS
    if 3 <= cities <= 4:
        city_term = 0.90
    elif cities == 2:
        city_term = 0.45
    elif cities == 5:
        city_term = 0.70
    elif cities == 1:
        city_term = 0.10
    else:
        city_term = max(0.20, 0.70 - 0.12 * (cities - 5))
    worker_term = 0.18 * min(4.0, float(outcome.workers))
    sci_term = 0.009 * min(220.0, float(outcome.science))
    tech_term = 0.03 * min(30.0, float(outcome.techs))
    mil_term = 0.0015 * min(350.0, float(outcome.military))
    return round(1.50 + city_term + worker_term + sci_term + tech_term + mil_term - bankr_pen - hap_pen, 5)


@dataclasses.dataclass
class CandidatePairEvaluation:
    """Verified comparison of a candidate stage plan against its paired baseline."""

    stage_code: str
    save_id: str
    seed: int
    difficulty: str
    save_t: int
    rng_seed: int
    accepted: bool
    rejection_reasons: List[str]
    winner: CurriculumRolloutOutcome
    loser: CurriculumRolloutOutcome
    winner_score: float
    loser_score: float
    score_margin: float
    delta_bankr: float
    cp_leak_sum: int

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "stage_code": self.stage_code,
            "save_id": self.save_id,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "save_t": self.save_t,
            "rng_seed": self.rng_seed,
            "accepted": self.accepted,
            "rejection_reasons": list(self.rejection_reasons),
            "winner_plan": self.winner.plan_name,
            "loser_plan": self.loser.plan_name,
            "winner_score": round(self.winner_score, 5),
            "loser_score": round(self.loser_score, 5),
            "score_margin": round(self.score_margin, 5),
            "delta_bankr": round(self.delta_bankr, 3),
            "cp_leak_sum": self.cp_leak_sum,
        }


def evaluate_candidate_vs_baseline(
    stage: CurriculumStageSpec,
    cand: CurriculumRolloutOutcome,
    base: CurriculumRolloutOutcome,
    *,
    stage_e_critic: Optional[StageECriticHandoff] = None,
    stage_e_critic_weight: float = 0.35,
    min_score_margin: float = 1e-4,
) -> CandidatePairEvaluation:
    """Apply strict `cp_leak == 0`, solvency (`delta_bankr <= 0`), and stage survival gates."""
    reasons: List[str] = []
    cp_sum = max(0, int(cand.cp_leak)) + max(0, int(base.cp_leak))
    if int(cand.cp_leak) != 0 or int(base.cp_leak) != 0:
        reasons.append(f"cp_leak_nonzero:cand={cand.cp_leak},base={base.cp_leak}")
    if int(cand.fow_violations) != 0 or int(base.fow_violations) != 0:
        reasons.append(f"fow_violations:cand={cand.fow_violations},base={base.fow_violations}")
    if not (cand.strict_audit_enabled and base.strict_audit_enabled):
        reasons.append("strict_audit_disabled")
    if int(cand.rc) != 0 or int(base.rc) != 0:
        reasons.append(f"nonzero_rc:cand={cand.rc},base={base.rc}")
    if cand.is_t0_fallback or base.is_t0_fallback:
        reasons.append(
            f"t0_save_fallback:cand=(loaded={cand.loaded_from_save},start={cand.actual_start_turn},req={cand.save_t}),"
            f"base=(loaded={base.loaded_from_save},start={base.actual_start_turn},req={base.save_t})"
        )

    delta_bankr = float(cand.bankrupt_turns - base.bankrupt_turns)
    if delta_bankr > float(stage.solvency_max_delta_bankr) + 1e-9:
        reasons.append(f"solvency_guard_failed:delta_bankr={delta_bankr:+.1f}>{stage.solvency_max_delta_bankr}")
    eff_max_bankrupt = max(int(stage.max_allowed_bankrupt_turns), int(base.bankrupt_turns))
    if int(cand.bankrupt_turns) > eff_max_bankrupt:
        reasons.append(
            f"max_bankrupt_exceeded:{cand.bankrupt_turns}>{eff_max_bankrupt}"
        )
    if stage.require_capital_alive and (int(cand.capital_alive) != 1 or not cand.alive):
        reasons.append(f"capital_not_alive:alive={cand.alive},capital_alive={cand.capital_alive}")

    c_crit = stage_e_critic.predict(cand) if (stage.code == "M" and stage_e_critic is not None) else cand.stage_e_critic_value
    b_crit = stage_e_critic.predict(base) if (stage.code == "M" and stage_e_critic is not None) else base.stage_e_critic_value
    cand_sc = score_stage_outcome(stage, cand, stage_e_critic_value=c_crit, stage_e_critic_weight=stage_e_critic_weight)
    base_sc = score_stage_outcome(stage, base, stage_e_critic_value=b_crit, stage_e_critic_weight=stage_e_critic_weight)
    margin = cand_sc - base_sc
    if margin < float(min_score_margin):
        reasons.append(f"no_positive_lift:margin={margin:+.4f}")

    return CandidatePairEvaluation(
        stage_code=stage.code,
        save_id=cand.save_id,
        seed=cand.seed,
        difficulty=cand.difficulty,
        save_t=cand.save_t,
        rng_seed=cand.rng_seed,
        accepted=(len(reasons) == 0),
        rejection_reasons=reasons,
        winner=cand,
        loser=base,
        winner_score=cand_sc,
        loser_score=base_sc,
        score_margin=margin,
        delta_bankr=delta_bankr,
        cp_leak_sum=cp_sum,
    )


def evaluate_stage_gate(
    stage: CurriculumStageSpec,
    outcomes: Sequence[CurriculumRolloutOutcome],
    *,
    stage_e_critic: Optional[StageECriticHandoff] = None,
    stage_e_critic_weight: float = 0.35,
    min_accepted_pairs: int = 1,
) -> Tuple[Dict[str, Any], List[CandidatePairEvaluation]]:
    """Evaluate all paired `(candidate, baseline)` rollouts for a stage and emit a PASS/FAIL gate."""
    by_key: Dict[Tuple[str, int], List[CurriculumRolloutOutcome]] = {}
    cp_leak_total = 0
    fow_viol_total = 0
    t0_fallback_outcomes = 0
    for o in outcomes:
        cp_leak_total += abs(int(o.cp_leak))
        fow_viol_total += abs(int(o.fow_violations))
        if o.is_t0_fallback:
            t0_fallback_outcomes += 1
        by_key.setdefault((o.save_id, int(o.rng_seed)), []).append(o)

    accepted_pairs: List[CandidatePairEvaluation] = []
    rejected_solvency = 0
    rejected_cp = 0
    rejected_survival = 0
    rejected_t0_fallback = 0
    all_evals: List[CandidatePairEvaluation] = []

    for (_sid, _rng), grp in sorted(by_key.items()):
        bases = [o for o in grp if o.is_baseline]
        cands = [o for o in grp if not o.is_baseline]
        if not bases or not cands:
            continue
        base = bases[0]
        # Pick the best passing candidate per (save_id, rng_seed)
        evals_here = [
            evaluate_candidate_vs_baseline(
                stage,
                c,
                base,
                stage_e_critic=stage_e_critic,
                stage_e_critic_weight=stage_e_critic_weight,
            )
            for c in cands
        ]
        all_evals.extend(evals_here)
        for ev in evals_here:
            if any("solvency" in r or "bankrupt" in r for r in ev.rejection_reasons):
                rejected_solvency += 1
            if any("cp_leak" in r for r in ev.rejection_reasons):
                rejected_cp += 1
            if any("capital_not_alive" in r for r in ev.rejection_reasons):
                rejected_survival += 1
            if any("t0_save_fallback" in r for r in ev.rejection_reasons):
                rejected_t0_fallback += 1
        passing = [ev for ev in evals_here if ev.accepted]
        if passing:
            best_ev = max(passing, key=lambda x: x.score_margin)
            accepted_pairs.append(best_ev)

    gate_reasons: List[str] = []
    if cp_leak_total != 0:
        gate_reasons.append(f"cp_leak_nonzero_total={cp_leak_total}")
    if fow_viol_total != 0:
        gate_reasons.append(f"fow_violations_total={fow_viol_total}")
    if len(accepted_pairs) < int(min_accepted_pairs):
        gate_reasons.append(f"insufficient_accepted_pairs:{len(accepted_pairs)}<{min_accepted_pairs}")

    unique_maps = sorted({p.seed for p in accepted_pairs})
    mean_margin = float(np.mean([p.score_margin for p in accepted_pairs])) if accepted_pairs else 0.0
    mean_delta_bankr = float(np.mean([p.delta_bankr for p in accepted_pairs])) if accepted_pairs else 0.0
    space_wins = sum(1 for p in accepted_pairs if p.winner.is_space_non_time_win)
    mean_ss_added = (
        float(np.mean([p.winner.ss_parts_added for p in accepted_pairs])) if accepted_pairs else 0.0
    )
    cap_alive_rate = (
        float(np.mean([float(p.winner.capital_alive) for p in accepted_pairs])) if accepted_pairs else 0.0
    )

    gate_summary: Dict[str, Any] = {
        "stage_code": stage.code,
        "stage_name": stage.name,
        "passed": len(gate_reasons) == 0,
        "verdict": "PASS" if len(gate_reasons) == 0 else "FAIL",
        "reasons": gate_reasons,
        "total_outcomes": len(outcomes),
        "continuation_outcomes": len(outcomes) - t0_fallback_outcomes,
        "t0_fallback_outcomes": t0_fallback_outcomes,
        "total_pairs_evaluated": len(all_evals),
        "accepted_pairs": len(accepted_pairs),
        "unique_accepted_map_seeds": len(unique_maps),
        "cp_leak_total": cp_leak_total,
        "fow_violations_total": fow_viol_total,
        "rejected_solvency": rejected_solvency,
        "rejected_cp_leak": rejected_cp,
        "rejected_survival": rejected_survival,
        "rejected_t0_fallback": rejected_t0_fallback,
        "mean_score_margin": round(mean_margin, 4),
        "mean_delta_bankr": round(mean_delta_bankr, 4),
        "winner_space_non_time_wins": space_wins,
        "winner_mean_ss_parts_added": round(mean_ss_added, 3),
        "winner_capital_alive_rate": round(cap_alive_rate, 4),
    }
    return gate_summary, accepted_pairs


# ============================================================================
# Stage `.npz` Packaging & Stage Gate + Replay Stitcher (`stitch_curriculum_batches`)
# ============================================================================
def _pad_rel_packed_2bit(rel_packed: np.ndarray, l_src: int, l_dst: int) -> np.ndarray:
    """Repack a 2-bit `(l_src, l_src)` relation matrix into a padded `(l_dst, l_dst)` buffer (pad code=3)."""
    p = np.asarray(rel_packed, dtype=np.uint8).reshape(-1)
    if l_src == l_dst:
        return p
    n_src_flat = l_src * l_src
    unpacked = np.empty(p.size * 4, dtype=np.uint8)
    unpacked[0::4] = p & 0x03
    unpacked[1::4] = (p >> 2) & 0x03
    unpacked[2::4] = (p >> 4) & 0x03
    unpacked[3::4] = (p >> 6) & 0x03
    mat_src = unpacked[:n_src_flat].reshape(l_src, l_src)
    mat_dst = np.full((l_dst, l_dst), 3, dtype=np.uint8)
    mat_dst[:l_src, :l_src] = mat_src
    flat_dst = mat_dst.reshape(-1)
    n_dst_bytes = (flat_dst.size + 3) // 4
    pad_rem = n_dst_bytes * 4 - flat_dst.size
    if pad_rem > 0:
        flat_dst = np.concatenate([flat_dst, np.full((pad_rem,), 3, dtype=np.uint8)])
    flat_dst = flat_dst.reshape(n_dst_bytes, 4)
    return (
        (flat_dst[:, 0] & 0x03)
        | ((flat_dst[:, 1] & 0x03) << 2)
        | ((flat_dst[:, 2] & 0x03) << 4)
        | ((flat_dst[:, 3] & 0x03) << 6)
    ).astype(np.uint8)


def _pad_world_axis(arr: np.ndarray, target_l: int, fill_value: Any) -> np.ndarray:
    cur_l = int(arr.shape[1])
    if cur_l == target_l:
        return arr
    pad_shape = (arr.shape[0], target_l - cur_l) + arr.shape[2:]
    pad = np.full(pad_shape, fill_value, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=1)


def make_synthetic_decision_record(
    *,
    rng: np.random.Generator,
    seed: int,
    turn: int,
    sub_id: int,
    ret: float,
    diff_id: int,
    chosen_idx: int = 0,
    num_cands: int = 4,
    world_len: int = bm.L_WORLD,
) -> Dict[str, Any]:
    """Create one compact, schema-exact decision record matching `fc_real_bnw_rl.py` (legacy L=64 & varlen)."""
    k = max(2, min(bm.MAX_CANDS, int(num_cands)))
    ch = max(0, min(k - 1, int(chosen_idx)))
    l_w = int(world_len) if int(world_len) in VALID_WORLD_BUCKETS else bm.L_WORLD
    rel_bytes = (l_w * l_w + 3) // 4
    w_mask = np.zeros((l_w,), dtype=np.bool_)
    w_mask[:6] = True
    w_feat = np.zeros((l_w, bm.D_WORLD_IN), dtype=np.float16)
    w_feat[:6] = rng.normal(0.0, 0.25, size=(6, bm.D_WORLD_IN)).astype(np.float16)
    w_type = np.zeros((l_w,), dtype=np.uint8)
    w_type[:6] = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint8)
    w_qr = np.full((l_w, 2), -1, dtype=np.int16)
    w_qr[:6] = 0
    w_rel = np.zeros((rel_bytes,), dtype=np.uint8)
    mem_prev = np.zeros((bm.D_MEM,), dtype=np.float16)

    cand_feat = rng.normal(0.0, 0.2, size=(k, bm.D_CAND_IN)).astype(np.float16)
    cand_verb = np.full((k,), 4 if sub_id == SUB_CITY_PRODUCTION else 2, dtype=np.uint8)
    cand_ptr = np.arange(k, dtype=np.int16)
    cand_rel = np.zeros((k, 2), dtype=np.int16)
    return {
        "w": {
            "world_len": l_w,
            "world_feat": w_feat,
            "world_type": w_type,
            "world_mask": w_mask,
            "world_hex_qr": w_qr,
            "world_rel_packed": w_rel,
            "mem_prev": mem_prev,
            "plan_probs": np.full((bm.N_PLANS,), 1.0 / float(bm.N_PLANS), dtype=np.float16),
            "map_w": 80,
        },
        "sub_id": int(sub_id),
        "turn": int(turn),
        "seed": int(seed),
        "diff_id": int(diff_id),
        "act_feat": rng.normal(0.0, 0.2, size=(bm.D_ACT_IN,)).astype(np.float16),
        "act_qr": np.array([10, 12], dtype=np.int16),
        "k": k,
        "cand_feat": cand_feat,
        "cand_verb": cand_verb,
        "cand_ptr": cand_ptr,
        "cand_rel_qr": cand_rel,
        "chosen_idx": ch,
        "old_logp": float(-math.log(float(k))),
        "ret": float(max(-1.25, min(1.25, ret))),
    }


def _encode_official_outcome(o: CurriculumRolloutOutcome) -> int:
    if o.won and o.non_time_win:
        return OUTCOME_OFFICIAL_NON_TIME_WIN
    if o.won:
        return OUTCOME_OFFICIAL_TIME_WIN
    if not o.alive or int(o.capital_alive) == 0:
        return OUTCOME_ELIMINATED
    return OUTCOME_SURVIVED_LOSS


def _extract_outcome_decisions(
    outcome: CurriculumRolloutOutcome,
    stage: CurriculumStageSpec,
    *,
    score_val: float,
    rng: np.random.Generator,
    unit_keep_prob: float = 0.30,
    micro_keep_prob: float = 0.15,
) -> List[Dict[str, Any]]:
    """Extract decision records from `.fct1` if available, else from `mock_decisions`."""
    if outcome.fct1_path and Path(outcome.fct1_path).is_file():
        # Read real `.fct1` decisions via `fc_build_preserve_bank` binary layout
        p = Path(outcome.fct1_path)
        raw = gzip.open(p, "rb").read() if str(p).endswith(".gz") else p.read_bytes()
        mv = memoryview(raw)
        n_bytes = len(mv)
        if n_bytes >= bm._HDR.size:
            magic, ver, dw, dc, fdtype, flags = bm._HDR.unpack_from(mv, 0)
            if magic == bm.FCT1_MAGIC and ver == bm.FCT1_VERSION and dw == bm.D_WORLD_IN and dc == bm.D_CAND_IN:
                is_varlen = (int(flags) & FCT1_FLAG_VARLEN_WORLD) != 0
                ptr_sz = 2 if is_varlen else 1
                is_fp16 = fdtype == bm.FCT1_DTYPE_FP16
                f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
                f_sz = 2 if is_fp16 else 4
                mem_plan_bytes = (bm.D_MEM + bm.N_PLANS) * f_sz
                act_feat_bytes = bm.D_ACT_IN * f_sz
                pos = bm._HDR.size
                worlds: Dict[int, Dict[str, Any]] = {}
                recs: List[Dict[str, Any]] = []
                norm_ret = float(max(-1.25, min(1.25, math.tanh(score_val / 3.0))))
                did = DIFFICULTY_TO_ID.get(outcome.difficulty, 0)
                while pos + 4 <= n_bytes:
                    (ftype,) = bm._FTYPE.unpack_from(mv, pos)
                    pos += 4
                    if ftype == bm.FCT1_FRAME_WORLD:
                        if pos + bm._WMETA.size > n_bytes:
                            break
                        w_epoch, _turn, seat, map_w, _mh, wrap_x, _na, has_mp, l_world_byte = bm._WMETA.unpack_from(mv, pos)
                        pos += bm._WMETA.size
                        l_w = int(l_world_byte) if (is_varlen and int(l_world_byte) in VALID_WORLD_BUCKETS) else bm.L_WORLD
                        hex_qr_bytes = l_w * 4
                        rel_packed_bytes = (l_w * l_w + 3) // 4
                        world_fixed_tail = l_w + l_w + hex_qr_bytes + rel_packed_bytes
                        if pos + world_fixed_tail > n_bytes:
                            break
                        mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=pos + l_w)
                        n_active = int(np.count_nonzero(mask_u8))
                        feat_bytes = n_active * bm.D_WORLD_IN * f_sz
                        extra = mem_plan_bytes if has_mp != 0 else 0
                        if pos + world_fixed_tail + feat_bytes + extra > n_bytes:
                            break
                        if int(seat) != 0:
                            pos += world_fixed_tail + feat_bytes + extra
                            continue
                        type_id = np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=pos).copy()
                        pos += l_w
                        mask = (np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=pos) != 0).copy()
                        pos += l_w
                        hex_qr = np.frombuffer(mv, dtype="<i2", count=l_w * 2, offset=pos).reshape(l_w, 2).copy()
                        pos += hex_qr_bytes
                        rel_packed = np.frombuffer(mv, dtype=np.uint8, count=rel_packed_bytes, offset=pos).copy()
                        pos += rel_packed_bytes
                        feat = np.zeros((l_w, bm.D_WORLD_IN), dtype=np.float16)
                        if n_active > 0:
                            av = np.frombuffer(mv, dtype=f_dt, count=n_active * bm.D_WORLD_IN, offset=pos)
                            feat[mask] = av.astype(np.float16, copy=False).reshape(n_active, bm.D_WORLD_IN)
                            pos += feat_bytes
                        mem_prev = np.zeros((bm.D_MEM,), dtype=np.float16)
                        plan_probs: Optional[np.ndarray] = None
                        if has_mp != 0:
                            mem_prev = np.frombuffer(mv, dtype=f_dt, count=bm.D_MEM, offset=pos).astype(np.float16).copy()
                            plan_probs = np.frombuffer(
                                mv, dtype=f_dt, count=bm.N_PLANS, offset=pos + bm.D_MEM * f_sz
                            ).astype(np.float16).copy()
                            pos += extra
                        eff_map_w = int(map_w) if (wrap_x != 0 and map_w > 0) else 0
                        w_entry: Dict[str, Any] = {
                            "world_len": l_w,
                            "world_feat": feat,
                            "world_type": type_id,
                            "world_mask": mask,
                            "world_hex_qr": hex_qr,
                            "world_rel_packed": rel_packed,
                            "mem_prev": mem_prev,
                            "map_w": eff_map_w,
                        }
                        if plan_probs is not None:
                            w_entry["plan_probs"] = plan_probs
                        worlds[int(w_epoch)] = w_entry
                    elif ftype == bm.FCT1_FRAME_DECISION:
                        if pos + bm._DMETA.size + act_feat_bytes > n_bytes:
                            break
                        (
                            turn, seat, sub_id, _is_t, _orig, num_cands, w_epoch,
                            act_q, act_r, chosen_idx, _res, log_prob, _ve,
                        ) = bm._DMETA.unpack_from(mv, pos)
                        pos += bm._DMETA.size
                        k = int(num_cands)
                        cands_bytes = k * (1 + ptr_sz + 4 + bm.D_CAND_IN * f_sz)
                        if pos + act_feat_bytes + cands_bytes > n_bytes:
                            break
                        if int(seat) != 0 or k < 2 or k > bm.MAX_CANDS or chosen_idx < 0 or chosen_idx >= k:
                            pos += act_feat_bytes + cands_bytes
                            continue
                        sid_i = int(sub_id)
                        # Keep 100% of stage-focused subsystems; subsample high-volume non-focus micro
                        if sid_i not in stage.focus_subsystems:
                            if sid_i == SUB_UNIT_ORDER and unit_keep_prob < 1.0 and rng.random() > unit_keep_prob:
                                pos += act_feat_bytes + cands_bytes
                                continue
                            if sid_i in (SUB_CITY_CITIZENS, SUB_SETTLER_WORKER, SUB_DIPLOMACY_PROACTIVE) and micro_keep_prob < 1.0 and rng.random() > micro_keep_prob:
                                pos += act_feat_bytes + cands_bytes
                                continue
                        w = worlds.get(int(w_epoch))
                        if w is None or not math.isfinite(float(log_prob)):
                            pos += act_feat_bytes + cands_bytes
                            continue
                        act_feat = np.frombuffer(mv, dtype=f_dt, count=bm.D_ACT_IN, offset=pos).astype(np.float16).copy()
                        pos += act_feat_bytes
                        cv = np.frombuffer(mv, dtype=np.uint8, count=k, offset=pos).copy()
                        pos += k
                        if is_varlen:
                            cp = np.frombuffer(mv, dtype="<i2", count=k, offset=pos).astype(np.int16, copy=True)
                            pos += k * 2
                        else:
                            cp = np.frombuffer(mv, dtype=np.int8, count=k, offset=pos).astype(np.int16, copy=True)
                            pos += k
                        cr = np.frombuffer(mv, dtype="<i2", count=k * 2, offset=pos).reshape(k, 2).copy()
                        pos += k * 4
                        cf = np.frombuffer(mv, dtype=f_dt, count=k * bm.D_CAND_IN, offset=pos).astype(np.float16).reshape(k, bm.D_CAND_IN).copy()
                        pos += k * bm.D_CAND_IN * f_sz
                        recs.append(
                            {
                                "w": w,
                                "sub_id": sid_i,
                                "turn": int(turn),
                                "seed": int(outcome.seed),
                                "diff_id": did,
                                "act_feat": act_feat,
                                "act_qr": np.array([act_q, act_r], dtype=np.int16),
                                "k": k,
                                "cand_verb": cv,
                                "cand_ptr": cp,
                                "cand_rel_qr": cr,
                                "cand_feat": cf,
                                "chosen_idx": int(chosen_idx),
                                "old_logp": float(log_prob),
                                "ret": norm_ret,
                            }
                        )
                    elif ftype == bm.FCT1_FRAME_OUTCOME:
                        pos += bm._OUTCOME.size
                    else:
                        break
                if recs:
                    return recs

    return [dict(r) for r in outcome.mock_decisions]


def package_stage_pairs_to_npz(
    stage: CurriculumStageSpec,
    accepted_pairs: Sequence[CandidatePairEvaluation],
    out_path: Path,
    *,
    held_out_seeds: Iterable[int] = (),
    extra_blocked_seeds: Iterable[int] = (),
    max_cands: int = 64,
    cap_risk_horizon: int = 20,
    seed: int = 42,
    compressed: bool = True,
) -> Dict[str, Any]:
    """Package accepted, solvency-guarded, `cp_leak==0` stage pairs into a verified `.npz`."""
    # Strict pre-pack integrity & disjointness checks
    for pr in accepted_pairs:
        if not pr.accepted:
            raise CurriculumIntegrityError(f"Refusing to pack unaccepted pair for {pr.save_id}: {pr.rejection_reasons}")
        if pr.winner.is_t0_fallback or pr.loser.is_t0_fallback:
            raise CurriculumIntegrityError(f"Refusing to pack T0 save-fallback pair for {pr.save_id}")
        if pr.cp_leak_sum != 0 or not (pr.winner.is_clean and pr.loser.is_clean):
            raise CurriculumIntegrityError(f"cp_leak != 0 or FoW violation in pair for {pr.save_id}")
        if pr.delta_bankr > float(stage.solvency_max_delta_bankr) + 1e-9:
            raise CurriculumIntegrityError(
                f"Solvency guard violation in pair for {pr.save_id}: delta_bankr={pr.delta_bankr:+.2f}"
            )

    validate_map_seed_disjointness(
        [pr.seed for pr in accepted_pairs],
        held_out_seeds=held_out_seeds,
        extra_blocked_seeds=extra_blocked_seeds,
        check_reserved_ranges=True,
    )

    rng = np.random.default_rng(int(seed))
    samples: List[Dict[str, Any]] = []
    next_dec_id = 1
    seen_traj: Set[Tuple[str, int, int]] = set()

    for pr in accepted_pairs:
        base_gid = 100_000 + int(_deterministic_u64_seed(stage.code, pr.save_id, pr.seed, pr.save_t, pr.rng_seed) % 899_999)
        for out_obj, cf_sc, d_bankr in (
            (pr.winner, pr.winner_score, pr.delta_bankr),
            (pr.loser, pr.loser_score, 0.0),
        ):
            tkey = (pr.save_id, int(out_obj.plan_id), int(out_obj.rng_seed))
            if tkey in seen_traj:
                continue
            seen_traj.add(tkey)
            recs = _extract_outcome_decisions(out_obj, stage, score_val=cf_sc, rng=rng)
            off_code = _encode_official_outcome(out_obj)
            max_t = max((int(r["turn"]) for r in recs), default=int(out_obj.end_turn))
            for r in recs:
                rc = dict(r)
                t_i = int(rc["turn"])
                if off_code == OUTCOME_ELIMINATED:
                    c_lbl = 1.0 if (max_t - t_i) <= int(cap_risk_horizon) else 0.0
                    c_val = True
                else:
                    if (max_t - t_i) >= int(cap_risk_horizon):
                        c_lbl = 0.0
                        c_val = True
                    else:
                        c_lbl = -1.0
                        c_val = False
                rc["cf_score"] = float(cf_sc)
                rc["cf_group_id"] = int(base_gid) * 32 + int(rc["sub_id"])
                rc["official_outcome"] = int(off_code)
                rc["decision_id"] = int(next_dec_id)
                rc["save_turn"] = int(pr.save_t)
                rc["plan_id"] = int(out_obj.plan_id)
                rc["stage_id"] = int(stage.stage_id)
                rc["sample_weight"] = 1.0
                rc["cp_leak"] = 0
                rc["delta_bankr"] = float(d_bankr)
                rc["solvency_passed"] = True
                rc["cap_risk_20t_label"] = float(c_lbl)
                rc["cap_risk_20t_valid"] = bool(c_val)
                next_dec_id += 1
                samples.append(rc)

    N = len(samples)
    K = max(2, min(int(max_cands), max((int(s["k"]) for s in samples), default=2)))
    l_max = bm.L_WORLD
    for s in samples:
        w_s = s["w"]
        l_s = int(w_s.get("world_len", int(np.asarray(w_s["world_feat"]).shape[0])))
        if l_s > l_max:
            l_max = l_s
    rel_packed_max_bytes = (l_max * l_max + 3) // 4

    wf = np.zeros((N, l_max, bm.D_WORLD_IN), dtype=np.float16)
    wt = np.zeros((N, l_max), dtype=np.uint8)
    wm = np.zeros((N, l_max), dtype=np.bool_)
    wqr = np.full((N, l_max, 2), -1, dtype=np.int16)
    wrel_p = np.zeros((N, rel_packed_max_bytes), dtype=np.uint8)
    world_len_arr = np.empty((N,), dtype=np.int16)
    mp = np.zeros((N, bm.D_MEM), dtype=np.float16)
    plan_probs = np.zeros((N, bm.N_PLANS), dtype=np.float16)
    af = np.zeros((N, bm.D_ACT_IN), dtype=np.float16)
    aqr = np.zeros((N, 2), dtype=np.int16)
    sid = np.zeros((N,), dtype=np.uint8)
    cf = np.zeros((N, K, bm.D_CAND_IN), dtype=np.float16)
    cv = np.zeros((N, K), dtype=np.uint8)
    cp = np.full((N, K), -1, dtype=np.int16)
    cr = np.zeros((N, K, 2), dtype=np.int16)
    cm = np.zeros((N, K), dtype=np.bool_)
    chosen = np.zeros((N,), dtype=np.int16)
    old_lp = np.zeros((N,), dtype=np.float32)
    ret = np.zeros((N,), dtype=np.float32)
    map_w = np.zeros((N,), dtype=np.int16)
    seeds = np.zeros((N,), dtype=np.int32)
    turns = np.zeros((N,), dtype=np.int16)
    diff_ids = np.zeros((N,), dtype=np.uint8)

    cf_score = np.zeros((N,), dtype=np.float32)
    cf_group_id = np.zeros((N,), dtype=np.int64)
    official_outcome = np.zeros((N,), dtype=np.int32)
    decision_id = np.zeros((N,), dtype=np.int64)
    save_turn = np.zeros((N,), dtype=np.int16)
    plan_id = np.zeros((N,), dtype=np.int16)
    stage_id_arr = np.full((N,), int(stage.stage_id), dtype=np.uint8)
    sample_weight = np.ones((N,), dtype=np.float32)
    cp_leak_arr = np.zeros((N,), dtype=np.int32)
    delta_bankr_arr = np.zeros((N,), dtype=np.float32)
    solvency_passed_arr = np.ones((N,), dtype=np.bool_)
    cap_lbl = np.full((N,), -1.0, dtype=np.float32)
    cap_val = np.zeros((N,), dtype=np.bool_)

    rel_pad_cache: Dict[int, np.ndarray] = {}
    for i, s in enumerate(samples):
        w = s["w"]
        l_i = int(w.get("world_len", int(np.asarray(w["world_feat"]).shape[0])))
        world_len_arr[i] = l_i
        wf[i, :l_i] = w["world_feat"]
        wt[i, :l_i] = w["world_type"]
        wm[i, :l_i] = w["world_mask"]
        wqr[i, :l_i] = w["world_hex_qr"]
        if l_i == l_max:
            wrel_p[i] = w["world_rel_packed"]
        else:
            wid = id(w)
            padded_rel = rel_pad_cache.get(wid)
            if padded_rel is None:
                padded_rel = _pad_rel_packed_2bit(w["world_rel_packed"], l_i, l_max)
                rel_pad_cache[wid] = padded_rel
            wrel_p[i] = padded_rel
        mp[i] = w["mem_prev"]
        pp_i = s.get("plan_probs", w.get("plan_probs"))
        if pp_i is not None:
            pp_arr = np.asarray(pp_i, dtype=np.float16).reshape(-1)
            if pp_arr.shape[0] == bm.N_PLANS:
                plan_probs[i] = pp_arr
        af[i] = s["act_feat"]
        aqr[i] = s["act_qr"]
        sid[i] = int(s["sub_id"])
        k = min(K, int(s["k"]))
        cf[i, :k] = s["cand_feat"][:k]
        cv[i, :k] = s["cand_verb"][:k]
        cp[i, :k] = np.asarray(s["cand_ptr"][:k], dtype=np.int16)
        cr[i, :k] = s["cand_rel_qr"][:k]
        cm[i, :k] = True
        chosen[i] = min(k - 1, int(s["chosen_idx"]))
        old_lp[i] = float(s["old_logp"])
        ret[i] = float(s["ret"])
        map_w[i] = int(w["map_w"])
        seeds[i] = int(s["seed"])
        turns[i] = int(s["turn"])
        diff_ids[i] = int(s.get("diff_id", 0))
        cf_score[i] = float(s["cf_score"])
        cf_group_id[i] = int(s["cf_group_id"])
        official_outcome[i] = int(s["official_outcome"])
        decision_id[i] = int(s["decision_id"])
        save_turn[i] = int(s["save_turn"])
        plan_id[i] = int(s["plan_id"])
        delta_bankr_arr[i] = float(s["delta_bankr"])
        cap_lbl[i] = float(s["cap_risk_20t_label"])
        cap_val[i] = bool(s["cap_risk_20t_valid"])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_fn = np.savez_compressed if compressed else np.savez
    save_fn(
        out_path,
        world_feat=wf,
        world_type=wt,
        world_mask=wm,
        world_hex_qr=wqr,
        world_rel_packed=wrel_p,
        world_len=world_len_arr,
        mem_prev=mp,
        plan_probs=plan_probs,
        act_feat=af,
        act_qr=aqr,
        sub_id=sid,
        cand_feat=cf,
        cand_verb=cv,
        cand_ptr=cp,
        cand_rel_qr=cr,
        cand_mask=cm,
        chosen_idx=chosen,
        old_logp=old_lp,
        returns=ret,
        map_w=map_w,
        seed=seeds,
        turn=turns,
        diff_id=diff_ids,
        cf_score=cf_score,
        cf_group_id=cf_group_id,
        official_outcome=official_outcome,
        decision_id=decision_id,
        save_turn=save_turn,
        plan_id=plan_id,
        stage_id=stage_id_arr,
        sample_weight=sample_weight,
        cp_leak=cp_leak_arr,
        delta_bankr=delta_bankr_arr,
        solvency_passed=solvency_passed_arr,
        cap_risk_20t_label=cap_lbl,
        cap_risk_20t_valid=cap_val,
    )
    return {
        "stage_code": stage.code,
        "path": str(out_path),
        "n_samples": N,
        "n_pairs": len(accepted_pairs),
        "unique_seeds": sorted({int(s) for s in seeds.tolist()}),
        "max_k": K,
        "max_world_len": int(l_max),
        "cp_leak_verified_zero": True,
        "solvency_verified": True,
        "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 4),
    }


def _pad_cand_axis(arr: np.ndarray, target_k: int, fill_value: Any) -> np.ndarray:
    cur_k = int(arr.shape[1])
    if cur_k == target_k:
        return arr
    pad_shape = (arr.shape[0], target_k - cur_k) + arr.shape[2:]
    pad = np.full(pad_shape, fill_value, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=1)


def stitch_curriculum_batches(
    stage_npz_paths: Mapping[str, Union[str, os.PathLike[str]]],
    out_path: Union[str, os.PathLike[str]],
    *,
    stage_weights: Optional[Mapping[str, float]] = None,
    held_out_seeds: Iterable[int] = (),
    extra_blocked_seeds: Iterable[int] = (),
    require_cp_leak_zero: bool = True,
    require_solvency_gate: bool = True,
    max_delta_bankr: float = 0.0,
    compressed: bool = True,
) -> Dict[str, Any]:
    """Stage Gate & Replay Stitcher: combine verified Stage E/M/O `.npz` files with strict guards.

    Enforces:
      1. Strict map-level disjointness (`MapLeakageError` if ANY train seed overlaps
         `held_out_seeds`, `extra_blocked_seeds`, or reserved `898xxx`/`899xxx`/`900xxx` ranges).
      2. Strict `cp_leak == 0` gate (`CurriculumIntegrityError` if any sample has `cp_leak != 0`).
      3. Strict solvency gate (`CurriculumIntegrityError` if any sample has `solvency_passed == False`
         or `delta_bankr > max_delta_bankr`).
      4. Exact stage-balanced `sample_weight` (`float32`, mean = 1.0, exact target mass per stage).
      5. Collision-free `cf_group_id` and `decision_id` across stages + clean `K` padding.
    """
    if not stage_npz_paths:
        raise ValueError("stage_npz_paths must contain at least one stage `.npz` file")

    ordered_codes: List[str] = []
    for c in BACKWARDS_STAGE_ORDER:
        if c in stage_npz_paths:
            ordered_codes.append(c)
    for c in stage_npz_paths:
        if c not in ordered_codes:
            ordered_codes.append(c)

    loaded: List[Tuple[str, int, Dict[str, np.ndarray]]] = []
    all_train_seeds: List[int] = []
    k_max = 2
    l_max = bm.L_WORLD

    for code in ordered_codes:
        norm_code = str(code).strip().upper()
        if norm_code not in STAGE_CODE_TO_ID:
            raise ValueError(f"Unknown curriculum stage code {code!r}; expected one of {BACKWARDS_STAGE_ORDER}")
        p = Path(stage_npz_paths[code])
        if not p.is_file():
            raise FileNotFoundError(f"Stage {norm_code} `.npz` not found: {p}")
        with np.load(p, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        missing = [k for k in BASE_NPZ_KEYS if k not in arrays]
        if missing:
            raise CurriculumIntegrityError(f"Stage {norm_code} `.npz` ({p}) missing base keys: {missing}")

        n_i = int(arrays["seed"].shape[0])
        if n_i == 0:
            continue

        # 1. Strict `cp_leak == 0` gate
        if require_cp_leak_zero and "cp_leak" in arrays:
            cp_vals = np.asarray(arrays["cp_leak"], dtype=np.int64)
            bad_cp = int(np.count_nonzero(cp_vals != 0))
            if bad_cp > 0:
                raise CurriculumIntegrityError(
                    f"Stage {norm_code} `.npz` failed cp_leak==0 gate: {bad_cp} samples have cp_leak != 0"
                )

        # 2. Strict solvency gate
        if require_solvency_gate:
            if "solvency_passed" in arrays:
                solv_ok = np.asarray(arrays["solvency_passed"], dtype=np.bool_)
                bad_s = int(np.count_nonzero(~solv_ok))
                if bad_s > 0:
                    raise CurriculumIntegrityError(
                        f"Stage {norm_code} `.npz` failed solvency gate: {bad_s} samples marked insolvent"
                    )
            if "delta_bankr" in arrays:
                db_vals = np.asarray(arrays["delta_bankr"], dtype=np.float32)
                bad_db = int(np.count_nonzero(db_vals > float(max_delta_bankr) + 1e-6))
                if bad_db > 0:
                    raise CurriculumIntegrityError(
                        f"Stage {norm_code} `.npz` failed solvency gate: {bad_db} samples have delta_bankr > {max_delta_bankr}"
                    )

        all_train_seeds.extend(int(s) for s in arrays["seed"].tolist())
        k_max = max(k_max, int(arrays["cand_feat"].shape[1]))
        l_max = max(l_max, int(arrays["world_feat"].shape[1]))
        loaded.append((norm_code, STAGE_CODE_TO_ID[norm_code], arrays))

    if not loaded:
        raise CurriculumIntegrityError("All provided stage `.npz` files are empty (0 total samples)")

    # 3. Strict map-seed disjointness across ALL stitched stages
    disjoint_report = validate_map_seed_disjointness(
        all_train_seeds,
        held_out_seeds=held_out_seeds,
        extra_blocked_seeds=extra_blocked_seeds,
        check_reserved_ranges=True,
    )

    # 4. Compute exact stage-balanced target weight shares
    raw_weights: Dict[str, float] = {}
    for code, _sid, _arrs in loaded:
        if stage_weights is not None and code in stage_weights:
            w = float(stage_weights[code])
        else:
            w = float(CURRICULUM_STAGES[code].default_weight_share)
        if w <= 0.0:
            raise ValueError(f"Stage {code} weight must be > 0, got {w}")
        raw_weights[code] = w
    w_total = sum(raw_weights.values())
    norm_shares = {c: raw_weights[c] / w_total for c in raw_weights}

    total_n = sum(int(arrs["seed"].shape[0]) for _, _, arrs in loaded)
    cat_chunks: Dict[str, List[np.ndarray]] = {}
    stage_counts: Dict[str, int] = {}
    stage_weight_mass: Dict[str, float] = {}
    per_stage_seeds: Dict[str, List[int]] = {}

    dec_offset = 0
    for idx_s, (code, sid_num, arrs) in enumerate(loaded):
        n_i = int(arrs["seed"].shape[0])
        stage_counts[code] = n_i
        per_stage_seeds[code] = sorted({int(s) for s in arrs["seed"].tolist()})
        per_sample_w = float((norm_shares[code] / float(n_i)) * float(total_n))
        sw_arr = np.full((n_i,), per_sample_w, dtype=np.float32)
        stage_weight_mass[code] = round(float(sw_arr.sum()) / float(total_n), 6)

        # Collision-free offsets for cf_group_id and decision_id across stages
        gid_base = (
            arrs["cf_group_id"].astype(np.int64)
            if "cf_group_id" in arrs
            else (arrs["seed"].astype(np.int64) * 32 + arrs["sub_id"].astype(np.int64))
        )
        gid_shifted = gid_base + np.int64((sid_num + 1) * 100_000_000_000)

        did_arr = np.arange(dec_offset + 1, dec_offset + n_i + 1, dtype=np.int64)
        dec_offset += n_i

        l_i = int(arrs["world_feat"].shape[1])
        wl_arr = (
            arrs["world_len"].astype(np.int16, copy=False)
            if "world_len" in arrs
            else np.full((n_i,), l_i, dtype=np.int16)
        )
        wrel_raw = arrs["world_rel_packed"].astype(np.uint8, copy=False)
        if l_i < l_max:
            dst_rel_bytes = (l_max * l_max + 3) // 4
            wrel_padded = np.empty((n_i, dst_rel_bytes), dtype=np.uint8)
            for ri in range(n_i):
                wrel_padded[ri] = _pad_rel_packed_2bit(wrel_raw[ri], l_i, l_max)
        else:
            wrel_padded = wrel_raw

        stage_block: Dict[str, np.ndarray] = {
            "world_feat": _pad_world_axis(arrs["world_feat"].astype(np.float16, copy=False), l_max, 0.0),
            "world_type": _pad_world_axis(arrs["world_type"].astype(np.uint8, copy=False), l_max, 0),
            "world_mask": _pad_world_axis(arrs["world_mask"].astype(np.bool_, copy=False), l_max, False),
            "world_hex_qr": _pad_world_axis(arrs["world_hex_qr"].astype(np.int16, copy=False), l_max, -1),
            "world_rel_packed": wrel_padded,
            "world_len": wl_arr,
            "mem_prev": arrs["mem_prev"].astype(np.float16, copy=False),
            "plan_probs": (
                arrs["plan_probs"].astype(np.float16, copy=False)
                if "plan_probs" in arrs
                else np.zeros((n_i, bm.N_PLANS), dtype=np.float16)
            ),
            "act_feat": arrs["act_feat"].astype(np.float16, copy=False),
            "act_qr": arrs["act_qr"].astype(np.int16, copy=False),
            "sub_id": arrs["sub_id"].astype(np.uint8, copy=False),
            "cand_feat": _pad_cand_axis(arrs["cand_feat"].astype(np.float16, copy=False), k_max, 0.0),
            "cand_verb": _pad_cand_axis(arrs["cand_verb"].astype(np.uint8, copy=False), k_max, 0),
            "cand_ptr": _pad_cand_axis(arrs["cand_ptr"].astype(np.int16, copy=False), k_max, -1),
            "cand_rel_qr": _pad_cand_axis(arrs["cand_rel_qr"].astype(np.int16, copy=False), k_max, 0),
            "cand_mask": _pad_cand_axis(arrs["cand_mask"].astype(np.bool_, copy=False), k_max, False),
            "chosen_idx": arrs["chosen_idx"].astype(np.int16, copy=False),
            "old_logp": arrs["old_logp"].astype(np.float32, copy=False),
            "returns": arrs["returns"].astype(np.float32, copy=False),
            "map_w": arrs["map_w"].astype(np.int16, copy=False),
            "seed": arrs["seed"].astype(np.int32, copy=False),
            "turn": arrs["turn"].astype(np.int16, copy=False),
            "diff_id": arrs["diff_id"].astype(np.uint8, copy=False),
            "cf_score": (
                arrs["cf_score"].astype(np.float32, copy=False)
                if "cf_score" in arrs
                else arrs["returns"].astype(np.float32, copy=False)
            ),
            "cf_group_id": gid_shifted,
            "official_outcome": (
                arrs["official_outcome"].astype(np.int32, copy=False)
                if "official_outcome" in arrs
                else np.zeros((n_i,), dtype=np.int32)
            ),
            "decision_id": did_arr,
            "save_turn": (
                arrs["save_turn"].astype(np.int16, copy=False)
                if "save_turn" in arrs
                else np.zeros((n_i,), dtype=np.int16)
            ),
            "plan_id": (
                arrs["plan_id"].astype(np.int16, copy=False)
                if "plan_id" in arrs
                else np.zeros((n_i,), dtype=np.int16)
            ),
            "stage_id": np.full((n_i,), sid_num, dtype=np.uint8),
            "sample_weight": sw_arr,
            "cp_leak": np.zeros((n_i,), dtype=np.int32),
            "delta_bankr": (
                arrs["delta_bankr"].astype(np.float32, copy=False)
                if "delta_bankr" in arrs
                else np.zeros((n_i,), dtype=np.float32)
            ),
            "solvency_passed": np.ones((n_i,), dtype=np.bool_),
            "cap_risk_20t_label": (
                arrs["cap_risk_20t_label"].astype(np.float32, copy=False)
                if "cap_risk_20t_label" in arrs
                else np.full((n_i,), -1.0, dtype=np.float32)
            ),
            "cap_risk_20t_valid": (
                arrs["cap_risk_20t_valid"].astype(np.bool_, copy=False)
                if "cap_risk_20t_valid" in arrs
                else np.zeros((n_i,), dtype=np.bool_)
            ),
        }
        for k, v in stage_block.items():
            cat_chunks.setdefault(k, []).append(v)

    merged: Dict[str, np.ndarray] = {k: np.concatenate(chunks, axis=0) for k, chunks in cat_chunks.items()}

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_fn = np.savez_compressed if compressed else np.savez
    save_fn(out_p, **merged)

    manifest = {
        "stitched_npz": str(out_p),
        "total_samples": int(total_n),
        "max_k": int(k_max),
        "max_world_len": int(l_max),
        "stages_included": [c for c, _, _ in loaded],
        "stage_counts": stage_counts,
        "stage_target_shares": {c: round(norm_shares[c], 6) for c in norm_shares},
        "stage_realized_weight_shares": stage_weight_mass,
        "mean_sample_weight": round(float(merged["sample_weight"].mean()), 6),
        "cp_leak_verified_zero": True,
        "solvency_verified": True,
        "disjointness": disjoint_report,
        "per_stage_seeds": per_stage_seeds,
        "size_mb": round(out_p.stat().st_size / (1024.0 * 1024.0), 4),
    }
    manifest_p = out_p.with_name(f"{out_p.stem}_stitch_manifest.json")
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_p)
    return manifest


# ============================================================================
# Zero-VM Deterministic Dry-Run Executor & Live Multi-VM Spot Fleet Runner
# ============================================================================
RolloutExecutor = Callable[[Sequence[CurriculumRolloutTask]], List[CurriculumRolloutOutcome]]


def make_dry_run_executor(
    *,
    seed_salt: int = 20261208,
) -> RolloutExecutor:
    """Deterministic local zero-VM executor for `--dry-run` & unit tests."""

    def _run(tasks: Sequence[CurriculumRolloutTask]) -> List[CurriculumRolloutOutcome]:
        out: List[CurriculumRolloutOutcome] = []
        for t in tasks:
            stage = CURRICULUM_STAGES[t.stage_code]
            verify_curriculum_fow_env(t.env, require_bias_none=(t.plan.plan_bias == "none"))
            # Verify horizon math never overshoots T360!
            expected_sim = stage.sim_turns_for(t.position.save_t)
            if int(t.sim_turns) != expected_sim:
                raise HorizonMathError(
                    f"Task sim_turns mismatch for {t.position.save_id}: got {t.sim_turns}, expected {expected_sim}"
                )

            h = hashlib.sha256(
                f"{t.stage_code}:{t.position.save_id}:{t.plan.plan_id}:{t.rng_seed}:{seed_salt}".encode("utf-8")
            ).digest()
            dec_rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            u01 = int.from_bytes(h[8:12], "little") / float(0xFFFFFFFF)
            did = DIFFICULTY_TO_ID.get(t.position.difficulty, 0)

            is_base = t.plan.is_baseline
            end_turn = min(stage.target_turn, t.position.save_t + t.sim_turns)
            won = False
            non_time = False
            vtype = "NONE"
            alive = True
            cap_alive = 1
            cities = 4
            pop = 48
            sci = 200.0
            prod = 110.0
            techs = 32
            workers = 3
            mil = 160.0
            gpt = 12.0
            treasury = 220.0
            happiness = 6.0
            bankr = 3
            apollo_t: Optional[int] = None
            ss_picked = 0
            ss_added = 0

            if stage.code == "E":
                cities = 5
                pop = 96
                techs = 74
                prod = 210.0
                if is_base:
                    sci = 540.0 + 30.0 * u01
                    bankr = 4
                    apollo_t = min(end_turn, t.position.save_t + 25)
                    ss_picked = 3
                    ss_added = 3
                elif t.plan.plan_id in (1, 2):
                    sci = 680.0 + 40.0 * u01
                    bankr = 1
                    apollo_t = min(end_turn, t.position.save_t + 16)
                    ss_picked = 6
                    ss_added = 6
                    won = True
                    non_time = True
                    vtype = "SPACE"
                    end_turn = min(stage.target_turn, t.position.save_t + max(35, t.sim_turns - 12))
                elif t.plan.plan_id == 3:
                    sci = 640.0 + 30.0 * u01
                    bankr = 2
                    apollo_t = min(end_turn, t.position.save_t + 20)
                    ss_picked = 5
                    ss_added = 5
                else:
                    # Wide explore sometimes incurs extra bankruptcy so solvency guard is exercised
                    sci = 620.0
                    bankr = 7
                    apollo_t = min(end_turn, t.position.save_t + 22)
                    ss_picked = 4
                    ss_added = 4
            elif stage.code == "M":
                cities = 4
                pop = 62
                techs = 46
                prod = 135.0
                if is_base:
                    sci = 235.0 + 20.0 * u01
                    bankr = 5
                elif t.plan.plan_id in (1, 2, 3):
                    sci = 365.0 + 35.0 * u01 + 12.0 * t.plan.plan_id
                    techs = 52
                    pop = 72
                    prod = 165.0
                    bankr = 2
                else:
                    sci = 310.0
                    bankr = 8  # Exercises solvency guard rejection
            else:  # Stage O
                techs = 22
                prod = 58.0
                if is_base:
                    alive = (t.position.seed % 3 != 0)
                    cap_alive = 1 if alive else 0
                    cities = 2 if alive else 0
                    workers = 1 if alive else 0
                    sci = 62.0 if alive else 0.0
                    mil = 75.0
                    bankr = 4
                    if not alive:
                        end_turn = min(end_turn, t.position.save_t + 30)
                        vtype = "ELIMINATED"
                elif t.plan.plan_id in (1, 2, 3):
                    alive = True
                    cap_alive = 1
                    cities = 4 if t.plan.plan_id == 3 else 3
                    workers = 3
                    pop = 26
                    sci = 108.0 + 14.0 * u01
                    techs = 25
                    mil = 145.0
                    bankr = 1
                else:
                    alive = True
                    cap_alive = 1
                    cities = 3
                    workers = 2
                    sci = 88.0
                    bankr = 6  # Exercises solvency guard rejection

            subs_pool = t.plan.subsystems if t.plan.subsystems else stage.focus_subsystems
            ret_hint = 0.85 if (won and non_time) else (0.35 if (not is_base and cap_alive == 1) else (-0.75 if not alive else 0.05))
            mock_decs = [
                make_synthetic_decision_record(
                    rng=dec_rng,
                    seed=t.position.seed,
                    turn=min(end_turn, t.position.save_t + j * 4),
                    sub_id=int(subs_pool[j % len(subs_pool)]),
                    ret=ret_hint,
                    diff_id=did,
                    chosen_idx=(0 if is_base else (1 + (j % 2))),
                )
                for j in range(4)
            ]

            out.append(
                CurriculumRolloutOutcome(
                    stage_code=t.stage_code,
                    save_id=t.position.save_id,
                    seed=t.position.seed,
                    map_name=t.position.map_name,
                    difficulty=t.position.difficulty,
                    save_t=t.position.save_t,
                    target_turn=t.position.target_turn,
                    sim_turns=t.sim_turns,
                    end_turn=end_turn,
                    plan_id=t.plan.plan_id,
                    plan_name=t.plan.name,
                    is_baseline=is_base,
                    rng_seed=t.rng_seed,
                    rc=0,
                    cp_leak=0,
                    fow_violations=0,
                    strict_audit_enabled=True,
                    official_ended=bool(won or not alive),
                    won=won,
                    non_time_win=non_time,
                    victory_type=vtype,
                    alive=alive,
                    capital_alive=cap_alive,
                    cities=cities,
                    pop=pop,
                    science=round(sci, 2),
                    production=round(prod, 2),
                    techs=techs,
                    workers=workers,
                    military=round(mil, 2),
                    gpt=round(gpt, 2),
                    treasury=round(treasury, 2),
                    happiness=round(happiness, 2),
                    bankrupt_turns=bankr,
                    vts_rank=(1 if (won or not is_base) else 4),
                    apollo_done_turn=apollo_t,
                    ss_parts_picked=ss_picked,
                    ss_parts_added=ss_added,
                    rejected_non_ss_gp_actions=0,
                    mock_decisions=mock_decs,
                    wall_s=0.01,
                    loaded_from_save=True,
                    actual_start_turn=t.position.save_t,
                )
            )
        return out

    return _run


class BackwardsCurriculumSpotRunner:
    """Multi-VM Spot CPU executor for native `v22` backwards curriculum with unconditional `finally:` stop."""

    def __init__(
        self,
        *,
        checkpoint: str = DEFAULT_CHECKPOINT,
        binary: str = DEFAULT_BINARY,
        db_path: str = DEFAULT_DB,
        lua_root: str = DEFAULT_LUA,
        vms: int = 4,
        fleet_offset: int = 0,
        workers_per_vm: int = 96,
        local_fct1_dir: Optional[Path] = None,
        use_claims: bool = False,
        claims_dir: Path = fleet.DEFAULT_CLAIMS_DIR,
        claim_owner: str = "",
        claim_ttl_sec: float = 3600.0,
        ssh_prep_timeout_sec: float = fleet.SSH_PREP_TIMEOUT_SEC,
        scp_timeout_sec: float = fleet.SCP_TIMEOUT_SEC,
        shard_timeout_sec: float = fleet.SHARD_EVAL_TIMEOUT_SEC,
        job_timeout_sec: float = 900.0,
        engine_profile: str = "auto",
        allow_t0_fallback: bool = False,
    ) -> None:
        self.checkpoint = str(checkpoint)
        self.binary = str(binary)
        self.db_path = str(db_path)
        self.lua_root = str(lua_root)
        self.vms = max(1, min(int(vms), len(fleet.DEFAULT_FLEET)))
        self.fleet_offset = max(0, min(int(fleet_offset), len(fleet.DEFAULT_FLEET) - 1))
        self.workers_per_vm = int(workers_per_vm)
        self.local_fct1_dir = Path(local_fct1_dir) if local_fct1_dir else None
        self.use_claims = bool(use_claims or claim_owner)
        self.claims_dir = Path(claims_dir)
        self.claim_owner = str(claim_owner)
        self.claim_ttl_sec = float(claim_ttl_sec)
        self.ssh_prep_timeout_sec = float(ssh_prep_timeout_sec)
        self.scp_timeout_sec = float(scp_timeout_sec)
        self.shard_timeout_sec = float(shard_timeout_sec)
        self.job_timeout_sec = float(job_timeout_sec)
        self.engine_profile = str(engine_profile)
        self.allow_t0_fallback = bool(allow_t0_fallback)
        self._target_vms: List[Tuple[str, str]] = list(
            fleet.DEFAULT_FLEET[
                self.fleet_offset : self.fleet_offset + min(self.vms, len(fleet.DEFAULT_FLEET) - self.fleet_offset)
            ]
        )
        self._claimed_vms: List[Tuple[str, str]] = []
        self._ready_vms: List[Dict[str, Any]] = []
        self._failed_stops: List[Tuple[str, str]] = []
        self._started: bool = False
        self._closing: bool = False
        self._prev_sig_handlers: Dict[int, Any] = {}
        self._uploaded_saves: Set[Tuple[str, str]] = set()

    def _install_signal_handlers(self) -> None:
        """Install SIGTERM + SIGHUP handlers on main thread so teardown runs even if tmux dies."""
        if threading.current_thread() is not threading.main_thread() or self._prev_sig_handlers:
            return
        sigs = [s for s in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)) if s is not None]

        def _handle_signal(signum: int, _frame: Any) -> None:
            try:
                sig_name = signal.Signals(signum).name
            except Exception:
                sig_name = str(signum)
            if self._closing:
                print(
                    f"[backwards-curriculum] Ignoring duplicate {sig_name} while VM teardown is in progress.",
                    flush=True,
                )
                return
            self._closing = True
            print(
                f"[backwards-curriculum] Caught {sig_name} (signum={signum}); raising SystemExit for clean VM teardown.",
                flush=True,
            )
            raise SystemExit(128 + int(signum))

        for sig in sigs:
            self._prev_sig_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)

    def _restore_signal_handlers(self) -> None:
        if not self._prev_sig_handlers:
            return
        if threading.current_thread() is threading.main_thread():
            for sig, prev in self._prev_sig_handlers.items():
                try:
                    signal.signal(sig, prev)
                except Exception:
                    pass
        self._prev_sig_handlers.clear()

    def __enter__(self) -> "BackwardsCurriculumSpotRunner":
        ckpt = Path(self.checkpoint)
        if not ckpt.is_absolute():
            ckpt = REPO_ROOT / ckpt
        if not ckpt.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        run_id = f"bcurr_{int(time.time())}_{os.getpid()}"
        self._closing = False
        self._failed_stops = []
        self._install_signal_handlers()
        try:
            if self.use_claims:
                owner = self.claim_owner or f"fc_backwards_curriculum:{os.getpid()}"
                target_vms, claimed_vms, eff_owner = fleet.select_and_claim_vms(
                    fleet=fleet.DEFAULT_FLEET,
                    vms=self.vms,
                    fleet_offset=self.fleet_offset,
                    use_claims=True,
                    claims_dir=self.claims_dir,
                    claim_owner=owner,
                    claim_ttl_sec=self.claim_ttl_sec,
                    pid=os.getpid(),
                    note="fc_backwards_curriculum",
                )
                if not target_vms:
                    raise RuntimeError(f"No unclaimed Spot CPU VMs available in {self.claims_dir}!")
                self._target_vms = target_vms
                self._claimed_vms = claimed_vms
                self.claim_owner = eff_owner

            self._started = True
            print(f"[backwards-curriculum] Booting {len(self._target_vms)} Spot CPU VMs...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(self._target_vms)) as ex:
                futs = {
                    ex.submit(
                        fleet._start_and_prepare_vm,
                        name,
                        zone,
                        binary=self.binary,
                        checkpoint=ckpt,
                        champion=None,
                        run_id=run_id,
                    ): (name, zone)
                    for name, zone in self._target_vms
                }
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        res = fut.result()
                    except Exception as exc:
                        print(f"[backwards-curriculum] WARN VM prep failed: {exc}", flush=True)
                        res = None
                    if res and res.get("usable"):
                        self._ready_vms.append(res)
            if not self._ready_vms:
                raise RuntimeError("No Spot CPU VMs came online with the target v22 binary!")
            if self._claimed_vms:
                fleet.renew_vm_claims(
                    self._claimed_vms,
                    claims_dir=self.claims_dir,
                    owner=self.claim_owner,
                    ttl_sec=self.claim_ttl_sec,
                    note="fc_backwards_curriculum",
                )
        except BaseException:
            self.close()
            raise
        return self

    def close(self) -> None:
        """Unconditionally stop ALL targeted Spot VMs and release claims ONLY for VMs that stopped cleanly."""
        self._closing = True
        failed_stop_names: Set[str] = set()
        try:
            if self._started and self._target_vms:
                print(
                    f"[backwards-curriculum] Unconditionally stopping {len(self._target_vms)} Spot CPU VMs...",
                    flush=True,
                )
                try:
                    _stopped_ok, failed_stops = fleet._stop_vms_checked(self._target_vms)
                    self._failed_stops = failed_stops
                    failed_stop_names = {n for n, _z in failed_stops}
                finally:
                    self._started = False
                    self._ready_vms = []
                if not failed_stop_names:
                    print("[backwards-curriculum] All Spot CPU VMs STOPPED ($0.00/hr).", flush=True)
                else:
                    print(
                        f"[backwards-curriculum] WARNING: {len(failed_stop_names)}/{len(self._target_vms)} "
                        f"Spot CPU VM(s) FAILED to stop ({sorted(failed_stop_names)}); "
                        "NOT reporting $0.00/hr and retaining their claims!",
                        flush=True,
                    )
        finally:
            try:
                if self._claimed_vms:
                    releasable = [(n, z) for n, z in self._claimed_vms if n not in failed_stop_names]
                    retained = [(n, z) for n, z in self._claimed_vms if n in failed_stop_names]
                    released = fleet.release_vm_claims(
                        releasable,
                        claims_dir=self.claims_dir,
                        owner=self.claim_owner,
                    )
                    self._claimed_vms = retained
                    print(
                        f"[backwards-curriculum] Released {len(released)}/{len(released) + len(retained)} "
                        f"VM claim(s) for owner={self.claim_owner}"
                        + (f" (retained failed-stop claims: {[n for n, _ in retained]})" if retained else "")
                        + ".",
                        flush=True,
                    )
            finally:
                self._restore_signal_handlers()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _build_remote_runner_script(
        self,
        *,
        shard_idx: int,
        remote_save_dir: str,
        remote_fct1_dir: str,
        job_payloads: Sequence[Dict[str, Any]],
    ) -> str:
        """Build the self-contained remote Python shard runner with guaranteed `/dev/shm` cleanup."""
        return f"""
import concurrent.futures, csv, gzip, json, os, re, shutil, struct, subprocess, time
from pathlib import Path

BIN = {self.binary!r}
DB = {self.db_path!r}
LUA = Path({self.lua_root!r})
SAVE_DIR = Path({remote_save_dir!r})
FCT1_OUT = Path({remote_fct1_dir!r})
SHM_ROOT = Path(os.environ.get("BCURR_SHM_ROOT", "/dev/shm"))
JOB_TIMEOUT_SEC = {float(self.job_timeout_sec)!r}
JOBS = {list(job_payloads)!r}
WORKERS = {self.workers_per_vm}

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

_FCT1_HDR = struct.Struct("<6I")
_FCT1_FTYPE = struct.Struct("<I")
_FCT1_WMETA = struct.Struct("<Iii2h4B")
_FCT1_DMETA = struct.Struct("<2i4BI4h2f")
_FCT1_FLAG_VARLEN_WORLD = 1
_FCT1_VALID_WORLD_BUCKETS = (64, 96, 128, 192)

def parse_fct1_space_strict(p):
    res = {{"apollo_done_turn": None, "ss_parts_picked": 0, "ss_parts_added": 0, "rejected_non_ss_gp_actions": 0}}
    if not p.is_file() or p.stat().st_size < 24:
        return res
    raw = gzip.open(p, "rb").read() if str(p).endswith(".gz") else p.read_bytes()
    if len(raw) < 24:
        return res
    _m, _v, dw, dc, fdtype, flags = _FCT1_HDR.unpack_from(raw, 0)
    if dc < 13:
        return res
    is_varlen = (int(flags) & _FCT1_FLAG_VARLEN_WORLD) != 0
    ptr_sz = 2 if is_varlen else 1
    ffmt = "e" if fdtype == 1 else "f"
    fsz = 2 if fdtype == 1 else 4
    pos, n_bytes = 24, len(raw)
    added_raw = 0
    while pos + 4 <= n_bytes:
        (ft,) = _FCT1_FTYPE.unpack_from(raw, pos)
        pos += 4
        if ft == 1:
            if pos + 20 > n_bytes:
                break
            _we, _t, _s, _mw, _mh, _wx, _na, hmp, l_world_byte = _FCT1_WMETA.unpack_from(raw, pos)
            l_w = int(l_world_byte) if (is_varlen and int(l_world_byte) in _FCT1_VALID_WORLD_BUCKETS) else 64
            rel_packed_bytes = (l_w * l_w + 3) // 4
            world_fixed_tail = l_w + l_w + (l_w * 4) + rel_packed_bytes
            if pos + 20 + world_fixed_tail > n_bytes:
                break
            mask_start = pos + 20 + l_w
            n_act = l_w - raw[mask_start : mask_start + l_w].count(0)
            world_total = 20 + world_fixed_tail + (n_act * dw * fsz) + ((64 + 10) * fsz if hmp else 0)
            if pos + world_total > n_bytes:
                break
            pos += world_total
        elif ft == 2:
            if pos + 32 > n_bytes:
                break
            turn, sid_p, sub_id, _ist, _orig, kc, _we, _q0, _r0, ch, _pd, _lp, _ve = _FCT1_DMETA.unpack_from(raw, pos)
            pos += 32 + 16 * fsz
            if pos + kc * (1 + ptr_sz + 4 + dc * fsz) > n_bytes:
                break
            c_verb = raw[pos : pos + kc]
            pos += kc * (1 + ptr_sz + 4)
            c_feat = struct.unpack_from(f"<{{kc * dc}}{{ffmt}}", raw, pos)
            pos += kc * dc * fsz
            if sid_p != 0:
                continue
            if sub_id == 1:
                for k in range(kc):
                    if c_verb[k] == 4 and float(c_feat[k * dc + 12]) > 0.75:
                        if res["apollo_done_turn"] is None:
                            res["apollo_done_turn"] = int(turn)
                        break
                if 0 <= ch < kc and c_verb[ch] == 4 and float(c_feat[ch * dc + 12]) > 0.75:
                    res["ss_parts_picked"] += 1
            elif sub_id == 14 and 0 <= ch < kc:
                base = ch * dc
                v = int(c_verb[ch])
                f0, f2, f12 = float(c_feat[base]), float(c_feat[base + 2]), float(c_feat[base + 12])
                if v == 59 and 3.9 <= f0 <= 4.15 and 2.9 <= f2 <= 3.15 and f12 > 0.75:
                    added_raw += 1
                    res["ss_parts_added"] = min(6, added_raw)
                elif v in (57, 59, 60) or f12 > 0.75:
                    res["rejected_non_ss_gp_actions"] += 1
        elif ft == 3:
            pos += 16
        else:
            break
    return res

def run_job(j):
    t0 = time.monotonic()
    tag = f"{{j['stage_code']}}_{{j['save_id']}}_p{{j['plan_id']}}_r{{j['rng_seed']}}_j{{j['job_idx']}}"
    work = SHM_ROOT / f"bcurr_{shard_idx}" / tag
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        db = work / "equal.db"
        shutil.copyfile(DB, db)
        sc, ev, aud, fct1 = work / "sum.csv", work / "ev.csv", work / "audit.json", work / "trace.fct1"
        env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
        if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
            env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
            env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
            env["MIMALLOC_PURGE_DELAY"] = "-1"
        env.update(j["env"])
        env["CIV5_FC_AUDIT_PATH"] = str(aud)
        env["CIV5_FC_FCT1_PATH"] = str(fct1)

        req_save_t = int(j["save_t"])
        sv_path = (SAVE_DIR / j["save_file"]) if j["save_file"] else None
        has_save = bool(sv_path is not None and sv_path.is_file())
        allow_t0_fallback = bool(j.get("allow_t0_fallback", False))

        # Fail-closed when a mid-game save (save_t > 0) is missing: NEVER silently run Turn 0!
        if req_save_t > 0 and not has_save and not allow_t0_fallback:
            return {{
                "stage_code": j["stage_code"], "save_id": j["save_id"], "seed": j["seed"],
                "map_name": j["map_name"], "difficulty": j["difficulty"],
                "save_t": req_save_t, "target_turn": j["target_turn"], "sim_turns": 0,
                "end_turn": 0, "plan_id": j["plan_id"], "plan_name": j["plan_name"],
                "is_baseline": j["is_baseline"], "rng_seed": j["rng_seed"],
                "rc": -2, "cp_leak": 0, "fow_violations": 0,
                "strict_audit_enabled": (env.get("CIV5_FC_STRICT_AUDIT") == "1"),
                "loaded_from_save": False, "actual_start_turn": 0,
                "official_ended": False, "won": False, "non_time_win": False,
                "victory_type": "MISSING_SAVE", "alive": False, "capital_alive": 0,
                "cities": 0, "pop": 0, "science": 0.0, "production": 0.0,
                "techs": 0, "workers": 0, "military": 0.0, "gpt": 0.0,
                "treasury": 0.0, "happiness": 0.0, "bankrupt_turns": 0, "vts_rank": 6,
                "apollo_done_turn": None, "ss_parts_picked": 0, "ss_parts_added": 0,
                "rejected_non_ss_gp_actions": 0, "fct1_path": "",
                "wall_s": round(time.monotonic() - t0, 3),
            }}

        # Exact horizon math: delta turns from save_t when loading a save!
        sim_turns = max(1, int(j["target_turn"]) - req_save_t) if has_save else int(j["target_turn"])
        fork_seed = (int(j["game_seed"]) ^ ((int(j["rng_seed"]) * 2654435761) & 0x7FFFFFFF)) & 0x7FFFFFFF
        if fork_seed <= 0:
            fork_seed = max(1, int(j["game_seed"]))
        cmd = [
            BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
            "--map", j["map_name"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE", "--players", "6",
            "--turns", str(sim_turns), "--seed", str(fork_seed if has_save else j["game_seed"]),
            "--summary", str(sc), "--events", str(ev),
        ]
        if has_save:
            cmd.extend(["--load-save", str(sv_path), "--reseed"])
        r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=JOB_TIMEOUT_SEC)

        cp_leak, fow_viol = -1, 0
        if aud.is_file():
            try:
                aj = json.loads(aud.read_text(errors="replace"))
                tot = aj.get("totals", {{}})
                cp_leak = int(tot.get("orders_cp_leak", aj.get("cp_leak", -1)))
                fow_viol = int(tot.get("fow_violations", 0))
            except Exception:
                cp_leak = -1

        won, nt_win, vtype, official_ended, cap_lost = False, False, "NONE", False, False
        end_t = req_save_t if has_save else 0
        if ev.is_file():
            with open(ev, errors="replace") as ev_fh:
                for row in csv.DictReader(ev_fh):
                    et = str(row.get("type", row.get("event", ""))).strip().lower()
                    det = str(row.get("detail", row.get("victory_type", "")))
                    a_id = int(float(row.get("a", row.get("winner", -1)) or -1))
                    b_id = int(float(row.get("b", -1) or -1))
                    if et == "victory":
                        official_ended = True
                        if a_id == 0:
                            won = True
                            m = re.search(r"victory_id=(-?\\d+)", det)
                            vid = int(m.group(1)) if m else -1
                            vmap = {{0: "TIME", 1: "SPACE", 2: "DOM", 3: "CULT", 4: "DIPLO"}}
                            vtype = vmap.get(vid, det.strip().upper() or "UNKNOWN")
                            nt_win = (vtype != "TIME")
                        end_t = max(end_t, int(float(row.get("turn", 0) or 0)))
                    elif et in ("capture", "city_capture", "city_captured"):
                        if b_id == 0 and "capital" in det.lower():
                            cap_lost = True

        s0_rows = []
        if sc.is_file():
            with open(sc, errors="replace") as sc_fh:
                for row in csv.DictReader(sc_fh):
                    if str(row.get("player", row.get("seat", ""))) == "0":
                        s0_rows.append(row)
                        end_t = max(end_t, int(float(row.get("turn", 0) or 0)))

        first_obs_turn = min((int(float(row.get("turn", 0) or 0)) for row in s0_rows), default=None)
        loaded_from_save = bool(has_save)
        if req_save_t > 0:
            if not loaded_from_save:
                actual_start_turn = int(first_obs_turn) if first_obs_turn is not None else 0
            elif first_obs_turn is not None and int(first_obs_turn) < req_save_t:
                # Engine emitted Seat-0 turns before req_save_t -> binary silently fell back to Turn 0!
                loaded_from_save = False
                actual_start_turn = int(first_obs_turn)
            else:
                actual_start_turn = req_save_t
        else:
            actual_start_turn = int(first_obs_turn) if first_obs_turn is not None else 0
        if not loaded_from_save:
            max_s0_t = max((int(float(row.get("turn", 0) or 0)) for row in s0_rows), default=0)
            end_t = max(actual_start_turn, max_s0_t)

        last = s0_rows[-1] if s0_rows else {{}}
        bankr = 0
        for row in s0_rows:
            g = float(row.get("gold", row.get("treasury", 0)) or 0)
            gpt_r = float(row.get("gold_per_turn", row.get("gpt", 0)) or 0)
            if (g <= 0.0 and gpt_r < 0.0) or (gpt_r <= -5.0 and g < 50.0):
                bankr += 1
        cities = int(float(last.get("cities", 0) or 0))
        alive = cities > 0 and str(last.get("alive", "1")) not in ("0", "false", "False")
        cap_alive = 1 if (alive and not cap_lost) else 0
        sp_info = parse_fct1_space_strict(fct1)

        saved_fct1 = ""
        if fct1.is_file() and r.returncode == 0 and cp_leak == 0 and (req_save_t == 0 or loaded_from_save):
            gz_dst = FCT1_OUT / f"{{tag}}.fct1.gz"
            with open(fct1, "rb") as fin, gzip.open(gz_dst, "wb", compresslevel=1) as fout:
                shutil.copyfileobj(fin, fout)
            saved_fct1 = str(gz_dst)

        row_out = {{
            "stage_code": j["stage_code"], "save_id": j["save_id"], "seed": j["seed"],
            "map_name": j["map_name"], "difficulty": j["difficulty"],
            "save_t": req_save_t, "target_turn": j["target_turn"], "sim_turns": sim_turns,
            "end_turn": end_t, "plan_id": j["plan_id"], "plan_name": j["plan_name"],
            "is_baseline": j["is_baseline"], "rng_seed": j["rng_seed"],
            "rc": r.returncode, "cp_leak": cp_leak, "fow_violations": fow_viol,
            "strict_audit_enabled": (env.get("CIV5_FC_STRICT_AUDIT") == "1"),
            "loaded_from_save": loaded_from_save, "actual_start_turn": int(actual_start_turn),
            "official_ended": official_ended, "won": won, "non_time_win": nt_win,
            "victory_type": vtype, "alive": alive, "capital_alive": cap_alive,
            "cities": cities, "pop": int(float(last.get("population", last.get("pop", 0)) or 0)),
            "science": float(last.get("science", 0) or 0),
            "production": float(last.get("production", last.get("prod", 0)) or 0),
            "techs": int(float(last.get("techs", 0) or 0)),
            "workers": int(float(last.get("workers", 0) or 0)),
            "military": float(last.get("military_might", last.get("might", 0)) or 0),
            "gpt": float(last.get("gold_per_turn", last.get("gpt", 0)) or 0),
            "treasury": float(last.get("gold", last.get("treasury", 0)) or 0),
            "happiness": float(last.get("happiness", 0) or 0),
            "bankrupt_turns": bankr, "vts_rank": 3,
            "apollo_done_turn": sp_info["apollo_done_turn"],
            "ss_parts_picked": sp_info["ss_parts_picked"],
            "ss_parts_added": sp_info["ss_parts_added"],
            "rejected_non_ss_gp_actions": sp_info["rejected_non_ss_gp_actions"],
            "fct1_path": saved_fct1,
            "wall_s": round(time.monotonic() - t0, 3),
        }}
        return row_out
    finally:
        shutil.rmtree(work, ignore_errors=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(JOBS)))) as ex:
    rows = list(ex.map(run_job, JOBS))
print(json.dumps(rows))
"""

    def _run_vm_shard(
        self,
        vm: Dict[str, Any],
        shard_idx: int,
        tasks: Sequence[CurriculumRolloutTask],
    ) -> List[CurriculumRolloutOutcome]:
        ip = vm["ip"]
        rr = vm["remote_root"]
        ckpt_name = Path(self.checkpoint).name
        remote_save_dir = f"{rr}/bcurr_saves"
        remote_fct1_dir = f"{rr}/bcurr_fct1_s{shard_idx}"
        subprocess.run(
            [*fleet._ssh_base(ip), f"mkdir -p {remote_save_dir} {remote_fct1_dir}"],
            check=True,
            timeout=self.ssh_prep_timeout_sec,
        )

        to_upload: List[Path] = []
        for t in tasks:
            if t.position.save_path:
                lp = Path(t.position.save_path)
                key = (vm["name"], str(lp))
                if lp.is_file() and key not in self._uploaded_saves:
                    to_upload.append(lp)
                    self._uploaded_saves.add(key)
        if to_upload:
            fleet._scp_to(to_upload, ip, f"{remote_save_dir}/", timeout=self.scp_timeout_sec)

        forwarded_engine_env = resolve_curriculum_engine_env(
            self.engine_profile,
            binary=self.binary,
        )
        job_payloads: List[Dict[str, Any]] = []
        for job_idx, t in enumerate(tasks):
            rem_env = dict(forwarded_engine_env)
            rem_env.update(t.env)
            rem_env["CIV5_FC_WEIGHTS"] = f"{rr}/weights/{ckpt_name}"
            verify_curriculum_fow_env(rem_env, require_bias_none=(t.plan.plan_bias == "none"))
            job_payloads.append(
                {
                    "job_idx": job_idx,
                    "stage_code": t.stage_code,
                    "save_id": t.position.save_id,
                    "save_file": (Path(t.position.save_path).name if t.position.save_path else ""),
                    "seed": t.position.seed,
                    "map_name": t.position.map_name,
                    "difficulty": t.position.difficulty,
                    "save_t": t.position.save_t,
                    "target_turn": t.position.target_turn,
                    "sim_turns": t.sim_turns,
                    "plan_id": t.plan.plan_id,
                    "plan_name": t.plan.name,
                    "is_baseline": t.plan.is_baseline,
                    "rng_seed": t.rng_seed,
                    "game_seed": t.game_seed,
                    "allow_t0_fallback": self.allow_t0_fallback,
                    "env": rem_env,
                }
            )

        runner_py = self._build_remote_runner_script(
            shard_idx=shard_idx,
            remote_save_dir=remote_save_dir,
            remote_fct1_dir=remote_fct1_dir,
            job_payloads=job_payloads,
        )
        ssh_stdin_cmd = [a for a in fleet._ssh_base(ip) if a != "-n"]
        r = subprocess.run(
            [*ssh_stdin_cmd, "python3 -"],
            input=runner_py,
            capture_output=True,
            text=True,
            timeout=self.shard_timeout_sec,
        )
        if r.returncode != 0:
            raise RuntimeError(f"Curriculum shard {shard_idx} ({vm['name']}) failed:\n{r.stderr[-600:]}")
        lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
        raw_rows = json.loads(lines[-1])

        outcomes: List[CurriculumRolloutOutcome] = []
        if self.local_fct1_dir is not None:
            self.local_fct1_dir.mkdir(parents=True, exist_ok=True)
        for row in raw_rows:
            rem_f = str(row.get("fct1_path") or "")
            if rem_f and self.local_fct1_dir is not None:
                local_f = self.local_fct1_dir / Path(rem_f).name
                try:
                    fleet._scp_from(ip, rem_f, local_f, timeout=self.scp_timeout_sec)
                    row["fct1_path"] = str(local_f)
                except Exception:
                    row["fct1_path"] = None
            else:
                row["fct1_path"] = None
            outcomes.append(CurriculumRolloutOutcome(**row))
        return outcomes

    def __call__(self, tasks: Sequence[CurriculumRolloutTask]) -> List[CurriculumRolloutOutcome]:
        if not tasks:
            return []
        if not self._ready_vms:
            raise RuntimeError("BackwardsCurriculumSpotRunner must be entered via `with` before dispatching tasks.")
        shards = shard_curriculum_tasks(tasks, len(self._ready_vms))
        results: List[CurriculumRolloutOutcome] = []
        with fleet._claim_heartbeat(
            self._claimed_vms,
            claims_dir=self.claims_dir,
            owner=self.claim_owner,
            ttl_sec=self.claim_ttl_sec,
            note="fc_backwards_curriculum",
        ):
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(self._ready_vms)) as ex:
                futs = [
                    ex.submit(self._run_vm_shard, self._ready_vms[i], i, shards[i])
                    for i in range(len(self._ready_vms))
                    if shards[i]
                ]
                for fut in concurrent.futures.as_completed(futs):
                    results.extend(fut.result())
                    if self._claimed_vms:
                        fleet.renew_vm_claims(
                            self._claimed_vms,
                            claims_dir=self.claims_dir,
                            owner=self.claim_owner,
                            ttl_sec=self.claim_ttl_sec,
                            note="fc_backwards_curriculum",
                        )
        return results


# ============================================================================
# End-to-End Backwards Curriculum Orchestrator (`E -> M -> O -> Stitch`)
# ============================================================================
def run_backwards_curriculum(
    *,
    stages: Sequence[str] = BACKWARDS_STAGE_ORDER,
    out_dir: Path,
    dry_run: bool = False,
    checkpoint: str = DEFAULT_CHECKPOINT,
    binary: str = DEFAULT_BINARY,
    save_bank_manifest: Optional[Path] = None,
    positions_per_stage: int = 18,
    seed_start: int = DEFAULT_CURRICULUM_SEED_START,
    rng_seeds: Sequence[int] = (101, 102),
    held_out_seeds: Iterable[int] = (),
    extra_blocked_seeds: Iterable[int] = (),
    stage_weights: Optional[Mapping[str, float]] = None,
    stage_e_critic_weight: float = 0.35,
    vms: int = 4,
    fleet_offset: int = 0,
    workers_per_vm: int = 96,
    use_claims: bool = False,
    claims_dir: Path = fleet.DEFAULT_CLAIMS_DIR,
    claim_owner: str = "",
    claim_ttl_sec: float = 3600.0,
    engine_profile: str = "auto",
    allow_t0_fallback: bool = False,
    executor: Optional[RolloutExecutor] = None,
) -> Dict[str, Any]:
    """Run the Backwards Curriculum (`E -> M -> O`), verify every stage gate, and stitch replay `.npz`.

    Guarantees unconditional Spot VM cleanup via `try: ... finally:` whenever live VMs are booted.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_profile = resolve_curriculum_engine_profile(engine_profile, binary=binary)
    resolved_engine_env = resolve_curriculum_engine_env(engine_profile, binary=binary)

    norm_stages: List[str] = []
    for s in stages:
        sc = str(s).strip().upper()
        if sc not in CURRICULUM_STAGES:
            raise ValueError(f"Unknown stage {s!r}; expected subset of {BACKWARDS_STAGE_ORDER}")
        if sc not in norm_stages:
            norm_stages.append(sc)
    if not norm_stages:
        raise ValueError("stages must be non-empty")

    stage_e_critic = StageECriticHandoff()
    stage_e_critic_fit: Dict[str, Any] = {"fitted": False, "n_samples": 0}
    stage_reports: Dict[str, Dict[str, Any]] = {}
    stage_npz_paths: Dict[str, Path] = {}

    spot_runner: Optional[BackwardsCurriculumSpotRunner] = None
    active_executor: RolloutExecutor

    try:
        if executor is not None:
            active_executor = executor
        elif dry_run:
            active_executor = make_dry_run_executor()
        else:
            spot_runner = BackwardsCurriculumSpotRunner(
                checkpoint=checkpoint,
                binary=binary,
                vms=vms,
                fleet_offset=fleet_offset,
                workers_per_vm=workers_per_vm,
                local_fct1_dir=out_dir / "fct1_traces",
                use_claims=use_claims,
                claims_dir=claims_dir,
                claim_owner=claim_owner,
                claim_ttl_sec=claim_ttl_sec,
                engine_profile=engine_profile,
                allow_t0_fallback=allow_t0_fallback,
            )
            spot_runner.__enter__()
            active_executor = spot_runner

        for sc in norm_stages:
            spec = CURRICULUM_STAGES[sc]
            stage_dir = out_dir / f"stage_{sc}_{spec.name}"
            stage_dir.mkdir(parents=True, exist_ok=True)

            positions = build_stage_positions(
                spec,
                n_positions=int(positions_per_stage),
                seed_start=int(seed_start),
                save_bank_manifest=save_bank_manifest,
                held_out_seeds=held_out_seeds,
                extra_blocked_seeds=extra_blocked_seeds,
            )
            tasks = build_stage_tasks(
                spec,
                positions,
                checkpoint=checkpoint,
                rng_seeds=rng_seeds,
                engine_profile=engine_profile,
                binary=binary,
            )
            shard_preview = shard_curriculum_tasks(tasks, max(1, int(vms)))
            outcomes = active_executor(tasks)

            # Fit Stage-E critic handoff immediately after Stage E completes
            if sc == "E":
                stage_e_critic_fit = stage_e_critic.fit_from_stage_e(outcomes)

            gate_summary, accepted_pairs = evaluate_stage_gate(
                spec,
                outcomes,
                stage_e_critic=(stage_e_critic if sc == "M" else None),
                stage_e_critic_weight=float(stage_e_critic_weight),
                min_accepted_pairs=1,
            )

            npz_info: Optional[Dict[str, Any]] = None
            if gate_summary["passed"] and accepted_pairs:
                stage_npz = stage_dir / f"stage_{sc}_{spec.name}.npz"
                npz_info = package_stage_pairs_to_npz(
                    spec,
                    accepted_pairs,
                    stage_npz,
                    held_out_seeds=held_out_seeds,
                    extra_blocked_seeds=extra_blocked_seeds,
                )
                stage_npz_paths[sc] = stage_npz

            sim_turns_vals = [p.sim_turns for p in positions]
            speedups = [compute_stage_speedup_vs_turn0(p.save_t, p.target_turn) for p in positions]
            s_rep = {
                "stage_spec": spec.to_dict(),
                "n_positions": len(positions),
                "n_tasks": len(tasks),
                "vm_shard_sizes": [len(sh) for sh in shard_preview],
                "sim_turns_min": min(sim_turns_vals) if sim_turns_vals else 0,
                "sim_turns_max": max(sim_turns_vals) if sim_turns_vals else 0,
                "mean_speedup_vs_360t": round(float(np.mean(speedups)), 2) if speedups else 1.0,
                "gate": gate_summary,
                "npz": npz_info,
                "accepted_pair_summaries": [p.to_summary_dict() for p in accepted_pairs],
            }
            if sc == "E":
                s_rep["stage_e_critic_fit"] = stage_e_critic_fit
            stage_reports[sc] = s_rep
            (stage_dir / "stage_report.json").write_text(json.dumps(s_rep, indent=2), encoding="utf-8")
    finally:
        # Unconditional VM cleanup even on exceptions or interrupts!
        if spot_runner is not None:
            spot_runner.close()

    stitched_manifest: Optional[Dict[str, Any]] = None
    if stage_npz_paths:
        stitched_out = out_dir / "stitched_backwards_curriculum.npz"
        stitched_manifest = stitch_curriculum_batches(
            stage_npz_paths,
            stitched_out,
            stage_weights=stage_weights,
            held_out_seeds=held_out_seeds,
            extra_blocked_seeds=extra_blocked_seeds,
            require_cp_leak_zero=True,
            require_solvency_gate=True,
        )

    train_cmd = build_downstream_train_cmd(
        init_cvfc=checkpoint,
        stitched_npz=(stitched_manifest["stitched_npz"] if stitched_manifest else str(out_dir / "stitched_backwards_curriculum.npz")),
        out_cvfc=str(out_dir / "curriculum_e_m_o_trained.cvfc"),
        metrics_json=str(out_dir / "train_metrics.json"),
        metrics_jsonl=str(out_dir / "train_metrics.jsonl"),
    )

    summary = {
        "mode": "dry-run" if dry_run else "live",
        "stages_requested": norm_stages,
        "checkpoint": checkpoint,
        "binary": binary,
        "engine_profile": resolved_profile,
        "engine_env": resolved_engine_env,
        "allow_t0_fallback": bool(allow_t0_fallback),
        "all_gates_passed": all(stage_reports[c]["gate"]["passed"] for c in norm_stages),
        "stage_e_critic_handoff": stage_e_critic_fit,
        "stages": stage_reports,
        "stitched_replay": stitched_manifest,
        "downstream_train_cmd": train_cmd,
    }
    (out_dir / "curriculum_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_downstream_train_cmd(
    *,
    init_cvfc: str,
    stitched_npz: str,
    out_cvfc: str,
    metrics_json: str,
    metrics_jsonl: str,
    preserve_bank: str = DEFAULT_PRESERVE_BANK,
    cf_rank_coef: float = 0.35,
    cap_risk_aux_coef: float = 0.25,
    epochs: int = 4,
    lr: float = 2e-5,
) -> List[str]:
    """Build ready-to-run `scripts/fc_real_bnw_rl.py train` command consuming the stitched `.npz`."""
    return [
        "python3",
        "scripts/fc_real_bnw_rl.py",
        "train",
        "--init-cvfc",
        str(init_cvfc),
        "--rl-batch",
        str(stitched_npz),
        "--out-cvfc",
        str(out_cvfc),
        "--metrics-json",
        str(metrics_json),
        "--metrics-jsonl",
        str(metrics_jsonl),
        "--preserve-bank",
        str(preserve_bank),
        "--cf-rank-coef",
        f"{float(cf_rank_coef):.4f}",
        "--cap-risk-aux-coef",
        f"{float(cap_risk_aux_coef):.4f}",
        "--adaptive-kl",
        "--epochs",
        str(int(epochs)),
        "--lr",
        f"{float(lr):.6g}",
    ]


# ============================================================================
# CLI Helpers & Entrypoint
# ============================================================================
def _parse_int_csv(raw: str) -> Tuple[int, ...]:
    if not raw or not raw.strip():
        return ()
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def _parse_stage_weights(raw: str) -> Optional[Dict[str, float]]:
    if not raw or not raw.strip():
        return None
    out: Dict[str, float] = {}
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Invalid --stage-weights token {tok!r}; expected CODE=WEIGHT (e.g. E=0.4,M=0.35,O=0.25)")
        k, v = tok.split("=", 1)
        out[k.strip().upper()] = float(v.strip())
    return out


def _parse_stage_npz_args(items: Sequence[str]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for tok in items:
        if "=" not in tok:
            raise ValueError(f"Invalid --stage-npz item {tok!r}; expected CODE=PATH (e.g. E=path/to/e.npz)")
        k, v = tok.split("=", 1)
        out[k.strip().upper()] = Path(v.strip())
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Breakthrough #4: Backwards Curriculum Engine "
            "(Stage E Endgame Space -> Stage M Midgame Rationalism -> Stage O Opening Deity Survival)"
        )
    )
    p.add_argument(
        "--stages",
        type=str,
        default="E,M,O",
        help="Comma-separated backwards stages to execute (default: E,M,O)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full local zero-VM verification (plan specs, horizon math, sharding, gates, stitcher)",
    )
    p.add_argument(
        "--stitch-only",
        action="store_true",
        help="Run only `stitch_curriculum_batches` on existing --stage-npz inputs",
    )
    p.add_argument(
        "--stage-npz",
        action="append",
        default=[],
        help="Stage .npz input for --stitch-only in CODE=PATH form (repeatable, e.g. --stage-npz E=e.npz)",
    )
    p.add_argument("--out-dir", type=Path, default=Path("results/backwards_curriculum"))
    p.add_argument("--stitched-out", type=Path, default=None)
    p.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    p.add_argument("--binary", type=str, default=DEFAULT_BINARY)
    p.add_argument(
        "--engine-profile",
        type=str,
        default="auto",
        choices=VALID_ENGINE_PROFILES,
        help="Engine feature flag profile (auto detects v26_varlen/v26_space_conv from binary/env)",
    )
    p.add_argument(
        "--allow-t0-fallback",
        action="store_true",
        help="Allow running from Turn 0 if a mid-game save file is missing (still flagged & excluded from continuation gates)",
    )
    p.add_argument("--save-bank-manifest", type=Path, default=None)
    p.add_argument("--positions-per-stage", type=int, default=18)
    p.add_argument("--seed-start", type=int, default=DEFAULT_CURRICULUM_SEED_START)
    p.add_argument("--rng-seeds", type=str, default="101,102")
    p.add_argument("--held-out-seeds", type=str, default="")
    p.add_argument("--stage-weights", type=str, default="")
    p.add_argument("--stage-e-critic-weight", type=float, default=0.35)
    p.add_argument("--vms", type=int, default=4)
    p.add_argument("--fleet-offset", type=int, default=0)
    p.add_argument("--workers-per-vm", type=int, default=96)
    p.add_argument(
        "--use-claims",
        action="store_true",
        help="Acquire atomic VM leases via fc_lab_coord before booting VMs (auto-enabled when --claims-dir exists)",
    )
    p.add_argument("--no-claims", action="store_true", help="Disable atomic VM lease claiming even if --claims-dir exists")
    p.add_argument("--claims-dir", type=Path, default=fleet.DEFAULT_CLAIMS_DIR)
    p.add_argument("--claim-owner", default="", help="Owner identifier for VM lease files (implies --use-claims)")
    p.add_argument("--claim-ttl", type=float, default=3600.0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    held_out = _parse_int_csv(args.held_out_seeds)
    weights = _parse_stage_weights(args.stage_weights)

    if args.stitch_only:
        stage_map = _parse_stage_npz_args(args.stage_npz)
        out_npz = args.stitched_out or (args.out_dir / "stitched_backwards_curriculum.npz")
        manifest = stitch_curriculum_batches(
            stage_map,
            out_npz,
            stage_weights=weights,
            held_out_seeds=held_out,
            require_cp_leak_zero=True,
            require_solvency_gate=True,
        )
        print(
            f"[backwards-curriculum] Stitched {manifest['total_samples']} samples "
            f"across stages={manifest['stages_included']} -> {manifest['stitched_npz']} "
            f"(shares={manifest['stage_realized_weight_shares']}, cp_leak=0, disjoint=OK)",
            flush=True,
        )
        return 0

    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()]
    rng_seeds = _parse_int_csv(args.rng_seeds) or (101, 102)
    use_claims = (not args.no_claims) and bool(args.use_claims or args.claim_owner or args.claims_dir.is_dir())
    summary = run_backwards_curriculum(
        stages=stages,
        out_dir=args.out_dir,
        dry_run=bool(args.dry_run),
        checkpoint=args.checkpoint,
        binary=args.binary,
        save_bank_manifest=args.save_bank_manifest,
        positions_per_stage=int(args.positions_per_stage),
        seed_start=int(args.seed_start),
        rng_seeds=rng_seeds,
        held_out_seeds=held_out,
        stage_weights=weights,
        stage_e_critic_weight=float(args.stage_e_critic_weight),
        vms=int(args.vms),
        fleet_offset=int(args.fleet_offset),
        workers_per_vm=int(args.workers_per_vm),
        use_claims=use_claims,
        claims_dir=args.claims_dir,
        claim_owner=args.claim_owner,
        claim_ttl_sec=float(args.claim_ttl),
        engine_profile=str(args.engine_profile),
        allow_t0_fallback=bool(args.allow_t0_fallback),
    )
    stitched = summary.get("stitched_replay") or {}
    print(
        f"[backwards-curriculum] mode={summary['mode']} stages={summary['stages_requested']} "
        f"all_gates_passed={summary['all_gates_passed']} "
        f"stitched_samples={stitched.get('total_samples', 0)} "
        f"out={stitched.get('stitched_npz', 'none')}",
        flush=True,
    )
    return 0 if summary["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
