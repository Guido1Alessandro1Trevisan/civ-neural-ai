#!/usr/bin/env python3
"""Self-Contained Online RL CPU Actor Batch Collector (`scripts/fc_online_actor_worker.py`).

Runs on Spot CPU VMs (synced once per VM boot by `scripts/fc_online_rl.py`), strictly
zero-PyTorch (pure stdlib + NumPy + repo zero-torch parsers). Executes parallel
unmodified Civ V BNW games capped to physical cores, computes `deity_v4_monotone`
returns (`gamma_turn=0.9985`), `cap_risk_20t` labels, exact `K=64` 31-key `batch.npz`,
validates `validate_behavior_old_logp` and `cp_leak == 0`, optionally saves one
`.fct1.gz` sample for rolling frontier VGS, and emits ONE structured JSON telemetry
line on stdout.
"""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import csv
import errno
import fcntl
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# Support both in-repo execution (`<repo>/scripts/fc_online_actor_worker.py`) and
# synced standalone bundle execution (`<remote_work_root>/_worker/scripts/...`).
_THIS_DIR = Path(__file__).resolve().parent
_BASE_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_BASE_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_build_preserve_bank as bm  # noqa: E402
import fc_eval  # noqa: E402

# ============================================================================
# Canonical Constants (v24/v25/v25_2 Engine Profiles + 31-Key Schema + Seed Hygiene)
# ============================================================================

DEFAULT_GAMMA_TURN: float = 0.9985
PERSISTENT_BIN_DIR: str = "/home/guido/civ5-work/bin"
VALID_ENGINE_PROFILES: Tuple[str, ...] = (
    "v24",
    "v25",
    "v25_2",
    "v25_3",
    "v26_varlen",
    "v26_space_conv",
    "v26_space_conv_r5",
    "v26_space_conv_r6",
    "v26_space_conv_r6_v18",
    "v26_plan_macro_r6",
)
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
R6_SHAPING_SCALE: float = 0.38
R6_MAX_SHAPING_RAW: float = 2.80          # Legacy raw cap reference
R6_BASE_SHAPING_MAX_RAW: float = 2.20     # 0.30 * 2.20 = 0.66 scaled max non-Space shaping (leaves 0.34 room for Apollo+6 SS parts -> 1.00 total)
R6_APOLLO_SCALED: float = 0.04            # +0.04 scaled on confirmed Apollo Program completion
R6_SS_PART_SCALED: float = 0.05           # Un-shrunk +0.05 scaled per confirmed ss_parts_added (up to 6 parts = +0.30)
R6_SS_PARTS_CAP_SCALED: float = 0.30      # Max +0.30 scaled for 6 added SS parts
R6_MAX_SHAPING_SCALED: float = 1.00       # Hard <= 1.00 scaled cap on base (<=0.66) + Apollo/SS-parts (<=0.34) shaping
R6_SURV_PER_TURN_SCALED: float = 0.00028  # 250 * 0.00028 = 0.070 scaled max continuous survival (stops passive turtling from saturating base cap)
R6_MILESTONE_TURNS: Tuple[int, ...] = (50, 100, 150, 200)
R6_SPACE_TECH_ROCKETRY_SCALED: float = 0.03   # +0.03 scaled once on exact TECH_ROCKETRY acquisition turn
R6_SPACE_TECH_SS_PART_SCALED: float = 0.025   # +0.025 scaled once per SS-part tech (4 techs -> +0.10; +0.13 total w/ Rocketry)
R6_SPACE_TECH_CAP_SCALED: float = 0.13        # Max +0.13 scaled across all 5 Space-tech milestones (preserves T500 G_0 win dominance)
R6_SPACE_TECH_SPECS: Tuple[Tuple[str, str, float], ...] = (
    ("TECH_ROCKETRY", "rocketry_turn", R6_SPACE_TECH_ROCKETRY_SCALED),
    ("TECH_ADVANCED_BALLISTICS", "advanced_ballistics_turn", R6_SPACE_TECH_SS_PART_SCALED),
    ("TECH_SATELLITES", "satellites_turn", R6_SPACE_TECH_SS_PART_SCALED),
    ("TECH_PARTICLE_PHYSICS", "particle_physics_turn", R6_SPACE_TECH_SS_PART_SCALED),
    ("TECH_NANOTECHNOLOGY", "nanotechnology_turn", R6_SPACE_TECH_SS_PART_SCALED),
)
R6_COMBAT_KD_STEP_SCALED: float = 0.0025      # Symmetric +/-0.0025 scaled per major-civ non-civilian combat unit kill/loss (40 net units to cap; prevents 78% saturation)
R6_COMBAT_KD_CAP_SCALED: float = 0.10         # Running episode cap [-0.10, +0.10] (preserves T500 worst-case G_0 win dominance)
R6_CAP_LOSS_PEN_RAW: float = 1.20         # 0.30 * 1.20 = 0.36 scaled capital-loss event penalty
R6_CITY_LOSS_PEN_SCALED: float = 0.04     # -0.04 scaled per non-capital city drop turn
R6_CITY_LOSS_PEN_CAP_SCALED: float = 0.16 # max -0.16 scaled total city-drop event penalty
R6_NON_TIME_WIN_RAW: float = 7.60         # 0.30 * 7.60 = +2.28 scaled (>= +2.2, >= 2.28x max shaping; G_0@T330 >= 1.5x max loser G_0)
R6_TIME_WIN_RAW: float = 6.20             # 0.30 * 6.20 = +1.86 scaled (>= +1.6, strictly > worst-case T500 loser even after gamma^500 + milestone turn attribution)
R6_DEFAULT_UNIT_KEEP_PROB: float = 1.00   # Unconditional 100% unit-order retention (zero outcome-dependent sampling bias)
R6_DEFAULT_MICRO_KEEP_PROB: float = 0.25  # 0.25 peaceful; 1.00 when causally at war / threatened at decision turn t
DEFAULT_LEGACY_UNIT_KEEP_PROB: float = 0.12
DEFAULT_LEGACY_MICRO_KEEP_PROB: float = 0.10
DEFAULT_ENGINE_PROFILE: str = "v25"
FCT1_FLAG_VARLEN_WORLD: int = 1
VALID_WORLD_BUCKETS: Tuple[int, ...] = (64, 96, 128, 192)
ENGINE_PROFILES: Dict[str, Dict[str, Any]] = {
    "v24": {
        "binary_name": "civ5-headless-fc-pure-v24-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v24-avx2",
        "local_binary": str(_BASE_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v24-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
        },
    },
    "v25": {
        "binary_name": "civ5-headless-fc-pure-v25-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v25-avx2",
        "local_binary": str(_BASE_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v25-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
        },
    },
    "v25_2": {
        "binary_name": "civ5-headless-fc-pure-v25_2-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v25_2-avx2",
        "local_binary": str(_BASE_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v25_2-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
        },
    },
    "v25_3": {
        "binary_name": "civ5-headless-fc-pure-v25_3-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v25_3-avx2",
        "local_binary": str(_BASE_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v25_3-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
        },
    },
    "v26_varlen": {
        "binary_name": "civ5-headless-fc-pure-v26_varlen-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v26_varlen-avx2",
        "local_binary": str(_BASE_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v26_varlen-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
        },
    },
    "v26_space_conv": {
        "binary_name": "civ5-headless-fc-pure-v26_varlen-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v26_varlen-avx2",
        "local_binary": str(_BASE_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v26_varlen-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
        },
    },
    "v26_space_conv_r5": {
        "binary_name": "civ5-headless-fc-pure-v26_varlen-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v26_varlen-avx2",
        "local_binary": str(_BASE_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v26_varlen-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
            "CIV5_FC_REWARD_V5_SURV": "1",
        },
    },
    "v26_space_conv_r6": {
        "binary_name": "civ5-headless-fc-pure-v26_varlen-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v26_varlen-avx2",
        "local_binary": str(_BASE_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v26_varlen-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
            "CIV5_FC_REWARD_V5_SURV": "1",
            "CIV5_FC_REWARD_V6_EVENT": "1",
            "CIV5_FC_SIEGE_KEEP_ALL": "1",
        },
    },
    "v26_space_conv_r6_v18": {
        "binary_name": "v18b-fowfix-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/v18b-fowfix-avx2",
        "local_binary": str(_BASE_ROOT / "runs" / "bin" / "v18b-fowfix-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
            "CIV5_FC_V18_CULTURE_OBS": "1",
            "CIV5_FC_V18_CS_GIFT_UNCAP": "1",
            "CIV5_FC_REWARD_V5_SURV": "1",
            "CIV5_FC_REWARD_V6_EVENT": "1",
            "CIV5_FC_SIEGE_KEEP_ALL": "1",
        },
    },
    "v26_plan_macro_r6": {
        "binary_name": "civ5-headless-fc-pure-v26_varlen-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v26_varlen-avx2",
        "local_binary": str(_BASE_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v26_varlen-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0",
            "CIV5_FC_V24_PLAN_INTERVAL": "15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
            "CIV5_FC_REWARD_V5_SURV": "1",
            "CIV5_FC_REWARD_V6_EVENT": "1",
            "CIV5_FC_SIEGE_KEEP_ALL": "1",
        },
    },
}
ENGINE_PROFILE_ENVS: Dict[str, Dict[str, str]] = {
    k: dict(v["env"]) for k, v in ENGINE_PROFILES.items()
}
DEFAULT_DB: str = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA: str = "/home/guido/civ5-work/data/lua"
MIMALLOC_SO_PATH: str = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
DEFAULT_ONLINE_SEED_BASE: int = 1_600_001

# Strictly forbidden eval/dev/probe/sealed seed span [810001 .. 999999]
FORBIDDEN_SEED_MIN: int = 810_001
FORBIDDEN_SEED_MAX: int = 999_999

DIFF_HANDICAP: Dict[str, str] = {
    "prince": "HANDICAP_PRINCE",
    "king": "HANDICAP_KING",
    "emperor": "HANDICAP_EMPEROR",
    "immortal": "HANDICAP_IMMORTAL",
    "deity": "HANDICAP_DEITY",
}
DIFF_TO_ID: Dict[str, int] = {
    "prince": 0,
    "king": 1,
    "emperor": 2,
    "immortal": 3,
    "deity": 4,
}
MAP_NAME_TO_LUA: Dict[str, str] = {
    "pangaea": "Pangaea.lua",
    "continents": "Continents.lua",
    "archipelago": "Archipelago.lua",
}

EXPECTED_31_KEYS: Tuple[str, ...] = (
    "act_feat",
    "act_qr",
    "cand_feat",
    "cand_mask",
    "cand_ptr",
    "cand_rel_qr",
    "cand_verb",
    "cap_risk_20t_label",
    "cap_risk_20t_valid",
    "cf_group_id",
    "cf_score",
    "chosen_idx",
    "decision_id",
    "diff_id",
    "done",
    "episode_id",
    "map_w",
    "mem_prev",
    "official_outcome",
    "old_logp",
    "plan_probs",
    "returns",
    "seed",
    "sub_id",
    "turn",
    "turn_reward",
    "world_feat",
    "world_hex_qr",
    "world_mask",
    "world_rel_packed",
    "world_type",
)
OPTIONAL_EXTRA_KEYS: Tuple[str, ...] = ("behavior_temp", "world_len", "source_seed", "behavior_macro_eps")


# ============================================================================
# Helpers: Engine Profile, Seed Safety, Mix-Spec Job Builder, 31-Key Packing
# ============================================================================

def resolve_engine_profile(profile: Optional[str], binary: str = "") -> str:
    raw = str(profile or "").strip().lower()
    if raw in VALID_ENGINE_PROFILES:
        return raw
    if raw and raw != "auto":
        raise ValueError(f"Unsupported engine_profile {profile!r}; expected one of {VALID_ENGINE_PROFILES}")
    name = Path(str(binary or "")).name.lower()
    if "v26_varlen" in name or "varlen" in name:
        return "v26_varlen"
    if "v25_3" in name or "v25.3" in name:
        return "v25_3"
    if "v25_2" in name or "v25.2" in name:
        return "v25_2"
    if "v24" in name:
        return "v24"
    return DEFAULT_ENGINE_PROFILE


def validate_binary_not_shm(binary: str) -> str:
    raw = str(binary or "").strip()
    if not raw:
        raise ValueError("Binary path cannot be empty")
    norm = os.path.normpath(raw)
    if raw == "/dev/shm" or raw.startswith("/dev/shm/") or norm == "/dev/shm" or norm.startswith("/dev/shm/"):
        raise ValueError(f"Refusing volatile /dev/shm binary path: {raw}")
    return raw


def validate_online_seed(seed: int) -> int:
    s = int(seed)
    if s <= 0:
        raise ValueError(f"Seed must be positive, got {s}")
    if FORBIDDEN_SEED_MIN <= s <= FORBIDDEN_SEED_MAX:
        raise ValueError(
            f"Seed {s} collides with reserved eval/dev/sealed range [{FORBIDDEN_SEED_MIN}, {FORBIDDEN_SEED_MAX}]"
        )
    return s


def sha256_file_full(path: Path) -> str:
    if not path or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_discounted_turn_returns(
    turn_rewards: np.ndarray,
    gamma: float = DEFAULT_GAMMA_TURN,
    *, turn_ids: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Pure-NumPy FP64 discounted Monte Carlo turn returns (`lam=1.0`, zero PyTorch)."""
    r_np = np.asarray(turn_rewards, dtype=np.float64).reshape(-1)
    n = int(r_np.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    g = float(gamma)
    out = np.empty((n,), dtype=np.float64)
    ids = np.arange(n) if turn_ids is None else np.asarray(turn_ids, dtype=np.int64)
    if ids.shape != (n,) or np.any(np.diff(ids) <= 0):
        raise ValueError("Expected one strictly increasing turn ID per reward")
    acc = 0.0
    for i in range(n - 1, -1, -1):
        dt = int(ids[i + 1] - ids[i]) if i + 1 < n else 1
        acc = float(r_np[i]) + g ** dt * acc
        out[i] = acc
    return out


def validate_behavior_old_logp(
    data: Mapping[str, Any],
    *,
    cand_mask: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-NumPy validation that recorded behavior `old_logp` is present, finite, <= 1e-4, and non-degenerate."""
    if "old_logp" not in data:
        raise ValueError("--use-behavior-logp requires 'old_logp' array in the RL batch")
    raw = np.asarray(data["old_logp"], dtype=np.float32).reshape(-1)
    n = int(raw.shape[0])
    if n == 0:
        raise ValueError("--use-behavior-logp received an empty 'old_logp' array")
    if "sub_id" in data and int(np.asarray(data["sub_id"]).reshape(-1).shape[0]) != n:
        raise ValueError(
            f"behavior old_logp length {n} != batch length {int(np.asarray(data['sub_id']).reshape(-1).shape[0])}"
        )
    nonfinite_cnt = int(np.sum(~np.isfinite(raw)))
    if nonfinite_cnt > 0:
        raise ValueError(f"behavior old_logp contains {nonfinite_cnt}/{n} non-finite (NaN/Inf) entries")
    max_val = float(np.max(raw))
    if max_val > 1e-4:
        raise ValueError(f"behavior old_logp contains invalid positive log-prob max={max_val:.6f} (> 1e-4)")

    check_arr = raw
    if cand_mask is not None:
        cm_np = np.asarray(cand_mask, dtype=np.bool_)
        if cm_np.ndim == 2 and cm_np.shape[0] == n:
            multi = cm_np.sum(axis=-1) >= 2
            if bool(np.any(multi)):
                check_arr = raw[multi]
    nonzero_frac = float(np.mean(check_arr < -1e-6))
    if nonzero_frac <= 0.0:
        raise ValueError(
            "Degenerate behavior old_logp: all entries are ~0.0 (unrecorded behavior log-probabilities)"
        )
    return {
        "n": n,
        "min": round(float(np.min(raw)), 6),
        "max": round(max_val, 6),
        "mean": round(float(np.mean(raw)), 6),
        "std": round(float(np.std(raw)), 6),
        "nonzero_frac": round(nonzero_frac, 6),
    }


def resolve_keep_probs(
    engine_profile: str,
    unit_keep_prob: Optional[float] = None,
    micro_keep_prob: Optional[float] = None,
) -> Tuple[float, float]:
    """Resolve effective `(unit_keep_prob, micro_keep_prob)` for `engine_profile`."""
    prof = str(engine_profile or "").strip().lower()
    is_r6 = prof in ("v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6")
    default_u = R6_DEFAULT_UNIT_KEEP_PROB if is_r6 else DEFAULT_LEGACY_UNIT_KEEP_PROB
    default_m = R6_DEFAULT_MICRO_KEEP_PROB if is_r6 else DEFAULT_LEGACY_MICRO_KEEP_PROB
    eff_u = default_u if unit_keep_prob is None else float(unit_keep_prob)
    eff_m = default_m if micro_keep_prob is None else float(micro_keep_prob)
    return max(0.0, min(1.0, eff_u)), max(0.0, min(1.0, eff_m))


def _is_reward_v5_surv_enabled(
    g: Optional[Mapping[str, Any]] = None,
    *,
    engine_profile: Optional[str] = None,
) -> bool:
    if g is not None and g.get("reward_v5_surv") is not None:
        return bool(g.get("reward_v5_surv"))
    ev = str(os.environ.get("CIV5_FC_REWARD_V5_SURV", "") or "").strip().lower()
    if ev in ("1", "true", "yes", "on"):
        return True
    if ev in ("0", "false", "no", "off"):
        return False
    prof = str(engine_profile or "").strip().lower()
    return prof in ("v26_space_conv_r5", "v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6")


def _is_reward_v6_event_enabled(
    g: Optional[Mapping[str, Any]] = None,
    *,
    engine_profile: Optional[str] = None,
) -> bool:
    if g is not None and g.get("reward_v6_event") is not None:
        return bool(g.get("reward_v6_event"))
    ev = str(os.environ.get("CIV5_FC_REWARD_V6_EVENT", "") or "").strip().lower()
    if ev in ("1", "true", "yes", "on"):
        return True
    if ev in ("0", "false", "no", "off"):
        return False
    prof = str(engine_profile or "").strip().lower()
    return prof in ("v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6")


def _is_siege_keep_all_enabled(
    override: Optional[bool] = None,
    *,
    engine_profile: Optional[str] = None,
) -> bool:
    if override is not None:
        return bool(override)
    ev = str(os.environ.get("CIV5_FC_SIEGE_KEEP_ALL", "") or "").strip().lower()
    if ev in ("1", "true", "yes", "on"):
        return True
    if ev in ("0", "false", "no", "off"):
        return False
    prof = str(engine_profile or "").strip().lower()
    return prof in ("v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6")


def resolve_game_space_telemetry(
    *,
    fct1_path: Optional[Path] = None,
    events_csv: Optional[Path] = None,
    events_info: Optional[Mapping[str, Any]] = None,
    summary_info: Optional[Mapping[str, Any]] = None,
    seat: int = 0,
    ss_launched: bool = False,
) -> Dict[str, Any]:
    """Merge confirmed X-Ray `events.csv` milestones with `.fct1` funnel via `fc_eval.parse_space_telemetry`.

    Prefers confirmed `events.csv` completion (`apollo_done_turn`), delivery (`ss_parts_added`),
    and Space-tech acquisition turns over inferred `.fct1` picks so completing Apollo with 0
    Aluminum (`ss_parts_offered == 0`) still receives full Apollo credit.
    """
    has_fct1 = bool(fct1_path is not None and Path(fct1_path).is_file())
    has_ev = bool(events_csv is not None and Path(events_csv).is_file())
    return fc_eval.parse_space_telemetry(
        fct1_path=Path(fct1_path) if has_fct1 else None,
        record_fct1=has_fct1,
        summary_info=summary_info,
        events_info=events_info,
        events_csv=Path(events_csv) if (events_info is None and has_ev) else None,
        seat=int(seat),
        ss_launched=bool(ss_launched),
    )


def compute_r6_space_tech_turn_deltas(
    source: Optional[Mapping[str, Any]],
    *,
    cap_loss_turn: Optional[float] = None,
    official_win: bool = False,
) -> Tuple[Dict[int, float], float]:
    """Compute once-per-game R6 Space-tech milestone deltas keyed by exact `tech_acquired` turn.

    Pays `+0.03` for `TECH_ROCKETRY` and `+0.025` for each of the 4 SS-part techs
    (`TECH_ADVANCED_BALLISTICS`, `TECH_SATELLITES`, `TECH_PARTICLE_PHYSICS`, `TECH_NANOTECHNOLOGY`),
    capped at `R6_SPACE_TECH_CAP_SCALED` (`+0.13`) and causally gated on capital intact.
    """
    if not isinstance(source, Mapping):
        return {}, 0.0
    nested = source.get("space_tech_turns") if isinstance(source.get("space_tech_turns"), Mapping) else None
    deltas: Dict[int, float] = {}
    total = 0.0
    for tech_tag, field_key, rew in R6_SPACE_TECH_SPECS:
        cand_turns: List[int] = []
        for container in (nested, source):
            if not isinstance(container, Mapping):
                continue
            for key in (tech_tag, tech_tag.lower(), field_key):
                if key in container:
                    tv = fc_eval._opt_nonneg_int(container.get(key))
                    if tv is not None:
                        cand_turns.append(tv)
        if not cand_turns:
            continue
        t_acq = min(cand_turns)
        if cap_loss_turn is not None and float(cap_loss_turn) > 0.0 and float(t_acq) >= float(cap_loss_turn):
            continue
        rem = R6_SPACE_TECH_CAP_SCALED - total
        if rem <= 1e-12:
            break
        step = min(float(rew), rem)
        deltas[t_acq] = deltas.get(t_acq, 0.0) + step
        total += step
    return deltas, float(total)


def compute_r6_combat_kd_turn_deltas(
    combat_kd_by_turn: Optional[Mapping[int, int]],
    *,
    step: Optional[float] = None,
    cap: Optional[float] = None,
) -> Tuple[Dict[int, float], float]:
    """Compute exact same-turn symmetric major-civ combat K/D shaping running-capped to `[-cap, +cap]`."""
    if not isinstance(combat_kd_by_turn, Mapping) or not combat_kd_by_turn:
        return {}, 0.0
    eff_step = float(R6_COMBAT_KD_STEP_SCALED if step is None else step)
    eff_cap = max(0.0, float(R6_COMBAT_KD_CAP_SCALED if cap is None else cap))
    if eff_step <= 0.0 or eff_cap <= 0.0:
        return {}, 0.0
    running = 0.0
    deltas: Dict[int, float] = {}
    for t_key in sorted(int(k) for k in combat_kd_by_turn.keys()):
        raw_v = combat_kd_by_turn.get(t_key, combat_kd_by_turn.get(str(t_key), 0))
        net_u = int(raw_v or 0)
        if net_u == 0:
            continue
        nxt = max(-eff_cap, min(eff_cap, running + float(net_u) * eff_step))
        d = nxt - running
        if abs(d) > 1e-12:
            deltas[t_key] = float(d)
            running = nxt
    return deltas, float(running)


def extract_space_milestone_turns_from_events_csv(
    events_csv: Path,
    *,
    seat: int = 0,
) -> Dict[str, Any]:
    """Extract exact `apollo_done_turn` and per-part `ss_part_added_turns` (<= 6) from `events.csv`."""
    apollo_turn: Optional[int] = None
    ss_turns: List[int] = []
    cur_ss = 0
    p = Path(events_csv)
    if not p.is_file():
        return {"apollo_done_turn": None, "ss_part_added_turns": []}
    with open(p, "r", encoding="utf-8", errors="replace") as fp:
        for row in csv.DictReader(fp):
            a_id = int(fc_eval._fv(row, "a", default=-1))
            if a_id != int(seat):
                continue
            etype = str(row.get("type", "")).strip().lower()
            det_lo = str(row.get("detail", "")).lower()
            t = int(fc_eval._fv(row, "turn", default=-1))
            if t < 0:
                continue
            if etype in ("apollo", "apollo_done", "project_apollo") or (
                etype in ("project", "project_complete", "wonder") and "apollo" in det_lo
            ):
                if apollo_turn is None or t < apollo_turn:
                    apollo_turn = t
            elif etype in ("ss_part", "ss_part_added", "spaceship_part", "spaceship_part_added"):
                m_parts = re.search(r"(?:ss_parts_added|ss_parts|parts|total)\s*=\s*(\d+)", det_lo)
                if m_parts:
                    pv = min(6, int(m_parts.group(1)))
                    add_n = max(0, pv - cur_ss)
                    if add_n > 0:
                        ss_turns.extend([t] * add_n)
                        cur_ss = max(cur_ss, pv)
                elif cur_ss < 6:
                    ss_turns.append(t)
                    cur_ss += 1
    ss_turns.sort()
    return {"apollo_done_turn": apollo_turn, "ss_part_added_turns": ss_turns[:6]}


def compute_r6_space_milestone_turn_deltas(
    *,
    apollo_done_turn: Optional[int] = None,
    ss_part_added_turns: Optional[Sequence[int]] = None,
    cap_loss_turn: Optional[float] = None,
    official_win: bool = False,
) -> Tuple[Dict[int, float], float]:
    """Compute exact-turn R6 Apollo (`+0.04`) and SS-part delivery (`+0.05` each, cap `+0.30`) deltas.

    Strictly causal: an event at turn `t` only applies the `0.25x` post-capital-loss gate if
    `cap_loss_turn <= t`. Preserves exact conservation via `r_tot - sum_inter`.
    """
    deltas: Dict[int, float] = {}
    total = 0.0
    ap_t = fc_eval._opt_nonneg_int(apollo_done_turn) if apollo_done_turn is not None else None
    if ap_t is not None:
        scale = (
            0.25
            if (
                cap_loss_turn is not None
                and float(cap_loss_turn) > 0.0
                and float(ap_t) >= float(cap_loss_turn)
            )
            else 1.0
        )
        ap_r = float(R6_APOLLO_SCALED) * scale
        if ap_r > 1e-12:
            deltas[ap_t] = deltas.get(ap_t, 0.0) + ap_r
            total += ap_r

    if ss_part_added_turns is not None:
        ss_paid = 0.0
        valid_ss = sorted(
            tv
            for tv in (fc_eval._opt_nonneg_int(x) for x in ss_part_added_turns)
            if tv is not None
        )[:6]
        for t_ss in valid_ss:
            rem = float(R6_SS_PARTS_CAP_SCALED) - ss_paid
            if rem <= 1e-12:
                break
            raw_step = min(float(R6_SS_PART_SCALED), rem)
            ss_paid += raw_step
            scale = (
                0.25
                if (
                    cap_loss_turn is not None
                    and float(cap_loss_turn) > 0.0
                    and float(t_ss) >= float(cap_loss_turn)
                )
                else 1.0
            )
            step = raw_step * scale
            if step > 1e-12:
                deltas[t_ss] = deltas.get(t_ss, 0.0) + step
                total += step
    return deltas, float(total)


def _snap_fv(snap: Optional[Mapping[str, Any]], *keys: str, default: float = 0.0) -> float:
    if not isinstance(snap, Mapping):
        return float(default)
    for k in keys:
        if k in snap and snap[k] not in (None, ""):
            try:
                v = float(snap[k])
                if math.isfinite(v):
                    return v
            except (TypeError, ValueError):
                continue
    return float(default)


def _snap_has_any(snap: Optional[Mapping[str, Any]], *keys: str) -> bool:
    if not isinstance(snap, Mapping):
        return False
    return any(k in snap and snap[k] not in (None, "") for k in keys)


def compute_r6_milestone_at_turn(
    turn_m: int,
    snap: Optional[Mapping[str, Any]],
    *,
    nc_turn: Optional[int] = None,
    edu_turn: Optional[int] = None,
    bkr_zero_fallback: bool = False,
    unh_zero_fallback: bool = False,
) -> float:
    """Single source of truth for R6 causal T50/T100/T150/T200 macro milestone rewards (scaled units).

    Shared identically by `compute_deity_v4_monotone_episode_reward_components` and
    `compute_causal_deity_v4_turn_rewards` so milestones are attributed directly on their
    actual turn (`50`, `100`, `150`, `200`) instead of being dumped onto `end_turn`.
    """
    if snap is None:
        snap = {}
    tm = int(turn_m)
    nc_t = fc_eval._opt_nonneg_int(nc_turn) if nc_turn is not None else None
    edu_t = fc_eval._opt_nonneg_int(edu_turn) if edu_turn is not None else None

    if tm == 50:
        mil = _snap_fv(snap, "military_units", "mil_units", "units", "t50_mil")
        cit = _snap_fv(snap, "cities", "t50_cities")
        wrk = _snap_fv(snap, "workers", "t50_workers")
        sci = _snap_fv(snap, "sci", "science", "t50_sci")
        imp = _snap_fv(snap, "improved_plots", "improved_tiles", "imp_tiles", "t50_improved_tiles")
        val = 0.0
        if mil >= 3.0:
            val += 0.007
        if 4.0 <= mil <= 7.0:
            val += 0.006
        val += 0.005 * min(max(cit - 1.0, 0.0), 3.0)
        val += 0.004 * min(max(wrk, 0.0), 2.0)
        val += 0.006 * min(1.0, max(sci, 0.0) / 20.0)
        val += 0.004 * min(1.0, max(imp, 0.0) / 6.0)
        return float(val)

    if tm == 100:
        mil = _snap_fv(snap, "military_units", "mil_units", "units", "t100_mil")
        cit = _snap_fv(snap, "cities", "t100_cities")
        wrk = _snap_fv(snap, "workers", "t100_workers")
        sci = _snap_fv(snap, "sci", "science", "t100_sci")
        imp = _snap_fv(snap, "improved_plots", "improved_tiles", "imp_tiles", "t100_improved_tiles")
        tr = _snap_fv(snap, "active_trade_routes", "trade_routes", "t100_trade_routes")
        val = 0.015  # T100 survival milestone
        # Lean defensive army (no t100_mil >= 11 upkeep bloat!)
        if mil >= 4.0:
            val += 0.007
        if 4.0 <= mil <= 9.0:
            val += 0.006
        val += 0.006 * min(max(cit - 1.0, 0.0), 5.0)
        val += 0.0035 * min(max(wrk, 0.0), 4.0)
        val += 0.010 * min(1.0, max(imp, 0.0) / 16.0)
        val += 0.024 * min(1.0, max(sci, 0.0) / 100.0)
        if nc_t is not None and nc_t <= 100:
            val += 0.014
        if _snap_has_any(snap, "gold_per_turn", "gpt", "net_gpt"):
            if _snap_fv(snap, "gold_per_turn", "gpt", "net_gpt") >= 0.0:
                val += 0.005
        elif bkr_zero_fallback:
            val += 0.005
        if _snap_has_any(snap, "happiness"):
            if _snap_fv(snap, "happiness") >= 0.0:
                val += 0.005
        elif unh_zero_fallback:
            val += 0.005
        if tr > 0.0:
            val += 0.004 * min(1.0, tr / 2.0)
        return float(val)

    if tm == 150:
        sci = _snap_fv(snap, "sci", "science", "t150_sci")
        pop = _snap_fv(snap, "pop", "population", "t150_pop")
        cit = _snap_fv(snap, "cities", "t150_cities")
        imp = _snap_fv(snap, "improved_plots", "improved_tiles", "imp_tiles", "t150_improved_tiles")
        val = 0.010  # T150 survival milestone
        val += 0.032 * min(1.0, max(sci, 0.0) / 280.0)
        val += 0.014 * min(1.0, max(pop, 0.0) / 70.0)
        val += 0.0025 * min(max(cit - 1.0, 0.0), 6.0)
        val += 0.008 * min(1.0, max(imp, 0.0) / 28.0)
        if nc_t is not None and 100 < nc_t <= 150:
            val += 0.007
        if edu_t is not None and edu_t <= 150:
            val += 0.008
        return float(val)

    if tm == 200:
        sci = _snap_fv(snap, "sci", "science", "t200_sci")
        pop = _snap_fv(snap, "pop", "population", "t200_pop")
        cit = _snap_fv(snap, "cities", "t200_cities")
        prod = _snap_fv(snap, "prod", "production", "t200_prod")
        imp = _snap_fv(snap, "improved_plots", "improved_tiles", "imp_tiles", "t200_improved_tiles")
        val = 0.015  # T200 survival milestone
        # Two-tier science scaling with live positive gradient all the way from 0 -> 300 -> 850+!
        val += 0.055 * min(1.0, max(sci, 0.0) / 300.0)
        val += 0.065 * min(1.0, max(0.0, sci - 300.0) / 550.0)
        val += 0.020 * min(1.0, max(pop, 0.0) / 150.0)
        val += 0.0025 * min(max(cit - 1.0, 0.0), 8.0)
        val += 0.012 * min(1.0, max(prod, 0.0) / 240.0)
        val += 0.012 * min(1.0, max(imp, 0.0) / 40.0)
        return float(val)

    return 0.0


def compute_deity_v4_monotone_episode_reward_components(g: Mapping[str, Any]) -> Dict[str, float]:
    """Pure-Python strictly monotone survival-first + solvent-empire + victory reward & exact scaled components."""
    r6_event = _is_reward_v6_event_enabled(g)
    r5_surv = _is_reward_v5_surv_enabled(g) or r6_event
    end_t = float(g.get("end_turn", 0) or 0)
    cap_loss_t_raw = g.get("cap_loss_turn")
    cap_loss_t: Optional[float] = float(cap_loss_t_raw) if cap_loss_t_raw is not None else None
    cap_lost = bool(g.get("cap_lost", False)) or (r6_event and cap_loss_t is not None and cap_loss_t > 0.0)
    official_win = bool(g.get("official_win", g.get("won", False)))
    non_time_win = bool(g.get("non_time_win", False))
    # R5/R6 fix: measure survival using Seat-0 alive/capital clock, not global game end_turn!
    surv_t = min(end_t, cap_loss_t) if (r5_surv and cap_lost and cap_loss_t is not None and cap_loss_t > 0.0) else end_t
    surv_end = (not cap_lost) and bool(g.get("term_alive", g.get("alive_end", not cap_lost)))
    alive_50 = bool(g.get("alive_t50", surv_t >= 50 and (not cap_lost or surv_t > 50)))
    alive_100 = bool(g.get("alive_t100", surv_t >= 100 and (not cap_lost or surv_t > 100)))
    alive_200 = bool(g.get("alive_t200", surv_t >= 200 and (not cap_lost or surv_t > 200)))
    snaps = g.get("snapshots") or {}
    s150 = snaps.get("t150") or {}
    if "alive_t150" in g and g.get("alive_t150") is not None:
        alive_150 = bool(g.get("alive_t150"))
    elif s150 and "alive" in s150:
        alive_150 = bool(surv_t >= 150 and int(s150.get("turn", surv_t) or 0) >= 145 and bool(s150.get("alive", False)))
    else:
        alive_150 = bool(alive_200 or (alive_100 and surv_t >= 150 and (not cap_lost or surv_t > 150)))

    # R6 fix: gate survival milestones strictly on capital intact (no zombie survival milestones!)
    if r6_event:
        def _cap_intact_at(turn_m: float) -> bool:
            if not cap_lost:
                return True
            if cap_loss_t is not None and cap_loss_t > 0.0:
                return cap_loss_t > turn_m
            return False

        alive_50 = alive_50 and _cap_intact_at(50.0)
        alive_100 = alive_100 and _cap_intact_at(100.0)
        alive_150 = alive_150 and _cap_intact_at(150.0)
        alive_200 = alive_200 and _cap_intact_at(200.0)

    r_surv_pos = 0.006 * min(surv_t, 250.0)
    if alive_100:
        r_surv_pos += 0.45
    if alive_200:
        r_surv_pos += 0.55
    if surv_end:
        r_surv_pos += 0.35

    r_cap_pen = 0.0
    if cap_lost:
        if r5_surv:
            # Flat -1.20 raw (-0.36 scaled) capital-loss penalty at any turn (prevents late-turn suicide macro!)
            r_cap_pen = -R6_CAP_LOSS_PEN_RAW
        elif end_t <= 120:
            r_cap_pen = -1.20
        elif end_t <= 200:
            r_cap_pen = -0.70
        else:
            r_cap_pen = -0.35

    s50 = snaps.get("t50") or {}
    s100 = snaps.get("t100") or {}
    t50_mil = float(s50.get("military_units", s50.get("mil_units", g.get("t50_mil", 0))) or 0)
    t50_cit = float(s50.get("cities", g.get("t50_cities", 0)) or 0)
    t100_mil = float(s100.get("military_units", s100.get("mil_units", g.get("t100_mil", 0))) or 0)
    t100_wrk = float(s100.get("workers", g.get("t100_workers", 0)) or 0)
    t100_cit = float(s100.get("cities", g.get("t100_cities", 0)) or 0)
    t200_sci = float(g.get("t200_sci", (snaps.get("t200") or {}).get("sci", 0)) or 0)

    r_emp = 0.0
    if surv_t >= 50 and alive_50:
        if t50_mil >= 3:
            r_emp += 0.10
        if 5 <= t50_mil <= 7:
            r_emp += 0.15
        if t50_cit >= 3:
            r_emp += 0.10
    if alive_100:
        if t100_mil >= 5:
            r_emp += 0.12
        if t100_mil >= 11:
            r_emp += 0.18
        if t100_wrk >= 3:
            r_emp += 0.12
        if t100_cit >= 4:
            r_emp += 0.15
    if alive_200:
        r_emp += min(1.20, t200_sci / 280.0)

    caps_taken = float(g.get("cities_captured", 0) or 0)
    r_emp += min(0.45, 0.15 * caps_taken)

    apollo_done = g.get("apollo_done_turn") is not None
    if r5_surv:
        # R5/R6 fix: pay SS-part shaping strictly on confirmed deliveries (ss_parts_added), not queue picks!
        ss_parts = float(g.get("ss_parts_added", 0) or 0)
    else:
        ss_parts = float(g.get("ss_parts_picked", g.get("ss_parts_added", 0)) or 0)
    r_space = (0.30 if apollo_done else 0.0) + min(0.90, 0.15 * ss_parts)
    r_emp += r_space

    bkr = float(g.get("bankrupt_turns", 0) or 0)
    unh = float(g.get("unhappy_turns", 0) or 0)
    s200 = snaps.get("t200") or {}
    w_t150 = float(s150.get("wonders", s200.get("wonders", g.get("t200_wonders", 0))) or 0)
    r_pen = (
        -min(0.35, 0.005 * bkr)
        - min(0.25, 0.003 * unh)
        - min(0.20, 0.025 * max(0.0, w_t150 - 2.0))
    )
    surv_gate = 1.0 if alive_200 else (0.5 if alive_150 else 0.0)
    r_solv = 0.0
    if surv_gate > 0.0:
        surv_frac = min(1.0, max(0.0, surv_t / 200.0)) * surv_gate
        r_solv = 0.80 * surv_frac * max(0.0, 1.0 - bkr / 60.0)
        if r5_surv and not r6_event:
            # Smooth continuous bankruptcy slope through 25..125T + continuation through 125..200T!
            r_pen -= (
                0.70 * min(1.0, max(0.0, (bkr - 25.0) / 100.0))
                + 0.45 * min(1.0, max(0.0, (bkr - 125.0) / 75.0))
            ) * surv_gate
        elif not r6_event:
            r_pen -= min(0.70, 0.005 * max(0.0, bkr - 25.0)) * surv_gate
    if r6_event:
        # Accrued debt must not disappear when the capital falls before T150/T200.
        r_pen -= (
            0.70 * min(1.0, max(0.0, (bkr - 25.0) / 100.0))
            + 0.45 * min(1.0, max(0.0, (bkr - 125.0) / 75.0))
        )

    if r5_surv and cap_lost and not official_win:
        # Gate empire/science/Space/solvency bonuses to 25% when capital is lost so survival dominates!
        r_emp *= 0.25
        r_space *= 0.25
        r_solv *= 0.25

    if r6_event:
        # R6 non-saturating win-dominant shaping:
        # - Passive turtling stays far below the 0.66 scaled base cap (~0.24 vs 0.66), preserving
        #   live positive marginal gradient for scaling Science (150 -> 800+), cities, pop,
        #   improved tiles, NC/Education, solvency/happiness, and non-Space VC progress
        #   (Domination/Culture/Diplo/VTS), while leaving 0.34 room for Apollo (+0.04) + 6 SS parts (+0.30).
        # - T50/T100/T150/T200 milestones share `compute_r6_milestone_at_turn` with causal turn rewards
        #   and are strictly gated on capital intact (zero zombie milestones after cap loss).
        # - Adds late-game idle wonder-spam deterrence when behind/under-armed inside the bounded
        #   [-0.20] raw wonder-penalty envelope, and guarantees discounted G_0(T500 win) > worst loser.
        s_term = snaps.get("terminal") or {}
        nc_turn_val = fc_eval._opt_nonneg_int(g.get("nc_turn"))
        edu_turn_val = fc_eval._opt_nonneg_int(g.get("edu_turn"))

        snap50_eff = {
            **s50,
            "military_units": t50_mil,
            "cities": t50_cit,
            "workers": _snap_fv(s50, "workers", default=_snap_fv(g, "t50_workers")),
            "sci": _snap_fv(s50, "sci", "science", default=_snap_fv(g, "t50_sci")),
            "improved_tiles": _snap_fv(s50, "improved_plots", "improved_tiles", "imp_tiles", default=_snap_fv(g, "t50_improved_tiles")),
        }
        snap100_eff = {
            **s100,
            "military_units": t100_mil,
            "workers": t100_wrk,
            "cities": t100_cit,
            "sci": _snap_fv(s100, "sci", "science", default=_snap_fv(g, "t100_sci")),
            "improved_tiles": _snap_fv(s100, "improved_plots", "improved_tiles", "imp_tiles", default=_snap_fv(g, "t100_improved_tiles")),
            "active_trade_routes": _snap_fv(
                s100, "active_trade_routes", "trade_routes", default=_snap_fv(g, "t100_trade_routes")
            ),
        }
        snap150_eff = {
            **s150,
            "sci": _snap_fv(s150, "sci", "science", default=_snap_fv(g, "t150_sci")),
            "pop": _snap_fv(s150, "pop", "population", default=_snap_fv(g, "t150_pop")),
            "cities": _snap_fv(s150, "cities", default=_snap_fv(g, "t150_cities")),
            "improved_tiles": _snap_fv(s150, "improved_plots", "improved_tiles", "imp_tiles", default=_snap_fv(g, "t150_improved_tiles")),
        }
        snap200_eff = {
            **s200,
            "sci": t200_sci,
            "pop": _snap_fv(s200, "pop", "population", default=_snap_fv(g, "t200_pop")),
            "cities": _snap_fv(s200, "cities", default=_snap_fv(g, "t200_cities")),
            "prod": _snap_fv(s200, "prod", "production", default=_snap_fv(g, "t200_prod")),
            "improved_tiles": _snap_fv(s200, "improved_plots", "improved_tiles", "imp_tiles", default=_snap_fv(g, "t200_improved_tiles")),
        }

        m50 = (
            compute_r6_milestone_at_turn(50, snap50_eff)
            if (surv_t >= 50.0 and alive_50)
            else 0.0
        )
        m100 = (
            compute_r6_milestone_at_turn(
                100,
                snap100_eff,
                nc_turn=nc_turn_val,
                bkr_zero_fallback=(bkr <= 0.0),
                unh_zero_fallback=(unh <= 0.0),
            )
            if alive_100
            else 0.0
        )
        m150 = (
            compute_r6_milestone_at_turn(150, snap150_eff, nc_turn=nc_turn_val, edu_turn=edu_turn_val)
            if alive_150
            else 0.0
        )
        m200 = (
            compute_r6_milestone_at_turn(200, snap200_eff)
            if alive_200
            else 0.0
        )

        r6_surv_cont = R6_SURV_PER_TURN_SCALED * min(max(surv_t, 0.0), 250.0) + (0.010 if surv_end else 0.0)

        r6_solv = 0.0
        if surv_gate > 0.0:
            surv_frac = min(1.0, max(0.0, surv_t / 200.0)) * surv_gate
            r6_solv = (
                0.032 * surv_frac * max(0.0, 1.0 - bkr / 60.0)
                + 0.018 * surv_frac * max(0.0, 1.0 - unh / 50.0)
            )
            if cap_lost and not official_win:
                r6_solv *= 0.25

        # Late-game post-T200 scaling (keeps live gradient through 800-900+ science, high pop, tiles)
        r6_late_scale = 0.0
        if surv_end or (alive_200 and not cap_lost):
            term_sci = max(
                t200_sci,
                _snap_fv(s_term, "sci", "science"),
                _snap_fv(g, "terminal_sci", "peak_sci"),
            )
            term_pop = max(
                _snap_fv(snap200_eff, "pop"),
                _snap_fv(s_term, "pop", "population"),
                _snap_fv(g, "terminal_pop"),
            )
            term_imp = max(
                _snap_fv(snap200_eff, "improved_tiles"),
                _snap_fv(s_term, "improved_plots", "improved_tiles", "imp_tiles"),
                _snap_fv(g, "terminal_improved_tiles"),
            )
            r6_late_scale = (
                0.035 * min(1.0, max(0.0, term_sci - 300.0) / 600.0)
                + 0.012 * min(1.0, max(0.0, term_pop - 60.0) / 140.0)
                + 0.008 * min(1.0, max(0.0, term_imp - 20.0) / 40.0)
            )

        # Non-Space victory progress (Domination captures, Zero-Wonder VTS dominance, Culture/Diplo)
        r6_dom = 0.016 * min(max(caps_taken, 0.0), 6.0)
        if cap_lost and not official_win:
            r6_dom *= 0.25
        r6_vc_other = 0.0
        if surv_end or official_win:
            zw_vts = _snap_fv(g, "zero_wonder_vts")
            tourism = _snap_fv(g, "tourism", "terminal_tourism", default=_snap_fv(s_term, "tourism"))
            cs_allies = _snap_fv(g, "cs_allies", "allied_cs", default=_snap_fv(s_term, "cs_allies", "allied_cs"))
            r6_vc_other = (
                0.030 * min(1.0, max(0.0, (zw_vts - 0.16) / 0.22))
                + 0.020 * min(1.0, max(0.0, tourism) / 200.0)
                + 0.020 * min(1.0, max(0.0, cs_allies) / 8.0)
            )
        r6_nonspace_vc = min(0.125, r6_dom + r6_vc_other)

        base_shaping_max_scaled = 0.30 * R6_BASE_SHAPING_MAX_RAW
        base_shaping_unclamped = r6_surv_cont + m50 + m100 + m150 + m200 + r6_solv + r6_late_scale + r6_nonspace_vc
        base_shaping_scaled = min(base_shaping_max_scaled, base_shaping_unclamped)

        # Apply the capital gate at the event, preserving pre-capture credit.
        # Count-only receipts retain the old conservative fallback for undated parts.
        delivered = min(6, max(0, int(ss_parts)))
        dated = sorted(int(t) for t in (g.get("ss_part_added_turns") or [])
                       if fc_eval._opt_nonneg_int(t) is not None)[:delivered]
        _, space_scaled = compute_r6_space_milestone_turn_deltas(
            apollo_done_turn=g.get("apollo_done_turn"), ss_part_added_turns=dated,
            cap_loss_turn=cap_loss_t, official_win=official_win,
        )
        fallback = 0.25 if cap_lost and not official_win else 1.0
        space_scaled += (delivered - len(dated)) * R6_SS_PART_SCALED * fallback
        _st_deltas, space_tech_scaled = compute_r6_space_tech_turn_deltas(
            g,
            cap_loss_turn=cap_loss_t if cap_lost else None,
            official_win=official_win,
        )
        _kd_deltas, combat_kd_scaled = compute_r6_combat_kd_turn_deltas(
            g.get("combat_kd_by_turn"),
        )
        shaping_scaled = min(R6_MAX_SHAPING_SCALED, base_shaping_scaled + space_scaled) + space_tech_scaled + combat_kd_scaled
        cap_loss_scaled = 0.30 * r_cap_pen
        cities_lost = int(g.get("cities_lost", 0) or 0)
        noncap_lost = max(0, cities_lost - (1 if cap_lost else 0))
        city_loss_scaled = -min(R6_CITY_LOSS_PEN_CAP_SCALED, R6_CITY_LOSS_PEN_SCALED * float(noncap_lost))

        # Late-game idle wonder-spam penalty when behind in science or under-armed (within bounded -0.20 raw cap)
        r_pen_r6 = r_pen
        if (not cap_lost) and (not official_win):
            w_t200 = _snap_fv(s200, "wonders", default=_snap_fv(g, "t200_wonders"))
            w_term = _snap_fv(s_term, "wonders", default=_snap_fv(g, "terminal_wonders"))
            w_late = max(w_t200, w_term)
            w_late_excess = max(0.0, w_late - max(2.0, w_t150))
            if w_late_excess > 0.0:
                late_sci = max(t200_sci, _snap_fv(s_term, "sci", "science"), _snap_fv(g, "terminal_sci"))
                late_mil_u = max(_snap_fv(s200, "military_units", "units"), _snap_fv(s_term, "military_units", "units"))
                late_mil_m = max(_snap_fv(s200, "military", "military_might", "might"), _snap_fv(s_term, "military", "military_might", "might"))
                behind_sci = late_sci < 250.0
                has_mil = (late_mil_u > 0.0) or (late_mil_m > 0.0)
                under_armed = has_mil and (late_mil_u < 6.0 and late_mil_m < 150.0)
                if behind_sci or under_armed:
                    early_w_pen = min(0.20, 0.025 * max(0.0, w_t150 - 2.0))
                    tot_w_pen = min(0.20, 0.025 * max(0.0, w_t150 - 2.0) + 0.030 * w_late_excess)
                    r_pen_r6 -= max(0.0, tot_w_pen - early_w_pen)

        penalties_scaled = 0.30 * r_pen_r6 + city_loss_scaled
        r_win = 0.0
        if non_time_win:
            speed_bonus = 0.15 * max(0.0, min(1.5, (320.0 - end_t) / 100.0))
            r_win = R6_NON_TIME_WIN_RAW + speed_bonus
        elif official_win:
            r_win = R6_TIME_WIN_RAW
        win_scaled = 0.30 * r_win
        total_scaled = shaping_scaled + penalties_scaled + cap_loss_scaled + win_scaled
        return {
            "total": float(total_scaled),
            "win_bonus": float(win_scaled),
            "shaping_total": float(shaping_scaled),
            "base_shaping": float(base_shaping_scaled),
            "milestone_t50": float(m50),
            "milestone_t100": float(m100),
            "milestone_t150": float(m150),
            "milestone_t200": float(m200),
            "cap_loss_event": float(cap_loss_scaled),
            "space_shaping": float(space_scaled),
            "space_tech_shaping": float(space_tech_scaled),
            "combat_kd_shaping": float(combat_kd_scaled),
            "penalties": float(penalties_scaled),
        }

    r_win = 0.0
    if non_time_win:
        r_win = 3.00 + 0.50 * max(0.0, (320.0 - end_t) / 100.0)
    elif official_win:
        r_win = 1.50

    shaping_scaled = 0.30 * (r_surv_pos + r_emp + r_solv)
    penalties_scaled = 0.30 * r_pen
    cap_loss_scaled = 0.30 * r_cap_pen
    win_scaled = 0.30 * r_win
    space_scaled = 0.30 * r_space
    total_scaled = 0.30 * (r_surv_pos + r_cap_pen + r_emp + r_solv + r_pen + r_win)
    return {
        "total": float(total_scaled),
        "win_bonus": float(win_scaled),
        "shaping_total": float(shaping_scaled),
        "cap_loss_event": float(cap_loss_scaled),
        "space_shaping": float(space_scaled),
        "space_tech_shaping": 0.0,
        "combat_kd_shaping": 0.0,
        "penalties": float(penalties_scaled),
    }


def compute_deity_v4_monotone_episode_reward(g: Mapping[str, Any]) -> float:
    """Pure-Python strictly monotone survival-first + solvent-empire + victory reward (scaled ~[-0.85, +3.25])."""
    return float(compute_deity_v4_monotone_episode_reward_components(g)["total"])


def compute_causal_deity_v4_turn_rewards(
    turns: Sequence[int],
    r_tot: float,
    *,
    seat_rows: Optional[Mapping[int, Mapping[str, Any]]] = None,
    summary_csv: Optional[Path] = None,
    events_csv: Optional[Path] = None,
    seat: int = 0,
    cap_loss_turn: Optional[int] = None,
    space_tech_turns: Optional[Mapping[str, Any]] = None,
    combat_kd_by_turn: Optional[Mapping[int, int]] = None,
    apollo_done_turn: Optional[int] = None,
    ss_part_added_turns: Optional[Sequence[int]] = None,
    nc_turn: Optional[int] = None,
    edu_turn: Optional[int] = None,
    snapshots: Optional[Mapping[str, Any]] = None,
    official_win: Optional[bool] = None,
    reward_v6_event: Optional[bool] = None,
    gamma_turn: float = DEFAULT_GAMMA_TURN,
    truncated: bool = False,
    diag_out: Optional[Dict[str, Any]] = None,
) -> Dict[int, float]:
    """Causal per-turn rewards. Only completed, labelled R6 games get outcome reconciliation.

    Under R6 (`CIV5_FC_REWARD_V6_EVENT=1` / `reward_v6_event=True`):
    - Applies the `-0.36` scaled capital-loss penalty on the exact capture turn (`cap_loss_turn`,
      or nearest recorded turn `<= cap_loss_turn` / first recorded turn `>= cap_loss_turn`), NOT
      dumped onto `end_turn` 150-180 turns later.
    - Applies `-0.04` scaled on turns where own city count drops (`cities[t] < cities[t-1]`, capped at `-0.16`).
    - Attributes T50/T100/T150/T200 macro milestone rewards directly onto their actual milestone turns
      (`50`, `100`, `150`, `200`, strictly gated on alive & capital intact) instead of dumping them onto `end_turn`.
    - Pays once-per-game Space-tech milestones (`+0.03` Rocketry, `+0.025` per SS-part tech, capped at `+0.13`)
      on each exact `tech_acquired` turn.
    - Pays Apollo Program (`+0.04` scaled) and SS-part delivery (`+0.05` scaled each, up to 6 parts = `+0.30`)
      milestones on their exact `events.csv` turns instead of dumping them onto `end_turn`.
    - Pays symmetric major-civ non-civilian combat K/D shaping (running-capped to `[-0.10, +0.10]`)
      on exact `unit_killed` turns.
    - Terminal remainder `r_tot - sum_inter` automatically subtracts all already-paid event & milestone impulses
      so the final sum is the base total plus any explicit terminal outcome adjustment.
    """
    r6_event = bool(reward_v6_event) if reward_v6_event is not None else _is_reward_v6_event_enabled()
    r5_surv = _is_reward_v5_surv_enabled() or r6_event
    uniq_t = sorted({int(t) for t in turns})
    if not uniq_t:
        if diag_out is not None:
            diag_out.update({"cap_loss_pen_turn": None, "cap_loss_on_capture_turn": None})
        return {}
    if len(uniq_t) == 1 and not truncated and not (r6_event and official_win is not None):
        if diag_out is not None:
            cap_t_i = int(cap_loss_turn) if cap_loss_turn is not None else None
            diag_out.update(
                {
                    "cap_loss_pen_turn": uniq_t[0] if cap_t_i is not None else None,
                    "cap_loss_on_capture_turn": (uniq_t[0] == cap_t_i if cap_t_i is not None else None),
                }
            )
        return {uniq_t[0]: float(r_tot)}

    rows_by_t: Dict[int, Mapping[str, Any]] = {}
    if seat_rows is not None:
        rows_by_t = {int(k): v for k, v in seat_rows.items()}
    elif summary_csv is not None and Path(summary_csv).is_file():
        with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                pid = int(fc_eval._fv(row, "player", "seat", default=-1))
                t_val = int(fc_eval._fv(row, "turn", default=-1))
                if pid == int(seat) and t_val >= 0:
                    rows_by_t[t_val] = row

    def _causal_empire_pot(row: Mapping[str, Any]) -> float:
        cities = fc_eval._fv(row, "cities")
        pop = fc_eval._fv(row, "population", "pop")
        sci = fc_eval._fv(row, "science")
        prod = fc_eval._fv(row, "production", "prod")
        techs = fc_eval._fv(row, "techs")
        workers = fc_eval._fv(row, "workers")
        mil = fc_eval._fv(row, "military_might", "might")
        imp = fc_eval._fv(row, "improved_plots", "improved_tiles", "imp_tiles")
        if r6_event:
            return float(
                0.025 * min(max(cities, 0.0), 10.0)
                + 0.0020 * min(max(pop, 0.0), 240.0)
                + 0.0015 * min(max(sci, 0.0), 900.0)
                + 0.0010 * min(max(prod, 0.0), 360.0)
                + 0.0080 * min(max(techs, 0.0), 80.0)
                + 0.0100 * min(max(workers, 0.0), 6.0)
                + 0.0008 * min(max(mil, 0.0), 400.0)
                + 0.0030 * min(max(imp, 0.0), 40.0)
            )
        return float(
            0.025 * min(max(cities, 0.0), 8.0)
            + 0.0020 * min(max(pop, 0.0), 180.0)
            + 0.0015 * min(max(sci, 0.0), 600.0)
            + 0.0010 * min(max(prod, 0.0), 300.0)
            + 0.0080 * min(max(techs, 0.0), 80.0)
            + 0.0100 * min(max(workers, 0.0), 6.0)
            + 0.0008 * min(max(mil, 0.0), 400.0)
        )

    cap_pen_turn: Optional[int] = None
    cap_t_int: Optional[int] = int(cap_loss_turn) if (cap_loss_turn is not None and int(cap_loss_turn) >= 0) else None
    if truncated and cap_t_int is not None and cap_t_int > uniq_t[-1]:
        cap_t_int = None
    if r6_event and cap_t_int is not None:
        idx_cap = bisect.bisect_right(uniq_t, cap_t_int) - 1
        cap_pen_turn = uniq_t[idx_cap] if idx_cap >= 0 else uniq_t[0]

    event_turn_deltas: Dict[int, float] = {}
    milestone_turn_rewards: Dict[int, float] = {}
    st_total_paid = 0.0
    kd_total_paid = 0.0
    sp_ms_total_paid = 0.0
    if r6_event:
        eff_st_src = space_tech_turns
        eff_kd_src = combat_kd_by_turn
        eff_apollo_turn = apollo_done_turn
        eff_ss_turns = ss_part_added_turns
        eff_nc_turn = fc_eval._opt_nonneg_int(nc_turn) if nc_turn is not None else None
        eff_edu_turn = fc_eval._opt_nonneg_int(edu_turn) if edu_turn is not None else None
        has_ev_csv = bool(events_csv is not None and Path(events_csv).is_file())
        if has_ev_csv and (eff_st_src is None or eff_kd_src is None or eff_nc_turn is None or eff_edu_turn is None):
            ev_parsed = fc_eval.parse_events_csv(Path(events_csv), seat=int(seat))  # type: ignore[arg-type]
            if eff_st_src is None:
                eff_st_src = ev_parsed.get("space")
            if eff_kd_src is None:
                eff_kd_src = ev_parsed.get("major_combat_kd_by_turn")
            if eff_apollo_turn is None:
                eff_apollo_turn = (ev_parsed.get("space") or {}).get("apollo_done_turn")
            ev_xray = ev_parsed.get("xray") or {}
            if eff_nc_turn is None:
                eff_nc_turn = fc_eval._opt_nonneg_int(ev_xray.get("nc_turn"))
            if eff_edu_turn is None:
                eff_edu_turn = fc_eval._opt_nonneg_int(ev_xray.get("edu_turn"))
        if has_ev_csv and (eff_apollo_turn is None or eff_ss_turns is None):
            ev_ms = extract_space_milestone_turns_from_events_csv(Path(events_csv), seat=int(seat))  # type: ignore[arg-type]
            if eff_apollo_turn is None:
                eff_apollo_turn = ev_ms.get("apollo_done_turn")
            if eff_ss_turns is None:
                eff_ss_turns = ev_ms.get("ss_part_added_turns")
        st_deltas, st_total_paid = compute_r6_space_tech_turn_deltas(
            eff_st_src,
            cap_loss_turn=cap_t_int,
            official_win=bool(official_win),
        )
        kd_deltas, kd_total_paid = compute_r6_combat_kd_turn_deltas(eff_kd_src)
        sp_ms_deltas, sp_ms_total_paid = compute_r6_space_milestone_turn_deltas(
            apollo_done_turn=eff_apollo_turn,
            ss_part_added_turns=eff_ss_turns,
            cap_loss_turn=cap_t_int,
            official_win=bool(official_win),
        )
        st_paid_in_window = 0.0
        kd_paid_in_window = 0.0
        sp_ms_paid_in_window = 0.0
        for src_kind, src_deltas in (("st", st_deltas), ("kd", kd_deltas), ("sp_ms", sp_ms_deltas)):
            for ev_t, delta_v in src_deltas.items():
                if truncated and (ev_t < uniq_t[0] or ev_t > uniq_t[-1]):
                    continue
                idx_ev = bisect.bisect_right(uniq_t, int(ev_t)) - 1
                target_t = uniq_t[idx_ev] if idx_ev >= 0 else uniq_t[0]
                if truncated or target_t < uniq_t[-1]:
                    event_turn_deltas[target_t] = event_turn_deltas.get(target_t, 0.0) + float(delta_v)
                if src_kind == "st":
                    st_paid_in_window += float(delta_v)
                elif src_kind == "kd":
                    kd_paid_in_window += float(delta_v)
                else:
                    sp_ms_paid_in_window += float(delta_v)
        if truncated:
            st_total_paid = st_paid_in_window
            kd_total_paid = kd_paid_in_window
            sp_ms_total_paid = sp_ms_paid_in_window

        # Causal exact-turn attribution for T50/T100/T150/T200 macro milestones (never dumped onto end_turn!)
        sorted_row_turns = sorted(rows_by_t.keys())
        for m_t in R6_MILESTONE_TURNS:
            if m_t < uniq_t[0] or m_t > uniq_t[-1]:
                continue
            idx_m = bisect.bisect_right(uniq_t, m_t) - 1
            if idx_m < 0:
                continue
            target_t = uniq_t[idx_m]
            if (m_t - target_t) > 5:
                continue
            if (not truncated) and target_t >= uniq_t[-1]:
                continue
            cap_intact_m = (cap_pen_turn is None) or (target_t < cap_pen_turn)
            if not cap_intact_m:
                continue
            snap_m: Optional[Mapping[str, Any]] = None
            alive_m = False
            if sorted_row_turns:
                r_idx = bisect.bisect_right(sorted_row_turns, m_t) - 1
                if r_idx >= 0 and (m_t - sorted_row_turns[r_idx]) <= 5:
                    row_m = rows_by_t[sorted_row_turns[r_idx]]
                    c_m = fc_eval._fv(row_m, "cities", default=1.0)
                    al_m = row_m.get("alive", None)
                    alive_m = (c_m > 0.0) and (al_m in (None, "") or fc_eval._fv(row_m, "alive", default=1.0) > 0.5)
                    snap_m = row_m
            elif isinstance(snapshots, Mapping):
                s_k = snapshots.get(f"t{m_t}")
                if isinstance(s_k, Mapping) and bool(s_k.get("alive", True)):
                    snap_m = s_k
                    alive_m = True
            if snap_m is not None and alive_m:
                m_val = compute_r6_milestone_at_turn(
                    m_t,
                    snap_m,
                    nc_turn=(eff_nc_turn if (eff_nc_turn is not None and eff_nc_turn <= m_t) else None),
                    edu_turn=(eff_edu_turn if (eff_edu_turn is not None and eff_edu_turn <= m_t) else None),
                )
                if m_val > 1e-12:
                    event_turn_deltas[target_t] = event_turn_deltas.get(target_t, 0.0) + float(m_val)
                    milestone_turn_rewards[m_t] = float(m_val)

    turn_r: Dict[int, float] = {uniq_t[0]: float(event_turn_deltas.get(uniq_t[0], 0.0))}
    if r6_event and cap_pen_turn is not None and cap_pen_turn == uniq_t[0]:
        turn_r[uniq_t[0]] -= 0.30 * R6_CAP_LOSS_PEN_RAW

    prev_pot: Optional[float] = _causal_empire_pot(rows_by_t[uniq_t[0]]) if uniq_t[0] in rows_by_t else None
    prev_cities: Optional[int] = (
        int(round(fc_eval._fv(rows_by_t[uniq_t[0]], "cities", default=-1.0)))
        if uniq_t[0] in rows_by_t
        else None
    )
    if prev_cities is not None and prev_cities < 0:
        prev_cities = None
    prev_wonders: Optional[int] = (
        int(round(fc_eval._fv(rows_by_t[uniq_t[0]], "wonders", default=-1.0)))
        if (uniq_t[0] in rows_by_t and _snap_has_any(rows_by_t[uniq_t[0]], "wonders"))
        else None
    )
    city_loss_pen_paid = 0.0
    wonder_spam_pen_paid = 0.0
    prev_t = uniq_t[0]
    g_turn = float(gamma_turn) if (math.isfinite(float(gamma_turn)) and 0.0 < float(gamma_turn) <= 1.0) else DEFAULT_GAMMA_TURN
    pot_coef = (0.15 * R6_SHAPING_SCALE) if r6_event else 0.15
    surv_per_t = R6_SURV_PER_TURN_SCALED if r6_event else (0.30 * 0.006)
    bkr_step_pen = 0.0020 if r6_event else 0.0015
    hap_step_pen = 0.0012 if r6_event else 0.0009

    for t_val in (uniq_t[1:] if truncated else uniq_t[1:-1]):
        r_t = float(event_turn_deltas.get(t_val, 0.0))
        row = rows_by_t.get(t_val)
        cap_intact_t = (cap_pen_turn is None) or (t_val < cap_pen_turn)
        if row is not None:
            pot_t = _causal_empire_pot(row)
            if prev_pot is not None:
                if r6_event:
                    # Potential-based shaping gamma*Phi(s_{t}) - Phi(s_{t-1}) with Phi(s_terminal)=0
                    phi_scale = pot_coef if cap_intact_t else (0.25 * pot_coef)
                    r_t += phi_scale * (g_turn ** (t_val - prev_t) * pot_t - prev_pot)
                else:
                    r_t += 0.15 * (pot_t - prev_pot)
            prev_pot = pot_t
            alive_t = bool(fc_eval._fv(row, "alive", default=1.0) > 0.5)
            if alive_t and prev_t < 250 and (not r6_event or cap_intact_t):
                dt_surv = max(0, min(t_val, 250) - prev_t)
                r_t += surv_per_t * float(dt_surv)
            treasury = fc_eval._fv(row, "gold", "treasury", default=1.0)
            gpt = fc_eval._fv(row, "gold_per_turn", "gpt", "net_gpt", default=0.0)
            hap = fc_eval._fv(row, "happiness", default=0.0)
            if (treasury <= 0.0 and gpt < 0.0) or (r5_surv and gpt <= -5.0 and treasury < 50.0):
                r_t -= bkr_step_pen
            if hap < 0.0:
                r_t -= hap_step_pen
                if r6_event and hap <= -10.0:
                    r_t -= 0.0008
            if r6_event:
                c_raw = fc_eval._fv(row, "cities", default=-1.0)
                if c_raw >= 0.0:
                    cities_t = int(round(c_raw))
                    if prev_cities is not None and cities_t < prev_cities:
                        # Avoid double-penalizing the capital itself on cap_pen_turn when only 1 city fell,
                        # while crediting every simultaneous non-capital city drop on the exact capture turn.
                        drop_n = prev_cities - cities_t
                        noncap_drop = drop_n - (1 if t_val == cap_pen_turn else 0)
                        if noncap_drop > 0 and city_loss_pen_paid < R6_CITY_LOSS_PEN_CAP_SCALED:
                            step_pen = min(
                                R6_CITY_LOSS_PEN_SCALED * float(noncap_drop),
                                R6_CITY_LOSS_PEN_CAP_SCALED - city_loss_pen_paid,
                            )
                            r_t -= step_pen
                            city_loss_pen_paid += step_pen
                    prev_cities = cities_t
                if _snap_has_any(row, "wonders"):
                    w_t = int(round(fc_eval._fv(row, "wonders", default=0.0)))
                    if (
                        prev_wonders is not None
                        and w_t > prev_wonders
                        and t_val > 150
                        and w_t > 2
                        and cap_intact_t
                        and wonder_spam_pen_paid < 0.06
                    ):
                        sci_t = fc_eval._fv(row, "science", "sci", default=0.0)
                        mil_u_t = fc_eval._fv(row, "military_units", "units", default=0.0)
                        mil_m_t = fc_eval._fv(row, "military_might", "might", default=0.0)
                        behind_t = sci_t < 250.0
                        under_armed_t = (mil_u_t > 0.0 or mil_m_t > 0.0) and (mil_u_t < 6.0 and mil_m_t < 150.0)
                        if behind_t or under_armed_t:
                            w_step = min(0.009 * float(w_t - prev_wonders), 0.06 - wonder_spam_pen_paid)
                            r_t -= w_step
                            wonder_spam_pen_paid += w_step
                    prev_wonders = w_t
        if r6_event and cap_pen_turn is not None and t_val == cap_pen_turn:
            r_t -= 0.30 * R6_CAP_LOSS_PEN_RAW
        turn_r[t_val] = float(r_t)
        prev_t = t_val

    if not truncated:
        sum_inter = sum(turn_r[t_val] for t_val in uniq_t[:-1])
        turn_r[uniq_t[-1]] = float(r_tot - sum_inter)
        if r6_event and official_win is not None:
            # G0 = prefix + gamma**duration * terminal. Correct only the
            # terminal payment, leaving every causal prefix byte-for-byte intact.
            discount = g_turn ** (uniq_t[-1] - uniq_t[0])
            g0 = math.fsum(g_turn ** (t - uniq_t[0]) * turn_r[t] for t in uniq_t)
            ceiling = R6_MAX_SHAPING_SCALED + R6_SPACE_TECH_CAP_SCALED + R6_COMBAT_KD_CAP_SCALED
            target = max(g0, ceiling + 0.01) if official_win else min(g0, ceiling)
            adjustment = (target - g0) / discount
            turn_r[uniq_t[-1]] += adjustment
            if diag_out is not None:
                diag_out["outcome_adjustment"] = adjustment
    if diag_out is not None:
        diag_out["space_tech_shaping"] = float(st_total_paid)
        diag_out["combat_kd_shaping"] = float(kd_total_paid)
        diag_out["space_milestone_shaping"] = float(sp_ms_total_paid)
        diag_out["milestone_turn_rewards"] = dict(milestone_turn_rewards)
        if cap_t_int is None:
            diag_out.update({"cap_loss_pen_turn": None, "cap_loss_on_capture_turn": None})
        elif r6_event:
            _pen_t = int(cap_pen_turn) if cap_pen_turn is not None else int(uniq_t[-1])
            _exact_or_prev = _pen_t == cap_t_int or (
                _pen_t == cap_t_int - 1 and cap_t_int not in uniq_t
            )
            diag_out.update(
                {
                    "cap_loss_pen_turn": _pen_t,
                    "cap_loss_on_capture_turn": bool(_exact_or_prev),
                }
            )
        else:
            diag_out.update(
                {
                    "cap_loss_pen_turn": int(uniq_t[-1]),
                    "cap_loss_on_capture_turn": bool(cap_t_int == uniq_t[-1]),
                }
            )
    return turn_r


def extract_capital_events_from_game(
    summary_csv: Path,
    events_csv: Path,
    *,
    seat: int = 0,
) -> Dict[str, Any]:
    """Pure-Python extractor for `max_observed_turn`, capital capture/recapture turns, and held map."""
    max_obs = 0
    explicit_held: Dict[int, bool] = {}
    seat_alive_turns: Dict[int, bool] = {}
    if summary_csv.is_file():
        with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                t = int(fc_eval._fv(row, "turn", default=-1))
                if t >= 0:
                    max_obs = max(max_obs, t)
                pid = int(fc_eval._fv(row, "player", "seat", default=-1))
                if pid == seat and t >= 0:
                    for hkey in ("capital_held", "holds_capital", "has_capital"):
                        if hkey in row and row[hkey] not in (None, ""):
                            explicit_held[t] = bool(fc_eval._fv(row, hkey) >= 0.5)
                            break
                    cities = int(fc_eval._fv(row, "cities", default=1))
                    al_raw = row.get("alive", None)
                    alive = (cities > 0) and (al_raw in (None, "") or int(float(al_raw)) == 1)
                    seat_alive_turns[t] = alive

    capture_turns: List[int] = []
    recapture_turns: List[int] = []
    if events_csv.is_file():
        with open(events_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                t = int(fc_eval._fv(row, "turn", default=-1))
                if t >= 0:
                    max_obs = max(max_obs, t)
                direction = fc_eval.capital_event_direction(row, seat)
                if t >= 0 and direction == -1:
                    capture_turns.append(t)
                elif t >= 0 and direction == 1:
                    recapture_turns.append(t)

    held_map: Optional[Dict[int, bool]] = explicit_held if explicit_held else None
    if held_map is None and seat_alive_turns and not capture_turns:
        if any(not al for al in seat_alive_turns.values()):
            held_map = dict(seat_alive_turns)

    return {
        "max_observed_turn": int(max_obs),
        "capital_capture_turns": sorted(set(capture_turns)),
        "capital_recapture_turns": sorted(set(recapture_turns)),
        "capital_held_by_turn": held_map,
    }


def compute_capital_captured_within_20t_labels(
    turns: Union[Sequence[int], np.ndarray],
    *,
    max_observed_turn: int,
    capital_capture_turns: Optional[Sequence[int]] = None,
    capital_held_by_turn: Optional[Union[Sequence[bool], np.ndarray, Mapping[int, bool]]] = None,
    capital_recapture_turns: Sequence[int] = (),
    initial_capital_held: bool = True,
    horizon: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy right-censored labels for `capital_captured_within_20t`."""
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    turns_arr = np.asarray(turns, dtype=np.int64).reshape(-1)
    n = int(turns_arr.shape[0])
    labels = np.full((n,), -1.0, dtype=np.float32)
    valid = np.zeros((n,), dtype=np.bool_)
    if n == 0:
        return labels, valid

    max_obs = int(max_observed_turn)
    if (not capital_capture_turns) and isinstance(capital_held_by_turn, Mapping):
        inferred: List[int] = []
        hm_sorted = sorted((int(k), bool(v)) for k, v in capital_held_by_turn.items())
        prev_h: Optional[bool] = None
        for t_k, is_h in hm_sorted:
            if prev_h is True and not is_h:
                inferred.append(t_k)
            prev_h = is_h
        cap_turns = sorted(set(inferred))
    elif capital_capture_turns:
        cap_turns = sorted({int(t) for t in capital_capture_turns})
    else:
        cap_turns = []
    recap_turns = sorted({int(t) for t in capital_recapture_turns})

    if capital_held_by_turn is None:
        events: List[Tuple[int, int]] = [(t_c, 0) for t_c in cap_turns] + [(t_r, 1) for t_r in recap_turns]
        events.sort(key=lambda x: (x[0], x[1]))
        ev_turns = [e[0] for e in events]
        ev_states: List[bool] = [bool(e[1] == 1) for e in events]
        held_arr = np.empty((n,), dtype=np.bool_)
        for i in range(n):
            t_i = int(turns_arr[i])
            pos = bisect.bisect_right(ev_turns, t_i)
            held_arr[i] = ev_states[pos - 1] if pos > 0 else bool(initial_capital_held)
    elif isinstance(capital_held_by_turn, Mapping):
        hm_int = {int(k): bool(v) for k, v in capital_held_by_turn.items()}
        hm_keys = sorted(hm_int.keys())
        held_arr = np.empty((n,), dtype=np.bool_)
        for i in range(n):
            t_i = int(turns_arr[i])
            if t_i in hm_int:
                held_arr[i] = hm_int[t_i]
            else:
                pos = bisect.bisect_right(hm_keys, t_i)
                held_arr[i] = hm_int[hm_keys[pos - 1]] if pos > 0 else bool(initial_capital_held)
    else:
        held_arr = np.asarray(capital_held_by_turn, dtype=np.bool_).reshape(-1)
        if held_arr.shape[0] != n:
            raise ValueError(f"capital_held_by_turn length {held_arr.shape[0]} != turns length {n}")

    for i in range(n):
        if not bool(held_arr[i]):
            continue
        t_i = int(turns_arr[i])
        t_end = t_i + h
        pos = bisect.bisect_right(cap_turns, t_i)
        if pos < len(cap_turns) and cap_turns[pos] <= t_end:
            labels[i] = 1.0
            valid[i] = True
        elif max_obs >= t_end:
            labels[i] = 0.0
            valid[i] = True
    return labels, valid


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


def _world_frame_has_war_or_threat(
    feat: np.ndarray,
    type_id: np.ndarray,
    mask: np.ndarray,
) -> bool:
    """Detect from parsed Seat-0 FoW world frame whether seat is at war or faces visible enemy threat.

    Reads exact canonical C++ world frame fields (`CivFullControlNet.h`):
    - Slot 0 (`TOK_EMP`): `feat[0, 15]` = `EF_AT_WAR_COUNT` (`/4.0`; `> 0.05` => at war)
    - Active `TOK_ENEMY_UNIT` (`type_id == 8`): `feat[:, 1] > 0.5` (`at_war`) or
      (`feat[:, 2] > 0.5` (`is_combat`) and `feat[:, 7] * 25.0 <= 8.0` near own territory)
    - Active `TOK_OWN_CITY` (`type_id == 3`): `0 < feat[:, 7] < 0.995` (`hp`) or `feat[:, 17] > 0.005` (`dmg_last_turn`)
    """
    if feat.ndim != 2 or feat.shape[0] == 0:
        return False
    if feat.shape[1] > 15 and float(feat[0, 15]) > 0.05:
        return True
    enemy_u = mask & (type_id == 8)
    if bool(np.any(enemy_u)):
        ef_u = feat[enemy_u]
        if ef_u.shape[1] > 7:
            at_war_u = ef_u[:, 1] > 0.5
            near_combat_u = (ef_u[:, 2] > 0.5) & ((ef_u[:, 7].astype(np.float32) * 25.0) <= 8.0)
            if bool(np.any(at_war_u | near_combat_u)):
                return True
    own_c = mask & (type_id == 3)
    if bool(np.any(own_c)):
        ef_c = feat[own_c]
        if ef_c.shape[1] > 17:
            hp = ef_c[:, 7].astype(np.float32)
            dmg = ef_c[:, 17].astype(np.float32)
            if bool(np.any(((hp > 0.0) & (hp < 0.995)) | (dmg > 0.005))):
                return True
    return False


def parse_fct1_with_returns(
    fct1_path: Path,
    G_by_turn: Dict[int, float],
    *,
    seed: int,
    unit_order_keep_prob: float = 0.25,
    micro_keep_prob: float = 0.10,
    rng: np.random.Generator,
    require_outcome: bool = False,
    siege_keep_all: Optional[bool] = None,
    retention_stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Pure-NumPy parser for Seat-0 decisions from legacy & varlen `.fct1(.gz)` with exact `old_logp` and `plan_probs`.

    Strictly causal sampling: when `siege_keep_all` (`CIV5_FC_SIEGE_KEEP_ALL=1`) is enabled, retains
    100% of unit orders (sub 11) and micro/diplomacy decisions (sub 2/9/12) on turns where the
    contemporaneous FoW world frame at decision time `t` shows active war or visible enemy threat
    (NEVER conditioned on future outcome fields like `cap_loss_turn`).
    """
    unit_orders_eligible_total = 0
    unit_orders_retained_total = 0
    unit_orders_war_eligible = 0
    unit_orders_war_retained = 0
    unit_orders_peace_eligible = 0
    unit_orders_peace_retained = 0

    def _emit_retention_stats() -> None:
        if retention_stats is None:
            return
        retention_stats.update(
            {
                "unit_orders_eligible_total": int(unit_orders_eligible_total),
                "unit_orders_retained_total": int(unit_orders_retained_total),
                "unit_orders_war_eligible": int(unit_orders_war_eligible),
                "unit_orders_war_retained": int(unit_orders_war_retained),
                "unit_orders_peace_eligible": int(unit_orders_peace_eligible),
                "unit_orders_peace_retained": int(unit_orders_peace_retained),
                "unit_order_retention_rate": (
                    round(float(unit_orders_retained_total) / float(unit_orders_eligible_total), 6)
                    if unit_orders_eligible_total > 0
                    else None
                ),
                "unit_order_war_retention_rate": (
                    round(float(unit_orders_war_retained) / float(unit_orders_war_eligible), 6)
                    if unit_orders_war_eligible > 0
                    else None
                ),
                "unit_order_peace_retention_rate": (
                    round(float(unit_orders_peace_retained) / float(unit_orders_peace_eligible), 6)
                    if unit_orders_peace_eligible > 0
                    else None
                ),
            }
        )

    if not G_by_turn:
        _emit_retention_stats()
        return []
    eff_siege_keep_all = _is_siege_keep_all_enabled(siege_keep_all)
    raw = gzip.open(fct1_path, "rb").read() if str(fct1_path).endswith(".gz") else fct1_path.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(mv)
    if n_bytes < bm._HDR.size:
        _emit_retention_stats()
        return []
    magic, ver, dw, dc, fdtype, flags = bm._HDR.unpack_from(mv, 0)
    supported_dw = getattr(bm, "SUPPORTED_D_WORLD_IN", (bm.D_WORLD_IN, 32))
    if magic != bm.FCT1_MAGIC or ver != bm.FCT1_VERSION or int(dw) not in supported_dw or dc != bm.D_CAND_IN:
        _emit_retention_stats()
        return []
    file_d_w = int(dw)
    is_varlen = (int(flags) & FCT1_FLAG_VARLEN_WORLD) != 0
    ptr_sz = 2 if is_varlen else 1
    is_fp16 = fdtype == bm.FCT1_DTYPE_FP16
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    mem_plan_bytes = (bm.D_MEM + bm.N_PLANS) * f_sz
    act_feat_bytes = bm.D_ACT_IN * f_sz

    sorted_turns = sorted(G_by_turn.keys())
    pos = bm._HDR.size
    worlds: Dict[int, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []
    seen_turn_anchors: set[int] = set()

    outcome_end = None
    while pos + 4 <= n_bytes:
        (ftype,) = bm._FTYPE.unpack_from(mv, pos)
        pos += 4
        if ftype == bm.FCT1_FRAME_WORLD:
            if pos + bm._WMETA.size > n_bytes:
                return []  # Reject the whole episode on an incomplete or unknown frame.
            w_epoch, turn, seat, map_w, map_h, wrap_x, _na, has_mp, l_world_byte = bm._WMETA.unpack_from(mv, pos)
            pos += bm._WMETA.size
            l_w = int(l_world_byte) if (is_varlen and int(l_world_byte) in VALID_WORLD_BUCKETS) else bm.L_WORLD
            hex_qr_bytes = l_w * 4
            rel_packed_bytes = (l_w * l_w + 3) // 4
            world_fixed_tail = l_w + l_w + hex_qr_bytes + rel_packed_bytes
            if pos + world_fixed_tail > n_bytes:
                return []  # Reject the whole episode on an incomplete or unknown frame.
            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=pos + l_w)
            n_active = int(np.count_nonzero(mask_u8))
            feat_bytes = n_active * file_d_w * f_sz
            extra = mem_plan_bytes if has_mp != 0 else 0
            if pos + world_fixed_tail + feat_bytes + extra > n_bytes:
                return []  # Reject the whole episode on an incomplete or unknown frame.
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
            feat = np.zeros((l_w, file_d_w), dtype=np.float16)
            if n_active > 0:
                av = np.frombuffer(mv, dtype=f_dt, count=n_active * file_d_w, offset=pos)
                feat[mask] = av.astype(np.float16, copy=False).reshape(n_active, file_d_w)
                pos += feat_bytes
            mem_prev = np.zeros((bm.D_MEM,), dtype=np.float16)
            plan_probs: Optional[np.ndarray] = None
            if has_mp != 0:
                mem_prev = np.frombuffer(mv, dtype=f_dt, count=bm.D_MEM, offset=pos).astype(np.float16).copy()
                plan_probs = np.frombuffer(
                    mv, dtype=f_dt, count=bm.N_PLANS, offset=pos + bm.D_MEM * f_sz
                ).astype(np.float32).copy()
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
                "_war_or_threat": _world_frame_has_war_or_threat(feat, type_id, mask),
            }
            if plan_probs is not None:
                w_entry["plan_probs"] = plan_probs
            worlds[int(w_epoch)] = w_entry
        elif ftype == bm.FCT1_FRAME_DECISION:
            if pos + bm._DMETA.size + act_feat_bytes > n_bytes:
                return []  # Reject the whole episode on an incomplete or unknown frame.
            (
                turn, seat, sub_id, _is_t, _orig, num_cands, w_epoch,
                act_q, act_r, chosen_idx, _res, log_prob, _ve,
            ) = bm._DMETA.unpack_from(mv, pos)
            pos += bm._DMETA.size
            k = int(num_cands)
            cands_bytes = k * (1 + ptr_sz + 4 + bm.D_CAND_IN * f_sz)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                return []  # Reject the whole episode on an incomplete or unknown frame.
            if int(seat) != 0 or k < 2 or k > bm.MAX_CANDS or chosen_idx < 0 or chosen_idx >= k:
                pos += act_feat_bytes + cands_bytes
                continue
            w = worlds.get(int(w_epoch))
            if w is None or not math.isfinite(float(log_prob)):
                pos += act_feat_bytes + cands_bytes
                continue
            sid_i = int(sub_id)
            turn_i = int(turn)
            # Bug #19 Part A (strictly causal): always retain the first decision of every turn
            # so C++'s isNewTurn mem_gru anchor is never dropped by peaceful micro subsampling.
            is_first_turn_dec = turn_i not in seen_turn_anchors
            is_war_or_threat = bool(w.get("_war_or_threat", False))
            keep_all_causal_war = bool(eff_siege_keep_all and is_war_or_threat)
            if sid_i == 11:
                unit_orders_eligible_total += 1
                if is_war_or_threat:
                    unit_orders_war_eligible += 1
                else:
                    unit_orders_peace_eligible += 1
                if (not keep_all_causal_war) and (not is_first_turn_dec) and unit_order_keep_prob < 1.0 and rng.random() > unit_order_keep_prob:
                    pos += act_feat_bytes + cands_bytes
                    continue
                unit_orders_retained_total += 1
                if is_war_or_threat:
                    unit_orders_war_retained += 1
                else:
                    unit_orders_peace_retained += 1
            elif sid_i in (2, 9, 12) and (not keep_all_causal_war) and (not is_first_turn_dec) and micro_keep_prob < 1.0 and rng.random() > micro_keep_prob:
                pos += act_feat_bytes + cands_bytes
                continue
            seen_turn_anchors.add(turn_i)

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

            g_t = G_by_turn.get(int(turn))
            if g_t is None:
                idx_s = min(len(sorted_turns) - 1, int(np.searchsorted(sorted_turns, int(turn))))
                g_t = G_by_turn[sorted_turns[idx_s]]

            records.append(
                {
                    "w": w,
                    "sub_id": int(sub_id),
                    "turn": int(turn),
                    "seed": int(seed),
                    "act_feat": act_feat,
                    "act_qr": np.array([act_q, act_r], dtype=np.int16),
                    "k": k,
                    "cand_verb": cv,
                    "cand_ptr": cp,
                    "cand_rel_qr": cr,
                    "cand_feat": cf,
                    "chosen_idx": int(chosen_idx),
                    "old_logp": float(log_prob),
                    "ret": float(g_t),
                    "is_teacher": bool(_is_t != 0),
                }
            )
        elif ftype == bm.FCT1_FRAME_OUTCOME:
            pos += bm._OUTCOME.size
            outcome_end = pos
        else:
            return []  # Reject the whole episode on an incomplete or unknown frame.
    if pos != n_bytes or (require_outcome and outcome_end != n_bytes):
        return []
    _emit_retention_stats()
    return records


def build_engine_env(
    engine_profile: str,
    *,
    db_path: str = DEFAULT_DB,
    lua_path: str = DEFAULT_LUA,
    include_mimalloc: bool = True,
) -> Dict[str, str]:
    prof = resolve_engine_profile(engine_profile)
    env: Dict[str, str] = {
        "CIV5_FC_DB": str(db_path),
        "CIV5_FC_LUA": str(lua_path),
        "CIV5_FC_FEAT_SCHEMA": "2",
        "CIV5_FC_RECORD_SEAT0_ONLY": "1",
        "CIV5_FC_STRICT_AUDIT": "1",
        "CIV5_FC_V23_INTERFACE": "1",
        "CIV5_FC_V24_PLAN_PERSIST": "1",
        "CIV5_FC_V24_PLAN_EMA": "0.15",
        "CIV5_FC_V24_RIVAL_OBS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    env.update(ENGINE_PROFILES[prof]["env"])
    if prof in ("v25", "v25_2", "v25_3", "v26_varlen", "v26_space_conv", "v26_space_conv_r5", "v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6"):
        env["CIV5_FC_V25_NAVAL_ECON"] = "1"
    if prof in ("v25_2", "v25_3", "v26_varlen", "v26_space_conv", "v26_space_conv_r5", "v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6"):
        env["CIV5_FC_V25_SAFE_EMERG_SS"] = "0"
    if prof in ("v26_varlen", "v26_space_conv", "v26_space_conv_r5", "v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6"):
        env["CIV5_FC_VARLEN_WORLD"] = "1"
    if prof in ("v26_space_conv", "v26_space_conv_r5", "v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6"):
        env["CIV5_FC_V26_SPACE_CONV"] = "1"
    if prof in ("v26_space_conv_r5", "v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6"):
        env["CIV5_FC_REWARD_V5_SURV"] = "1"
    if prof in ("v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6"):
        env["CIV5_FC_REWARD_V6_EVENT"] = "1"
        env["CIV5_FC_SIEGE_KEEP_ALL"] = "1"
    if prof == "v26_space_conv_r6_v18":
        env["CIV5_FC_V18_CULTURE_OBS"] = "1"
        env["CIV5_FC_V18_CS_GIFT_UNCAP"] = "1"
    if prof == "v26_plan_macro_r6":
        env["CIV5_FC_V24_PLAN_EMA"] = "0"
        env["CIV5_FC_V24_PLAN_INTERVAL"] = "15"
    if include_mimalloc and os.path.exists(MIMALLOC_SO_PATH):
        env["LD_PRELOAD"] = MIMALLOC_SO_PATH
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    return env


def _parse_cpu_list_canonical(text: str) -> Tuple[int, ...]:
    """Parse Linux `thread_siblings_list` strings (e.g. `'0'`, `'0,64'`, `'0-1'`) into sorted ints."""
    out: List[int] = []
    for part in str(text or "").strip().split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            if bounds[0].strip().isdigit() and bounds[1].strip().isdigit():
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
                if lo <= hi:
                    out.extend(range(lo, hi + 1))
        elif tok.isdigit():
            out.append(int(tok))
    return tuple(sorted(set(out)))


def _parse_lscpu_physical_cores_local(lscpu_output: str) -> int:
    """Extract real physical core count from `lscpu` output (returns 0 if unavailable)."""
    cores_per_socket = 0
    sockets = 0
    cpus = 0
    threads_per_core = 0
    for line in str(lscpu_output or "").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        kl = k.strip().lower()
        val_tok = v.strip().split()[0] if v.strip() else ""
        if not val_tok.isdigit():
            continue
        ival = int(val_tok)
        if kl == "core(s) per socket":
            cores_per_socket = ival
        elif kl == "socket(s)":
            sockets = ival
        elif kl == "cpu(s)":
            cpus = ival
        elif kl == "thread(s) per core":
            threads_per_core = ival
    if cores_per_socket > 0 and sockets > 0:
        return cores_per_socket * sockets
    if cpus > 0 and threads_per_core > 0:
        return max(1, cpus // threads_per_core)
    return 0


def detect_local_physical_cores(
    *,
    sys_cpu_root: Optional[Path] = None,
    lscpu_output: Optional[str] = None,
    fallback_logical: Optional[int] = None,
) -> int:
    """Detect real physical core count via Linux sysfs topology or `lscpu` (fixes non-SMT `t2d-standard-60`)."""
    if lscpu_output is not None:
        parsed = _parse_lscpu_physical_cores_local(lscpu_output)
        if parsed > 0:
            return parsed

    cpu_root = Path(sys_cpu_root) if sys_cpu_root is not None else Path("/sys/devices/system/cpu")
    if cpu_root.is_dir():
        sibling_groups: set[Tuple[int, ...]] = set()
        try:
            for sib_path in cpu_root.glob("cpu[0-9]*/topology/thread_siblings_list"):
                try:
                    raw = sib_path.read_text(encoding="utf-8").strip()
                except OSError:
                    continue
                grp = _parse_cpu_list_canonical(raw)
                if grp:
                    sibling_groups.add(grp)
        except OSError:
            sibling_groups.clear()
        if sibling_groups:
            return len(sibling_groups)

    if lscpu_output is None and sys_cpu_root is None:
        try:
            proc = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=3.0)
            if proc.returncode == 0 and proc.stdout:
                parsed = _parse_lscpu_physical_cores_local(proc.stdout)
                if parsed > 0:
                    return parsed
        except (OSError, subprocess.SubprocessError):
            pass

    logical = int(fallback_logical) if fallback_logical is not None else (os.cpu_count() or 1)
    return max(1, logical // 2) if logical >= 4 else max(1, logical)


def compute_local_physical_cap(
    requested_workers: int,
    *,
    sys_cpu_root: Optional[Path] = None,
    lscpu_output: Optional[str] = None,
) -> int:
    req = max(1, int(requested_workers))
    phys = detect_local_physical_cores(
        sys_cpu_root=sys_cpu_root,
        lscpu_output=lscpu_output,
        fallback_logical=os.cpu_count() or req,
    )
    return max(1, min(req, phys))


def _canonical_map_lua(name: str) -> str:
    s = str(name or "").strip()
    if s.lower().endswith(".lua"):
        return s
    return MAP_NAME_TO_LUA.get(s.lower(), "Archipelago.lua")


def load_scenario_bank_entries(bank_dir: Optional[Union[str, Path]]) -> List[Dict[str, Any]]:
    """Load strictly causal scenario-bank entries from `<bank_dir>/manifest.json`."""
    if not bank_dir:
        return []
    bdir = Path(bank_dir)
    man_p = bdir / "manifest.json"
    if not man_p.is_file():
        return []
    raw = json.loads(man_p.read_text(encoding="utf-8"))
    out: List[Dict[str, Any]] = []
    for item in raw.get("entries") or []:
        rel = str(item.get("save_rel") or "").strip()
        if not rel:
            continue
        sp = bdir / rel
        if not sp.is_file():
            continue
        diff = str(item.get("difficulty", "king") or "king").strip().lower()
        if diff not in DIFF_TO_ID:
            diff = "king"
        out.append(
            {
                "load_save": str(sp),
                "difficulty": diff,
                "map": _canonical_map_lua(str(item.get("map", "Pangaea.lua") or "Pangaea.lua")),
                "save_turn": int(item.get("save_turn", 60) or 60),
                "horizon_turns": max(1, int(item.get("horizon_turns", 40) or 40)),
                "bank_seed": int(item.get("seed", 0) or 0),
            }
        )
    return out


def batch_seed_start(seed_base: int, iteration: int, vm_index: int, games: int, group_k: int) -> int:
    """Allocate non-overlapping blocks for equal-size workers in a fixed batch lineage."""
    groups = max(1, math.ceil(games / max(1, group_k)))
    # Keep familiar 100-seed spacing for small shards. Reserve an entire
    # fleet per iteration, including temporarily unavailable worker slots.
    if not 0 <= vm_index < 100:
        raise ValueError("batch VM index outside the 100 reserved worker slots")
    stride = max(100, groups)
    return validate_online_seed(seed_base + (max(0, iteration - 1) * 100 + vm_index) * stride)


def build_jobs_from_mix_spec(
    mix_spec: Mapping[str, Any],
    *,
    total_games: int,
    group_k: int = 4,
    seed_start: int = DEFAULT_ONLINE_SEED_BASE,
    map_shard: Optional[int] = None,
    turns: int = 360,
    temp: float = 0.25,
    temp_schedule: Optional[Sequence[float]] = None,
    macro_eps: float = 0.0,
    scenario_entries: Optional[Sequence[Mapping[str, Any]]] = None,
    scenario_share: float = 0.0,
    scenario_cursor: int = 0,
) -> List[Dict[str, Any]]:
    """Expand a `CurriculumMix` JSON spec into deterministic CRN game jobs with disjoint seeds."""
    k = max(1, int(group_k))
    n_games = max(k, int(total_games))
    n_seeds = max(1, int(math.ceil(float(n_games) / float(k))))

    diff_w_raw = mix_spec.get("difficulty_weights") or {"prince": 0.60, "king": 0.40}
    diffs_order = ("prince", "king", "emperor", "immortal", "deity")
    diff_w = {d: max(0.0, float(diff_w_raw.get(d, 0.0) or 0.0)) for d in diffs_order}
    tot_dw = sum(diff_w.values())
    if tot_dw <= 0.0:
        diff_w = {"prince": 0.60, "king": 0.40, "emperor": 0.0, "immortal": 0.0, "deity": 0.0}
        tot_dw = 1.0
    diff_w = {d: v / tot_dw for d, v in diff_w.items()}

    anchor = mix_spec.get("peaceful_anchor") or {}
    raw_anchor_share = anchor.get("share", None)
    if raw_anchor_share is None:
        raw_anchor_share = mix_spec.get("peaceful_archipelago_share", 0.20)
    anchor_share = float(raw_anchor_share) if raw_anchor_share is not None else 0.20
    anchor_diff = str(anchor.get("difficulty", "prince") or "prince").strip().lower()
    if anchor_diff not in DIFF_HANDICAP:
        anchor_diff = "prince"
    anchor_map = _canonical_map_lua(str(anchor.get("map_script", "Archipelago") or "Archipelago"))

    map_w_raw = mix_spec.get("map_weights") or {"Pangaea": 0.33, "Continents": 0.33, "Archipelago": 0.34}
    map_pairs: List[Tuple[str, float]] = [
        (_canonical_map_lua(mk), max(0.0, float(mv or 0.0))) for mk, mv in map_w_raw.items()
    ]
    map_pairs = [(m, w) for m, w in map_pairs if w > 0.0]
    if not map_pairs:
        map_pairs = [("Pangaea.lua", 0.33), ("Continents.lua", 0.33), ("Archipelago.lua", 0.34)]
    tot_mw = sum(w for _, w in map_pairs)
    map_pairs = [(m, w / tot_mw) for m, w in map_pairs]

    # Allocate peaceful anchor seeds first (>= 20% Prince/Archipelago floor)
    n_anchor = min(n_seeds, max(1, int(math.ceil(n_seeds * anchor_share - 1e-9)))) if anchor_share > 0.0 else 0
    seed_plan: List[Tuple[str, str, bool]] = [(anchor_diff, anchor_map, True) for _ in range(n_anchor)]

    rem_seeds = n_seeds - n_anchor
    if rem_seeds > 0:
        rem_w = dict(diff_w)
        rem_w[anchor_diff] = max(0.0, rem_w.get(anchor_diff, 0.0) - anchor_share)
        s_rem = sum(rem_w.values())
        if s_rem <= 1e-9:
            rem_w = dict(diff_w)
            s_rem = sum(rem_w.values())
        raw_cnt = {d: (rem_w[d] / s_rem) * rem_seeds for d in diffs_order}
        cnts = {d: int(math.floor(raw_cnt[d])) for d in diffs_order}
        left = rem_seeds - sum(cnts.values())
        for d in sorted(diffs_order, key=lambda x: raw_cnt[x] - math.floor(raw_cnt[x]), reverse=True):
            if left <= 0:
                break
            if rem_w[d] > 0.0:
                cnts[d] += 1
                left -= 1

        # Assign balanced maps per difficulty independently (rotated by seed_start so
        # King Pangaea / Continents / Archipelago all appear in the very first 3 King seeds).
        m_names = [m for m, _ in map_pairs]
        rem_buckets: Dict[str, List[Tuple[str, str, bool]]] = {d: [] for d in diffs_order}
        for d_idx, d in enumerate(diffs_order):
            d_cnt = int(cnts.get(d, 0))
            if d_cnt <= 0:
                continue
            rot = (int(seed_start) + d_idx) % len(m_names)
            rot_pairs = map_pairs[rot:] + map_pairs[:rot]
            # Each worker takes its own contiguous slice of the same weighted
            # schedule. Independent rounding of 2 groups at .34/.33/.33
            # always awarded half of every shard to the .34 map.
            order = map_pairs if map_shard is not None else rot_pairs
            first = (map_shard or 0) * d_cnt
            assigned = {m: 0 for m, _ in order}
            d_maps = []
            for step in range(first + d_cnt):
                name, _ = max(order, key=lambda pair: pair[1] * (step + 1) - assigned[pair[0]])
                assigned[name] += 1
                if step >= first:
                    d_maps.append(name)
            for mp in d_maps:
                rem_buckets[d].append((d, mp, False))

        # Merge anchor seeds into their difficulty bucket (never as an extra separate round-robin queue
        # that doubles anchor_diff frequency in prefixes!), then interleave all difficulty buckets
        # via exact proportional deficit (Bresenham) scheduling so EVERY prefix matches target weights.
        anchor_queue = list(seed_plan)
        diff_queues: Dict[str, List[Tuple[str, str, bool]]] = {d: list(rem_buckets[d]) for d in diffs_order}
        if anchor_queue:
            non_anchor_same = diff_queues.get(anchor_diff, [])
            merged_same: List[Tuple[str, str, bool]] = []
            tot_same = len(anchor_queue) + len(non_anchor_same)
            a_emitted = 0
            na_emitted = 0
            for step in range(tot_same):
                a_def = (len(anchor_queue) * (step + 1) / float(tot_same)) - a_emitted if a_emitted < len(anchor_queue) else -1e9
                na_def = (len(non_anchor_same) * (step + 1) / float(tot_same)) - na_emitted if na_emitted < len(non_anchor_same) else -1e9
                if a_def >= na_def:
                    merged_same.append(anchor_queue[a_emitted])
                    a_emitted += 1
                else:
                    merged_same.append(non_anchor_same[na_emitted])
                    na_emitted += 1
            diff_queues[anchor_diff] = merged_same

        seed_plan = []
        prio_order = ("king", "emperor", "immortal", "deity", "prince")
        target_cnt = {d: len(diff_queues[d]) for d in prio_order if diff_queues.get(d)}
        emitted_cnt = {d: 0 for d in target_cnt}
        total_plan = sum(target_cnt.values())
        # Emit 1 seed of each active difficulty first (so every active difficulty appears in the opening
        # prefix), then use exact proportional deficit (Bresenham) scheduling for all remaining seeds.
        for d in prio_order:
            if d in target_cnt and emitted_cnt[d] < target_cnt[d]:
                seed_plan.append(diff_queues[d][emitted_cnt[d]])
                emitted_cnt[d] += 1
        for step in range(len(seed_plan), total_plan):
            best_d = max(
                (d for d in prio_order if d in target_cnt and emitted_cnt[d] < target_cnt[d]),
                key=lambda d: (
                    (target_cnt[d] * (step + 1) / float(total_plan)) - emitted_cnt[d],
                    target_cnt[d],
                    -prio_order.index(d),
                ),
            )
            seed_plan.append(diff_queues[best_d][emitted_cnt[best_d]])
            emitted_cnt[best_d] += 1

    eff_temps = [float(x) for x in (temp_schedule or []) if float(x) >= 0.0]
    if not eff_temps:
        if k > 1:
            eff_temps = [0.15, 0.22, 0.28, 0.35]
        else:
            eff_temps = [float(temp)]

    jobs: List[Dict[str, Any]] = []
    scen_list = list(scenario_entries or [])
    eff_scen_share = max(0.0, min(1.0, float(scenario_share or 0.0))) if scen_list else 0.0
    n_scen_seeds = int(round(len(seed_plan) * eff_scen_share)) if eff_scen_share > 0.0 else 0
    if eff_scen_share > 0.0 and n_scen_seeds == 0 and len(seed_plan) > 0:
        n_scen_seeds = 1
    scen_slots: set[int] = set()
    if n_scen_seeds > 0 and len(seed_plan) > 0:
        for i_sc in range(n_scen_seeds):
            slot = int(math.floor((i_sc + 0.5) * len(seed_plan) / float(n_scen_seeds)))
            slot = max(0, min(len(seed_plan) - 1, slot))
            while slot in scen_slots and slot + 1 < len(seed_plan):
                slot += 1
            scen_slots.add(slot)
    scen_idx = int(scenario_cursor)

    for idx_s, (diff, map_lua, is_anchor) in enumerate(seed_plan):
        seed = validate_online_seed(int(seed_start) + idx_s)
        is_scen = idx_s in scen_slots and bool(scen_list)
        scen_entry: Optional[Mapping[str, Any]] = None
        if is_scen:
            scen_entry = scen_list[scen_idx % len(scen_list)]
            scen_idx += 1
            diff = str(scen_entry.get("difficulty", diff) or diff).strip().lower()
            if diff not in DIFF_TO_ID:
                diff = "king"
            map_lua = _canonical_map_lua(str(scen_entry.get("map", map_lua) or map_lua))
            is_anchor = False
        did = DIFF_TO_ID[diff]
        oh = DIFF_HANDICAP[diff]
        job_turns = int(scen_entry["horizon_turns"]) if is_scen and scen_entry is not None else int(turns)
        load_save_p = str(scen_entry["load_save"]) if is_scen and scen_entry is not None else ""
        for rep in range(k):
            eff_t = eff_temps[rep % len(eff_temps)]
            fc_seed = (
                (seed * 2654435761)
                ^ ((rep + 7) * 0x9E3779B97F4A7C15)
                ^ ((did + 1) * 131)
            ) & 0xFFFFFFFFFFFFFFFF
            ep_id = (did * 100_000_000 + seed) * 100 + rep
            job_rec: Dict[str, Any] = {
                "seed": seed,
                "rep": rep,
                "difficulty": diff,
                "diff_id": did,
                "opp_handicap": oh,
                "map": map_lua,
                "peaceful_anchor": bool(is_anchor),
                "turns": job_turns,
                "temp": float(eff_t),
                "macro_eps": max(0.0, min(0.25, float(macro_eps or 0.0))),
                "fc_seed": int(fc_seed),
                "episode_id": int(ep_id),
                "is_scenario": bool(is_scen),
            }
            if load_save_p:
                # Preserve distinct rollout/CRN ids. Group validation by the source
                # opening across all snapshots, replicas and worker mount paths.
                bank_seed = int(scen_entry.get("bank_seed") or 0)
                if bank_seed <= 0:
                    # Older banks lack map seeds. Use a separate negative namespace.
                    digest = hashlib.sha256(Path(load_save_p).name.encode()).digest()
                    bank_seed = -1 - (int.from_bytes(digest[:8], "little") >> 1)
                job_rec["source_seed"] = bank_seed
                job_rec["load_save"] = load_save_p
                job_rec["save_turn"] = int(scen_entry.get("save_turn", 0) or 0) if scen_entry is not None else 0
            jobs.append(job_rec)
    return jobs


def _savez_deflated_fast(
    out_path: Union[str, Path],
    arrays: Mapping[str, np.ndarray],
    *,
    compresslevel: int = 1,
) -> None:
    """Write a standard `.npz` archive with fast `ZIP_DEFLATED` (`compresslevel=1`, 100% `np.load` compatible)."""
    with zipfile.ZipFile(
        str(out_path),
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=int(compresslevel),
        allowZip64=True,
    ) as zf:
        for key, val in arrays.items():
            with zf.open(f"{key}.npy", "w", force_zip64=True) as fid:
                np.lib.format.write_array(fid, np.asanyarray(val), allow_pickle=False)


def pack_31key_batch_npz(
    samples: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    max_cands: int = 64,
) -> Dict[str, Any]:
    """Pack decision samples into exact 31-key (+ varlen `world_len`) `K=64` `.npz` schema atomically + validate behavior logp."""
    n = len(samples)
    if n <= 0:
        raise ValueError("Cannot pack empty sample list into 31-key batch.npz")
    k_width = int(max_cands)

    l_max = bm.L_WORLD
    d_w_max = bm.D_WORLD_IN
    for s in samples:
        w_s = s["w"]
        wf_s = np.asarray(w_s["world_feat"])
        l_s = int(w_s.get("world_len", int(wf_s.shape[0])))
        if l_s > l_max:
            l_max = l_s
        if wf_s.ndim >= 2 and int(wf_s.shape[1]) > d_w_max:
            d_w_max = int(wf_s.shape[1])
    rel_packed_max_bytes = (l_max * l_max + 3) // 4

    wf = np.zeros((n, l_max, d_w_max), dtype=np.float16)
    wt = np.zeros((n, l_max), dtype=np.uint8)
    wm = np.zeros((n, l_max), dtype=np.bool_)
    wqr = np.full((n, l_max, 2), -1, dtype=np.int16)
    wrel_p = np.zeros((n, rel_packed_max_bytes), dtype=np.uint8)
    world_len = np.empty((n,), dtype=np.int16)
    mp = np.zeros((n, bm.D_MEM), dtype=np.float16)
    plan_p = np.zeros((n, bm.N_PLANS), dtype=np.float32)

    af = np.zeros((n, bm.D_ACT_IN), dtype=np.float16)
    aqr = np.zeros((n, 2), dtype=np.int16)
    sid = np.zeros((n,), dtype=np.uint8)

    cf = np.zeros((n, k_width, bm.D_CAND_IN), dtype=np.float16)
    cv = np.zeros((n, k_width), dtype=np.uint8)
    cp = np.full((n, k_width), -1, dtype=np.int16)
    cr = np.zeros((n, k_width, 2), dtype=np.int16)
    cm = np.zeros((n, k_width), dtype=np.bool_)

    chosen = np.zeros((n,), dtype=np.int16)
    old_lp = np.zeros((n,), dtype=np.float32)
    beh_temp = np.ones((n,), dtype=np.float32)
    ret = np.zeros((n,), dtype=np.float32)
    turn_rew = np.zeros((n,), dtype=np.float32)
    dones_arr = np.zeros((n,), dtype=np.bool_)
    ep_ids_arr = np.zeros((n,), dtype=np.int64)
    map_w = np.zeros((n,), dtype=np.int16)
    seeds = np.zeros((n,), dtype=np.int32)
    turns = np.zeros((n,), dtype=np.int16)
    diff_ids = np.zeros((n,), dtype=np.uint8)
    cap_lbl = np.full((n,), -1.0, dtype=np.float32)
    cap_val = np.zeros((n,), dtype=np.bool_)
    cf_gid = np.zeros((n,), dtype=np.int64)
    cf_sc = np.zeros((n,), dtype=np.float32)
    off_out = np.zeros((n,), dtype=np.int8)
    dec_id = np.zeros((n,), dtype=np.int64)

    rel_pad_cache: Dict[int, np.ndarray] = {}
    for i, s in enumerate(samples):
        w = s["w"]
        l_i = int(w.get("world_len", int(np.asarray(w["world_feat"]).shape[0])))
        d_i = int(np.asarray(w["world_feat"]).shape[1])
        world_len[i] = l_i
        wf[i, :l_i, :d_i] = w["world_feat"]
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
            plan_p[i] = np.asarray(pp_i, dtype=np.float32)

        af[i] = s["act_feat"]
        aqr[i] = s["act_qr"]
        sid[i] = int(s["sub_id"])

        k = min(k_width, int(s["k"]))
        cf[i, :k] = s["cand_feat"][:k]
        cv[i, :k] = s["cand_verb"][:k]
        cp[i, :k] = np.asarray(s["cand_ptr"][:k], dtype=np.int16)
        cr[i, :k] = s["cand_rel_qr"][:k]
        cm[i, :k] = True

        chosen[i] = int(s["chosen_idx"])
        old_lp[i] = float(s["old_logp"])
        raw_bt = float(s.get("behavior_temp", 1.0))
        beh_temp[i] = raw_bt if (math.isfinite(raw_bt) and raw_bt > 1e-4) else 1.0
        ret[i] = float(s["ret"])
        turn_rew[i] = float(s.get("turn_reward", 0.0))
        dones_arr[i] = bool(s.get("done", False))
        ep_ids_arr[i] = int(s["episode_id"])
        map_w[i] = int(w["map_w"])
        seeds[i] = int(s["seed"])
        turns[i] = int(s["turn"])
        diff_ids[i] = int(s.get("diff_id", 0))
        cap_lbl[i] = float(s.get("cap_risk_20t_label", -1.0))
        cap_val[i] = bool(s.get("cap_risk_20t_valid", False))
        cf_gid[i] = int(s["cf_group_id"])
        cf_sc[i] = float(s["cf_score"])
        off_out[i] = int(s.get("official_outcome", 0))
        dec_id[i] = int(s["decision_id"])

    payload: Dict[str, np.ndarray] = {
        "act_feat": af,
        "act_qr": aqr,
        "behavior_temp": beh_temp,
        "behavior_macro_eps": np.asarray([s.get("behavior_macro_eps", 0.) for s in samples], dtype=np.float32),
        "cand_feat": cf,
        "cand_mask": cm,
        "cand_ptr": cp,
        "cand_rel_qr": cr,
        "cand_verb": cv,
        "cap_risk_20t_label": cap_lbl,
        "cap_risk_20t_valid": cap_val,
        "cf_group_id": cf_gid,
        "cf_score": cf_sc,
        "chosen_idx": chosen,
        "decision_id": dec_id,
        "diff_id": diff_ids,
        "done": dones_arr,
        "episode_id": ep_ids_arr,
        "map_w": map_w,
        "mem_prev": mp,
        "official_outcome": off_out,
        "old_logp": old_lp,
        "plan_probs": plan_p,
        "returns": ret,
        "seed": seeds,
        "source_seed": np.fromiter((s.get("source_seed", s["seed"]) for s in samples), dtype=np.int64, count=n),
        "sub_id": sid,
        "turn": turns,
        "turn_reward": turn_rew,
        "world_feat": wf,
        "world_hex_qr": wqr,
        "world_len": world_len,
        "world_mask": wm,
        "world_rel_packed": wrel_p,
        "world_type": wt,
    }
    expected_all = set(EXPECTED_31_KEYS) | set(OPTIONAL_EXTRA_KEYS)
    if not set(EXPECTED_31_KEYS).issubset(payload.keys()) or not set(payload.keys()).issubset(expected_all):
        raise RuntimeError(f"Internal batch key mismatch: {sorted(payload.keys())}")

    for fk in ("behavior_temp", "cf_score", "old_logp", "returns", "turn_reward", "cap_risk_20t_label", "plan_probs"):
        if not np.all(np.isfinite(payload[fk])):
            raise ValueError(f"Non-finite values in packed array {fk}")
    if not np.all(payload["behavior_temp"] > 0.0):
        raise ValueError("Non-positive values in packed array behavior_temp")

    beh_proof = validate_behavior_old_logp(payload, cand_mask=cm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_path.with_name(f".{out_path.stem}.{os.getpid()}.tmp.npz")
    try:
        _savez_deflated_fast(tmp_npz, payload, compresslevel=1)
        os.replace(str(tmp_npz), str(out_path))
    except Exception:
        try:
            if tmp_npz.exists():
                tmp_npz.unlink()
        except OSError:
            pass
        raise

    return {
        "path": str(out_path),
        "n_samples": n,
        "max_k": k_width,
        "max_world_len": l_max,
        "keys_31_verified": True,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "behavior_old_logp": beh_proof,
    }


pack_rl_batch_npz = pack_31key_batch_npz


def _discover_lua_flags(lua_root: Path) -> List[str]:
    flags: List[str] = []
    for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
        sd = lua_root / sub
        if sd.is_dir():
            flags.extend(["--scripts", str(sd)])
    if not flags and lua_root.exists():
        flags.extend(["--scripts", str(lua_root)])
    return flags


PASSTHROUGH_CIV5_ENV_KEYS: Tuple[str, ...] = (
    "CIV5_FC_ENSEMBLE_WEIGHTS",
    "CIV5_FC_ENSEMBLE_MODE",
    "CIV5_FC_PATH2_SPACE",
    "CIV5_FC_PATH2_MACRO",
    "CIV5_FC_PATH2_TACTICS",
    "CIV5_FC_PATH2_DIPLO",
    "CIV5_FC_PATH2_WORKERS",
    "CIV5_FC_PATH2_WAR_PORTFOLIO",
)


def resolve_passthrough_civ5_env(environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Preserve explicitly allowed ensemble and Path-2 policy env overrides across CIV5_* sanitization."""
    src = os.environ if environ is None else environ
    out: Dict[str, str] = {}
    for key in PASSTHROUGH_CIV5_ENV_KEYS:
        val = str(src.get(key, "") or "").strip()
        if val != "":
            out[key] = val
    return out


def run_one_game_job(
    job: Mapping[str, Any],
    *,
    binary: str,
    checkpoint: str,
    db_path: str,
    lua_path: str,
    lua_flags: Sequence[str],
    engine_profile: str,
    gamma_turn: float,
    unit_keep_prob: float,
    micro_keep_prob: float,
    sample_fct1_out: Optional[Path] = None,
    sample_lock: Optional[threading.Lock] = None,
    game_timeout_sec: float = 780.0,
) -> Dict[str, Any]:
    """Run one headless BNW game in ephemeral `/dev/shm` scratch and extract 31-key records + telemetry."""
    t0 = time.monotonic()
    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    gdir = shm_root / f"fc_online_w{os.getpid()}_d{job['diff_id']}_s{job['seed']}_r{job['rep']}"
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)
    saved_sample = ""
    try:
        db_local = gdir / "equal.db"
        shutil.copyfile(db_path, db_local)
        sc = gdir / "summary.csv"
        ev = gdir / "events.csv"
        wars = gdir / "wars.csv"
        aud = gdir / "audit.json"
        fct1 = gdir / "g.fct1"

        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        env.update(build_engine_env(engine_profile, db_path=str(db_local), lua_path=str(lua_path)))
        env.update(resolve_passthrough_civ5_env(os.environ))
        env.update(
            {
                "CIV5_FULL_CONTROL_MASK": "1",
                "CIV5_FC_WEIGHTS": str(checkpoint),
                "CIV5_FC_TEMP": f"{float(job['temp']):.3f}",
                "CIV5_FC_SEED": str(job["fc_seed"]),
                "CIV5_FC_AUDIT_PATH": str(aud),
                "CIV5_FC_FCT1_PATH": str(fct1),
            }
        )
        job_macro_eps = max(0.0, min(0.25, float(job.get("macro_eps", 0.0) or 0.0)))
        env["CIV5_FC_MACRO_EPS"] = f"{job_macro_eps:.4f}"
        if str(job["opp_handicap"]) != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = "1"
            env["CIV5_NN_OPPONENT_HANDICAP"] = str(job["opp_handicap"])
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:
            env["CIV5_NN_MASK"] = "0"

        cmd = [
            binary,
            "--db",
            str(db_local),
            "--text-db",
            "",
            "--logs",
            "",
            *lua_flags,
            "--map",
            str(job["map"]),
            "--size",
            "WORLDSIZE_SMALL",
            "--speed",
            "GAMESPEED_QUICK",
            "--handicap",
            "HANDICAP_PRINCE",
            "--players",
            "6",
            "--turns",
            str(int(job["turns"])),
            "--seed",
            str(int(job["seed"])),
            "--summary",
            str(sc),
            "--events",
            str(ev),
            "--wars",
            str(wars),
        ]
        load_save_path = str(job.get("load_save") or "").strip()
        if load_save_path:
            cmd.extend(["--load-save", load_save_path])
        stdout_tail = ""
        stderr_tail = ""
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=game_timeout_sec,
            )
            rc = int(proc.returncode)
            stdout_tail = (proc.stdout or "")[-400:]
            stderr_tail = (proc.stderr or "")[-400:]
        except subprocess.TimeoutExpired:
            rc = 124

        aud_info = fc_eval.parse_audit_json(aud, stdout_text=stdout_tail, seat=0)
        cp_leak = int(aud_info.get("cp_leak", -1))
        missing_audit = cp_leak < 0

        s_info = fc_eval.parse_summary_csv(sc, seat=0) if sc.is_file() else {}
        e_info = fc_eval.parse_events_csv(ev, seat=0) if ev.is_file() else {}
        cap_ev = extract_capital_events_from_game(sc, ev, seat=0) if sc.is_file() else {
            "max_observed_turn": 0,
            "capital_capture_turns": [],
            "capital_recapture_turns": [],
            "capital_held_by_turn": {},
        }

        snaps = s_info.get("snapshots", {})
        t50 = snaps.get("t50", {})
        t100 = snaps.get("t100", {})
        t150 = snaps.get("t150", {})
        t200 = snaps.get("t200", {})
        term = snaps.get("terminal", {})

        end_t = int(s_info.get("end_turn", 0) or 0)
        max_obs_t = max(end_t, int(cap_ev.get("max_observed_turn", 0) or 0))
        bkr = int(s_info.get("bankrupt_turns", 0) or 0)
        unhap = int(s_info.get("unhappy_turns", 0) or 0)
        term_alive = bool(term.get("alive", False))

        alive_50 = bool(end_t >= 50 and int(t50.get("turn", 0) or 0) >= 45 and bool(t50.get("alive", False)))
        alive_100 = bool(end_t >= 100 and int(t100.get("turn", 0) or 0) >= 95 and bool(t100.get("alive", False)))
        alive_150 = bool(end_t >= 150 and int(t150.get("turn", 0) or 0) >= 145 and bool(t150.get("alive", False)))
        alive_200 = bool(end_t >= 200 and int(t200.get("turn", 0) or 0) >= 195 and bool(t200.get("alive", False)))

        t100_cities = float(t100.get("cities", 0) or 0) if alive_100 else 0.0
        t200_sci = float(t200.get("sci", 0.0) or 0.0) if alive_200 else 0.0
        cap_capture_turns = [int(t) for t in cap_ev.get("capital_capture_turns", [])]
        cap_recapture_turns = [int(t) for t in cap_ev.get("capital_recapture_turns", [])]
        cap_lost = bool(len(cap_capture_turns) > 0 or e_info.get("cap_lost", False) or (not term_alive))

        winner = int(e_info.get("winner", -1))
        vtype = str(e_info.get("victory_type", "NONE")).upper()
        off_ended = bool(e_info.get("official_ended", False))
        official_win = bool(off_ended and winner == 0)
        nt_win = bool(official_win and vtype not in ("TIME", "NONE", "", "CUTOFF"))
        time_win = bool(official_win and vtype == "TIME")
        seat_dows = int(e_info.get("seat_dows", 0) or 0)

        sp_info = resolve_game_space_telemetry(
            fct1_path=fct1 if fct1.is_file() else None,
            events_csv=ev if ev.is_file() else None,
            events_info=e_info if e_info else None,
            summary_info=s_info if s_info else None,
            seat=0,
            ss_launched=bool(official_win and vtype == "SPACE"),
        )
        space_tech_turns = dict(sp_info.get("space_tech_turns") or {})
        combat_kd_by_turn = dict(
            e_info.get("major_combat_kd_by_turn")
            or (e_info.get("xray") or {}).get("major_combat_kd_by_turn")
            or {}
        )

        ss_parts_picked = int(sp_info.get("ss_parts_picked", 0) or 0)
        ss_parts_added = int(sp_info.get("ss_parts_added", 0) or 0)
        if official_win and vtype == "SPACE":
            ss_parts_picked = max(ss_parts_picked, 6)
            ss_parts_added = max(ss_parts_added, 6)
        ss_parts = ss_parts_picked if ss_parts_picked > 0 else ss_parts_added
        first_cap_loss_turn = min(cap_capture_turns) if cap_capture_turns else (None if term_alive else end_t)

        if nt_win:
            o_cls = 2
        elif time_win:
            o_cls = 1
        elif term_alive:
            o_cls = 0
        else:
            o_cls = -1

        eff_r6 = _is_reward_v6_event_enabled(engine_profile=engine_profile)
        eff_r5 = _is_reward_v5_surv_enabled(engine_profile=engine_profile) or eff_r6
        eff_siege_keep = _is_siege_keep_all_enabled(engine_profile=engine_profile)

        e_xray = e_info.get("xray") or {}
        part_turns = (extract_space_milestone_turns_from_events_csv(ev)["ss_part_added_turns"]
                      if eff_r6 and ev.is_file() else None)
        game_dict = {
            "end_turn": end_t,
            "cap_lost": cap_lost,
            "cap_loss_turn": first_cap_loss_turn,
            "term_alive": term_alive,
            "alive_t50": alive_50,
            "alive_t100": alive_100,
            "alive_t150": alive_150,
            "alive_t200": alive_200,
            "snapshots": snaps,
            "t200_sci": t200_sci,
            "nc_turn": e_xray.get("nc_turn"),
            "edu_turn": e_xray.get("edu_turn"),
            "zero_wonder_vts": float(s_info.get("zero_wonder_vts", 0.0) or 0.0),
            "score_rank": int(s_info.get("score_rank", 6) or 6),
            "cities_captured": int(e_info.get("cities_captured", 0) or 0),
            "cities_lost": int(e_info.get("cities_lost", 0) or 0),
            "apollo_done_turn": sp_info.get("apollo_done_turn"),
            "space_tech_turns": space_tech_turns,
            "combat_kd_by_turn": combat_kd_by_turn,
            "ss_parts_picked": ss_parts,
            "ss_parts_added": ss_parts_added,
            "ss_part_added_turns": part_turns,
            "bankrupt_turns": bkr,
            "unhappy_turns": unhap,
            "non_time_win": nt_win,
            "official_win": official_win,
            "reward_v5_surv": eff_r5,
            "reward_v6_event": eff_r6,
        }
        reward_comps = compute_deity_v4_monotone_episode_reward_components(game_dict)
        r_tot = float(reward_comps["total"])

        recs: List[Dict[str, Any]] = []
        turn_r_diag: Dict[str, Any] = {}
        sub_counts: Dict[str, int] = {}
        ep_id = int(job["episode_id"])
        did_i = int(job["diff_id"])
        seed_i = int(job["seed"])
        is_scenario_ep = bool(job.get("is_scenario", False) or str(job.get("load_save") or "").strip())

        if rc == 0 and cp_leak == 0 and fct1.is_file() and fct1.stat().st_size > 64:
            if sample_fct1_out is not None:
                need_save = False
                if sample_lock is not None:
                    with sample_lock:
                        if not sample_fct1_out.exists():
                            sample_fct1_out.parent.mkdir(parents=True, exist_ok=True)
                            tmp_gz = sample_fct1_out.with_name(f".{sample_fct1_out.name}.{os.getpid()}.tmp")
                            with open(fct1, "rb") as fin, gzip.open(tmp_gz, "wb", compresslevel=1) as fout:
                                shutil.copyfileobj(fin, fout, length=1 << 20)
                            os.replace(str(tmp_gz), str(sample_fct1_out))
                            saved_sample = str(sample_fct1_out)
                elif not sample_fct1_out.exists():
                    need_save = True
                if need_save:
                    sample_fct1_out.parent.mkdir(parents=True, exist_ok=True)
                    tmp_gz = sample_fct1_out.with_name(f".{sample_fct1_out.name}.{os.getpid()}.tmp")
                    with open(fct1, "rb") as fin, gzip.open(tmp_gz, "wb", compresslevel=1) as fout:
                        shutil.copyfileobj(fin, fout, length=1 << 20)
                    os.replace(str(tmp_gz), str(sample_fct1_out))
                    saved_sample = str(sample_fct1_out)

            rng = np.random.default_rng((ep_id * 1_000_003 + 17) & 0x7FFFFFFF)
            retention_stats: Dict[str, Any] = {}
            recs = parse_fct1_with_returns(
                fct1,
                {0: 0.0, max(1, end_t): 0.0},
                seed=seed_i,
                unit_order_keep_prob=float(unit_keep_prob),
                micro_keep_prob=float(micro_keep_prob),
                rng=rng,
                siege_keep_all=eff_siege_keep,
                retention_stats=retention_stats,
                require_outcome=True,
            )
            if recs:
                rec_turns = [int(r["turn"]) for r in recs]
                uniq_t = sorted(set(rec_turns))
                last_t = int(uniq_t[-1])
                last_idx_for_t: Dict[int, int] = {}
                for idx_r, t_i in enumerate(rec_turns):
                    last_idx_for_t[t_i] = idx_r

                is_truncated_ep = bool(is_scenario_ep and term_alive and not bool(e_info.get("official_ended", False)))

                turn_r_by_t = compute_causal_deity_v4_turn_rewards(
                    uniq_t,
                    r_tot,
                    summary_csv=sc,
                    events_csv=ev if ev.is_file() else None,
                    cap_loss_turn=first_cap_loss_turn if cap_lost else None,
                    space_tech_turns=space_tech_turns,
                    combat_kd_by_turn=combat_kd_by_turn,
                    apollo_done_turn=sp_info.get("apollo_done_turn"),
                    ss_part_added_turns=part_turns,
                    nc_turn=e_xray.get("nc_turn"),
                    edu_turn=e_xray.get("edu_turn"),
                    snapshots=snaps,
                    official_win=official_win,
                    reward_v6_event=eff_r6,
                    gamma_turn=float(gamma_turn),
                    truncated=is_truncated_ep,
                    diag_out=turn_r_diag,
                )

                # Keep the reported components and counterfactual score consistent
                # with the actual terminal payment used by the learner.
                adjustment = turn_r_diag.get("outcome_adjustment", 0.0)
                r_tot += adjustment
                reward_comps["total"] = r_tot
                reward_comps["win_bonus" if official_win else "shaping_total"] += adjustment
                tr_uniq = np.array([turn_r_by_t[t_val] for t_val in uniq_t], dtype=np.float64)
                ret_uniq = compute_discounted_turn_returns(tr_uniq, gamma=float(gamma_turn), turn_ids=uniq_t)
                g_by_t = {int(t_val): float(ret_uniq[i_t]) for i_t, t_val in enumerate(uniq_t)}

                cap_lbls, cap_vals = compute_capital_captured_within_20t_labels(
                    rec_turns,
                    max_observed_turn=max_obs_t,
                    capital_capture_turns=cap_capture_turns,
                    capital_recapture_turns=cap_recapture_turns,
                    capital_held_by_turn=cap_ev.get("capital_held_by_turn"),
                    horizon=20,
                )
                ep_temp = float(job["temp"]) if (math.isfinite(float(job["temp"])) and float(job["temp"]) > 1e-4) else 1.0
                for idx_r, rec in enumerate(recs):
                    t_i = int(rec["turn"])
                    sid_i = int(rec["sub_id"])
                    sub_key = SUBSYSTEM_NAMES.get(sid_i, f"SUB_{sid_i}")
                    sub_counts[sub_key] = sub_counts.get(sub_key, 0) + 1
                    rec["turn_reward"] = float(turn_r_by_t[t_i]) if idx_r == last_idx_for_t[t_i] else 0.0
                    # Exact termination vs truncation (Playbook §3.3): truncated scenario rollouts
                    # ending alive keep done=False so GAE bootstraps with V(s_last)!
                    rec["done"] = False if is_truncated_ep else bool(t_i == last_t)
                    rec["source_seed"] = job.get("source_seed", seed_i)
                    rec["episode_id"] = ep_id
                    rec["ret"] = float(g_by_t[t_i])
                    rec["diff_id"] = did_i
                    rec["behavior_temp"] = ep_temp
                    rec["behavior_macro_eps"] = float(env["CIV5_FC_MACRO_EPS"]) if float(env["CIV5_FC_TEMP"]) > 0 else 0.
                    rec["cap_risk_20t_label"] = float(cap_lbls[idx_r])
                    rec["cap_risk_20t_valid"] = bool(cap_vals[idx_r])
                    rec["cf_score"] = float(r_tot)
                    rec["cf_group_id"] = ((did_i * 10_000_000 + seed_i) * 100 + (t_i // 5)) * 32 + sid_i
                    rec["official_outcome"] = int(o_cls)
                    rec["decision_id"] = ep_id * 1_000_000 + idx_r

        return {
            "ok": bool(rc == 0 and not missing_audit and len(recs) > 0),
            "rc": rc,
            "cp_leak": max(0, cp_leak) + (1 if (missing_audit and rc == 0) else 0),
            "missing_audit": missing_audit,
            "difficulty": str(job["difficulty"]),
            "map": str(job["map"]),
            "seed": seed_i,
            "rep": int(job["rep"]),
            "episode_id": int(ep_id),
            "is_scenario": bool(is_scenario_ep),
            "end_turn": int(end_t),
            "cap_lost": bool(cap_lost),
            "cap_loss_turn": first_cap_loss_turn,
            "outcome_adjustment": turn_r_diag.get("outcome_adjustment", 0.0),
            "reward_revision": "r6.2" if eff_r6 else None,
            "cap_loss_pen_turn": turn_r_diag.get("cap_loss_pen_turn"),
            "cap_loss_on_capture_turn": turn_r_diag.get("cap_loss_on_capture_turn") if cap_lost else None,
            "reward_components": {
                "win_bonus": float(reward_comps["win_bonus"]),
                "shaping_total": float(reward_comps["shaping_total"]),
                "cap_loss_event": float(reward_comps["cap_loss_event"]),
                "space_shaping": float(reward_comps["space_shaping"]),
                "space_tech_shaping": float(reward_comps.get("space_tech_shaping", 0.0)),
                "combat_kd_shaping": float(reward_comps.get("combat_kd_shaping", 0.0)),
            },
            "sub_counts": sub_counts,
            "unit_orders_eligible_total": int(retention_stats.get("unit_orders_eligible_total", 0) or 0) if "retention_stats" in locals() else 0,
            "unit_orders_retained_total": int(retention_stats.get("unit_orders_retained_total", 0) or 0) if "retention_stats" in locals() else 0,
            "unit_orders_war_eligible": int(retention_stats.get("unit_orders_war_eligible", 0) or 0) if "retention_stats" in locals() else 0,
            "unit_orders_war_retained": int(retention_stats.get("unit_orders_war_retained", 0) or 0) if "retention_stats" in locals() else 0,
            "unit_orders_peace_eligible": int(retention_stats.get("unit_orders_peace_eligible", 0) or 0) if "retention_stats" in locals() else 0,
            "unit_orders_peace_retained": int(retention_stats.get("unit_orders_peace_retained", 0) or 0) if "retention_stats" in locals() else 0,
            "official_win": official_win,
            "non_time_win": nt_win,
            "seat_dows": seat_dows,
            "bankrupt_turns": bkr,
            "alive_t100": alive_100,
            "t100_cities": t100_cities,
            "t200_sci": t200_sci,
            "wall_s": round(time.monotonic() - t0, 2),
            "sample_fct1_gz": saved_sample,
            "stderr_tail": stderr_tail if rc != 0 else "",
            "recs": recs,
        }
    finally:
        shutil.rmtree(gdir, ignore_errors=True)


def aggregate_telemetry(
    game_results: Sequence[Mapping[str, Any]],
    *,
    rl_batch_path: str,
    decisions: int,
    engine_profile: str,
    engine_sha256: str = "",
    sample_fct1_gz: str = "",
) -> Dict[str, Any]:
    completed = [g for g in game_results if g.get("rc") == 0]
    n_comp = len(completed)
    # Bug #33: Isolate full-game kill-switch baselines (t100_cities, t200_sci, bankrupt_turns,
    # dow_rate, prince/king/emperor/archipelago WR) from truncated scenario-bank episodes so 40T
    # siege scenarios never poison Turn-0 baseline_t200_sci or baseline_bankrupt_turns!
    scen_completed = [g for g in completed if bool(g.get("is_scenario"))]
    full_completed = [g for g in completed if not bool(g.get("is_scenario"))]
    base_games = full_completed if scen_completed else completed
    n_base = len(base_games)
    total_cp_leak = sum(max(0, int(g.get("cp_leak", 0) or 0)) for g in game_results)

    def _mean(vals: Sequence[float]) -> Optional[float]:
        return round(float(sum(vals) / len(vals)), 4) if vals else None

    def _diff_stats(diff: str) -> Tuple[int, int, Optional[float]]:
        dg = [g for g in base_games if str(g.get("difficulty", "")).lower() == diff]
        n_d = len(dg)
        if n_d == 0:
            return 0, 0, None
        w_d = sum(1 for g in dg if g.get("official_win"))
        return int(w_d), int(n_d), round(float(w_d) / float(n_d), 4)

    prince_wins, prince_n, prince_wr = _diff_stats("prince")
    king_wins, king_n, king_wr = _diff_stats("king")
    emperor_wins, emperor_n, emperor_wr = _diff_stats("emperor")
    immortal_wins, immortal_n, immortal_wr = _diff_stats("immortal")
    deity_wins, deity_n, deity_wr = _diff_stats("deity")
    passthrough_env = resolve_passthrough_civ5_env(os.environ)

    arch_games = [g for g in base_games if "archipelago" in str(g.get("map", "")).lower()]
    arch_n = len(arch_games)
    arch_wins = sum(1 for g in arch_games if g.get("official_win"))
    arch_wr = round(float(arch_wins) / float(arch_n), 4) if arch_n > 0 else None
    prince_arch_games = [g for g in arch_games if str(g.get("difficulty", "")).lower() == "prince"]
    prince_arch_n = len(prince_arch_games)
    prince_arch_wins = sum(1 for g in prince_arch_games if g.get("official_win"))
    prince_arch_wr = round(float(prince_arch_wins) / float(prince_arch_n), 4) if prince_arch_n > 0 else None

    dow_count = sum(1 for g in base_games if int(g.get("seat_dows", 0) or 0) > 0)
    dow_rate = round(float(dow_count) / float(n_base), 4) if n_base > 0 else 0.0

    rolling_wins = sum(1 for g in base_games if g.get("official_win"))
    rolling_wr = round(float(rolling_wins) / float(n_base), 4) if n_base > 0 else None

    all_t100 = [float(g.get("t100_cities", 0.0)) for g in base_games]
    prince_alive_t100 = [
        float(g.get("t100_cities", 0.0))
        for g in base_games
        if str(g.get("difficulty", "")).lower() == "prince"
        and bool(g.get("alive_t100", float(g.get("t100_cities", 0.0)) > 0.0))
    ]
    alive_t100 = [
        float(g.get("t100_cities", 0.0))
        for g in base_games
        if bool(g.get("alive_t100", float(g.get("t100_cities", 0.0)) > 0.0))
    ]
    eff_t100 = _mean(prince_alive_t100) or _mean(alive_t100) or _mean(all_t100) or 0.0
    bkr_vals = [float(g.get("bankrupt_turns", 0.0)) for g in base_games]
    t200_sci_vals = [float(g.get("t200_sci", 0.0)) for g in base_games]
    end_turn_vals = [float(g.get("end_turn", 0) or 0) for g in completed if g.get("end_turn") is not None]
    games_by_turn = {
        "t_lt_150": sum(1 for g in completed if g.get("end_turn") is not None and int(g.get("end_turn", 0) or 0) < 150),
        "t_150_249": sum(
            1 for g in completed if g.get("end_turn") is not None and 150 <= int(g.get("end_turn", 0) or 0) < 250
        ),
        "t_ge_250": sum(1 for g in completed if g.get("end_turn") is not None and int(g.get("end_turn", 0) or 0) >= 250),
    }
    full_games_by_turn = {
        "t_lt_150": sum(1 for g in full_completed if g.get("end_turn") is not None and int(g.get("end_turn", 0) or 0) < 150),
        "t_150_249": sum(
            1 for g in full_completed if g.get("end_turn") is not None and 150 <= int(g.get("end_turn", 0) or 0) < 250
        ),
        "t_ge_250": sum(1 for g in full_completed if g.get("end_turn") is not None and int(g.get("end_turn", 0) or 0) >= 250),
    }

    subsystem_counts: Dict[str, int] = {}
    for g in completed:
        sc_map = g.get("sub_counts")
        if isinstance(sc_map, Mapping):
            for sk, sv in sc_map.items():
                iv = int(sv or 0)
                if iv > 0:
                    subsystem_counts[str(sk)] = subsystem_counts.get(str(sk), 0) + iv
    sub_tot = sum(subsystem_counts.values())
    subsystem_row_share: Dict[str, float] = (
        {k: round(float(v) / float(sub_tot), 6) for k, v in sorted(subsystem_counts.items())}
        if sub_tot > 0
        else {}
    )

    rc_keys = ("win_bonus", "shaping_total", "cap_loss_event", "space_shaping")
    rc_sums: Dict[str, float] = {k: 0.0 for k in rc_keys}
    rc_n = 0
    for g in completed:
        rc_map = g.get("reward_components")
        if isinstance(rc_map, Mapping):
            rc_n += 1
            for k in rc_keys:
                rc_sums[k] += float(rc_map.get(k, 0.0) or 0.0)
    reward_component_means: Dict[str, float] = (
        {k: round(rc_sums[k] / float(rc_n), 6) for k in rc_keys}
        if rc_n > 0
        else {}
    )

    cap_loss_hits = 0
    cap_loss_n = 0
    for g in completed:
        cl_flag = g.get("cap_loss_on_capture_turn")
        if g.get("cap_lost") or cl_flag is not None:
            cap_loss_n += 1
            if bool(cl_flag):
                cap_loss_hits += 1
    cap_loss_on_capture_turn_frac: Optional[float] = (
        round(float(cap_loss_hits) / float(cap_loss_n), 6) if cap_loss_n > 0 else None
    )

    uo_elig_tot = sum(max(0, int(g.get("unit_orders_eligible_total", 0) or 0)) for g in completed)
    uo_ret_tot = sum(max(0, int(g.get("unit_orders_retained_total", 0) or 0)) for g in completed)
    uo_war_elig = sum(max(0, int(g.get("unit_orders_war_eligible", 0) or 0)) for g in completed)
    uo_war_ret = sum(max(0, int(g.get("unit_orders_war_retained", 0) or 0)) for g in completed)
    uo_peace_elig = sum(max(0, int(g.get("unit_orders_peace_eligible", 0) or 0)) for g in completed)
    uo_peace_ret = sum(max(0, int(g.get("unit_orders_peace_retained", 0) or 0)) for g in completed)
    unit_order_retention_rate: Optional[float] = (
        round(float(uo_ret_tot) / float(uo_elig_tot), 6) if uo_elig_tot > 0 else None
    )
    unit_order_war_retention_rate: Optional[float] = (
        round(float(uo_war_ret) / float(uo_war_elig), 6) if uo_war_elig > 0 else None
    )
    unit_order_peace_retention_rate: Optional[float] = (
        round(float(uo_peace_ret) / float(uo_peace_elig), 6) if uo_peace_elig > 0 else None
    )

    return {
        "decisions": int(decisions),
        "games_completed": int(n_comp),
        "games_attempted": len(game_results),
        "cp_leak": int(total_cp_leak),
        "dow_rate": float(dow_rate),
        "dow_count": int(dow_count),
        "dow_n": int(n_base),
        "bankrupt_turns": _mean(bkr_vals) or 0.0,
        "bankrupt_turns_sum": float(sum(bkr_vals)),
        "bankrupt_turns_n": int(len(bkr_vals)),
        "t100_cities": eff_t100,
        "all_t100_cities": _mean(all_t100) or 0.0,
        "prince_t100_sum": float(sum(prince_alive_t100)),
        "prince_t100_n": int(len(prince_alive_t100)),
        "alive_t100_sum": float(sum(alive_t100)),
        "alive_t100_n": int(len(alive_t100)),
        "all_t100_sum": float(sum(all_t100)),
        "all_t100_n": int(len(all_t100)),
        "prince_wr": prince_wr,
        "prince_wins": int(prince_wins),
        "prince_n": int(prince_n),
        "king_wr": king_wr,
        "king_wins": int(king_wins),
        "king_n": int(king_n),
        "emperor_wr": emperor_wr,
        "emperor_wins": int(emperor_wins),
        "emperor_n": int(emperor_n),
        "immortal_wr": immortal_wr,
        "immortal_wins": int(immortal_wins),
        "immortal_n": int(immortal_n),
        "deity_wr": deity_wr,
        "deity_wins": int(deity_wins),
        "deity_n": int(deity_n),
        "ensemble_weights_active": bool(passthrough_env.get("CIV5_FC_ENSEMBLE_WEIGHTS")),
        "ensemble_mode": str(passthrough_env.get("CIV5_FC_ENSEMBLE_MODE", "")),
        "archipelago_wr": arch_wr,
        "archipelago_wins": int(arch_wins),
        "archipelago_n": int(arch_n),
        "prince_archipelago_wr": prince_arch_wr,
        "prince_archipelago_wins": int(prince_arch_wins),
        "prince_archipelago_n": int(prince_arch_n),
        "rolling_t200_sci": _mean(t200_sci_vals) or 0.0,
        "t200_sci_sum": float(sum(t200_sci_vals)),
        "t200_sci_n": int(len(t200_sci_vals)),
        "rolling_wr": rolling_wr,
        "rolling_wins": int(rolling_wins),
        "rolling_n": int(n_base),
        "scenario_games": int(len(scen_completed)),
        "full_games": int(len(full_completed)),
        "games_by_turn": games_by_turn,
        "full_games_by_turn": full_games_by_turn,
        "mean_end_turn": _mean(end_turn_vals),
        "subsystem_counts": subsystem_counts,
        "subsystem_row_share": subsystem_row_share,
        "unit_orders_eligible_total": int(uo_elig_tot),
        "unit_orders_retained_total": int(uo_ret_tot),
        "unit_orders_war_eligible": int(uo_war_elig),
        "unit_orders_war_retained": int(uo_war_ret),
        "unit_orders_peace_eligible": int(uo_peace_elig),
        "unit_orders_peace_retained": int(uo_peace_ret),
        "unit_order_retention_rate": unit_order_retention_rate,
        "unit_order_war_retention_rate": unit_order_war_retention_rate,
        "unit_order_peace_retention_rate": unit_order_peace_retention_rate,
        "reward_component_means": reward_component_means,
        "reward_component_sums": rc_sums,
        "reward_component_n": int(rc_n),
        "cap_loss_on_capture_turn_frac": cap_loss_on_capture_turn_frac,
        "cap_loss_on_capture_turn_hits": int(cap_loss_hits),
        "cap_loss_games": int(cap_loss_n),
        "rl_batch": str(rl_batch_path),
        "sample_fct1_gz": str(sample_fct1_gz),
        "engine_profile": str(engine_profile),
        "engine_sha256": str(engine_sha256),
        "keys_31_verified": True,
    }


DEFAULT_STREAM_FLUSH_GAMES: int = 16
DEFAULT_STREAM_FLUSH_DECISIONS: int = 24_000
DEFAULT_STREAM_FLUSH_SEC: float = 45.0
DEFAULT_MAX_PENDING_CHUNKS: int = 8
DEFAULT_MAX_POLICY_LAG: int = 2
DEFAULT_MAX_PENDING_BYTES: int = 5 * 1024**3          # 5 GiB worker-side pending chunk byte cap
DEFAULT_MIN_WORKER_FREE_BYTES: int = 4 * 1024**3      # 4 GiB worker-side free disk reservation floor
_CHUNK_JSON_RE = re.compile(r"^chunk_(\d+)_(\d+)\.json$")


def prune_local_stream_chunks(
    chunks_dir: Path,
    *,
    cur_policy_iter: int,
    max_policy_lag: int = DEFAULT_MAX_POLICY_LAG,
    max_pending_bytes: int = DEFAULT_MAX_PENDING_BYTES,
    min_free_disk_bytes: int = DEFAULT_MIN_WORKER_FREE_BYTES,
    max_pending_chunks: int = 0,
) -> Dict[str, int]:
    """Prune stale (`policy_iter < cur_policy_iter - max_policy_lag`), excess lagged, and over-budget pending chunks.

    Enforces:
      1. Policy-lag stale cleanup so unpulled chunks from superseded iterations never leak worker disk.
      2. Bug #28 lag-1 backpressure unblocker: when `max_pending_chunks > 0`, cap older-policy
         (`p_iter < cur_policy_iter`) pending chunks to at most `max(1, max_pending_chunks // 4)`
         (evicting oldest lagged chunks first) so a hot-reload immediately frees backpressure slots
         for fresh `cur_policy_iter` rollouts instead of deadlocking workers on lag-1 chunks.
      3. Worker-side `max_pending_bytes` (default 5 GiB) + `shutil.disk_usage(chunks_dir).free >= 4 GiB`
         guard, evicting oldest pending chunks cleanly while catching `OSError` so actors never die
         from ENOSPC.
    """
    stats = {
        "stale_pruned": 0,
        "lagged_evicted": 0,
        "evicted_for_space": 0,
        "remaining_chunks": 0,
        "remaining_bytes": 0,
    }
    if not chunks_dir.is_dir():
        return stats

    min_allowed_iter = int(cur_policy_iter) - int(max_policy_lag) if int(max_policy_lag) >= 0 else None
    pending: List[Tuple[int, str, Path, Path, int, Optional[int], bool, bool]] = []
    try:
        entries = list(chunks_dir.iterdir())
    except OSError:
        return stats

    def _unlink_pair(jp: Path, npz_p: Path) -> None:
        for p in (jp, npz_p):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    for jp in entries:
        if not jp.name.endswith(".json") or jp.name.startswith("."):
            continue
        npz_p = jp.with_suffix(".npz")
        p_iter: Optional[int] = None
        has_scen = False
        has_full = True
        try:
            st_j = jp.stat()
            mtime_ns = int(st_j.st_mtime_ns)
            sz_total = int(st_j.st_size)
        except OSError:
            continue
        c_leak = 0
        try:
            cmeta = json.loads(jp.read_text(encoding="utf-8"))
            if isinstance(cmeta, dict):
                c_leak = int(cmeta.get("cp_leak", 0) or 0)
                if "policy_iter" in cmeta and cmeta["policy_iter"] is not None:
                    p_iter = int(cmeta["policy_iter"])
                if "scenario_decisions" in cmeta or "full_decisions" in cmeta:
                    has_scen = int(cmeta.get("scenario_decisions", 0) or 0) > 0
                    has_full = int(cmeta.get("full_decisions", 0) or 0) > 0
                elif "scenario_games" in cmeta or "full_games" in cmeta:
                    has_scen = int(cmeta.get("scenario_games", 0) or 0) > 0
                    has_full = int(cmeta.get("full_games", 0) or 0) > 0
                raw_npz = str(cmeta.get("npz_path") or cmeta.get("rl_batch") or "").strip()
                if raw_npz:
                    cand_npz = Path(raw_npz)
                    if cand_npz.parent == chunks_dir:
                        npz_p = cand_npz
        except (OSError, ValueError, TypeError):
            pass
        # Never prune or evict an uncollected chunk with cp_leak > 0; controller must observe and halt on it.
        if c_leak > 0:
            continue
        try:
            if npz_p.exists():
                sz_total += int(npz_p.stat().st_size)
        except OSError:
            pass

        if min_allowed_iter is not None and p_iter is not None and (p_iter < min_allowed_iter or p_iter > int(cur_policy_iter)):
            _unlink_pair(jp, npz_p)
            stats["stale_pruned"] += 1
            continue
        pending.append((mtime_ns, jp.name, jp, npz_p, sz_total, p_iter, has_scen, has_full))

    # Oldest first so eviction always drops the oldest pending chunk cleanly
    pending.sort(key=lambda item: (item[0], item[1]))

    # Bug #28/#40: Cap lagged (`p_iter < cur_policy_iter`) pending chunks when `max_pending_chunks > 0`
    # so hot-reload immediately frees backpressure slots for fresh `cur_policy_iter` games instead
    # of deadlocking workers on lag-1 chunks — while preserving at least 1 newest scenario-bearing and
    # 1 newest full-game-bearing lagged chunk when both exist (preventing late t>=250 full games from
    # evicting all lagged scenario chunks).
    eff_max_chunks = max(0, int(max_pending_chunks))
    if eff_max_chunks > 0:
        max_lagged_keep = max(1, eff_max_chunks // 4)
        lagged_indices = [
            idx for idx, item in enumerate(pending)
            if item[5] is not None and int(item[5]) < int(cur_policy_iter)
        ]
        n_lagged_drop = len(lagged_indices) - max_lagged_keep
        if n_lagged_drop > 0:
            keep_lagged: set[int] = set()
            if max_lagged_keep >= 2:
                scen_lag = [idx for idx in lagged_indices if pending[idx][6]]
                full_lag = [idx for idx in lagged_indices if pending[idx][7]]
                if scen_lag and full_lag:
                    keep_lagged.add(scen_lag[-1])
                    keep_lagged.add(full_lag[-1])
            for idx in reversed(lagged_indices):
                if len(keep_lagged) >= max_lagged_keep:
                    break
                keep_lagged.add(idx)
            drop_set = {idx for idx in lagged_indices if idx not in keep_lagged}
            kept: List[Tuple[int, str, Path, Path, int, Optional[int], bool, bool]] = []
            for idx, item in enumerate(pending):
                if idx in drop_set:
                    _unlink_pair(item[2], item[3])
                    stats["lagged_evicted"] += 1
                else:
                    kept.append(item)
            pending = kept

    total_bytes = sum(item[4] for item in pending)
    eff_max_bytes = max(0, int(max_pending_bytes))
    eff_min_free = max(0, int(min_free_disk_bytes))

    while pending:
        over_cap = eff_max_bytes > 0 and total_bytes > eff_max_bytes
        low_free = False
        if eff_min_free > 0:
            try:
                low_free = int(shutil.disk_usage(chunks_dir).free) < eff_min_free
            except OSError:
                low_free = False
        if not over_cap and not low_free:
            break
        _mt, _name, jp, npz_p, sz, _pi, _hs, _hf = pending.pop(0)
        _unlink_pair(jp, npz_p)
        total_bytes = max(0, total_bytes - sz)
        stats["evicted_for_space"] += 1

    stats["remaining_chunks"] = len(pending)
    stats["remaining_bytes"] = int(total_bytes)
    return stats


def _prune_old_hot_reload_ckpts(
    hr_dir: Path,
    *,
    keep_latest: int = 3,
    protected_names: Optional[Sequence[str]] = None,
) -> int:
    """Keep at most `keep_latest` immutable `ckpt_*.cvfc` files in `hr_dir`, protecting any active checkpoints."""
    if not hr_dir.is_dir():
        return 0
    keep_n = max(1, int(keep_latest))
    protected: set[str] = {str(n) for n in (protected_names or []) if str(n)}
    latest_link = hr_dir / "latest.cvfc"
    try:
        if latest_link.is_symlink():
            protected.add(Path(os.readlink(str(latest_link))).name)
    except OSError:
        pass
    ckpts: List[Tuple[int, str, Path]] = []
    try:
        for p in hr_dir.glob("ckpt_*.cvfc"):
            try:
                st = p.stat()
                ckpts.append((int(st.st_mtime_ns), p.name, p))
            except OSError:
                continue
    except OSError:
        return 0
    ckpts.sort(key=lambda item: (item[0], item[1]), reverse=True)
    removed = 0
    for idx, (_mt, name, path) in enumerate(ckpts):
        if idx < keep_n or name in protected:
            continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically via same-dir temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        data = json.dumps(dict(payload), indent=2) + "\n"
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _next_chunk_seq(chunks_dir: Path, vm_index: int) -> int:
    """Resume chunk sequence monotonically if chunks already exist for `vm_index`."""
    max_seq = 0
    if chunks_dir.is_dir():
        for p in chunks_dir.iterdir():
            m = _CHUNK_JSON_RE.match(p.name)
            if m and int(m.group(1)) == int(vm_index):
                max_seq = max(max_seq, int(m.group(2)))
    return max_seq + 1


def resolve_hot_reload_checkpoint(
    default_checkpoint: Path,
    *,
    hot_reload_dir: Optional[Path] = None,
    default_mix_spec: Optional[Mapping[str, Any]] = None,
    sha_cache: Optional[Dict[str, Tuple[Tuple[int, int, int], str]]] = None,
) -> Dict[str, Any]:
    """Atomically resolve the latest immutable checkpoint path, SHA-256, `policy_iter`, and optional curriculum mix.

    Reads `latest.json` FIRST and prefers its immutable `ckpt_path` (`ckpt_<sha12>.cvfc`) so
    in-flight/newly launched games and their `(sha256, policy_iter)` labels can NEVER race against
    concurrent hot-reload weight pushes.
    """
    ckpt_path = Path(default_checkpoint)
    meta_candidates: List[Path] = []
    hr_dir = Path(hot_reload_dir) if hot_reload_dir is not None else None
    if hr_dir is not None:
        meta_candidates.append(hr_dir / "latest.json")
    meta_candidates.append(Path(f"{ckpt_path}.json"))
    meta_candidates.append(ckpt_path.parent / "latest.json")

    meta: Dict[str, Any] = {}
    meta_source_dir: Optional[Path] = hr_dir or ckpt_path.parent
    for mp in meta_candidates:
        if mp.is_file():
            try:
                parsed = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    meta = parsed
                    meta_source_dir = mp.parent
                    break
            except (OSError, json.JSONDecodeError):
                continue

    resolved_immutable = False
    for path_key in ("ckpt_path", "cvfc_path", "checkpoint"):
        raw_ref = str(meta.get(path_key) or "").strip()
        if not raw_ref:
            continue
        cand = Path(raw_ref)
        if not cand.is_absolute() and meta_source_dir is not None:
            cand = meta_source_dir / cand
        if cand.is_file():
            ckpt_path = cand
            if cand.name.startswith("ckpt_") and cand.name.endswith(".cvfc"):
                resolved_immutable = True
            break

    if not resolved_immutable and hr_dir is not None:
        hr_ckpt = hr_dir / "latest.cvfc"
        if hr_ckpt.is_file() and (not ckpt_path.is_file() or ckpt_path == Path(default_checkpoint)):
            ckpt_path = hr_ckpt

    meta_sha = str(meta.get("sha256") or "").strip()
    ckpt_sha = ""
    if resolved_immutable and len(meta_sha) == 64 and ckpt_path.name == f"ckpt_{meta_sha[:12]}.cvfc":
        ckpt_sha = meta_sha
    elif ckpt_path.is_file():
        st = ckpt_path.stat()
        sig = (int(st.st_ino), int(st.st_mtime_ns), int(st.st_size))
        cache_key = str(ckpt_path)
        if st.st_size >= 1_048_576 and sha_cache is not None and cache_key in sha_cache and sha_cache[cache_key][0] == sig:
            ckpt_sha = sha_cache[cache_key][1]
        else:
            ckpt_sha = sha256_file_full(ckpt_path)
            if sha_cache is not None:
                sha_cache[cache_key] = (sig, ckpt_sha)
    elif meta_sha:
        ckpt_sha = meta_sha

    policy_iter = int(meta.get("policy_iter", meta.get("version", 0)) or 0)
    mix_spec: Dict[str, Any] = dict(default_mix_spec or {})
    for mk in ("mix_spec", "curriculum_mix"):
        raw_m = meta.get(mk)
        if isinstance(raw_m, Mapping) and raw_m:
            mix_spec = dict(raw_m)
            break

    return {
        "checkpoint": str(ckpt_path),
        "ckpt_sha256": ckpt_sha,
        "policy_iter": policy_iter,
        "mix_spec": mix_spec,
    }


def run_streaming_actor(
    *,
    binary: str,
    checkpoint: str,
    db_path: str,
    lua_path: str,
    out_dir: Path,
    mix_spec: Mapping[str, Any],
    workers: int,
    group_k: int = 4,
    seed_base: int = DEFAULT_ONLINE_SEED_BASE,
    iteration: int = 1,
    vm_index: int = 0,
    turns: int = 360,
    temp: float = 0.25,
    temp_schedule: Optional[Sequence[float]] = None,
    macro_eps: float = 0.0,
    gamma_turn: float = DEFAULT_GAMMA_TURN,
    unit_keep_prob: Optional[float] = None,
    micro_keep_prob: Optional[float] = None,
    engine_profile: str = "auto",
    save_sample_fct1: bool = False,
    hot_reload_dir: Optional[Path] = None,
    stop_file: Optional[Path] = None,
    flush_games: int = DEFAULT_STREAM_FLUSH_GAMES,
    flush_decisions: int = DEFAULT_STREAM_FLUSH_DECISIONS,
    flush_sec: float = DEFAULT_STREAM_FLUSH_SEC,
    max_pending_chunks: int = DEFAULT_MAX_PENDING_CHUNKS,
    max_policy_lag: int = DEFAULT_MAX_POLICY_LAG,
    max_pending_bytes: int = DEFAULT_MAX_PENDING_BYTES,
    min_free_disk_bytes: int = DEFAULT_MIN_WORKER_FREE_BYTES,
    backpressure_sleep_sec: float = 0.5,
    max_games: int = 0,
    scenario_bank_dir: Optional[Union[str, Path]] = None,
    scenario_share: float = 0.0,
    hold_complete_crn_groups: bool = False,
    enforce_physical_cap: bool = True,
    game_runner_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Barrier-free continuous async actor pool saturating physical cores across iterations.

    Maintains `worker_cap` games in flight via `FIRST_COMPLETED` (zero straggler barrier,
    zero short-game bias), hot-reloads `latest.cvfc` + `latest.json` before every new game
    launch, buckets completed games by `policy_iter`, and atomically flushes `.npz` BEFORE
    `.json` into `<out_dir>/chunks/chunk_<vm_index>_<seq:06d>.{npz,json}`.
    """
    t_start = time.monotonic()
    eff_binary = validate_binary_not_shm(binary)
    eff_profile = resolve_engine_profile(engine_profile, binary=eff_binary)
    eff_unit_keep_prob, eff_micro_keep_prob = resolve_keep_probs(
        eff_profile, unit_keep_prob, micro_keep_prob
    )
    engine_sha = sha256_file_full(Path(eff_binary)) if Path(eff_binary).is_file() else ""

    out_dir_p = Path(out_dir)
    chunks_dir = out_dir_p / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    hr_dir = Path(hot_reload_dir) if hot_reload_dir else None
    stop_p = Path(stop_file) if stop_file else None
    default_ckpt_p = Path(checkpoint)

    # Single-writer exclusive lock on <out_dir>/actor.lock so two actor pools can NEVER
    # write to the same stream directory concurrently. Briefly wait (up to 3s) for a
    # freshly-stopped predecessor process to release its FD before refusing startup.
    lock_path = out_dir_p / "actor.lock"
    lock_fh = lock_path.open("a+", encoding="utf-8")
    lock_deadline = time.monotonic() + 3.0
    while True:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                if time.monotonic() < lock_deadline:
                    time.sleep(0.15)
                    continue
                lock_fh.close()
                raise RuntimeError(f"Duplicate streaming actor writer refused: lock already held on {lock_path}") from exc
            lock_fh.close()
            raise
    try:
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(f"pid={os.getpid()} vm_index={int(vm_index)} started_at={time.time():.3f}\n")
        lock_fh.flush()
    except OSError:
        pass

    worker_cap = compute_local_physical_cap(workers) if enforce_physical_cap else max(1, int(workers))
    eff_flush_games = max(1, int(flush_games))
    eff_flush_decisions = max(1, int(flush_decisions))
    eff_flush_sec = max(0.05, float(flush_sec))
    eff_max_pending_chunks = max(0, int(max_pending_chunks))
    eff_max_policy_lag = int(max_policy_lag)
    eff_max_pending_bytes = max(0, int(max_pending_bytes))
    eff_min_free_bytes = max(0, int(min_free_disk_bytes))
    eff_bp_sleep = max(0.01, float(backpressure_sleep_sec))
    eff_max_games = max(0, int(max_games))
    eff_group_k = max(1, int(group_k))
    eff_hold_crn = bool(hold_complete_crn_groups) and eff_group_k >= 2
    if eff_max_games > 0:
        worker_cap = min(worker_cap, eff_max_games)

    lua_flags = _discover_lua_flags(Path(lua_path))
    sample_out = (out_dir_p / "sample.fct1.gz") if save_sample_fct1 else None
    sample_lock = threading.Lock()
    runner = game_runner_fn or run_one_game_job

    sig_stop = threading.Event()
    prev_handlers: Dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, lambda _s, _f: sig_stop.set())
            except (ValueError, OSError):
                pass

    def _stop_requested() -> bool:
        return sig_stop.is_set() or (stop_p is not None and stop_p.exists())

    # Disjoint per-VM seed stride (200k seeds/VM -> 800k games/VM at group_k=4), persisted in cursor.json
    vm_seed_base = validate_online_seed(
        int(seed_base) + max(0, int(vm_index)) * 200_000 + max(0, int(iteration) - 1) * 2_000
    )
    cursor_path = out_dir_p / "cursor.json"
    saved_next_seq = 1
    saved_next_seed_idx = 0
    if cursor_path.is_file():
        try:
            cdata = json.loads(cursor_path.read_text(encoding="utf-8"))
            if isinstance(cdata, dict):
                saved_next_seq = max(1, int(cdata.get("next_seq", 1) or 1))
                saved_next_seed_idx = max(0, int(cdata.get("next_seed_idx", 0) or 0))
        except (OSError, ValueError, TypeError):
            pass

    chunk_seq = max(_next_chunk_seq(chunks_dir, int(vm_index)), saved_next_seq)
    next_seed_idx = saved_next_seed_idx
    next_seed = validate_online_seed(vm_seed_base + next_seed_idx)

    def _persist_cursor() -> None:
        _write_json_atomic(
            cursor_path,
            {
                "vm_index": int(vm_index),
                "seed_base": int(seed_base),
                "vm_seed_base": int(vm_seed_base),
                "next_seq": int(chunk_seq),
                "next_seed_idx": int(next_seed_idx),
                "next_seed": int(next_seed),
                "updated_at": time.time(),
            },
        )

    wave_seeds = max(4, min(32, math.ceil(worker_cap / float(eff_group_k)) + 2))
    pending_jobs: List[Dict[str, Any]] = []
    pending_scen_jobs: List[Dict[str, Any]] = []
    scenario_entries = load_scenario_bank_entries(scenario_bank_dir)
    eff_scenario_share = max(0.0, min(0.95, float(scenario_share or 0.0))) if scenario_entries else 0.0
    # Bug #33: Dedicated core partitioning for scenario-bank streaming! Because 40T scenarios run ~5.9x
    # faster and produce ~7.3x fewer rows/game than Turn-0 full games (nearly equal decisions/core-sec),
    # dedicating `round(worker_cap * eff_scenario_share)` cores to scenarios and the remaining cores to
    # full games maintains a stable ~eff_scenario_share decision-row mix with zero startup starvation!
    target_scen_cores = (
        max(1, min(max(1, worker_cap - 1), int(round(worker_cap * eff_scenario_share))))
        if (eff_scenario_share > 0.0 and worker_cap >= 2)
        else 0
    )
    scenario_cursor = int(vm_index) * 17
    sha_cache: Dict[str, Tuple[Tuple[int, int, int], str]] = {}

    # Completed games bucketed by policy_iter so stale chunks never contaminate fresh weights
    buckets: Dict[int, Dict[str, Any]] = {}
    # Optional atomic CRN-group completion buffer: holds (policy_iter, seed, diff, is_scenario)
    # replicas until all launched replicas finish so fast losses & slow wins of the same seed
    # land in the exact same chunk and training iteration (fixing 0-30% streaming CRN-GRPO fallback).
    crn_groups: Dict[Tuple[int, int, str, bool], Dict[str, Any]] = {}
    crn_groups_completed = 0
    flushed_chunks: List[Dict[str, Any]] = []
    launched_games = 0
    completed_games = 0
    failed_games = 0
    backpressure_waits = 0
    total_decisions = 0
    total_cp_leak = 0
    stale_chunks_pruned = 0
    lagged_chunks_evicted = 0
    space_chunks_evicted = 0
    flush_os_errors = 0
    sample_reported = False
    cur_policy_iter = 0
    last_hr_sig: Optional[Tuple[int, str, str]] = None

    def _prune_chunks(ref_iter: Optional[int] = None) -> Dict[str, int]:
        nonlocal stale_chunks_pruned, lagged_chunks_evicted, space_chunks_evicted
        eff_iter = cur_policy_iter if ref_iter is None else int(ref_iter)
        res = prune_local_stream_chunks(
            chunks_dir,
            cur_policy_iter=eff_iter,
            max_policy_lag=eff_max_policy_lag,
            max_pending_bytes=eff_max_pending_bytes,
            min_free_disk_bytes=eff_min_free_bytes,
            max_pending_chunks=eff_max_pending_chunks,
        )
        stale_chunks_pruned += int(res["stale_pruned"])
        lagged_chunks_evicted += int(res.get("lagged_evicted", 0))
        space_chunks_evicted += int(res["evicted_for_space"])
        return res

    def _pending_chunk_count() -> int:
        if eff_max_pending_chunks <= 0 or not chunks_dir.is_dir():
            return 0
        try:
            return sum(1 for p in chunks_dir.iterdir() if p.name.endswith(".json") and not p.name.startswith("."))
        except OSError:
            return 0

    def _refill_jobs(cur_mix: Mapping[str, Any], *, scenario_only: Optional[bool] = None) -> None:
        nonlocal next_seed, next_seed_idx, scenario_cursor
        n_wave_games = wave_seeds * eff_group_k
        if eff_max_games > 0:
            rem_games = max(1, eff_max_games - launched_games - len(pending_jobs) - len(pending_scen_jobs))
            n_wave_games = min(n_wave_games, max(eff_group_k, int(math.ceil(rem_games / float(eff_group_k))) * eff_group_k))
        if scenario_only is True:
            req_scen_share = 1.0
        elif scenario_only is False:
            req_scen_share = 0.0
        else:
            req_scen_share = eff_scenario_share
        wave = build_jobs_from_mix_spec(
            cur_mix,
            total_games=n_wave_games,
            group_k=eff_group_k,
            seed_start=next_seed,
            map_shard=int(vm_index),
            turns=int(turns),
            temp=float(temp),
            temp_schedule=temp_schedule,
            macro_eps=float(macro_eps or 0.0),
            scenario_entries=scenario_entries if req_scen_share > 0.0 else None,
            scenario_share=req_scen_share,
            scenario_cursor=scenario_cursor,
        )
        used_seeds = len({int(j["seed"]) for j in wave})
        used_scen_seeds = len({int(j["seed"]) for j in wave if j.get("is_scenario")})
        scenario_cursor += used_scen_seeds
        next_seed_idx += max(1, used_seeds)
        next_seed = validate_online_seed(vm_seed_base + next_seed_idx)
        _persist_cursor()
        if scenario_only is True:
            pending_scen_jobs.extend(wave)
        else:
            pending_jobs.extend(wave)

    def _flush_bucket(p_iter: int) -> Optional[Dict[str, Any]]:
        nonlocal chunk_seq, total_decisions, total_cp_leak, sample_reported, flush_os_errors
        bucket = buckets.pop(p_iter, None)
        if not bucket or not bucket["games"]:
            return None
        b_games: List[Dict[str, Any]] = bucket["games"]
        b_recs: List[Dict[str, Any]] = bucket["recs"]
        b_cp_leak = sum(max(0, int(g.get("cp_leak", 0) or 0)) for g in b_games)
        total_cp_leak += b_cp_leak

        if not b_recs and b_cp_leak == 0:
            return None

        # Always prune stale, rolled-back future, & over-budget pending chunks BEFORE writing a new chunk!
        _prune_chunks(cur_policy_iter)
        if eff_max_policy_lag >= 0 and (int(p_iter) < cur_policy_iter - eff_max_policy_lag or int(p_iter) > cur_policy_iter) and b_cp_leak == 0:
            return None

        seq = chunk_seq
        chunk_seq += 1
        try:
            _persist_cursor()
        except OSError as exc:
            print(f"[fc_online_actor_worker] WARN: cursor persist OSError (continuing): {exc}", flush=True)
        stem = f"chunk_{int(vm_index)}_{seq:06d}"
        npz_path = chunks_dir / f"{stem}.npz"
        json_path = chunks_dir / f"{stem}.json"

        pack_meta: Dict[str, Any] = {"n_samples": 0, "size_mb": 0.0, "max_world_len": bm.L_WORLD}
        npz_path_str = ""
        # A contaminated bucket is evidence only. Never let NPZ packing delay its marker.
        if b_recs and not b_cp_leak:
            # Atomic commit step 1: write .npz via tmp + os.replace BEFORE .json marker
            try:
                pack_meta = pack_31key_batch_npz(b_recs, npz_path, max_cands=64)
                npz_path_str = str(npz_path)
            except OSError as exc:
                flush_os_errors += 1
                print(
                    f"[fc_online_actor_worker] WARN: OSError packing {npz_path.name} "
                    f"(policy_iter={p_iter}, errno={getattr(exc, 'errno', None)}): {exc}; "
                    f"pruning pending chunks and continuing cleanly",
                    flush=True,
                )
                try:
                    if npz_path.exists():
                        npz_path.unlink()
                except OSError:
                    pass
                _prune_chunks(max(cur_policy_iter, int(p_iter)))
                return None

        chunk_sample = ""
        if bucket.get("sample_fct1_gz") and not sample_reported:
            chunk_sample = str(bucket["sample_fct1_gz"])
            sample_reported = True

        tel = aggregate_telemetry(
            b_games,
            rl_batch_path=npz_path_str,
            decisions=int(pack_meta["n_samples"]),
            engine_profile=eff_profile,
            engine_sha256=engine_sha,
            sample_fct1_gz=chunk_sample,
        )
        chunk_wall_s = round(max(0.0, time.monotonic() - float(bucket["first_ts"])), 2)
        diff_decisions = {"prince": 0, "king": 0, "emperor": 0, "immortal": 0, "deity": 0}
        _id_to_diff = {v: k for k, v in DIFF_TO_ID.items()}
        for _rec in b_recs:
            _dname = _id_to_diff.get(int(_rec.get("diff_id", 0) or 0))
            if _dname is not None:
                diff_decisions[_dname] += 1
        prince_decisions = int(diff_decisions["prince"])
        non_prince_decisions = int(max(0, len(b_recs) - prince_decisions))
        scen_ep_ids = {int(g.get("episode_id", -1)) for g in b_games if bool(g.get("is_scenario"))}
        scenario_decisions = sum(1 for _rec in b_recs if int(_rec.get("episode_id", -2)) in scen_ep_ids)
        full_decisions = int(max(0, len(b_recs) - scenario_decisions))
        map_games: Dict[str, int] = {"pangaea": 0, "continents": 0, "archipelago": 0}
        for _g in b_games:
            _mn = str(_g.get("map_name") or _g.get("map") or "").lower()
            if "pangaea" in _mn:
                map_games["pangaea"] += 1
            elif "continent" in _mn:
                map_games["continents"] += 1
            elif "archipelago" in _mn:
                map_games["archipelago"] += 1
        chunk_meta: Dict[str, Any] = {
            "vm_index": int(vm_index),
            "seq": int(seq),
            "worker_chunks_emitted_seq": int(seq),
            "worker_stale_pruned_cum": int(stale_chunks_pruned),
            "worker_lagged_evicted_cum": int(lagged_chunks_evicted),
            "worker_space_evicted_cum": int(space_chunks_evicted),
            "map_games": map_games,
            "games": int(tel["games_completed"]),
            "games_completed": int(tel["games_completed"]),
            "games_attempted": int(tel["games_attempted"]),
            "decisions": int(pack_meta["n_samples"]),
            "diff_decisions": diff_decisions,
            "prince_decisions": prince_decisions,
            "non_prince_decisions": non_prince_decisions,
            "scenario_games": int(tel.get("scenario_games", 0) or 0),
            "full_games": int(tel.get("full_games", 0) or 0),
            "scenario_decisions": int(scenario_decisions),
            "full_decisions": int(full_decisions),
            "ckpt_sha256": str(bucket["ckpt_sha256"]),
            "policy_iter": int(p_iter),
            "cp_leak": int(tel["cp_leak"]),
            "t100_cities": tel["t100_cities"],
            "all_t100_cities": tel["all_t100_cities"],
            "prince_t100_sum": tel["prince_t100_sum"],
            "prince_t100_n": tel["prince_t100_n"],
            "alive_t100_sum": tel["alive_t100_sum"],
            "alive_t100_n": tel["alive_t100_n"],
            "all_t100_sum": tel["all_t100_sum"],
            "all_t100_n": tel["all_t100_n"],
            "dow_rate": tel["dow_rate"],
            "dow_count": tel["dow_count"],
            "dow_n": tel["dow_n"],
            "bankrupt_turns": tel["bankrupt_turns"],
            "bankrupt_turns_sum": tel["bankrupt_turns_sum"],
            "bankrupt_turns_n": tel["bankrupt_turns_n"],
            "prince_wr": tel["prince_wr"],
            "prince_wins": tel["prince_wins"],
            "prince_n": tel["prince_n"],
            "king_wr": tel["king_wr"],
            "king_wins": tel["king_wins"],
            "king_n": tel["king_n"],
            "emperor_wr": tel["emperor_wr"],
            "emperor_wins": tel["emperor_wins"],
            "emperor_n": tel["emperor_n"],
            "immortal_wr": tel["immortal_wr"],
            "immortal_wins": tel["immortal_wins"],
            "immortal_n": tel["immortal_n"],
            "deity_wr": tel["deity_wr"],
            "deity_wins": tel["deity_wins"],
            "deity_n": tel["deity_n"],
            "archipelago_wr": tel["archipelago_wr"],
            "archipelago_wins": tel["archipelago_wins"],
            "archipelago_n": tel["archipelago_n"],
            "prince_archipelago_wr": tel["prince_archipelago_wr"],
            "prince_archipelago_wins": tel["prince_archipelago_wins"],
            "prince_archipelago_n": tel["prince_archipelago_n"],
            "t200_sci": tel["rolling_t200_sci"],
            "rolling_t200_sci": tel["rolling_t200_sci"],
            "t200_sci_sum": tel["t200_sci_sum"],
            "t200_sci_n": tel["t200_sci_n"],
            "rolling_wr": tel["rolling_wr"],
            "rolling_wins": tel["rolling_wins"],
            "rolling_n": tel["rolling_n"],
            "games_by_turn": tel["games_by_turn"],
            "full_games_by_turn": tel["full_games_by_turn"],
            "mean_end_turn": tel["mean_end_turn"],
            "subsystem_counts": tel["subsystem_counts"],
            "subsystem_row_share": tel["subsystem_row_share"],
            "unit_orders_eligible_total": tel["unit_orders_eligible_total"],
            "unit_orders_retained_total": tel["unit_orders_retained_total"],
            "unit_orders_war_eligible": tel["unit_orders_war_eligible"],
            "unit_orders_war_retained": tel["unit_orders_war_retained"],
            "unit_orders_peace_eligible": tel["unit_orders_peace_eligible"],
            "unit_orders_peace_retained": tel["unit_orders_peace_retained"],
            "unit_order_retention_rate": tel["unit_order_retention_rate"],
            "unit_order_war_retention_rate": tel["unit_order_war_retention_rate"],
            "unit_order_peace_retention_rate": tel["unit_order_peace_retention_rate"],
            "reward_component_means": tel["reward_component_means"],
            "reward_component_sums": tel["reward_component_sums"],
            "reward_component_n": tel["reward_component_n"],
            "cap_loss_on_capture_turn_frac": tel["cap_loss_on_capture_turn_frac"],
            "cap_loss_on_capture_turn_hits": tel["cap_loss_on_capture_turn_hits"],
            "cap_loss_games": tel["cap_loss_games"],
            "npz_path": npz_path_str,
            "rl_batch": npz_path_str,
            "sample_fct1_gz": chunk_sample,
            "engine_profile": eff_profile,
            "engine_sha256": engine_sha,
            "max_world_len": int(pack_meta["max_world_len"]),
            "batch_size_mb": float(pack_meta["size_mb"]),
            "keys_31_verified": bool(pack_meta["n_samples"] > 0),
            "wall_s": chunk_wall_s,
            "created_at": time.time(),
        }
        # Atomic commit step 2: write .json marker AFTER .npz is committed
        try:
            _write_json_atomic(json_path, chunk_meta)
        except OSError as exc:
            if b_cp_leak:
                raise RuntimeError(f"FATAL_CP_LEAK_DETECTED: cp_leak={b_cp_leak} marker={json_path}") from exc
            flush_os_errors += 1
            print(
                f"[fc_online_actor_worker] WARN: OSError writing {json_path.name} "
                f"(errno={getattr(exc, 'errno', None)}): {exc}; cleaning up orphan .npz",
                flush=True,
            )
            for p_clean in (json_path, npz_path):
                try:
                    if p_clean.exists():
                        p_clean.unlink()
                except OSError:
                    pass
            _prune_chunks(max(cur_policy_iter, int(p_iter)))
            return None
        total_decisions += int(pack_meta["n_samples"])
        flushed_chunks.append(chunk_meta)
        return chunk_meta

    def _append_to_bucket(
        p_iter: int,
        ckpt_sha: str,
        games_list: Sequence[Dict[str, Any]],
        recs_list: Sequence[Dict[str, Any]],
        sample_gz: str = "",
    ) -> None:
        if not games_list:
            return
        b = buckets.get(p_iter)
        if b is None:
            b = {
                "games": [],
                "recs": [],
                "decisions": 0,
                "ckpt_sha256": str(ckpt_sha),
                "first_ts": time.monotonic(),
                "sample_fct1_gz": "",
            }
            buckets[p_iter] = b
        else:
            b["ckpt_sha256"] = str(ckpt_sha) or b["ckpt_sha256"]
        if sample_gz and not b["sample_fct1_gz"]:
            b["sample_fct1_gz"] = str(sample_gz)
        b["games"].extend(games_list)
        b["recs"].extend(recs_list)
        b["decisions"] += len(recs_list)

    def _release_crn_group_if_ready(crn_key: Tuple[int, int, str, bool]) -> None:
        nonlocal crn_groups_completed
        grp = crn_groups.get(crn_key)
        if grp is None:
            return
        if len(grp["games"]) + int(grp["failed"]) < int(grp["expected"]):
            return
        crn_groups.pop(crn_key, None)
        if grp["games"]:
            crn_groups_completed += 1
            _append_to_bucket(
                int(grp["policy_iter"]),
                str(grp["ckpt_sha256"]),
                grp["games"],
                grp["recs"],
                str(grp.get("sample_fct1_gz") or ""),
            )

    in_flight: Dict[concurrent.futures.Future, Dict[str, Any]] = {}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_cap) as ex:
            def _submit_up_to_cap() -> None:
                nonlocal launched_games, last_hr_sig, cur_policy_iter
                while (
                    len(in_flight) < worker_cap
                    and not _stop_requested()
                    and (eff_max_games <= 0 or launched_games < eff_max_games)
                ):
                    hr = resolve_hot_reload_checkpoint(
                        default_ckpt_p,
                        hot_reload_dir=hr_dir,
                        default_mix_spec=mix_spec,
                        sha_cache=sha_cache,
                    )
                    hr_iter = int(hr["policy_iter"])
                    hr_sig = (
                        hr_iter,
                        str(hr["ckpt_sha256"]),
                        json.dumps(hr["mix_spec"], sort_keys=True, separators=(",", ":")),
                    )
                    if last_hr_sig is None or hr_sig != last_hr_sig:
                        cur_policy_iter = hr_iter
                        if last_hr_sig is not None:
                            # Clear queued jobs from prior policy_iter, checkpoint, or curriculum mix immediately
                            pending_jobs.clear()
                            pending_scen_jobs.clear()
                            if hr_dir is not None:
                                active_ckpts = [Path(str(m["checkpoint"])).name for m in in_flight.values()]
                                active_ckpts.append(Path(str(hr["checkpoint"])).name)
                                _prune_old_hot_reload_ckpts(hr_dir, keep_latest=3, protected_names=active_ckpts)
                        # On every hot-reload (and startup), prune stale & over-budget local chunks!
                        _prune_chunks(cur_policy_iter)
                        if eff_max_policy_lag >= 0:
                            for stale_pi in [
                                pi for pi in list(buckets.keys()) if pi < cur_policy_iter - eff_max_policy_lag or pi > cur_policy_iter
                            ]:
                                b_old = buckets.get(stale_pi)
                                if b_old and sum(max(0, int(g.get("cp_leak", 0) or 0)) for g in b_old["games"]) == 0:
                                    buckets.pop(stale_pi, None)
                            for stale_gk in [
                                gk for gk in list(crn_groups.keys()) if gk[0] < cur_policy_iter - eff_max_policy_lag or gk[0] > cur_policy_iter
                            ]:
                                g_old = crn_groups.get(stale_gk)
                                if g_old and sum(max(0, int(g.get("cp_leak", 0) or 0)) for g in g_old["games"]) == 0:
                                    crn_groups.pop(stale_gk, None)
                    last_hr_sig = hr_sig
                    if eff_max_pending_chunks > 0 and _pending_chunk_count() >= eff_max_pending_chunks:
                        break
                    # When holding complete CRN groups on a pool with >= K cores, launch all K
                    # replicas of a seed atomically on the same policy_iter so hot-reloads never
                    # split a seed group mid-launch.
                    slots_free = worker_cap - len(in_flight)
                    rem_allowed = (eff_max_games - launched_games) if eff_max_games > 0 else slots_free
                    want_batch = 1
                    if eff_hold_crn and worker_cap >= eff_group_k:
                        need_k = min(eff_group_k, rem_allowed)
                        if slots_free < need_k:
                            break
                        want_batch = need_k
                    if target_scen_cores > 0:
                        in_flight_scen = sum(1 for m in in_flight.values() if bool(m.get("is_scenario")))
                        use_scen = in_flight_scen < target_scen_cores
                        q = pending_scen_jobs if use_scen else pending_jobs
                        while len(q) < want_batch:
                            _refill_jobs(hr["mix_spec"], scenario_only=use_scen)
                    else:
                        q = pending_jobs
                        while len(q) < want_batch:
                            _refill_jobs(hr["mix_spec"])
                    batch_jobs: List[Dict[str, Any]] = [q.pop(0)]
                    if want_batch > 1:
                        s0 = int(batch_jobs[0]["seed"])
                        d0 = str(batch_jobs[0].get("difficulty", ""))
                        sc0 = bool(batch_jobs[0].get("is_scenario", False))
                        while len(batch_jobs) < want_batch and q:
                            nxt = q[0]
                            if (
                                int(nxt["seed"]) == s0
                                and str(nxt.get("difficulty", "")) == d0
                                and bool(nxt.get("is_scenario", False)) == sc0
                            ):
                                batch_jobs.append(q.pop(0))
                            else:
                                break
                    for job in batch_jobs:
                        crn_key = (
                            int(hr["policy_iter"]),
                            int(job["seed"]),
                            str(job.get("difficulty", "")),
                            bool(job.get("is_scenario", False)),
                        )
                        if eff_hold_crn:
                            grp = crn_groups.get(crn_key)
                            if grp is None:
                                grp = {
                                    "policy_iter": int(hr["policy_iter"]),
                                    "ckpt_sha256": str(hr["ckpt_sha256"]),
                                    "expected": 0,
                                    "failed": 0,
                                    "games": [],
                                    "recs": [],
                                    "sample_fct1_gz": "",
                                }
                                crn_groups[crn_key] = grp
                            grp["expected"] = int(grp["expected"]) + 1
                        fut = ex.submit(
                            runner,
                            job,
                            binary=eff_binary,
                            checkpoint=str(hr["checkpoint"]),
                            db_path=str(db_path),
                            lua_path=str(lua_path),
                            lua_flags=lua_flags,
                            engine_profile=eff_profile,
                            gamma_turn=float(gamma_turn),
                            unit_keep_prob=float(eff_unit_keep_prob),
                            micro_keep_prob=float(eff_micro_keep_prob),
                            sample_fct1_out=sample_out,
                            sample_lock=sample_lock,
                        )
                        in_flight[fut] = {
                            "policy_iter": int(hr["policy_iter"]),
                            "ckpt_sha256": str(hr["ckpt_sha256"]),
                            "checkpoint": str(hr["checkpoint"]),
                            "launched_at": time.monotonic(),
                            "is_scenario": bool(job.get("is_scenario", False)),
                            "crn_key": crn_key,
                        }
                        launched_games += 1

            if hr_dir is not None:
                _prune_old_hot_reload_ckpts(hr_dir, keep_latest=3, protected_names=[default_ckpt_p.name])

            _submit_up_to_cap()

            while True:
                if not in_flight:
                    if _stop_requested() or (eff_max_games > 0 and launched_games >= eff_max_games):
                        break
                    # Paused under pending-chunk backpressure: flush aged buckets and wait briefly for pulls
                    now_bp = time.monotonic()
                    to_flush_bp = [
                        p_iter
                        for p_iter, b in list(buckets.items())
                        if len(b["games"]) >= eff_flush_games
                        or b["decisions"] >= eff_flush_decisions
                        or (now_bp - float(b["first_ts"])) >= eff_flush_sec
                    ]
                    for p_iter in sorted(to_flush_bp):
                        _flush_bucket(p_iter)
                    backpressure_waits += 1
                    time.sleep(eff_bp_sleep)
                    _submit_up_to_cap()
                    continue

                now = time.monotonic()
                wait_timeout = 0.5
                for b in buckets.values():
                    rem = eff_flush_sec - (now - float(b["first_ts"]))
                    wait_timeout = min(wait_timeout, max(0.05, rem))

                done, _ = concurrent.futures.wait(
                    list(in_flight.keys()),
                    timeout=wait_timeout,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )

                for fut in done:
                    meta = in_flight.pop(fut)
                    # Refill the vacated core BEFORE packing/flushing to keep 100% core saturation
                    _submit_up_to_cap()
                    crn_key = meta.get("crn_key")
                    try:
                        res = fut.result()
                    except Exception as exc:
                        failed_games += 1
                        if eff_hold_crn and crn_key in crn_groups:
                            crn_groups[crn_key]["failed"] = int(crn_groups[crn_key]["failed"]) + 1
                            _release_crn_group_if_ready(crn_key)
                        print(
                            f"[fc_online_actor_worker] WARN: streaming game future failed "
                            f"(failed_games={failed_games}, policy_iter={meta.get('policy_iter')}): "
                            f"{type(exc).__name__}: {exc}",
                            flush=True,
                        )
                        continue
                    recs = res.pop("recs", [])
                    p_iter = int(meta["policy_iter"])
                    if "is_scenario" not in res:
                        res["is_scenario"] = bool(meta.get("is_scenario", False))
                    completed_games += 1
                    if int(res.get("cp_leak", 0) or 0) > 0:
                        if eff_hold_crn and crn_key in crn_groups:
                            crn_groups[crn_key]["failed"] = int(crn_groups[crn_key]["failed"]) + 1
                            _release_crn_group_if_ready(crn_key)
                        _append_to_bucket(p_iter, str(meta["ckpt_sha256"]), [res], recs, str(res.get("sample_fct1_gz") or ""))
                        _flush_bucket(p_iter)
                    elif eff_hold_crn and crn_key in crn_groups:
                        grp = crn_groups[crn_key]
                        grp["ckpt_sha256"] = str(meta["ckpt_sha256"]) or grp["ckpt_sha256"]
                        if res.get("sample_fct1_gz") and not grp["sample_fct1_gz"]:
                            grp["sample_fct1_gz"] = str(res["sample_fct1_gz"])
                        grp["games"].append(res)
                        grp["recs"].extend(recs)
                        _release_crn_group_if_ready(crn_key)
                    else:
                        _append_to_bucket(p_iter, str(meta["ckpt_sha256"]), [res], recs, str(res.get("sample_fct1_gz") or ""))

                now_after = time.monotonic()
                to_flush = [
                    p_iter
                    for p_iter, b in list(buckets.items())
                    if len(b["games"]) >= eff_flush_games
                    or b["decisions"] >= eff_flush_decisions
                    or (now_after - float(b["first_ts"])) >= eff_flush_sec
                ]
                for p_iter in sorted(to_flush):
                    _flush_bucket(p_iter)

                _submit_up_to_cap()

        # Drain & flush all remaining buffered CRN groups and buckets cleanly before exit
        for crn_key in sorted(list(crn_groups.keys())):
            grp = crn_groups.pop(crn_key, None)
            if grp and grp["games"]:
                _append_to_bucket(
                    int(grp["policy_iter"]),
                    str(grp["ckpt_sha256"]),
                    grp["games"],
                    grp["recs"],
                    str(grp.get("sample_fct1_gz") or ""),
                )
        for p_iter in sorted(list(buckets.keys())):
            _flush_bucket(p_iter)
        _persist_cursor()
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            lock_fh.close()
        except OSError:
            pass

    return {
        "mode": "stream",
        "vm_index": int(vm_index),
        "worker_cap": int(worker_cap),
        "launched_games": int(launched_games),
        "games_completed": int(completed_games),
        "failed_games": int(failed_games),
        "backpressure_waits": int(backpressure_waits),
        "decisions": int(total_decisions),
        "cp_leak": int(total_cp_leak),
        "chunks_flushed": len(flushed_chunks),
        "hold_complete_crn_groups": bool(eff_hold_crn),
        "crn_groups_completed": int(crn_groups_completed),
        "stale_chunks_pruned": int(stale_chunks_pruned),
        "space_chunks_evicted": int(space_chunks_evicted),
        "flush_os_errors": int(flush_os_errors),
        "chunks_dir": str(chunks_dir),
        "stop_requested": bool(_stop_requested()),
        "engine_profile": eff_profile,
        "engine_sha256": engine_sha,
        "wall_s": round(time.monotonic() - t_start, 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Online RL CPU Actor Batch Collector")
    ap.add_argument("--mode", choices=("collect-batch", "stream"), default="collect-batch")
    ap.add_argument("--checkpoint", default=os.environ.get("CIV5_CUR_CVFC", ""))
    ap.add_argument("--hot-reload-dir", default=os.environ.get("CIV5_HOT_RELOAD_DIR", ""))
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--binary", default=os.environ.get("CIV5_FC_BINARY", ""))
    ap.add_argument("--db", default=os.environ.get("CIV5_FC_DB", DEFAULT_DB))
    ap.add_argument("--lua", default=os.environ.get("CIV5_FC_LUA", DEFAULT_LUA))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mix-spec-json", default=os.environ.get("CIV5_MIX_SPEC_JSON", ""))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CIV5_ACTOR_WORKERS", "48")))
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--max-games", type=int, default=0, help="Optional cap on launched games in --mode stream (0 = unlimited)")
    ap.add_argument("--flush-games", type=int, default=DEFAULT_STREAM_FLUSH_GAMES)
    ap.add_argument("--flush-decisions", type=int, default=DEFAULT_STREAM_FLUSH_DECISIONS)
    ap.add_argument("--flush-sec", type=float, default=DEFAULT_STREAM_FLUSH_SEC)
    ap.add_argument(
        "--max-pending-chunks",
        type=int,
        default=DEFAULT_MAX_PENDING_CHUNKS,
        help="Backpressure limit on unpulled .json chunks in chunks/ before pausing new game launches (0 = unlimited)",
    )
    ap.add_argument(
        "--max-policy-lag",
        type=int,
        default=DEFAULT_MAX_POLICY_LAG,
        help="Prune local pending chunks with policy_iter < cur_policy_iter - max_policy_lag on hot-reload & flush (default 2)",
    )
    ap.add_argument(
        "--max-pending-bytes",
        type=int,
        default=DEFAULT_MAX_PENDING_BYTES,
        help="Worker-side pending chunks/ byte cap before evicting oldest pending chunk (default 5 GiB)",
    )
    ap.add_argument(
        "--min-free-disk-bytes",
        type=int,
        default=DEFAULT_MIN_WORKER_FREE_BYTES,
        help="Worker-side free disk reservation floor on chunks/ before evicting oldest pending chunk (default 4 GiB)",
    )
    ap.add_argument("--group-k", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=DEFAULT_ONLINE_SEED_BASE)
    ap.add_argument("--iteration", type=int, default=int(os.environ.get("CIV5_ONLINE_ITER", "1")))
    ap.add_argument("--vm-index", type=int, default=0)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--temp", type=float, default=0.25)
    ap.add_argument("--temp-schedule", default="0.15,0.22,0.28,0.35")
    ap.add_argument(
        "--macro-eps",
        type=float,
        default=0.0,
        help="Optional logged uniform legal-action exploration mix on SUB 0/1/3 via CIV5_FC_MACRO_EPS (0.0..0.25, default 0.0)",
    )
    ap.add_argument("--gamma-turn", type=float, default=DEFAULT_GAMMA_TURN)
    ap.add_argument(
        "--unit-keep-prob",
        type=float,
        default=None,
        help="Sub-11 unit order keep probability (default: 1.00 unconditional on v26_space_conv_r6, 0.12 legacy)",
    )
    ap.add_argument(
        "--micro-keep-prob",
        type=float,
        default=None,
        help="Sub-2/9/12 micro keep probability when peaceful (default: 0.25 on v26_space_conv_r6 with 1.00 during causal war/threat, 0.10 legacy)",
    )
    ap.add_argument("--engine-profile", choices=("auto", *VALID_ENGINE_PROFILES), default="auto")
    ap.add_argument("--scenario-bank-dir", default="", help="Optional causal scenario-bank directory with manifest.json + saves/")
    ap.add_argument("--scenario-share", type=float, default=0.0, help="Fraction of CRN seed groups drawn from --scenario-bank-dir (0.0..0.95)")
    ap.add_argument(
        "--hold-complete-crn-groups",
        action="store_true",
        help="Buffer streaming replicas by (policy_iter, seed) until all K replicas complete before flushing into chunks (prevents fast-loss/slow-win CRN group splitting)",
    )
    ap.add_argument("--save-sample-fct1", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    binary = validate_binary_not_shm(args.binary)
    engine_profile = resolve_engine_profile(args.engine_profile, binary=binary)
    eff_unit_keep, eff_micro_keep = resolve_keep_probs(
        engine_profile,
        args.unit_keep_prob,
        args.micro_keep_prob,
    )
    checkpoint = str(args.checkpoint or "").strip()
    hr_dir_str = str(getattr(args, "hot_reload_dir", "") or "").strip()
    if not checkpoint and hr_dir_str:
        hr_res = resolve_hot_reload_checkpoint(Path(hr_dir_str) / "latest.cvfc", hot_reload_dir=Path(hr_dir_str))
        candidate = Path(str(hr_res.get("checkpoint") or ""))
        if candidate.is_file():
            checkpoint = str(candidate)
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Actor checkpoint not found: {checkpoint!r}")

    mix_spec: Dict[str, Any] = json.loads(args.mix_spec_json) if args.mix_spec_json else {}
    temp_sched = (
        [float(x.strip()) for x in str(args.temp_schedule).split(",") if x.strip()]
        if args.temp_schedule
        else None
    )

    if args.mode == "stream":
        summary = run_streaming_actor(
            binary=binary,
            checkpoint=checkpoint,
            db_path=str(args.db),
            lua_path=str(args.lua),
            out_dir=Path(args.out_dir),
            mix_spec=mix_spec,
            workers=int(args.workers),
            group_k=int(args.group_k),
            seed_base=int(args.seed_base),
            iteration=int(args.iteration),
            vm_index=int(args.vm_index),
            turns=int(args.turns),
            temp=float(args.temp),
            temp_schedule=temp_sched,
            macro_eps=max(0.0, min(0.25, float(getattr(args, "macro_eps", 0.0) or 0.0))),
            gamma_turn=float(args.gamma_turn),
            unit_keep_prob=float(eff_unit_keep),
            micro_keep_prob=float(eff_micro_keep),
            engine_profile=engine_profile,
            save_sample_fct1=bool(args.save_sample_fct1),
            hot_reload_dir=Path(hr_dir_str) if hr_dir_str else None,
            stop_file=Path(args.stop_file) if str(getattr(args, "stop_file", "") or "").strip() else None,
            flush_games=int(args.flush_games),
            flush_decisions=int(args.flush_decisions),
            flush_sec=float(args.flush_sec),
            max_pending_chunks=int(args.max_pending_chunks),
            max_policy_lag=int(args.max_policy_lag),
            max_pending_bytes=int(args.max_pending_bytes),
            min_free_disk_bytes=int(args.min_free_disk_bytes),
            max_games=int(args.max_games),
            scenario_bank_dir=(str(getattr(args, "scenario_bank_dir", "") or "").strip() or None),
            scenario_share=float(getattr(args, "scenario_share", 0.0) or 0.0),
            hold_complete_crn_groups=bool(getattr(args, "hold_complete_crn_groups", False)),
        )
        print(json.dumps(summary, separators=(",", ":")), flush=True)
        return 0

    seed_start = batch_seed_start(args.seed_base, args.iteration, args.vm_index, args.games, args.group_k)
    jobs = build_jobs_from_mix_spec(
        mix_spec,
        total_games=int(args.games),
        group_k=int(args.group_k),
        seed_start=seed_start,
        map_shard=args.vm_index,
        turns=int(args.turns),
        temp=float(args.temp),
        temp_schedule=temp_sched,
        macro_eps=max(0.0, min(0.25, float(getattr(args, "macro_eps", 0.0) or 0.0))),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_workers = min(compute_local_physical_cap(args.workers), max(1, len(jobs)))
    lua_flags = _discover_lua_flags(Path(args.lua))
    sample_out = (out_dir / "sample.fct1.gz") if args.save_sample_fct1 else None

    results: List[Dict[str, Any]] = []
    sample_lock = threading.Lock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as ex:
        futs = [
            ex.submit(
                run_one_game_job,
                job,
                binary=binary,
                checkpoint=checkpoint,
                db_path=str(args.db),
                lua_path=str(args.lua),
                lua_flags=lua_flags,
                engine_profile=engine_profile,
                gamma_turn=float(args.gamma_turn),
                unit_keep_prob=float(eff_unit_keep),
                micro_keep_prob=float(eff_micro_keep),
                sample_fct1_out=sample_out,
                sample_lock=sample_lock,
            )
            for job in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            result = fut.result()
            if int(result.get("cp_leak", 0) or 0) > 0:
                print(json.dumps({"cp_leak": int(result["cp_leak"]), "seed": result.get("seed")}), flush=True)
                return 2
            results.append(result)

    all_recs: List[Dict[str, Any]] = []
    sample_saved = ""
    for res in results:
        if res.get("sample_fct1_gz") and not sample_saved:
            sample_saved = str(res["sample_fct1_gz"])
        all_recs.extend(res.pop("recs", []))

    if not all_recs:
        raise RuntimeError(
            f"Online actor worker collected 0 decisions across {len(jobs)} jobs on profile={engine_profile}"
        )

    batch_path = out_dir / "batch.npz"
    pack_meta = pack_31key_batch_npz(all_recs, batch_path, max_cands=64)

    telemetry = aggregate_telemetry(
        results,
        rl_batch_path=str(batch_path),
        decisions=int(pack_meta["n_samples"]),
        engine_profile=engine_profile,
        engine_sha256=sha256_file_full(Path(binary)),
        sample_fct1_gz=sample_saved,
    )
    telemetry["batch_size_mb"] = pack_meta["size_mb"]

    tel_tmp = out_dir / ".telemetry.json.tmp"
    tel_tmp.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tel_tmp), str(out_dir / "telemetry.json"))
    done_tmp = out_dir / "._DONE.tmp"
    done_tmp.write_text("OK\n", encoding="utf-8")
    os.replace(str(done_tmp), str(out_dir / "_DONE"))

    print(json.dumps(telemetry, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
