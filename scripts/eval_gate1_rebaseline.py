#!/usr/bin/env python3
"""Gate 1 Frozen Re-Baseline & Frozen VP-Fix A/B Multi-VM Certified Evaluator.

Supports three suite modes (`--suite`):
  - `gate1a` (648 games): Frozen M10 vs Frozen M11 on `civ5-headless-v3-pgo-avx2-clean`,
    `CIV5_W11_ECON_FIXES=0`, fresh matched seeds:
      * PRIMARY — Solo 1v5 Completed-Game (T420): Fair (36g/arm: 12 seeds x 3 maps,
        rotating solo seat 0..5), King:100 (36g/arm), Emperor:100 (36g/arm) -> 216g.
      * SECONDARY — 3v3 Mirror-Pairs (T420 & T200): T420_Fair (36g/arm),
        T420_King100 (36g/arm), T420_Emp100 (36g/arm), T420_Deity100 (36g/arm),
        T200_King100 (36g/arm), T200_Emp100 (36g/arm) -> 432g.
  - `gate1b` (432 games): Frozen M11 Heuristic A/B on `civ5-headless-v3-pgo-avx2-w11`,
    `CIV5_W11_ECON_FIXES=0` vs `CIV5_W11_ECON_FIXES=1`, fresh matched seeds:
      * PRIMARY — Solo 1v5 Completed-Game (T420): Fair, King:100, Emperor:100 (216g).
      * SECONDARY — 3v3 Mirror-Pairs (T200): Fair, King:100, Emperor:100 (216g).
  - `exp1_eval` (648 games): Generic paired 2-arm comparison (`--arm-a-*` vs `--arm-b-*`)
    on fresh held-out sealed seeds (`offset=50000`) using the full Gate 1A matrix.

Scientific Guarantees:
  1. 100% Accounting: every scheduled game emits EXACTLY ONE terminal record with
     `outcome_status` in `{"engine_victory", "time_victory", "external_cutoff", "missing"}`.
     `events.csv` wins over `stdout.txt` fallback; never double-counted.
  2. Symmetric, leak-free settings: strict `HANDICAP_PRINCE` for NN seats, UNSET
     `CIV5_NN_OPPONENT_HANDICAP` on Fair, explicit `CIV5_NN_OPPONENT_HANDICAP_PCT=100`
     on King/Emperor/Deity, clean `CIV5_*` env per game, explicit `CIV5_W11_ECON_FIXES`,
     `CIV5_WAR_BRIBE_NN_ENABLE=0`, and `CIV5_NN_CITY_FOCUS_ENABLE=0`.
  3. Multi-VM LPT Sharding (`--shard-idx` / `--num-shards`, T420 first) and `--merge-dir`
     verification confirming 100% scheduled == counted with paired map-seed clustered
     95% CIs and exact two-sided McNemar p-values via `civ_ai.civ5.eval.stats_ci`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import glob
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Canonical Constants (aligned with eval_chains.py, eval_w10c_certified.py, dataset.py)
# ---------------------------------------------------------------------------
OUTCOME_STATUSES: Tuple[str, ...] = (
    "engine_victory",
    "time_victory",
    "external_cutoff",
    "missing",
)

EVEN_MASK = "0x55555555"
ODD_MASK = "0xAAAAAAAA"
DEFAULT_LINUX_MIMALLOC = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
DEFAULT_DB = "data/equal.db"
DEFAULT_GAME_CWD = "~/civ5-work"
DEFAULT_SIZE = "WORLDSIZE_SMALL"
DEFAULT_SPEED = "GAMESPEED_STANDARD"
DEFAULT_HANDICAP = "HANDICAP_PRINCE"
DEFAULT_PLAYERS = 6

DEFAULT_BIN_CLEAN = "~/civ5-work/bin/civ5-headless-v3-pgo-avx2-clean"
DEFAULT_BIN_W11 = "~/civ5-work/bin/civ5-headless-v3-pgo-avx2-w11"

# Disjoint fresh seed ranges (non-overlapping with eval_w10c_certified.py's 960001)
DEFAULT_SEED0 = 810001
GATE1B_SUITE_SHIFT = 20000
EXP1_DEFAULT_OFFSET = 50000

MAPS: Tuple[Tuple[str, str], ...] = (
    ("Pangaea", "Pangaea.lua"),
    ("Continents", "Continents.lua"),
    ("Archipelago", "Archipelago.lua"),
)

VICTORY_ID_MAP: Dict[int, str] = {
    0: "Time",
    1: "Space Race",
    2: "Domination",
    3: "Cultural",
    4: "Diplomatic",
}

_NAMED_VICTORY_IDS: Dict[str, int] = {
    "time": 0,
    "time victory": 0,
    "victory_time": 0,
    "score": 0,
    "space race": 1,
    "science": 1,
    "victory_space_race": 1,
    "domination": 2,
    "victory_domination": 2,
    "cultural": 3,
    "culture": 3,
    "victory_cultural": 3,
    "diplomatic": 4,
    "diplomacy": 4,
    "victory_diplomatic": 4,
}

# Exact regexes from src/civ_ai/civ5/training/dataset.py
_RE_STDOUT_GAME_OVER = re.compile(
    r"game over on turn\s+(\d+):\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)",
    re.IGNORECASE,
)
_RE_VICTORY_ID = re.compile(r"victory_id\s*=\s*(-?\d+)", re.IGNORECASE)

# Specialist role -> (canonical filename, ordered fallback aliases / glob patterns)
SPECIALIST_SPECS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "tact": ("tact.cvnn", ("tact.cvnn", "policy_tactical_ema.cvnn", "policy_tactical.cvnn", "*_tact.cvnn", "*tactical*.cvnn")),
    "diplo": ("diplo.cvnn", ("diplo.cvnn", "policy_diplo_ema.cvnn", "policy_diplo.cvnn", "*_diplo.cvnn", "*diplo*.cvnn")),
    "civics": ("civics.cvnn", ("civics.cvnn", "policy_civics_ema.cvnn", "policy_civics.cvnn", "*_civics.cvnn", "*civics*.cvnn")),
    "cs": ("cs.cvnn", ("cs.cvnn", "policy_citystate_ema.cvnn", "policy_citystate.cvnn", "*_cs.cvnn", "*citystate*.cvnn")),
    "barb": ("barb.cvnn", ("barb.cvnn", "policy_barbarian_ema.cvnn", "policy_barbarian.cvnn", "*_barb.cvnn", "*barbarian*.cvnn")),
    "econ": ("econ.cvnn", ("econ.cvnn", "policy_econ_ema.cvnn", "policy_econ.cvnn", "*_econ.cvnn", "*econ*.cvnn")),
}

_OFF_SENTINELS = frozenset({"", "none", "off", "null", "false", "0"})


# ---------------------------------------------------------------------------
# Suite & Arm Specifications
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BlockSpec:
    name: str
    tier: str  # "primary" or "secondary"
    mode: str  # "solo1v5" or "mirror"
    max_turns: int
    seeds_per_map: int
    opp_handicap: Optional[str] = None
    handicap_pct: Optional[int] = None

    @property
    def games_per_arm(self) -> int:
        mult = 1 if self.mode == "solo1v5" else 2
        return self.seeds_per_map * len(MAPS) * mult

    @property
    def expected_total_games(self) -> int:
        return 2 * self.games_per_arm

    @property
    def clusters_per_arm(self) -> int:
        return self.seeds_per_map * len(MAPS)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "tier": self.tier,
            "mode": self.mode,
            "max_turns": self.max_turns,
            "seeds_per_map": self.seeds_per_map,
            "opp_handicap": self.opp_handicap,
            "handicap_pct": self.handicap_pct,
            "games_per_arm": self.games_per_arm,
            "expected_total_games": self.expected_total_games,
            "clusters_per_arm": self.clusters_per_arm,
        }


@dataclass(frozen=True)
class ArmSpec:
    role: str  # "A" or "B"
    name: str
    major: str
    spec_dir: str = ""
    w11_econ_fixes: int = 0
    tact_weights: Optional[str] = None
    diplo_weights: Optional[str] = None
    civics_weights: Optional[str] = None
    econ_weights: Optional[str] = None
    cs_weights: Optional[str] = None
    barb_weights: Optional[str] = None


# Gate 1A: Frozen M10 vs Frozen M11 on civ5-headless-v3-pgo-avx2-clean, W11_ECON_FIXES=0
# PRIMARY: 3 * 36 * 2 = 216g | SECONDARY: 6 * 36 * 2 = 432g | GRAND TOTAL: 648g
GATE1A_BLOCKS: Tuple[BlockSpec, ...] = (
    # PRIMARY — Solo 1v5 Completed-Game (T420)
    BlockSpec("Solo1v5_T420_Fair", "primary", "solo1v5", 420, 12, None, None),
    BlockSpec("Solo1v5_T420_King100", "primary", "solo1v5", 420, 12, "HANDICAP_KING", 100),
    BlockSpec("Solo1v5_T420_Emp100", "primary", "solo1v5", 420, 12, "HANDICAP_EMPEROR", 100),
    # SECONDARY — 3v3 Mirror-Pairs (T420 & T200)
    BlockSpec("Mirror3v3_T420_Fair", "secondary", "mirror", 420, 6, None, None),
    BlockSpec("Mirror3v3_T420_King100", "secondary", "mirror", 420, 6, "HANDICAP_KING", 100),
    BlockSpec("Mirror3v3_T420_Emp100", "secondary", "mirror", 420, 6, "HANDICAP_EMPEROR", 100),
    BlockSpec("Mirror3v3_T420_Deity100", "secondary", "mirror", 420, 6, "HANDICAP_DEITY", 100),
    BlockSpec("Mirror3v3_T200_King100", "secondary", "mirror", 200, 6, "HANDICAP_KING", 100),
    BlockSpec("Mirror3v3_T200_Emp100", "secondary", "mirror", 200, 6, "HANDICAP_EMPEROR", 100),
)

# Gate 1B: Frozen M11 Heuristic A/B on civ5-headless-v3-pgo-avx2-w11 (fix=0 vs fix=1)
# PRIMARY: 3 * 36 * 2 = 216g | SECONDARY: 3 * 36 * 2 = 216g | GRAND TOTAL: 432g
GATE1B_BLOCKS: Tuple[BlockSpec, ...] = (
    # PRIMARY — Solo 1v5 Completed-Game (T420)
    BlockSpec("Solo1v5_T420_Fair", "primary", "solo1v5", 420, 12, None, None),
    BlockSpec("Solo1v5_T420_King100", "primary", "solo1v5", 420, 12, "HANDICAP_KING", 100),
    BlockSpec("Solo1v5_T420_Emp100", "primary", "solo1v5", 420, 12, "HANDICAP_EMPEROR", 100),
    # SECONDARY — 3v3 Mirror-Pairs (T200)
    BlockSpec("Mirror3v3_T200_Fair", "secondary", "mirror", 200, 6, None, None),
    BlockSpec("Mirror3v3_T200_King100", "secondary", "mirror", 200, 6, "HANDICAP_KING", 100),
    BlockSpec("Mirror3v3_T200_Emp100", "secondary", "mirror", 200, 6, "HANDICAP_EMPEROR", 100),
)

# Experiment #1/#2/#3 generic sealed paired 2-arm evaluation (full Gate 1A matrix, offset=50000)
EXP1_EVAL_BLOCKS: Tuple[BlockSpec, ...] = GATE1A_BLOCKS

SUITE_BLOCKS: Dict[str, Tuple[BlockSpec, ...]] = {
    "gate1a": GATE1A_BLOCKS,
    "gate1b": GATE1B_BLOCKS,
    "exp1_eval": EXP1_EVAL_BLOCKS,
}


# ---------------------------------------------------------------------------
# Pure-Stdlib Helpers & Exact Wave 9A Solvency-Gated VTS (parity with dataset.py)
# ---------------------------------------------------------------------------
def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _normalize_handicap(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = raw.strip().upper()
    if not s or s in ("NONE", "FAIR", "PRINCE", "HANDICAP_PRINCE"):
        return None
    if not s.startswith("HANDICAP_"):
        s = f"HANDICAP_{s}"
    return s


def _is_off_weight(val: Optional[str]) -> bool:
    if val is None:
        return True
    return str(val).strip().lower() in _OFF_SENTINELS


def _expand_path(path_str: str) -> str:
    if not path_str or path_str.strip().lower() in _OFF_SENTINELS:
        return path_str
    return os.path.expanduser(path_str)


def _resolve_spec_path(spec_dir: str, role: str) -> Optional[str]:
    """Resolve specialist `.cvnn` inside `spec_dir`; returns default path when dir is remote."""
    if not spec_dir:
        return None
    default_name, aliases = SPECIALIST_SPECS[role]
    expanded = os.path.expanduser(spec_dir)
    if os.path.isdir(expanded):
        for pat in aliases:
            if "*" in pat:
                matches = sorted(glob.glob(os.path.join(expanded, pat)))
                if matches:
                    return os.path.join(spec_dir, os.path.basename(matches[0]))
            else:
                cand = os.path.join(expanded, pat)
                if os.path.isfile(cand):
                    return os.path.join(spec_dir, pat)
    return os.path.join(spec_dir, default_name)


def _resolve_worker_spec_path(path_str: str, role: str) -> str:
    """On the executing VM, resolve alias filenames if the direct path does not exist."""
    if _is_off_weight(path_str):
        return "none"
    expanded = _expand_path(path_str)
    if os.path.isfile(expanded):
        return expanded
    parent = os.path.dirname(expanded)
    if parent and os.path.isdir(parent):
        _, aliases = SPECIALIST_SPECS[role]
        for pat in aliases:
            if "*" in pat:
                matches = sorted(glob.glob(os.path.join(parent, pat)))
                if matches:
                    return matches[0]
            else:
                cand = os.path.join(parent, pat)
                if os.path.isfile(cand):
                    return cand
    return expanded


def _ensure_src_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"
    if src_root.is_dir() and str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))


def compute_vts_winner_from_summary(
    rows: Sequence[Mapping[str, Any]],
    target_turn: Optional[int] = None,
) -> Dict[str, Any]:
    """Single-source-of-truth Wave 9A Solvency-Gated VTS winner.

    Delegates to `civ_ai.civ5.training.dataset.compute_vts_winner_from_summary` when
    available, and falls back to the exact bit-for-bit stdlib implementation so bare
    remote worker VMs need zero third-party dependencies.
    """
    _ensure_src_on_path()
    try:
        from civ_ai.civ5.training.dataset import (  # noqa: WPS433
            compute_vts_winner_from_summary as _canonical_vts,
        )

        return _canonical_vts(rows, target_turn=target_turn)
    except Exception:
        pass

    raw_rows = list(rows)
    if not raw_rows:
        return {
            "vts_valid": False,
            "vts_leader": -1,
            "vts_raw": {},
            "turn": 0,
            "players": [],
            "alive_players": [],
        }

    fields: set = set()
    for r in raw_rows:
        fields.update(r.keys())
    has_vts_cols = all(
        c in fields for c in ("science", "techs", "population", "cities", "military_might")
    )
    has_prod = "production" in fields
    has_hap = "happiness" in fields
    has_gold = "gold" in fields
    has_gpt = "gold_per_turn" in fields

    by_turn: Dict[int, Dict[int, Dict[str, float]]] = {}
    players_set: set = set()
    for r in raw_rows:
        t = _safe_int(r.get("turn"))
        p = _safe_int(r.get("player"))
        players_set.add(p)
        by_turn.setdefault(t, {})[p] = {
            "alive": _safe_float(r.get("alive"), 1.0),
            "cities": max(_safe_float(r.get("cities")), 0.0),
            "population": max(_safe_float(r.get("population")), 0.0),
            "production": max(_safe_float(r.get("production")), 0.0),
            "techs": max(_safe_float(r.get("techs")), 0.0),
            "science": max(_safe_float(r.get("science")), 0.0),
            "military_might": max(_safe_float(r.get("military_might")), 0.0),
            "happiness": _safe_float(r.get("happiness"), 0.0),
            "gold_raw": _safe_float(r.get("gold"), 0.0),
            "gpt_raw": _safe_float(r.get("gold_per_turn"), 0.0),
        }

    sorted_turns = sorted(by_turn.keys())
    eval_turn = (
        sorted_turns[-1]
        if target_turn is None
        else max([t for t in sorted_turns if t <= int(target_turn)], default=sorted_turns[0])
    )
    players = sorted(players_set)
    t_rows = by_turn[eval_turn]
    alive_players = [p for p in players if p in t_rows and t_rows[p]["alive"] > 0.5]
    if (not has_vts_cols) or not alive_players:
        return {
            "vts_valid": False,
            "vts_leader": -1,
            "vts_raw": {},
            "turn": eval_turn,
            "players": players,
            "alive_players": alive_players,
        }

    core_w: Tuple[Tuple[str, float], ...] = (
        ("science", 0.24),
        ("techs", 0.10),
        ("population", 0.15),
        ("cities", 0.18),
        ("military_might", 0.18),
    )
    maps = {k: {p: t_rows[p][k] for p in alive_players} for k, _ in core_w}
    tots = {k: sum(m.values()) for k, m in maps.items()}
    if not all(v > 1e-6 for v in tots.values()):
        return {
            "vts_valid": False,
            "vts_leader": -1,
            "vts_raw": {},
            "turn": eval_turn,
            "players": players,
            "alive_players": alive_players,
        }

    act_w = list(core_w)
    if has_prod:
        mp = {p: t_rows[p]["production"] for p in alive_players}
        tp = sum(mp.values())
        if tp > 1e-6:
            maps["production"] = mp
            tots["production"] = tp
            act_w.append(("production", 0.15))

    w_sum = sum(w for _, w in act_w)
    norm_w = [(k, w / w_sum) for k, w in act_w]
    u_alive = 1.0 / float(len(alive_players))
    vts_raw: Dict[int, float] = {}
    for p in players:
        if p not in alive_players:
            vts_raw[p] = -1.0
            continue
        v = sum(wk * ((maps[k][p] / tots[k]) / u_alive - 1.0) for k, wk in norm_w)
        if has_hap:
            v -= 0.20 * min(1.0, max(0.0, (-4.0 - t_rows[p]["happiness"]) / 10.0))
        if has_gold and has_gpt and t_rows[p]["gold_raw"] <= 0.0:
            v -= 0.20 * min(1.0, max(0.0, (-t_rows[p]["gpt_raw"] - 3.0) / 20.0))
        vts_raw[p] = float(v)

    leader = max(alive_players, key=lambda p: vts_raw[p])
    return {
        "vts_valid": True,
        "vts_leader": int(leader),
        "vts_raw": vts_raw,
        "turn": eval_turn,
        "players": players,
        "alive_players": alive_players,
    }


# ---------------------------------------------------------------------------
# Symmetric, Leak-Free Environment & CLI Construction
# ---------------------------------------------------------------------------
def _resolve_arm_specialist(arm: ArmSpec, role: str) -> Optional[str]:
    """Resolve one specialist weight for an arm; explicit weight beats spec_dir."""
    explicit_map = {
        "tact": arm.tact_weights,
        "diplo": arm.diplo_weights,
        "civics": arm.civics_weights,
        "econ": arm.econ_weights,
        "cs": arm.cs_weights,
        "barb": arm.barb_weights,
    }
    explicit = explicit_map[role]
    if explicit is not None:
        return None if _is_off_weight(explicit) else str(explicit)
    # Econ specialist stays OFF by default unless explicitly supplied via --*econ-weights
    if role == "econ":
        return None
    if arm.spec_dir:
        return _resolve_spec_path(arm.spec_dir, role)
    return None


def build_clean_game_env(
    *,
    arm: ArmSpec,
    mask: str,
    opp_handicap: Optional[str] = None,
    handicap_pct: Optional[int] = None,
) -> Dict[str, str]:
    """Build exact canonical, leak-free `CIV5_*` environment variables for one game.

    Guarantees:
      - UNSET `CIV5_NN_OPPONENT_HANDICAP` & `CIV5_NN_OPPONENT_HANDICAP_PCT` on Fair.
      - Set `CIV5_NN_OPPONENT_HANDICAP` + `CIV5_NN_OPPONENT_HANDICAP_PCT=100` on King/Emp/Deity.
      - Explicitly pass `CIV5_W11_ECON_FIXES` (`"0"` or `"1"`), `CIV5_WAR_BRIBE_NN_ENABLE="0"`,
        and `CIV5_NN_CITY_FOCUS_ENABLE="0"`.
      - Symmetric canonical specialist wiring matching `eval_chains.py` & `eval_w10c_certified.py`.
    """
    env: Dict[str, str] = {
        "CIV5_NN_WEIGHTS": str(arm.major),
        "CIV5_NN_MODE": "greedy",
        "CIV5_NN_TEMP": "0.0",
        "CIV5_NN_MASK": str(mask),
        "CIV5_VARIANT_MASK": str(mask),
    }

    h_norm = _normalize_handicap(opp_handicap)
    if h_norm is not None:
        env["CIV5_NN_OPPONENT_HANDICAP"] = h_norm
        pct = 100 if handicap_pct is None else int(handicap_pct)
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(pct)

    # Tactical specialist
    tact_w = _resolve_arm_specialist(arm, "tact")
    if tact_w:
        env["CIV5_TACTICAL_NN_WEIGHTS"] = tact_w
        env["CIV5_TACTICAL_NN_MODE"] = "greedy"
        env["CIV5_TACTICAL_NN_TEMP"] = "0.0"
        env["CIV5_TACTICAL_NN_MASK"] = str(mask)
    else:
        env["CIV5_TACTICAL_NN_MODE"] = "off"
        env["CIV5_TACTICAL_NN_WEIGHTS"] = "none"

    # Diplomacy specialist
    diplo_w = _resolve_arm_specialist(arm, "diplo")
    if diplo_w:
        env["CIV5_DIPLO_NN_WEIGHTS"] = diplo_w
        env["CIV5_DIPLO_NN_MODE"] = "greedy"
        env["CIV5_DIPLO_NN_TEMP"] = "0.0"
        env["CIV5_DIPLO_NN_MASK"] = str(mask)
    else:
        env["CIV5_DIPLO_NN_MODE"] = "off"
        env["CIV5_DIPLO_NN_WEIGHTS"] = "none"

    # Civics specialist
    civics_w = _resolve_arm_specialist(arm, "civics")
    if civics_w:
        env["CIV5_CIVICS_NN_WEIGHTS"] = civics_w
        env["CIV5_CIVICS_WEIGHTS"] = civics_w
        env["CIV5_CIVICS_NN_MODE"] = "greedy"
        env["CIV5_CIVICS_NN_TEMP"] = "0.0"
        env["CIV5_CIVICS_NN_MASK"] = str(mask)
    else:
        env["CIV5_CIVICS_NN_MODE"] = "off"
        env["CIV5_CIVICS_NN_WEIGHTS"] = "none"
        env["CIV5_CIVICS_WEIGHTS"] = "none"

    # City-State specialist
    cs_w = _resolve_arm_specialist(arm, "cs")
    if cs_w:
        env["CIV5_CS_NN_WEIGHTS"] = cs_w
        env["CIV5_CS_NN_MODE"] = "greedy"
        env["CIV5_CS_NN_TEMP"] = "0.0"
    else:
        env["CIV5_CS_NN_MODE"] = "off"
        env["CIV5_CS_NN_WEIGHTS"] = "none"

    # Barbarian specialist
    barb_w = _resolve_arm_specialist(arm, "barb")
    if barb_w:
        env["CIV5_BARB_NN_WEIGHTS"] = barb_w
        env["CIV5_BARB_NN_MODE"] = "greedy"
        env["CIV5_BARB_NN_TEMP"] = "0.0"
    else:
        env["CIV5_BARB_NN_MODE"] = "off"
        env["CIV5_BARB_NN_WEIGHTS"] = "none"

    # Econ specialist
    econ_w = _resolve_arm_specialist(arm, "econ")
    if econ_w:
        env["CIV5_ECON_NN_WEIGHTS"] = econ_w
        env["CIV5_ECON_NN_MODE"] = "greedy"
        env["CIV5_ECON_NN_TEMP"] = "0.0"
        env["CIV5_ECON_NN_MASK"] = str(mask)
    else:
        env["CIV5_ECON_NN_MODE"] = "off"
        env["CIV5_ECON_NN_WEIGHTS"] = "none"

    # Explicit Wave 11 feature flags (never rely on binary defaults!)
    env["CIV5_W11_ECON_FIXES"] = "1" if int(arm.w11_econ_fixes) else "0"
    env["CIV5_WAR_BRIBE_NN_ENABLE"] = "0"
    env["CIV5_NN_CITY_FOCUS_ENABLE"] = "0"
    return env


def build_civ5_cmd(
    *,
    binary: str,
    db_path: str,
    map_script: str,
    seed: int,
    max_turns: int,
    summary_path: str,
    events_path: str,
) -> List[str]:
    """Build exact canonical `civ5-headless` CLI invocation with strict HANDICAP_PRINCE."""
    return [
        binary,
        "--db", db_path,
        "--text-db", "",
        "--map", map_script,
        "--size", DEFAULT_SIZE,
        "--speed", DEFAULT_SPEED,
        "--handicap", DEFAULT_HANDICAP,
        "--players", str(DEFAULT_PLAYERS),
        "--seed", str(int(seed)),
        "--turns", str(int(max_turns)),
        "--logs", "",
        "--summary", summary_path,
        "--events", events_path,
    ]


def estimate_job_cost(
    max_turns: int,
    opp_handicap: Optional[str],
    map_script: str,
    mode: str,
) -> float:
    """Superlinear LPT cost estimate ensuring ALL T420 jobs schedule before ALL T200 jobs."""
    h_key = str(opp_handicap or "").lower()
    if "deity" in h_key:
        h_mult = 1.50
    elif "immortal" in h_key:
        h_mult = 1.35
    elif "emperor" in h_key:
        h_mult = 1.20
    elif "king" in h_key:
        h_mult = 1.10
    else:
        h_mult = 1.00
    m_low = map_script.lower()
    map_mult = 1.10 if ("pangaea" in m_low or "continents" in m_low) else 1.05
    mode_mult = 1.04 if mode == "mirror" else 1.00
    # Base turns^1.6 guarantees T420 (~656+) strictly dominates T200 Deity (~330)
    return round(((float(max_turns) / 200.0) ** 1.6) * 200.0 * h_mult * map_mult * mode_mult, 2)


def suite_base_seed(suite: str, seed0: int = DEFAULT_SEED0, seed_offset: Optional[int] = None) -> int:
    """Compute disjoint suite base seed (exp1_eval defaults to offset=50000)."""
    if suite == "gate1a":
        off = 0 if seed_offset is None else int(seed_offset)
        return int(seed0) + off
    if suite == "gate1b":
        off = 0 if seed_offset is None else int(seed_offset)
        return int(seed0) + GATE1B_SUITE_SHIFT + off
    if suite == "exp1_eval":
        off = EXP1_DEFAULT_OFFSET if seed_offset is None else int(seed_offset)
        return int(seed0) + off
    raise ValueError(f"Unknown suite {suite!r}; expected one of {tuple(SUITE_BLOCKS.keys())}")


def build_suite_jobs(
    *,
    suite: str,
    blocks: Sequence[BlockSpec],
    arm_a: ArmSpec,
    arm_b: ArmSpec,
    seed0: int = DEFAULT_SEED0,
    seed_offset: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Expand a paired 2-arm Gate 1 / Exp1 suite into one flat deterministic job list.

    Both arms receive the EXACT SAME `(block, map_script, seed, seat_swap, nn_mask)`
    so map-seed clustered deltas and exact McNemar tests are strictly paired.
    """
    base_seed = suite_base_seed(suite, seed0=seed0, seed_offset=seed_offset)
    jobs: List[Dict[str, Any]] = []

    for bi, blk in enumerate(blocks):
        blk_seed_base = base_seed + bi * 1000
        for mi, (map_label, map_script) in enumerate(MAPS):
            for s_idx in range(blk.seeds_per_map):
                seed = blk_seed_base + mi * 100 + s_idx
                pair_key = f"s{seed}_{map_label.lower()}"

                if blk.mode == "solo1v5":
                    # Rotate solo seat 0..5 evenly across the 12 seeds per map (2x per seat per map)
                    seat = s_idx % DEFAULT_PLAYERS
                    seat_items: List[Tuple[str, str]] = [
                        (f"seat{seat}", f"0x{1 << seat:02x}")
                    ]
                elif blk.mode == "mirror":
                    seat_items = [
                        ("even", EVEN_MASK),
                        ("odd", ODD_MASK),
                    ]
                else:
                    raise ValueError(f"Unsupported block mode: {blk.mode!r}")

                for seat_swap, nn_mask in seat_items:
                    for arm in (arm_a, arm_b):
                        env = build_clean_game_env(
                            arm=arm,
                            mask=nn_mask,
                            opp_handicap=blk.opp_handicap,
                            handicap_pct=blk.handicap_pct,
                        )
                        job_id = f"{suite}__{blk.name}__{pair_key}__{seat_swap}__{arm.role}_{arm.name}"
                        jobs.append(
                            {
                                "job_id": job_id,
                                "suite": suite,
                                "block": blk.name,
                                "tier": blk.tier,
                                "mode": blk.mode,
                                "arm_role": arm.role,
                                "arm_name": arm.name,
                                "map_label": map_label,
                                "map_script": map_script,
                                "seed": int(seed),
                                "pair_key": pair_key,
                                "seat_swap": seat_swap,
                                "nn_mask": nn_mask,
                                "max_turns": int(blk.max_turns),
                                "opp_handicap": _normalize_handicap(blk.opp_handicap) or DEFAULT_HANDICAP,
                                "handicap_pct": int(blk.handicap_pct) if _normalize_handicap(blk.opp_handicap) else 0,
                                "est_cost": estimate_job_cost(
                                    blk.max_turns, blk.opp_handicap, map_script, blk.mode
                                ),
                                "env": env,
                            }
                        )
    return jobs


# ---------------------------------------------------------------------------
# Multi-VM LPT Sharding (T420 first, balanced load across N shards)
# ---------------------------------------------------------------------------
def lpt_shard_jobs(
    jobs: Sequence[Dict[str, Any]],
    num_shards: int,
) -> List[List[Dict[str, Any]]]:
    """Longest-Processing-Time-First sharding across `num_shards` VMs.

    All T420 jobs sort strictly ahead of T200 jobs globally AND inside each shard
    so every VM starts its longest T420 games at t=0 and backfills with T200 games.
    """
    n = int(num_shards)
    if n < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    ordered = sorted(
        jobs,
        key=lambda j: (-int(j.get("max_turns", 0)), -float(j.get("est_cost", 0.0)), str(j["job_id"])),
    )
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(n)]
    loads: List[float] = [0.0] * n
    for job in ordered:
        best = min(range(n), key=lambda idx: (loads[idx], len(shards[idx]), idx))
        shards[best].append(job)
        loads[best] += float(job.get("est_cost", 200.0))
    return shards


# ---------------------------------------------------------------------------
# 100% Accounting Terminal Outcome Parser (events.csv > stdout.txt fallback)
# ---------------------------------------------------------------------------
def _parse_events_csv(
    events_path: Path,
    major_players: set,
    mask_int: int,
) -> Tuple[Optional[Tuple[int, int, str]], int, int]:
    """Parse `events.csv` once for victory signal (if any) and NN city captures/losses.

    `victory` rows match `dataset.py::parse_game_outcomes_v2` and C++ `host/main.cpp`:
      `final_turn,victory,<winner_team>,<civ>,-1,-,victory_id=<id>`
    or 5-column test format:
      `turn,type,a,b,detail` -> `310,victory,4,-1,victory_id=1`
    """
    victory_sig: Optional[Tuple[int, int, str]] = None
    nn_caps = 0
    nn_lost = 0
    if not events_path.is_file():
        return None, 0, 0

    try:
        with open(events_path, "r", newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                etype = (row.get("type") or "").strip().lower()
                pa = _safe_int(row.get("a"), -1)
                pb = _safe_int(row.get("b"), -1)
                if etype == "capture":
                    # Guard against City-State IDs (>=22) colliding with 0x55555555 / 0xAAAAAAAA
                    if pa in major_players and ((mask_int >> pa) & 1):
                        nn_caps += 1
                    if pb in major_players and ((mask_int >> pb) & 1):
                        nn_lost += 1
                elif etype in ("victory", "win", "game_victory") and pa >= 0:
                    vic_id_ev: Optional[int] = None
                    raw_vid = row.get("victory_id")
                    if raw_vid is not None and str(raw_vid).strip() != "":
                        try:
                            vic_id_ev = int(str(raw_vid).strip())
                        except ValueError:
                            vic_id_ev = None
                    detail = (row.get("detail") or "").strip()
                    if vic_id_ev is None and detail:
                        m_vid = _RE_VICTORY_ID.search(detail)
                        if m_vid is not None:
                            try:
                                vic_id_ev = int(m_vid.group(1))
                            except ValueError:
                                vic_id_ev = None
                    if vic_id_ev is None and detail:
                        low = detail.lower()
                        if low in _NAMED_VICTORY_IDS:
                            vic_id_ev = _NAMED_VICTORY_IDS[low]
                        elif low not in ("none", "turn_limit", "score/turnlimit", "external_cutoff", "-1"):
                            vic_id_ev = 99
                    # Only accept valid victory IDs (>= 0); negative means invalid/non-victory
                    if vic_id_ev is not None and vic_id_ev >= 0:
                        vlabel = VICTORY_ID_MAP.get(
                            vic_id_ev,
                            detail if (detail and not _RE_VICTORY_ID.fullmatch(detail)) else f"Victory_{vic_id_ev}",
                        )
                        victory_sig = (pa, vic_id_ev, vlabel)
    except Exception:
        return victory_sig, nn_caps, nn_lost
    return victory_sig, nn_caps, nn_lost


def _parse_stdout_game_over(stdout_path: Path) -> Optional[Tuple[int, int, str]]:
    """Parse `stdout.txt` fallback for `game over on turn T: winning team X, victory type Y`."""
    if not stdout_path.is_file():
        return None
    sig: Optional[Tuple[int, int, str]] = None
    try:
        txt = stdout_path.read_text(encoding="utf-8", errors="replace")
        for m in _RE_STDOUT_GAME_OVER.finditer(txt):
            win_team = int(m.group(2))
            vic_id = int(m.group(3))
            if win_team >= 0 and vic_id >= 0:
                vlabel = VICTORY_ID_MAP.get(vic_id, f"Victory_{vic_id}")
                sig = (win_team, vic_id, vlabel)
    except Exception:
        return None
    return sig


def parse_terminal_game_record(
    *,
    job: Mapping[str, Any],
    summary_path: Path,
    events_path: Path,
    stdout_path: Path,
    rc: int,
    wall_sec: float,
    error: str = "",
) -> Dict[str, Any]:
    """Produce EXACTLY ONE terminal accounting record for a scheduled game.

    `outcome_status` is strictly one of:
      - `"engine_victory"`: `events.csv` victory (`victory_id > 0`) OR `stdout.txt`
        fallback (`winning team X, victory type Y`, `Y > 0`). `events.csv` wins when present.
      - `"time_victory"`: official Time victory (`victory_id == 0`).
      - `"external_cutoff"`: game reached `max_turns` without engine/time victory (`summary.csv` valid).
      - `"missing"`: non-zero exit code, timeout, missing/empty/corrupt `summary.csv`.
    """
    mask_str = str(job["nn_mask"])
    mask_int = int(mask_str, 0)

    def _missing_record(reason: str) -> Dict[str, Any]:
        return {
            "job_id": str(job["job_id"]),
            "suite": str(job["suite"]),
            "block": str(job["block"]),
            "tier": str(job.get("tier", "primary")),
            "mode": str(job["mode"]),
            "arm_role": str(job["arm_role"]),
            "arm_name": str(job["arm_name"]),
            "map_label": str(job["map_label"]),
            "map_script": str(job["map_script"]),
            "seed": int(job["seed"]),
            "pair_key": str(job["pair_key"]),
            "seat_swap": str(job["seat_swap"]),
            "nn_mask": mask_str,
            "mask": mask_str,
            "max_turns": int(job["max_turns"]),
            "outcome_status": "missing",
            "winner_team": -1,
            "winner_player": -1,
            "victory_id": -1,
            "victory_type": "Missing",
            "victory_source": "none",
            "nn_won_true_vic": False,
            "nn_won_vts": None,
            "nn_won_score": None,
            "vts_valid": False,
            "vts_winner_pid": -1,
            "score_winner_pid": -1,
            "true_victory_winner_pid": -1,
            "end_turn": 0,
            "wall_sec": round(float(wall_sec), 3),
            "rc": int(rc),
            "error": reason,
            "c100_nn": 0.0,
            "c100_opp": 0.0,
            "w100_nn": 0.0,
            "w100_opp": 0.0,
            "p100_nn": 0.0,
            "p100_opp": 0.0,
            "won_nn": 0.0,
            "won_opp": 0.0,
            "nn_caps": 0,
            "nn_lost": 0,
        }

    if int(rc) != 0:
        return _missing_record(error or f"nonzero_rc={rc}")
    if not summary_path.is_file():
        return _missing_record(error or "missing_summary_csv")

    rows_by_turn: Dict[int, List[Dict[str, str]]] = {}
    major_players: set = set()
    try:
        with open(summary_path, "r", newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                t = _safe_int(row.get("turn"), -1)
                pid = _safe_int(row.get("player"), -1)
                if t < 0 or pid < 0:
                    continue
                major_players.add(pid)
                rows_by_turn.setdefault(t, []).append(row)
    except Exception as exc:
        return _missing_record(f"summary_parse_error: {exc}")

    if not rows_by_turn:
        return _missing_record("empty_summary_csv")

    sorted_turns = sorted(rows_by_turn.keys())
    end_turn = int(sorted_turns[-1])
    final_rows = rows_by_turn[end_turn]
    alive_final_rows = [r for r in final_rows if _safe_float(r.get("alive"), 1.0) > 0.5]
    if not alive_final_rows:
        return _missing_record("no_alive_players_in_summary")

    tot_score = sum(max(_safe_float(r.get("score")), 0.0) for r in alive_final_rows)
    if tot_score <= 1e-6:
        return _missing_record("zero_total_score_in_summary")

    # 1. Pure Civ 5 Score winner among alive players at end_turn
    score_row = max(alive_final_rows, key=lambda r: _safe_float(r.get("score")))
    score_winner_pid = _safe_int(score_row.get("player"), -1)
    nn_won_score = bool(score_winner_pid >= 0 and ((mask_int >> score_winner_pid) & 1))

    # 2. Engine / Time Victory detection: events.csv WINS when present; stdout.txt fallback only
    ev_sig, nn_caps, nn_lost = _parse_events_csv(events_path, major_players, mask_int)
    if ev_sig is not None:
        win_team, vic_id, vic_label = ev_sig
        victory_source = "events.csv"
    else:
        out_sig = _parse_stdout_game_over(stdout_path)
        if out_sig is not None:
            win_team, vic_id, vic_label = out_sig
            victory_source = "stdout.txt"
        else:
            win_team, vic_id, vic_label = -1, -1, "ExternalCutoff"
            victory_source = "none"

    if vic_id > 0 and win_team >= 0:
        outcome_status = "engine_victory"
        winner_team = int(win_team)
        winner_player = int(win_team)
        true_victory_winner_pid = int(win_team)
        nn_won_true_vic = bool((mask_int >> winner_player) & 1)
    elif vic_id == 0 and win_team >= 0:
        outcome_status = "time_victory"
        winner_team = int(win_team)
        winner_player = int(win_team)
        true_victory_winner_pid = -1
        nn_won_true_vic = False
    else:
        outcome_status = "external_cutoff"
        winner_team = -1
        winner_player = -1
        vic_id = -1
        vic_label = "ExternalCutoff"
        true_victory_winner_pid = -1
        nn_won_true_vic = False

    # 3. Wave 9A Solvency-Gated VTS winner (engine victory takes precedence on completed games)
    vts_res = compute_vts_winner_from_summary(final_rows)
    vts_valid = bool(vts_res.get("vts_valid", False))
    if outcome_status == "engine_victory" and winner_player >= 0:
        vts_winner_pid = int(winner_player)
    elif vts_valid and int(vts_res.get("vts_leader", -1)) >= 0:
        vts_winner_pid = int(vts_res["vts_leader"])
    else:
        vts_winner_pid = score_winner_pid
    nn_won_vts = bool(vts_winner_pid >= 0 and ((mask_int >> vts_winner_pid) & 1))

    # 4. Compact T100 / final empire diagnostics
    t100_turn = max([t for t in sorted_turns if t <= 100], default=sorted_turns[0])
    t100_rows = rows_by_turn[t100_turn]

    def _side_means(turn_rows: Sequence[Mapping[str, str]], col: str) -> Tuple[float, float]:
        nn_vals: List[float] = []
        opp_vals: List[float] = []
        for r in turn_rows:
            pid = _safe_int(r.get("player"), -1)
            if pid < 0:
                continue
            val = max(_safe_float(r.get(col)), 0.0) if _safe_float(r.get("alive"), 1.0) > 0.5 else 0.0
            if (mask_int >> pid) & 1:
                nn_vals.append(val)
            else:
                opp_vals.append(val)
        return (
            sum(nn_vals) / len(nn_vals) if nn_vals else 0.0,
            sum(opp_vals) / len(opp_vals) if opp_vals else 0.0,
        )

    c100_nn, c100_opp = _side_means(t100_rows, "cities")
    w100_nn, w100_opp = _side_means(t100_rows, "workers")
    p100_nn, p100_opp = _side_means(t100_rows, "production")
    won_nn, won_opp = _side_means(final_rows, "wonders")

    return {
        "job_id": str(job["job_id"]),
        "suite": str(job["suite"]),
        "block": str(job["block"]),
        "tier": str(job.get("tier", "primary")),
        "mode": str(job["mode"]),
        "arm_role": str(job["arm_role"]),
        "arm_name": str(job["arm_name"]),
        "map_label": str(job["map_label"]),
        "map_script": str(job["map_script"]),
        "seed": int(job["seed"]),
        "pair_key": str(job["pair_key"]),
        "seat_swap": str(job["seat_swap"]),
        "nn_mask": mask_str,
        "mask": mask_str,
        "max_turns": int(job["max_turns"]),
        "outcome_status": outcome_status,
        "winner_team": winner_team,
        "winner_player": winner_player,
        "victory_id": int(vic_id),
        "victory_type": vic_label,
        "victory_source": victory_source,
        "nn_won_true_vic": nn_won_true_vic,
        "nn_won_vts": nn_won_vts,
        "nn_won_score": nn_won_score,
        "vts_valid": vts_valid,
        "vts_winner_pid": int(vts_winner_pid),
        "score_winner_pid": int(score_winner_pid),
        "true_victory_winner_pid": int(true_victory_winner_pid),
        "end_turn": end_turn,
        "wall_sec": round(float(wall_sec), 3),
        "rc": int(rc),
        "error": "",
        "c100_nn": round(c100_nn, 3),
        "c100_opp": round(c100_opp, 3),
        "w100_nn": round(w100_nn, 3),
        "w100_opp": round(w100_opp, 3),
        "p100_nn": round(p100_nn, 3),
        "p100_opp": round(p100_opp, 3),
        "won_nn": round(won_nn, 3),
        "won_opp": round(won_opp, 3),
        "nn_caps": int(nn_caps),
        "nn_lost": int(nn_lost),
    }


# ---------------------------------------------------------------------------
# Per-VM Shard Execution (Pure Stdlib, /dev/shm + libmimalloc.so.2)
# ---------------------------------------------------------------------------
def _prepare_subprocess_env(base_env: Mapping[str, str], job_env: Mapping[str, Any]) -> Dict[str, str]:
    """Overlay clean job `CIV5_*` vars onto a `CIV5_*`-stripped base environment."""
    env = dict(base_env)
    for k, v in job_env.items():
        sval = str(v)
        if k == "CIV5_NN_WEIGHTS":
            env[k] = _expand_path(sval)
        elif k == "CIV5_TACTICAL_NN_WEIGHTS":
            env[k] = _resolve_worker_spec_path(sval, "tact")
        elif k == "CIV5_DIPLO_NN_WEIGHTS":
            env[k] = _resolve_worker_spec_path(sval, "diplo")
        elif k in ("CIV5_CIVICS_NN_WEIGHTS", "CIV5_CIVICS_WEIGHTS"):
            env[k] = _resolve_worker_spec_path(sval, "civics")
        elif k == "CIV5_CS_NN_WEIGHTS":
            env[k] = _resolve_worker_spec_path(sval, "cs")
        elif k == "CIV5_BARB_NN_WEIGHTS":
            env[k] = _resolve_worker_spec_path(sval, "barb")
        elif k == "CIV5_ECON_NN_WEIGHTS":
            env[k] = _resolve_worker_spec_path(sval, "econ")
        else:
            env[k] = sval
    return env


def run_shard(
    *,
    all_jobs: Sequence[Dict[str, Any]],
    shard_idx: int,
    num_shards: int,
    suite: str,
    blocks: Sequence[BlockSpec],
    arm_a: ArmSpec,
    arm_b: ArmSpec,
    binary: str,
    db_path: str,
    workers: int,
    shm_root: Optional[Path],
    game_cwd: Optional[str],
    timeout: int,
    out_json: Path,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute shard `shard_idx` of `num_shards` in parallel and write one record per job."""
    if not (0 <= int(shard_idx) < int(num_shards)):
        raise ValueError(f"shard_idx={shard_idx} out of range for num_shards={num_shards}")

    shards = lpt_shard_jobs(all_jobs, num_shards)
    shard_jobs = shards[int(shard_idx)]

    auto_shm = False
    if shm_root is None:
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            shm_root = Path(f"/dev/shm/gate1_eval_{os.getpid()}_s{shard_idx}")
        else:
            shm_root = Path(tempfile.mkdtemp(prefix=f"gate1_eval_s{shard_idx}_"))
        auto_shm = True
    shm_root.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    resolved_bin = _expand_path(binary)
    resolved_cwd = _expand_path(game_cwd) if game_cwd else None
    mimalloc_path = DEFAULT_LINUX_MIMALLOC if os.path.exists(DEFAULT_LINUX_MIMALLOC) else None

    # Stage equal.db once into shm_root to eliminate N-way SQLite read contention
    staged_db = db_path
    try:
        src_db = Path(_expand_path(db_path))
        if not src_db.is_absolute() and resolved_cwd:
            src_db = Path(resolved_cwd) / src_db
        if src_db.is_file() and not str(src_db).startswith("/dev/shm/"):
            dst_db = shm_root / src_db.name
            if not dst_db.exists() or dst_db.stat().st_size != src_db.stat().st_size:
                shutil.copy2(src_db, dst_db)
            staged_db = str(dst_db)
    except OSError:
        staged_db = db_path

    # Strip ALL inherited CIV5_* variables from parent shell for leak-free execution
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if mimalloc_path:
        prev_preload = base_env.get("LD_PRELOAD", "")
        base_env["LD_PRELOAD"] = f"{mimalloc_path}:{prev_preload}" if prev_preload else mimalloc_path
        base_env.setdefault("MIMALLOC_ALLOW_LARGE_OS_PAGES", "1")
        base_env.setdefault("MIMALLOC_PURGE_DELAY", "-1")

    def _run_one(job: Dict[str, Any]) -> Dict[str, Any]:
        safe_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", str(job["job_id"]))
        gdir = shm_root / safe_dir
        gdir.mkdir(parents=True, exist_ok=True)
        summary_p = gdir / "summary.csv"
        events_p = gdir / "events.csv"
        stdout_p = gdir / "stdout.txt"
        stderr_p = gdir / "stderr.txt"

        env = _prepare_subprocess_env(base_env, job.get("env") or {})
        cmd = build_civ5_cmd(
            binary=resolved_bin,
            db_path=staged_db,
            map_script=str(job["map_script"]),
            seed=int(job["seed"]),
            max_turns=int(job["max_turns"]),
            summary_path=str(summary_p),
            events_path=str(events_p),
        )
        job_timeout = max(int(timeout), int(int(job["max_turns"]) * 2.5))
        t0 = time.monotonic()
        rc = -1
        err_tail = ""
        try:
            with open(stdout_p, "w", encoding="utf-8") as fout, open(
                stderr_p, "w", encoding="utf-8"
            ) as ferr:
                proc = subprocess.run(
                    cmd,
                    env=env,
                    cwd=resolved_cwd,
                    stdout=fout,
                    stderr=ferr,
                    timeout=job_timeout,
                    check=False,
                )
                rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            rc = 124
            err_tail = f"TIMEOUT after {job_timeout}s"
        except Exception as exc:
            rc = -2
            err_tail = str(exc)

        dt = time.monotonic() - t0
        if rc != 0 and not err_tail and stderr_p.is_file():
            try:
                err_tail = stderr_p.read_text(encoding="utf-8", errors="replace")[-300:].strip()
            except Exception:
                pass
        rec = parse_terminal_game_record(
            job=job,
            summary_path=summary_p,
            events_path=events_p,
            stdout_path=stdout_p,
            rc=rc,
            wall_sec=dt,
            error=err_tail,
        )
        shutil.rmtree(gdir, ignore_errors=True)
        return rec

    print(
        f"[eval_gate1] suite={suite} shard {shard_idx}/{num_shards}: "
        f"running {len(shard_jobs)}/{len(all_jobs)} games (workers={workers}, mimalloc={mimalloc_path or 'none'})...",
        flush=True,
    )
    records: List[Dict[str, Any]] = []
    status_counts = {s: 0 for s in OUTCOME_STATUSES}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_run_one, j) for j in shard_jobs]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            st = rec["outcome_status"]
            status_counts[st] = status_counts.get(st, 0) + 1
            if done_i % max(1, min(16, len(shard_jobs))) == 0 or done_i == len(shard_jobs):
                print(
                    f"[eval_gate1] shard {shard_idx}: {done_i}/{len(shard_jobs)} "
                    f"(eng={status_counts['engine_victory']}, time={status_counts['time_victory']}, "
                    f"cut={status_counts['external_cutoff']}, miss={status_counts['missing']}, "
                    f"elapsed={time.monotonic() - t_start:.1f}s)",
                    flush=True,
                )

    if auto_shm:
        shutil.rmtree(shm_root, ignore_errors=True)

    # Sort deterministically by job_id
    records.sort(key=lambda r: str(r["job_id"]))
    wall_total = round(time.monotonic() - t_start, 3)

    payload: Dict[str, Any] = {
        "kind": "gate1_shard",
        "schema_version": 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": suite,
        "shard_idx": int(shard_idx),
        "num_shards": int(num_shards),
        "expected_total_jobs": len(all_jobs),
        "scheduled_shard_jobs": len(shard_jobs),
        "counted_shard_jobs": len(records),
        "scheduled_job_ids": [str(j["job_id"]) for j in shard_jobs],
        "arm_a_name": arm_a.name,
        "arm_b_name": arm_b.name,
        "blocks": [b.to_dict() for b in blocks],
        "status_counts": status_counts,
        "wall_sec": wall_total,
        "meta": {
            "binary": binary,
            "db": db_path,
            "game_cwd": game_cwd,
            "workers": int(workers),
            "mimalloc": mimalloc_path or "none",
            **(extra_meta or {}),
        },
        "records": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_json.with_suffix(out_json.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_json)
    print(f"[eval_gate1] shard {shard_idx} wrote {out_json} ({len(records)} records in {wall_total:.1f}s)", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Merge + 100% Accounting Verification + stats_ci Clustered CIs & McNemar
# ---------------------------------------------------------------------------
def _import_stats_ci():
    _ensure_src_on_path()
    from civ_ai.civ5.eval import stats_ci  # noqa: WPS433

    return stats_ci


def _sanitize_json(obj: Any) -> Any:
    """Replace non-finite floats (`nan`/`inf`) with `None` for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _count_statuses(records: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts = {s: 0 for s in OUTCOME_STATUSES}
    for r in records:
        st = str(r.get("outcome_status", "missing"))
        if st not in counts:
            counts["missing"] += 1
        else:
            counts[st] += 1
    return counts


def _count_victories(records: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in records:
        vt = str(r.get("victory_type", "Unknown"))
        out[vt] = out.get(vt, 0) + 1
    return dict(sorted(out.items()))


def _compare_paired_metric(
    *,
    stats_ci: Any,
    recs_a: Sequence[Mapping[str, Any]],
    recs_b: Sequence[Mapping[str, Any]],
    metric_fn: Any,
    cluster_fn: Any,
    n_boot: int,
    alpha: float,
    rng_seed: int,
) -> Dict[str, Any]:
    """Compare Arm B vs Arm A on exact matched `(cluster_key, seat_swap)` pairs.

    Preserves deterministic `seat_swap` alignment within every map-seed cluster so
    `stats_ci.paired_delta_bootstrap_ci` computes exact paired McNemar `(n01, n10)`
    and map-seed-clustered bootstrap 95% CIs on `(B - A)`.
    """
    map_a: Dict[Tuple[str, str], float] = {}
    map_b: Dict[Tuple[str, str], float] = {}

    for r in recs_a:
        val = metric_fn(r)
        if val is not None:
            map_a[(cluster_fn(r), str(r["seat_swap"]))] = float(val)
    for r in recs_b:
        val = metric_fn(r)
        if val is not None:
            map_b[(cluster_fn(r), str(r["seat_swap"]))] = float(val)

    # Individual arm clustered CIs (over all valid games for that arm)
    seed_a_all: Dict[str, List[float]] = {}
    for (ck, ss) in sorted(map_a.keys()):
        seed_a_all.setdefault(ck, []).append(map_a[(ck, ss)])
    seed_b_all: Dict[str, List[float]] = {}
    for (ck, ss) in sorted(map_b.keys()):
        seed_b_all.setdefault(ck, []).append(map_b[(ck, ss)])

    ma, lo_a, hi_a, na, sa = stats_ci.clustered_bootstrap_ci(
        seed_a_all, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed
    )
    mb, lo_b, hi_b, nb, sb = stats_ci.clustered_bootstrap_ci(
        seed_b_all, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed
    )

    # Strictly paired (cluster_key, seat_swap) intersection for paired delta + exact McNemar
    shared_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    paired_seed_a: Dict[str, List[float]] = {}
    paired_seed_b: Dict[str, List[float]] = {}
    for ck, ss in shared_keys:
        paired_seed_a.setdefault(ck, []).append(map_a[(ck, ss)])
        paired_seed_b.setdefault(ck, []).append(map_b[(ck, ss)])

    delta_res = stats_ci.paired_delta_bootstrap_ci(
        paired_seed_a,
        paired_seed_b,
        n_boot=n_boot,
        alpha=alpha,
        rng_seed=rng_seed,
    )

    wins_a = int(round(sum(map_a.values()))) if na > 0 else 0
    wins_b = int(round(sum(map_b.values()))) if nb > 0 else 0
    return {
        "arm_a": {
            "mean": ma,
            "ci_lo": lo_a,
            "ci_hi": hi_a,
            "wins": wins_a,
            "n_games": na,
            "n_seeds": sa,
            "formatted": stats_ci.format_metric_ci(ma, lo_a, hi_a, as_pct=True),
        },
        "arm_b": {
            "mean": mb,
            "ci_lo": lo_b,
            "ci_hi": hi_b,
            "wins": wins_b,
            "n_games": nb,
            "n_seeds": sb,
            "formatted": stats_ci.format_metric_ci(mb, lo_b, hi_b, as_pct=True),
        },
        "delta_b_minus_a": {
            "mean_a_paired": delta_res["mean_a"],
            "mean_b_paired": delta_res["mean_b"],
            "delta": delta_res["delta"],
            "ci_lo": delta_res["ci_lo"],
            "ci_hi": delta_res["ci_hi"],
            "n_seeds": delta_res["n_seeds"],
            "n_pairs": delta_res["n_pairs"],
            "n01": delta_res["n01"],
            "n10": delta_res["n10"],
            "mcnemar_p": delta_res["mcnemar_p"],
            "significant_ci": delta_res["significant"],
            "significant_mcnemar": (
                bool(delta_res["mcnemar_p"] is not None and delta_res["mcnemar_p"] < alpha)
            ),
            "formatted": stats_ci.format_metric_ci(
                delta_res["delta"],
                delta_res["ci_lo"],
                delta_res["ci_hi"],
                as_pct=True,
                signed=True,
            ),
        },
    }


def _summarize_group(
    *,
    stats_ci: Any,
    recs_a: Sequence[Mapping[str, Any]],
    recs_b: Sequence[Mapping[str, Any]],
    cluster_fn: Any,
    expected_per_arm: int,
    n_boot: int,
    alpha: float,
    rng_seed: int,
) -> Dict[str, Any]:
    """Summarize accounting + paired metrics (TrueVic%, VTS%, Score%, CondTrueVic%) for one group."""
    st_a = _count_statuses(recs_a)
    st_b = _count_statuses(recs_b)
    st_tot = {k: st_a[k] + st_b[k] for k in OUTCOME_STATUSES}

    def _tv_uncond(r: Mapping[str, Any]) -> Optional[float]:
        if r.get("outcome_status") == "missing":
            return None
        return 1.0 if bool(r.get("nn_won_true_vic")) else 0.0

    def _tv_cond(r: Mapping[str, Any]) -> Optional[float]:
        if r.get("outcome_status") != "engine_victory":
            return None
        return 1.0 if bool(r.get("nn_won_true_vic")) else 0.0

    def _vts_val(r: Mapping[str, Any]) -> Optional[float]:
        if r.get("outcome_status") == "missing" or r.get("nn_won_vts") is None:
            return None
        return 1.0 if bool(r.get("nn_won_vts")) else 0.0

    def _score_val(r: Mapping[str, Any]) -> Optional[float]:
        if r.get("outcome_status") == "missing" or r.get("nn_won_score") is None:
            return None
        return 1.0 if bool(r.get("nn_won_score")) else 0.0

    valid_a = [r for r in recs_a if r.get("outcome_status") != "missing"]
    valid_b = [r for r in recs_b if r.get("outcome_status") != "missing"]

    def _mean_field(rows: Sequence[Mapping[str, Any]], key: str) -> float:
        return round(sum(float(r.get(key, 0.0)) for r in rows) / len(rows), 2) if rows else 0.0

    return {
        "accounting": {
            "scheduled_per_arm": int(expected_per_arm),
            "scheduled_total": int(2 * expected_per_arm),
            "counted_a": len(recs_a),
            "counted_b": len(recs_b),
            "counted_total": len(recs_a) + len(recs_b),
            "exact_match": (len(recs_a) == expected_per_arm and len(recs_b) == expected_per_arm),
            "status_a": st_a,
            "status_b": st_b,
            "status_total": st_tot,
        },
        "metrics": {
            "true_victory": _compare_paired_metric(
                stats_ci=stats_ci,
                recs_a=recs_a,
                recs_b=recs_b,
                metric_fn=_tv_uncond,
                cluster_fn=cluster_fn,
                n_boot=n_boot,
                alpha=alpha,
                rng_seed=rng_seed,
            ),
            "true_victory_conditional": _compare_paired_metric(
                stats_ci=stats_ci,
                recs_a=recs_a,
                recs_b=recs_b,
                metric_fn=_tv_cond,
                cluster_fn=cluster_fn,
                n_boot=n_boot,
                alpha=alpha,
                rng_seed=rng_seed,
            ),
            "vts": _compare_paired_metric(
                stats_ci=stats_ci,
                recs_a=recs_a,
                recs_b=recs_b,
                metric_fn=_vts_val,
                cluster_fn=cluster_fn,
                n_boot=n_boot,
                alpha=alpha,
                rng_seed=rng_seed,
            ),
            "score": _compare_paired_metric(
                stats_ci=stats_ci,
                recs_a=recs_a,
                recs_b=recs_b,
                metric_fn=_score_val,
                cluster_fn=cluster_fn,
                n_boot=n_boot,
                alpha=alpha,
                rng_seed=rng_seed,
            ),
        },
        "victory_breakdown_a": _count_victories(recs_a),
        "victory_breakdown_b": _count_victories(recs_b),
        "diagnostics": {
            "mean_end_turn_a": _mean_field(valid_a, "end_turn"),
            "mean_end_turn_b": _mean_field(valid_b, "end_turn"),
            "mean_wall_sec_a": _mean_field(valid_a, "wall_sec"),
            "mean_wall_sec_b": _mean_field(valid_b, "wall_sec"),
            "c100_a": _mean_field(valid_a, "c100_nn"),
            "c100_b": _mean_field(valid_b, "c100_nn"),
            "w100_a": _mean_field(valid_a, "w100_nn"),
            "w100_b": _mean_field(valid_b, "w100_nn"),
            "p100_a": _mean_field(valid_a, "p100_nn"),
            "p100_b": _mean_field(valid_b, "p100_nn"),
            "won_a": _mean_field(valid_a, "won_nn"),
            "won_b": _mean_field(valid_b, "won_nn"),
            "caps_a": _mean_field(valid_a, "nn_caps"),
            "caps_b": _mean_field(valid_b, "nn_caps"),
            "lost_a": _mean_field(valid_a, "nn_lost"),
            "lost_b": _mean_field(valid_b, "nn_lost"),
        },
    }


def merge_shard_payloads(
    payloads: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Merge shard JSON payloads, verify 100% scheduled == counted, and run stats_ci."""
    if not payloads:
        raise ValueError("No shard payloads provided to merge")
    stats_ci = _import_stats_ci()

    first = payloads[0]
    suite = str(first.get("suite", "unknown"))
    num_shards = int(first.get("num_shards", len(payloads)))
    expected_total_jobs = int(first.get("expected_total_jobs", 0))
    arm_a_name = str(first.get("arm_a_name", "ArmA"))
    arm_b_name = str(first.get("arm_b_name", "ArmB"))
    raw_blocks = list(first.get("blocks") or [])

    seen_shards: set = set()
    scheduled_ids: set = set()
    records_by_id: Dict[str, Dict[str, Any]] = {}
    duplicate_job_ids: List[str] = []

    for p in payloads:
        if str(p.get("suite", suite)) != suite:
            raise ValueError(f"Mixed suites in merge dir: {suite!r} vs {p.get('suite')!r}")
        if int(p.get("num_shards", num_shards)) != num_shards:
            raise ValueError(
                f"Mismatched num_shards in merge dir: {num_shards} vs {p.get('num_shards')}"
            )
        seen_shards.add(int(p.get("shard_idx", -1)))
        for jid in p.get("scheduled_job_ids") or []:
            scheduled_ids.add(str(jid))
        for rec in p.get("records") or []:
            jid = str(rec["job_id"])
            if jid in records_by_id:
                duplicate_job_ids.append(jid)
                # Prefer non-missing record if a shard was retried
                if (
                    records_by_id[jid].get("outcome_status") == "missing"
                    and rec.get("outcome_status") != "missing"
                ):
                    records_by_id[jid] = dict(rec)
            else:
                records_by_id[jid] = dict(rec)

    missing_shards = sorted(set(range(num_shards)) - seen_shards)
    all_records = [records_by_id[k] for k in sorted(records_by_id.keys())]
    unaccounted_scheduled_ids = sorted(scheduled_ids - set(records_by_id.keys()))

    # Derive expected block order
    block_order: List[Dict[str, Any]] = []
    if raw_blocks:
        block_order = raw_blocks
    else:
        seen_b: Dict[str, Dict[str, Any]] = {}
        for r in all_records:
            bn = str(r["block"])
            if bn not in seen_b:
                seen_b[bn] = {
                    "name": bn,
                    "tier": str(r.get("tier", "primary")),
                    "mode": str(r.get("mode", "solo1v5")),
                    "max_turns": int(r.get("max_turns", 0)),
                    "games_per_arm": 0,
                }
        for bn, meta_b in seen_b.items():
            cnt_a = sum(1 for r in all_records if r["block"] == bn and r["arm_role"] == "A")
            cnt_b = sum(1 for r in all_records if r["block"] == bn and r["arm_role"] == "B")
            meta_b["games_per_arm"] = max(cnt_a, cnt_b)
        block_order = list(seen_b.values())

    if expected_total_jobs <= 0:
        expected_total_jobs = sum(int(b.get("games_per_arm", 0)) * 2 for b in block_order)

    # Group records per block & arm
    blocks_out: Dict[str, Any] = {}
    for bmeta in block_order:
        bname = str(bmeta["name"])
        g_per_arm = int(bmeta.get("games_per_arm", 0))
        recs_a = [r for r in all_records if r["block"] == bname and r["arm_role"] == "A"]
        recs_b = [r for r in all_records if r["block"] == bname and r["arm_role"] == "B"]
        blk_summary = _summarize_group(
            stats_ci=stats_ci,
            recs_a=recs_a,
            recs_b=recs_b,
            cluster_fn=lambda r: str(r["pair_key"]),
            expected_per_arm=g_per_arm,
            n_boot=n_boot,
            alpha=alpha,
            rng_seed=rng_seed,
        )
        blk_summary["meta"] = dict(bmeta)
        blocks_out[bname] = blk_summary

    # Pooled summaries (PRIMARY, SECONDARY, SECONDARY_T420, SECONDARY_T200, OVERALL)
    def _pooled_subset(label: str, predicate: Any) -> Optional[Dict[str, Any]]:
        sub_blocks = [b for b in block_order if predicate(b)]
        if not sub_blocks:
            return None
        bnames = {str(b["name"]) for b in sub_blocks}
        exp_arm = sum(int(b.get("games_per_arm", 0)) for b in sub_blocks)
        recs_a = [r for r in all_records if r["block"] in bnames and r["arm_role"] == "A"]
        recs_b = [r for r in all_records if r["block"] in bnames and r["arm_role"] == "B"]
        return _summarize_group(
            stats_ci=stats_ci,
            recs_a=recs_a,
            recs_b=recs_b,
            cluster_fn=lambda r: f"{r['block']}__{r['pair_key']}",
            expected_per_arm=exp_arm,
            n_boot=n_boot,
            alpha=alpha,
            rng_seed=rng_seed,
        )

    pooled_out: Dict[str, Any] = {}
    for pname, pred in (
        ("PRIMARY", lambda b: str(b.get("tier")) == "primary"),
        ("SECONDARY", lambda b: str(b.get("tier")) == "secondary"),
        ("SECONDARY_T420", lambda b: str(b.get("tier")) == "secondary" and int(b.get("max_turns", 0)) == 420),
        ("SECONDARY_T200", lambda b: str(b.get("tier")) == "secondary" and int(b.get("max_turns", 0)) == 200),
        ("OVERALL", lambda _b: True),
    ):
        res = _pooled_subset(pname, pred)
        if res is not None:
            pooled_out[pname] = res

    grand_status = _count_statuses(all_records)
    all_blocks_match = all(b["accounting"]["exact_match"] for b in blocks_out.values())
    accounting_100pct = (
        len(missing_shards) == 0
        and len(unaccounted_scheduled_ids) == 0
        and len(all_records) == expected_total_jobs
        and sum(grand_status.values()) == expected_total_jobs
        and all_blocks_match
    )

    report: Dict[str, Any] = {
        "kind": "gate1_merged_report",
        "schema_version": 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": suite,
        "arm_a_name": arm_a_name,
        "arm_b_name": arm_b_name,
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "rng_seed": int(rng_seed),
        "accounting": {
            "num_shards_expected": num_shards,
            "num_shards_loaded": len(seen_shards),
            "missing_shards": missing_shards,
            "scheduled_total": expected_total_jobs,
            "counted_total": len(all_records),
            "duplicate_job_ids": sorted(set(duplicate_job_ids)),
            "unaccounted_job_ids": unaccounted_scheduled_ids,
            "status_counts": grand_status,
            "accounting_100pct": bool(accounting_100pct),
            "zero_missing": bool(grand_status["missing"] == 0),
        },
        "blocks": blocks_out,
        "pooled": pooled_out,
    }
    return _sanitize_json(report)


def load_and_merge_dir(
    merge_dir: Path,
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Load all shard JSON files from `merge_dir` and produce the certified merge report."""
    if not merge_dir.is_dir():
        raise FileNotFoundError(f"--merge-dir does not exist: {merge_dir}")
    payloads: List[Dict[str, Any]] = []
    for jf in sorted(merge_dir.glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("kind") == "gate1_shard":
            payloads.append(data)
    if not payloads:
        raise ValueError(f"No shard JSON files (kind=='gate1_shard') found in {merge_dir}")
    return merge_shard_payloads(payloads, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed)


def _fmt_p(p: Optional[float]) -> str:
    if p is None or not math.isfinite(float(p)):
        return "n/a"
    pf = float(p)
    if pf < 0.0001:
        return f"{pf:.2e}"
    return f"{pf:.4f}"


def render_merge_report(report: Mapping[str, Any]) -> str:
    """Render concise Markdown report: 100% Accounting + Paired CIs + Exact McNemar."""
    acc = report["accounting"]
    sc = acc["status_counts"]
    arm_a = report.get("arm_a_name", "ArmA")
    arm_b = report.get("arm_b_name", "ArmB")
    status_badge = "PASS (100% scheduled == counted)" if acc["accounting_100pct"] else "FAIL (ACCOUNTING MISMATCH)"
    miss_note = "0 missing" if acc["zero_missing"] else f"WARNING: {sc['missing']} missing/crashed games"

    lines: List[str] = [
        f"# Gate 1 Certified Paired Evaluation Report — `{report.get('suite', '')}`",
        "",
        f"- **Comparison:** `{arm_b}` (Arm B) vs `{arm_a}` (Arm A)",
        f"- **Generated:** {report.get('timestamp', '')}",
        f"- **Accounting:** **{status_badge}** — `{acc['counted_total']}/{acc['scheduled_total']}` games "
        f"across `{acc['num_shards_loaded']}/{acc['num_shards_expected']}` shards ({miss_note})",
        f"- **Terminal Breakdown:** `engine_victory={sc['engine_victory']}` | "
        f"`time_victory={sc['time_victory']}` | `external_cutoff={sc['external_cutoff']}` | `missing={sc['missing']}`",
        f"- **Stats:** {report.get('n_boot', 5000)} map-seed clustered bootstrap reps (alpha={report.get('alpha', 0.05)}), "
        "exact two-sided McNemar test on matched `(map, seed, seat_swap)` pairs.",
        "",
        "## 1. 100% Accounting Verification (Per Block)",
        "",
        "| Block | Tier | Sched | Counted | EngVic (A/B) | TimeVic (A/B) | ExtCut (A/B) | Missing (A/B) | Check |",
        "| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for bname, bdata in report.get("blocks", {}).items():
        ba = bdata["accounting"]
        sa = ba["status_a"]
        sb = ba["status_b"]
        tier = str((bdata.get("meta") or {}).get("tier", "")).upper()
        chk = "OK" if ba["exact_match"] else "MISMATCH"
        lines.append(
            f"| `{bname}` | {tier} | {ba['scheduled_total']} | {ba['counted_total']} | "
            f"{sa['engine_victory'] + sb['engine_victory']} ({sa['engine_victory']}/{sb['engine_victory']}) | "
            f"{sa['time_victory'] + sb['time_victory']} ({sa['time_victory']}/{sb['time_victory']}) | "
            f"{sa['external_cutoff'] + sb['external_cutoff']} ({sa['external_cutoff']}/{sb['external_cutoff']}) | "
            f"{sa['missing'] + sb['missing']} ({sa['missing']}/{sb['missing']}) | {chk} |"
        )
    lines.append(
        f"| **TOTAL** | ALL | **{acc['scheduled_total']}** | **{acc['counted_total']}** | "
        f"**{sc['engine_victory']}** | **{sc['time_victory']}** | **{sc['external_cutoff']}** | "
        f"**{sc['missing']}** | **{'OK' if acc['accounting_100pct'] else 'FAIL'}** |"
    )

    lines += [
        "",
        f"## 2. Paired Comparison: `{arm_b}` (B) vs `{arm_a}` (A) — Clustered 95% CIs & Exact McNemar",
        "",
        f"| Block / Pool | Metric | {arm_a} [95% CI] | {arm_b} [95% CI] | Delta (B-A) [95% CI] | Pairs (n01/n10) | McNemar p | Sig |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | ---: | :---: |",
    ]

    def _append_metric_rows(label: str, group: Mapping[str, Any]) -> None:
        m = group["metrics"]
        for m_label, m_key in (
            ("TrueVic%", "true_victory"),
            ("VTS%", "vts"),
            ("Score%", "score"),
        ):
            blk = m[m_key]
            d = blk["delta_b_minus_a"]
            sig_flags: List[str] = []
            if d.get("significant_ci"):
                sig_flags.append("CI*")
            if d.get("significant_mcnemar"):
                sig_flags.append("p*")
            sig_s = "+".join(sig_flags) if sig_flags else "-"
            lines.append(
                f"| `{label}` | {m_label} | {blk['arm_a']['formatted']} | {blk['arm_b']['formatted']} | "
                f"{d['formatted']} | {d['n_pairs']} ({d['n01']}/{d['n10']}) | {_fmt_p(d['mcnemar_p'])} | {sig_s} |"
            )

    for bname, bdata in report.get("blocks", {}).items():
        _append_metric_rows(bname, bdata)
    for pname in ("PRIMARY", "SECONDARY", "SECONDARY_T420", "SECONDARY_T200", "OVERALL"):
        if pname in report.get("pooled", {}):
            _append_metric_rows(f"POOL:{pname}", report["pooled"][pname])

    lines += [
        "",
        "## 3. Conditional True Victory% & Victory Type Breakdown",
        "",
        f"| Block | EngVic (A/B) | Cond TrueVic% {arm_a} | Cond TrueVic% {arm_b} | EndTurn (A/B) | Victory Types ({arm_a} // {arm_b}) |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for bname, bdata in report.get("blocks", {}).items():
        ba = bdata["accounting"]
        tc = bdata["metrics"]["true_victory_conditional"]
        diag = bdata.get("diagnostics") or {}
        va = ", ".join(f"{k}:{v}" for k, v in sorted((bdata.get("victory_breakdown_a") or {}).items())) or "-"
        vb = ", ".join(f"{k}:{v}" for k, v in sorted((bdata.get("victory_breakdown_b") or {}).items())) or "-"
        lines.append(
            f"| `{bname}` | {ba['status_a']['engine_victory']}/{ba['status_b']['engine_victory']} | "
            f"{tc['arm_a']['formatted']} | {tc['arm_b']['formatted']} | "
            f"{diag.get('mean_end_turn_a', 0.0):.0f}/{diag.get('mean_end_turn_b', 0.0):.0f} | "
            f"{va} // {vb} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dry-Run Self-Verification (Zero Binary Execution, Strict Invariant Checks)
# ---------------------------------------------------------------------------
def verify_jobs_invariants(
    jobs: Sequence[Dict[str, Any]],
    *,
    suite: str,
    blocks: Sequence[BlockSpec],
    arm_a: ArmSpec,
    arm_b: ArmSpec,
) -> None:
    """Assert all scientific, symmetry, and leak-free invariants on scheduled jobs."""
    expected_total = sum(b.expected_total_games for b in blocks)
    assert len(jobs) == expected_total, f"Job count mismatch: {len(jobs)} != {expected_total}"

    seen_ids: set = set()
    by_block_arm: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    seeds_by_block: Dict[str, set] = {}

    for j in jobs:
        jid = j["job_id"]
        assert jid not in seen_ids, f"Duplicate job_id: {jid}"
        seen_ids.add(jid)
        by_block_arm.setdefault((j["block"], j["arm_role"]), []).append(j)
        seeds_by_block.setdefault(j["block"], set()).add((j["map_script"], j["seed"]))

        env = j["env"]
        assert env["CIV5_NN_MODE"] == "greedy"
        assert env["CIV5_NN_TEMP"] == "0.0"
        assert env["CIV5_NN_MASK"] == j["nn_mask"]
        assert env["CIV5_VARIANT_MASK"] == j["nn_mask"]
        assert env["CIV5_WAR_BRIBE_NN_ENABLE"] == "0", f"CIV5_WAR_BRIBE_NN_ENABLE must be 0 in {jid}"
        assert env["CIV5_NN_CITY_FOCUS_ENABLE"] == "0", f"CIV5_NN_CITY_FOCUS_ENABLE must be 0 in {jid}"
        exp_fix = "1" if int(arm_a.w11_econ_fixes if j["arm_role"] == "A" else arm_b.w11_econ_fixes) else "0"
        assert env["CIV5_W11_ECON_FIXES"] == exp_fix, f"CIV5_W11_ECON_FIXES mismatch in {jid}"

        # Strict handicap hygiene
        if j["handicap_pct"] > 0:
            assert env["CIV5_NN_OPPONENT_HANDICAP"] == j["opp_handicap"]
            assert env["CIV5_NN_OPPONENT_HANDICAP_PCT"] == "100"
        else:
            assert "CIV5_NN_OPPONENT_HANDICAP" not in env, f"Fair job must UNSET CIV5_NN_OPPONENT_HANDICAP: {jid}"
            assert "CIV5_NN_OPPONENT_HANDICAP_PCT" not in env, f"Fair job must UNSET CIV5_NN_OPPONENT_HANDICAP_PCT: {jid}"

        # CLI must always pass HANDICAP_PRINCE
        cmd = build_civ5_cmd(
            binary="civ5-headless",
            db_path=DEFAULT_DB,
            map_script=j["map_script"],
            seed=j["seed"],
            max_turns=j["max_turns"],
            summary_path="summary.csv",
            events_path="events.csv",
        )
        h_idx = cmd.index("--handicap")
        assert cmd[h_idx + 1] == "HANDICAP_PRINCE"

    # Check exact pairing between Arm A and Arm B in every block, and zero cross-block seed overlap
    all_block_seeds: set = set()
    for blk in blocks:
        ja = by_block_arm.get((blk.name, "A"), [])
        jb = by_block_arm.get((blk.name, "B"), [])
        assert len(ja) == blk.games_per_arm, f"{blk.name} Arm A: {len(ja)} != {blk.games_per_arm}"
        assert len(jb) == blk.games_per_arm, f"{blk.name} Arm B: {len(jb)} != {blk.games_per_arm}"
        keys_a = [(j["map_script"], j["seed"], j["seat_swap"], j["nn_mask"]) for j in ja]
        keys_b = [(j["map_script"], j["seed"], j["seat_swap"], j["nn_mask"]) for j in jb]
        assert keys_a == keys_b, f"Arm A/B seed-seat mismatch in {blk.name}"
        if blk.mode == "solo1v5":
            # Verify all 6 seats appear equally often
            seat_counts: Dict[str, int] = {}
            for j in ja:
                seat_counts[j["seat_swap"]] = seat_counts.get(j["seat_swap"], 0) + 1
            assert len(seat_counts) == DEFAULT_PLAYERS
            assert len(set(seat_counts.values())) == 1, f"Unbalanced solo seats in {blk.name}: {seat_counts}"

        b_seeds = seeds_by_block[blk.name]
        assert all_block_seeds.isdisjoint(b_seeds), f"Cross-block seed overlap in {blk.name}"
        all_block_seeds |= b_seeds


def run_dry_run(
    *,
    suite: str,
    blocks: Sequence[BlockSpec],
    arm_a: ArmSpec,
    arm_b: ArmSpec,
    binary: str,
    db_path: str,
    seed0: int,
    seed_offset: Optional[int],
    num_shards: int,
) -> int:
    jobs = build_suite_jobs(
        suite=suite,
        blocks=blocks,
        arm_a=arm_a,
        arm_b=arm_b,
        seed0=seed0,
        seed_offset=seed_offset,
    )
    verify_jobs_invariants(jobs, suite=suite, blocks=blocks, arm_a=arm_a, arm_b=arm_b)

    n_shards = max(1, int(num_shards))
    shards = lpt_shard_jobs(jobs, n_shards)
    assert sum(len(s) for s in shards) == len(jobs)

    # Verify T420 strictly scheduled before T200 inside every shard
    for si, sj in enumerate(shards):
        seen_t200 = False
        for j in sj:
            if int(j["max_turns"]) <= 200:
                seen_t200 = True
            elif seen_t200 and int(j["max_turns"]) >= 420:
                raise AssertionError(f"Shard {si} scheduled T420 after T200!")

    print("=" * 88)
    print(f"GATE 1 CERTIFIED EVALUATOR — DRY-RUN VERIFICATION (suite={suite})")
    print("=" * 88)
    print(f"Binary       : {binary}")
    print(f"DB           : {db_path}")
    print(f"Base Seed    : {suite_base_seed(suite, seed0=seed0, seed_offset=seed_offset)}")
    print(f"Arm A        : {arm_a.name} | major={arm_a.major} | econ_fixes={arm_a.w11_econ_fixes}")
    print(f"Arm B        : {arm_b.name} | major={arm_b.major} | econ_fixes={arm_b.w11_econ_fixes}")
    print(f"Blocks       : {len(blocks)} | Total Scheduled Games: {len(jobs)}")
    print()
    print("| Block | Tier | Mode | Turns | Games/Arm | Total | Opponent | Masks |")
    print("| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
    for blk in blocks:
        opp = f"{blk.opp_handicap}:{blk.handicap_pct}%" if blk.opp_handicap else "Fair (UNSET opp handicap)"
        mlbl = "0x01..0x20 (rotating)" if blk.mode == "solo1v5" else f"{EVEN_MASK} / {ODD_MASK}"
        print(
            f"| `{blk.name}` | {blk.tier.upper()} | {blk.mode} | {blk.max_turns} | "
            f"{blk.games_per_arm} | {blk.expected_total_games} | {opp} | {mlbl} |"
        )
    print()
    print(f"LPT Shard Balance ({n_shards} shards, T420 first):")
    for si, sj in enumerate(shards):
        t420 = sum(1 for j in sj if int(j["max_turns"]) == 420)
        t200 = sum(1 for j in sj if int(j["max_turns"]) == 200)
        cost = sum(float(j["est_cost"]) for j in sj)
        print(f"  - shard {si}: {len(sj)} games (T420={t420}, T200={t200}), est_cost={cost:.0f}")
    print()

    # Sample canonical CLI & env vars
    print("Sample Canonical CLI & CIV5_* Env Vars (first Fair + first Handicapped job per Arm):")
    shown: set = set()
    for j in jobs:
        tag = (j["arm_role"], "handicap" if j["handicap_pct"] > 0 else "fair")
        if tag in shown:
            continue
        shown.add(tag)
        cmd = build_civ5_cmd(
            binary=binary,
            db_path=db_path,
            map_script=j["map_script"],
            seed=j["seed"],
            max_turns=j["max_turns"],
            summary_path=f"/dev/shm/gate1/{j['job_id']}/summary.csv",
            events_path=f"/dev/shm/gate1/{j['job_id']}/events.csv",
        )
        print(f"\n  [{j['block']} | Arm {j['arm_role']}={j['arm_name']} | {tag[1]}]")
        print(f"    CMD: {' '.join(shlex.quote(c) for c in cmd)}")
        for k in sorted(j["env"].keys()):
            print(f"    ENV: {k}={j['env'][k]}")

    # In-memory synthetic shard merge + stats_ci smoke check
    synth_payloads: List[Dict[str, Any]] = []
    for si, sj in enumerate(shards):
        recs: List[Dict[str, Any]] = []
        for idx, j in enumerate(sj):
            mask_int = int(j["nn_mask"], 0)
            nn_pids = [p for p in range(DEFAULT_PLAYERS) if (mask_int >> p) & 1]
            opp_pids = [p for p in range(DEFAULT_PLAYERS) if not ((mask_int >> p) & 1)]
            is_b = j["arm_role"] == "B"
            h_val = (int(j["seed"]) + idx) % 10
            if int(j["max_turns"]) >= 420 and h_val < 7:
                status = "engine_victory"
                nn_win = (h_val < 5) if is_b else (h_val < 3)
                wp = nn_pids[0] if nn_win else opp_pids[0]
                vid = 1 if (h_val % 2 == 0) else 2
                vtype = VICTORY_ID_MAP[vid]
                tv_w = nn_win
                vts_w = nn_win
                sc_w = nn_win
                et = int(j["max_turns"]) - 35
            elif int(j["max_turns"]) >= 420 and h_val == 7:
                status = "time_victory"
                wp = nn_pids[0] if is_b else opp_pids[0]
                vid = 0
                vtype = "Time"
                tv_w = False
                vts_w = is_b
                sc_w = is_b
                et = int(j["max_turns"])
            else:
                status = "external_cutoff"
                wp = -1
                vid = -1
                vtype = "ExternalCutoff"
                tv_w = False
                vts_w = (h_val % 3 != 0) if is_b else (h_val % 2 == 0)
                sc_w = vts_w
                et = int(j["max_turns"])
            recs.append(
                {
                    "job_id": j["job_id"],
                    "suite": j["suite"],
                    "block": j["block"],
                    "tier": j["tier"],
                    "mode": j["mode"],
                    "arm_role": j["arm_role"],
                    "arm_name": j["arm_name"],
                    "map_label": j["map_label"],
                    "map_script": j["map_script"],
                    "seed": j["seed"],
                    "pair_key": j["pair_key"],
                    "seat_swap": j["seat_swap"],
                    "nn_mask": j["nn_mask"],
                    "mask": j["nn_mask"],
                    "max_turns": j["max_turns"],
                    "outcome_status": status,
                    "winner_team": wp,
                    "winner_player": wp,
                    "victory_id": vid,
                    "victory_type": vtype,
                    "victory_source": "events.csv" if status != "external_cutoff" else "none",
                    "nn_won_true_vic": tv_w,
                    "nn_won_vts": vts_w,
                    "nn_won_score": sc_w,
                    "vts_valid": True,
                    "vts_winner_pid": nn_pids[0] if vts_w else opp_pids[0],
                    "score_winner_pid": nn_pids[0] if sc_w else opp_pids[0],
                    "true_victory_winner_pid": wp if status == "engine_victory" else -1,
                    "end_turn": et,
                    "wall_sec": 1.25,
                    "rc": 0,
                    "error": "",
                    "c100_nn": 3.5,
                    "c100_opp": 3.4,
                    "w100_nn": 2.0,
                    "w100_opp": 2.2,
                    "p100_nn": 32.0,
                    "p100_opp": 30.0,
                    "won_nn": 1.5,
                    "won_opp": 1.2,
                    "nn_caps": 1,
                    "nn_lost": 0,
                }
            )
        synth_payloads.append(
            {
                "kind": "gate1_shard",
                "suite": suite,
                "shard_idx": si,
                "num_shards": n_shards,
                "expected_total_jobs": len(jobs),
                "scheduled_shard_jobs": len(sj),
                "counted_shard_jobs": len(recs),
                "scheduled_job_ids": [j["job_id"] for j in sj],
                "arm_a_name": arm_a.name,
                "arm_b_name": arm_b.name,
                "blocks": [b.to_dict() for b in blocks],
                "records": recs,
            }
        )

    merged = merge_shard_payloads(synth_payloads, n_boot=300, alpha=0.05, rng_seed=42)
    assert merged["accounting"]["accounting_100pct"] is True
    assert merged["accounting"]["counted_total"] == len(jobs)
    assert json.dumps(merged, allow_nan=False)
    md = render_merge_report(merged)
    print("\n" + "-" * 88)
    print("Synthetic Multi-Shard Merge + stats_ci Clustered CI / McNemar Smoke Check: PASS")
    print("-" * 88)
    print(md)
    print("[dry-run] ALL CHECKS PASSED (0 games executed).")
    return 0


# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------
def _select_blocks(suite: str, blocks_arg: str) -> List[BlockSpec]:
    all_blks = SUITE_BLOCKS[suite]
    if not blocks_arg.strip():
        return list(all_blks)
    wanted = [s.strip() for s in blocks_arg.split(",") if s.strip()]
    by_name = {b.name: b for b in all_blks}
    unknown = [s for s in wanted if s not in by_name]
    if unknown:
        raise SystemExit(
            f"ERROR: unknown block(s) {unknown} for suite={suite}; valid: {', '.join(by_name.keys())}"
        )
    return [by_name[s] for s in wanted]


def _build_arms_from_args(args: argparse.Namespace) -> Tuple[ArmSpec, ArmSpec]:
    suite = args.suite

    def _pick(arm_val: Optional[str], shared_val: Optional[str]) -> Optional[str]:
        return arm_val if arm_val is not None else shared_val

    if suite == "gate1a":
        a_name = args.arm_a_name or "M10"
        b_name = args.arm_b_name or "M11"
        a_major = args.arm_a_major or args.m10_major or args.major or "~/civ5-work/eval_gate1/m10/policy_major_ema.cvnn"
        b_major = args.arm_b_major or args.m11_major or args.major or "~/civ5-work/eval_gate1/m11/policy_major_ema.cvnn"
        a_spec = args.arm_a_spec_dir if args.arm_a_spec_dir is not None else (args.m10_spec_dir if args.m10_spec_dir is not None else (args.spec_dir or "~/civ5-work/eval_gate1/m10/spec"))
        b_spec = args.arm_b_spec_dir if args.arm_b_spec_dir is not None else (args.m11_spec_dir if args.m11_spec_dir is not None else (args.spec_dir or "~/civ5-work/eval_gate1/m11/spec"))
        a_fix = 0 if args.arm_a_econ_fixes is None else int(args.arm_a_econ_fixes)
        b_fix = 0 if args.arm_b_econ_fixes is None else int(args.arm_b_econ_fixes)
    elif suite == "gate1b":
        a_name = args.arm_a_name or "M11_fix0"
        b_name = args.arm_b_name or "M11_fix1"
        shared_m11 = args.m11_major or args.major or "~/civ5-work/eval_gate1/m11/policy_major_ema.cvnn"
        shared_spec = args.m11_spec_dir if args.m11_spec_dir is not None else (args.spec_dir if args.spec_dir is not None else "~/civ5-work/eval_gate1/m11/spec")
        a_major = args.arm_a_major or shared_m11
        b_major = args.arm_b_major or shared_m11
        a_spec = args.arm_a_spec_dir if args.arm_a_spec_dir is not None else shared_spec
        b_spec = args.arm_b_spec_dir if args.arm_b_spec_dir is not None else shared_spec
        a_fix = 0 if args.arm_a_econ_fixes is None else int(args.arm_a_econ_fixes)
        b_fix = 1 if args.arm_b_econ_fixes is None else int(args.arm_b_econ_fixes)
    else:  # exp1_eval
        a_name = args.arm_a_name or "ArmA"
        b_name = args.arm_b_name or "ArmB"
        a_major = args.arm_a_major or args.m10_major or args.major or "~/civ5-work/eval_exp1/arm_a/policy_major_ema.cvnn"
        b_major = args.arm_b_major or args.m11_major or args.major or "~/civ5-work/eval_exp1/arm_b/policy_major_ema.cvnn"
        a_spec = args.arm_a_spec_dir if args.arm_a_spec_dir is not None else (args.spec_dir or "")
        b_spec = args.arm_b_spec_dir if args.arm_b_spec_dir is not None else (args.spec_dir or "")
        a_fix = 0 if args.arm_a_econ_fixes is None else int(args.arm_a_econ_fixes)
        b_fix = 0 if args.arm_b_econ_fixes is None else int(args.arm_b_econ_fixes)

    arm_a = ArmSpec(
        role="A",
        name=a_name,
        major=a_major,
        spec_dir=a_spec,
        w11_econ_fixes=a_fix,
        tact_weights=_pick(args.arm_a_tact_weights, args.tact_weights),
        diplo_weights=_pick(args.arm_a_diplo_weights, args.diplo_weights),
        civics_weights=_pick(args.arm_a_civics_weights, args.civics_weights),
        econ_weights=_pick(args.arm_a_econ_weights, args.econ_weights),
        cs_weights=_pick(args.arm_a_cs_weights, args.cs_weights),
        barb_weights=_pick(args.arm_a_barb_weights, args.barb_weights),
    )
    arm_b = ArmSpec(
        role="B",
        name=b_name,
        major=b_major,
        spec_dir=b_spec,
        w11_econ_fixes=b_fix,
        tact_weights=_pick(args.arm_b_tact_weights, args.tact_weights),
        diplo_weights=_pick(args.arm_b_diplo_weights, args.diplo_weights),
        civics_weights=_pick(args.arm_b_civics_weights, args.civics_weights),
        econ_weights=_pick(args.arm_b_econ_weights, args.econ_weights),
        cs_weights=_pick(args.arm_b_cs_weights, args.cs_weights),
        barb_weights=_pick(args.arm_b_barb_weights, args.barb_weights),
    )
    return arm_a, arm_b


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="eval_gate1_rebaseline.py",
        description="Gate 1 Frozen Re-Baseline, VP-Fix A/B, and Exp1 Paired Multi-VM Evaluator.",
    )
    ap.add_argument(
        "--suite",
        choices=("gate1a", "gate1b", "exp1_eval"),
        default="gate1a",
        help="Evaluation suite: gate1a (648g M10 vs M11), gate1b (432g M11 fix=0 vs fix=1), exp1_eval (648g offset=50000).",
    )
    ap.add_argument(
        "--blocks",
        type=str,
        default="",
        help="Optional comma-separated subset of block names to run.",
    )
    ap.add_argument(
        "--binary",
        type=str,
        default=None,
        help="Path to civ5-headless binary (defaults to clean for gate1a, w11 for gate1b/exp1_eval).",
    )
    ap.add_argument("--db", type=str, default=DEFAULT_DB, help=f"Path to equal.db (default: {DEFAULT_DB}).")
    ap.add_argument("--game-cwd", type=str, default=DEFAULT_GAME_CWD, help=f"Working dir for civ5-headless (default: {DEFAULT_GAME_CWD}).")
    ap.add_argument("--seed0", type=int, default=DEFAULT_SEED0, help=f"Base seed (default: {DEFAULT_SEED0}).")
    ap.add_argument(
        "--seed-offset",
        type=int,
        default=None,
        help=f"Optional seed offset (defaults to 0 for gate1a/gate1b, {EXP1_DEFAULT_OFFSET} for exp1_eval).",
    )

    # Shared major / specialist convenience flags (ideal for gate1b or shared-specialist ablations)
    ap.add_argument("--major", type=str, default=None, help="Shared Major .cvnn fallback for both arms.")
    ap.add_argument("--spec-dir", type=str, default=None, help="Shared specialist directory fallback.")
    ap.add_argument("--tact-weights", type=str, default=None, help="Shared tactical specialist .cvnn (or 'none').")
    ap.add_argument("--diplo-weights", type=str, default=None, help="Shared diplomacy specialist .cvnn (or 'none').")
    ap.add_argument("--civics-weights", type=str, default=None, help="Shared civics specialist .cvnn (or 'none').")
    ap.add_argument("--econ-weights", type=str, default=None, help="Shared econ specialist .cvnn (or 'none').")
    ap.add_argument("--cs-weights", type=str, default=None, help="Shared city-state specialist .cvnn (or 'none').")
    ap.add_argument("--barb-weights", type=str, default=None, help="Shared barbarian specialist .cvnn (or 'none').")

    # Arm A (baseline: M10 in gate1a, M11_fix0 in gate1b, ArmA in exp1_eval)
    ap.add_argument("--arm-a-name", type=str, default=None, help="Label for Arm A.")
    ap.add_argument("--arm-a-major", type=str, default=None, help="Path to Arm A Major .cvnn.")
    ap.add_argument("--m10-major", type=str, default=None, help="Alias for --arm-a-major in gate1a.")
    ap.add_argument("--arm-a-spec-dir", type=str, default=None, help="Specialist dir for Arm A.")
    ap.add_argument("--m10-spec-dir", type=str, default=None, help="Alias for --arm-a-spec-dir in gate1a.")
    ap.add_argument("--arm-a-econ-fixes", type=int, choices=(0, 1), default=None, help="CIV5_W11_ECON_FIXES for Arm A.")
    ap.add_argument("--arm-a-tact-weights", type=str, default=None)
    ap.add_argument("--arm-a-diplo-weights", type=str, default=None)
    ap.add_argument("--arm-a-civics-weights", type=str, default=None)
    ap.add_argument("--arm-a-econ-weights", type=str, default=None)
    ap.add_argument("--arm-a-cs-weights", type=str, default=None)
    ap.add_argument("--arm-a-barb-weights", type=str, default=None)

    # Arm B (candidate: M11 in gate1a, M11_fix1 in gate1b, ArmB in exp1_eval)
    ap.add_argument("--arm-b-name", type=str, default=None, help="Label for Arm B.")
    ap.add_argument("--arm-b-major", type=str, default=None, help="Path to Arm B Major .cvnn.")
    ap.add_argument("--m11-major", type=str, default=None, help="Alias for --arm-b-major in gate1a / shared M11 in gate1b.")
    ap.add_argument("--arm-b-spec-dir", type=str, default=None, help="Specialist dir for Arm B.")
    ap.add_argument("--m11-spec-dir", type=str, default=None, help="Alias for --arm-b-spec-dir in gate1a / shared M11 in gate1b.")
    ap.add_argument("--arm-b-econ-fixes", type=int, choices=(0, 1), default=None, help="CIV5_W11_ECON_FIXES for Arm B.")
    ap.add_argument("--arm-b-tact-weights", type=str, default=None)
    ap.add_argument("--arm-b-diplo-weights", type=str, default=None)
    ap.add_argument("--arm-b-civics-weights", type=str, default=None)
    ap.add_argument("--arm-b-econ-weights", type=str, default=None)
    ap.add_argument("--arm-b-cs-weights", type=str, default=None)
    ap.add_argument("--arm-b-barb-weights", type=str, default=None)

    # Multi-VM LPT Sharding & Execution
    ap.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for this VM (default: 0).")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of LPT shards (default: 1).")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8, help="Parallel civ5-headless workers per VM.")
    ap.add_argument("--timeout", type=int, default=600, help="Minimum per-game timeout seconds (scales >= 2.5*turns).")
    ap.add_argument("--shm-root", type=str, default=None, help="Optional temp/shm root for per-game files.")
    ap.add_argument("--out-json", type=str, default=None, help="Output JSON path (shard JSON in run mode, merged JSON in --merge-dir mode).")
    ap.add_argument("--out-md", type=str, default=None, help="Optional output Markdown report path in --merge-dir mode.")

    # Merge & Dry-Run Modes
    ap.add_argument("--merge-dir", type=str, default=None, help="Directory of shard JSONs to merge and analyze.")
    ap.add_argument("--n-boot", type=int, default=5000, help="Map-seed clustered bootstrap replicates (default: 5000).")
    ap.add_argument("--alpha", type=float, default=0.05, help="Two-sided CI alpha (default: 0.05 -> 95%% CI).")
    ap.add_argument("--rng-seed", type=int, default=42, help="Bootstrap RNG seed (default: 42).")
    ap.add_argument("--dry-run", action="store_true", help="Verify exact counts, env vars, LPT sharding, and synthetic stats_ci merge without running civ5-headless.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    # 1. Merge & Statistical Report Mode
    if args.merge_dir:
        report = load_and_merge_dir(
            Path(args.merge_dir),
            n_boot=args.n_boot,
            alpha=args.alpha,
            rng_seed=args.rng_seed,
        )
        md = render_merge_report(report)
        print(md)
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"[eval_gate1] Wrote merged JSON -> {out_p}")
        if args.out_md:
            md_p = Path(args.out_md)
            md_p.parent.mkdir(parents=True, exist_ok=True)
            md_p.write_text(md, encoding="utf-8")
            print(f"[eval_gate1] Wrote merged Markdown -> {md_p}")
        return 0 if report["accounting"]["accounting_100pct"] else 2

    blocks = _select_blocks(args.suite, args.blocks)
    arm_a, arm_b = _build_arms_from_args(args)
    binary = args.binary or (DEFAULT_BIN_CLEAN if args.suite == "gate1a" else DEFAULT_BIN_W11)

    # 2. Dry-Run Verification Mode
    if args.dry_run:
        return run_dry_run(
            suite=args.suite,
            blocks=blocks,
            arm_a=arm_a,
            arm_b=arm_b,
            binary=binary,
            db_path=args.db,
            seed0=args.seed0,
            seed_offset=args.seed_offset,
            num_shards=args.num_shards if args.num_shards > 1 else 9,
        )

    # 3. Multi-VM Shard Execution Mode
    if not args.out_json:
        ap.error("--out-json is required when executing a shard (or pass --dry-run / --merge-dir)")
    all_jobs = build_suite_jobs(
        suite=args.suite,
        blocks=blocks,
        arm_a=arm_a,
        arm_b=arm_b,
        seed0=args.seed0,
        seed_offset=args.seed_offset,
    )
    verify_jobs_invariants(all_jobs, suite=args.suite, blocks=blocks, arm_a=arm_a, arm_b=arm_b)
    shm_root = Path(args.shm_root) if args.shm_root else None
    run_shard(
        all_jobs=all_jobs,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        suite=args.suite,
        blocks=blocks,
        arm_a=arm_a,
        arm_b=arm_b,
        binary=binary,
        db_path=args.db,
        workers=args.workers,
        shm_root=shm_root,
        game_cwd=args.game_cwd,
        timeout=args.timeout,
        out_json=Path(args.out_json),
        extra_meta={
            "seed0": int(args.seed0),
            "seed_offset": args.seed_offset,
            "base_seed": suite_base_seed(args.suite, seed0=args.seed0, seed_offset=args.seed_offset),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
