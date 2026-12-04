#!/usr/bin/env python3
"""Multi-VM Parallel Certified Evaluator for Wave 10C (Civ 5 Neural AI v3).

Flattens all 13 sealed evaluation suites (648 games across T200 / T360 / T420)
into a single LPT-balanced parallel wave across any list of GCP VMs (`ip:workers`),
runs every headless game in `/dev/shm` with `libmimalloc.so.2` (when present),
parses compact per-game outcomes + T100/final metrics in RAM on each VM (zero
external Python deps required on remote VMs, automatic Spot-preemption retry
wave), and aggregates all shard JSONs locally using `stats_ci.summarize_suite_rows`
(map-seed clustered bootstrap 95% CIs) with `TrueVic%` tracked strictly separately
from `VTS%` and `Score%`.

Suites (13 suites, 648 sealed games):
  - T200_Fair     (72g: 12 seeds x 3 maps x 2 mirror masks)
  - T200_Solo1v5  (72g:  4 seeds x 3 maps x 6 seats)
  - T200_H2H_M10  (72g: 12 seeds x 3 maps x 2 mirror masks vs M10)
  - T200_King100  (72g: 12 seeds x 3 maps x 2 mirror masks, 100%-King)
  - T200_Emp100   (72g: 12 seeds x 3 maps x 2 mirror masks, 100%-Emperor)
  - T200_Imm100   (36g:  6 seeds x 3 maps x 2 mirror masks, 100%-Immortal)
  - T200_Deity100 (36g:  6 seeds x 3 maps x 2 mirror masks, 100%-Deity)
  - T360_Fair     (36g:  6 seeds x 3 maps x 2 mirror masks)
  - T360_King100  (36g:  6 seeds x 3 maps x 2 mirror masks, 100%-King)
  - T360_Emp100   (36g:  6 seeds x 3 maps x 2 mirror masks, 100%-Emperor)
  - T420_King100  (36g:  6 seeds x 3 maps x 2 mirror masks, 100%-King)
  - T420_Emp100   (36g:  6 seeds x 3 maps x 2 mirror masks, 100%-Emperor)
  - T420_Deity100 (36g:  6 seeds x 3 maps x 2 mirror masks, 100%-Deity)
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
# Canonical Constants (aligned with src/civ_ai/civ5/eval/eval_chains.py)
# ---------------------------------------------------------------------------
EVEN_MASK = "0x55555555"
ODD_MASK = "0xAAAAAAAA"
ALL_SEATS_MASK = "0xFFFFFFFF"
DEFAULT_LINUX_MIMALLOC = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
DEFAULT_DB = "data/equal.db"
DEFAULT_SIZE = "WORLDSIZE_SMALL"
DEFAULT_SPEED = "GAMESPEED_STANDARD"
DEFAULT_HANDICAP = "HANDICAP_PRINCE"
DEFAULT_PLAYERS = 6
DEFAULT_SSH_KEY = "~/.ssh/civ5_gcp_ed25519"
DEFAULT_SEED0 = 960001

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

_GAME_OVER_RE = re.compile(
    r"game over on turn\s+(\d+):\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)",
    re.IGNORECASE,
)

# Specialist role -> (canonical filename, ordered fallback aliases / glob patterns)
SPECIALIST_SPECS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "tact": ("tact.cvnn", ("tact.cvnn", "policy_tactical_ema.cvnn", "policy_tactical.cvnn", "*_tact.cvnn", "*tactical*.cvnn")),
    "diplo": ("diplo.cvnn", ("diplo.cvnn", "policy_diplo_ema.cvnn", "policy_diplo.cvnn", "*_diplo.cvnn", "*diplo*.cvnn")),
    "civics": ("civics.cvnn", ("civics.cvnn", "policy_civics_ema.cvnn", "policy_civics.cvnn", "*_civics.cvnn", "*civics*.cvnn")),
    "cs": ("cs.cvnn", ("cs.cvnn", "policy_citystate_ema.cvnn", "policy_citystate.cvnn", "*_cs.cvnn", "*citystate*.cvnn")),
    "barb": ("barb.cvnn", ("barb.cvnn", "policy_barbarian_ema.cvnn", "policy_barbarian.cvnn", "*_barb.cvnn", "*barbarian*.cvnn")),
}


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    turns: int
    seeds_per_map: int
    mode: str  # "mirror", "solo1v5", "h2h"
    opp_handicap: Optional[str] = None
    handicap_pct: Optional[int] = None

    @property
    def expected_games(self) -> int:
        mult = 6 if self.mode == "solo1v5" else 2
        return self.seeds_per_map * len(MAPS) * mult

    @property
    def expected_clusters(self) -> int:
        return self.seeds_per_map * len(MAPS)


CERTIFIED_SUITES: Tuple[SuiteSpec, ...] = (
    SuiteSpec("T200_Fair", 200, 12, "mirror"),
    SuiteSpec("T200_Solo1v5", 200, 4, "solo1v5"),
    SuiteSpec("T200_H2H_M10", 200, 12, "h2h"),
    SuiteSpec("T200_King100", 200, 12, "mirror", "HANDICAP_KING", 100),
    SuiteSpec("T200_Emp100", 200, 12, "mirror", "HANDICAP_EMPEROR", 100),
    SuiteSpec("T200_Imm100", 200, 6, "mirror", "HANDICAP_IMMORTAL", 100),
    SuiteSpec("T200_Deity100", 200, 6, "mirror", "HANDICAP_DEITY", 100),
    SuiteSpec("T360_Fair", 360, 6, "mirror"),
    SuiteSpec("T360_King100", 360, 6, "mirror", "HANDICAP_KING", 100),
    SuiteSpec("T360_Emp100", 360, 6, "mirror", "HANDICAP_EMPEROR", 100),
    SuiteSpec("T420_King100", 420, 6, "mirror", "HANDICAP_KING", 100),
    SuiteSpec("T420_Emp100", 420, 6, "mirror", "HANDICAP_EMPEROR", 100),
    SuiteSpec("T420_Deity100", 420, 6, "mirror", "HANDICAP_DEITY", 100),
)


# ---------------------------------------------------------------------------
# Pure-Stdlib VTS & Summary/Events Parsing (runs cleanly on minimal worker VMs)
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


def compute_vts_winner_from_summary(
    rows: Sequence[Mapping[str, Any]],
    target_turn: Optional[int] = None,
) -> Dict[str, Any]:
    """Single-source-of-truth Real-Empire VTS winner (matches `dataset.py` & `eval_chains.py`).

    Uses the repo's `dataset.compute_vts_winner_from_summary` when available on
    PYTHONPATH, otherwise falls back to the exact stdlib implementation so remote
    worker VMs need zero third-party packages.
    """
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
        if has_gold and has_gpt and t_rows[p]["gold_raw"] <= 0.0 and t_rows[p]["gpt_raw"] < 0.0:
            v -= 0.20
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


def _resolve_spec_path(spec_dir: str, role: str) -> str:
    """Resolve specialist `.cvnn` inside `spec_dir`, checking aliases if dir exists on disk."""
    default_name, aliases = SPECIALIST_SPECS[role]
    if not spec_dir:
        return default_name
    expanded = os.path.expanduser(spec_dir)
    if os.path.isdir(expanded):
        for pat in aliases:
            if "*" in pat:
                matches = sorted(glob.glob(os.path.join(expanded, pat)))
                if matches:
                    # Preserve original prefix style if non-expanded was passed
                    return os.path.join(spec_dir, os.path.basename(matches[0]))
            else:
                cand = os.path.join(expanded, pat)
                if os.path.isfile(cand):
                    return os.path.join(spec_dir, pat)
    return os.path.join(spec_dir, default_name)


def _expand_remote_path(path_str: str) -> str:
    """Expand `~` on the executing host while preserving special sentinels like `'none'`."""
    if not path_str or path_str in ("none", "off", ""):
        return path_str
    return os.path.expanduser(path_str)


def _resolve_worker_spec_path(path_str: str, role: str) -> str:
    """On the worker VM, resolve alias filenames if the direct path does not exist."""
    expanded = _expand_remote_path(path_str)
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


# ---------------------------------------------------------------------------
# Canonical Job & Environment Construction (exact match to eval_chains.py)
# ---------------------------------------------------------------------------
def build_canonical_env(
    *,
    mask: str,
    major: str,
    spec_dir: str,
    opp_major: Optional[str] = None,
    opp_handicap: Optional[str] = None,
    handicap_pct: Optional[int] = None,
    specialists_all_seats: bool = False,
) -> Dict[str, str]:
    """Build exact canonical `CIV5_*` environment variables matching `eval_chains.py`."""
    spec_mask = ALL_SEATS_MASK if specialists_all_seats else mask
    tact_w = _resolve_spec_path(spec_dir, "tact")
    diplo_w = _resolve_spec_path(spec_dir, "diplo")
    civics_w = _resolve_spec_path(spec_dir, "civics")
    cs_w = _resolve_spec_path(spec_dir, "cs")
    barb_w = _resolve_spec_path(spec_dir, "barb")

    env: Dict[str, str] = {
        "CIV5_NN_WEIGHTS": str(major),
        "CIV5_NN_MODE": "greedy",
        "CIV5_NN_TEMP": "0.0",
        "CIV5_NN_MASK": mask,
        "CIV5_VARIANT_MASK": mask,
    }
    if opp_major is not None:
        env["CIV5_NN_OPP_WEIGHTS"] = str(opp_major)
    if opp_handicap:
        h_norm = opp_handicap.strip().upper()
        if not h_norm.startswith("HANDICAP_"):
            h_norm = f"HANDICAP_{h_norm}"
        env["CIV5_NN_OPPONENT_HANDICAP"] = h_norm
        if handicap_pct is not None:
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(int(handicap_pct))

    # 5 Active Specialists (Tactical, Diplo, Civics, City-State, Barbarian)
    env["CIV5_TACTICAL_NN_WEIGHTS"] = tact_w
    env["CIV5_TACTICAL_NN_MODE"] = "greedy"
    env["CIV5_TACTICAL_NN_TEMP"] = "0.0"
    env["CIV5_TACTICAL_NN_MASK"] = spec_mask

    env["CIV5_DIPLO_NN_WEIGHTS"] = diplo_w
    env["CIV5_DIPLO_NN_MODE"] = "greedy"
    env["CIV5_DIPLO_NN_TEMP"] = "0.0"
    env["CIV5_DIPLO_NN_MASK"] = spec_mask

    env["CIV5_CIVICS_NN_WEIGHTS"] = civics_w
    env["CIV5_CIVICS_WEIGHTS"] = civics_w
    env["CIV5_CIVICS_NN_MODE"] = "greedy"
    env["CIV5_CIVICS_NN_TEMP"] = "0.0"
    env["CIV5_CIVICS_NN_MASK"] = spec_mask

    env["CIV5_CS_NN_WEIGHTS"] = cs_w
    env["CIV5_CS_NN_MODE"] = "greedy"
    env["CIV5_CS_NN_TEMP"] = "0.0"

    env["CIV5_BARB_NN_WEIGHTS"] = barb_w
    env["CIV5_BARB_NN_MODE"] = "greedy"
    env["CIV5_BARB_NN_TEMP"] = "0.0"

    # Econ specialist explicitly OFF
    env["CIV5_ECON_NN_MODE"] = "off"
    env["CIV5_ECON_NN_WEIGHTS"] = "none"
    return env


def build_civ5_cmd(
    *,
    binary: str,
    db_path: str,
    map_lua: str,
    seed: int,
    turns: int,
    summary_path: str,
    events_path: str,
) -> List[str]:
    """Build exact canonical `civ5-headless` CLI invocation."""
    return [
        binary,
        "--db", db_path,
        "--text-db", "",
        "--map", map_lua,
        "--size", DEFAULT_SIZE,
        "--speed", DEFAULT_SPEED,
        "--handicap", DEFAULT_HANDICAP,
        "--players", str(DEFAULT_PLAYERS),
        "--seed", str(int(seed)),
        "--turns", str(int(turns)),
        "--logs", "",
        "--summary", summary_path,
        "--events", events_path,
    ]


def _estimate_job_cost(turns: int, opp_handicap: Optional[str], map_lua: str) -> float:
    """Superlinear LPT cost estimate so T420/T360 & Deity/Emperor launch first."""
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
    m_low = map_lua.lower()
    map_mult = 1.10 if ("pangaea" in m_low or "continents" in m_low) else 1.05
    return round(((float(turns) / 200.0) ** 1.6) * 200.0 * h_mult * map_mult, 2)


def build_all_jobs(
    *,
    suites: Sequence[SuiteSpec],
    major: str,
    spec_dir: str,
    m10_major: str,
    m10_spec_dir: str,
    seed0: int = DEFAULT_SEED0,
) -> List[Dict[str, Any]]:
    """Expand all requested certified suites into one flat job list."""
    jobs: List[Dict[str, Any]] = []
    # For H2H vs M10, C++ supports a single specialist set across all seats (0xFFFFFFFF).
    # Use --m10-spec-dir when provided (frozen M10 specialists for pure Major-vs-Major parity),
    # otherwise fall back to --spec-dir on all seats.
    h2h_spec_dir = m10_spec_dir if m10_spec_dir else spec_dir

    for si, sp in enumerate(suites):
        suite_seed_base = int(seed0) + si * 1000
        for mi, (map_label, map_lua) in enumerate(MAPS):
            for s_idx in range(sp.seeds_per_map):
                seed = suite_seed_base + mi * 100 + s_idx
                pair_key = f"s{seed}_{map_label.lower()}"

                if sp.mode == "solo1v5":
                    seat_items: List[Tuple[str, str]] = [
                        (f"p{seat}", f"0x{1 << seat:02x}") for seat in range(DEFAULT_PLAYERS)
                    ]
                else:
                    seat_items = [("e", EVEN_MASK), ("o", ODD_MASK)]

                for side, mask in seat_items:
                    is_h2h = sp.mode == "h2h"
                    env = build_canonical_env(
                        mask=mask,
                        major=major,
                        spec_dir=h2h_spec_dir if is_h2h else spec_dir,
                        opp_major=m10_major if is_h2h else None,
                        opp_handicap=sp.opp_handicap,
                        handicap_pct=sp.handicap_pct,
                        specialists_all_seats=is_h2h,
                    )
                    job_id = f"{sp.name}__{pair_key}_{side}"
                    jobs.append(
                        {
                            "job_id": job_id,
                            "suite": sp.name,
                            "mode": sp.mode,
                            "map": map_lua,
                            "map_label": map_label,
                            "seed": seed,
                            "pair_key": pair_key,
                            "side": side,
                            "mask": mask,
                            "turns": sp.turns,
                            "opp_handicap": sp.opp_handicap or DEFAULT_HANDICAP,
                            "handicap_pct": sp.handicap_pct if sp.opp_handicap else 0,
                            "est_cost": _estimate_job_cost(sp.turns, sp.opp_handicap, map_lua),
                            "env": env,
                        }
                    )
    return jobs


# ---------------------------------------------------------------------------
# Host Parsing & Worker-Weighted LPT Sharding
# ---------------------------------------------------------------------------
def parse_hosts(hosts_str: str, default_user: str) -> List[Dict[str, Any]]:
    """Parse comma-separated `[user@]ip:workers` host specifications."""
    vms: List[Dict[str, Any]] = []
    if not hosts_str.strip():
        return vms
    for idx, raw in enumerate(hosts_str.split(",")):
        tok = raw.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid --hosts entry {tok!r}: expected 'ip:workers'")
        host_part, workers_part = tok.rsplit(":", 1)
        host_part = host_part.strip()
        try:
            workers = int(workers_part.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid worker count in --hosts entry {tok!r}") from exc
        if not host_part or workers < 1:
            raise ValueError(f"Invalid --hosts entry {tok!r}: host must be non-empty and workers >= 1")
        if "@" in host_part:
            user, ip = host_part.split("@", 1)
        else:
            user, ip = default_user, host_part
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", ip)
        vms.append(
            {
                "name": f"vm{idx}_{slug}",
                "host": ip,
                "ssh_user": user,
                "workers": workers,
            }
        )
    return vms


def shard_jobs_by_workers(
    jobs: Sequence[Dict[str, Any]],
    vms: Sequence[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """LPT weighted bin-packing balancing estimated compute proportionally to `workers`."""
    if not vms:
        raise ValueError("No VMs provided for sharding")
    sorted_jobs = sorted(jobs, key=lambda j: (-float(j.get("est_cost", 200.0)), j["job_id"]))
    shards: Dict[str, List[Dict[str, Any]]] = {v["name"]: [] for v in vms}
    load: Dict[str, float] = {v["name"]: 0.0 for v in vms}
    cap: Dict[str, float] = {v["name"]: float(max(1, int(v["workers"]))) for v in vms}

    for j in sorted_jobs:
        est = float(j.get("est_cost", 200.0))
        best_vm = min(
            vms,
            key=lambda v: ((load[v["name"]] + est) / cap[v["name"]], len(shards[v["name"]])),
        )
        vn = best_vm["name"]
        shards[vn].append(j)
        load[vn] += est
    return shards


# ---------------------------------------------------------------------------
# Remote Worker Mode (runs in /dev/shm with libmimalloc.so.2, stdlib-only)
# ---------------------------------------------------------------------------
def _parse_single_game_outputs(
    job: Mapping[str, Any],
    summary_path: Path,
    events_path: Path,
    stdout_path: Path,
    elapsed_s: float,
) -> Optional[Dict[str, Any]]:
    """Parse `summary.csv`, `events.csv`, and `stdout.txt` into one compact certified row."""
    if not summary_path.exists():
        return None

    rows_by_turn: Dict[int, List[Dict[str, str]]] = {}
    major_players: set = set()
    try:
        with open(summary_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t = _safe_int(row.get("turn"))
                pid = _safe_int(row.get("player"), -1)
                if pid >= 0:
                    major_players.add(pid)
                rows_by_turn.setdefault(t, []).append(row)
    except Exception:
        return None
    if not rows_by_turn:
        return None

    sorted_turns = sorted(rows_by_turn.keys())
    final_turn = sorted_turns[-1]
    final_rows = rows_by_turn[final_turn]
    alive_final_rows = [r for r in final_rows if _safe_float(r.get("alive"), 1.0) > 0.5]
    if not alive_final_rows:
        return None
    tot_score = sum(max(_safe_float(r.get("score")), 0.0) for r in alive_final_rows)
    if tot_score <= 1e-6:
        return None

    mask_str = str(job["mask"])
    mask = int(mask_str, 0)

    # Pure Civ 5 Score winner (among alive players at final_turn)
    score_row = max(alive_final_rows, key=lambda r: _safe_float(r.get("score")))
    score_winner_pid = _safe_int(score_row.get("player"))
    score_nn_won = 1 if ((mask >> score_winner_pid) & 1) else 0

    # True Victory detection: stdout game-over regex > events.csv victory > last-civ-standing
    victory_type = "Score/TurnLimit"
    victory_id = -1
    true_victory_winner_pid: Optional[int] = None

    if stdout_path.exists():
        try:
            txt = stdout_path.read_text(encoding="utf-8", errors="ignore")
            m = _GAME_OVER_RE.search(txt)
            if m:
                win_team = int(m.group(2))
                vic_id = int(m.group(3))
                victory_id = vic_id
                victory_type = VICTORY_ID_MAP.get(vic_id, f"Victory_{vic_id}")
                if vic_id > 0 and win_team >= 0:
                    true_victory_winner_pid = win_team
        except Exception:
            pass

    # Parse events.csv for NN city captures/losses (major players only!) and fallback victory event
    nn_caps = 0
    nn_lost = 0
    if events_path.exists():
        try:
            with open(events_path, "r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    etype = (row.get("type") or "").strip().lower()
                    pa = _safe_int(row.get("a"), -1)
                    pb = _safe_int(row.get("b"), -1)
                    if etype == "capture":
                        # Guard against City-State IDs (>=22) colliding with 0x55555555/0xAAAAAAAA!
                        if pa in major_players and ((mask >> pa) & 1):
                            nn_caps += 1
                        if pb in major_players and ((mask >> pb) & 1):
                            nn_lost += 1
                    elif etype in ("victory", "win", "game_victory") and pa >= 0 and true_victory_winner_pid is None:
                        detail = (row.get("detail") or "").strip()
                        if detail.lower() not in ("time", "score", "turn_limit"):
                            true_victory_winner_pid = pa
                            victory_type = detail or "TrueVictory"
        except Exception:
            pass

    # Fallback Domination detection if only 1 major civ survived before turn limit
    if true_victory_winner_pid is None and len(alive_final_rows) == 1 and final_turn < int(job["turns"]):
        true_victory_winner_pid = _safe_int(alive_final_rows[0].get("player"))
        victory_type = "Domination"
        victory_id = 2

    is_true_victory = true_victory_winner_pid is not None
    tv_nn_won = (
        (1 if ((mask >> true_victory_winner_pid) & 1) else 0)
        if true_victory_winner_pid is not None
        else None
    )

    # Real-Empire VTS winner (true victory takes precedence if game ended in true victory)
    vts_res = compute_vts_winner_from_summary(final_rows)
    vts_valid = bool(vts_res.get("vts_valid", False))
    if is_true_victory and true_victory_winner_pid is not None:
        vts_winner_pid = int(true_victory_winner_pid)
    elif vts_valid and int(vts_res.get("vts_leader", -1)) >= 0:
        vts_winner_pid = int(vts_res["vts_leader"])
    else:
        vts_winner_pid = score_winner_pid
    vts_nn_won = 1 if ((mask >> vts_winner_pid) & 1) else 0

    winner_pid = int(true_victory_winner_pid) if true_victory_winner_pid is not None else score_winner_pid

    # T100 & Final Empire Diagnostics (dead seats contribute 0.0 to avoid Deity survivorship bias)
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
            if (mask >> pid) & 1:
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
    imp100_nn, imp100_opp = _side_means(t100_rows, "improved_plots")
    won_nn, won_opp = _side_means(final_rows, "wonders")

    return {
        "job_id": job["job_id"],
        "suite": job["suite"],
        "map": job["map_label"],
        "seed": int(job["seed"]),
        "pair_key": job["pair_key"],
        "side": job["side"],
        "mask": mask_str,
        "turns": int(job["turns"]),
        "final_turn": int(final_turn),
        "victory_type": victory_type,
        "victory_id": int(victory_id),
        "is_true_victory": bool(is_true_victory),
        "winner_pid": int(winner_pid),
        "score_winner_pid": int(score_winner_pid),
        "vts_winner_pid": int(vts_winner_pid),
        "true_victory_winner_pid": int(true_victory_winner_pid) if true_victory_winner_pid is not None else -1,
        "vts_valid": bool(vts_valid),
        "vts_nn_won": int(vts_nn_won),
        "score_nn_won": int(score_nn_won),
        "nn_won": int(score_nn_won),
        "true_victory_nn_won": tv_nn_won,
        "c100_nn": round(c100_nn, 3),
        "c100_opp": round(c100_opp, 3),
        "w100_nn": round(w100_nn, 3),
        "w100_opp": round(w100_opp, 3),
        "p100_nn": round(p100_nn, 3),
        "p100_opp": round(p100_opp, 3),
        "imp100_nn": round(imp100_nn, 3),
        "imp100_opp": round(imp100_opp, 3),
        "won_nn": round(won_nn, 3),
        "won_opp": round(won_opp, 3),
        "nn_caps": int(nn_caps),
        "nn_lost": int(nn_lost),
        "elapsed_s": round(elapsed_s, 2),
    }


def run_worker_shard(
    *,
    shard_json: Path,
    out_json: Path,
    binary: str,
    db_path: str,
    workers: int,
    shm_root: Path,
    game_cwd: Optional[str],
    timeout: int,
) -> Dict[str, Any]:
    """Execute one VM's shard in `/dev/shm` with `libmimalloc.so.2` (if present)."""
    jobs: List[Dict[str, Any]] = json.loads(shard_json.read_text(encoding="utf-8"))
    # Run heaviest games (T420/T360 Deity/Emperor) first to eliminate straggler tail
    jobs.sort(key=lambda j: (-float(j.get("est_cost", 200.0)), j["job_id"]))

    shm_root.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    resolved_bin = _expand_remote_path(binary)
    resolved_cwd = _expand_remote_path(game_cwd) if game_cwd else None
    mimalloc_path = DEFAULT_LINUX_MIMALLOC if os.path.exists(DEFAULT_LINUX_MIMALLOC) else None

    # Stage equal.db once into /dev/shm to eliminate N-way SQLite read contention
    staged_db = db_path
    try:
        src_db = Path(_expand_remote_path(db_path))
        if not src_db.is_absolute() and resolved_cwd:
            src_db = Path(resolved_cwd) / src_db
        if src_db.is_file() and not str(src_db).startswith("/dev/shm/"):
            dst_db = shm_root / src_db.name
            if not dst_db.exists() or dst_db.stat().st_size != src_db.stat().st_size:
                shutil.copy2(src_db, dst_db)
            staged_db = str(dst_db)
    except OSError:
        staged_db = db_path

    base_env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if mimalloc_path:
        prev_preload = base_env.get("LD_PRELOAD", "")
        base_env["LD_PRELOAD"] = f"{mimalloc_path}:{prev_preload}" if prev_preload else mimalloc_path
        base_env.setdefault("MIMALLOC_ALLOW_LARGE_OS_PAGES", "1")
        base_env.setdefault("MIMALLOC_PURGE_DELAY", "-1")

    def _run_one(job: Dict[str, Any]) -> Dict[str, Any]:
        gdir = shm_root / job["job_id"]
        gdir.mkdir(parents=True, exist_ok=True)
        summary_p = gdir / "summary.csv"
        events_p = gdir / "events.csv"
        stdout_p = gdir / "stdout.txt"
        stderr_p = gdir / "stderr.txt"

        env = dict(base_env)
        raw_env = dict(job.get("env") or {})
        # Expand ~ and resolve specialist filename aliases on the worker VM
        for k, v in raw_env.items():
            sval = str(v)
            if k in ("CIV5_NN_WEIGHTS", "CIV5_NN_OPP_WEIGHTS"):
                env[k] = _expand_remote_path(sval)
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
            else:
                env[k] = sval

        cmd = build_civ5_cmd(
            binary=resolved_bin,
            db_path=staged_db,
            map_lua=str(job["map"]),
            seed=int(job["seed"]),
            turns=int(job["turns"]),
            summary_path=str(summary_p),
            events_path=str(events_p),
        )
        # Scale timeout generously for T360/T420 games
        job_timeout = max(int(timeout), int(int(job["turns"]) * 2.5))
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
        parsed = (
            _parse_single_game_outputs(job, summary_p, events_p, stdout_p, dt)
            if rc == 0
            else None
        )
        if parsed is None and not err_tail and stderr_p.exists():
            try:
                err_tail = stderr_p.read_text(encoding="utf-8", errors="ignore")[-300:].strip()
            except Exception:
                pass
        shutil.rmtree(gdir, ignore_errors=True)
        return {
            "job_id": job["job_id"],
            "suite": job["suite"],
            "rc": rc,
            "elapsed_s": round(dt, 2),
            "error": err_tail if parsed is None else "",
            "parsed": parsed,
        }

    results: List[Dict[str, Any]] = []
    ok = 0
    fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            if r["rc"] == 0 and r["parsed"] is not None:
                ok += 1
            else:
                fail += 1

    shutil.rmtree(shm_root, ignore_errors=True)
    payload = {
        "total": len(jobs),
        "ok": ok,
        "fail": fail,
        "mimalloc": mimalloc_path or "none",
        "wall_s": round(time.monotonic() - t_start, 2),
        "results": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# SSH / SCP Orchestration Helpers
# ---------------------------------------------------------------------------
def _ssh_cmd(host: str, ssh_user: str, ssh_key: Optional[str]) -> List[str]:
    cmd = [
        "ssh",
        "-o", "StrictHostKeyChecking=no",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-o", "BatchMode=yes",
    ]
    if ssh_key:
        cmd += ["-i", os.path.expanduser(ssh_key)]
    cmd.append(f"{ssh_user}@{host}")
    return cmd


def _scp_cmd(ssh_key: Optional[str]) -> List[str]:
    cmd = [
        "scp",
        "-O",
        "-o", "IPQoS=none",
        "-o", "StrictHostKeyChecking=no",
        "-o", "ConnectTimeout=15",
        "-o", "BatchMode=yes",
    ]
    if ssh_key:
        cmd += ["-i", os.path.expanduser(ssh_key)]
    return cmd


# ---------------------------------------------------------------------------
# Local Aggregation via stats_ci.py (Map-Seed Clustered Bootstrap 95% CIs)
# ---------------------------------------------------------------------------
def _import_stats_ci():
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"
    if src_root.is_dir() and str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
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


def _strip_seed_outcomes(block: Dict[str, Any]) -> Dict[str, Any]:
    """Compact copy of a `stats_ci` metric block without verbose per-seed lists."""
    return {k: v for k, v in block.items() if k != "seed_outcomes"}


def aggregate_certified_results(
    *,
    suites: Sequence[SuiteSpec],
    all_results: Sequence[Mapping[str, Any]],
    n_boot: int = 5000,
    alpha: float = 0.05,
    rng_seed: int = 42,
    wall_s: Optional[float] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Aggregate shard results per suite via `stats_ci.summarize_suite_rows`."""
    stats_ci = _import_stats_ci()

    by_suite: Dict[str, List[Dict[str, Any]]] = {sp.name: [] for sp in suites}
    failed_by_suite: Dict[str, int] = {sp.name: 0 for sp in suites}
    for rec in all_results:
        sname = str(rec.get("suite", ""))
        parsed = rec.get("parsed")
        if rec.get("rc") == 0 and isinstance(parsed, dict):
            by_suite.setdefault(sname, []).append(parsed)
        else:
            failed_by_suite[sname] = failed_by_suite.get(sname, 0) + 1

    suites_out: Dict[str, Any] = {}
    for sp in suites:
        rows = by_suite.get(sp.name, [])
        n = len(rows)
        ci = stats_ci.summarize_suite_rows(
            rows,
            nn_mask_key="mask",
            seed_key="pair_key",
            n_boot=n_boot,
            alpha=alpha,
            rng_seed=rng_seed,
        )

        # Unconditional NN True Victory rate across ALL games in suite (clustered by map-seed)
        tv_uncond_by_seed: Dict[str, List[float]] = {}
        for r in rows:
            pk = str(r.get("pair_key") or r.get("job_id"))
            won_tv = 1.0 if (r.get("is_true_victory") and r.get("true_victory_nn_won") == 1) else 0.0
            tv_uncond_by_seed.setdefault(pk, []).append(won_tv)
        u_mean, u_lo, u_hi, u_n, u_seeds = stats_ci.clustered_bootstrap_ci(
            tv_uncond_by_seed, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed
        )
        u_wins = int(round(sum(sum(vs) for vs in tv_uncond_by_seed.values()))) if u_n > 0 else 0

        # Per-map clustered breakdown
        by_map_rows: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by_map_rows.setdefault(str(r.get("map", "Unknown")), []).append(r)
        by_map_out: Dict[str, Any] = {}
        for m_name, m_rows in sorted(by_map_rows.items()):
            m_ci = stats_ci.summarize_suite_rows(
                m_rows,
                nn_mask_key="mask",
                seed_key="pair_key",
                n_boot=n_boot,
                alpha=alpha,
                rng_seed=rng_seed,
            )
            by_map_out[m_name] = {
                "n_games": m_ci["n_games"],
                "n_seeds": m_ci["n_seeds"],
                "n_completed": m_ci["n_completed"],
                "vts": _strip_seed_outcomes(m_ci["vts"]),
                "score": _strip_seed_outcomes(m_ci["score"]),
                "true_victory": _strip_seed_outcomes(m_ci["true_victory"]),
                "victory_breakdown": m_ci["victory_breakdown"],
            }

        def _mean_col(key: str) -> float:
            return sum(float(r.get(key, 0.0)) for r in rows) / n if n > 0 else 0.0

        suites_out[sp.name] = {
            "turns": sp.turns,
            "mode": sp.mode,
            "opp_handicap": sp.opp_handicap or DEFAULT_HANDICAP,
            "handicap_pct": sp.handicap_pct if sp.opp_handicap else 0,
            "expected_games": sp.expected_games,
            "n_games": n,
            "failed_games": failed_by_suite.get(sp.name, 0),
            "n_seeds": ci["n_seeds"],
            "n_completed": ci["n_completed"],
            "completion_rate": round(float(ci["completion_rate"]), 4),
            "mean_final_turn": round(_mean_col("final_turn"), 1),
            "vts": _strip_seed_outcomes(ci["vts"]),
            "score": _strip_seed_outcomes(ci["score"]),
            "true_victory_conditional": _strip_seed_outcomes(ci["true_victory"]),
            "true_victory_unconditional": {
                "mean": u_mean,
                "ci_lo": u_lo,
                "ci_hi": u_hi,
                "n_games": u_n,
                "n_seeds": u_seeds,
                "wins": u_wins,
                "formatted": stats_ci.format_metric_ci(u_mean, u_lo, u_hi, as_pct=True),
            },
            "victory_breakdown": ci["victory_breakdown"],
            "metrics": {
                "c100_nn": round(_mean_col("c100_nn"), 2),
                "c100_opp": round(_mean_col("c100_opp"), 2),
                "w100_nn": round(_mean_col("w100_nn"), 2),
                "w100_opp": round(_mean_col("w100_opp"), 2),
                "p100_nn": round(_mean_col("p100_nn"), 1),
                "p100_opp": round(_mean_col("p100_opp"), 1),
                "imp100_nn": round(_mean_col("imp100_nn"), 1),
                "imp100_opp": round(_mean_col("imp100_opp"), 1),
                "won_nn": round(_mean_col("won_nn"), 2),
                "won_opp": round(_mean_col("won_opp"), 2),
                "caps": round(_mean_col("nn_caps"), 2),
                "lost": round(_mean_col("nn_lost"), 2),
            },
            "by_map": by_map_out,
        }

    report: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "expected_games": sum(sp.expected_games for sp in suites),
        "completed_games": sum(s["n_games"] for s in suites_out.values()),
        "failed_games": sum(s["failed_games"] for s in suites_out.values()),
        "wall_s": round(float(wall_s), 2) if wall_s is not None else None,
        "meta": meta or {},
        "suites": suites_out,
    }
    return _sanitize_json(report)


def render_markdown_table(report: Mapping[str, Any]) -> str:
    """Render crisp certified markdown table with clustered 95% CIs & TrueVic%."""
    lines: List[str] = [
        "# Wave 10C Certified Multi-VM Evaluation Summary",
        "",
        f"- **Generated:** {report.get('timestamp', '')}",
        f"- **Games:** {report.get('completed_games', 0)}/{report.get('expected_games', 0)} "
        f"(failed={report.get('failed_games', 0)}, bootstrap={report.get('n_boot', 5000)} map-seed clusters)",
    ]
    if report.get("wall_s") is not None:
        ws = float(report["wall_s"])
        cg = int(report.get("completed_games", 0))
        lines.append(f"- **Wall Time:** {ws:.1f}s (`{cg / max(ws, 0.1):.2f} games/sec`)")
    lines += [
        "",
        "| Suite | N (Seeds) | VTS% [95% CI] | Score% [95% CI] | TrueVic% | C100/W100/P100 | Won | Caps/Lost |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    tv_notes: List[str] = []
    for sname, sd in report.get("suites", {}).items():
        n = int(sd.get("n_games", 0))
        n_seeds = int(sd.get("n_seeds", 0))
        vts_s = str(sd["vts"].get("formatted", "n/a"))
        score_s = str(sd["score"].get("formatted", "n/a"))

        n_comp = int(sd.get("n_completed", 0))
        tv_u = sd.get("true_victory_unconditional", {})
        tv_c = sd.get("true_victory_conditional", {})
        tv_wins = int(tv_u.get("wins", 0))
        if n == 0:
            tv_s = "n/a"
        elif n_comp == 0:
            tv_s = f"0.0% (0/{n})"
        else:
            u_pct = 100.0 * tv_wins / n
            c_pct = 100.0 * tv_wins / n_comp
            tv_s = f"{u_pct:.1f}% ({tv_wins}/{n}; {tv_wins}/{n_comp} tv={c_pct:.0f}%)"
            vb = {
                k: v
                for k, v in (sd.get("victory_breakdown") or {}).items()
                if k not in ("Score/TurnLimit", "Time")
            }
            if vb:
                vb_str = ", ".join(f"{k}:{v}" for k, v in sorted(vb.items()))
                tv_notes.append(
                    f"- **{sname}**: {n_comp}/{n} true victories ({vb_str}); "
                    f"conditional NN TrueVic% = `{tv_c.get('formatted', 'n/a')}`"
                )

        m = sd.get("metrics", {})
        cwp_s = f"{m.get('c100_nn', 0.0):.2f}/{m.get('w100_nn', 0.0):.2f}/{m.get('p100_nn', 0.0):.1f}"
        won_s = f"{m.get('won_nn', 0.0):.2f}/{m.get('won_opp', 0.0):.2f}"
        cl_s = f"{m.get('caps', 0.0):.2f}/{m.get('lost', 0.0):.2f}"

        lines.append(
            f"| `{sname}` | {n} ({n_seeds}) | {vts_s} | {score_s} | {tv_s} | {cwp_s} | {won_s} | {cl_s} |"
        )

    lines.append("")
    lines.append(
        "_Columns: `C100/W100/P100` = NN T100 Cities / Workers / Production; "
        "`Won` = Final Wonders (NN/Opp); `Caps/Lost` = NN City Captures / Losses per game._"
    )
    if tv_notes:
        lines.append("")
        lines.append("### True Victory Breakdown")
        lines.extend(tv_notes)
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dry-Run Verification (no SSH, validates exact job counts, env vars, CIs)
# ---------------------------------------------------------------------------
def run_dry_run(args: argparse.Namespace, suites: Sequence[SuiteSpec]) -> int:
    jobs = build_all_jobs(
        suites=suites,
        major=args.major,
        spec_dir=args.spec_dir,
        m10_major=args.m10_major,
        m10_spec_dir=args.m10_spec_dir,
        seed0=args.seed0,
    )

    # Strict self-checks on job expansion, uniqueness, and canonical env vars
    seen_ids: set = set()
    by_suite: Dict[str, List[Dict[str, Any]]] = {}
    for j in jobs:
        jid = j["job_id"]
        assert jid not in seen_ids, f"Duplicate job_id: {jid}"
        seen_ids.add(jid)
        by_suite.setdefault(j["suite"], []).append(j)

        env = j["env"]
        assert env["CIV5_NN_MODE"] == "greedy"
        assert env["CIV5_NN_TEMP"] == "0.0"
        assert env["CIV5_NN_MASK"] == j["mask"]
        assert env["CIV5_VARIANT_MASK"] == j["mask"]
        assert env["CIV5_ECON_NN_MODE"] == "off"
        assert env["CIV5_ECON_NN_WEIGHTS"] == "none"
        for k in (
            "CIV5_TACTICAL_NN_WEIGHTS",
            "CIV5_TACTICAL_NN_MODE",
            "CIV5_TACTICAL_NN_TEMP",
            "CIV5_TACTICAL_NN_MASK",
            "CIV5_DIPLO_NN_WEIGHTS",
            "CIV5_DIPLO_NN_MODE",
            "CIV5_DIPLO_NN_TEMP",
            "CIV5_DIPLO_NN_MASK",
            "CIV5_CIVICS_NN_WEIGHTS",
            "CIV5_CIVICS_WEIGHTS",
            "CIV5_CIVICS_NN_MODE",
            "CIV5_CIVICS_NN_TEMP",
            "CIV5_CIVICS_NN_MASK",
            "CIV5_CS_NN_WEIGHTS",
            "CIV5_CS_NN_MODE",
            "CIV5_CS_NN_TEMP",
            "CIV5_BARB_NN_WEIGHTS",
            "CIV5_BARB_NN_MODE",
            "CIV5_BARB_NN_TEMP",
        ):
            assert k in env, f"Missing canonical env var {k} in {jid}"
        if j["mode"] == "h2h":
            assert "CIV5_NN_OPP_WEIGHTS" in env, f"Missing CIV5_NN_OPP_WEIGHTS in {jid}"
            assert env["CIV5_TACTICAL_NN_MASK"] == ALL_SEATS_MASK
            assert env["CIV5_DIPLO_NN_MASK"] == ALL_SEATS_MASK
            assert env["CIV5_CIVICS_NN_MASK"] == ALL_SEATS_MASK
        else:
            assert "CIV5_NN_OPP_WEIGHTS" not in env, f"Unexpected CIV5_NN_OPP_WEIGHTS in {jid}"
            assert env["CIV5_TACTICAL_NN_MASK"] == j["mask"]
            assert env["CIV5_DIPLO_NN_MASK"] == j["mask"]
            assert env["CIV5_CIVICS_NN_MASK"] == j["mask"]
        if j["handicap_pct"] > 0:
            assert env["CIV5_NN_OPPONENT_HANDICAP"] == j["opp_handicap"]
            assert env["CIV5_NN_OPPONENT_HANDICAP_PCT"] == str(j["handicap_pct"])
        else:
            assert "CIV5_NN_OPPONENT_HANDICAP" not in env
            assert "CIV5_NN_OPPONENT_HANDICAP_PCT" not in env

    expected_total = sum(sp.expected_games for sp in suites)
    assert len(jobs) == expected_total, f"Total mismatch: {len(jobs)} != {expected_total}"

    print("=" * 84)
    print("WAVE 10C CERTIFIED EVALUATOR — DRY-RUN VERIFICATION (NO SSH)")
    print("=" * 84)
    print(f"Binary       : {args.binary}")
    print(f"Major        : {args.major}")
    print(f"Spec Dir     : {args.spec_dir}")
    print(f"M10 Major    : {args.m10_major}")
    print(f"M10 Spec Dir : {args.m10_spec_dir or '(fallback to --spec-dir on 0xFFFFFFFF)'}")
    print(f"Out Dir      : {args.out_dir}")
    print(f"SSH Key      : {args.ssh_key}")
    print(f"Suites       : {len(suites)} | Total Jobs: {len(jobs)} (all unique)")
    print()

    print("| Suite | Turns | Games | Clusters | Mode | Opponent | Masks |")
    print("| :--- | ---: | ---: | ---: | :--- | :--- | :--- |")
    for sp in suites:
        sjobs = by_suite.get(sp.name, [])
        clusters = len({j["pair_key"] for j in sjobs})
        assert len(sjobs) == sp.expected_games, f"{sp.name}: {len(sjobs)} != {sp.expected_games}"
        assert clusters == sp.expected_clusters, f"{sp.name}: clusters {clusters} != {sp.expected_clusters}"
        opp_lbl = (
            "M10 (CIV5_NN_OPP_WEIGHTS)"
            if sp.mode == "h2h"
            else (f"{sp.opp_handicap}:{sp.handicap_pct}%" if sp.opp_handicap else "HANDICAP_PRINCE (r3)")
        )
        mask_lbl = "0x01..0x20 (6 seats)" if sp.mode == "solo1v5" else f"{EVEN_MASK} / {ODD_MASK}"
        print(
            f"| `{sp.name}` | {sp.turns} | {len(sjobs)} | {clusters} | {sp.mode} | {opp_lbl} | {mask_lbl} |"
        )
    print()

    # Sharding preview
    if args.hosts.strip():
        vms = parse_hosts(args.hosts, args.ssh_user)
        host_note = "provided --hosts"
    else:
        vms = parse_hosts("10.0.0.1:64,10.0.0.2:96,10.0.0.3:48", args.ssh_user)
        host_note = "simulated example (--hosts not passed)"
    shards = shard_jobs_by_workers(jobs, vms)
    assert sum(len(v) for v in shards.values()) == len(jobs)
    print(f"LPT Shard Balance ({host_note}):")
    for vm in vms:
        sj = shards[vm["name"]]
        cost = sum(float(j["est_cost"]) for j in sj)
        print(
            f"  - {vm['name']} ({vm['ssh_user']}@{vm['host']}, workers={vm['workers']}): "
            f"{len(sj)} games, est_cost={cost:.0f}, cost/worker={cost / vm['workers']:.1f}"
        )
    print()

    # Sample canonical env vars & CLI commands
    sample_suites = ("T200_Fair", "T200_Solo1v5", "T200_H2H_M10", "T200_King100", "T420_Deity100")
    print("Sample Canonical CLI & CIV5_* Env Vars:")
    for sname in sample_suites:
        if sname not in by_suite:
            continue
        j = by_suite[sname][0]
        cmd = build_civ5_cmd(
            binary=args.binary,
            db_path=args.db,
            map_lua=j["map"],
            seed=j["seed"],
            turns=j["turns"],
            summary_path=f"/dev/shm/w10c_eval/games/{j['job_id']}/summary.csv",
            events_path=f"/dev/shm/w10c_eval/games/{j['job_id']}/events.csv",
        )
        print(f"\n  [{sname}] job_id={j['job_id']}")
        print(f"    CMD: {' '.join(shlex.quote(c) for c in cmd)}")
        for k in sorted(j["env"].keys()):
            print(f"    ENV: {k}={j['env'][k]}")

    # In-memory aggregation smoke test verifying stats_ci.summarize_suite_rows + markdown table
    synthetic_results: List[Dict[str, Any]] = []
    for idx, j in enumerate(jobs):
        mask = int(j["mask"], 0)
        nn_pids = [p for p in range(DEFAULT_PLAYERS) if (mask >> p) & 1]
        opp_pids = [p for p in range(DEFAULT_PLAYERS) if not ((mask >> p) & 1)]
        nn_win = (idx % 3) != 0
        is_tv = j["turns"] >= 420 and (idx % 4 == 0)
        tv_pid = (nn_pids[0] if nn_win else opp_pids[0]) if is_tv else -1
        vts_pid = tv_pid if is_tv else (nn_pids[0] if nn_win else opp_pids[0])
        score_pid = nn_pids[0] if (idx % 2 == 0) else opp_pids[0]
        synthetic_results.append(
            {
                "job_id": j["job_id"],
                "suite": j["suite"],
                "rc": 0,
                "elapsed_s": 1.0,
                "parsed": {
                    "job_id": j["job_id"],
                    "suite": j["suite"],
                    "map": j["map_label"],
                    "seed": j["seed"],
                    "pair_key": j["pair_key"],
                    "side": j["side"],
                    "mask": j["mask"],
                    "turns": j["turns"],
                    "final_turn": j["turns"] - (25 if is_tv else 0),
                    "victory_type": "Space Race" if is_tv else "Score/TurnLimit",
                    "victory_id": 1 if is_tv else -1,
                    "is_true_victory": is_tv,
                    "winner_pid": tv_pid if is_tv else score_pid,
                    "score_winner_pid": score_pid,
                    "vts_winner_pid": vts_pid,
                    "true_victory_winner_pid": tv_pid,
                    "vts_valid": True,
                    "vts_nn_won": 1 if ((mask >> vts_pid) & 1) else 0,
                    "score_nn_won": 1 if ((mask >> score_pid) & 1) else 0,
                    "nn_won": 1 if ((mask >> score_pid) & 1) else 0,
                    "true_victory_nn_won": (1 if ((mask >> tv_pid) & 1) else 0) if is_tv else None,
                    "c100_nn": 3.2,
                    "c100_opp": 3.5,
                    "w100_nn": 1.8,
                    "w100_opp": 2.4,
                    "p100_nn": 31.5,
                    "p100_opp": 30.0,
                    "imp100_nn": 10.5,
                    "imp100_opp": 12.0,
                    "won_nn": 2.4,
                    "won_opp": 1.6,
                    "nn_caps": 1 if nn_win else 0,
                    "nn_lost": 0 if nn_win else 1,
                    "elapsed_s": 1.0,
                },
            }
        )
    synth_report = aggregate_certified_results(
        suites=suites,
        all_results=synthetic_results,
        n_boot=200,
        wall_s=1.0,
        meta={"dry_run_synthetic": True},
    )
    assert synth_report["completed_games"] == len(jobs)
    assert json.dumps(synth_report, allow_nan=False)  # Verify strict RFC-8259 JSON
    md = render_markdown_table(synth_report)
    print("\n" + "-" * 84)
    print("Synthetic Aggregation + stats_ci.summarize_suite_rows Smoke Check: PASS")
    print("-" * 84)
    print(md)
    print("[dry-run] ALL CHECKS PASSED (0 SSH calls made).")
    return 0


# ---------------------------------------------------------------------------
# Multi-VM Fleet Orchestrator
# ---------------------------------------------------------------------------
def run_orchestrator(args: argparse.Namespace, suites: Sequence[SuiteSpec]) -> int:
    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "binary": args.binary,
        "major": args.major,
        "spec_dir": args.spec_dir,
        "m10_major": args.m10_major,
        "m10_spec_dir": args.m10_spec_dir or args.spec_dir,
        "db": args.db,
        "game_cwd": args.game_cwd,
        "seed0": int(args.seed0),
        "hosts": args.hosts,
    }

    t0 = time.monotonic()
    completed_by_id: Dict[str, Dict[str, Any]] = {}

    if args.aggregate_only:
        res_files = sorted(shards_dir.glob("res_*.json"))
        if not res_files:
            raise SystemExit(f"ERROR: no shard result JSONs found in {shards_dir}")
        for rf in res_files:
            payload = json.loads(rf.read_text(encoding="utf-8"))
            for r in payload.get("results", []):
                jid = r.get("job_id")
                if jid:
                    # Prefer successful parse if both attempt 1 and attempt 2 exist
                    prev = completed_by_id.get(jid)
                    if prev is None or (prev.get("parsed") is None and r.get("parsed") is not None):
                        completed_by_id[jid] = r
        wall_s: Optional[float] = None
    else:
        vms = parse_hosts(args.hosts, args.ssh_user)
        if not vms:
            raise SystemExit("ERROR: --hosts is required unless --dry-run or --aggregate-only is set")

        all_jobs = build_all_jobs(
            suites=suites,
            major=args.major,
            spec_dir=args.spec_dir,
            m10_major=args.m10_major,
            m10_spec_dir=args.m10_spec_dir,
            seed0=args.seed0,
        )
        run_tag = f"w10c_cert_{int(time.time())}"
        total_workers = sum(int(v["workers"]) for v in vms)
        print(
            f"[eval_w10c_certified] Launching {len(suites)} suites -> {len(all_jobs)} games "
            f"across {len(vms)} VMs ({total_workers} total workers)..."
        )

        pending_jobs = list(all_jobs)
        alive_vms = list(vms)
        script_path = Path(__file__).resolve()

        # Wave 1 runs everything in parallel; Wave 2 retries any Spot-preempted VM's slice
        for attempt in (1, 2):
            if not pending_jobs or not alive_vms:
                break
            shards = shard_jobs_by_workers(pending_jobs, alive_vms)
            active_vms = [v for v in alive_vms if shards.get(v["name"])]
            if attempt == 2:
                print(
                    f"[eval_w10c_certified] Retry wave: {len(pending_jobs)} missing games "
                    f"across {len(active_vms)} surviving VMs..."
                )

            def _dispatch_vm(vm: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
                vn = vm["name"]
                host = vm["host"]
                ssh_user = vm["ssh_user"]
                workers = int(vm["workers"])
                shard_jobs = shards[vn]

                local_shard = shards_dir / f"shard_{vn}_a{attempt}.json"
                local_res = shards_dir / f"res_{vn}_a{attempt}.json"
                local_shard.write_text(json.dumps(shard_jobs), encoding="utf-8")

                remote_base = f"/dev/shm/{run_tag}_a{attempt}"
                remote_shard = f"{remote_base}/{local_shard.name}"
                remote_res = f"{remote_base}/res.json"
                remote_script = f"{remote_base}/{script_path.name}"

                try:
                    subprocess.run(
                        _ssh_cmd(host, ssh_user, args.ssh_key)
                        + [f"mkdir -p {shlex.quote(remote_base)}"],
                        check=True,
                        capture_output=True,
                        timeout=30,
                    )
                    subprocess.run(
                        _scp_cmd(args.ssh_key)
                        + [
                            str(local_shard),
                            str(script_path),
                            f"{ssh_user}@{host}:{remote_base}/",
                        ],
                        check=True,
                        capture_output=True,
                        timeout=45,
                    )

                    worker_cmd = [
                        "python3", "-u", remote_script,
                        "--worker-shard", remote_shard,
                        "--worker-out", remote_res,
                        "--binary", args.binary,
                        "--db", args.db,
                        "--workers", str(workers),
                        "--shm-root", f"{remote_base}/games",
                        "--timeout", str(args.timeout),
                    ]
                    if args.game_cwd:
                        worker_cmd += ["--game-cwd", args.game_cwd]

                    cmd_str = " ".join(shlex.quote(p) for p in worker_cmd)
                    est_waves = max(1, (len(shard_jobs) + workers - 1) // workers)
                    ssh_timeout = max(int(args.timeout) * est_waves * 2 + 300, 1800)
                    print(
                        f"[eval_w10c_certified] Dispatching {len(shard_jobs)} games -> "
                        f"{vn} ({host}, workers={workers})"
                    )
                    proc = subprocess.run(
                        _ssh_cmd(host, ssh_user, args.ssh_key) + [cmd_str],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=ssh_timeout,
                    )
                    if proc.returncode != 0:
                        tail = (proc.stderr or proc.stdout or "")[-400:].strip()
                        print(f"[eval_w10c_certified] VM {vn} failed (rc={proc.returncode}): {tail}")
                        return vn, None

                    subprocess.run(
                        _scp_cmd(args.ssh_key)
                        + [f"{ssh_user}@{host}:{remote_res}", str(local_res)],
                        check=True,
                        capture_output=True,
                        timeout=60,
                    )
                    subprocess.run(
                        _ssh_cmd(host, ssh_user, args.ssh_key)
                        + [f"rm -rf {shlex.quote(remote_base)}"],
                        check=False,
                        capture_output=True,
                        timeout=30,
                    )
                    data = json.loads(local_res.read_text(encoding="utf-8"))
                    print(
                        f"[eval_w10c_certified] {vn} done: {data['ok']}/{data['total']} ok "
                        f"(fail={data['fail']}, mimalloc={data.get('mimalloc')}) in {data['wall_s']:.1f}s"
                    )
                    return vn, data
                except Exception as exc:
                    print(f"[eval_w10c_certified] VM {vn} exception: {exc}")
                    return vn, None

            failed_vms: set = set()
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(active_vms)) as ex:
                futs = [ex.submit(_dispatch_vm, vm) for vm in active_vms]
                for fut in concurrent.futures.as_completed(futs):
                    vn, data = fut.result()
                    if data is None:
                        failed_vms.add(vn)
                        continue
                    for r in data.get("results", []):
                        jid = r.get("job_id")
                        if jid:
                            completed_by_id[jid] = r

            alive_vms = [v for v in alive_vms if v["name"] not in failed_vms]
            pending_jobs = [
                j
                for j in all_jobs
                if j["job_id"] not in completed_by_id
                or completed_by_id[j["job_id"]].get("parsed") is None
            ]

        wall_s = time.monotonic() - t0

    report = aggregate_certified_results(
        suites=suites,
        all_results=list(completed_by_id.values()),
        n_boot=args.n_boot,
        alpha=0.05,
        rng_seed=42,
        wall_s=wall_s,
        meta=meta,
    )
    summary_json = out_dir / "certified_summary.json"
    summary_md = out_dir / "certified_summary.md"
    summary_json.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    md = render_markdown_table(report)
    summary_md.write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"[eval_w10c_certified] Wrote {summary_json} and {summary_md}")
    missing = int(report["expected_games"]) - int(report["completed_games"])
    return 0 if missing == 0 else 2


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="eval_w10c_certified.py",
        description="Multi-VM parallel certified evaluator for Wave 10C (648 games across 13 suites).",
    )
    # Required / primary orchestrator arguments
    ap.add_argument(
        "--hosts",
        type=str,
        default="",
        help="Comma-separated '[user@]ip:workers' list (e.g. '34.1.2.3:60,34.4.5.6:92').",
    )
    ap.add_argument(
        "--binary",
        type=str,
        default="~/civ5-work/bin/civ5-headless-v3-pgo-avx2-w9d",
        help="Path to civ5-headless binary on remote VMs.",
    )
    ap.add_argument(
        "--major",
        type=str,
        default="~/civ5-work/eval_w10c/policy_major_ema.cvnn",
        help="Path to candidate Wave 10C Major .cvnn on remote VMs.",
    )
    ap.add_argument(
        "--spec-dir",
        type=str,
        default="~/civ5-work/eval_w10c/spec",
        help="Directory of Wave 10C specialist .cvnn weights (tact, diplo, civics, cs, barb).",
    )
    ap.add_argument(
        "--m10-major",
        type=str,
        default="~/civ5-work/eval_w10c/m10_major.cvnn",
        help="Path to M10 baseline Major .cvnn for T200_H2H_M10.",
    )
    ap.add_argument(
        "--m10-spec-dir",
        type=str,
        default="",
        help="Optional M10 specialist directory for shared 0xFFFFFFFF specialists in T200_H2H_M10 (defaults to --spec-dir).",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default="eval_w10c_certified_out",
        help="Local output directory for shard JSONs, certified_summary.json, and certified_summary.md.",
    )
    ap.add_argument(
        "--ssh-key",
        type=str,
        default=DEFAULT_SSH_KEY,
        help=f"SSH private key path (default: {DEFAULT_SSH_KEY}).",
    )
    ap.add_argument(
        "--ssh-user",
        type=str,
        default=os.environ.get("CIV5_SSH_USER", "ubuntu"),
        help="Default SSH username if omitted in --hosts (default: ubuntu).",
    )
    ap.add_argument(
        "--db",
        type=str,
        default=DEFAULT_DB,
        help=f"SQLite equal.db path relative to --game-cwd or absolute (default: {DEFAULT_DB}).",
    )
    ap.add_argument(
        "--game-cwd",
        type=str,
        default="~/civ5-work",
        help="Working directory for civ5-headless on remote VMs (default: ~/civ5-work).",
    )
    ap.add_argument(
        "--seed0",
        type=int,
        default=DEFAULT_SEED0,
        help=f"Base sealed seed offset (default: {DEFAULT_SEED0}).",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Minimum per-game timeout in seconds; auto-scales >= 2.5*turns for T360/T420 (default: 600).",
    )
    ap.add_argument(
        "--n-boot",
        type=int,
        default=5000,
        help="Map-seed clustered bootstrap replicates for 95% CIs (default: 5000).",
    )
    ap.add_argument(
        "--suites",
        type=str,
        default="",
        help="Optional comma-separated subset of suite names to run (default: all 13 suites).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify exact job counts, LPT sharding, canonical CIV5_* env vars, CLI flags, and stats_ci aggregation without SSH.",
    )
    ap.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Skip SSH execution and aggregate existing shard JSONs in --out-dir/shards.",
    )

    # Internal remote worker flags (invoked automatically on each VM)
    ap.add_argument("--worker-shard", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8, help=argparse.SUPPRESS)
    ap.add_argument("--shm-root", type=str, default=None, help=argparse.SUPPRESS)
    return ap


def _select_suites(suites_arg: str) -> List[SuiteSpec]:
    if not suites_arg.strip():
        return list(CERTIFIED_SUITES)
    wanted = [s.strip() for s in suites_arg.split(",") if s.strip()]
    by_name = {sp.name: sp for sp in CERTIFIED_SUITES}
    unknown = [s for s in wanted if s not in by_name]
    if unknown:
        raise SystemExit(
            f"ERROR: unknown suite(s) {unknown}; valid suites: {', '.join(by_name.keys())}"
        )
    return [by_name[s] for s in wanted]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    # Remote worker execution mode (stdlib-only, runs inside /dev/shm)
    if args.worker_shard:
        if not args.worker_out:
            ap.error("--worker-out is required with --worker-shard")
        shm = Path(args.shm_root) if args.shm_root else Path(tempfile.mkdtemp(prefix="w10c_cert_"))
        run_worker_shard(
            shard_json=Path(args.worker_shard),
            out_json=Path(args.worker_out),
            binary=args.binary,
            db_path=args.db,
            workers=args.workers,
            shm_root=shm,
            game_cwd=args.game_cwd,
            timeout=args.timeout,
        )
        return 0

    suites = _select_suites(args.suites)
    if args.dry_run:
        return run_dry_run(args, suites)
    return run_orchestrator(args, suites)


if __name__ == "__main__":
    raise SystemExit(main())
