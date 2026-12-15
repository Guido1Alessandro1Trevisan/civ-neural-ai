#!/usr/bin/env python3
"""P0.3 Full-Game Teacher Ceiling Diagnostics (Hybrid Subsystems & Pure-Neural Receding-Horizon FoW Search).

Two independent, pre-registered P0.3 experiments on matched Turn-0 King seeds (8600001..8600036,
strict HANDICAP_PRINCE neural seat vs HANDICAP_KING opponents):

  1. `--exp hybrid-subs` (uses Wave-13-bit-exact + Bug #51 subsystem-delegation binary):
       - `w7_greedy` (6-seed parity check vs Wave 13 6d7a0e5c88b5)
       - `w7_builtin_prod_buy` (`w7pi05` + built-in city production & purchase)
       - `w7_builtin_res_cit` (`w7pi05` + built-in research & citizens)
       - `w7_builtin_macro` (`w7pi05` + built-in prod, purchase, research & citizens)
       - `w7_builtin_war_pkg` (`w7pi05` + built-in TacticalAI + built-in prod & purchase)
     Measures whether delegating macro/production/combat subsystems from Turn 0 breaks 0/36 King wins
     while retaining w7pi05's Space funnel, directly paired against H10 `w7_greedy` / `tact_sub` / `builtin_ai`.

  2. `--exp receding-search` (uses Wave 13 pinned binary 6d7a0e5c88b5, 100% pure-neural, cp_leak=0):
       - `receding_fow_k6` on 18 matched Turn-0 King seeds (6 Pangaea / 6 Continents / 6 Archipelago):
         Every H=25 turns from T0 -> T330, expands K=6 FoW-legal `w7pi05` continuations
         (cand 0 = greedy T=0.0, cand 1..5 = stochastic T in [0.25, 0.25, 0.35, 0.35, 0.45]),
         scores each 25T endpoint using ONLY player-visible FoW empire state (survival, cities,
         pop, science, prod, military strength, net K/D, Apollo/SS, bankruptcy, unhappiness),
         and commits the winning `.Civ5Save` as the next segment's starting state.
       - `receding_greedy_k1_ctrl` on 3 seeds (1P/1C/1A) verifying segmented save/load continuity.
     Directly measures the pure-neural search-assisted teacher ceiling on full King games before
     investing in P1 DAgger distillation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_h10_teacher_diagnostic as h10  # noqa: E402
import fc_online_actor_worker as worker_mod  # noqa: E402
import fc_tactical_ei_diagnostic as ei  # noqa: E402
import fc_track2_cf_search as t2  # noqa: E402

SUBMASK_ALL_NEURAL = 0x7FFF
SUBMASK_NO_PROD_BUY = SUBMASK_ALL_NEURAL & ~((1 << 1) | (1 << 3))
SUBMASK_NO_RES_CIT = SUBMASK_ALL_NEURAL & ~((1 << 0) | (1 << 2))
SUBMASK_NO_MACRO = SUBMASK_ALL_NEURAL & ~((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3))

HYBRID_ARMS = (
    "w7_builtin_prod_buy",
    "w7_builtin_res_cit",
    "w7_builtin_macro",
    "w7_builtin_war_pkg",
)

MACRO_PLAN_ARMS = (
    "w7_greedy",
    "macro_no_wonder_sci",
    "macro_expand_nc",
    "macro_balanced_defense",
    "macro_military_econ",
)
DEF_SOLV_ARMS = (
    "w7_greedy",
    "macro_balanced_defense",
    "macro_active_solvency",
    "macro_defense_solvency",
)
ALL_MACRO_PLAN_BIAS_ARMS = (
    "macro_no_wonder_sci",
    "macro_expand_nc",
    "macro_balanced_defense",
    "macro_military_econ",
    "macro_active_solvency",
    "macro_defense_solvency",
)
DEFAULT_MACRO_PLAN_STRENGTH = 3.5

DEFAULT_HYBRID_SEEDS_PER_MAP = 12  # 36 Turn-0 King seeds: 8600001..8600036
DEFAULT_SEARCH_SEEDS_PER_MAP = 6   # 18 Turn-0 King seeds (6P/6C/6A)
DEFAULT_SEARCH_TEMPS = (0.0, 0.25, 0.25, 0.35, 0.35, 0.45)


def make_matched_king_seeds(per_map: int, *, seed_base: int = 8600001) -> List[Tuple[int, str]]:
    """Return balanced (seed, map) pairs matching H10's exact 8600001..8600036 mapping."""
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    out: List[Tuple[int, str]] = []
    for i in range(int(per_map) * len(maps)):
        out.append((int(seed_base) + i, maps[i % len(maps)]))
    return out


def build_hybrid_arm_env(
    arm: str,
    *,
    engine_profile: str,
    db_path: str,
    lua_path: str,
    checkpoint: str,
    audit_path: str,
    seed: int,
) -> Dict[str, str]:
    base_arm = "tact_sub" if arm == "w7_builtin_war_pkg" else "w7_greedy"
    env = h10.build_arm_env(
        base_arm,
        engine_profile=engine_profile,
        db_path=db_path,
        lua_path=lua_path,
        checkpoint=checkpoint,
        audit_path=audit_path,
        seed=seed,
        temp=0.0,
        rep=0,
        opp_handicap="HANDICAP_KING",
    )
    if arm == "w7_greedy":
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_ALL_NEURAL)
    elif arm == "w7_builtin_prod_buy":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_PROD_BUY)
    elif arm == "w7_builtin_res_cit":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_RES_CIT)
    elif arm == "w7_builtin_macro":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_MACRO)
    elif arm == "w7_builtin_war_pkg":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_PROD_BUY)
    else:
        raise ValueError(f"Unknown hybrid arm: {arm}")
    return env


def build_macro_plan_arm_env(
    arm: str,
    *,
    engine_profile: str,
    db_path: str,
    lua_path: str,
    checkpoint: str,
    audit_path: str,
    seed: int,
    strength: float = DEFAULT_MACRO_PLAN_STRENGTH,
) -> Dict[str, str]:
    """100% pure-neural legal action space (cp_leak=0, strict FoW) with training/search-time macro plan tilt."""
    env = h10.build_arm_env(
        "w7_greedy",
        engine_profile=engine_profile,
        db_path=db_path,
        lua_path=lua_path,
        checkpoint=checkpoint,
        audit_path=audit_path,
        seed=seed,
        temp=0.0,
        rep=0,
        opp_handicap="HANDICAP_KING",
    )
    env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_ALL_NEURAL)
    if arm == "w7_greedy":
        env["CIV5_FC_PLAN_BIAS"] = "none"
    elif arm in ALL_MACRO_PLAN_BIAS_ARMS:
        env["CIV5_FC_PLAN_BIAS"] = arm
        env["CIV5_FC_PLAN_BIAS_STRENGTH"] = f"{float(strength):.2f}"
        env["CIV5_FC_PLAN_START_TURN"] = "0"
        env["CIV5_FC_PLAN_END_TURN"] = "330"
    else:
        raise ValueError(f"Unknown macro plan arm: {arm}")
    return env


VALID_SCORE_MODES: Tuple[str, ...] = ("legacy", "stage_aware", "critic_v1")


def compute_fow_horizon_score(
    row: Mapping[str, Any],
    score_mode: str = "legacy",
    cur_turn: Optional[int] = None,
) -> float:
    """Strictly FoW-legal player-visible empire value at a receding-horizon checkpoint.

    Uses ONLY Seat-0's own observable state (win/loss, capital/city integrity, own cities/pop/sci/prod,
    own military strength/units, own combat kills/losses, own Apollo/SS, own bankruptcy/unhappiness,
    and FoW-visible own city HP). Zero hidden rival state.

    `score_mode`:
      - `"legacy"`: original linear receding-horizon score (default for full backward compatibility).
      - `"stage_aware"`: log-compresses `net_kd` to prevent skirmish-farming reward hacking,
        steeply upweights science/techs/Apollo/SS conversion once `turn >= 125`, and applies a
        FoW-visible siege/homeland-threat penalty when `min_own_city_hp_frac < 0.85` or `cities_lost > 0`.
    """
    mode = str(score_mode or "legacy").strip().lower()
    if mode not in VALID_SCORE_MODES:
        raise ValueError(f"Unsupported score_mode: {score_mode!r} (expected one of {VALID_SCORE_MODES})")
    if not row.get("ok") or int(row.get("cp_leak", 1)) != 0:
        return -1e9
    if mode == "legacy":
        score = 0.0
        if row.get("official_win"):
            score += 1000.0
        if row.get("dead"):
            score -= 500.0
        if row.get("cap_lost"):
            score -= 200.0
        score -= 30.0 * float(row.get("cities_lost", 0) or 0)
        score += 2.0 * float(row.get("term_cities", 0) or 0)
        score += 0.35 * float(row.get("term_pop", 0) or 0)
        score += 0.12 * float(row.get("term_sci", 0) or 0)
        score += 0.08 * float(row.get("term_prod", 0) or 0)
        score += 1.5 * float(row.get("net_kd", 0) or 0)
        score += 0.6 * float(row.get("term_mil_units", 0) or 0)
        score += 0.01 * float(row.get("term_mil_str", 0) or 0)
        score += 15.0 * float(row.get("apollo", 0) or 0)
        score += 12.0 * float(row.get("ss_parts_added", 0) or 0)
        score -= 0.5 * float(row.get("bankrupt_turns", 0) or 0)
        score -= 0.15 * float(row.get("unhappy_turns", 0) or 0)
        return round(float(score), 4)

    if mode == "critic_v1":
        # Strictly FoW-legal pure-neural Value + 50T/20T Cap-Risk Critic scoring
        # (with hard terminal dominance so real wins/survivals always dominate critic estimates).
        if row.get("official_win"):
            return 1000.0
        if row.get("dead"):
            return -500.0
        if row.get("cap_lost"):
            return -220.0
        wl = row.get("critic_win_logit")
        p50 = row.get("critic_p_cap50")
        p20 = row.get("critic_p_cap20")
        if wl is None or p50 is None or p20 is None:
            return -1e9
        wl_c = max(-12.0, min(12.0, float(wl)))
        p50_c = max(0.0, min(1.0, float(p50)))
        p20_c = max(0.0, min(1.0, float(p20)))
        cities_lost = float(row.get("cities_lost", 0) or 0)
        score = 10.0 * wl_c - 35.0 * p50_c - 25.0 * p20_c - 15.0 * cities_lost
        return round(float(score), 4)

    # stage_aware mode
    if cur_turn is not None:
        turn_val = int(cur_turn)
    elif row.get("cur_turn") is not None:
        turn_val = int(row.get("cur_turn") or 0)
    else:
        turn_val = int(row.get("end_turn", 0) or 0)
    is_late = turn_val >= 125

    score = 0.0
    if row.get("official_win"):
        score += 1000.0
    if row.get("dead"):
        score -= 500.0
    if row.get("cap_lost"):
        score -= 220.0

    cities_lost = float(row.get("cities_lost", 0) or 0)
    score -= 45.0 * cities_lost

    # FoW-visible siege / homeland-threat penalty from own visible city HP fraction
    hp_raw = row.get("min_own_city_hp_frac")
    if hp_raw is None:
        hp_raw = row.get("min_own_city_hp")
    if hp_raw is None:
        hp_raw = row.get("cap_hp_frac")
    if hp_raw is None:
        hp_raw = row.get("cap_hp")
    if hp_raw is not None:
        hp_frac = max(0.0, min(1.0, float(hp_raw)))
        if hp_frac < 0.85:
            score -= 80.0 * (0.85 - hp_frac)
            if hp_frac < 0.50:
                score -= 25.0 * (0.50 - hp_frac)

    net_kd = float(row.get("net_kd", 0) or 0)
    kd_log = math.copysign(math.log1p(abs(net_kd)), net_kd)

    term_sci = float(row.get("term_sci", 0) or 0)
    term_prod = float(row.get("term_prod", 0) or 0)
    term_techs_raw = row.get("term_techs")
    if term_techs_raw is None and is_late:
        term_techs_raw = row.get("t200_techs")
    term_techs = float(term_techs_raw or 0)
    apollo_raw = row.get("apollo_done")
    if apollo_raw is None:
        apollo_raw = row.get("apollo", 0)
    apollo_done = float(apollo_raw or 0)
    ss_parts = float(row.get("ss_parts_added", 0) or 0)

    score += 2.0 * float(row.get("term_cities", 0) or 0)
    score += 0.35 * float(row.get("term_pop", 0) or 0)
    if is_late:
        score += 0.35 * term_sci
        score += 0.10 * term_prod
        score += 2.5 * term_techs
        score += 60.0 * apollo_done
        score += 50.0 * ss_parts
        score += 2.0 * kd_log
        score += 0.35 * float(row.get("term_mil_units", 0) or 0)
        score += 0.005 * float(row.get("term_mil_str", 0) or 0)
    else:
        score += 0.15 * term_sci
        score += 0.08 * term_prod
        score += 0.8 * term_techs
        score += 20.0 * apollo_done
        score += 15.0 * ss_parts
        score += 4.0 * kd_log
        score += 0.6 * float(row.get("term_mil_units", 0) or 0)
        score += 0.01 * float(row.get("term_mil_str", 0) or 0)

    score -= 0.5 * float(row.get("bankrupt_turns", 0) or 0)
    score -= 0.15 * float(row.get("unhappy_turns", 0) or 0)
    return round(float(score), 4)


DEFAULT_EI_RESEED_BUCKETS: Tuple[str, ...] = (
    "ei_reseed_pos",
    "ei_reseed_neg_greedy",
    "ei_ctrl_k1",
)


def load_portfolio_specs(path: Path) -> List[Dict[str, Any]]:
    """Load and validate a JSON portfolio spec list for multi-policy receding-horizon search.

    Each entry requires `name` (str), `checkpoint` (existing .cvfc path), and `temp` (float >= 0).
    Optional `ensemble_weights` (list of existing .cvfc paths) and `ensemble_mode` ('prob'|'logit'|'')
    configure step-level ensembles cleanly under canonical v26 rules. Slot 0 must be greedy (`temp==0.0`).
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError(f"Portfolio config must be a JSON list with >=2 slots: {path}")
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Portfolio slot {idx} must be a dict")
        name = str(item.get("name") or f"slot_{idx}").strip()
        ckpt = Path(str(item.get("checkpoint") or "")).resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Portfolio slot {idx} ({name}) missing checkpoint: {ckpt}")
        temp = float(item.get("temp", 0.0))
        if temp < 0.0:
            raise ValueError(f"Portfolio slot {idx} ({name}) has negative temp={temp}")
        ens_raw = item.get("ensemble_weights") or []
        if not isinstance(ens_raw, list):
            raise ValueError(f"Portfolio slot {idx} ({name}) ensemble_weights must be a list")
        ens_paths: List[str] = []
        for ep in ens_raw:
            p = Path(str(ep)).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Portfolio slot {idx} ({name}) missing ensemble weight: {p}")
            ens_paths.append(str(p))
        ens_mode = str(item.get("ensemble_mode") or "").strip().lower()
        if ens_paths and ens_mode not in ("prob", "logit"):
            ens_mode = "prob"
        if not ens_paths:
            ens_mode = ""
        out.append({
            "name": name,
            "checkpoint": str(ckpt),
            "temp": temp,
            "ensemble_weights": ens_paths,
            "ensemble_mode": ens_mode,
        })
    if float(out[0]["temp"]) != 0.0:
        raise ValueError(f"Portfolio slot 0 must be greedy anchor (temp=0.0), got {out[0]['temp']}")
    return out


def materialize_remote_portfolio(
    specs: Sequence[Mapping[str, Any]],
    remote_weights_dir: str,
) -> Tuple[List[Tuple[Path, str]], List[Dict[str, Any]]]:
    """Deduplicate local .cvfc paths and rewrite portfolio specs for remote VM execution."""
    path_map: Dict[str, str] = {}
    uploads: List[Tuple[Path, str]] = []

    def _reg(local_str: str) -> str:
        resolved = str(Path(local_str).resolve())
        if resolved not in path_map:
            idx = len(uploads)
            p = Path(resolved)
            remote_name = f"port_{idx:02d}_{p.name}"
            path_map[resolved] = f"{remote_weights_dir.rstrip('/')}/{remote_name}"
            uploads.append((p, remote_name))
        return path_map[resolved]

    remote_specs: List[Dict[str, Any]] = []
    for spec in specs:
        remote_specs.append({
            "name": str(spec["name"]),
            "checkpoint": _reg(str(spec["checkpoint"])),
            "temp": float(spec.get("temp", 0.0)),
            "ensemble_weights": [_reg(str(ep)) for ep in (spec.get("ensemble_weights") or [])],
            "ensemble_mode": str(spec.get("ensemble_mode") or ""),
        })
    return uploads, remote_specs


def _handicap_to_diff_id(handicap: str) -> int:
    h = str(handicap or "").strip().upper()
    if "PRINCE" in h:
        return 0
    if "KING" in h:
        return 1
    if "EMPEROR" in h:
        return 2
    if "IMMORTAL" in h:
        return 3
    if "DEITY" in h:
        return 4
    return 1


def _handicap_to_name(handicap: str) -> str:
    h = str(handicap or "").strip().upper()
    if h.startswith("HANDICAP_"):
        return h[len("HANDICAP_"):].lower()
    return h.lower() or "king"


def parse_handicap_specs(
    opp_handicap: str,
    default_seeds_per_map: int,
    seed_base: int,
) -> List[Tuple[str, int, int]]:
    """Parse single handicap ('HANDICAP_EMPEROR') or mixed spec ('HANDICAP_EMPEROR:16,HANDICAP_IMMORTAL:8').

    Returns list of `(handicap, seeds_per_map, block_seed_base)` with strictly disjoint seed blocks.
    """
    raw = str(opp_handicap or "HANDICAP_KING").strip()
    if ":" not in raw and "," not in raw:
        return [(raw, int(default_seeds_per_map), int(seed_base))]
    specs: List[Tuple[str, int, int]] = []
    cur_base = int(seed_base)
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            h_name, spm_s = part.split(":", 1)
            spm = int(spm_s.strip())
        else:
            h_name, spm = part, int(default_seeds_per_map)
        h_name = h_name.strip()
        if not h_name.upper().startswith("HANDICAP_"):
            h_name = f"HANDICAP_{h_name.upper()}"
        specs.append((h_name, spm, cur_base))
        cur_base += max(1000, spm * 3 + 100)
    return specs


def run_segment_rollout(
    *,
    env: Dict[str, str],
    seed: int,
    map_name: str,
    binary: str,
    db_path: str,
    lua_flags: Sequence[str],
    turns: int,
    load_save: Optional[Path] = None,
    save_turn: int = -1,
    save_out: Optional[Path] = None,
    timeout_sec: float = 180.0,
    record_fct1: bool = False,
    ep_id_base: int = 0,
    reseed: bool = False,
    unit_order_keep_prob: float = 0.25,
    diff_id: int = 1,
    score_mode: str = "legacy",
    critic_scorer: Optional[Any] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    gdir = shm_root / f"fc_p0s_{os.getpid()}_s{seed}_{uuid.uuid4().hex[:10]}"
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)
    try:
        db_l = gdir / "equal.db"
        shutil.copyfile(db_path, db_l)
        sc = gdir / "summary.csv"
        ev = gdir / "events.csv"
        wars = gdir / "wars.csv"
        aud = gdir / "audit.json"
        fct1 = gdir / "trace.fct1"

        run_env = dict(env)
        run_env["CIV5_DB_PATH"] = str(db_l)
        run_env["CIV5_FC_AUDIT_PATH"] = str(aud)
        need_critic_fct1 = str(score_mode or "").strip().lower() == "critic_v1"
        if record_fct1 or need_critic_fct1:
            run_env["CIV5_FC_FCT1_PATH"] = str(fct1)
            run_env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"

        cmd = [
            binary,
            "--db", str(db_l),
            "--text-db", "",
            "--logs", "",
            *lua_flags,
            "--map", str(map_name),
            "--size", "WORLDSIZE_SMALL",
            "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE",
            "--players", "6",
            "--turns", str(int(turns)),
            "--seed", str(int(seed)),
            "--summary", str(sc),
            "--events", str(ev),
            "--wars", str(wars),
        ]
        if save_turn >= 0 and save_out is not None:
            cmd.extend(["--save-turn", str(int(save_turn)), "--save-out", str(save_out)])
        if load_save is not None:
            cmd.extend(["--load-save", str(load_save)])
            if reseed:
                cmd.append("--reseed")

        try:
            proc = subprocess.run(cmd, env=run_env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_sec)
            rc = int(proc.returncode)
            stdout_tail = (proc.stdout or "")[-400:]
        except subprocess.TimeoutExpired:
            rc = 124
            stdout_tail = ""

        aud_info = fc_eval.parse_audit_json(aud, stdout_text=stdout_tail, seat=0)
        require_audit = str(run_env.get("CIV5_FULL_CONTROL_MASK", "0")).strip() not in ("", "0", "0x0")
        cp_leak = int(aud_info.get("cp_leak", 0)) if aud.is_file() else (-1 if require_audit else 0)
        s_info = fc_eval.parse_summary_csv(sc, seat=0) if sc.is_file() else {}
        e_info = fc_eval.parse_events_csv(ev, seat=0) if ev.is_file() else {}
        xr = e_info.get("xray") or {}
        end_turn = int(s_info.get("end_turn", 0) or 0)
        snaps = s_info.get("snapshots") or {}
        term_snap = snaps.get("terminal") or {}
        term_alive = bool(term_snap.get("alive", True))
        term_cities = int(term_snap.get("cities", 0) or 0)
        term_pop = int(term_snap.get("pop", 0) or 0)
        term_sci = float(term_snap.get("sci", 0.0) or 0.0)
        term_prod = float(term_snap.get("prod", 0.0) or 0.0)
        term_mil_str = int(term_snap.get("mil", 0) or 0)
        term_mil_units = int(term_snap.get("units", 0) or 0)
        term_techs = int(term_snap.get("techs", 0) or 0)
        min_own_city_hp_frac: Optional[float] = None
        turn_snaps: Dict[int, Dict[str, Any]] = {}
        true_bkr_turns = 0
        true_bkr_t150 = 0
        if sc.is_file():
            import csv as _csv
            with open(sc, "r", encoding="utf-8") as fp:
                last_r = None
                for rr in _csv.DictReader(fp):
                    _p_raw = rr.get("player", -1)
                    if _p_raw in ("", None):
                        continue
                    try:
                        _p_id = int(float(_p_raw))
                    except (TypeError, ValueError):
                        continue
                    if _p_id == 0:
                        last_r = rr
                        t_i = int(float(rr.get("turn", -1) or -1))
                        g_v = float(rr.get("gold", 0) or 0)
                        gpt_v = float(rr.get("gold_per_turn", 0) or 0)
                        al_v = int(float(rr.get("alive", 1) or 0))
                        if al_v == 1 and g_v <= 0.0 and gpt_v < 0.0:
                            true_bkr_turns += 1
                            if t_i <= 150:
                                true_bkr_t150 += 1
                        if t_i in (50, 100, 150, 200):
                            turn_snaps[t_i] = rr
                if last_r:
                    term_cities = int(float(last_r.get("cities", term_cities) or 0))
                    term_pop = int(float(last_r.get("pop", term_pop) or 0))
                    term_sci = float(last_r.get("sci", last_r.get("science", term_sci)) or 0)
                    term_prod = float(last_r.get("prod", last_r.get("production", term_prod)) or 0)
                    term_mil_str = int(float(last_r.get("mil", last_r.get("mil_might", term_mil_str)) or 0))
                    term_mil_units = int(float(last_r.get("units", term_mil_units) or 0))
                    term_techs = int(float(last_r.get("techs", term_techs) or 0))
                    for _hp_col in ("min_own_city_hp_frac", "min_own_city_hp", "min_city_hp_frac"):
                        if _hp_col in last_r and last_r[_hp_col] not in ("", None):
                            try:
                                min_own_city_hp_frac = round(max(0.0, min(1.0, float(last_r[_hp_col]))), 4)
                                break
                            except ValueError:
                                pass

        def _snap_val(t_key: int, *cols: str) -> Optional[float]:
            rr = turn_snaps.get(t_key)
            if not rr:
                return None
            for col in cols:
                if col in rr and rr[col] not in ("", None):
                    try:
                        return float(rr[col])
                    except ValueError:
                        pass
            return None

        victory_type = str(e_info.get("victory_type", "") or "")
        real_victory = victory_type.upper() not in ("", "CUTOFF", "NONE")
        official_win, winner = h10.seat_official_win(e_info, s_info, seat=0)
        game_over = bool(
            official_win
            or (winner is not None and str(winner) != "" and int(winner) >= 0)
            or real_victory
            or (not term_alive)
        )
        cap_loss_turn = h10.first_capital_loss_turn(ev, seat=0) if ev.is_file() else None
        cap_lost = bool(e_info.get("cap_lost", False) or (cap_loss_turn is not None) or (not term_alive))
        apollo, ss_parts_added, t200_sci_raw = h10.extract_space_and_science(s_info, e_info)
        t100_sci = _snap_val(100, "science", "sci")
        if t100_sci is None:
            t100_sci = (snaps.get("T100") or snaps.get(100) or {}).get("sci")
        if t100_sci is None and end_turn == 100:
            t100_sci = term_sci
        t150_sci = _snap_val(150, "science", "sci")
        if t150_sci is None:
            t150_sci = (snaps.get("T150") or snaps.get(150) or {}).get("sci")
        if t150_sci is None and end_turn == 150:
            t150_sci = term_sci
        t200_sci = _snap_val(200, "science", "sci")
        if t200_sci is None and end_turn >= 200:
            t200_sci = t200_sci_raw
        t100_cities = _snap_val(100, "cities")
        t200_cities = _snap_val(200, "cities")
        t200_wonders = _snap_val(200, "wonders")
        t100_techs = _snap_val(100, "techs")
        t200_techs = _snap_val(200, "techs")
        kills = (
            int(xr.get("units_killed_land", 0) or 0)
            + int(xr.get("units_killed_naval", 0) or 0)
            + int(xr.get("units_killed_embarked", 0) or 0)
        )
        losses = (
            int(xr.get("units_lost_land", 0) or 0)
            + int(xr.get("units_lost_naval", 0) or 0)
            + int(xr.get("units_lost_embarked", 0) or 0)
        )
        mk = int(xr.get("major_combat_kills", 0) or 0)
        ml = int(xr.get("major_combat_losses", 0) or 0)
        bankr = int(s_info.get("bankrupt_turns", 0) or 0)
        unhap = int(s_info.get("unhappy_turns", 0) or 0)
        dead = not term_alive

        row = {
            "ok": (rc == 0) and (cp_leak == 0),
            "rc": rc,
            "cp_leak": cp_leak,
            "end_turn": end_turn,
            "game_over": game_over,
            "official_win": official_win,
            "winner": winner,
            "victory_type": victory_type,
            "dead": dead,
            "cap_lost": cap_lost,
            "cap_loss_turn": cap_loss_turn,
            "cities_lost": int(e_info.get("cities_lost", 0) or 0),
            "kills_total": kills,
            "losses_total": losses,
            "major_kills": mk,
            "major_losses": ml,
            "net_kd": kills - losses,
            "bankrupt_turns": bankr,
            "true_bankrupt_turns": int(true_bkr_turns),
            "true_bankrupt_t150": int(true_bkr_t150),
            "unhappy_turns": unhap,
            "apollo": int(apollo),
            "apollo_done": int(apollo),
            "ss_parts_added": int(ss_parts_added),
            "t50_gold": _snap_val(50, "gold"),
            "t100_gold": _snap_val(100, "gold"),
            "t100_gross_gold": _snap_val(100, "gross_gold"),
            "t100_unit_cost": _snap_val(100, "unit_cost"),
            "t100_pop": _snap_val(100, "population", "pop"),
            "t100_workers": _snap_val(100, "workers"),
            "t100_sci": t100_sci,
            "t150_sci": t150_sci,
            "t200_sci": t200_sci,
            "t100_cities": t100_cities,
            "t200_cities": t200_cities,
            "t200_wonders": t200_wonders,
            "t100_techs": t100_techs,
            "t200_techs": t200_techs,
            "term_cities": term_cities,
            "term_pop": term_pop,
            "term_sci": round(term_sci, 2),
            "term_prod": round(term_prod, 2),
            "term_mil_str": term_mil_str,
            "term_mil_units": term_mil_units,
            "term_techs": int(term_techs),
            "min_own_city_hp_frac": min_own_city_hp_frac,
            "save_exists": bool(save_out is not None and save_out.is_file()),
            "wall_s": round(time.monotonic() - t0, 2),
        }
        if record_fct1 and row["ok"] and fct1.is_file() and fct1.stat().st_size > 0:
            raw_recs = worker_mod.parse_fct1_with_returns(
                fct1,
                {0: 0.0, max(1, end_turn): 0.0},
                seed=int(seed),
                unit_order_keep_prob=float(unit_order_keep_prob),
                micro_keep_prob=1.0,
                rng=np.random.default_rng((int(seed) * 97 + int(ep_id_base)) & 0x7FFFFFFF),
                siege_keep_all=False,
            )
            if min_own_city_hp_frac is None and raw_recs:
                last_rec = raw_recs[-1]
                wf = last_rec.get("world_feat")
                wt = last_rec.get("world_type")
                wm = last_rec.get("world_mask")
                if wf is not None and wt is not None and wm is not None:
                    wf_arr = np.asarray(wf, dtype=np.float32)
                    wt_arr = np.asarray(wt)
                    wm_arr = np.asarray(wm, dtype=bool)
                    if wf_arr.ndim == 2 and wf_arr.shape[1] > 7:
                        own_c = wm_arr & (wt_arr == 3)
                        if bool(np.any(own_c)):
                            hps = wf_arr[own_c, 7]
                            finite_hps = hps[np.isfinite(hps)]
                            if finite_hps.size > 0:
                                min_own_city_hp_frac = round(float(np.clip(np.min(finite_hps), 0.0, 1.0)), 4)
                                row["min_own_city_hp_frac"] = min_own_city_hp_frac
            ep_id = int(seed) * 100 + int(ep_id_base)
            for idx_r, rec in enumerate(raw_recs):
                rec["turn_reward"] = 0.0
                rec["done"] = False
                rec["episode_id"] = ep_id
                rec["ret"] = float(1.0 if not cap_lost else 0.0)
                rec["diff_id"] = int(diff_id)
                rec["behavior_temp"] = 1.0
                rec["cap_risk_20t_label"] = float(1.0 if cap_lost else 0.0)
                rec["cap_risk_20t_valid"] = True
                rec["cf_score"] = float(1.0 if not cap_lost else 0.0)
                rec["cf_group_id"] = int(seed)
                rec["official_outcome"] = int(1 if official_win else (0 if not cap_lost else -1))
                rec["decision_id"] = int(ep_id * 1_000_000 + idx_r)
            row["_recs"] = raw_recs
            row["n_recs"] = len(raw_recs)
        if need_critic_fct1 and row["ok"] and not (official_win or dead or cap_lost):
            if critic_scorer is None:
                raise ValueError("score_mode='critic_v1' requires a loaded critic_scorer (--critic-npz)")
            if fct1.is_file() and fct1.stat().st_size > 0:
                c_out = critic_scorer.score_fct1_last_world(fct1, diff_id=int(diff_id))
                if c_out:
                    row.update(c_out)
        row["fow_score"] = compute_fow_horizon_score(row, score_mode=score_mode)
        return row
    finally:
        shutil.rmtree(gdir, ignore_errors=True)


DEFAULT_MACRO_SEARCH_PLANS: Tuple[str, ...] = (
    "w7_greedy",
    "macro_active_solvency",
    "macro_defense_solvency",
    "macro_balanced_defense",
    "macro_no_wonder_sci",
)


def run_macro_plan_search_game(
    *,
    seed: int,
    map_name: str,
    arm: str,
    plan_arms: Sequence[str],
    plan_strength: float,
    horizon: int,
    max_turns: int,
    binary: str,
    db_path: str,
    lua_root: str,
    lua_flags: Sequence[str],
    checkpoint: str,
    inner_workers: int = 5,
    commit_reseed: bool = True,
) -> Dict[str, Any]:
    """Long-horizon hierarchical macro-plan search over coherent 50-80T strategic regimes.

    At each epoch (`horizon` turns, e.g. 55T), branches deterministic (`temp=0.0`, `cp_leak=0`)
    strategic macro plans inside the pure-neural legal action space, ranks strictly by FoW-legal
    own visible empire score, and (when `commit_reseed=True` and `cur_save is not None`)
    commits the selected plan via an independent `--reseed` continuation from `cur_save` so
    hindsight RNG selection bias is removed.
    """
    t0 = time.monotonic()
    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    sdir = shm_root / f"fc_p0mp_{os.getpid()}_{arm}_s{seed}_{uuid.uuid4().hex[:8]}"
    sdir.mkdir(parents=True, exist_ok=True)
    cur_save: Optional[Path] = None
    cur_turn = 0
    total_mk = total_ml = total_kills = total_losses = 0
    total_bankr = total_true_bkr = total_unhap = 0
    cap_lost_any = False
    cap_loss_turn: Optional[int] = None
    apollo_any = 0
    ss_total = 0
    t100_sci = t150_sci = t200_sci = None
    t100_cities = t200_cities = t200_wonders = None
    cp_leak_sum = 0
    official_win = False
    dead = False
    winner = None
    victory_type = ""
    seg_trace: List[Dict[str, Any]] = []
    plan_picks: List[str] = []

    try:
        seg_idx = 0
        while cur_turn < max_turns:
            step = min(horizon, max_turns - cur_turn)
            target_turn = cur_turn + step
            seg_dir = sdir / f"seg_{seg_idx:02d}"
            seg_dir.mkdir(parents=True, exist_ok=True)
            reseed_seed = int(seed) + 700_000 + seg_idx * 31

            def _run_plan(pi: int, *, use_reseed: bool = False, tag: str = "cand") -> Tuple[int, Dict[str, Any], Path]:
                pname = str(plan_arms[pi])
                run_seed = reseed_seed if use_reseed else int(seed)
                env = build_macro_plan_arm_env(
                    pname,
                    engine_profile=ei.DEFAULT_ENGINE_PROFILE,
                    db_path=db_path,
                    lua_path=lua_root,
                    checkpoint=checkpoint,
                    audit_path="/dev/null",
                    seed=run_seed,
                    strength=plan_strength,
                )
                so = seg_dir / f"{tag}_{pi:02d}.Civ5Save"
                res = run_segment_rollout(
                    env=env,
                    seed=run_seed,
                    map_name=map_name,
                    binary=binary,
                    db_path=db_path,
                    lua_flags=lua_flags,
                    turns=step,
                    load_save=cur_save,
                    save_turn=target_turn,
                    save_out=so,
                    timeout_sec=240.0,
                    reseed=(use_reseed and cur_save is not None),
                )
                return pi, res, so

            if len(plan_arms) == 1:
                best_pi, best_r, best_save = _run_plan(0, use_reseed=(commit_reseed and cur_save is not None), tag="ctrl")
                cand_scores = {str(plan_arms[0]): float(best_r.get("fow_score", -1e9))}
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(inner_workers, len(plan_arms))) as ex:
                    cands = list(ex.map(lambda i: _run_plan(i, use_reseed=False, tag="cand"), range(len(plan_arms))))
                valid = [c for c in cands if c[1].get("ok") and int(c[1].get("cp_leak", 1)) == 0]
                if not valid:
                    return {
                        "ok": False, "arm": arm, "seed": seed, "map": map_name,
                        "end_turn": cur_turn, "cp_leak": 1, "wall_s": round(time.monotonic() - t0, 2),
                    }
                cand_scores = {str(plan_arms[c[0]]): float(c[1]["fow_score"]) for c in valid}
                best_pi, best_r, best_save = max(valid, key=lambda c: (float(c[1]["fow_score"]), -int(c[0] != 0)))
                if commit_reseed and cur_save is not None:
                    _, best_r_rs, best_save_rs = _run_plan(best_pi, use_reseed=True, tag="commit")
                    if best_r_rs.get("ok") and int(best_r_rs.get("cp_leak", 1)) == 0:
                        best_r, best_save = best_r_rs, best_save_rs
                    else:
                        return {
                            "ok": False, "arm": arm, "seed": seed, "map": map_name,
                            "end_turn": cur_turn, "cp_leak": int(best_r_rs.get("cp_leak", 1)),
                            "wall_s": round(time.monotonic() - t0, 2),
                        }

            if not best_r.get("ok") or int(best_r.get("cp_leak", 1)) != 0:
                return {
                    "ok": False, "arm": arm, "seed": seed, "map": map_name,
                    "end_turn": cur_turn, "cp_leak": int(best_r.get("cp_leak", 1)),
                    "wall_s": round(time.monotonic() - t0, 2),
                }

            chosen_plan = str(plan_arms[best_pi])
            plan_picks.append(chosen_plan)
            cp_leak_sum += int(best_r.get("cp_leak", 0))
            total_mk += int(best_r.get("major_kills", 0))
            total_ml += int(best_r.get("major_losses", 0))
            total_kills += int(best_r.get("kills_total", 0))
            total_losses += int(best_r.get("losses_total", 0))
            total_bankr += int(best_r.get("bankrupt_turns", 0))
            total_true_bkr += int(best_r.get("true_bankrupt_turns", 0))
            total_unhap += int(best_r.get("unhappy_turns", 0))
            if best_r.get("cap_lost") and not cap_lost_any:
                cap_lost_any = True
                cap_loss_turn = best_r.get("cap_loss_turn") or best_r.get("end_turn")
            apollo_any = max(apollo_any, int(best_r.get("apollo", 0)))
            ss_total += int(best_r.get("ss_parts_added", 0))
            if best_r.get("t100_sci") is not None and t100_sci is None:
                t100_sci = best_r["t100_sci"]
            if best_r.get("t150_sci") is not None and t150_sci is None:
                t150_sci = best_r["t150_sci"]
            if best_r.get("t200_sci") is not None and t200_sci is None:
                t200_sci = best_r["t200_sci"]
            if best_r.get("t100_cities") is not None and t100_cities is None:
                t100_cities = best_r["t100_cities"]
            if best_r.get("t200_cities") is not None and t200_cities is None:
                t200_cities = best_r["t200_cities"]
            if best_r.get("t200_wonders") is not None and t200_wonders is None:
                t200_wonders = best_r["t200_wonders"]

            seg_trace.append({
                "seg": seg_idx,
                "t_end": int(best_r.get("end_turn", target_turn)),
                "chosen_plan": chosen_plan,
                "cand_scores": cand_scores,
                "commit_score": float(best_r.get("fow_score", 0.0)),
                "term_sci": best_r.get("term_sci"),
                "term_cities": best_r.get("term_cities"),
            })
            if best_r.get("official_win"):
                official_win = True
            if best_r.get("dead"):
                dead = True
            winner = best_r.get("winner")
            victory_type = str(best_r.get("victory_type", "") or "")
            cur_turn = max(cur_turn + 1, int(best_r.get("end_turn", target_turn)))
            if best_r.get("game_over") or cur_turn >= max_turns or not best_save.is_file():
                break
            next_save = sdir / f"committed_{seg_idx:02d}.Civ5Save"
            shutil.copyfile(best_save, next_save)
            if cur_save is not None and cur_save.is_file():
                cur_save.unlink(missing_ok=True)
            shutil.rmtree(seg_dir, ignore_errors=True)
            cur_save = next_save
            seg_idx += 1

        return {
            "ok": True,
            "arm": arm,
            "seed": int(seed),
            "map": str(map_name),
            "end_turn": int(cur_turn),
            "official_win": bool(official_win),
            "winner": winner,
            "victory_type": victory_type,
            "cap_lost": bool(cap_lost_any),
            "cap_loss_turn": cap_loss_turn,
            "dead": bool(dead),
            "kills_total": int(total_kills),
            "losses_total": int(total_losses),
            "major_kills": int(total_mk),
            "major_losses": int(total_ml),
            "net_kd": int(total_kills - total_losses),
            "apollo": int(apollo_any),
            "ss_parts_added": int(ss_total),
            "t100_sci": t100_sci,
            "t150_sci": t150_sci,
            "t200_sci": t200_sci,
            "t100_cities": t100_cities,
            "t200_cities": t200_cities,
            "t200_wonders": t200_wonders,
            "bankrupt_turns": int(total_bankr),
            "true_bankrupt_turns": int(total_true_bkr),
            "unhappy_turns": int(total_unhap),
            "cp_leak": int(cp_leak_sum),
            "segments": len(seg_trace),
            "plan_picks": plan_picks,
            "seg_trace": seg_trace,
            "wall_s": round(time.monotonic() - t0, 2),
        }
    finally:
        shutil.rmtree(sdir, ignore_errors=True)


def run_receding_horizon_game(
    *,
    seed: int,
    map_name: str,
    arm: str,
    temps: Sequence[float],
    horizon: int,
    max_turns: int,
    binary: str,
    db_path: str,
    lua_root: str,
    lua_flags: Sequence[str],
    checkpoint: str,
    inner_workers: int = 6,
    opp_handicap: str = "HANDICAP_KING",
    use_v26_env: bool = False,
    reseed_verify: bool = False,
    reseed_gate_commits: bool = False,
    search_until_turn: int = 0,
    late_horizon: int = 0,
    score_mode: str = "legacy",
    record_ei_reseed: bool = False,
    unit_order_keep_prob: float = 1.0,
    portfolio_specs: Optional[Sequence[Mapping[str, Any]]] = None,
    critic_scorer: Optional[Any] = None,
) -> Dict[str, Any]:
    score_mode = str(score_mode or "legacy").strip().lower()
    if score_mode not in VALID_SCORE_MODES:
        raise ValueError(f"Unsupported score_mode: {score_mode!r} (expected one of {VALID_SCORE_MODES})")
    if score_mode == "critic_v1" and critic_scorer is None:
        raise ValueError("score_mode='critic_v1' requires critic_scorer (--critic-npz)")
    t0 = time.monotonic()
    diff_id = _handicap_to_diff_id(opp_handicap)
    v26_env: Dict[str, str] = {}
    if use_v26_env:
        v26_env = fleet.build_canonical_v26_engine_env({})
        fleet.validate_engine_env_contract(v26_env, temp=0.0)
    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    sdir = shm_root / f"fc_p0rh_{os.getpid()}_{arm}_s{seed}_{uuid.uuid4().hex[:8]}"
    sdir.mkdir(parents=True, exist_ok=True)
    cur_save: Optional[Path] = None
    cur_turn = 0
    total_mk = 0
    total_ml = 0
    total_kills = 0
    total_losses = 0
    total_bankr = 0
    total_unhap = 0
    cap_lost_any = False
    cap_loss_turn: Optional[int] = None
    apollo_any = 0
    ss_total = 0
    t100_sci = None
    t150_sci = None
    t200_sci = None
    t100_cities = None
    t200_cities = None
    t200_wonders = None
    t100_techs = None
    t200_techs = None
    cp_leak_sum = 0
    official_win = False
    dead = False
    winner = None
    victory_type = ""
    seg_trace: List[Dict[str, Any]] = []
    non_greedy_picks = 0
    reseed_checked = 0
    reseed_retained = 0
    reseed_margin_sum = 0.0
    reseed_gated_fallbacks = 0
    slot_pick_counts: Dict[str, int] = {}
    ei_buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in DEFAULT_EI_RESEED_BUCKETS}
    if search_until_turn < 0:
        raise ValueError("search_until_turn must be nonnegative")
    n_cands = len(portfolio_specs) if portfolio_specs else len(temps)
    anchor_ckpt = str(portfolio_specs[0]["checkpoint"]) if portfolio_specs else str(checkpoint)

    try:
        seg_idx = 0
        while cur_turn < max_turns:
            seg_horizon = int(late_horizon) if (int(late_horizon) > 0 and cur_turn >= 125) else int(horizon)
            step = min(seg_horizon, max_turns - cur_turn)
            target_turn = cur_turn + step
            seg_dir = sdir / f"seg_{seg_idx:02d}"
            seg_dir.mkdir(parents=True, exist_ok=True)

            def _eval_cand(ci: int) -> Tuple[int, Dict[str, Any], Path]:
                if portfolio_specs:
                    spec = portfolio_specs[ci]
                    temp = float(spec.get("temp", 0.0))
                    ckpt_ci = str(spec["checkpoint"])
                    ens_w = list(spec.get("ensemble_weights") or [])
                    ens_m = str(spec.get("ensemble_mode") or "")
                else:
                    temp = float(temps[ci])
                    ckpt_ci = str(checkpoint)
                    ens_w = []
                    ens_m = ""
                env = h10.build_arm_env(
                    "w7_greedy" if temp <= 0.0 else "w7_stoch",
                    engine_profile=ei.DEFAULT_ENGINE_PROFILE,
                    db_path=db_path,
                    lua_path=lua_root,
                    checkpoint=ckpt_ci,
                    audit_path="/dev/null",
                    seed=int(seed) + seg_idx * 97 + ci * 13,
                    temp=temp,
                    rep=ci,
                    opp_handicap=opp_handicap,
                )
                if v26_env:
                    env.update(v26_env)
                env.pop("CIV5_FC_ENSEMBLE_WEIGHTS", None)
                env.pop("CIV5_FC_ENSEMBLE_MODE", None)
                if ens_w:
                    env["CIV5_FC_ENSEMBLE_WEIGHTS"] = ":".join(ens_w)
                    env["CIV5_FC_ENSEMBLE_MODE"] = ens_m or "prob"
                if v26_env:
                    fleet.validate_engine_env_contract(env, temp=temp)
                so = seg_dir / f"cand_{ci:02d}.Civ5Save"
                res = run_segment_rollout(
                    env=env,
                    seed=int(seed),
                    map_name=map_name,
                    binary=binary,
                    db_path=db_path,
                    lua_flags=lua_flags,
                    turns=step,
                    load_save=cur_save,
                    save_turn=target_turn,
                    save_out=so,
                    timeout_sec=180.0,
                    record_fct1=bool(record_ei_reseed),
                    ep_id_base=seg_idx * 10 + ci,
                    unit_order_keep_prob=float(unit_order_keep_prob),
                    diff_id=diff_id,
                    score_mode=score_mode,
                    critic_scorer=critic_scorer,
                )
                return ci, res, so

            cand_results: List[Tuple[int, Dict[str, Any], Path]] = []
            # Keep reload boundaries identical to the control. Never search a
            # segment that crosses the intervention cutoff. Keep n_cands fixed
            # so the continuation cannot enter the independent k1 anchor bank.
            search_active = not search_until_turn or target_turn <= search_until_turn
            if n_cands == 1 or not search_active:
                cand_results.append(_eval_cand(0))
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(inner_workers, n_cands)) as ex:
                    cand_results = list(ex.map(_eval_cand, range(n_cands)))

            valid = [c for c in cand_results if c[1].get("ok") and int(c[1].get("cp_leak", 1)) == 0]
            if not valid:
                return {
                    "ok": False, "arm": arm, "seed": seed, "map": map_name,
                    "end_turn": cur_turn, "cp_leak": 1, "wall_s": round(time.monotonic() - t0, 2),
                }
            # Prefer highest FoW score; break ties toward greedy candidate 0
            raw_best_ci, raw_best_r, raw_best_save = max(valid, key=lambda c: (float(c[1]["fow_score"]), -int(c[0] != 0)))

            seg_reseed_margin: Optional[float] = None
            if (
                reseed_verify
                and raw_best_ci != 0
                and raw_best_save.is_file()
                and cand_results[0][2].is_file()
                and not raw_best_r.get("game_over")
                and target_turn < max_turns
            ):
                rs_seed = int(seed) + 50000 + seg_idx * 131
                rs_horizon = int(late_horizon) if (int(late_horizon) > 0 and target_turn >= 125) else int(horizon)
                rs_step = min(rs_horizon, max_turns - target_turn)
                rs_env = h10.build_arm_env(
                    "w7_greedy",
                    engine_profile=ei.DEFAULT_ENGINE_PROFILE,
                    db_path=db_path,
                    lua_path=lua_root,
                    checkpoint=anchor_ckpt,
                    audit_path="/dev/null",
                    seed=rs_seed,
                    temp=0.0,
                    rep=0,
                    opp_handicap=opp_handicap,
                )
                if v26_env:
                    rs_env.update(v26_env)
                rs_best = run_segment_rollout(
                    env=rs_env,
                    seed=rs_seed,
                    map_name=map_name,
                    binary=binary,
                    db_path=db_path,
                    lua_flags=lua_flags,
                    turns=rs_step,
                    load_save=raw_best_save,
                    save_turn=-1,
                    save_out=None,
                    reseed=True,
                    timeout_sec=180.0,
                    diff_id=diff_id,
                    score_mode=score_mode,
                    critic_scorer=critic_scorer,
                )
                rs_greedy = run_segment_rollout(
                    env=rs_env,
                    seed=rs_seed,
                    map_name=map_name,
                    binary=binary,
                    db_path=db_path,
                    lua_flags=lua_flags,
                    turns=rs_step,
                    load_save=cand_results[0][2],
                    save_turn=-1,
                    save_out=None,
                    reseed=True,
                    timeout_sec=180.0,
                    diff_id=diff_id,
                    score_mode=score_mode,
                    critic_scorer=critic_scorer,
                )
                if (
                    rs_best.get("ok")
                    and rs_greedy.get("ok")
                    and int(rs_best.get("cp_leak", 1)) == 0
                    and int(rs_greedy.get("cp_leak", 1)) == 0
                ):
                    reseed_checked += 1
                    seg_reseed_margin = round(
                        float(rs_best["fow_score"]) - float(rs_greedy["fow_score"]), 3
                    )
                    reseed_margin_sum += seg_reseed_margin
                    if float(rs_best["fow_score"]) > float(rs_greedy["fow_score"]):
                        reseed_retained += 1

            reseed_gated_fallback = False
            if (
                reseed_gate_commits
                and reseed_verify
                and raw_best_ci != 0
                and not raw_best_r.get("official_win")
                and not (seg_reseed_margin is not None and seg_reseed_margin > 0.0)
                and cand_results[0][1].get("ok")
                and int(cand_results[0][1].get("cp_leak", 1)) == 0
            ):
                best_ci, best_r, best_save = cand_results[0]
                reseed_gated_fallback = True
                reseed_gated_fallbacks += 1
            else:
                best_ci, best_r, best_save = raw_best_ci, raw_best_r, raw_best_save

            if best_ci != 0:
                non_greedy_picks += 1
            cp_leak_sum += int(best_r.get("cp_leak", 0))
            total_mk += int(best_r.get("major_kills", 0))
            total_ml += int(best_r.get("major_losses", 0))
            total_kills += int(best_r.get("kills_total", 0))
            total_losses += int(best_r.get("losses_total", 0))
            total_bankr += int(best_r.get("bankrupt_turns", 0))
            total_unhap += int(best_r.get("unhappy_turns", 0))
            if best_r.get("cap_lost") and not cap_lost_any:
                cap_lost_any = True
                cap_loss_turn = best_r.get("cap_loss_turn") or best_r.get("end_turn")
            apollo_any = max(apollo_any, int(best_r.get("apollo", 0)))
            ss_total += int(best_r.get("ss_parts_added", 0))
            if best_r.get("t100_sci") is not None and t100_sci is None:
                t100_sci = best_r["t100_sci"]
            if best_r.get("t150_sci") is not None and t150_sci is None:
                t150_sci = best_r["t150_sci"]
            if best_r.get("t200_sci") is not None and t200_sci is None:
                t200_sci = best_r["t200_sci"]
            if best_r.get("t100_cities") is not None and t100_cities is None:
                t100_cities = best_r["t100_cities"]
            if best_r.get("t200_cities") is not None and t200_cities is None:
                t200_cities = best_r["t200_cities"]
            if best_r.get("t200_wonders") is not None and t200_wonders is None:
                t200_wonders = best_r["t200_wonders"]
            if best_r.get("t100_techs") is not None and t100_techs is None:
                t100_techs = best_r["t100_techs"]
            if best_r.get("t200_techs") is not None and t200_techs is None:
                t200_techs = best_r["t200_techs"]

            best_slot_name = str(portfolio_specs[best_ci]["name"]) if portfolio_specs else f"t{float(temps[best_ci]):.2f}"
            slot_pick_counts[best_slot_name] = slot_pick_counts.get(best_slot_name, 0) + 1
            seg_trace.append({
                "seg": seg_idx,
                "t_end": int(best_r.get("end_turn", target_turn)),
                "step_horizon": int(step),
                "best_ci": best_ci,
                "raw_best_ci": raw_best_ci,
                "candidates_run": len(cand_results),
                "best_slot": best_slot_name,
                "best_score": float(best_r["fow_score"]),
                "greedy_score": float(cand_results[0][1]["fow_score"]),
                "reseed_margin": seg_reseed_margin,
                "reseed_gated_fallback": bool(reseed_gated_fallback),
                "term_sci": best_r.get("term_sci"),
                "term_cities": best_r.get("term_cities"),
            })

            if record_ei_reseed:
                best_recs = best_r.pop("_recs", None) or []
                greedy_recs = (cand_results[0][1].pop("_recs", None) or []) if best_ci != 0 else []
                for _ci_drop, _r_drop, _s_drop in cand_results:
                    _r_drop.pop("_recs", None)
                grp_id = int(seed) * 100 + int(seg_idx)
                if n_cands == 1:
                    ep_ctrl = int(seed) * 1000 + int(seg_idx) * 10 + 3
                    for rec in best_recs:
                        rec["episode_id"] = ep_ctrl
                        rec["cf_group_id"] = grp_id
                        rec["cf_score"] = 0.0
                        rec["behavior_temp"] = 0.0
                        rec["diff_id"] = diff_id
                        rec["done"] = False
                    ei_buckets["ei_ctrl_k1"].extend(best_recs)
                elif best_ci != 0 and seg_reseed_margin is not None and seg_reseed_margin > 0.0:
                    ep_pos = int(seed) * 1000 + int(seg_idx) * 10 + 1
                    pos_temp = float(portfolio_specs[best_ci].get("temp", 0.0)) if portfolio_specs else float(temps[best_ci])
                    for rec in best_recs:
                        rec["episode_id"] = ep_pos
                        rec["cf_group_id"] = grp_id
                        rec["cf_score"] = float(seg_reseed_margin)
                        rec["behavior_temp"] = pos_temp
                        rec["diff_id"] = diff_id
                        rec["done"] = False
                    ei_buckets["ei_reseed_pos"].extend(best_recs)
                    ep_neg = int(seed) * 1000 + int(seg_idx) * 10 + 2
                    for rec in greedy_recs:
                        rec["episode_id"] = ep_neg
                        rec["cf_group_id"] = grp_id
                        rec["cf_score"] = float(-seg_reseed_margin)
                        rec["behavior_temp"] = 0.0
                        rec["diff_id"] = diff_id
                        rec["done"] = False
                    ei_buckets["ei_reseed_neg_greedy"].extend(greedy_recs)

            if best_r.get("official_win"):
                official_win = True
            if best_r.get("dead"):
                dead = True
            winner = best_r.get("winner")
            victory_type = str(best_r.get("victory_type", "") or "")
            cur_turn = max(cur_turn + 1, int(best_r.get("end_turn", target_turn)))
            if best_r.get("game_over") or cur_turn >= max_turns or not best_save.is_file():
                break

            next_save = sdir / f"committed_{seg_idx:02d}.Civ5Save"
            shutil.copyfile(best_save, next_save)
            if cur_save is not None and cur_save.is_file():
                cur_save.unlink(missing_ok=True)
            cur_save = next_save
            shutil.rmtree(seg_dir, ignore_errors=True)
            seg_idx += 1

        out_row: Dict[str, Any] = {
            "ok": True,
            "rc": 0,
            "arm": arm,
            "seed": int(seed),
            "map": map_name,
            "opp_handicap": str(opp_handicap),
            "difficulty": _handicap_to_name(opp_handicap),
            "end_turn": int(cur_turn),
            "official_win": bool(official_win),
            "winner": winner,
            "victory_type": victory_type,
            "dead": bool(dead),
            "cap_lost": bool(cap_lost_any),
            "cap_loss_turn": cap_loss_turn,
            "major_kills": int(total_mk),
            "major_losses": int(total_ml),
            "kills_total": int(total_kills),
            "losses_total": int(total_losses),
            "net_kd": int(total_kills - total_losses),
            "bankrupt_turns": int(total_bankr),
            "unhappy_turns": int(total_unhap),
            "apollo": int(apollo_any),
            "ss_parts_added": int(ss_total),
            "t100_sci": t100_sci,
            "t150_sci": t150_sci,
            "t200_sci": t200_sci,
            "t100_cities": t100_cities,
            "t200_cities": t200_cities,
            "t200_wonders": t200_wonders,
            "t100_techs": t100_techs,
            "t200_techs": t200_techs,
            "cp_leak": int(cp_leak_sum),
            "n_segments": len(seg_trace),
            "non_greedy_picks": int(non_greedy_picks),
            "reseed_checked": int(reseed_checked),
            "reseed_retained": int(reseed_retained),
            "reseed_margin_sum": round(float(reseed_margin_sum), 3),
            "reseed_gate_commits": bool(reseed_gate_commits),
            "search_until_turn": search_until_turn,
            "reseed_gated_fallbacks": int(reseed_gated_fallbacks),
            "score_mode": str(score_mode),
            "horizon": int(horizon),
            "late_horizon": int(late_horizon),
            "slot_pick_counts": dict(slot_pick_counts),
            "seg_trace": seg_trace,
            "wall_s": round(time.monotonic() - t0, 2),
        }
        if record_ei_reseed:
            final_outcome = int(1 if official_win else (0 if not cap_lost_any else -1))
            final_ret = float(1.0 if official_win else (0.5 if not cap_lost_any else 0.0))
            ei_counts: Dict[str, int] = {}
            for bname, brecs in ei_buckets.items():
                per_ep_idx: Dict[int, int] = {}
                for rec in brecs:
                    ep_id = int(rec["episode_id"])
                    idx_r = per_ep_idx.get(ep_id, 0)
                    per_ep_idx[ep_id] = idx_r + 1
                    rec["official_outcome"] = final_outcome
                    rec["ret"] = final_ret
                    rec["cap_risk_20t_label"] = float(1.0 if cap_lost_any else 0.0)
                    rec["decision_id"] = int(ep_id * 100_000 + idx_r)
                ei_counts[bname] = len(brecs)
            out_row["ei_rec_counts"] = ei_counts
            out_row["_ei_recs"] = ei_buckets
        return out_row
    finally:
        shutil.rmtree(sdir, ignore_errors=True)


def run_worker(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lua_flags = worker_mod._discover_lua_flags(Path(args.lua_root))
    si = int(args.shard_idx)
    n_sh = int(args.num_shards)
    rows: List[Dict[str, Any]] = []

    if args.exp == "hybrid-subs":
        seeds36 = make_matched_king_seeds(int(args.seeds_per_map))
        jobs: List[Tuple[str, int, str]] = []
        # 6-seed w7_greedy parity check
        for s, m in make_matched_king_seeds(2):
            jobs.append(("w7_greedy", s, m))
        for arm in HYBRID_ARMS:
            for s, m in seeds36:
                jobs.append((arm, s, m))
        my_jobs = [j for i, j in enumerate(jobs) if (i % n_sh) == si]
        print(f"[p0-ceiling shard {si}/{n_sh}] hybrid-subs jobs={len(my_jobs)}", flush=True)

        def _run_h(job: Tuple[str, int, str]) -> Dict[str, Any]:
            arm, seed, map_name = job
            env = build_hybrid_arm_env(
                arm,
                engine_profile=ei.DEFAULT_ENGINE_PROFILE,
                db_path=args.db_path,
                lua_path=args.lua_root,
                checkpoint=args.checkpoint,
                audit_path="/dev/null",
                seed=seed,
            )
            r = run_segment_rollout(
                env=env,
                seed=seed,
                map_name=map_name,
                binary=args.binary,
                db_path=args.db_path,
                lua_flags=lua_flags,
                turns=330,
                load_save=None,
                save_turn=-1,
                save_out=None,
                timeout_sec=420.0,
            )
            r["arm"] = arm
            r["seed"] = int(seed)
            r["map"] = str(map_name)
            return r

        if my_jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(args.workers), len(my_jobs))) as ex:
                rows = list(ex.map(_run_h, my_jobs))
    elif args.exp in ("macro-plans", "def-solv"):
        arm_list = DEF_SOLV_ARMS if args.exp == "def-solv" else MACRO_PLAN_ARMS
        seed_base = int(getattr(args, "seed_base", 8600001))
        seeds_eval = make_matched_king_seeds(int(args.seeds_per_map), seed_base=seed_base)
        jobs_m: List[Tuple[str, int, str, bool]] = []
        for arm in arm_list:
            for s, m in seeds_eval:
                jobs_m.append((arm, s, m, False))
        rec_per_map = int(getattr(args, "record_train_per_map", 0))
        if rec_per_map > 0:
            rec_base = int(getattr(args, "record_train_base", 8700001))
            seeds_rec = make_matched_king_seeds(rec_per_map, seed_base=rec_base)
            for arm in arm_list:
                for s, m in seeds_rec:
                    jobs_m.append((arm, s, m, True))
        my_jobs_m = [j for i, j in enumerate(jobs_m) if (i % n_sh) == si]
        print(f"[p0-ceiling shard {si}/{n_sh}] {args.exp} jobs={len(my_jobs_m)} (eval_base={seed_base}, rec_per_map={rec_per_map})", flush=True)

        arm_idx_map = {a: idx + 1 for idx, a in enumerate(arm_list)}

        def _run_m(job: Tuple[str, int, str, bool]) -> Dict[str, Any]:
            arm, seed, map_name, do_rec = job
            env = build_macro_plan_arm_env(
                arm,
                engine_profile=ei.DEFAULT_ENGINE_PROFILE,
                db_path=args.db_path,
                lua_path=args.lua_root,
                checkpoint=args.checkpoint,
                audit_path="/dev/null",
                seed=seed,
                strength=float(getattr(args, "plan_strength", DEFAULT_MACRO_PLAN_STRENGTH)),
            )
            r = run_segment_rollout(
                env=env,
                seed=seed,
                map_name=map_name,
                binary=args.binary,
                db_path=args.db_path,
                lua_flags=lua_flags,
                turns=330,
                load_save=None,
                save_turn=-1,
                save_out=None,
                timeout_sec=420.0,
                record_fct1=do_rec,
                ep_id_base=arm_idx_map[arm],
            )
            r["arm"] = arm
            r["seed"] = int(seed)
            r["map"] = str(map_name)
            r["split"] = "train_record" if do_rec else "eval"
            return r

        if my_jobs_m:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(args.workers), len(my_jobs_m))) as ex:
                raw_out = list(ex.map(_run_m, my_jobs_m))
            recs_by_arm: Dict[str, List[Dict[str, Any]]] = {}
            for r in raw_out:
                recs = r.pop("_recs", None)
                if recs:
                    recs_by_arm.setdefault(str(r["arm"]), []).extend(recs)
                if r.get("split") == "eval":
                    rows.append(r)
            for arm_name, arecs in recs_by_arm.items():
                worker_mod.pack_31key_batch_npz(arecs, out_dir / f"train_{arm_name}_shard_{si:02d}.npz")
                print(f"[p0-ceiling shard {si}] packed train_{arm_name}: {len(arecs)} recs", flush=True)
    elif args.exp == "macro-plan-search":
        seed_base = int(getattr(args, "seed_base", 8800001))
        seeds_mp = make_matched_king_seeds(int(args.seeds_per_map), seed_base=seed_base)
        jobs_mp: List[Tuple[str, int, str, Tuple[str, ...]]] = []
        for s, m in seeds_mp:
            jobs_mp.append(("seg_greedy_ctrl_reseed", s, m, ("w7_greedy",)))
            jobs_mp.append(("macro_plan_search_reseed", s, m, DEFAULT_MACRO_SEARCH_PLANS))
        my_jobs_mp = [j for i, j in enumerate(jobs_mp) if (i % n_sh) == si]
        print(f"[p0-ceiling shard {si}/{n_sh}] macro-plan-search jobs={len(my_jobs_mp)} (horizon={args.horizon}, base={seed_base})", flush=True)
        outer_w = max(1, min(len(my_jobs_mp), max(1, int(args.workers) // 5)))

        def _run_mp(job: Tuple[str, int, str, Tuple[str, ...]]) -> Dict[str, Any]:
            arm, seed, map_name, plans = job
            return run_macro_plan_search_game(
                seed=seed,
                map_name=map_name,
                arm=arm,
                plan_arms=plans,
                plan_strength=float(getattr(args, "plan_strength", DEFAULT_MACRO_PLAN_STRENGTH)),
                horizon=int(args.horizon),
                max_turns=330,
                binary=args.binary,
                db_path=args.db_path,
                lua_root=args.lua_root,
                lua_flags=lua_flags,
                checkpoint=args.checkpoint,
                inner_workers=min(5, max(1, int(args.workers) // max(1, outer_w))),
                commit_reseed=True,
            )

        if my_jobs_mp:
            with concurrent.futures.ThreadPoolExecutor(max_workers=outer_w) as ex:
                rows = list(ex.map(_run_mp, my_jobs_mp))
    elif args.exp == "receding-search":
        seed_base = int(getattr(args, "seed_base", 8600001))
        opp_handicap_raw = str(getattr(args, "opp_handicap", "HANDICAP_KING") or "HANDICAP_KING")
        use_v26_env = bool(getattr(args, "use_v26_env", False))
        reseed_verify = bool(getattr(args, "reseed_verify", False))
        reseed_gate_commits = bool(getattr(args, "reseed_gate_commits", False))
        late_horizon = int(getattr(args, "late_horizon", 0) or 0)
        score_mode = str(getattr(args, "score_mode", "legacy") or "legacy").strip().lower()
        critic_npz_raw = str(getattr(args, "critic_npz", "") or "").strip()
        critic_scorer = None
        if score_mode == "critic_v1":
            if not critic_npz_raw or not Path(critic_npz_raw).is_file():
                raise ValueError(f"--score-mode critic_v1 requires an existing --critic-npz file (got {critic_npz_raw!r})")
            from civ_ai.civ5.models.numpy_value_critic import NumPyValueCritic

            critic_scorer = NumPyValueCritic.from_npz(Path(critic_npz_raw))
        record_ei_reseed = bool(getattr(args, "record_ei_reseed", False))
        unit_keep_prob = float(getattr(args, "unit_keep_prob", 1.0))
        portfolio_cfg_raw = str(getattr(args, "portfolio_config", "") or "").strip()
        port_specs = load_portfolio_specs(Path(portfolio_cfg_raw)) if portfolio_cfg_raw else None
        include_single_k6 = bool(getattr(args, "include_single_k6_baseline", False))
        if (record_ei_reseed or reseed_gate_commits) and not reseed_verify:
            reseed_verify = True
        h_specs = parse_handicap_specs(opp_handicap_raw, int(args.seeds_per_map), seed_base)
        protected = set(range(900001, 900037)) | set(range(970001, 970073))
        jobs_s: List[Tuple[str, int, str, Tuple[float, ...], str, Optional[List[Dict[str, Any]]], bool]] = []
        ctrl_spm_arg = int(getattr(args, "ctrl_seeds_per_map", 1))
        for h_name, spm, block_base in h_specs:
            seeds_blk = make_matched_king_seeds(spm, seed_base=block_base)
            if {s for s, _ in seeds_blk} & protected:
                raise ValueError(f"Refusing to run receding-search on protected seeds (seed_base={block_base})")
            ctrl_spm = spm if (len(h_specs) > 1 and ctrl_spm_arg >= int(args.seeds_per_map)) else min(spm, max(1, ctrl_spm_arg))
            for s, m in make_matched_king_seeds(ctrl_spm, seed_base=block_base):
                jobs_s.append(("receding_greedy_k1_ctrl", s, m, (0.0,), h_name, None, record_ei_reseed))
            if port_specs is not None:
                for s, m in seeds_blk:
                    jobs_s.append(("receding_portfolio_k6", s, m, (), h_name, port_specs, record_ei_reseed))
                if include_single_k6:
                    for s, m in seeds_blk:
                        jobs_s.append(("receding_fow_k6", s, m, DEFAULT_SEARCH_TEMPS, h_name, None, False))
            else:
                for s, m in seeds_blk:
                    jobs_s.append(("receding_fow_k6", s, m, DEFAULT_SEARCH_TEMPS, h_name, None, record_ei_reseed))
        my_jobs_s = [j for i, j in enumerate(jobs_s) if (i % n_sh) == si]
        print(
            f"[p0-ceiling shard {si}/{n_sh}] receding-search jobs={len(my_jobs_s)} "
            f"(base={seed_base}, handicap={opp_handicap_raw}, v26={use_v26_env}, "
            f"reseed_verify={reseed_verify}, reseed_gate_commits={reseed_gate_commits}, "
            f"horizon={int(args.horizon)}, late_horizon={late_horizon}, score_mode={score_mode}, "
            f"record_ei_reseed={record_ei_reseed}, "
            f"portfolio_slots={len(port_specs) if port_specs else 0}, single_k6={include_single_k6})",
            flush=True,
        )
        outer_w = max(1, min(len(my_jobs_s), max(1, int(args.workers) // 6)))

        def _run_s(job: Tuple[str, int, str, Tuple[float, ...], str, Optional[List[Dict[str, Any]]], bool]) -> Dict[str, Any]:
            arm, seed, map_name, temps, h_name, p_specs, rec_ei = job
            is_multi = (len(p_specs) > 1) if p_specs else (len(temps) > 1)
            return run_receding_horizon_game(
                seed=seed,
                map_name=map_name,
                arm=arm,
                temps=temps,
                horizon=int(args.horizon),
                max_turns=330,
                binary=args.binary,
                db_path=args.db_path,
                lua_root=args.lua_root,
                lua_flags=lua_flags,
                checkpoint=args.checkpoint,
                inner_workers=min(6, max(1, int(args.workers) // max(1, outer_w))),
                opp_handicap=h_name,
                use_v26_env=use_v26_env,
                reseed_verify=reseed_verify and is_multi,
                reseed_gate_commits=reseed_gate_commits and is_multi,
                search_until_turn=int(getattr(args, "search_until_turn", 0)),
                late_horizon=late_horizon,
                score_mode=score_mode,
                record_ei_reseed=rec_ei,
                unit_order_keep_prob=unit_keep_prob,
                portfolio_specs=p_specs,
                critic_scorer=critic_scorer,
            )

        if my_jobs_s:
            with concurrent.futures.ThreadPoolExecutor(max_workers=outer_w) as ex:
                raw_rows = list(ex.map(_run_s, my_jobs_s))
            ei_agg: Dict[str, List[Dict[str, Any]]] = {k: [] for k in DEFAULT_EI_RESEED_BUCKETS}
            for r in raw_rows:
                eb = r.pop("_ei_recs", None)
                if isinstance(eb, dict):
                    for k, v in eb.items():
                        if v:
                            ei_agg.setdefault(k, []).extend(v)
                rows.append(r)
            if record_ei_reseed:
                for bname, brecs in ei_agg.items():
                    if brecs:
                        worker_mod.pack_31key_batch_npz(brecs, out_dir / f"train_{bname}_shard_{si:02d}.npz")
                        print(f"[p0-ceiling shard {si}] packed train_{bname}: {len(brecs)} recs", flush=True)
    else:
        raise ValueError(f"Unknown --exp: {args.exp}")

    (out_dir / f"p0_shard_{si:02d}.json").write_text(
        json.dumps({"shard_idx": si, "exp": args.exp, "rows": rows}, indent=2)
    )
    print(f"[p0-ceiling shard {si}] DONE rows={len(rows)}", flush=True)


def summarize_p0(out_dir: Path, *, baseline_h10_dir: Optional[Path] = None) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for p in sorted(out_dir.glob("p0_shard_*.json")):
        d = json.loads(p.read_text())
        rows.extend(d.get("rows") or [])
    arms = sorted({str(r["arm"]) for r in rows})
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in arms}
    summary: Dict[str, Any] = {
        "n_rows": len(rows),
        "arms": {a: h10.summarize_arm_rows(rs) for a, rs in by_arm.items()},
        "paired_vs_h10_w7_greedy": {},
    }
    h10_base: List[Dict[str, Any]] = []
    bdir = baseline_h10_dir or (REPO_ROOT / "runs/h10_teacher_diagnostic_v4_winners")
    if bdir.is_dir():
        for sp in sorted(bdir.glob("shard_*_meta.json")):
            sd = json.loads(sp.read_text())
            for r in sd.get("fullgame_rows") or []:
                if r.get("arm") == "w7_greedy":
                    h10_base.append(r)
    if h10_base:
        for a, rs in by_arm.items():
            summary["paired_vs_h10_w7_greedy"][a] = h10.summarize_paired_vs_base(h10_base, rs)
    if by_arm.get("w7_greedy") and len(by_arm["w7_greedy"]) >= 12:
        summary["paired_vs_matched_w7_greedy"] = {
            a: h10.summarize_paired_vs_base(by_arm["w7_greedy"], rs)
            for a, rs in by_arm.items() if a != "w7_greedy"
        }
    # Macro curve summary per arm (alive seats)
    macro_curves: Dict[str, Dict[str, Any]] = {}
    for a, rs in by_arm.items():
        mc: Dict[str, Any] = {}
        for col in ("t100_cities", "t200_cities", "t100_sci", "t150_sci", "t200_sci", "t200_wonders", "t100_techs", "t200_techs", "unhappy_turns"):
            vals = [float(r[col]) for r in rs if r.get("ok") and r.get(col) is not None]
            if vals:
                mc[col] = round(float(np.mean(vals)), 2)
        if mc:
            macro_curves[a] = mc
    if macro_curves:
        summary["macro_curves"] = macro_curves
    # Oracle portfolio best-of-macro-plans per seed (upper bound for multi-plan branching)
    macro_plan_rows = [r for r in rows if r.get("ok") and str(r.get("arm", "")).startswith("macro_")]
    if macro_plan_rows:
        by_seed: Dict[int, List[Dict[str, Any]]] = {}
        for r in macro_plan_rows:
            by_seed.setdefault(int(r["seed"]), []).append(r)
        any_win = sum(1 for rs in by_seed.values() if any(r.get("official_win") for r in rs))
        any_keep_cap = sum(1 for rs in by_seed.values() if any(not r.get("cap_lost") for r in rs))
        summary["macro_portfolio_oracle"] = {
            "n_seeds": len(by_seed),
            "any_plan_wins": any_win,
            "any_plan_win_pct": round(100.0 * any_win / max(1, len(by_seed)), 2),
            "any_plan_cap_kept": any_keep_cap,
            "any_plan_cap_kept_pct": round(100.0 * any_keep_cap / max(1, len(by_seed)), 2),
        }
    # The segmented K=1 greedy arm is the matched control: it shares the save/reload path (Bug #26 reload
    # divergence) that the unsegmented H10 baseline does not.
    if by_arm.get("receding_greedy_k1_ctrl"):
        summary["paired_vs_segmented_k1_ctrl"] = {
            a: h10.summarize_paired_vs_base(by_arm["receding_greedy_k1_ctrl"], rs)
            for a, rs in by_arm.items() if a != "receding_greedy_k1_ctrl"
        }
    if by_arm.get("receding_fow_k6") and by_arm.get("receding_portfolio_k6"):
        summary["paired_portfolio_vs_single_k6"] = h10.summarize_paired_vs_base(
            by_arm["receding_fow_k6"], by_arm["receding_portfolio_k6"]
        )
    slot_agg: Dict[str, Dict[str, int]] = {}
    for a, rs in by_arm.items():
        cnts: Dict[str, int] = {}
        for r in rs:
            if not r.get("ok"):
                continue
            for sname, c in (r.get("slot_pick_counts") or {}).items():
                cnts[str(sname)] = cnts.get(str(sname), 0) + int(c)
        if cnts:
            slot_agg[a] = cnts
    if slot_agg:
        summary["slot_pick_counts"] = slot_agg
    reseed_summary: Dict[str, Any] = {}
    for a, rs in by_arm.items():
        chk = sum(int(r.get("reseed_checked", 0) or 0) for r in rs if r.get("ok"))
        ret = sum(int(r.get("reseed_retained", 0) or 0) for r in rs if r.get("ok"))
        msum = sum(float(r.get("reseed_margin_sum", 0.0) or 0.0) for r in rs if r.get("ok"))
        fb = sum(int(r.get("reseed_gated_fallbacks", 0) or 0) for r in rs if r.get("ok"))
        if chk > 0 or fb > 0:
            reseed_summary[a] = {
                "reseed_checked": chk,
                "reseed_retained": ret,
                "reseed_retention_frac": round(ret / float(chk), 4) if chk > 0 else 0.0,
                "reseed_mean_margin": round(msum / float(chk), 3) if chk > 0 else 0.0,
                "reseed_gated_fallbacks": fb,
            }
    if reseed_summary:
        summary["reseed_verification"] = reseed_summary
    score_modes_seen = sorted({str(r.get("score_mode")) for r in rows if r.get("score_mode")})
    late_horizons_seen = sorted({int(r.get("late_horizon", 0) or 0) for r in rows if "late_horizon" in r})
    gate_flags_seen = sorted({bool(r.get("reseed_gate_commits", False)) for r in rows if "reseed_gate_commits" in r})
    if score_modes_seen or late_horizons_seen or gate_flags_seen:
        summary["search_provenance"] = {
            "score_modes": score_modes_seen,
            "late_horizons": late_horizons_seen,
            "reseed_gate_commits": gate_flags_seen,
        }
    diffs = sorted({str(r.get("difficulty") or "") for r in rows if r.get("difficulty")})
    if len(diffs) > 1:
        by_diff: Dict[str, Any] = {}
        for dname in diffs:
            d_rows = [r for r in rows if r.get("difficulty") == dname]
            d_by_arm = {a: [r for r in d_rows if r["arm"] == a] for a in sorted({str(r["arm"]) for r in d_rows})}
            entry: Dict[str, Any] = {
                "arms": {a: h10.summarize_arm_rows(rs) for a, rs in d_by_arm.items()},
            }
            if d_by_arm.get("receding_greedy_k1_ctrl"):
                entry["paired_vs_segmented_k1_ctrl"] = {
                    a: h10.summarize_paired_vs_base(d_by_arm["receding_greedy_k1_ctrl"], rs)
                    for a, rs in d_by_arm.items() if a != "receding_greedy_k1_ctrl"
                }
            if d_by_arm.get("receding_fow_k6") and d_by_arm.get("receding_portfolio_k6"):
                entry["paired_portfolio_vs_single_k6"] = h10.summarize_paired_vs_base(
                    d_by_arm["receding_fow_k6"], d_by_arm["receding_portfolio_k6"]
                )
            by_diff[dname] = entry
        summary["by_difficulty"] = by_diff
    return summary


def launch_fleet(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"p0ceil_{args.exp.replace('-', '')}_{int(time.time())}"
    owner = f"fc_p0ceil:{os.getpid()}"
    claims_dir = fleet.DEFAULT_CLAIMS_DIR
    ckpt = Path(args.checkpoint).resolve()
    binary_local = Path(args.binary).resolve()
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
    assert binary_local.is_file(), f"Missing binary: {binary_local}"
    portfolio_cfg_raw = str(getattr(args, "portfolio_config", "") or "").strip()
    local_port_specs = load_portfolio_specs(Path(portfolio_cfg_raw)) if portfolio_cfg_raw else None

    claimed: List[Tuple[str, str]] = []
    started: List[Tuple[str, str]] = []
    status: Dict[str, Any] = {"run_id": run_id, "exp": args.exp, "state": "booting", "ts": time.time()}

    def _write_status(state: str, **extra: Any) -> None:
        status.update(state=state, ts=time.time(), **extra)
        (out_dir / "launch_status.json").write_text(json.dumps(status, indent=2))

    _write_status("booting")
    with fleet._termination_signal_guard(f"p0ceil_{args.exp}"):
        try:
            _t, claimed, owner = fleet.select_and_claim_vms(
                vms=int(args.vms) + 4,
                use_claims=True,
                claims_dir=claims_dir,
                claim_owner=owner,
                claim_ttl_sec=3600.0,
                note=f"p0_teacher_ceiling_{args.exp}",
            )
            started = list(claimed)
            def _safe_prep(nz: Tuple[str, str]) -> Dict[str, Any]:
                try:
                    return fleet._start_and_prepare_vm(
                        nz[0], nz[1], binary=str(binary_local), checkpoint=ckpt, champion=None, run_id=run_id
                    )
                except Exception as exc:
                    print(f"[p0-ceiling] VM {nz[0]} prep failed ({exc}); skipping.", flush=True)
                    return {"name": nz[0], "zone": nz[1], "usable": False}

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(claimed) or 1) as ex:
                infos = list(ex.map(_safe_prep, claimed))
            only_shards_raw = str(getattr(args, "only_shards", "") or "").strip()
            only_shards = [int(x) for x in only_shards_raw.split(",") if x.strip()] if only_shards_raw else []
            max_vms = len(only_shards) if only_shards else int(args.vms)
            usable = [i for i in infos if i and i.get("usable")][:max_vms]
            use_names = {i["name"] for i in usable}
            spare = [nz for nz in claimed if nz[0] not in use_names]
            if spare:
                fleet._stop_vms_checked(spare)
                fleet.release_vm_claims(spare, claims_dir=claims_dir, owner=owner)
                started = fleet.without_released_vms(started, spare)
                claimed = fleet.without_released_vms(claimed, spare)
            if not usable:
                _write_status("failed_no_vms")
                return 3

            if only_shards:
                if len(usable) < len(only_shards):
                    _write_status("failed_insufficient_vms")
                    return 3
                shard_pairs = list(zip(only_shards, usable))
                n_sh = int(getattr(args, "total_shards", 0) or 0) or (max(only_shards) + 1)
            else:
                n_sh = len(usable)
                shard_pairs = list(enumerate(usable))
            _write_status("running", vms=[i["name"] for i in usable], num_shards=n_sh)
            print(f"[p0-ceiling] {len(usable)} VMs usable (num_shards={n_sh}): {[i['name'] for i in usable]}", flush=True)

            def _prep_and_run(si_info: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
                si, info = si_info
                ip, rr = info["ip"], info["remote_root"]
                ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
                code_cmd = f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - scripts src | {ssh} 'tar -C {rr} -xf -'"
                subprocess.run(["bash", "-c", code_cmd], check=True, timeout=600)
                port_flag = ""
                if local_port_specs is not None:
                    uploads, remote_specs = materialize_remote_portfolio(local_port_specs, f"{rr}/weights")
                    stage_dir = out_dir / f"_portfolio_stage_{si:02d}"
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    stage_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        staged_paths: List[Path] = []
                        for lp, rname in uploads:
                            sp = stage_dir / rname
                            os.symlink(lp, sp)
                            staged_paths.append(sp)
                        rjson = stage_dir / "portfolio_remote.json"
                        rjson.write_text(json.dumps(remote_specs, indent=2) + "\n", encoding="utf-8")
                        staged_paths.append(rjson)
                        fleet._scp_to(staged_paths, ip, f"{rr}/weights")
                    finally:
                        shutil.rmtree(stage_dir, ignore_errors=True)
                    port_flag = (
                        f"--portfolio-config {rr}/weights/portfolio_remote.json "
                        f"{'--include-single-k6-baseline ' if getattr(args, 'include_single_k6_baseline', False) else ''}"
                    )
                critic_flag = ""
                critic_npz_arg = str(getattr(args, "critic_npz", "") or "").strip()
                if critic_npz_arg:
                    critic_lp = Path(critic_npz_arg).resolve()
                    if not critic_lp.is_file():
                        raise FileNotFoundError(f"--critic-npz not found: {critic_lp}")
                    fleet._scp_to([critic_lp], ip, f"{rr}/weights")
                    critic_flag = f"--critic-npz {rr}/weights/{critic_lp.name} "
                remote_cmd = (
                    f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src "
                    f"LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2 "
                    f"python3 -u scripts/fc_p0_teacher_ceiling.py --mode worker "
                    f"--exp {args.exp} --shard-idx {si} --num-shards {n_sh} "
                    f"--out-dir {rr}/out --binary {info['binary']} "
                    f"--checkpoint {rr}/weights/{ckpt.name} "
                    f"--db-path {fleet.DEFAULT_DB} --lua-root {fleet.DEFAULT_LUA} "
                    f"--seeds-per-map {int(args.seeds_per_map)} --ctrl-seeds-per-map {int(args.ctrl_seeds_per_map)} "
                    f"--horizon {int(args.horizon)} --late-horizon {int(getattr(args, 'late_horizon', 0) or 0)} "
                    f"--search-until-turn {int(getattr(args, 'search_until_turn', 0))} "
                    f"--score-mode {str(getattr(args, 'score_mode', 'legacy') or 'legacy')} "
                    f"{critic_flag}"
                    f"--seed-base {int(args.seed_base)} --record-train-base {int(args.record_train_base)} --record-train-per-map {int(args.record_train_per_map)} "
                    f"--plan-strength {float(args.plan_strength):.2f} "
                    f"--opp-handicap {str(getattr(args, 'opp_handicap', 'HANDICAP_KING'))} "
                    f"{'--use-v26-env ' if getattr(args, 'use_v26_env', False) else ''}"
                    f"{'--reseed-verify ' if getattr(args, 'reseed_verify', False) else ''}"
                    f"{'--reseed-gate-commits ' if getattr(args, 'reseed_gate_commits', False) else ''}"
                    f"{'--record-ei-reseed ' if getattr(args, 'record_ei_reseed', False) else ''}"
                    f"{port_flag}"
                    f"--unit-keep-prob {float(getattr(args, 'unit_keep_prob', 1.0)):.3f} "
                    f"--workers {int(args.workers)}"
                )
                r = subprocess.run([*fleet._ssh_base(ip), remote_cmd], capture_output=True, text=True, timeout=3000)
                (out_dir / f"shard_{si:02d}.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or ""))
                pulled = False
                try:
                    fleet._scp_from(ip, f"{rr}/out/p0_shard_{si:02d}.json", out_dir / f"p0_shard_{si:02d}.json")
                    pulled = True
                except Exception as exc:
                    print(f"[p0-ceiling] shard {si} pull failed: {exc}", flush=True)
                if int(args.record_train_per_map) > 0:
                    rec_arms = DEF_SOLV_ARMS if args.exp == "def-solv" else MACRO_PLAN_ARMS
                    for aname in rec_arms:
                        try:
                            fleet._scp_from(ip, f"{rr}/out/train_{aname}_shard_{si:02d}.npz", out_dir / f"train_{aname}_shard_{si:02d}.npz")
                        except Exception:
                            pass
                if bool(getattr(args, "record_ei_reseed", False)):
                    for bname in DEFAULT_EI_RESEED_BUCKETS:
                        try:
                            fleet._scp_from(ip, f"{rr}/out/train_{bname}_shard_{si:02d}.npz", out_dir / f"train_{bname}_shard_{si:02d}.npz")
                        except Exception:
                            pass
                return {"shard": si, "vm": info["name"], "rc": r.returncode, "pulled": pulled}

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(shard_pairs)) as ex:
                sh_res = list(ex.map(_prep_and_run, shard_pairs))

            merged_train: Dict[str, int] = {}
            if int(args.record_train_per_map) > 0:
                rec_arms = DEF_SOLV_ARMS if args.exp == "def-solv" else MACRO_PLAN_ARMS
                for aname in rec_arms:
                    parts = sorted(out_dir.glob(f"train_{aname}_shard_*.npz"))
                    if parts:
                        merged_train[aname] = ei.merge_npz_files(parts, out_dir / f"train_{aname}.npz")
            if bool(getattr(args, "record_ei_reseed", False)):
                for bname in DEFAULT_EI_RESEED_BUCKETS:
                    parts = sorted(out_dir.glob(f"train_{bname}_shard_*.npz"))
                    if parts:
                        merged_train[bname] = ei.merge_npz_files(parts, out_dir / f"train_{bname}.npz")
            summary = summarize_p0(out_dir)
            summary["exp"] = args.exp
            summary["seed_base"] = int(args.seed_base)
            summary["score_mode"] = str(getattr(args, "score_mode", "legacy") or "legacy")
            summary["horizon"] = int(args.horizon)
            summary["late_horizon"] = int(getattr(args, "late_horizon", 0) or 0)
            summary["search_until_turn"] = int(getattr(args, "search_until_turn", 0))
            summary["reseed_gate_commits"] = bool(getattr(args, "reseed_gate_commits", False))
            if merged_train:
                summary["merged_train_rows"] = merged_train
            summary["shards"] = sh_res
            (out_dir / "p0_summary.json").write_text(json.dumps(summary, indent=2))
            _write_status("done", vms=[i["name"] for i in usable], num_shards=n_sh, shards=sh_res)
            print(json.dumps(summary, indent=2), flush=True)
            return 0 if all(s["rc"] == 0 and s["pulled"] for s in sh_res) else 1
        finally:
            td = {}
            if started:
                td["stop"] = fleet._stop_vms_checked(started)
            if claimed:
                td["release"] = fleet.release_vm_claims(claimed, claims_dir=claims_dir, owner=owner)
            (out_dir / "teardown.json").write_text(json.dumps(td, indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="P0.3 Full-Game Teacher Ceiling Diagnostics")
    ap.add_argument("--mode", choices=["worker", "launch", "summarize"], default="launch")
    ap.add_argument("--exp", choices=["hybrid-subs", "receding-search", "macro-plans", "def-solv", "macro-plan-search"], required=True)
    ap.add_argument("--plan-strength", type=float, default=DEFAULT_MACRO_PLAN_STRENGTH)
    ap.add_argument("--seed-base", type=int, default=8600001)
    ap.add_argument("--record-train-base", type=int, default=8700001)
    ap.add_argument("--record-train-per-map", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--binary", default=ei.DEFAULT_BINARY)
    ap.add_argument("--checkpoint", default=ei.DEFAULT_W7_CKPT)
    ap.add_argument("--db-path", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--seeds-per-map", type=int, default=12)
    ap.add_argument("--ctrl-seeds-per-map", type=int, default=1,
                    help="Seeds per map for the segmented K=1 greedy control (set equal to --seeds-per-map for a fully paired control).")
    ap.add_argument("--horizon", type=int, default=25)
    ap.add_argument("--late-horizon", type=int, default=0,
                    help="Optional longer receding horizon (e.g. 40 turns) once cur_turn >= 125; 0 uses --horizon throughout")
    ap.add_argument("--score-mode", choices=list(VALID_SCORE_MODES), default="legacy",
                    help="FoW receding-horizon scoring mode (legacy, stage_aware, or critic_v1)")
    ap.add_argument("--critic-npz", default="",
                    help="Pure-NumPy Value+CapRisk critic .npz bundle (required for --score-mode critic_v1)")
    ap.add_argument("--vms", type=int, default=12)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--only-shards", default="", help="Comma-separated shard indices to rerun")
    ap.add_argument("--total-shards", type=int, default=0, help="Total shard count when using --only-shards")
    ap.add_argument("--opp-handicap", default="HANDICAP_KING", help="Opponent handicap (e.g. HANDICAP_EMPEROR or HANDICAP_EMPEROR:16,HANDICAP_IMMORTAL:8)")
    ap.add_argument("--use-v26-env", action="store_true", help="Enforce canonical v26 pure-neural engine env (Bug #312 guard)")
    ap.add_argument("--reseed-verify", action="store_true", help="Verify non-greedy receding segments under independent --reseed RNG")
    ap.add_argument("--search-until-turn", type=int, default=0,
                    help="Search only segments ending by this turn, then run slot zero alone (0 means unlimited)")
    ap.add_argument("--reseed-gate-commits", action="store_true",
                    help="Only commit non-greedy receding picks when reseed_margin > 0; otherwise fall back to slot-0 anchor (mandatory for Iter-2+ runs)")
    ap.add_argument("--record-ei-reseed", action="store_true", help="Record 31-key .npz shards for reseed-verified positive, same-save rejected greedy, and k1 control")
    ap.add_argument("--unit-keep-prob", type=float, default=1.0, help="Unit-order retention probability when --record-ei-reseed is active (default 1.0)")
    ap.add_argument("--portfolio-config", default="", help="Optional JSON list of multi-policy portfolio candidate slots for receding-search")
    ap.add_argument("--include-single-k6-baseline", action="store_true", help="Also run matched single-policy receding_fow_k6 alongside receding_portfolio_k6")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.mode == "worker":
        run_worker(args)
        return 0
    if args.mode == "summarize":
        print(json.dumps(summarize_p0(Path(args.out_dir)), indent=2))
        return 0
    return launch_fleet(args)


if __name__ == "__main__":
    raise SystemExit(main())
