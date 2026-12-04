#!/usr/bin/env python3
"""3-Rung Evaluation Chain for Civ 5 Neural AI v2.

Supports:
  - Rung 1 (Fair vs. r3): Mirror-pair H2H on HANDICAP_PRINCE parity across
    Pangaea / Continents / Archipelago with win%, Elo delta, Paired-Seed GSPRT,
    captures/game, and victory type breakdown.
  - Rung 2 (Handicap Ladder): 0-buff Neural AI (HANDICAP_PRINCE) vs. cheating
    Vox Populi r3 at King -> Emperor -> Immortal -> Deity bonuses (via
    `CIV5_NN_OPPONENT_HANDICAP`, see `handicap_eval.diff`) across maps.
  - Rung 3 (League Ladder): Round-robin mirror-pair Elo tournament across past
    champions + candidate + r3 baseline, computing Bradley-Terry MLE Elo
    ratings + 95% CIs. Detects `.cvnn` version (v1 vs v2) and supports optional
    `--v1-binary` to place v1 checkpoints on the same r3-anchored Elo ladder.

Writes clean Markdown (`eval_report.md`) and JSON (`eval_report.json`) outputs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import shlex
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure local repo `src/` is importable so `compute_vts_winner_from_summary` stays one source of truth
_EVAL_SRC_ROOT = Path(__file__).resolve().parents[3]
if _EVAL_SRC_ROOT.name == "src" and str(_EVAL_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_EVAL_SRC_ROOT))

try:
    from civ_ai.civ5.training.dataset import compute_vts_winner_from_summary
except ImportError:
    def compute_vts_winner_from_summary(
        rows: Sequence[Dict[str, Any]],
        target_turn: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Standalone fallback when `eval_chains.py` is SCP'd to a worker without `src/` on PYTHONPATH."""
        raw_rows = list(rows)
        if not raw_rows:
            return {"vts_valid": False, "vts_leader": -1, "vts_raw": {}, "turn": 0, "players": [], "alive_players": []}
        fields: set = set()
        for r in raw_rows:
            fields.update(r.keys())
        has_vts_cols = all(c in fields for c in ("science", "techs", "population", "cities", "military_might"))
        has_prod = "production" in fields
        has_hap = "happiness" in fields
        has_gold = "gold" in fields
        has_gpt = "gold_per_turn" in fields
        by_turn: Dict[int, Dict[int, Dict[str, float]]] = {}
        players_set = set()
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
        eval_turn = sorted_turns[-1] if target_turn is None else max([t for t in sorted_turns if t <= int(target_turn)], default=sorted_turns[0])
        players = sorted(players_set)
        t_rows = by_turn[eval_turn]
        alive_players = [p for p in players if p in t_rows and t_rows[p]["alive"] > 0.5]
        if (not has_vts_cols) or not alive_players:
            return {"vts_valid": False, "vts_leader": -1, "vts_raw": {}, "turn": eval_turn, "players": players, "alive_players": alive_players}
        core_w = (("science", 0.24), ("techs", 0.10), ("population", 0.15), ("cities", 0.18), ("military_might", 0.18))
        maps = {k: {p: t_rows[p][k] for p in alive_players} for k, _ in core_w}
        tots = {k: sum(m.values()) for k, m in maps.items()}
        if not all(v > 1e-6 for v in tots.values()):
            return {"vts_valid": False, "vts_leader": -1, "vts_raw": {}, "turn": eval_turn, "players": players, "alive_players": alive_players}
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
        return {"vts_valid": True, "vts_leader": int(leader), "vts_raw": vts_raw, "turn": eval_turn, "players": players, "alive_players": alive_players}

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CVNN_MAGIC = 0x4E4E5643  # "CVNN"
CVN3_MAGIC = 0x334E5643  # "CVN3"
EVEN_MASK = "0x55555555"
ODD_MASK = "0xAAAAAAAA"
ALL_SEATS_MASK = "0xFFFFFFFF"
DEFAULT_LINUX_MIMALLOC = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"

DEFAULT_HANDICAPS = (
    "HANDICAP_KING",
    "HANDICAP_EMPEROR",
    "HANDICAP_IMMORTAL",
    "HANDICAP_DEITY",
)

MAP_ALIASES: Dict[str, Tuple[str, str]] = {
    "pangaea": ("Pangaea", "Pangaea.lua"),
    "pangaea.lua": ("Pangaea", "Pangaea.lua"),
    "continents": ("Continents", "Continents.lua"),
    "continents.lua": ("Continents", "Continents.lua"),
    "archipelago": ("Archipelago", "Archipelago.lua"),
    "archipelago.lua": ("Archipelago", "Archipelago.lua"),
}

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
_PAIR_DIR_RE = re.compile(r"^(.+)_([eo])$")


# ---------------------------------------------------------------------------
# Helpers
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


def normalize_map_name(raw: str) -> Tuple[str, str]:
    """Return `(canonical_label, lua_script)` for a map name or alias."""
    s = raw.strip()
    key = s.lower()
    if key in MAP_ALIASES:
        return MAP_ALIASES[key]
    if key.endswith(".lua"):
        label = Path(s).stem.replace("_", " ").title()
        return label, s
    return s.title(), f"{s.title()}.lua"


def normalize_handicap(raw: str) -> str:
    s = raw.strip().upper()
    if not s.startswith("HANDICAP_"):
        s = f"HANDICAP_{s}"
    return s


def handicap_short_label(handicap: str) -> str:
    return handicap.replace("HANDICAP_", "").title()


def inspect_cvnn_header(path: Path) -> Dict[str, Any]:
    """Inspect a `.cvnn` binary file header to distinguish v1, v2, and v3 (CVN3) weights."""
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "valid": False, "error": "file not found"}
    size = p.stat().st_size
    if size < 12:
        return {"path": str(p), "valid": False, "size_bytes": size, "error": "file too small"}
    raw = p.read_bytes()[:12]
    magic, version, num_hooks = struct.unpack("<3I", raw)
    valid = (
        (magic == CVNN_MAGIC and version in (1, 2))
        or (magic == CVN3_MAGIC and version == 3)
    )
    return {
        "path": str(p),
        "name": p.stem,
        "valid": valid,
        "magic": f"0x{magic:08X}",
        "version": int(version),
        "num_hooks": int(num_hooks),
        "size_bytes": int(size),
    }


def win_rate_to_elo_delta(win_rate: float) -> float:
    """Convert win rate in [0, 1] to logistic Elo delta (clamped to [0.01, 0.99])."""
    p = min(max(float(win_rate), 0.01), 0.99)
    return round(400.0 * math.log10(p / (1.0 - p)), 2)


def compute_paired_gsprt(
    pair_wins: int,
    pair_draws: int,
    pair_losses: int,
    p0: float = 0.50,
    p1: float = 0.55,
    alpha: float = 0.05,
    beta: float = 0.05,
    min_pairs_h0: int = 16,
) -> Dict[str, Any]:
    """Paired-seed trinomial GSPRT over EVEN/ODD pairs (outcomes in {0, 0.5, 1}).

    Matches `civ/trainer/monitor.py::update_paired_gsprt` exactly:
      LLR = (N / 2) * ln((s0^2 + eps) / (s1^2 + eps)), eps = 0.05.
    """
    n2 = int(pair_wins)
    n1 = int(pair_draws)
    n0 = int(pair_losses)
    n_pairs = n2 + n1 + n0
    a_bound = round(math.log((1.0 - beta) / alpha), 4)
    b_bound = round(math.log(beta / (1.0 - alpha)), 4)

    if n_pairs <= 0:
        return {
            "n_pairs": 0,
            "pair_wins": 0,
            "pair_draws": 0,
            "pair_losses": 0,
            "llr": 0.0,
            "a_bound": a_bound,
            "b_bound": b_bound,
            "decision": "CONTINUE",
        }

    eps = 0.05
    s0 = (n2 * (1.0 - p0) ** 2 + n1 * (0.5 - p0) ** 2 + n0 * (0.0 - p0) ** 2) / n_pairs
    s1 = (n2 * (1.0 - p1) ** 2 + n1 * (0.5 - p1) ** 2 + n0 * (0.0 - p1) ** 2) / n_pairs
    llr = 0.5 * n_pairs * math.log((s0 + eps) / (s1 + eps))

    if llr >= a_bound:
        decision = "ACCEPT_H1"
    elif llr <= b_bound and n_pairs >= min_pairs_h0:
        decision = "ACCEPT_H0"
    else:
        decision = "CONTINUE"

    return {
        "n_pairs": n_pairs,
        "pair_wins": n2,
        "pair_draws": n1,
        "pair_losses": n0,
        "llr": round(float(llr), 4),
        "a_bound": a_bound,
        "b_bound": b_bound,
        "decision": decision,
    }


# ---------------------------------------------------------------------------
# Game Parsing & Aggregation
# ---------------------------------------------------------------------------
def parse_game_result(gdir: Path) -> Optional[Dict[str, Any]]:
    """Parse a single completed game directory (`summary.csv`, `events.csv`, `job.json`, `stdout.txt`)."""
    summary_path = gdir / "summary.csv"
    job_path = gdir / "job.json"
    rc_path = gdir / "rc"
    if rc_path.exists():
        if rc_path.read_text(encoding="utf-8").strip() != "0":
            return None
    if not summary_path.exists() or not job_path.exists():
        return None

    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    env = job.get("env") or {}
    mask_str = env.get("CIV5_NN_MASK", env.get("CIV5_VARIANT_MASK", "0"))
    mask = int(str(mask_str), 0)

    rows_by_turn: Dict[int, List[Dict[str, str]]] = {}
    try:
        with open(summary_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t = _safe_int(row.get("turn"))
                rows_by_turn.setdefault(t, []).append(row)
    except Exception:
        return None
    if not rows_by_turn:
        return None

    final_turn = max(rows_by_turn.keys())
    final_rows = rows_by_turn[final_turn]
    tot_score = sum(
        max(_safe_float(r.get("score")), 0.0)
        for r in final_rows
        if _safe_float(r.get("alive"), 1.0) > 0.5
    )
    if tot_score <= 1e-6:
        return None

    # Check stdout.txt for explicit game-over victory type & winning team
    victory_type = "Score/TurnLimit"
    winner_pid: Optional[int] = None
    vic_id: Optional[int] = None
    win_team: int = -1
    stdout_path = gdir / "stdout.txt"
    if stdout_path.exists():
        try:
            txt = stdout_path.read_text(encoding="utf-8", errors="ignore")
            m = _GAME_OVER_RE.search(txt)
            if m:
                win_team = int(m.group(2))
                vic_id = int(m.group(3))
                if win_team >= 0:
                    winner_pid = win_team
                if vic_id < 0:
                    victory_type = "Score/TurnLimit"
                else:
                    victory_type = VICTORY_ID_MAP.get(vic_id, f"Victory_{vic_id}")
        except Exception:
            pass

    if winner_pid is None:
        winner_row = max(
            final_rows,
            key=lambda r: _safe_float(r.get("score")) if _safe_float(r.get("alive"), 1.0) > 0.5 else -1.0,
        )
        winner_pid = _safe_int(winner_row.get("player"))

    nn_won = 1 if ((mask >> winner_pid) & 1) else 0

    # Wave 9A: Compute real empire strength VTS winner (single-source-of-truth from dataset.py)
    is_true_victory = (vic_id is not None and vic_id > 0 and win_team >= 0)
    vts_res = compute_vts_winner_from_summary(final_rows)
    vts_valid = bool(vts_res.get("vts_valid", False))
    if is_true_victory:
        vts_winner_pid = winner_pid
    elif vts_valid and int(vts_res.get("vts_leader", -1)) >= 0:
        vts_winner_pid = int(vts_res["vts_leader"])
    else:
        vts_winner_pid = winner_pid
    vts_nn_won = 1 if ((mask >> vts_winner_pid) & 1) else 0

    # Extract T100 & T200 empire metrics per side (NN vs Opp) to expose Wonder-padding vs empire power
    sorted_turns = sorted(rows_by_turn.keys())
    t100_turn = max([t for t in sorted_turns if t <= 100], default=sorted_turns[0])
    t200_turn = max([t for t in sorted_turns if t <= 200], default=final_turn)

    def _side_metric_means(turn_rows: Sequence[Dict[str, str]], col: str) -> Tuple[float, float]:
        nn_vals: List[float] = []
        opp_vals: List[float] = []
        for r in turn_rows:
            pid = _safe_int(r.get("player"))
            val = max(_safe_float(r.get(col)), 0.0) if _safe_float(r.get("alive"), 1.0) > 0.5 else 0.0
            if (mask >> pid) & 1:
                nn_vals.append(val)
            else:
                opp_vals.append(val)
        return (
            float(np.mean(nn_vals)) if nn_vals else 0.0,
            float(np.mean(opp_vals)) if opp_vals else 0.0,
        )

    t100_rows = rows_by_turn[t100_turn]
    t200_rows = rows_by_turn[t200_turn]
    t100_cities_nn, t100_cities_opp = _side_metric_means(t100_rows, "cities")
    t200_cities_nn, t200_cities_opp = _side_metric_means(t200_rows, "cities")
    t200_prod_nn, t200_prod_opp = _side_metric_means(t200_rows, "production")
    t200_sci_nn, t200_sci_opp = _side_metric_means(t200_rows, "science")
    t200_wonders_nn, t200_wonders_opp = _side_metric_means(t200_rows, "wonders")

    nn_shares: List[float] = []
    opp_shares: List[float] = []
    for r in final_rows:
        pid = _safe_int(r.get("player"))
        sh = (
            max(_safe_float(r.get("score")), 0.0) / tot_score
            if _safe_float(r.get("alive"), 1.0) > 0.5
            else 0.0
        )
        if (mask >> pid) & 1:
            nn_shares.append(sh)
        else:
            opp_shares.append(sh)

    captures = 0
    events_path = gdir / "events.csv"
    if events_path.exists():
        try:
            with open(events_path, "r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("type") == "capture":
                        captures += 1
        except Exception:
            pass

    map_raw = str(job.get("map", "Unknown"))
    map_label, _ = normalize_map_name(map_raw)
    pair_key = str(job.get("pair_key", ""))
    side = str(job.get("side", ""))
    if not pair_key or not side:
        m_pair = _PAIR_DIR_RE.match(gdir.name)
        if m_pair:
            pair_key = m_pair.group(1)
            side = m_pair.group(2)

    return {
        "dir": gdir.name,
        "seed": _safe_int(job.get("seed"), 0),
        "map": map_label,
        "pair_key": pair_key,
        "side": side,
        "handicap": str(job.get("opp_handicap") or env.get("CIV5_NN_OPPONENT_HANDICAP") or "HANDICAP_PRINCE"),
        "player_a": str(job.get("player_a", "candidate")),
        "player_b": str(job.get("player_b", "r3_baseline")),
        "final_turn": final_turn,
        "winner_pid": winner_pid,
        "nn_won": nn_won,
        "vts_valid": vts_valid,
        "vts_winner_pid": vts_winner_pid,
        "vts_nn_won": vts_nn_won,
        "t100_cities_nn": round(t100_cities_nn, 3),
        "t100_cities_opp": round(t100_cities_opp, 3),
        "t200_cities_nn": round(t200_cities_nn, 3),
        "t200_cities_opp": round(t200_cities_opp, 3),
        "t200_prod_nn": round(t200_prod_nn, 3),
        "t200_prod_opp": round(t200_prod_opp, 3),
        "t200_sci_nn": round(t200_sci_nn, 3),
        "t200_sci_opp": round(t200_sci_opp, 3),
        "t200_wonders_nn": round(t200_wonders_nn, 3),
        "t200_wonders_opp": round(t200_wonders_opp, 3),
        "nn_mean_share": float(np.mean(nn_shares)) if nn_shares else 0.0,
        "opp_mean_share": float(np.mean(opp_shares)) if opp_shares else 0.0,
        "captures": captures,
        "victory_type": victory_type,
        "is_true_victory": is_true_victory,
    }


def aggregate_h2h_bucket(games: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate H2H metrics (win%, Elo delta, Paired-Seed GSPRT, captures/game, victory breakdown)."""
    n_games = len(games)
    if n_games == 0:
        return {
            "games": 0,
            "nn_wins": 0,
            "opp_wins": 0,
            "win_rate": 0.0,
            "elo_delta": 0.0,
            "vts_nn_wins": 0,
            "vts_opp_wins": 0,
            "vts_win_rate": 0.0,
            "vts_elo_delta": 0.0,
            "t100_cities_nn": 0.0,
            "t100_cities_opp": 0.0,
            "t200_cities_nn": 0.0,
            "t200_cities_opp": 0.0,
            "t200_prod_nn": 0.0,
            "t200_prod_opp": 0.0,
            "t200_sci_nn": 0.0,
            "t200_sci_opp": 0.0,
            "t200_wonders_nn": 0.0,
            "t200_wonders_opp": 0.0,
            "nn_mean_score_share": 0.0,
            "opp_mean_score_share": 0.0,
            "captures_per_game": 0.0,
            "victory_breakdown": {},
            "gsprt": compute_paired_gsprt(0, 0, 0),
        }

    nn_wins = sum(int(g["nn_won"]) for g in games)
    opp_wins = n_games - nn_wins
    win_rate = nn_wins / n_games
    elo_delta = win_rate_to_elo_delta(win_rate)

    vts_nn_wins = sum(int(g.get("vts_nn_won", g["nn_won"])) for g in games)
    vts_opp_wins = n_games - vts_nn_wins
    vts_win_rate = vts_nn_wins / n_games
    vts_elo_delta = win_rate_to_elo_delta(vts_win_rate)

    pair_outcomes: Dict[str, Dict[str, int]] = {}
    victory_counts: Dict[str, int] = {}
    for g in games:
        pk = g.get("pair_key", "")
        sd = g.get("side", "")
        if pk and sd in ("e", "o"):
            pair_outcomes.setdefault(pk, {})[sd] = int(g["nn_won"])
        vt = str(g.get("victory_type", "Score/TurnLimit"))
        victory_counts[vt] = victory_counts.get(vt, 0) + 1

    pair_wins = 0
    pair_draws = 0
    pair_losses = 0
    for sides in pair_outcomes.values():
        if "e" in sides and "o" in sides:
            s = sides["e"] + sides["o"]
            if s == 2:
                pair_wins += 1
            elif s == 1:
                pair_draws += 1
            else:
                pair_losses += 1

    gsprt = compute_paired_gsprt(pair_wins, pair_draws, pair_losses)
    return {
        "games": n_games,
        "nn_wins": nn_wins,
        "opp_wins": opp_wins,
        "win_rate": round(win_rate, 4),
        "elo_delta": elo_delta,
        "vts_nn_wins": vts_nn_wins,
        "vts_opp_wins": vts_opp_wins,
        "vts_win_rate": round(vts_win_rate, 4),
        "vts_elo_delta": vts_elo_delta,
        "t100_cities_nn": round(float(np.mean([float(g.get("t100_cities_nn", 0.0)) for g in games])), 3),
        "t100_cities_opp": round(float(np.mean([float(g.get("t100_cities_opp", 0.0)) for g in games])), 3),
        "t200_cities_nn": round(float(np.mean([float(g.get("t200_cities_nn", 0.0)) for g in games])), 3),
        "t200_cities_opp": round(float(np.mean([float(g.get("t200_cities_opp", 0.0)) for g in games])), 3),
        "t200_prod_nn": round(float(np.mean([float(g.get("t200_prod_nn", 0.0)) for g in games])), 3),
        "t200_prod_opp": round(float(np.mean([float(g.get("t200_prod_opp", 0.0)) for g in games])), 3),
        "t200_sci_nn": round(float(np.mean([float(g.get("t200_sci_nn", 0.0)) for g in games])), 3),
        "t200_sci_opp": round(float(np.mean([float(g.get("t200_sci_opp", 0.0)) for g in games])), 3),
        "t200_wonders_nn": round(float(np.mean([float(g.get("t200_wonders_nn", 0.0)) for g in games])), 3),
        "t200_wonders_opp": round(float(np.mean([float(g.get("t200_wonders_opp", 0.0)) for g in games])), 3),
        "nn_mean_score_share": round(float(np.mean([g["nn_mean_share"] for g in games])), 4),
        "opp_mean_score_share": round(float(np.mean([g["opp_mean_share"] for g in games])), 4),
        "captures_per_game": round(float(np.mean([g["captures"] for g in games])), 3),
        "victory_breakdown": dict(sorted(victory_counts.items())),
        "gsprt": gsprt,
    }


def _scan_game_dir(root: Path) -> List[Dict[str, Any]]:
    if not root.exists():
        return []
    results: List[Dict[str, Any]] = []
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and not sub.name.startswith("."):
            res = parse_game_result(sub)
            if res is not None:
                results.append(res)
    return results


def aggregate_rung1(rung1_dir: Path) -> Dict[str, Any]:
    """Aggregate Rung 1 (Fair vs. r3) overall and per map."""
    games = _scan_game_dir(rung1_dir)
    by_map_games: Dict[str, List[Dict[str, Any]]] = {}
    for g in games:
        by_map_games.setdefault(g["map"], []).append(g)
    by_map = {m: aggregate_h2h_bucket(gs) for m, gs in sorted(by_map_games.items())}
    return {
        "overall": aggregate_h2h_bucket(games),
        "by_map": by_map,
    }


def aggregate_rung2(
    rung2_dir: Path,
    handicaps: Sequence[str] = DEFAULT_HANDICAPS,
) -> Dict[str, Any]:
    """Aggregate Rung 2 (Handicap Ladder) by handicap tier and by map."""
    by_handicap: Dict[str, Any] = {}
    for h in handicaps:
        h_norm = normalize_handicap(h)
        h_slug = h_norm.replace("HANDICAP_", "").lower()
        h_dir = rung2_dir / h_slug
        games = _scan_game_dir(h_dir)
        by_map_games: Dict[str, List[Dict[str, Any]]] = {}
        for g in games:
            by_map_games.setdefault(g["map"], []).append(g)
        by_handicap[h_norm] = {
            "label": handicap_short_label(h_norm),
            "overall": aggregate_h2h_bucket(games),
            "by_map": {m: aggregate_h2h_bucket(gs) for m, gs in sorted(by_map_games.items())},
        }
    return {"by_handicap": by_handicap}


# ---------------------------------------------------------------------------
# Rung 3: Bradley-Terry MLE + 95% CIs
# ---------------------------------------------------------------------------
def _bt_mle_strengths(
    n_players: int,
    wins: np.ndarray,
    total: np.ndarray,
    reg: float = 1e-3,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> np.ndarray:
    """Compute Bradley-Terry MLE log-strengths via Hunter's MM algorithm.

    Adds tiny symmetric virtual prior `reg` to each played pair (or weakly to all
    pairs) so undefeated or 0-win participants remain finite and well-conditioned.
    """
    p = np.ones(n_players, dtype=np.float64)
    # Weak prior connecting every player to anchor 0 so graph is always connected
    w_eff = wins.astype(np.float64).copy()
    n_eff = total.astype(np.float64).copy()
    for i in range(n_players):
        for j in range(i + 1, n_players):
            if n_eff[i, j] > 0:
                w_eff[i, j] += reg
                w_eff[j, i] += reg
                n_eff[i, j] += 2.0 * reg
                n_eff[j, i] += 2.0 * reg
    # Tiny anchor regularization in case a player has 0 games
    for i in range(1, n_players):
        if n_eff[i].sum() <= 0:
            w_eff[i, 0] += reg
            w_eff[0, i] += reg
            n_eff[i, 0] += 2.0 * reg
            n_eff[0, i] += 2.0 * reg

    w_sum = w_eff.sum(axis=1)
    for _ in range(max_iter):
        p_old = p.copy()
        denom = np.zeros(n_players, dtype=np.float64)
        for i in range(n_players):
            # sum_{j != i} n_ij / (p_i + p_j)
            mask = n_eff[i] > 0
            mask[i] = False
            if np.any(mask):
                denom[i] = np.sum(n_eff[i, mask] / (p[i] + p[mask]))
        new_p = np.where(denom > 0, w_sum / np.maximum(denom, 1e-12), p)
        # Geometric mean normalization
        geo = math.exp(float(np.mean(np.log(np.maximum(new_p, 1e-12)))))
        p = np.maximum(new_p / geo, 1e-12)
        if np.max(np.abs(np.log(p) - np.log(p_old))) < tol:
            break
    return np.log(p)


def fit_bradley_terry_elo(
    match_records: Sequence[Tuple[str, str, float]],
    anchor: str = "r3_baseline",
    anchor_elo: float = 1500.0,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit Bradley-Terry Elo ratings + 95% bootstrap CIs from `(player_a, player_b, score_a)` records.

    `score_a` is in `[0.0, 1.0]` (e.g. 1.0 = A won, 0.0 = B won, 0.5 = pair draw).
    Elo scale: `Elo_i - Elo_j = (400 / ln(10)) * (theta_i - theta_j)`.
    """
    names_set = set()
    for a, b, _ in match_records:
        names_set.add(a)
        names_set.add(b)
    if not names_set:
        return {"ratings": [], "pairwise": {}, "anchor": anchor, "anchor_elo": anchor_elo}

    names = sorted(names_set)
    if anchor in names:
        names.remove(anchor)
        names.insert(0, anchor)
    idx = {name: i for i, name in enumerate(names)}
    n = len(names)

    wins = np.zeros((n, n), dtype=np.float64)
    total = np.zeros((n, n), dtype=np.float64)
    games_played = np.zeros(n, dtype=np.int64)
    wins_total = np.zeros(n, dtype=np.float64)

    for a, b, s_a in match_records:
        ia, ib = idx[a], idx[b]
        s = min(max(float(s_a), 0.0), 1.0)
        wins[ia, ib] += s
        wins[ib, ia] += 1.0 - s
        total[ia, ib] += 1.0
        total[ib, ia] += 1.0
        games_played[ia] += 1
        games_played[ib] += 1
        wins_total[ia] += s
        wins_total[ib] += 1.0 - s

    scale = 400.0 / math.log(10.0)
    theta = _bt_mle_strengths(n, wins, total)
    anchor_idx = 0 if anchor in idx else None
    if anchor_idx is not None:
        elo = anchor_elo + scale * (theta - theta[anchor_idx])
    else:
        elo = anchor_elo + scale * (theta - float(np.mean(theta)))

    # Nonparametric bootstrap over match records for 95% CIs
    m_count = len(match_records)
    rng = np.random.default_rng(seed)
    boot_elos = np.empty((n_bootstrap, n), dtype=np.float64)
    rec_a = np.array([idx[r[0]] for r in match_records], dtype=np.int64)
    rec_b = np.array([idx[r[1]] for r in match_records], dtype=np.int64)
    rec_s = np.array([min(max(float(r[2]), 0.0), 1.0) for r in match_records], dtype=np.float64)

    for b_i in range(n_bootstrap):
        sample_idx = rng.integers(0, m_count, size=m_count)
        bw = np.zeros((n, n), dtype=np.float64)
        bt = np.zeros((n, n), dtype=np.float64)
        sa = rec_a[sample_idx]
        sb = rec_b[sample_idx]
        ss = rec_s[sample_idx]
        np.add.at(bw, (sa, sb), ss)
        np.add.at(bw, (sb, sa), 1.0 - ss)
        np.add.at(bt, (sa, sb), 1.0)
        np.add.at(bt, (sb, sa), 1.0)
        btheta = _bt_mle_strengths(n, bw, bt, max_iter=200, tol=1e-6)
        if anchor_idx is not None:
            boot_elos[b_i] = anchor_elo + scale * (btheta - btheta[anchor_idx])
        else:
            boot_elos[b_i] = anchor_elo + scale * (btheta - float(np.mean(btheta)))

    ci_lo = np.percentile(boot_elos, 2.5, axis=0)
    ci_hi = np.percentile(boot_elos, 97.5, axis=0)

    ratings = []
    for i, name in enumerate(names):
        gp = int(games_played[i])
        wr = float(wins_total[i] / gp) if gp > 0 else 0.0
        ratings.append(
            {
                "name": name,
                "elo": round(float(elo[i]), 1),
                "ci95_low": round(float(ci_lo[i]), 1),
                "ci95_high": round(float(ci_hi[i]), 1),
                "games": gp,
                "wins": round(float(wins_total[i]), 2),
                "win_rate": round(wr, 4),
            }
        )
    ratings.sort(key=lambda r: r["elo"], reverse=True)

    pairwise: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for i, na in enumerate(names):
        pairwise[na] = {}
        for j, nb in enumerate(names):
            if i == j or total[i, j] <= 0:
                continue
            pairwise[na][nb] = {
                "wins": round(float(wins[i, j]), 2),
                "games": int(round(total[i, j])),
                "win_rate": round(float(wins[i, j] / total[i, j]), 4),
            }

    return {
        "anchor": anchor,
        "anchor_elo": anchor_elo,
        "ratings": ratings,
        "pairwise": pairwise,
    }


def aggregate_rung3(
    rung3_dir: Path,
    skipped_notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Aggregate Rung 3 (League Ladder) round-robin mirror-pair matches into Bradley-Terry Elo."""
    match_records: List[Tuple[str, str, float]] = []
    matchup_summaries: Dict[str, Dict[str, Any]] = {}

    if rung3_dir.exists():
        for mdir in sorted(rung3_dir.iterdir()):
            if not mdir.is_dir() or mdir.name.startswith("."):
                continue
            games = _scan_game_dir(mdir)
            if not games:
                continue
            pa = games[0]["player_a"]
            pb = games[0]["player_b"]
            matchup_summaries[f"{pa} vs {pb}"] = aggregate_h2h_bucket(games)
            for g in games:
                match_records.append((g["player_a"], g["player_b"], float(g["nn_won"])))

    bt = fit_bradley_terry_elo(match_records, anchor="r3_baseline", anchor_elo=1500.0)
    bt["matchups"] = matchup_summaries
    bt["notes"] = list(skipped_notes or [])
    return bt


# ---------------------------------------------------------------------------
# Job Construction & Execution
# ---------------------------------------------------------------------------
def build_mirror_pair_jobs(
    pairs: int,
    seed0: int,
    turns: int,
    maps: Sequence[Tuple[str, str]],
    player_a: str,
    player_b: str,
    weights_a: Optional[Path],
    weights_b: Optional[Path] = None,
    opp_handicap: Optional[str] = None,
    handicap_pct: Optional[int] = None,
    binary: str = "",
    tactical_weights: Optional[Path] = None,
    diplo_weights: Optional[Path] = None,
    civics_weights: Optional[Path] = None,
    cs_weights: Optional[Path] = None,
    barb_weights: Optional[Path] = None,
    econ_weights: Optional[Path] = None,
    specialists_all_seats: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Build EVEN/ODD mirror-pair jobs cycling evenly across `maps`."""
    jobs: List[Dict[str, Any]] = []
    for i in range(pairs):
        seed = seed0 + i
        map_label, map_lua = maps[i % len(maps)]
        pair_key = f"s{seed}_{map_label.lower()}"
        for side, mask in (("e", EVEN_MASK), ("o", ODD_MASK)):
            spec_mask = ALL_SEATS_MASK if specialists_all_seats else mask
            env: Dict[str, str] = {
                "CIV5_NN_MODE": "greedy",
                "CIV5_NN_TEMP": "0.0",
                "CIV5_NN_MASK": mask,
                "CIV5_VARIANT_MASK": mask,
            }
            if weights_a is not None:
                env["CIV5_NN_WEIGHTS"] = str(weights_a)
            if weights_b is not None:
                env["CIV5_NN_OPP_WEIGHTS"] = str(weights_b)
            opp_h_norm = normalize_handicap(opp_handicap) if opp_handicap else None
            if opp_h_norm and opp_h_norm != "HANDICAP_PRINCE":
                env["CIV5_NN_OPPONENT_HANDICAP"] = opp_h_norm
                if handicap_pct is not None:
                    env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(int(handicap_pct))
            if tactical_weights is not None:
                env["CIV5_TACTICAL_NN_WEIGHTS"] = str(tactical_weights)
                env["CIV5_TACTICAL_NN_MODE"] = "greedy"
                env["CIV5_TACTICAL_NN_TEMP"] = "0.0"
                env["CIV5_TACTICAL_NN_MASK"] = spec_mask
            else:
                env["CIV5_TACTICAL_NN_MODE"] = "off"
                env["CIV5_TACTICAL_NN_WEIGHTS"] = "none"
            if diplo_weights is not None:
                env["CIV5_DIPLO_NN_WEIGHTS"] = str(diplo_weights)
                env["CIV5_DIPLO_NN_MODE"] = "greedy"
                env["CIV5_DIPLO_NN_TEMP"] = "0.0"
                env["CIV5_DIPLO_NN_MASK"] = spec_mask
            else:
                env["CIV5_DIPLO_NN_MODE"] = "off"
                env["CIV5_DIPLO_NN_WEIGHTS"] = "none"
            if civics_weights is not None:
                env["CIV5_CIVICS_NN_WEIGHTS"] = str(civics_weights)
                env["CIV5_CIVICS_WEIGHTS"] = str(civics_weights)
                env["CIV5_CIVICS_NN_MODE"] = "greedy"
                env["CIV5_CIVICS_NN_TEMP"] = "0.0"
                env["CIV5_CIVICS_NN_MASK"] = spec_mask
            else:
                env["CIV5_CIVICS_NN_MODE"] = "off"
                env["CIV5_CIVICS_NN_WEIGHTS"] = "none"
                env["CIV5_CIVICS_WEIGHTS"] = "none"
            if cs_weights is not None:
                env["CIV5_CS_NN_WEIGHTS"] = str(cs_weights)
                env["CIV5_CS_NN_MODE"] = "greedy"
                env["CIV5_CS_NN_TEMP"] = "0.0"
            else:
                env["CIV5_CS_NN_MODE"] = "off"
                env["CIV5_CS_NN_WEIGHTS"] = "none"
            if barb_weights is not None:
                env["CIV5_BARB_NN_WEIGHTS"] = str(barb_weights)
                env["CIV5_BARB_NN_MODE"] = "greedy"
                env["CIV5_BARB_NN_TEMP"] = "0.0"
            else:
                env["CIV5_BARB_NN_MODE"] = "off"
                env["CIV5_BARB_NN_WEIGHTS"] = "none"
            if econ_weights is not None:
                env["CIV5_ECON_NN_WEIGHTS"] = str(econ_weights)
                env["CIV5_ECON_NN_MODE"] = "greedy"
                env["CIV5_ECON_NN_TEMP"] = "0.0"
                env["CIV5_ECON_NN_MASK"] = spec_mask
            else:
                env["CIV5_ECON_NN_MODE"] = "off"
                env["CIV5_ECON_NN_WEIGHTS"] = "none"
            if extra_env:
                env.update({k: str(v) for k, v in extra_env.items()})
            jobs.append(
                {
                    "seed": seed,
                    "map": map_lua,
                    "map_label": map_label,
                    "turns": turns,
                    "pair_key": pair_key,
                    "side": side,
                    "dir": f"{pair_key}_{side}",
                    "player_a": player_a,
                    "player_b": player_b,
                    "opp_handicap": normalize_handicap(opp_handicap) if opp_handicap else "HANDICAP_PRINCE",
                    "binary": binary,
                    "env": env,
                }
            )
    return jobs


def _resolve_mimalloc(mimalloc_arg: Optional[str]) -> Optional[str]:
    if not mimalloc_arg or mimalloc_arg.lower() == "none":
        return None
    if mimalloc_arg.lower() == "auto":
        return DEFAULT_LINUX_MIMALLOC if os.path.exists(DEFAULT_LINUX_MIMALLOC) else None
    return mimalloc_arg if os.path.exists(mimalloc_arg) else None


def _run_game_worker(task: Dict[str, Any]) -> Tuple[str, int, float]:
    gdir = Path(task["out_dir"])
    gdir.mkdir(parents=True, exist_ok=True)
    job = task["job"]
    (gdir / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

    binary = job.get("binary") or task["binary"]
    cmd = [
        binary,
        "--db", task["db_path"],
        "--text-db", "",
        "--size", task["size"],
        "--speed", task["speed"],
        "--handicap", "HANDICAP_PRINCE",
        "--turns", str(job["turns"]),
        "--seed", str(job["seed"]),
        "--map", str(job["map"]),
        "--summary", str(gdir / "summary.csv"),
        "--events", str(gdir / "events.csv"),
        "--wars", str(gdir / "wars.csv"),
        "--logs", "",
    ]

    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    env.update({k: str(v) for k, v in (job.get("env") or {}).items()})
    mimalloc = task.get("mimalloc")
    if mimalloc:
        prev_preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = f"{mimalloc}:{prev_preload}" if prev_preload else mimalloc
        env.setdefault("MIMALLOC_ALLOW_LARGE_OS_PAGES", "1")
        env.setdefault("MIMALLOC_PURGE_DELAY", "-1")

    t0 = time.monotonic()
    rc = -1
    timeout = task.get("timeout", 360)
    with open(gdir / "stdout.txt", "w", encoding="utf-8") as fout, open(
        gdir / "stderr.txt", "w", encoding="utf-8"
    ) as ferr:
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                cwd=task.get("game_cwd") or None,
                stdout=fout,
                stderr=ferr,
                timeout=timeout,
                check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
            ferr.write(f"\n[eval_chains] TIMEOUT after {timeout}s\n")
    elapsed = time.monotonic() - t0
    (gdir / "rc").write_text(f"{rc}\n", encoding="utf-8")
    return gdir.name, rc, elapsed


def run_job_batch(
    jobs: Sequence[Dict[str, Any]],
    out_dir: Path,
    binary: str,
    db_path: str,
    size: str,
    speed: str,
    workers: int,
    label: str = "",
    mimalloc: Optional[str] = None,
    game_cwd: Optional[str] = None,
    timeout: int = 360,
) -> Tuple[int, int]:
    """Execute a batch of headless Civ 5 jobs in parallel with `ThreadPoolExecutor`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        {
            "out_dir": str(Path(j["out_dir"]) if "out_dir" in j else (out_dir / j["dir"])),
            "job": j,
            "binary": binary,
            "db_path": db_path,
            "size": size,
            "speed": speed,
            "mimalloc": mimalloc,
            "game_cwd": game_cwd,
            "timeout": timeout,
        }
        for j in jobs
    ]
    ok = 0
    fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_run_game_worker, t) for t in tasks]
        for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            name, rc, dt = fut.result()
            if rc == 0:
                ok += 1
            else:
                fail += 1
            if idx_done % max(1, min(10, len(tasks))) == 0 or idx_done == len(tasks):
                print(f"[{label}] {idx_done}/{len(tasks)} done (ok={ok}, fail={fail}, last={name} {dt:.1f}s)")
    return ok, fail


# ---------------------------------------------------------------------------
# League Discovery (Rung 3)
# ---------------------------------------------------------------------------
def discover_league_entries(
    candidate: Optional[Path],
    league_dir: Optional[Path],
) -> List[Dict[str, Any]]:
    """Discover unique `.cvnn` checkpoints in `--league-dir` + `--candidate` with version metadata."""
    seen_paths: set = set()
    entries: List[Dict[str, Any]] = []

    def _add(p: Path, role: str) -> None:
        rp = p.resolve()
        if rp in seen_paths or not rp.exists():
            return
        seen_paths.add(rp)
        info = inspect_cvnn_header(rp)
        info["role"] = role
        entries.append(info)

    if candidate is not None:
        _add(candidate, "candidate")
    if league_dir is not None and league_dir.exists():
        for p in sorted(league_dir.rglob("*.cvnn")):
            _add(p, "league")
    return entries


# ---------------------------------------------------------------------------
# Markdown Reporting
# ---------------------------------------------------------------------------
def _fmt_victory(vmap: Dict[str, int]) -> str:
    if not vmap:
        return "-"
    return ", ".join(f"{k}:{v}" for k, v in vmap.items())


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a clean Markdown summary of Rung 1, Rung 2, and Rung 3 results."""
    lines: List[str] = [
        "# Civ 5 Neural AI v2 — 3-Rung Evaluation Report",
        "",
        f"- **Candidate:** `{report.get('candidate', 'N/A')}`",
        f"- **Maps:** {', '.join(report.get('maps', []))}",
        f"- **Generated:** {report.get('timestamp', '')}",
        "",
    ]

    r1 = report.get("rung1")
    if r1:
        lines += [
            "## Rung 1 — Fair H2H vs. Vox Populi r3 (Prince Parity)",
            "",
            "| Slice | Games | W-L | Win% | VTS% | Elo Delta | T100 Cit | GSPRT LLR | GSPRT | Captures/G | Victory Types |",
            "| --- | ---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | --- |",
        ]
        rows = [("Overall", r1["overall"])] + list(r1.get("by_map", {}).items())
        for name, st in rows:
            g = st["gsprt"]
            vts_wr = float(st.get("vts_win_rate", st["win_rate"]))
            c_nn = float(st.get("t100_cities_nn", 0.0))
            c_opp = float(st.get("t100_cities_opp", 0.0))
            lines.append(
                f"| {name} | {st['games']} | {st['nn_wins']}-{st['opp_wins']} | "
                f"{st['win_rate'] * 100:.1f}% | {vts_wr * 100:.1f}% | {st['elo_delta']:+.1f} | "
                f"{c_nn:.1f}/{c_opp:.1f} | "
                f"{g['llr']:+.2f} | {g['decision']} | {st['captures_per_game']:.2f} | "
                f"{_fmt_victory(st['victory_breakdown'])} |"
            )
        lines.append("")

    r2 = report.get("rung2")
    if r2:
        lines += [
            "## Rung 2 — Handicap Ladder (0-Buff Neural AI vs. Cheating r3)",
            "",
            "| Opponent Handicap | Slice | Games | W-L | Win% | VTS% | Elo Delta | T100 Cit | GSPRT LLR | GSPRT | Captures/G |",
            "| --- | --- | ---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |",
        ]
        for h_key, h_data in r2.get("by_handicap", {}).items():
            h_lbl = h_data.get("label", h_key)
            ov = h_data["overall"]
            g = ov["gsprt"]
            ov_vts = float(ov.get("vts_win_rate", ov["win_rate"]))
            ov_cnn = float(ov.get("t100_cities_nn", 0.0))
            ov_copp = float(ov.get("t100_cities_opp", 0.0))
            lines.append(
                f"| **{h_lbl}** | Overall | {ov['games']} | {ov['nn_wins']}-{ov['opp_wins']} | "
                f"{ov['win_rate'] * 100:.1f}% | {ov_vts * 100:.1f}% | {ov['elo_delta']:+.1f} | "
                f"{ov_cnn:.1f}/{ov_copp:.1f} | "
                f"{g['llr']:+.2f} | {g['decision']} | {ov['captures_per_game']:.2f} |"
            )
            for m_name, mst in h_data.get("by_map", {}).items():
                mg = mst["gsprt"]
                m_vts = float(mst.get("vts_win_rate", mst["win_rate"]))
                m_cnn = float(mst.get("t100_cities_nn", 0.0))
                m_copp = float(mst.get("t100_cities_opp", 0.0))
                lines.append(
                    f"| {h_lbl} | {m_name} | {mst['games']} | {mst['nn_wins']}-{mst['opp_wins']} | "
                    f"{mst['win_rate'] * 100:.1f}% | {m_vts * 100:.1f}% | {mst['elo_delta']:+.1f} | "
                    f"{m_cnn:.1f}/{m_copp:.1f} | "
                    f"{mg['llr']:+.2f} | {mg['decision']} | {mst['captures_per_game']:.2f} |"
                )
        lines.append("")

    r3 = report.get("rung3")
    if r3:
        lines += [
            "## Rung 3 — League Ladder (Bradley-Terry Elo + 95% CI)",
            "",
            f"Anchor: `{r3.get('anchor', 'r3_baseline')}` = {r3.get('anchor_elo', 1500.0):.1f}",
            "",
            "| Rank | Participant | Elo | 95% CI | Games | Wins | Win% |",
            "| ---: | --- | ---: | :---: | ---: | ---: | ---: |",
        ]
        for rank, row in enumerate(r3.get("ratings", []), 1):
            lines.append(
                f"| {rank} | {row['name']} | {row['elo']:.1f} | "
                f"[{row['ci95_low']:.1f}, {row['ci95_high']:.1f}] | "
                f"{row['games']} | {row['wins']:.1f} | {row['win_rate'] * 100:.1f}% |"
            )
        if r3.get("notes"):
            lines.append("")
            lines.append("**Notes:**")
            for note in r3["notes"]:
                lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Optional Remote Execution over SSH (GCP CPU VM)
# ---------------------------------------------------------------------------
def run_remote_via_ssh(args: argparse.Namespace) -> int:
    """Sync script & candidate weights to `--ssh-host`, run eval remotely, and pull results."""
    host = args.ssh_host
    remote_dir = f"civ_eval_{int(time.time())}"
    local_out = Path(args.out)
    local_out.mkdir(parents=True, exist_ok=True)

    subprocess.run(["ssh", host, f"mkdir -p {shlex.quote(remote_dir)}/weights"], check=True)
    subprocess.run(["scp", str(Path(__file__).resolve()), f"{host}:{remote_dir}/eval_chains.py"], check=True)

    remote_cmd_parts = [
        "python3",
        f"{remote_dir}/eval_chains.py",
        "--rung", str(args.rung),
        "--binary", str(args.binary),
        "--db", str(args.db),
        "--maps", str(args.maps),
        "--pairs", str(args.pairs),
        "--workers", str(args.workers),
        "--turns", str(args.turns),
        "--size", str(args.size),
        "--speed", str(args.speed),
        "--seed0", str(args.seed0),
        "--handicaps", str(args.handicaps),
        "--out", f"{remote_dir}/out",
    ]
    if args.candidate:
        cand = Path(args.candidate)
        subprocess.run(["scp", str(cand), f"{host}:{remote_dir}/weights/{cand.name}"], check=True)
        remote_cmd_parts += ["--candidate", f"{remote_dir}/weights/{cand.name}"]
    for flag, attr in (
        ("--opponent", "opponent"),
        ("--tactical-weights", "tactical_weights"),
        ("--diplo-weights", "diplo_weights"),
        ("--civics-weights", "civics_weights"),
        ("--cs-weights", "cs_weights"),
        ("--barb-weights", "barb_weights"),
        ("--econ-weights", "econ_weights"),
    ):
        val = getattr(args, attr, None)
        if val:
            wp = Path(val)
            subprocess.run(["scp", str(wp), f"{host}:{remote_dir}/weights/{wp.name}"], check=True)
            remote_cmd_parts += [flag, f"{remote_dir}/weights/{wp.name}"]
    if args.handicap_pct is not None:
        remote_cmd_parts += ["--handicap-pct", str(int(args.handicap_pct))]
    if args.specialists_all_seats:
        remote_cmd_parts += ["--specialists-all-seats"]
    if args.mimalloc:
        remote_cmd_parts += ["--mimalloc", str(args.mimalloc)]
    if args.league_dir:
        ld = Path(args.league_dir)
        subprocess.run(["scp", "-r", str(ld), f"{host}:{remote_dir}/league"], check=True)
        remote_cmd_parts += ["--league-dir", f"{remote_dir}/league"]
    if args.v1_binary:
        remote_cmd_parts += ["--v1-binary", str(args.v1_binary)]

    remote_cmd = " ".join(shlex.quote(p) for p in remote_cmd_parts)
    print(f"[ssh:{host}] Running: {remote_cmd}")
    proc = subprocess.run(["ssh", host, remote_cmd], check=False)
    subprocess.run(
        ["scp", "-r", f"{host}:{remote_dir}/out/eval_report.json", f"{host}:{remote_dir}/out/eval_report.md", str(local_out)],
        check=False,
    )
    return proc.returncode


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Civ 5 Neural AI v2 — 3-Rung Evaluation Chain")
    ap.add_argument("--rung", choices=("1", "2", "3", "all"), default="all")
    ap.add_argument("--candidate", type=str, default=None, help="Path to candidate .cvnn weights")
    ap.add_argument("--opponent", type=str, default=None, help="Optional opponent .cvnn weights for Rung 1 H2H")
    ap.add_argument("--tactical-weights", type=str, default=None, help="Optional policy_tactical.cvnn for candidate seats")
    ap.add_argument("--diplo-weights", type=str, default=None, help="Optional policy_diplo.cvnn for candidate seats")
    ap.add_argument("--civics-weights", type=str, default=None, help="Optional policy_civics.cvnn for candidate seats")
    ap.add_argument("--cs-weights", type=str, default=None, help="Optional policy_citystate.cvnn")
    ap.add_argument("--barb-weights", type=str, default=None, help="Optional policy_barbarian.cvnn")
    ap.add_argument("--econ-weights", type=str, default=None, help="Optional policy_econ.cvnn for candidate seats")
    ap.add_argument("--handicap-pct", type=int, default=None, help="Optional CIV5_NN_OPPONENT_HANDICAP_PCT (e.g. 50 or 100)")
    ap.add_argument("--specialists-all-seats", action="store_true", help="Enable Tactical/Diplo/Civics on all seats (0xFFFFFFFF) for fair Major-only H2H")
    ap.add_argument("--mimalloc", type=str, default="auto", help="Path to libmimalloc.so.2, 'auto' (default), or 'none'")
    ap.add_argument("--game-cwd", type=str, default=None, help="Optional working directory for civ5-headless")
    ap.add_argument("--timeout", type=int, default=360, help="Per-game timeout in seconds (default 360)")
    ap.add_argument("--league-dir", type=str, default=None, help="Directory of past champion .cvnn weights")
    ap.add_argument("--binary", type=str, default="civ5-headless", help="Path to v2 civ5-headless binary")
    ap.add_argument("--v1-binary", type=str, default=None, help="Optional v1 civ5-headless binary for v1 .cvnn entries")
    ap.add_argument("--db", type=str, default="equal.db", help="Path to equal.db")
    ap.add_argument("--maps", type=str, default="pangaea,continents,archipelago")
    ap.add_argument("--pairs", type=int, default=12, help="Mirror pairs per rung/matchup")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    ap.add_argument("--turns", type=int, default=200)
    ap.add_argument("--size", type=str, default="WORLDSIZE_SMALL")
    ap.add_argument("--speed", type=str, default="GAMESPEED_STANDARD")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--handicaps", type=str, default=",".join(DEFAULT_HANDICAPS))
    ap.add_argument("--out", type=str, required=True, help="Output directory for logs and reports")
    ap.add_argument("--ssh-host", type=str, default=None, help="Optional remote GCP CPU VM host for SSH execution")
    ap.add_argument("--aggregate-only", action="store_true", help="Skip simulation and aggregate existing --out")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.ssh_host and not args.aggregate_only:
        return run_remote_via_ssh(args)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    maps = [normalize_map_name(m) for m in args.maps.split(",") if m.strip()]
    handicaps = [normalize_handicap(h) for h in args.handicaps.split(",") if h.strip()]
    cand_path = Path(args.candidate) if args.candidate else None
    opp_path = Path(args.opponent) if args.opponent else None
    tact_path = Path(args.tactical_weights) if args.tactical_weights else None
    diplo_path = Path(args.diplo_weights) if args.diplo_weights else None
    civics_path = Path(args.civics_weights) if args.civics_weights else None
    cs_path = Path(args.cs_weights) if args.cs_weights else None
    barb_path = Path(args.barb_weights) if args.barb_weights else None
    econ_path = Path(args.econ_weights) if args.econ_weights else None
    league_dir = Path(args.league_dir) if args.league_dir else None
    mimalloc_path = _resolve_mimalloc(args.mimalloc)

    rungs = {"1", "2", "3"} if args.rung == "all" else {args.rung}
    report: Dict[str, Any] = {
        "candidate": str(cand_path) if cand_path else None,
        "maps": [m[0] for m in maps],
        "pairs": args.pairs,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # Rung 1: Fair vs. r3 (or H2H vs --opponent)
    if "1" in rungs:
        r1_dir = out_dir / "rung1"
        if not args.aggregate_only:
            if cand_path is None:
                ap.error("--candidate is required for Rung 1")
            jobs = build_mirror_pair_jobs(
                pairs=args.pairs,
                seed0=args.seed0,
                turns=args.turns,
                maps=maps,
                player_a=cand_path.stem,
                player_b=opp_path.stem if opp_path else "r3_baseline",
                weights_a=cand_path,
                weights_b=opp_path,
                binary=args.binary,
                tactical_weights=tact_path,
                diplo_weights=diplo_path,
                civics_weights=civics_path,
                cs_weights=cs_path,
                barb_weights=barb_path,
                econ_weights=econ_path,
                specialists_all_seats=bool(args.specialists_all_seats or opp_path is not None),
            )
            run_job_batch(
                jobs, r1_dir, args.binary, args.db, args.size, args.speed, args.workers,
                label="Rung1", mimalloc=mimalloc_path, game_cwd=args.game_cwd, timeout=args.timeout,
            )
        report["rung1"] = aggregate_rung1(r1_dir)

    # Rung 2: Handicap Ladder (flat-pooled across all requested handicaps in 1 parallel wave!)
    if "2" in rungs:
        r2_dir = out_dir / "rung2"
        if not args.aggregate_only:
            if cand_path is None:
                ap.error("--candidate is required for Rung 2")
            all_r2_jobs: List[Dict[str, Any]] = []
            for h_idx, h_name in enumerate(handicaps):
                h_slug = h_name.replace("HANDICAP_", "").lower()
                jobs = build_mirror_pair_jobs(
                    pairs=args.pairs,
                    seed0=args.seed0 + 10000 * (h_idx + 1),
                    turns=args.turns,
                    maps=maps,
                    player_a=cand_path.stem,
                    player_b=f"r3_{h_slug}",
                    weights_a=cand_path,
                    opp_handicap=h_name,
                    handicap_pct=args.handicap_pct,
                    binary=args.binary,
                    tactical_weights=tact_path,
                    diplo_weights=diplo_path,
                    civics_weights=civics_path,
                    cs_weights=cs_path,
                    barb_weights=barb_path,
                    econ_weights=econ_path,
                    specialists_all_seats=bool(args.specialists_all_seats),
                )
                for j in jobs:
                    j["out_dir"] = str(r2_dir / h_slug / j["dir"])
                all_r2_jobs.extend(jobs)
            run_job_batch(
                all_r2_jobs,
                r2_dir,
                args.binary,
                args.db,
                args.size,
                args.speed,
                args.workers,
                label="Rung2:all",
                mimalloc=mimalloc_path,
                game_cwd=args.game_cwd,
                timeout=args.timeout,
            )
        report["rung2"] = aggregate_rung2(r2_dir, handicaps=handicaps)

    # Rung 3: League Ladder
    if "3" in rungs:
        r3_dir = out_dir / "rung3"
        skipped_notes: List[str] = []
        if not args.aggregate_only:
            entries = discover_league_entries(cand_path, league_dir)
            v2_entries = [e for e in entries if e.get("valid") and e.get("version") in (2, 3)]
            v1_entries = [e for e in entries if e.get("valid") and e.get("version") == 1]

            all_r3_jobs: List[Dict[str, Any]] = []
            # 1) Every v2/v3 entry vs r3_baseline (anchors the entire league)
            for idx_e, ent in enumerate(v2_entries):
                jobs = build_mirror_pair_jobs(
                    pairs=args.pairs,
                    seed0=args.seed0 + 50000 + idx_e * 500,
                    turns=args.turns,
                    maps=maps,
                    player_a=ent["name"],
                    player_b="r3_baseline",
                    weights_a=Path(ent["path"]),
                    binary=args.binary,
                    tactical_weights=tact_path,
                    diplo_weights=diplo_path,
                    civics_weights=civics_path,
                    cs_weights=cs_path,
                    barb_weights=barb_path,
                    econ_weights=econ_path,
                    specialists_all_seats=bool(args.specialists_all_seats),
                )
                for j in jobs:
                    j["out_dir"] = str(r3_dir / f"{ent['name']}_vs_r3_baseline" / j["dir"])
                all_r3_jobs.extend(jobs)

            # 2) Round-robin v2/v3 vs v2/v3 (uses CIV5_NN_WEIGHTS + CIV5_NN_OPP_WEIGHTS)
            for i in range(len(v2_entries)):
                for j_idx in range(i + 1, len(v2_entries)):
                    ea, eb = v2_entries[i], v2_entries[j_idx]
                    jobs = build_mirror_pair_jobs(
                        pairs=args.pairs,
                        seed0=args.seed0 + 70000 + (i * 100 + j_idx) * 100,
                        turns=args.turns,
                        maps=maps,
                        player_a=ea["name"],
                        player_b=eb["name"],
                        weights_a=Path(ea["path"]),
                        weights_b=Path(eb["path"]),
                        binary=args.binary,
                        tactical_weights=tact_path,
                        diplo_weights=diplo_path,
                        civics_weights=civics_path,
                        cs_weights=cs_path,
                        barb_weights=barb_path,
                        econ_weights=econ_path,
                        specialists_all_seats=True,
                    )
                    for j in jobs:
                        j["out_dir"] = str(r3_dir / f"{ea['name']}_vs_{eb['name']}" / j["dir"])
                    all_r3_jobs.extend(jobs)

            # 3) v1 entries vs r3_baseline if --v1-binary supplied
            if v1_entries:
                if args.v1_binary:
                    for idx_e, ent in enumerate(v1_entries):
                        jobs = build_mirror_pair_jobs(
                            pairs=args.pairs,
                            seed0=args.seed0 + 90000 + idx_e * 500,
                            turns=args.turns,
                            maps=maps,
                            player_a=ent["name"],
                            player_b="r3_baseline",
                            weights_a=Path(ent["path"]),
                            binary=args.v1_binary,
                        )
                        for j in jobs:
                            j["out_dir"] = str(r3_dir / f"{ent['name']}_vs_r3_baseline" / j["dir"])
                        all_r3_jobs.extend(jobs)
                else:
                    names = ", ".join(e["name"] for e in v1_entries)
                    skipped_notes.append(
                        f"Skipped {len(v1_entries)} v1 .cvnn checkpoint(s) ({names}): "
                        "pass --v1-binary <civ5-headless-v1> to rate v1 checkpoints against r3_baseline."
                    )

            if all_r3_jobs:
                run_job_batch(
                    all_r3_jobs,
                    r3_dir,
                    args.binary,
                    args.db,
                    args.size,
                    args.speed,
                    args.workers,
                    label="Rung3:all",
                    mimalloc=mimalloc_path,
                    game_cwd=args.game_cwd,
                    timeout=args.timeout,
                )

        report["rung3"] = aggregate_rung3(r3_dir, skipped_notes=skipped_notes)

    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown_report(report)
    (out_dir / "eval_report.md").write_text(md, encoding="utf-8")
    print(f"Wrote {out_dir / 'eval_report.md'} and {out_dir / 'eval_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
