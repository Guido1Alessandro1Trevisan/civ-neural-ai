#!/usr/bin/env python3
"""Loss Autopsy Forensic Tool for Civ 5 Neural AI Evaluations.

Takes an evaluation directory (e.g. `civ/weights/v3_e5/`, `civ/weights/v2_e4/`,
`civ/weights/v2_all5_b9/`, or any folder containing `eval_*.json` and/or
per-game subdirectories with `summary.csv`, `wars.csv`, `events.csv`,
`job.json`, `stdout.txt`, and/or `*.cvtraj`) and produces a crisp Markdown +
JSON Loss Autopsy Report breaking down King / Emperor / Fair losses vs wins:

  1. Eval Suite & Difficulty Cliff Summary (from `eval_*.json` if present).
  2. Loss Taxonomy (% of losses — both Primary Cause summing to 100% and
     Multi-Label Contributing Factor %):
       - Early Rush Death (lost capital, eliminated, or lost >=1 city < T90)
       - Econ / Science / Pop Snowball Deficit (0 cities lost, lagged #1 leader
         in Science / Pop / Score across T120–200)
       - Happiness Collapse (excess happiness < 0 or VP approval < 50 for >30%
         of turns, or `.cvtraj` s[9] < 0 for >30% of decision turns)
       - Tactical Attrition (negative combat trade ratio from `wars.csv` /
         `events.csv` warvalue_lost, or heavy unit/city attrition)
       - Diplomacy Dogpile / Endless War (>=2 simultaneous major-civ enemies or
         >40% of game at war with <=0 net city gains)
  3. Turn-50 / Turn-100 / Turn-150 / Turn-200 Gap Table:
       Mean NN vs Winning Opponent (or Top Opponent on Wins) across cities,
       pop, science, gold, GPT, culture/policies, military might, wonders,
       happiness, and score — split by Wins vs Losses.
  4. Map & Civ Breakdown:
       Which map (`Pangaea` / `Continents` / `Archipelago`) and which NN civs,
       winning opponent civs, and matchups account for the most losses.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Binary Contract
# ---------------------------------------------------------------------------
CVTRAJ_MAGIC = 0x54524132  # "TRA2"
TRAJ_HEADER_STRUCT = struct.Struct("<IHBBBBBBff")  # 20 bytes
# Payload layout in TRA2: z[10], m[16], s[48], base_scores[K], cands[K*24]
TRAJ_D_Z = 10
TRAJ_D_M = 16
TRAJ_D_S = 48
TRAJ_D_C = 24
TRAJ_S9_OFFSET_BYTES = (TRAJ_D_Z + TRAJ_D_M + 9) * 4  # byte offset of s[9] in payload

CHECKPOINT_TURNS: Tuple[int, ...] = (50, 100, 150, 200)

MAP_ALIASES: Dict[str, str] = {
    "pangaea": "Pangaea",
    "pangaea.lua": "Pangaea",
    "continents": "Continents",
    "continents.lua": "Continents",
    "archipelago": "Archipelago",
    "archipelago.lua": "Archipelago",
    "fractal": "Fractal",
    "fractal.lua": "Fractal",
    "pangea": "Pangaea",
}

VICTORY_ID_MAP: Dict[int, str] = {
    0: "Time",
    1: "Space Race",
    2: "Domination",
    3: "Cultural",
    4: "Diplomatic",
}

TAXONOMY_KEYS: Tuple[Tuple[str, str], ...] = (
    ("early_rush_death", "Early Rush Death (<T90)"),
    ("wonder_trap_underexpansion", "Wonder-Trap Under-Expansion (T50–100)"),
    ("worker_starvation", "Worker Starvation (0 workers >15% post-T40)"),
    ("gold_bankruptcy_spiral", "Gold Bankruptcy Spiral (gold=0 & GPT<0)"),
    ("happiness_collapse", "Happiness Collapse (>30% turns)"),
    ("econ_snowball_deficit", "Econ / Prod / Sci / Pop Snowball Deficit"),
    ("friendly_fire_self_sabotage", "Friendly-Fire Self-Sabotage (NN vs NN)"),
    ("diplomacy_dogpile", "Diplomacy Dogpile / Endless War"),
    ("tactical_attrition", "Tactical Attrition (neg combat trade)"),
)

# Priority order for assigning a single primary cause (sums to 100% of losses).
# Structural T100 economic/infrastructure causes come BEFORE late-game war symptoms
# so late-game war losses never mask an earlier T100 infrastructure collapse.
PRIMARY_CAUSE_PRIORITY: Tuple[str, ...] = (
    "early_rush_death",
    "wonder_trap_underexpansion",
    "worker_starvation",
    "gold_bankruptcy_spiral",
    "happiness_collapse",
    "econ_snowball_deficit",
    "friendly_fire_self_sabotage",
    "diplomacy_dogpile",
    "tactical_attrition",
)

# Priority order when NN was competitive at T100 (no structural T100 collapse)
COMPETITIVE_T100_CAUSE_PRIORITY: Tuple[str, ...] = (
    "early_rush_death",
    "wonder_trap_underexpansion",
    "worker_starvation",
    "gold_bankruptcy_spiral",
    "happiness_collapse",
    "friendly_fire_self_sabotage",
    "diplomacy_dogpile",
    "tactical_attrition",
    "econ_snowball_deficit",
)

OPTIONAL_ECON_COLS: Tuple[str, ...] = (
    "workers",
    "improved_plots",
    "production",
    "building_maintenance",
    "gross_gold",
    "unit_cost",
    "military_units",
)

_GAME_OVER_RE = re.compile(
    r"game over on turn\s+(\d+):\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)",
    re.IGNORECASE,
)
_WARVALUE_RE = re.compile(r"warvaluelost_a=(\d+)\s+warvaluelost_b=(\d+)")
_PAIR_DIR_RE = re.compile(r"^(.+)_([eo])$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def normalize_map_name(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        return "Unknown"
    low = s.lower()
    if low in MAP_ALIASES:
        return MAP_ALIASES[low]
    for k, v in MAP_ALIASES.items():
        if k in low:
            return v
    if low.endswith(".lua"):
        return Path(s).stem.replace("_", " ").title()
    return s.title()


def normalize_handicap_label(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        return "Fair (Prince)"
    up = s.upper()
    if "DEITY" in up:
        return "Deity"
    if "IMMORTAL" in up:
        return "Immortal"
    if "EMPEROR" in up:
        return "Emperor"
    if "KING" in up:
        return "King"
    if "PRINCE" in up or "FAIR" in up:
        return "Fair (Prince)"
    return s.replace("HANDICAP_", "").title()


def _infer_handicap_from_path(gdir: Path) -> str:
    joined = "/".join(p.lower() for p in gdir.parts[-4:])
    for key, label in (
        ("deity", "Deity"),
        ("immortal", "Immortal"),
        ("emperor", "Emperor"),
        ("king", "King"),
        ("fair", "Fair (Prince)"),
        ("prince", "Fair (Prince)"),
    ):
        if re.search(rf"(?:^|[_\-/]){key}(?:\d*|[_\-/]|$)", joined):
            return label
    return "Fair (Prince)"


def _mean_or_none(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(np.mean(vals))


def _fmt_num(val: Optional[float], decimals: int = 1, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    if signed:
        return f"{val:+.{decimals}f}"
    return f"{val:.{decimals}f}"


def _fmt_pct(num: float, denom: float, decimals: int = 1) -> str:
    if denom <= 0:
        return "—"
    return f"{100.0 * num / denom:.{decimals}f}%"


# ---------------------------------------------------------------------------
# Lightweight Binary `.cvtraj` Happiness & Player Scanner (No PyTorch needed)
# ---------------------------------------------------------------------------
def scan_cvtraj_happiness(cvtraj_path: Path) -> Dict[str, Any]:
    """Scan a TRA2 `.cvtraj` file for player IDs and per-turn `s[9]` happiness.

    Returns:
      {
        "players": sorted list of unique player IDs in the file,
        "records": total records parsed,
        "per_player_unhappy_turn_frac": {pid: fraction of turns with mean s[9] < 0},
        "per_player_mean_s9": {pid: mean s[9] across turns},
      }
    """
    result: Dict[str, Any] = {
        "players": [],
        "records": 0,
        "per_player_unhappy_turn_frac": {},
        "per_player_mean_s9": {},
    }
    if not cvtraj_path.exists() or cvtraj_path.stat().st_size < TRAJ_HEADER_STRUCT.size:
        return result

    per_player_turn_s9: Dict[int, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    records = 0

    try:
        with open(cvtraj_path, "rb") as fp:
            hdr_size = TRAJ_HEADER_STRUCT.size
            while True:
                hdr_bytes = fp.read(hdr_size)
                if len(hdr_bytes) < hdr_size:
                    break
                magic, turn, pid, _civ, _hook, num_cands, _chosen, _res, _temp, _lp = (
                    TRAJ_HEADER_STRUCT.unpack(hdr_bytes)
                )
                if magic != CVTRAJ_MAGIC or num_cands == 0 or num_cands > 64:
                    break

                payload_floats = TRAJ_D_Z + TRAJ_D_M + TRAJ_D_S + num_cands + num_cands * TRAJ_D_C
                payload_bytes = payload_floats * 4

                # Read up to s[9] + 4 bytes, then seek past the rest of the record
                need = TRAJ_S9_OFFSET_BYTES + 4
                head_payload = fp.read(need)
                if len(head_payload) < need:
                    break
                (s9_val,) = struct.unpack_from("<f", head_payload, TRAJ_S9_OFFSET_BYTES)
                rem = payload_bytes - need
                if rem > 0:
                    fp.seek(rem, 1)

                if math.isfinite(s9_val):
                    per_player_turn_s9[int(pid)][int(turn)].append(float(s9_val))
                records += 1
    except Exception:
        return result

    players = sorted(per_player_turn_s9.keys())
    unhappy_frac: Dict[int, float] = {}
    mean_s9: Dict[int, float] = {}
    for pid in players:
        turn_means = [float(np.mean(vs)) for vs in per_player_turn_s9[pid].values() if vs]
        if turn_means:
            unhappy_frac[pid] = sum(1 for x in turn_means if x < 0.0) / len(turn_means)
            mean_s9[pid] = float(np.mean(turn_means))

    result["players"] = players
    result["records"] = records
    result["per_player_unhappy_turn_frac"] = unhappy_frac
    result["per_player_mean_s9"] = mean_s9
    return result


# ---------------------------------------------------------------------------
# Eval JSON Discovery & Parsing (`eval_*.json`)
# ---------------------------------------------------------------------------
def discover_eval_jsons(eval_dir: Path) -> List[Path]:
    """Find `eval*.json` files in `eval_dir` (top-level and 1 level deep, excluding game dirs)."""
    found: List[Path] = []
    if not eval_dir.exists():
        return found
    for p in sorted(eval_dir.glob("eval*.json")):
        if p.is_file():
            found.append(p)
    for sub in sorted(eval_dir.iterdir()):
        if sub.is_dir() and not (sub / "summary.csv").exists():
            for p in sorted(sub.glob("eval*.json")):
                if p.is_file() and p not in found:
                    found.append(p)
    return found


def _extract_candidate_variant(tag: str, cand_path: str) -> str:
    """Identify candidate variant (e.g. live, ema, or file stem) without lumping variants together."""
    low_tag = str(tag or "").lower()
    cand_name = Path(cand_path).stem.lower() if cand_path else ""
    if re.search(r"(?:^|[_\-])ema(?:[_\-]|$)", low_tag) or re.search(r"(?:^|[_\-])ema(?:[_\-]|$)", cand_name):
        return "ema"
    if re.search(r"(?:^|[_\-])(live|latest)(?:[_\-]|$)", low_tag) or re.search(r"(?:^|[_\-])(live|latest)(?:[_\-]|$)", cand_name):
        return "live"
    if cand_name:
        return cand_name
    return "default"


def _extract_handicap_with_pct(tag: str, h_key: str, h_block: Optional[Dict[str, Any]] = None) -> str:
    """Preserve exact handicap strength (e.g. 'King 50%' vs 'King 100%') so tiers are never pooled."""
    hb = h_block or {}
    base = normalize_handicap_label(str(hb.get("label") or h_key))
    if base == "Fair (Prince)":
        return base

    for k in ("handicap_pct", "bonus_pct", "ai_bonus_pct", "pct"):
        if k in hb and hb[k] is not None:
            pct = _safe_int(hb[k], -1)
            if pct > 0:
                return f"{base} {pct}%"

    for src in (str(hb.get("label") or ""), str(h_key or ""), str(tag or "")):
        m = re.search(
            r"(?:deity|immortal|emperor|king)[_\-\s]*(\d{2,3})%?",
            src,
            re.IGNORECASE,
        )
        if m:
            return f"{base} {int(m.group(1))}%"
    return base


def _extract_opponent_type(tag: str, data: Dict[str, Any]) -> str:
    """Distinguish opponent pool (e.g. r3_baseline vs h2h_m3 vs h2h_v3init)."""
    for k in ("opponent", "opponent_type", "player_b"):
        val = str(data.get(k) or "").strip()
        if val:
            return val
    low = str(tag or "").lower()
    m = re.search(r"(h2h_[a-z0-9\-]+)", low)
    if m:
        return m.group(1)
    if "fair" in low or any(d in low for d in ("king", "emperor", "immortal", "deity")):
        return "r3_baseline"
    return "r3_baseline"


def parse_eval_jsons(eval_dir: Path) -> Dict[str, Any]:
    """Parse all `eval_*.json` files in `eval_dir` into exact un-pooled suite & map buckets."""
    json_paths = discover_eval_jsons(eval_dir)
    suites: List[Dict[str, Any]] = []
    # Exact bucket key: (candidate_variant, handicap_label_with_pct, opponent_type, map_label)
    map_agg_by_bucket: Dict[Tuple[str, str, str, str], Dict[str, float]] = defaultdict(
        lambda: {"games": 0, "nn_wins": 0, "opp_wins": 0, "nn_share_sum": 0.0, "opp_share_sum": 0.0, "cap_sum": 0.0}
    )
    league_entries: List[Dict[str, Any]] = []

    for jp in json_paths:
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue

        tag = jp.stem
        cand = str(data.get("candidate", ""))
        cand_variant = _extract_candidate_variant(tag, cand)
        opp_type = _extract_opponent_type(tag, data)

        # Rung 1 (Fair H2H / vs r3)
        if isinstance(data.get("rung1"), dict):
            r1 = data["rung1"]
            ov = r1.get("overall") or {}
            by_map = r1.get("by_map") or {}
            games = _safe_int(ov.get("games"))
            nn_wins = _safe_int(ov.get("nn_wins"))
            opp_wins = _safe_int(ov.get("opp_wins"), max(0, games - nn_wins))
            diff_lbl = "Fair (Prince)"
            suites.append({
                "file": jp.name,
                "suite": tag,
                "rung": "Rung1 (Fair)",
                "difficulty": diff_lbl,
                "candidate": Path(cand).name if cand else "",
                "candidate_variant": cand_variant,
                "opponent_type": opp_type,
                "games": games,
                "nn_wins": nn_wins,
                "opp_wins": opp_wins,
                "win_rate": _safe_float(ov.get("win_rate")),
                "elo_delta": _safe_float(ov.get("elo_delta")),
                "nn_mean_score_share": _safe_float(ov.get("nn_mean_score_share")),
                "opp_mean_score_share": _safe_float(ov.get("opp_mean_score_share")),
                "captures_per_game": _safe_float(ov.get("captures_per_game")),
                "victory_breakdown": ov.get("victory_breakdown") or {},
                "gsprt_decision": (ov.get("gsprt") or {}).get("decision", ""),
                "by_map": by_map,
            })
            for m_name, m_stats in by_map.items():
                ml = normalize_map_name(m_name)
                mg = _safe_int(m_stats.get("games"))
                mw = _safe_int(m_stats.get("nn_wins"))
                mloss = _safe_int(m_stats.get("opp_wins"), max(0, mg - mw))
                b = map_agg_by_bucket[(cand_variant, diff_lbl, opp_type, ml)]
                b["games"] += mg
                b["nn_wins"] += mw
                b["opp_wins"] += mloss
                b["nn_share_sum"] += _safe_float(m_stats.get("nn_mean_score_share")) * mg
                b["opp_share_sum"] += _safe_float(m_stats.get("opp_mean_score_share")) * mg
                b["cap_sum"] += _safe_float(m_stats.get("captures_per_game")) * mg

        # Rung 2 (Handicap Ladder)
        if isinstance(data.get("rung2"), dict):
            by_h = data["rung2"].get("by_handicap") or {}
            for h_key, h_block in by_h.items():
                if not isinstance(h_block, dict):
                    continue
                h_label = _extract_handicap_with_pct(tag, h_key, h_block)
                ov = h_block.get("overall") or {}
                by_map = h_block.get("by_map") or {}
                games = _safe_int(ov.get("games"))
                nn_wins = _safe_int(ov.get("nn_wins"))
                opp_wins = _safe_int(ov.get("opp_wins"), max(0, games - nn_wins))
                suites.append({
                    "file": jp.name,
                    "suite": tag,
                    "rung": f"Rung2 ({h_label})",
                    "difficulty": h_label,
                    "candidate": Path(cand).name if cand else "",
                    "candidate_variant": cand_variant,
                    "opponent_type": opp_type,
                    "games": games,
                    "nn_wins": nn_wins,
                    "opp_wins": opp_wins,
                    "win_rate": _safe_float(ov.get("win_rate")),
                    "elo_delta": _safe_float(ov.get("elo_delta")),
                    "nn_mean_score_share": _safe_float(ov.get("nn_mean_score_share")),
                    "opp_mean_score_share": _safe_float(ov.get("opp_mean_score_share")),
                    "captures_per_game": _safe_float(ov.get("captures_per_game")),
                    "victory_breakdown": ov.get("victory_breakdown") or {},
                    "gsprt_decision": (ov.get("gsprt") or {}).get("decision", ""),
                    "by_map": by_map,
                })
                for m_name, m_stats in by_map.items():
                    ml = normalize_map_name(m_name)
                    mg = _safe_int(m_stats.get("games"))
                    mw = _safe_int(m_stats.get("nn_wins"))
                    mloss = _safe_int(m_stats.get("opp_wins"), max(0, mg - mw))
                    b = map_agg_by_bucket[(cand_variant, h_label, opp_type, ml)]
                    b["games"] += mg
                    b["nn_wins"] += mw
                    b["opp_wins"] += mloss
                    b["nn_share_sum"] += _safe_float(m_stats.get("nn_mean_score_share")) * mg
                    b["opp_share_sum"] += _safe_float(m_stats.get("opp_mean_score_share")) * mg
                    b["cap_sum"] += _safe_float(m_stats.get("captures_per_game")) * mg

        # Rung 3 (League)
        if isinstance(data.get("rung3"), dict):
            r3 = data["rung3"]
            ratings = r3.get("ratings") or []
            if ratings:
                league_entries.append({
                    "file": jp.name,
                    "anchor": r3.get("anchor", "r3_baseline"),
                    "ratings": ratings,
                })

    # Convert exact (candidate_variant, handicap_with_pct, opponent_type, map) buckets to clean dicts
    grouped_buckets: Dict[Tuple[str, str, str], Dict[str, Dict[str, float]]] = defaultdict(dict)
    for (cv, hl, ot, ml), stats in map_agg_by_bucket.items():
        grouped_buckets[(cv, hl, ot)][ml] = stats

    map_summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    by_bucket_map: List[Dict[str, Any]] = []
    for (cv, hl, ot) in sorted(grouped_buckets.keys()):
        mdict = grouped_buckets[(cv, hl, ot)]
        tot_losses = sum(v["opp_wins"] for v in mdict.values())
        bucket_str = f"{cv} | {hl} | {ot}"
        map_summary[bucket_str] = {}
        for ml, v in sorted(mdict.items()):
            g = int(v["games"])
            w = int(v["nn_wins"])
            l = int(v["opp_wins"])
            rec = {
                "candidate_variant": cv,
                "handicap": hl,
                "opponent_type": ot,
                "map": ml,
                "games": g,
                "nn_wins": w,
                "opp_wins": l,
                "win_rate": round(w / g, 4) if g > 0 else 0.0,
                "loss_rate": round(l / g, 4) if g > 0 else 0.0,
                "share_of_losses": round(l / tot_losses, 4) if tot_losses > 0 else 0.0,
                "nn_mean_score_share": round(v["nn_share_sum"] / g, 4) if g > 0 else 0.0,
                "opp_mean_score_share": round(v["opp_share_sum"] / g, 4) if g > 0 else 0.0,
                "captures_per_game": round(v["cap_sum"] / g, 3) if g > 0 else 0.0,
            }
            map_summary[bucket_str][ml] = rec
            by_bucket_map.append(rec)

    return {
        "files": [p.name for p in json_paths],
        "suites": suites,
        "by_difficulty_map": map_summary,
        "by_bucket_map": by_bucket_map,
        "league": league_entries,
    }


# ---------------------------------------------------------------------------
# Per-Game Forensic Discovery & Parsing
# ---------------------------------------------------------------------------
def discover_game_dirs(eval_dir: Path) -> List[Path]:
    """Recursively discover all game directories containing `summary.csv`."""
    if not eval_dir.exists():
        return []
    dirs: List[Path] = []
    if (eval_dir / "summary.csv").is_file():
        dirs.append(eval_dir)
    for sp in sorted(eval_dir.rglob("summary.csv")):
        if sp.is_file() and sp.parent not in dirs:
            dirs.append(sp.parent)
    return dirs


def _determine_nn_players(
    gdir: Path,
    job: Dict[str, Any],
    all_major_pids: Sequence[int],
    cvtraj_players: Sequence[int],
) -> Set[int]:
    """Determine which major player IDs are controlled by the NN."""
    env = job.get("env") or {}
    mask_raw = (
        env.get("CIV5_NN_MASK")
        or env.get("CIV5_VARIANT_MASK")
        or job.get("nn_mask")
        or job.get("mask")
    )
    if mask_raw is not None and str(mask_raw).strip() != "":
        try:
            mask = int(str(mask_raw), 0)
            if mask > 0:
                selected = {pid for pid in all_major_pids if (mask >> pid) & 1}
                if selected:
                    return selected
        except ValueError:
            pass

    side = str(job.get("side", "")).strip().lower()
    if not side:
        m = _PAIR_DIR_RE.match(gdir.name)
        if m:
            side = m.group(2).lower()
    if side == "e":
        return {pid for pid in all_major_pids if pid % 2 == 0}
    if side == "o":
        return {pid for pid in all_major_pids if pid % 2 == 1}

    # Use `.cvtraj` recorded players if it covers a strict subset of majors
    if cvtraj_players:
        cv_set = {pid for pid in cvtraj_players if pid in all_major_pids}
        if 0 < len(cv_set) < len(all_major_pids):
            return cv_set

    # Default mirror-slot convention: even player slots are player_a (NN)
    return {pid for pid in all_major_pids if pid % 2 == 0}


def _find_closest_turn(turns_sorted: Sequence[int], target: int, tol: int = 2) -> Optional[int]:
    """Return exact `target` if present, else closest turn within `tol`, else None."""
    if not turns_sorted:
        return None
    if target in turns_sorted:
        return target
    best_t = min(turns_sorted, key=lambda t: abs(t - target))
    if abs(best_t - target) <= tol:
        return best_t
    return None


def _extract_row_metrics(row: Dict[str, str], has_culture_col: bool) -> Dict[str, float]:
    """Extract numeric metrics from one `summary.csv` row (with safe defaults for older CSVs)."""
    culture_val = (
        _safe_float(row.get("culture"))
        if has_culture_col
        else _safe_float(row.get("policies"))
    )
    return {
        "alive": _safe_float(row.get("alive"), 1.0),
        "cities": _safe_float(row.get("cities"), 0.0),
        "population": _safe_float(row.get("population"), 0.0),
        "science": _safe_float(row.get("science"), 0.0),
        "gold": _safe_float(row.get("gold"), 0.0),
        "gold_per_turn": _safe_float(row.get("gold_per_turn"), 0.0),
        "gross_gold": _safe_float(row.get("gross_gold"), 0.0),
        "building_maintenance": _safe_float(row.get("building_maintenance"), 0.0),
        "unit_cost": _safe_float(row.get("unit_cost"), 0.0),
        "production": _safe_float(row.get("production"), 0.0),
        "workers": _safe_float(row.get("workers"), 0.0),
        "improved_plots": _safe_float(row.get("improved_plots"), 0.0),
        "culture": culture_val,
        "policies": _safe_float(row.get("policies"), 0.0),
        "techs": _safe_float(row.get("techs"), 0.0),
        "military_might": _safe_float(row.get("military_might"), 0.0),
        "wonders": _safe_float(row.get("wonders"), 0.0),
        "happiness": _safe_float(row.get("happiness"), 0.0),
        "score": _safe_float(row.get("score"), 0.0),
        "wars": _safe_float(row.get("wars"), 0.0),
        "units": _safe_float(row.get("units"), 0.0),
        "military_units": _safe_float(row.get("military_units"), 0.0),
    }


def analyze_game_dir(gdir: Path, scan_cvtraj: bool = True) -> Optional[Dict[str, Any]]:
    """Forensically analyze a single completed game directory."""
    summary_path = gdir / "summary.csv"
    if not summary_path.is_file():
        return None

    rc_path = gdir / "rc"
    if rc_path.is_file():
        if rc_path.read_text(encoding="utf-8", errors="ignore").strip() != "0":
            return None

    job: Dict[str, Any] = {}
    job_path = gdir / "job.json"
    if job_path.is_file():
        try:
            job = json.loads(job_path.read_text(encoding="utf-8"))
        except Exception:
            job = {}

    # Parse summary.csv
    rows_by_turn: Dict[int, Dict[int, Dict[str, str]]] = defaultdict(dict)
    civ_by_pid: Dict[int, str] = {}
    has_culture_col = False
    summary_cols: Set[str] = set()
    all_happiness_vals: List[float] = []

    try:
        with open(summary_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            summary_cols = set(fieldnames)
            has_culture_col = "culture" in summary_cols
            for row in reader:
                t = _safe_int(row.get("turn"), -1)
                pid = _safe_int(row.get("player"), -1)
                if t < 0 or pid < 0:
                    continue
                rows_by_turn[t][pid] = row
                c_name = str(row.get("civ") or "").strip()
                if c_name:
                    civ_by_pid[pid] = c_name
                if t >= 10:
                    all_happiness_vals.append(_safe_float(row.get("happiness")))
    except Exception:
        return None

    has_workers_col = "workers" in summary_cols
    has_production_col = "production" in summary_cols
    available_econ_cols = sorted(c for c in OPTIONAL_ECON_COLS if c in summary_cols)

    if not rows_by_turn:
        return None

    turns_sorted = sorted(rows_by_turn.keys())
    final_turn = turns_sorted[-1]
    final_rows = rows_by_turn[final_turn]
    all_major_pids = sorted(civ_by_pid.keys())
    if not all_major_pids:
        return None

    # Auto-detect happiness scale: VP 0..100 approval scale vs excess-happiness centered at 0
    if all_happiness_vals and max(all_happiness_vals) > 55.0 and min(all_happiness_vals) >= 0.0:
        happiness_scale = "vp_approval_pct"
        unhappy_threshold = 50.0
    else:
        happiness_scale = "excess_happiness"
        unhappy_threshold = 0.0

    # Optional `.cvtraj` scan
    cvtraj_info: Dict[str, Any] = {
        "players": [],
        "records": 0,
        "per_player_unhappy_turn_frac": {},
        "per_player_mean_s9": {},
    }
    if scan_cvtraj:
        cvtraj_files = sorted(gdir.glob("*.cvtraj"))
        if cvtraj_files:
            cvtraj_info = scan_cvtraj_happiness(cvtraj_files[0])

    nn_pids = _determine_nn_players(gdir, job, all_major_pids, cvtraj_info["players"])
    opp_pids = set(all_major_pids) - nn_pids
    if not nn_pids or not opp_pids:
        return None

    # Determine winner & victory type
    victory_type = "Score/TurnLimit"
    winner_pid: Optional[int] = None
    stdout_path = gdir / "stdout.txt"
    if stdout_path.is_file():
        try:
            txt = stdout_path.read_text(encoding="utf-8", errors="ignore")
            m = _GAME_OVER_RE.search(txt)
            if m:
                win_team = int(m.group(2))
                vic_id = int(m.group(3))
                if win_team in all_major_pids:
                    winner_pid = win_team
                victory_type = VICTORY_ID_MAP.get(vic_id, f"Victory_{vic_id}")
        except Exception:
            pass

    if winner_pid is None:
        winner_pid = max(
            final_rows.keys(),
            key=lambda p: (
                _safe_float(final_rows[p].get("score"))
                if _safe_float(final_rows[p].get("alive"), 1.0) > 0.5
                else -1.0
            ),
        )

    nn_won = winner_pid in nn_pids

    # Compute final score shares
    tot_score = sum(
        max(_safe_float(final_rows[p].get("score")), 0.0)
        for p in final_rows
        if _safe_float(final_rows[p].get("alive"), 1.0) > 0.5
    )
    score_share_by_pid: Dict[int, float] = {}
    for p in all_major_pids:
        r = final_rows.get(p)
        if r and _safe_float(r.get("alive"), 1.0) > 0.5 and tot_score > 1e-6:
            score_share_by_pid[p] = max(_safe_float(r.get("score")), 0.0) / tot_score
        else:
            score_share_by_pid[p] = 0.0

    best_nn_pid = max(nn_pids, key=lambda p: score_share_by_pid.get(p, 0.0))
    top_opp_pid = max(opp_pids, key=lambda p: score_share_by_pid.get(p, 0.0))
    # Reference opponent for Gap Table: actual Winner on Losses, Top Opponent on Wins
    ref_opp_pid = winner_pid if not nn_won else top_opp_pid

    # -----------------------------------------------------------------------
    # Parse `events.csv` (captures split cleanly: NN-vs-Opp vs NN-on-NN friendly fire,
    # war declarations, peace warvaluelost)
    # -----------------------------------------------------------------------
    events_path = gdir / "events.csv"
    nn_caps_from_opp = 0
    opp_caps_from_nn = 0
    opp_caps_from_nn_before_t90 = 0
    nn_caps_from_nn = 0
    opp_caps_from_opp = 0
    nn_city_losses_by_pid: Counter = Counter()
    nn_early_city_losses_by_pid: Counter = Counter()
    nn_city_gains_by_pid: Counter = Counter()
    capture_events: List[Tuple[int, int, int]] = []  # (turn, capturer_pid, victim_pid)
    war_declarations: List[Tuple[int, int, int]] = []  # (turn, declarer_pid, target_pid)
    peace_nn_wvl = 0.0
    peace_opp_wvl = 0.0
    has_events = events_path.is_file()

    if has_events:
        try:
            with open(events_path, "r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    etype = str(row.get("type") or "").strip().lower()
                    t = _safe_int(row.get("turn"), -1)
                    pa = _safe_int(row.get("a"), -1)
                    pb = _safe_int(row.get("b"), -1)
                    detail = str(row.get("detail") or "")

                    if etype == "capture":
                        capture_events.append((t, pa, pb))
                        # Strictly separate NN-on-NN friendly fire from NN-vs-Opp captures
                        if pa in nn_pids and pb in nn_pids:
                            nn_caps_from_nn += 1
                        elif pa in nn_pids and pb not in nn_pids:
                            nn_caps_from_opp += 1
                            nn_city_gains_by_pid[pa] += 1
                        elif pb in nn_pids and pa not in nn_pids:
                            opp_caps_from_nn += 1
                            nn_city_losses_by_pid[pb] += 1
                            if t < 90:
                                opp_caps_from_nn_before_t90 += 1
                                nn_early_city_losses_by_pid[pb] += 1
                        elif pa in opp_pids and pb in opp_pids:
                            opp_caps_from_opp += 1
                    elif etype == "war":
                        if "declared" in detail.lower() and pa >= 0 and pb >= 0:
                            war_declarations.append((t, pa, pb))
                    elif etype == "peace":
                        m = _WARVALUE_RE.search(detail)
                        if m:
                            wv_a = float(m.group(1))
                            wv_b = float(m.group(2))
                            # Only count wars between an NN player and a non-NN opponent
                            if pa in nn_pids and pb not in nn_pids:
                                peace_nn_wvl += wv_a
                                peace_opp_wvl += wv_b
                            elif pb in nn_pids and pa not in nn_pids:
                                peace_nn_wvl += wv_b
                                peace_opp_wvl += wv_a
        except Exception:
            has_events = False

    nn_cities_lost_total = opp_caps_from_nn
    nn_cities_lost_before_t90 = opp_caps_from_nn_before_t90
    nn_cities_captured_total = nn_caps_from_opp

    # Fallback city-loss, elimination, worker-starvation & gold-bankruptcy detection from `summary.csv`
    nn_eliminated_before_t90 = False
    nn_eliminated_any = False
    summary_cities_lost_before_t90 = 0
    summary_cities_lost_total = 0
    per_pid_unhappy_turns: Dict[int, int] = Counter()
    per_pid_alive_turns: Dict[int, int] = Counter()
    per_pid_post40_alive_turns: Dict[int, int] = Counter()
    per_pid_zero_worker_turns: Dict[int, int] = Counter()
    per_pid_bankruptcy_turns: Dict[int, int] = Counter()
    per_pid_war_turns_summary: Dict[int, int] = Counter()
    per_pid_max_wars_summary: Dict[int, int] = Counter()
    nn_mil_unit_drops = 0
    opp_mil_unit_drops = 0

    prev_cities: Dict[int, int] = {}
    prev_mil_units: Dict[int, int] = {}
    for t in turns_sorted:
        trows = rows_by_turn[t]
        for pid in all_major_pids:
            r = trows.get(pid)
            if not r:
                continue
            alive = _safe_float(r.get("alive"), 1.0) > 0.5
            cities = _safe_int(r.get("cities"))
            hap = _safe_float(r.get("happiness"))
            wars_cnt = _safe_int(r.get("wars"))
            mil_u = _safe_int(r.get("military_units"), _safe_int(r.get("units")))
            gold_val = _safe_float(r.get("gold"), 0.0)
            gpt_val = _safe_float(r.get("gold_per_turn"), 0.0)
            workers_val = _safe_int(r.get("workers"), 0)

            if pid in nn_pids:
                if not alive:
                    nn_eliminated_any = True
                    if t < 90:
                        nn_eliminated_before_t90 = True
                else:
                    if t >= 10:
                        per_pid_alive_turns[pid] += 1
                        if hap < unhappy_threshold:
                            per_pid_unhappy_turns[pid] += 1
                        if wars_cnt > 0:
                            per_pid_war_turns_summary[pid] += 1
                        if wars_cnt > per_pid_max_wars_summary[pid]:
                            per_pid_max_wars_summary[pid] = wars_cnt
                    if t >= 40:
                        per_pid_post40_alive_turns[pid] += 1
                        if has_workers_col and workers_val == 0:
                            per_pid_zero_worker_turns[pid] += 1
                        if gold_val <= 0.0 and gpt_val < 0.0:
                            per_pid_bankruptcy_turns[pid] += 1

                if pid in prev_cities and cities < prev_cities[pid]:
                    lost = prev_cities[pid] - cities
                    summary_cities_lost_total += lost
                    if t < 90:
                        summary_cities_lost_before_t90 += lost

                if pid in prev_mil_units and mil_u < prev_mil_units[pid]:
                    nn_mil_unit_drops += prev_mil_units[pid] - mil_u
            else:
                if pid in prev_mil_units and mil_u < prev_mil_units[pid]:
                    opp_mil_unit_drops += prev_mil_units[pid] - mil_u

            prev_cities[pid] = cities
            prev_mil_units[pid] = mil_u

    # Use events.csv capture counts when present; fall back to summary.csv drops otherwise
    eff_cities_lost_total = opp_caps_from_nn if has_events else summary_cities_lost_total
    eff_cities_lost_before_t90 = opp_caps_from_nn_before_t90 if has_events else summary_cities_lost_before_t90

    # -----------------------------------------------------------------------
    # Parse `wars.csv` (War & Siege Funnel across NN_vs_Opp, NN_vs_NN, Opp_vs_Opp)
    # -----------------------------------------------------------------------
    wars_path = gdir / "wars.csv"
    has_wars = wars_path.is_file()
    major_pid_set = set(all_major_pids)

    nn_major_enemies_by_turn: Dict[int, Dict[int, Set[int]]] = defaultdict(lambda: defaultdict(set))
    # Track war episodes across NN_vs_Opp, NN_vs_NN, Opp_vs_Opp (major civs)
    # Active episode state keyed by (cat, p1, p2) where for NN_vs_Opp p1=nn_p, p2=opp_p
    active_major_eps: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    completed_major_eps: List[Dict[str, Any]] = []
    # Also track NN vs minor/CS warvalue_lost separately if needed for total_nn_wvl
    active_minor_eps: Dict[Tuple[int, int], Tuple[int, float, float]] = {}
    wars_nn_wvl = 0.0
    wars_opp_wvl = 0.0

    def _new_war_ep(
        cat: str,
        p1: int,
        p2: int,
        turn: int,
        agg1: int,
        agg2: int,
        in_1to2: int,
        in_2to1: int,
        wvl1: float,
        wvl2: float,
        ws1: float,
        ws2: float,
        mil1: float,
        mil2: float,
    ) -> Dict[str, Any]:
        return {
            "category": cat,
            "p1": p1,
            "p2": p2,
            "start_turn": turn,
            "end_turn": turn,
            "turns": 1,
            "start_agg1": agg1,
            "start_agg2": agg2,
            "start_mil1": mil1,
            "start_mil2": mil2,
            "max_in_1to2": in_1to2,
            "max_in_2to1": in_2to1,
            "max_wvl1": wvl1,
            "max_wvl2": wvl2,
            "min_ws1": ws1,
            "max_ws1": ws1,
            "end_ws1": ws1,
            "end_ws2": ws2,
        }

    def _finalize_major_ep(ep: Dict[str, Any]) -> None:
        nonlocal wars_nn_wvl, wars_opp_wvl
        cat = ep["category"]
        p1, p2 = ep["p1"], ep["p2"]
        st, et = ep["start_turn"], ep["end_turn"]

        # Attribute captures from events.csv to this war episode
        caps_1to2 = 0
        caps_2to1 = 0
        for ct, ca, cb in capture_events:
            if st - 1 <= ct <= et + 2:
                if ca == p1 and cb == p2:
                    caps_1to2 += 1
                elif ca == p2 and cb == p1:
                    caps_2to1 += 1
        ep["caps_1to2"] = caps_1to2
        ep["caps_2to1"] = caps_2to1

        if cat == "NN_vs_Opp":
            wars_nn_wvl += ep["max_wvl1"]
            wars_opp_wvl += ep["max_wvl2"]

            # Resolve declarer: prefer explicit `events.csv` `war` declaration near start_turn
            nn_declared: Optional[bool] = None
            for dt, da, db in war_declarations:
                if abs(dt - st) <= 2 and {da, db} == {p1, p2}:
                    nn_declared = da == p1
                    break
            if nn_declared is None:
                if ep["start_agg1"] != ep["start_agg2"]:
                    nn_declared = ep["start_agg1"] == 1
                else:
                    nn_declared = ep["start_agg1"] == 1

            ep["nn_declared"] = bool(nn_declared)
            ep["outnumbered_dow"] = bool(
                nn_declared and ep["start_mil2"] > 0.0 and ep["start_mil1"] < 0.9 * ep["start_mil2"]
            )
            ep["phony_no_show"] = bool(ep["max_in_1to2"] == 0)
            ep["deep_invasion"] = bool(ep["max_in_1to2"] >= 4)
            ep["stalled_deep_invasion"] = bool(ep["max_in_1to2"] >= 4 and caps_1to2 == 0)

        completed_major_eps.append(ep)

    if has_wars:
        try:
            with open(wars_path, "r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    t = _safe_int(row.get("turn"), -1)
                    pa = _safe_int(row.get("a"), -1)
                    pb = _safe_int(row.get("b"), -1)
                    if t < 0 or pa < 0 or pb < 0:
                        continue
                    wvl_a = _safe_float(row.get("a_warvalue_lost"))
                    wvl_b = _safe_float(row.get("b_warvalue_lost"))
                    agg_a = _safe_int(row.get("a_aggressor"), 0)
                    agg_b = _safe_int(row.get("b_aggressor"), 0)
                    in_ab = _safe_int(row.get("a_units_in_b"), 0)
                    in_ba = _safe_int(row.get("b_units_in_a"), 0)
                    ws_a = _safe_float(row.get("a_warscore"), 0.0)
                    ws_b = _safe_float(row.get("b_warscore"), 0.0)
                    mil_a = _safe_float(row.get("a_military"), 0.0)
                    mil_b = _safe_float(row.get("b_military"), 0.0)

                    both_major = (pa in major_pid_set) and (pb in major_pid_set)
                    if both_major:
                        if pa in nn_pids and pb in opp_pids:
                            cat = "NN_vs_Opp"
                            p1, p2 = pa, pb
                            agg1, agg2 = agg_a, agg_b
                            in12, in21 = in_ab, in_ba
                            wvl1, wvl2 = wvl_a, wvl_b
                            ws1, ws2 = ws_a, ws_b
                            mil1, mil2 = mil_a, mil_b
                            nn_major_enemies_by_turn[p1][t].add(p2)
                        elif pb in nn_pids and pa in opp_pids:
                            cat = "NN_vs_Opp"
                            p1, p2 = pb, pa
                            agg1, agg2 = agg_b, agg_a
                            in12, in21 = in_ba, in_ab
                            wvl1, wvl2 = wvl_b, wvl_a
                            ws1, ws2 = ws_b, ws_a
                            mil1, mil2 = mil_b, mil_a
                            nn_major_enemies_by_turn[p1][t].add(p2)
                        elif pa in nn_pids and pb in nn_pids:
                            cat = "NN_vs_NN"
                            if pa <= pb:
                                p1, p2, agg1, agg2, in12, in21, wvl1, wvl2, ws1, ws2, mil1, mil2 = (
                                    pa, pb, agg_a, agg_b, in_ab, in_ba, wvl_a, wvl_b, ws_a, ws_b, mil_a, mil_b
                                )
                            else:
                                p1, p2, agg1, agg2, in12, in21, wvl1, wvl2, ws1, ws2, mil1, mil2 = (
                                    pb, pa, agg_b, agg_a, in_ba, in_ab, wvl_b, wvl_a, ws_b, ws_a, mil_b, mil_a
                                )
                        elif pa in opp_pids and pb in opp_pids:
                            cat = "Opp_vs_Opp"
                            if pa <= pb:
                                p1, p2, agg1, agg2, in12, in21, wvl1, wvl2, ws1, ws2, mil1, mil2 = (
                                    pa, pb, agg_a, agg_b, in_ab, in_ba, wvl_a, wvl_b, ws_a, ws_b, mil_a, mil_b
                                )
                            else:
                                p1, p2, agg1, agg2, in12, in21, wvl1, wvl2, ws1, ws2, mil1, mil2 = (
                                    pb, pa, agg_b, agg_a, in_ba, in_ab, wvl_b, wvl_a, ws_b, ws_a, mil_b, mil_a
                                )
                        else:
                            continue

                        ep_key = (cat, p1, p2)
                        if ep_key in active_major_eps:
                            cur = active_major_eps[ep_key]
                            # Gap > 2 turns or warvalue_lost counter reset => new war episode
                            if t > cur["end_turn"] + 2 or (
                                wvl1 < cur["max_wvl1"] * 0.5 and wvl2 < cur["max_wvl2"] * 0.5
                            ):
                                _finalize_major_ep(cur)
                                active_major_eps[ep_key] = _new_war_ep(
                                    cat, p1, p2, t, agg1, agg2, in12, in21, wvl1, wvl2, ws1, ws2, mil1, mil2
                                )
                            else:
                                if t > cur["end_turn"]:
                                    cur["turns"] += 1
                                cur["end_turn"] = max(cur["end_turn"], t)
                                cur["max_in_1to2"] = max(cur["max_in_1to2"], in12)
                                cur["max_in_2to1"] = max(cur["max_in_2to1"], in21)
                                cur["max_wvl1"] = max(cur["max_wvl1"], wvl1)
                                cur["max_wvl2"] = max(cur["max_wvl2"], wvl2)
                                cur["min_ws1"] = min(cur["min_ws1"], ws1)
                                cur["max_ws1"] = max(cur["max_ws1"], ws1)
                                cur["end_ws1"] = ws1
                                cur["end_ws2"] = ws2
                        else:
                            active_major_eps[ep_key] = _new_war_ep(
                                cat, p1, p2, t, agg1, agg2, in12, in21, wvl1, wvl2, ws1, ws2, mil1, mil2
                            )
                    else:
                        # NN vs minor/City-State warvalue tracking (kept out of major War Funnel)
                        if pa in nn_pids and pb not in nn_pids:
                            mkey = (pa, pb)
                            cur_nn, cur_op = wvl_a, wvl_b
                        elif pb in nn_pids and pa not in nn_pids:
                            mkey = (pb, pa)
                            cur_nn, cur_op = wvl_b, wvl_a
                        else:
                            continue
                        if mkey in active_minor_eps:
                            prev_t, max_nn, max_op = active_minor_eps[mkey]
                            if t > prev_t + 2 or (cur_nn < max_nn * 0.5 and cur_op < max_op * 0.5):
                                wars_nn_wvl += max_nn
                                wars_opp_wvl += max_op
                                active_minor_eps[mkey] = (t, cur_nn, cur_op)
                            else:
                                active_minor_eps[mkey] = (t, max(max_nn, cur_nn), max(max_op, cur_op))
                        else:
                            active_minor_eps[mkey] = (t, cur_nn, cur_op)

            for ep in active_major_eps.values():
                _finalize_major_ep(ep)
            for _mk, (_lt, max_nn, max_op) in active_minor_eps.items():
                wars_nn_wvl += max_nn
                wars_opp_wvl += max_op
        except Exception:
            has_wars = False

    # Summarize per-game War Funnel counts across NN_vs_Opp, NN_vs_NN, Opp_vs_Opp
    nn_vs_opp_eps = [e for e in completed_major_eps if e["category"] == "NN_vs_Opp"]
    nn_vs_nn_eps = [e for e in completed_major_eps if e["category"] == "NN_vs_NN"]
    opp_vs_opp_eps = [e for e in completed_major_eps if e["category"] == "Opp_vs_Opp"]

    nn_vs_nn_war_turns = sum(int(e["turns"]) for e in nn_vs_nn_eps)
    nn_vs_nn_wvl = sum(float(e["max_wvl1"] + e["max_wvl2"]) for e in nn_vs_nn_eps)

    game_war_funnel: Dict[str, Any] = {
        "nn_vs_opp_wars": len(nn_vs_opp_eps),
        "nn_declared": sum(1 for e in nn_vs_opp_eps if e.get("nn_declared")),
        "outnumbered_dow": sum(1 for e in nn_vs_opp_eps if e.get("outnumbered_dow")),
        "phony_no_show": sum(1 for e in nn_vs_opp_eps if e.get("phony_no_show")),
        "deep_invasions": sum(1 for e in nn_vs_opp_eps if e.get("deep_invasion")),
        "stalled_deep_invasions": sum(1 for e in nn_vs_opp_eps if e.get("stalled_deep_invasion")),
        "nn_caps_in_deep_invasions": sum(int(e["caps_1to2"]) for e in nn_vs_opp_eps if e.get("deep_invasion")),
        "nn_caps_from_opp_wars": sum(int(e["caps_1to2"]) for e in nn_vs_opp_eps),
        "opp_caps_from_nn_wars": sum(int(e["caps_2to1"]) for e in nn_vs_opp_eps),
        "end_nn_warscores": [float(e["end_ws1"]) for e in nn_vs_opp_eps],
        "nn_vs_nn_wars": len(nn_vs_nn_eps),
        "nn_vs_nn_war_turns": nn_vs_nn_war_turns,
        "nn_vs_nn_caps": nn_caps_from_nn,
        "nn_vs_nn_wvl": round(nn_vs_nn_wvl, 1),
        "opp_vs_opp_wars": len(opp_vs_opp_eps),
        "opp_vs_opp_caps": opp_caps_from_opp,
    }

    # Combine warvalue lost (prefer wars.csv since it includes ongoing wars at final turn;
    # fall back to peace events if wars.csv is absent)
    total_nn_wvl = wars_nn_wvl if has_wars else peace_nn_wvl
    total_opp_wvl = wars_opp_wvl if has_wars else peace_opp_wvl

    # Compute per-NN-player war & dogpile stats
    max_simultaneous_major_enemies = 0
    dogpile_turns_best = 0
    war_frac_by_nn: Dict[int, float] = {}
    denom_turns = max(1, len([t for t in turns_sorted if t >= 10]))

    for pid in nn_pids:
        if has_wars:
            tmap = nn_major_enemies_by_turn.get(pid, {})
            war_turns = len(tmap)
            max_sim = max((len(es) for es in tmap.values()), default=0)
            dog_turns = sum(1 for es in tmap.values() if len(es) >= 2)
        else:
            war_turns = per_pid_war_turns_summary.get(pid, 0)
            max_sim = per_pid_max_wars_summary.get(pid, 0)
            dog_turns = 0
        war_frac_by_nn[pid] = war_turns / denom_turns
        max_simultaneous_major_enemies = max(max_simultaneous_major_enemies, max_sim)
        dogpile_turns_best = max(dogpile_turns_best, dog_turns)

    mean_nn_war_frac = float(np.mean(list(war_frac_by_nn.values()))) if war_frac_by_nn else 0.0
    max_nn_war_frac = max(war_frac_by_nn.values()) if war_frac_by_nn else 0.0

    # Happiness collapse stats (summary.csv + cvtraj s[9])
    summary_unhappy_fracs = [
        per_pid_unhappy_turns.get(pid, 0) / max(1, per_pid_alive_turns.get(pid, 1))
        for pid in nn_pids
    ]
    mean_nn_unhappy_frac = float(np.mean(summary_unhappy_fracs)) if summary_unhappy_fracs else 0.0
    max_nn_unhappy_frac = max(summary_unhappy_fracs) if summary_unhappy_fracs else 0.0

    cv_unhappy_map = cvtraj_info.get("per_player_unhappy_turn_frac") or {}
    cv_unhappy_vals = [cv_unhappy_map[p] for p in nn_pids if p in cv_unhappy_map]
    mean_cv_unhappy_frac = float(np.mean(cv_unhappy_vals)) if cv_unhappy_vals else 0.0
    max_cv_unhappy_frac = max(cv_unhappy_vals) if cv_unhappy_vals else 0.0

    # -----------------------------------------------------------------------
    # Turn-50 / Turn-100 / Turn-150 / Turn-200 Snapshots
    # -----------------------------------------------------------------------
    snapshots: Dict[int, Dict[str, Dict[str, float]]] = {}
    for cp in CHECKPOINT_TURNS:
        actual_t = _find_closest_turn(turns_sorted, cp, tol=2)
        if actual_t is None:
            continue
        trows = rows_by_turn[actual_t]
        nn_metrics_list = [
            _extract_row_metrics(trows[p], has_culture_col)
            for p in nn_pids
            if p in trows
        ]
        opp_ref_row = trows.get(ref_opp_pid)
        if not nn_metrics_list or not opp_ref_row:
            continue

        nn_mean: Dict[str, float] = {}
        for k in nn_metrics_list[0].keys():
            nn_mean[k] = float(np.mean([m[k] for m in nn_metrics_list]))

        opp_ref = _extract_row_metrics(opp_ref_row, has_culture_col)
        snapshots[cp] = {
            "nn_mean": nn_mean,
            "ref_opp": opp_ref,
        }

    # Check Econ / Science / Pop Snowball Deficit across Turns 120–200
    late_turns = [t for t in turns_sorted if 120 <= t <= 200]
    if not late_turns and turns_sorted:
        late_turns = [turns_sorted[-1]]

    sci_ratios: List[float] = []
    pop_ratios: List[float] = []
    score_ratios: List[float] = []
    # Sample up to ~9 evenly spaced turns in T120..200 for speed & stability
    sample_step = max(1, len(late_turns) // 9)
    for t in late_turns[::sample_step]:
        trows = rows_by_turn[t]
        leader_sci = max((_safe_float(r.get("science")) for r in trows.values()), default=0.0)
        leader_pop = max((_safe_float(r.get("population")) for r in trows.values()), default=0.0)
        leader_score = max((_safe_float(r.get("score")) for r in trows.values()), default=0.0)

        nn_sci = float(np.mean([_safe_float(trows[p].get("science")) for p in nn_pids if p in trows]))
        nn_pop = float(np.mean([_safe_float(trows[p].get("population")) for p in nn_pids if p in trows]))
        nn_score = float(np.mean([_safe_float(trows[p].get("score")) for p in nn_pids if p in trows]))

        if leader_sci > 1.0:
            sci_ratios.append(nn_sci / leader_sci)
        if leader_pop > 1.0:
            pop_ratios.append(nn_pop / leader_pop)
        if leader_score > 1.0:
            score_ratios.append(nn_score / leader_score)

    mean_sci_ratio = float(np.mean(sci_ratios)) if sci_ratios else 1.0
    mean_pop_ratio = float(np.mean(pop_ratios)) if pop_ratios else 1.0
    mean_score_ratio = float(np.mean(score_ratios)) if score_ratios else 1.0

    # Worker starvation & gold bankruptcy stats (post-T40 alive turns)
    zero_worker_fracs = [
        per_pid_zero_worker_turns.get(pid, 0) / max(1, per_pid_post40_alive_turns.get(pid, 1))
        for pid in nn_pids
        if per_pid_post40_alive_turns.get(pid, 0) > 0
    ]
    mean_nn_zero_worker_frac = float(np.mean(zero_worker_fracs)) if (has_workers_col and zero_worker_fracs) else 0.0
    max_nn_zero_worker_frac = max(zero_worker_fracs) if (has_workers_col and zero_worker_fracs) else 0.0

    bankruptcy_fracs = [
        per_pid_bankruptcy_turns.get(pid, 0) / max(1, per_pid_post40_alive_turns.get(pid, 1))
        for pid in nn_pids
        if per_pid_post40_alive_turns.get(pid, 0) > 0
    ]
    mean_nn_bankruptcy_frac = float(np.mean(bankruptcy_fracs)) if bankruptcy_fracs else 0.0
    max_nn_bankruptcy_frac = max(bankruptcy_fracs) if bankruptcy_fracs else 0.0

    # Structural T100 infrastructure & wonder-trap diagnostics
    t100_snap = snapshots.get(100)
    t100_prod_ratio = 1.0
    t100_cities_ratio = 1.0
    t100_pop_ratio = 1.0
    t100_wonder_trap_civs = 0
    flag_wonder_trap = False
    if t100_snap is not None:
        nn100 = t100_snap["nn_mean"]
        op100 = t100_snap["ref_opp"]
        if has_production_col and op100.get("production", 0.0) > 1.0:
            t100_prod_ratio = nn100["production"] / op100["production"]
        if op100.get("cities", 0.0) > 0.5:
            t100_cities_ratio = nn100["cities"] / op100["cities"]
        if op100.get("population", 0.0) > 1.0:
            t100_pop_ratio = nn100["population"] / op100["population"]

        # Check per-NN civ wonder-trap at T100 (built >=1 wonder while stuck at <=2 cities vs opp)
        t100_actual = _find_closest_turn(turns_sorted, 100, tol=2)
        if t100_actual is not None:
            t100_rows = rows_by_turn[t100_actual]
            for pid in nn_pids:
                r = t100_rows.get(pid)
                if not r or _safe_float(r.get("alive"), 1.0) <= 0.5:
                    continue
                if _safe_int(r.get("wonders")) >= 1 and _safe_int(r.get("cities")) <= 2:
                    t100_wonder_trap_civs += 1

        # Wonder-Trap Under-Expansion triggers when NN builds more wonders while trailing in cities/prod
        flag_wonder_trap = bool(
            (nn100["wonders"] > op100["wonders"] + 0.25 and nn100["cities"] <= op100["cities"] - 1.0)
            or (t100_wonder_trap_civs >= 1 and op100["cities"] >= 3.5)
        )

    t100_infra_collapse = bool(
        (has_production_col and t100_prod_ratio < 0.72)
        or t100_cities_ratio < 0.72
        or t100_pop_ratio < 0.72
    )

    # -----------------------------------------------------------------------
    # Evaluate 9 Loss Taxonomy Flags (and Structural-First Primary Cause)
    # -----------------------------------------------------------------------
    flag_early_rush = bool(nn_eliminated_before_t90 or eff_cities_lost_before_t90 >= 1)

    flag_worker_starvation = bool(
        has_workers_col and (mean_nn_zero_worker_frac > 0.15 or max_nn_zero_worker_frac > 0.15)
    )

    flag_gold_bankruptcy = bool(
        mean_nn_bankruptcy_frac > 0.15 or max_nn_bankruptcy_frac > 0.25
    )

    flag_happiness = bool(
        mean_nn_unhappy_frac > 0.30
        or max_nn_unhappy_frac > 0.30
        or mean_cv_unhappy_frac > 0.30
        or max_cv_unhappy_frac > 0.30
    )

    flag_friendly_fire = bool(
        nn_caps_from_nn >= 1
        or (len(nn_vs_nn_eps) >= 1 and (nn_vs_nn_wvl >= 150.0 or nn_vs_nn_war_turns >= 25))
    )

    if total_nn_wvl >= 100.0 or total_opp_wvl >= 100.0:
        combat_trade_ratio = total_opp_wvl / max(1.0, total_nn_wvl)
        flag_tactical_attrition = bool(total_nn_wvl >= 100.0 and total_nn_wvl > total_opp_wvl * 1.25)
    else:
        combat_trade_ratio = (opp_mil_unit_drops / max(1.0, nn_mil_unit_drops)) if (nn_mil_unit_drops + opp_mil_unit_drops) >= 10 else 1.0
        flag_tactical_attrition = bool(nn_mil_unit_drops >= 8 and nn_mil_unit_drops > opp_mil_unit_drops * 1.35)

    net_city_gains = nn_caps_from_opp - eff_cities_lost_total
    flag_dogpile = bool(
        (max_simultaneous_major_enemies >= 2 and (dogpile_turns_best >= 3 or not has_wars))
        or ((mean_nn_war_frac > 0.40 or max_nn_war_frac > 0.40) and net_city_gains <= 0)
    )

    # Allow econ_snowball_deficit to fire on structural T100 collapse even if late cities were lost
    flag_econ_snowball = bool(
        not flag_early_rush
        and (
            t100_infra_collapse
            or (
                eff_cities_lost_total == 0
                and not nn_eliminated_any
                and (mean_sci_ratio < 0.85 or mean_pop_ratio < 0.85 or mean_score_ratio < 0.85)
            )
        )
    )

    taxonomy_flags: Dict[str, bool] = {
        "early_rush_death": flag_early_rush,
        "wonder_trap_underexpansion": flag_wonder_trap,
        "worker_starvation": flag_worker_starvation,
        "gold_bankruptcy_spiral": flag_gold_bankruptcy,
        "happiness_collapse": flag_happiness,
        "econ_snowball_deficit": flag_econ_snowball,
        "friendly_fire_self_sabotage": flag_friendly_fire,
        "diplomacy_dogpile": flag_dogpile,
        "tactical_attrition": flag_tactical_attrition,
    }

    primary_cause = "other_close_loss"
    if not nn_won:
        # Don't let late-game war flags mask structural T100 infrastructure collapse!
        priority_order = PRIMARY_CAUSE_PRIORITY if t100_infra_collapse else COMPETITIVE_T100_CAUSE_PRIORITY
        for k in priority_order:
            if taxonomy_flags[k]:
                primary_cause = k
                break
        # If survived cleanly without triggering <0.85 ratio (e.g. close econ lag), classify cleanly
        if primary_cause == "other_close_loss" and eff_cities_lost_total == 0 and not nn_eliminated_any:
            primary_cause = "econ_snowball_deficit"
            taxonomy_flags["econ_snowball_deficit"] = True

    map_label = normalize_map_name(
        str(job.get("map") or job.get("map_label") or gdir.name)
    )
    env = job.get("env") or {}
    raw_handicap = str(job.get("opp_handicap") or env.get("CIV5_NN_OPPONENT_HANDICAP") or "")
    handicap_label = normalize_handicap_label(raw_handicap) if raw_handicap else _infer_handicap_from_path(gdir)

    return {
        "dir": str(gdir.name),
        "parent": str(gdir.parent.name),
        "seed": _safe_int(job.get("seed"), 0),
        "map": map_label,
        "handicap": handicap_label,
        "player_a": str(job.get("player_a", "nn")),
        "player_b": str(job.get("player_b", "r3_baseline")),
        "final_turn": final_turn,
        "victory_type": victory_type,
        "nn_won": nn_won,
        "winner_pid": winner_pid,
        "winner_civ": civ_by_pid.get(winner_pid, f"P{winner_pid}"),
        "best_nn_pid": best_nn_pid,
        "best_nn_civ": civ_by_pid.get(best_nn_pid, f"P{best_nn_pid}"),
        "nn_pids": sorted(nn_pids),
        "opp_pids": sorted(opp_pids),
        "nn_civs": [civ_by_pid.get(p, f"P{p}") for p in sorted(nn_pids)],
        "opp_civs": [civ_by_pid.get(p, f"P{p}") for p in sorted(opp_pids)],
        "score_share_by_pid": {str(k): round(v, 4) for k, v in score_share_by_pid.items()},
        "nn_mean_share": round(float(np.mean([score_share_by_pid[p] for p in nn_pids])), 4),
        "opp_mean_share": round(float(np.mean([score_share_by_pid[p] for p in opp_pids])), 4),
        "has_culture_col": has_culture_col,
        "available_econ_cols": available_econ_cols,
        "has_events": has_events,
        "has_wars": has_wars,
        "has_cvtraj": cvtraj_info["records"] > 0,
        "happiness_scale": happiness_scale,
        "war_funnel": game_war_funnel,
        "diagnostics": {
            "nn_cities_lost_total": eff_cities_lost_total,
            "nn_cities_lost_before_t90": eff_cities_lost_before_t90,
            "nn_cities_captured_total": nn_caps_from_opp,
            "nn_caps_from_opp": nn_caps_from_opp,
            "opp_caps_from_nn": eff_cities_lost_total,
            "nn_caps_from_nn": nn_caps_from_nn,
            "nn_eliminated_before_t90": nn_eliminated_before_t90,
            "mean_nn_zero_worker_frac": round(mean_nn_zero_worker_frac, 4),
            "max_nn_zero_worker_frac": round(max_nn_zero_worker_frac, 4),
            "mean_nn_bankruptcy_frac": round(mean_nn_bankruptcy_frac, 4),
            "max_nn_bankruptcy_frac": round(max_nn_bankruptcy_frac, 4),
            "t100_prod_ratio": round(t100_prod_ratio, 4),
            "t100_cities_ratio": round(t100_cities_ratio, 4),
            "t100_wonder_trap_civs": t100_wonder_trap_civs,
            "t100_infra_collapse": t100_infra_collapse,
            "mean_nn_unhappy_frac": round(mean_nn_unhappy_frac, 4),
            "max_nn_unhappy_frac": round(max_nn_unhappy_frac, 4),
            "mean_cv_unhappy_frac": round(mean_cv_unhappy_frac, 4),
            "max_cv_unhappy_frac": round(max_cv_unhappy_frac, 4),
            "total_nn_warvalue_lost": round(total_nn_wvl, 1),
            "total_opp_warvalue_lost": round(total_opp_wvl, 1),
            "combat_trade_ratio": round(combat_trade_ratio, 3),
            "max_simultaneous_major_enemies": max_simultaneous_major_enemies,
            "dogpile_turns_max": dogpile_turns_best,
            "mean_nn_war_frac": round(mean_nn_war_frac, 4),
            "max_nn_war_frac": round(max_nn_war_frac, 4),
            "late_sci_ratio_vs_leader": round(mean_sci_ratio, 4),
            "late_pop_ratio_vs_leader": round(mean_pop_ratio, 4),
            "late_score_ratio_vs_leader": round(mean_score_ratio, 4),
        },
        "taxonomy_flags": taxonomy_flags,
        "primary_cause": primary_cause if not nn_won else None,
        "snapshots": {str(k): v for k, v in snapshots.items()},
    }


# ---------------------------------------------------------------------------
# Aggregation Across Games
# ---------------------------------------------------------------------------
CORE_GAP_METRICS: Tuple[Tuple[str, str], ...] = (
    ("cities", "Cities"),
    ("population", "Pop"),
    ("production", "Prod"),
    ("science", "Science"),
    ("techs", "Techs"),
    ("workers", "Workers"),
    ("improved_plots", "Impr Plots"),
    ("wonders", "Wonders"),
    ("military_units", "Mil Units"),
    ("military_might", "Mil Might"),
    ("score", "Score"),
)

ECON_GAP_METRICS: Tuple[Tuple[str, str], ...] = (
    ("gold", "Gold"),
    ("gold_per_turn", "GPT"),
    ("gross_gold", "Gross Gold"),
    ("building_maintenance", "Bldg Maint"),
    ("unit_cost", "Unit Cost"),
    ("culture", "Culture/Pol"),
    ("happiness", "Happiness"),
)

GAP_METRICS: Tuple[Tuple[str, str], ...] = CORE_GAP_METRICS + ECON_GAP_METRICS


def _aggregate_war_funnel(games: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate War & Siege Funnel stats across a list of games."""
    wg = [g for g in games if g.get("has_wars")]
    n_g = len(wg)
    if n_g == 0:
        return {"n_games_with_wars": 0}

    nn_opp_wars = sum(int(g["war_funnel"]["nn_vs_opp_wars"]) for g in wg)
    nn_decl = sum(int(g["war_funnel"]["nn_declared"]) for g in wg)
    outnum = sum(int(g["war_funnel"]["outnumbered_dow"]) for g in wg)
    phony = sum(int(g["war_funnel"]["phony_no_show"]) for g in wg)
    deep = sum(int(g["war_funnel"]["deep_invasions"]) for g in wg)
    stalled = sum(int(g["war_funnel"]["stalled_deep_invasions"]) for g in wg)
    caps_deep = sum(int(g["war_funnel"]["nn_caps_in_deep_invasions"]) for g in wg)
    nn_caps_opp = sum(int(g["diagnostics"].get("nn_caps_from_opp", 0)) for g in wg)
    opp_caps_nn = sum(int(g["diagnostics"].get("opp_caps_from_nn", 0)) for g in wg)
    end_ws: List[float] = []
    for g in wg:
        end_ws.extend(g["war_funnel"].get("end_nn_warscores") or [])

    nn_nn_wars = sum(int(g["war_funnel"]["nn_vs_nn_wars"]) for g in wg)
    nn_nn_caps = sum(int(g["war_funnel"]["nn_vs_nn_caps"]) for g in wg)
    nn_nn_wvl = sum(float(g["war_funnel"]["nn_vs_nn_wvl"]) for g in wg)
    opp_opp_wars = sum(int(g["war_funnel"]["opp_vs_opp_wars"]) for g in wg)
    opp_opp_caps = sum(int(g["war_funnel"]["opp_vs_opp_caps"]) for g in wg)

    return {
        "n_games_with_wars": n_g,
        "nn_vs_opp_wars": nn_opp_wars,
        "nn_vs_opp_wars_per_game": round(nn_opp_wars / n_g, 2),
        "nn_declared_count": nn_decl,
        "nn_declared_pct": round(100.0 * nn_decl / nn_opp_wars, 1) if nn_opp_wars > 0 else 0.0,
        "outnumbered_dow_count": outnum,
        "outnumbered_dow_pct_of_nn_dows": round(100.0 * outnum / nn_decl, 1) if nn_decl > 0 else 0.0,
        "outnumbered_dow_pct_of_all_wars": round(100.0 * outnum / nn_opp_wars, 1) if nn_opp_wars > 0 else 0.0,
        "phony_no_show_count": phony,
        "phony_no_show_pct": round(100.0 * phony / nn_opp_wars, 1) if nn_opp_wars > 0 else 0.0,
        "deep_invasions": deep,
        "stalled_deep_invasions": stalled,
        "stalled_deep_invasion_pct": round(100.0 * stalled / deep, 1) if deep > 0 else 0.0,
        "nn_caps_in_deep_invasions": caps_deep,
        "caps_per_deep_invasion": round(caps_deep / deep, 3) if deep > 0 else 0.0,
        "nn_caps_from_opp": nn_caps_opp,
        "opp_caps_from_nn": opp_caps_nn,
        "mean_end_nn_warscore": round(float(np.mean(end_ws)), 1) if end_ws else None,
        "nn_vs_nn_wars": nn_nn_wars,
        "nn_vs_nn_wars_per_game": round(nn_nn_wars / n_g, 2),
        "nn_vs_nn_caps": nn_nn_caps,
        "nn_vs_nn_wvl": round(nn_nn_wvl, 1),
        "opp_vs_opp_wars": opp_opp_wars,
        "opp_vs_opp_wars_per_game": round(opp_opp_wars / n_g, 2),
        "opp_vs_opp_caps": opp_opp_caps,
    }


def aggregate_games(games: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-game forensics into taxonomy, checkpoint gap tables, and map/civ breakdowns."""
    n_games = len(games)
    wins = [g for g in games if g["nn_won"]]
    losses = [g for g in games if not g["nn_won"]]
    n_wins = len(wins)
    n_losses = len(losses)

    # 1. Loss Taxonomy
    primary_counts = Counter(g["primary_cause"] for g in losses if g.get("primary_cause"))
    multilabel_counts = Counter()
    for g in losses:
        for k, triggered in (g.get("taxonomy_flags") or {}).items():
            if triggered:
                multilabel_counts[k] += 1

    taxonomy: Dict[str, Any] = {
        "n_losses": n_losses,
        "primary": {},
        "multilabel": {},
    }
    for key, label in TAXONOMY_KEYS:
        pc = int(primary_counts.get(key, 0))
        mc = int(multilabel_counts.get(key, 0))
        taxonomy["primary"][key] = {
            "label": label,
            "count": pc,
            "pct": round(100.0 * pc / n_losses, 1) if n_losses > 0 else 0.0,
        }
        taxonomy["multilabel"][key] = {
            "label": label,
            "count": mc,
            "pct": round(100.0 * mc / n_losses, 1) if n_losses > 0 else 0.0,
        }
    other_cnt = int(primary_counts.get("other_close_loss", 0))
    if other_cnt > 0:
        taxonomy["primary"]["other_close_loss"] = {
            "label": "Other / Close Late-Game Loss",
            "count": other_cnt,
            "pct": round(100.0 * other_cnt / n_losses, 1) if n_losses > 0 else 0.0,
        }

    # 2. Checkpoint Gap Tables (T50 / T100 / T150 / T200) for Losses vs Wins
    # Respect optional economy column availability so older CSVs never skew averages with 0s
    optional_set = set(OPTIONAL_ECON_COLS)
    gap_tables: Dict[str, Dict[str, Dict[str, Any]]] = {"losses": {}, "wins": {}}
    for split_name, split_games in (("losses", losses), ("wins", wins)):
        for cp in CHECKPOINT_TURNS:
            cp_key = str(cp)
            cp_pairs = [
                (g["snapshots"][cp_key], set(g.get("available_econ_cols") or ()))
                for g in split_games
                if cp_key in g.get("snapshots", {})
            ]
            if not cp_pairs:
                continue
            metric_block: Dict[str, Any] = {"n_games": len(cp_pairs), "metrics": {}}
            for mk, _mlabel in GAP_METRICS:
                nn_vals = [
                    s["nn_mean"][mk]
                    for s, avail in cp_pairs
                    if mk in s["nn_mean"] and (mk not in optional_set or mk in avail)
                ]
                opp_vals = [
                    s["ref_opp"][mk]
                    for s, avail in cp_pairs
                    if mk in s["ref_opp"] and (mk not in optional_set or mk in avail)
                ]
                nn_m = _mean_or_none(nn_vals)
                opp_m = _mean_or_none(opp_vals)
                delta = (nn_m - opp_m) if (nn_m is not None and opp_m is not None) else None
                metric_block["metrics"][mk] = {
                    "nn_mean": round(nn_m, 2) if nn_m is not None else None,
                    "opp_mean": round(opp_m, 2) if opp_m is not None else None,
                    "delta": round(delta, 2) if delta is not None else None,
                }
            gap_tables[split_name][cp_key] = metric_block

    # 2b. War & Siege Funnel (NN_vs_Opp, NN_vs_NN, Opp_vs_Opp)
    war_funnel = {
        "all": _aggregate_war_funnel(games),
        "losses": _aggregate_war_funnel(losses),
        "wins": _aggregate_war_funnel(wins),
    }

    # 3. Map Breakdown
    by_map: Dict[str, Dict[str, Any]] = {}
    map_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for g in games:
        map_groups[g["map"]].append(g)
    for m_label, mgames in sorted(map_groups.items()):
        mw = sum(1 for g in mgames if g["nn_won"])
        ml = len(mgames) - mw
        m_causes = Counter(g["primary_cause"] for g in mgames if not g["nn_won"] and g.get("primary_cause"))
        by_map[m_label] = {
            "games": len(mgames),
            "nn_wins": mw,
            "nn_losses": ml,
            "win_rate": round(mw / len(mgames), 4) if mgames else 0.0,
            "loss_share_pct": round(100.0 * ml / n_losses, 1) if n_losses > 0 else 0.0,
            "nn_mean_share": round(float(np.mean([g["nn_mean_share"] for g in mgames])), 4),
            "top_cause": m_causes.most_common(1)[0][0] if m_causes else None,
            "causes": dict(m_causes),
        }

    # 4. Handicap / Source Breakdown
    by_handicap: Dict[str, Dict[str, Any]] = {}
    h_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for g in games:
        h_groups[g["handicap"]].append(g)
    for h_label, hgames in sorted(h_groups.items()):
        hw = sum(1 for g in hgames if g["nn_won"])
        hl = len(hgames) - hw
        by_handicap[h_label] = {
            "games": len(hgames),
            "nn_wins": hw,
            "nn_losses": hl,
            "win_rate": round(hw / len(hgames), 4) if hgames else 0.0,
            "nn_mean_share": round(float(np.mean([g["nn_mean_share"] for g in hgames])), 4),
        }

    # 5. Civ & Matchup Breakdown
    nn_civ_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"games": 0, "team_wins": 0, "team_losses": 0, "solo_wins": 0, "shares": [], "causes": Counter()}
    )
    opp_killer_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"games": 0, "wins_vs_nn": 0, "shares": []}
    )
    matchup_loss_counts: Counter = Counter()

    for g in games:
        shares = g["score_share_by_pid"]
        for pid, cname in zip(g["nn_pids"], g["nn_civs"]):
            st = nn_civ_stats[cname]
            st["games"] += 1
            if g["nn_won"]:
                st["team_wins"] += 1
                if pid == g["winner_pid"]:
                    st["solo_wins"] += 1
            else:
                st["team_losses"] += 1
                if g.get("primary_cause"):
                    st["causes"][g["primary_cause"]] += 1
            st["shares"].append(shares.get(str(pid), 0.0))

        for pid, cname in zip(g["opp_pids"], g["opp_civs"]):
            ost = opp_killer_stats[cname]
            ost["games"] += 1
            if not g["nn_won"] and pid == g["winner_pid"]:
                ost["wins_vs_nn"] += 1
            ost["shares"].append(shares.get(str(pid), 0.0))

        if not g["nn_won"]:
            matchup_loss_counts[(g["best_nn_civ"], g["winner_civ"], g["map"])] += 1

    nn_civ_table = []
    for cname, st in nn_civ_stats.items():
        gcnt = st["games"]
        nn_civ_table.append({
            "civ": cname,
            "games": gcnt,
            "team_wins": st["team_wins"],
            "team_losses": st["team_losses"],
            "solo_wins": st["solo_wins"],
            "loss_rate": round(st["team_losses"] / gcnt, 4) if gcnt else 0.0,
            "mean_score_share": round(float(np.mean(st["shares"])), 4) if st["shares"] else 0.0,
            "top_loss_cause": st["causes"].most_common(1)[0][0] if st["causes"] else None,
        })
    nn_civ_table.sort(key=lambda r: (-r["team_losses"], -r["loss_rate"], r["mean_score_share"]))

    opp_killer_table = []
    for cname, st in opp_killer_stats.items():
        gcnt = st["games"]
        opp_killer_table.append({
            "civ": cname,
            "games": gcnt,
            "wins_vs_nn": st["wins_vs_nn"],
            "win_rate_vs_nn": round(st["wins_vs_nn"] / gcnt, 4) if gcnt else 0.0,
            "mean_score_share": round(float(np.mean(st["shares"])), 4) if st["shares"] else 0.0,
        })
    opp_killer_table.sort(key=lambda r: (-r["wins_vs_nn"], -r["win_rate_vs_nn"], -r["mean_score_share"]))

    top_losing_matchups = [
        {"best_nn_civ": a, "winning_opp_civ": b, "map": m, "losses": c}
        for (a, b, m), c in matchup_loss_counts.most_common(12)
    ]

    # Summary diagnostics averaged over Losses vs Wins
    diag_compare: Dict[str, Dict[str, Optional[float]]] = {}
    diag_keys = (
        "nn_caps_from_opp",
        "opp_caps_from_nn",
        "nn_caps_from_nn",
        "nn_cities_lost_total",
        "nn_cities_lost_before_t90",
        "nn_cities_captured_total",
        "mean_nn_zero_worker_frac",
        "mean_nn_bankruptcy_frac",
        "t100_prod_ratio",
        "t100_cities_ratio",
        "t100_wonder_trap_civs",
        "mean_nn_unhappy_frac",
        "mean_cv_unhappy_frac",
        "total_nn_warvalue_lost",
        "total_opp_warvalue_lost",
        "combat_trade_ratio",
        "max_simultaneous_major_enemies",
        "mean_nn_war_frac",
        "late_sci_ratio_vs_leader",
        "late_pop_ratio_vs_leader",
        "late_score_ratio_vs_leader",
    )
    for dk in diag_keys:
        l_vals = [float(g["diagnostics"][dk]) for g in losses if dk in g["diagnostics"]]
        w_vals = [float(g["diagnostics"][dk]) for g in wins if dk in g["diagnostics"]]
        diag_compare[dk] = {
            "losses_mean": round(float(np.mean(l_vals)), 3) if l_vals else None,
            "wins_mean": round(float(np.mean(w_vals)), 3) if w_vals else None,
        }

    return {
        "n_games": n_games,
        "n_wins": n_wins,
        "n_losses": n_losses,
        "win_rate": round(n_wins / n_games, 4) if n_games > 0 else 0.0,
        "culture_label": "Culture" if any(g.get("has_culture_col") for g in games) else "Policies",
        "data_coverage": {
            "with_events_csv": sum(1 for g in games if g.get("has_events")),
            "with_wars_csv": sum(1 for g in games if g.get("has_wars")),
            "with_cvtraj": sum(1 for g in games if g.get("has_cvtraj")),
            "with_econ_cols": sum(1 for g in games if g.get("available_econ_cols")),
        },
        "taxonomy": taxonomy,
        "war_funnel": war_funnel,
        "diagnostics_compare": diag_compare,
        "gap_tables": gap_tables,
        "by_map": by_map,
        "by_handicap": by_handicap,
        "nn_civs": nn_civ_table,
        "opp_killer_civs": opp_killer_table,
        "top_losing_matchups": top_losing_matchups,
    }


# ---------------------------------------------------------------------------
# Top 3 Actionable Wave Failures Synthesis
# ---------------------------------------------------------------------------
def build_top_actionable_failures(
    eval_jsons: Dict[str, Any],
    per_game: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Distill the top 3 concrete, data-backed wave failures for the executive block."""
    candidates: List[Tuple[float, Dict[str, Any]]] = []

    # 1. Hard-difficulty / map cliff from un-pooled eval_*.json buckets
    suites = eval_jsons.get("suites") or []
    by_bucket_map = eval_jsons.get("by_bucket_map") or []
    hard_suites = [
        s for s in suites
        if s.get("games", 0) >= 6
        and s.get("opponent_type") == "r3_baseline"
        and "Fair" not in str(s.get("difficulty", ""))
        and s.get("win_rate", 1.0) < 0.45
    ]
    if hard_suites:
        # Highlight worst 100%-handicap (or lowest win_rate) bucket + map disparity
        hard_suites.sort(key=lambda s: (s["win_rate"], -s["games"]))
        worst = hard_suites[0]
        w_cv = worst.get("candidate_variant", "live")
        w_diff = worst.get("difficulty", "")
        map_rows = [
            r for r in by_bucket_map
            if r["candidate_variant"] == w_cv
            and r["handicap"] == w_diff
            and r["opponent_type"] == worst.get("opponent_type")
        ]
        map_detail = ""
        if map_rows:
            map_rows_sorted = sorted(map_rows, key=lambda r: r["win_rate"])
            m_lo, m_hi = map_rows_sorted[0], map_rows_sorted[-1]
            if m_hi["win_rate"] - m_lo["win_rate"] >= 0.15:
                map_detail = (
                    f" ({m_lo['map']} {100.0 * m_lo['win_rate']:.1f}% vs "
                    f"{m_hi['map']} {100.0 * m_hi['win_rate']:.1f}%)"
                )
        # Also note King 100% if worst was Emperor 100%
        k100 = [s for s in hard_suites if "King 100%" in str(s.get("difficulty", ""))]
        extra = ""
        if k100 and "King 100%" not in str(w_diff):
            ks = k100[0]
            extra = f"; `{ks['suite']}` ({ks['difficulty']}) is only {100.0 * ks['win_rate']:.1f}% ({ks['nn_wins']}-{ks['opp_wins']})"
        sev = 100.0 * (1.0 - worst["win_rate"]) + 20.0
        candidates.append((
            sev,
            {
                "category": "difficulty_cliff",
                "title": f"Hard-Handicap Collapse on {w_diff}",
                "metric": (
                    f"`{worst['suite']}` ({w_cv} | {w_diff}) wins only {100.0 * worst['win_rate']:.1f}% "
                    f"({worst['nn_wins']}-{worst['opp_wins']}, Elo {worst['elo_delta']:+.0f}){map_detail}{extra}."
                ),
                "action": "Expose curriculum to 100%-handicap Pangaea/Continents episodes and audit T100 expansion/production gap.",
            },
        ))

    # 2. Structural T100 Infrastructure / Wonder-Trap / Production Collapse
    gap_tables = per_game.get("gap_tables") or {}
    t100_block = (gap_tables.get("losses") or {}).get("100") or (gap_tables.get("wins") or {}).get("100")
    t100_split = "Losses" if (gap_tables.get("losses") or {}).get("100") else "All/Wins"
    if t100_block:
        ms = t100_block.get("metrics") or {}
        prod_m = ms.get("production") or {}
        cit_m = ms.get("cities") or {}
        wnd_m = ms.get("wonders") or {}
        wrk_m = ms.get("workers") or {}
        imp_m = ms.get("improved_plots") or {}

        bits: List[str] = []
        sev_econ = 0.0
        if prod_m.get("nn_mean") is not None and prod_m.get("opp_mean") and prod_m["opp_mean"] > 1.0:
            p_pct = 100.0 * (prod_m["nn_mean"] - prod_m["opp_mean"]) / prod_m["opp_mean"]
            if p_pct <= -15.0:
                bits.append(f"Production {prod_m['nn_mean']:.1f} vs {prod_m['opp_mean']:.1f} ({p_pct:+.0f}%)")
                sev_econ = max(sev_econ, abs(p_pct) + 35.0)
        if cit_m.get("nn_mean") is not None and cit_m.get("opp_mean") and cit_m["opp_mean"] > 1.0:
            c_delta = cit_m["nn_mean"] - cit_m["opp_mean"]
            if c_delta <= -0.7:
                bits.append(f"Cities {cit_m['nn_mean']:.1f} vs {cit_m['opp_mean']:.1f} ({c_delta:+.1f})")
                sev_econ = max(sev_econ, abs(c_delta) * 20.0 + 20.0)
        if imp_m.get("nn_mean") is not None and imp_m.get("opp_mean") and imp_m["opp_mean"] > 1.0:
            i_pct = 100.0 * (imp_m["nn_mean"] - imp_m["opp_mean"]) / imp_m["opp_mean"]
            if i_pct <= -15.0:
                bits.append(f"Improved Plots {imp_m['nn_mean']:.1f} vs {imp_m['opp_mean']:.1f} ({i_pct:+.0f}%)")
        if wrk_m.get("nn_mean") is not None and wrk_m.get("opp_mean") and wrk_m["opp_mean"] > 0.5:
            if wrk_m["nn_mean"] < wrk_m["opp_mean"] * 0.75:
                bits.append(f"Workers {wrk_m['nn_mean']:.1f} vs {wrk_m['opp_mean']:.1f}")
        if wnd_m.get("nn_mean") is not None and wnd_m.get("opp_mean") is not None:
            if wnd_m["nn_mean"] > wnd_m["opp_mean"] + 0.35:
                bits.append(f"Wonders {wnd_m['nn_mean']:.2f} vs {wnd_m['opp_mean']:.2f} (Wonder-Trap)")
                sev_econ += 15.0

        if bits and sev_econ > 0:
            candidates.append((
                sev_econ,
                {
                    "category": "t100_infrastructure",
                    "title": f"T100 Infrastructure & Wonder-Trap Deficit ({t100_split})",
                    "metric": "; ".join(bits) + ".",
                    "action": "Align reward/shaping with productive expansion (Settlers, Workers, improved plots) and curb T30–80 1-city Wonder greed on H0.",
                },
            ))

    # 3. War & Siege Funnel / Friendly-Fire Self-Sabotage
    wf = (per_game.get("war_funnel") or {}).get("all") or {}
    if wf.get("n_games_with_wars", 0) > 0:
        w_bits: List[str] = []
        w_sev = 0.0
        if wf.get("nn_vs_opp_wars", 0) > 0:
            if wf["phony_no_show_pct"] >= 35.0:
                w_bits.append(f"{wf['phony_no_show_pct']:.1f}% phony/no-show wars ({wf['phony_no_show_count']}/{wf['nn_vs_opp_wars']} with max_in==0)")
                w_sev = max(w_sev, wf["phony_no_show_pct"] + 10.0)
            if wf["nn_declared_count"] > 0 and wf["outnumbered_dow_pct_of_nn_dows"] >= 30.0:
                w_bits.append(
                    f"{wf['outnumbered_dow_pct_of_nn_dows']:.1f}% of NN DoWs outnumbered ({wf['outnumbered_dow_count']}/{wf['nn_declared_count']} with NN_mil < 0.9·Opp_mil)"
                )
                w_sev = max(w_sev, wf["outnumbered_dow_pct_of_nn_dows"] + 15.0)
            if wf["deep_invasions"] > 0 and wf["stalled_deep_invasion_pct"] >= 60.0:
                w_bits.append(
                    f"{wf['stalled_deep_invasion_pct']:.1f}% stalled deep invasions ({wf['stalled_deep_invasions']}/{wf['deep_invasions']} with >=4 units in enemy land, 0 caps; {wf['caps_per_deep_invasion']:.2f} caps/deep inv)"
                )
                w_sev = max(w_sev, wf["stalled_deep_invasion_pct"] + 10.0)
        if wf.get("nn_vs_nn_caps", 0) > 0 or wf.get("nn_vs_nn_wars", 0) >= max(2, int(0.4 * wf["n_games_with_wars"])):
            w_bits.append(
                f"NN-on-NN friendly fire: {wf['nn_vs_nn_wars']} wars ({wf['nn_vs_nn_wars_per_game']:.2f}/g), "
                f"{wf['nn_vs_nn_caps']} friendly captures (vs {wf['nn_caps_from_opp']} enemy captures)"
            )
            w_sev = max(w_sev, 65.0 if wf.get("nn_vs_nn_caps", 0) > 0 else 45.0)
        if w_bits:
            candidates.append((
                w_sev,
                {
                    "category": "war_funnel",
                    "title": "War Funnel Inefficiency & Siege / Friendly-Fire Leakage",
                    "metric": "; ".join(w_bits) + ".",
                    "action": "Fix H4 DoW gating (require army edge & target reachability), improve H3/tactical siege conversion, and evaluate 1v5/2v4 alongside 3v3.",
                },
            ))

    # 4. Worker Starvation / Gold Bankruptcy / Primary Loss Taxonomy Fallback
    tax = per_game.get("taxonomy") or {}
    n_losses = int(tax.get("n_losses", 0))
    if n_losses > 0:
        ml = tax.get("multilabel") or {}
        prim = tax.get("primary") or {}
        top_p = sorted(
            [(k, v) for k, v in prim.items() if v.get("count", 0) > 0],
            key=lambda kv: (-kv[1]["count"], kv[0]),
        )
        for flag_key, title_txt, act_txt in (
            (
                "worker_starvation",
                "Post-T40 Worker Starvation",
                "Ensure H0 prioritizes Worker replacement when workers==0 and unimproved tiles remain.",
            ),
            (
                "gold_bankruptcy_spiral",
                "Gold Bankruptcy Spiral (Gold=0 & GPT<0)",
                "Audit unit/building maintenance vs trade routes and gold-economy hooks before scaling military.",
            ),
        ):
            m_entry = ml.get(flag_key) or {}
            if m_entry.get("pct", 0.0) >= 20.0:
                candidates.append((
                    float(m_entry["pct"]) + 10.0,
                    {
                        "category": flag_key,
                        "title": title_txt,
                        "metric": f"Triggered in {m_entry['count']}/{n_losses} losses ({m_entry['pct']:.1f}% co-occurrence).",
                        "action": act_txt,
                    },
                ))
        if top_p and len(candidates) < 3:
            tk, tv = top_p[0]
            candidates.append((
                float(tv["pct"]),
                {
                    "category": f"primary_{tk}",
                    "title": f"Top Primary Loss Cause: {tv['label']}",
                    "metric": f"Accounts for {tv['count']}/{n_losses} losses ({tv['pct']:.1f}% primary).",
                    "action": "Inspect T50–T100 checkpoints and top losing matchups for this failure mode before launching the next wave.",
                },
            ))

    # Deduplicate by category and return top 3
    candidates.sort(key=lambda x: -x[0])
    out: List[Dict[str, Any]] = []
    seen_cats: Set[str] = set()
    for _sev, item in candidates:
        if item["category"] in seen_cats:
            continue
        seen_cats.add(item["category"])
        out.append(item)
        if len(out) >= 3:
            break
    return out


# ---------------------------------------------------------------------------
# Markdown Renderer
# ---------------------------------------------------------------------------
def _cause_label(key: Optional[str]) -> str:
    if not key:
        return "—"
    for k, lbl in TAXONOMY_KEYS:
        if k == key:
            return lbl
    if key == "other_close_loss":
        return "Other / Close Late-Game Loss"
    return key


def render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    eval_dir = report.get("eval_dir", "")
    lines.append(f"# Civ 5 Neural AI — Loss Autopsy Report")
    lines.append(f"")
    lines.append(f"- **Target Directory:** `{eval_dir}`")
    eval_jsons = report.get("eval_jsons") or {}
    per_game = report.get("per_game") or {}
    n_jsons = len(eval_jsons.get("files") or [])
    n_games = int(per_game.get("n_games", 0))
    lines.append(f"- **Artifacts Found:** {n_jsons} `eval_*.json` suite file(s), {n_games} per-game log folder(s)")
    if n_games > 0:
        cov = per_game.get("data_coverage") or {}
        lines.append(
            f"- **Per-Game Data Coverage:** `summary.csv`={n_games}, `events.csv`={cov.get('with_events_csv', 0)}, "
            f"`wars.csv`={cov.get('with_wars_csv', 0)}, `.cvtraj`={cov.get('with_cvtraj', 0)}"
        )
    lines.append("")

    # -----------------------------------------------------------------------
    # Executive Block: Top 3 Actionable Wave Failures
    # -----------------------------------------------------------------------
    top_failures = report.get("top_actionable_failures") or build_top_actionable_failures(eval_jsons, per_game)
    lines.append("## Top 3 Actionable Wave Failures")
    lines.append("")
    if top_failures:
        for idx, item in enumerate(top_failures[:3], 1):
            lines.append(f"{idx}. **{item['title']}** — {item['metric']} _Action:_ {item['action']}")
    else:
        lines.append("- No major wave failures triggered across available eval suites or per-game logs.")
    lines.append("")

    # -----------------------------------------------------------------------
    # Section 1: Eval JSON Suites & Difficulty Cliff (Exact Un-Pooled Buckets)
    # -----------------------------------------------------------------------
    suites = eval_jsons.get("suites") or []
    if suites:
        lines.append("## 1. Eval Suite & Difficulty Cliff (`eval_*.json`)")
        lines.append("")
        lines.append(
            "| Suite | Cand | Difficulty | Opponent | Games | W-L | Win % | Elo Δ | Score Share (NN / Opp / Δ) | Cap/G | GSPRT |"
        )
        lines.append("| --- | --- | --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | --- |")
        for s in suites:
            delta_sh = s["nn_mean_score_share"] - s["opp_mean_score_share"]
            lines.append(
                f"| `{s['suite']}` | `{s.get('candidate_variant', '—')}` | {s['difficulty']} "
                f"| `{s.get('opponent_type', 'r3_baseline')}` | {s['games']} | {s['nn_wins']}-{s['opp_wins']} "
                f"| {100.0 * s['win_rate']:.1f}% | {s['elo_delta']:+.1f} "
                f"| {s['nn_mean_score_share']:.3f} / {s['opp_mean_score_share']:.3f} ({delta_sh:+.3f}) "
                f"| {s['captures_per_game']:.2f} | {s['gsprt_decision'] or '—'} |"
            )
        lines.append("")

        by_bucket_map = eval_jsons.get("by_bucket_map") or []
        if by_bucket_map:
            lines.append("### Eval JSON Map Breakdown (Exact `Candidate × Handicap% × Opponent × Map`)")
            lines.append("")
            lines.append(
                "| Cand | Difficulty | Opponent | Map | Games | NN Wins | Losses | Win % | Share of Bucket Losses | Score Share Δ | Cap/G |"
            )
            lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for ms in by_bucket_map:
                dsh = ms["nn_mean_score_share"] - ms["opp_mean_score_share"]
                lines.append(
                    f"| `{ms['candidate_variant']}` | {ms['handicap']} | `{ms['opponent_type']}` | {ms['map']} "
                    f"| {ms['games']} | {ms['nn_wins']} | {ms['opp_wins']} "
                    f"| {100.0 * ms['win_rate']:.1f}% | {100.0 * ms['share_of_losses']:.1f}% "
                    f"| {dsh:+.3f} | {ms['captures_per_game']:.2f} |"
                )
            lines.append("")

    # -----------------------------------------------------------------------
    # Section 2: Per-Game Loss Taxonomy
    # -----------------------------------------------------------------------
    if n_games == 0:
        lines.append("## 2. Per-Game Forensic Autopsy")
        lines.append("")
        lines.append(
            "> No per-game `summary.csv` / `wars.csv` / `events.csv` / `.cvtraj` folders were found under "
            f"`{eval_dir}`. Run eval with preserved game directories (or point `loss_autopsy.py` at a "
            "directory containing per-game folders such as `traj_b9/`) to populate the 5-way Loss Taxonomy, "
            "T50/T100/T150/T200 Gap Tables, and Civ Matchup breakdown."
        )
        lines.append("")
        return "\n".join(lines)

    n_wins = int(per_game["n_wins"])
    n_losses = int(per_game["n_losses"])
    lines.append(
        f"## 2. Per-Game Loss Taxonomy ({n_losses} Losses / {n_wins} Wins across {n_games} Games — "
        f"Win Rate {100.0 * per_game['win_rate']:.1f}%)"
    )
    lines.append("")
    tax = per_game.get("taxonomy") or {}
    if n_losses > 0:
        lines.append(
            "| Failure Mode | Primary Cause (n) | Primary % | Any-Trigger Co-occurrence (n) | Co-occurrence % |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for key, label in TAXONOMY_KEYS:
            p_row = (tax.get("primary") or {}).get(key, {"count": 0, "pct": 0.0})
            m_row = (tax.get("multilabel") or {}).get(key, {"count": 0, "pct": 0.0})
            lines.append(
                f"| {label} | {p_row['count']} | {p_row['pct']:.1f}% | {m_row['count']} | {m_row['pct']:.1f}% |"
            )
        other = (tax.get("primary") or {}).get("other_close_loss")
        if other and other.get("count", 0) > 0:
            lines.append(
                f"| {other['label']} | {other['count']} | {other['pct']:.1f}% | — | — |"
            )
        lines.append("")
    else:
        lines.append("Zero losses recorded in per-game logs — nothing failed!")
        lines.append("")

    # Compact Diagnostics: Losses vs Wins
    dc = per_game.get("diagnostics_compare") or {}
    if dc:
        lines.append("### Forensic Signal Comparison (Losses vs Wins)")
        lines.append("")
        lines.append("| Signal | Mean in Losses | Mean in Wins |")
        lines.append("| --- | ---: | ---: |")
        signal_rows = [
            ("NN Captures from Opp (`nn_caps_from_opp`)", "nn_caps_from_opp", 2, False),
            ("Opp Captures from NN (`opp_caps_from_nn`)", "opp_caps_from_nn", 2, False),
            ("NN Captures from NN (Friendly Fire)", "nn_caps_from_nn", 2, False),
            ("Opp Captures from NN (<T90)", "nn_cities_lost_before_t90", 2, False),
            ("Zero-Worker Turns % (post-T40)", "mean_nn_zero_worker_frac", 1, True),
            ("Gold Bankruptcy Turns % (gold=0 & GPT<0)", "mean_nn_bankruptcy_frac", 1, True),
            ("T100 Production Ratio (NN / Ref Opp)", "t100_prod_ratio", 1, True),
            ("T100 Cities Ratio (NN / Ref Opp)", "t100_cities_ratio", 1, True),
            ("T100 Wonder-Trap NN Civs (<=2 cities & >=1 wonder)", "t100_wonder_trap_civs", 2, False),
            ("Unhappy Turns % (`summary.csv`)", "mean_nn_unhappy_frac", 1, True),
            ("Unhappy Turns % (`.cvtraj s[9]<0`)", "mean_cv_unhappy_frac", 1, True),
            ("NN War-Value Lost", "total_nn_warvalue_lost", 1, False),
            ("Enemy War-Value Lost", "total_opp_warvalue_lost", 1, False),
            ("Combat Trade Ratio (Opp/NN)", "combat_trade_ratio", 2, False),
            ("Max Simultaneous Major Enemies", "max_simultaneous_major_enemies", 2, False),
            ("Mean Fraction of Turns at War", "mean_nn_war_frac", 1, True),
            ("T120–200 Science Ratio vs #1 Leader", "late_sci_ratio_vs_leader", 1, True),
            ("T120–200 Pop Ratio vs #1 Leader", "late_pop_ratio_vs_leader", 1, True),
            ("T120–200 Score Ratio vs #1 Leader", "late_score_ratio_vs_leader", 1, True),
        ]
        for lbl, dk, dec, is_pct in signal_rows:
            row = dc.get(dk) or {}
            lv = row.get("losses_mean")
            wv = row.get("wins_mean")
            if is_pct:
                ls = f"{100.0 * lv:.{dec}f}%" if lv is not None else "—"
                ws = f"{100.0 * wv:.{dec}f}%" if wv is not None else "—"
            else:
                ls = _fmt_num(lv, dec)
                ws = _fmt_num(wv, dec)
            lines.append(f"| {lbl} | {ls} | {ws} |")
        lines.append("")

    # -----------------------------------------------------------------------
    # Section 2b: War & Siege Funnel (`wars.csv`)
    # -----------------------------------------------------------------------
    wf_root = per_game.get("war_funnel") or {}
    wf_all = wf_root.get("all") or {}
    if wf_all.get("n_games_with_wars", 0) > 0:
        lines.append("## 3. War & Siege Funnel (`wars.csv`)")
        lines.append("")
        lines.append(
            "| Split | Games | NN vs Opp Wars (/g) | % NN-Declared | % Outnumbered DoW (<0.9x Opp Mil) | "
            "% Phony / No-Show (max_in==0) | Deep Inv (>=4 in) | % Stalled Deep Inv (0 caps) | Caps / Deep Inv | "
            "End NN Warscore | NN vs NN Wars (/g) | NN-on-NN Caps | Opp vs Opp Wars (Caps) |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for split_key, split_lbl in (("all", "All Games"), ("losses", "Losses"), ("wins", "Wins")):
            wb = wf_root.get(split_key) or {}
            if wb.get("n_games_with_wars", 0) == 0:
                continue
            outnum_str = (
                f"{wb['outnumbered_dow_pct_of_nn_dows']:.1f}% ({wb['outnumbered_dow_count']}/{wb['nn_declared_count']})"
                if wb["nn_declared_count"] > 0
                else "—"
            )
            stalled_str = (
                f"{wb['stalled_deep_invasion_pct']:.1f}% ({wb['stalled_deep_invasions']}/{wb['deep_invasions']})"
                if wb["deep_invasions"] > 0
                else "—"
            )
            caps_per_deep = f"{wb['caps_per_deep_invasion']:.2f}" if wb["deep_invasions"] > 0 else "—"
            ws_str = _fmt_num(wb.get("mean_end_nn_warscore"), 1, signed=True)
            lines.append(
                f"| {split_lbl} | {wb['n_games_with_wars']} "
                f"| {wb['nn_vs_opp_wars']} ({wb['nn_vs_opp_wars_per_game']:.2f}) "
                f"| {wb['nn_declared_pct']:.1f}% ({wb['nn_declared_count']}) "
                f"| {outnum_str} "
                f"| {wb['phony_no_show_pct']:.1f}% ({wb['phony_no_show_count']}) "
                f"| {wb['deep_invasions']} | {stalled_str} | {caps_per_deep} | {ws_str} "
                f"| {wb['nn_vs_nn_wars']} ({wb['nn_vs_nn_wars_per_game']:.2f}) "
                f"| {wb['nn_vs_nn_caps']} "
                f"| {wb['opp_vs_opp_wars']} ({wb['opp_vs_opp_caps']}) |"
            )
        lines.append("")

    # -----------------------------------------------------------------------
    # Section 4: Turn-50 / Turn-100 / Turn-150 / Turn-200 Gap Tables
    # -----------------------------------------------------------------------
    lines.append("## 4. Turn-50 / Turn-100 / Turn-150 / Turn-200 Gap Tables (Mean NN vs Winning/Top Opponent)")
    lines.append("")
    culture_lbl = per_game.get("culture_label", "Policies")
    gap_tables = per_game.get("gap_tables") or {}

    def _render_gap_subtable(
        split_data: Dict[str, Any],
        metrics_spec: Sequence[Tuple[str, str]],
        subtitle: str,
    ) -> None:
        lines.append(f"#### {subtitle}")
        lines.append("")
        hdr_cols = ["Turn", "N"] + [
            f"{culture_lbl if mk == 'culture' else mlbl} (NN/Opp/Δ)"
            for mk, mlbl in metrics_spec
        ]
        lines.append("| " + " | ".join(hdr_cols) + " |")
        lines.append("| --- | ---: |" + " ---: |" * len(metrics_spec))
        for cp in CHECKPOINT_TURNS:
            cp_block = split_data.get(str(cp))
            if not cp_block:
                continue
            ms = cp_block.get("metrics") or {}
            cells = [f"T{cp}", str(cp_block.get("n_games", 0))]
            for mk, _ in metrics_spec:
                m = ms.get(mk) or {}
                nn_m, opp_m, d = m.get("nn_mean"), m.get("opp_mean"), m.get("delta")
                if nn_m is None and opp_m is None:
                    cells.append("—")
                else:
                    dec = 1 if mk in ("cities", "workers", "wonders", "gold_per_turn", "happiness", "techs", "military_units") else 0
                    cells.append(f"{_fmt_num(nn_m, dec)} / {_fmt_num(opp_m, dec)} ({_fmt_num(d, dec, signed=True)})")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    for split_key, split_title in (
        ("losses", "In Losses (Mean NN vs Winning Opponent)"),
        ("wins", "In Wins (Mean NN vs Top Opponent)"),
    ):
        split_data = gap_tables.get(split_key) or {}
        if not split_data:
            continue
        lines.append(f"### {split_title}")
        lines.append("")
        _render_gap_subtable(split_data, CORE_GAP_METRICS, "Core Empire & Infrastructure (Cities, Pop, Prod, Sci, Techs, Workers, Improved Plots, Wonders, Military, Score)")
        _render_gap_subtable(split_data, ECON_GAP_METRICS, "Economy, Fiscal & Happiness (Gold, GPT, Gross Gold, Bldg Maint, Unit Cost, Culture/Policies, Happiness)")

    # -----------------------------------------------------------------------
    # Section 5: Map & Civ Breakdown
    # -----------------------------------------------------------------------
    lines.append("## 5. Map & Civ Breakdown")
    lines.append("")
    by_map = per_game.get("by_map") or {}
    if by_map:
        lines.append("### By Map (Per-Game Logs)")
        lines.append("")
        lines.append("| Map | Games | NN Wins | NN Losses | Win % | Share of Losses | NN Score Share | Top Loss Cause |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for ml, ms in sorted(by_map.items(), key=lambda kv: (-kv[1]["nn_losses"], kv[0])):
            lines.append(
                f"| {ml} | {ms['games']} | {ms['nn_wins']} | {ms['nn_losses']} "
                f"| {100.0 * ms['win_rate']:.1f}% | {ms['loss_share_pct']:.1f}% "
                f"| {ms['nn_mean_share']:.3f} | {_cause_label(ms.get('top_cause'))} |"
            )
        lines.append("")

    nn_civs = per_game.get("nn_civs") or []
    if nn_civs:
        lines.append("### Worst-Performing NN Civs (Top 10 by Losses)")
        lines.append("")
        lines.append("| NN Civ | Games | Team Wins | Team Losses | Loss % | Solo Wins | Mean Share | Top Loss Cause |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for r in nn_civs[:10]:
            lines.append(
                f"| {r['civ']} | {r['games']} | {r['team_wins']} | {r['team_losses']} "
                f"| {100.0 * r['loss_rate']:.1f}% | {r['solo_wins']} "
                f"| {r['mean_score_share']:.3f} | {_cause_label(r.get('top_loss_cause'))} |"
            )
        lines.append("")

    opp_killers = [r for r in (per_game.get("opp_killer_civs") or []) if r["wins_vs_nn"] > 0]
    if opp_killers:
        lines.append("### Top Winning Opponent Civs Against NN")
        lines.append("")
        lines.append("| Opponent Civ | Games | Wins vs NN | Win % vs NN | Mean Share |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for r in opp_killers[:10]:
            lines.append(
                f"| {r['civ']} | {r['games']} | {r['wins_vs_nn']} "
                f"| {100.0 * r['win_rate_vs_nn']:.1f}% | {r['mean_score_share']:.3f} |"
            )
        lines.append("")

    matchups = per_game.get("top_losing_matchups") or []
    if matchups:
        lines.append("### Losing Matchups (Best NN Contender vs Winning Opponent)")
        lines.append("")
        lines.append("| Best NN Civ | Winning Opponent | Map | Losses |")
        lines.append("| --- | --- | --- | ---: |")
        for r in matchups[:10]:
            lines.append(
                f"| {r['best_nn_civ']} | {r['winning_opp_civ']} | {r['map']} | {r['losses']} |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------
def run_loss_autopsy(
    eval_dir: Path,
    handicap_filter: Optional[str] = None,
    subdir_filter: Optional[str] = None,
    scan_cvtraj: bool = True,
) -> Dict[str, Any]:
    """Run full Loss Autopsy on `eval_dir` and return structured JSON-ready dict."""
    eval_path = Path(eval_dir).resolve()
    eval_jsons = parse_eval_jsons(eval_path)

    game_dirs = discover_game_dirs(eval_path)
    if subdir_filter:
        sub_low = subdir_filter.lower()
        game_dirs = [g for g in game_dirs if sub_low in str(g).lower()]

    parsed_games: List[Dict[str, Any]] = []
    for gd in game_dirs:
        res = analyze_game_dir(gd, scan_cvtraj=scan_cvtraj)
        if res is None:
            continue
        if handicap_filter:
            want = normalize_handicap_label(handicap_filter).lower()
            if want not in res["handicap"].lower():
                continue
        parsed_games.append(res)

    per_game_agg = aggregate_games(parsed_games)
    top_actionable_failures = build_top_actionable_failures(eval_jsons, per_game_agg)
    return {
        "eval_dir": str(eval_path),
        "handicap_filter": handicap_filter,
        "subdir_filter": subdir_filter,
        "top_actionable_failures": top_actionable_failures,
        "eval_jsons": eval_jsons,
        "per_game": per_game_agg,
        "games": parsed_games,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a Loss Autopsy Report (Markdown + JSON) for Civ 5 Neural AI evaluations."
    )
    parser.add_argument(
        "eval_dir",
        type=Path,
        help="Evaluation directory containing eval_*.json and/or per-game summary.csv folders.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Write `loss_autopsy.md` and `loss_autopsy.json` into this directory.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Write Markdown report to this exact file path.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Write JSON report to this exact file path.",
    )
    parser.add_argument(
        "--handicap",
        type=str,
        default=None,
        help="Filter per-game logs to a difficulty label (e.g. King, Emperor, Fair).",
    )
    parser.add_argument(
        "--subdir",
        type=str,
        default=None,
        help="Filter per-game folders whose path contains this substring (e.g. traj_b9).",
    )
    parser.add_argument(
        "--no-cvtraj",
        action="store_true",
        help="Skip scanning `.cvtraj` binary files for `s[9]` happiness.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print Markdown summary to stdout when writing files.",
    )
    args = parser.parse_args(argv)

    if not args.eval_dir.exists():
        print(f"ERROR: eval_dir not found: {args.eval_dir}", file=sys.stderr)
        return 2

    report = run_loss_autopsy(
        args.eval_dir,
        handicap_filter=args.handicap,
        subdir_filter=args.subdir,
        scan_cvtraj=not args.no_cvtraj,
    )
    md = render_markdown(report)

    out_md = args.out_md
    out_json = args.out_json
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if out_md is None:
            out_md = args.out_dir / "loss_autopsy.md"
        if out_json is None:
            out_json = args.out_dir / "loss_autopsy.json"

    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not args.quiet or (out_md is None and out_json is None):
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
