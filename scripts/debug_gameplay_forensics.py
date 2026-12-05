#!/usr/bin/env python3
"""Post-Game Gameplay Forensics & Strategic Failure Classifier for Civ 5 Neural AI.

Pure Python stdlib + numpy. Runs in <2s over any eval JSONL (`wave2_fiveway_t600_records.jsonl` /
`wave3_fiveway_t600_records.jsonl`), any directory of Civ 5 game CSVs (`*_summary.csv` +
`*_events.csv` + optional `*_wars.csv` / `*_cities.csv`), or both combined (enriching JSONL
cohort summaries with deep turn-by-turn CSV forensics).

5 Automated Strategic Forensics Suites:
  A. Growth & Economy Stall Autopsy (`summary.csv`):
       - Curves at T50 / T100 / T150 / T200 / T300 / EndTurn
       - PopStallTurns%: % of T>=80 turns where 10-turn pop delta <= 0 while happiness >= +5
       - WastedHappinessMean: mean excess happiness above +10 on T>=80
       - ImprovedPerPop (`improved_plots / max(1, pop)`) & WorkersPerCity
       - ProdGapToWinner at T150 / T200 / EndTurn
  B. Closing & Wonder-Trap Autopsy:
       - LateWondersBuilt (T>110) & WonderHoardRate% (wonders >= 12 while losing Space Race)
       - TechLeadChokeRate%: #1 or tied #1 in techs at T150/T170 (or #1 score) yet lost engine victory
       - WinnerVictoryBreakdown (Space, Diplo, Dom, Culture, Time) + median victory turn (NN vs AI)
  C. War, Expansion & Survival Autopsy (`events.csv` + `summary.csv` + optional `wars.csv`):
       - EarlySuicideWarRate%: NN-initiated DoW (T<=90) with NN military < 0.5x target military
       - IdleArmyRate%: turns with military_units >= 40 and 0 cities captured all game
       - DeadlockedWarRate%: wars lasting >=40 turns with 0 city captures by either side (H4_PEACE)
       - CapFallCause breakdown: early rush (<T120), mid collapse (T120..220), late collapse (>T220), survived
  D. Automated Top-5 Failure-Mode Ranking across lost games with concrete turn examples.
  E. Eval JSONL Per-Cohort x Per-Arm Forensic Comparison & `--compare <armA> <armB>` delta table.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Canonical Mappings
# ---------------------------------------------------------------------------
CHECKPOINT_TURNS: Tuple[int, ...] = (50, 100, 150, 200, 300)
CURVE_FIELDS: Tuple[str, ...] = (
    "cities",
    "pop",
    "science",
    "production",
    "techs",
    "workers",
    "improved_plots",
    "happiness",
    "wonders",
    "military_units",
)

VICTORY_ID_TO_CANON: Dict[int, str] = {
    0: "Time",
    1: "Space",
    2: "Dom",
    3: "Culture",
    4: "Diplo",
}

VICTORY_CANON_ORDER: Tuple[str, ...] = ("Space", "Diplo", "Dom", "Culture", "Time", "Cutoff")

CAP_FALL_BUCKETS: Tuple[str, ...] = ("early_rush", "mid_collapse", "late_collapse", "survived")
CAP_FALL_LABELS: Dict[str, str] = {
    "early_rush": "Early Rush (<T120)",
    "mid_collapse": "Mid Collapse (T120..220)",
    "late_collapse": "Late Collapse (>T220)",
    "survived": "Survived",
}

_RE_STDOUT_GAME_OVER = re.compile(
    r"game over on turn\s+(\d+):\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)",
    re.IGNORECASE,
)
_RE_VICTORY_ID = re.compile(r"victory_id\s*=\s*(-?\d+)", re.IGNORECASE)
_RE_SEAT_SWAP = re.compile(r"seat(\d+)", re.IGNORECASE)

# Fallback Civ ShortDescription -> original capital city key (mirrors eval_wave3_fiveway.py)
_FALLBACK_CIV_CAPITAL: Dict[str, str] = {
    "TXT_KEY_CIV_AMERICA_SHORT_DESC": "TXT_KEY_CITY_NAME_WASHINGTON",
    "TXT_KEY_CIV_ARABIA_SHORT_DESC": "TXT_KEY_CITY_NAME_MECCA",
    "TXT_KEY_CIV_ASSYRIA_SHORT_DESC": "TXT_KEY_CITY_NAME_ASSUR",
    "TXT_KEY_CIV_AUSTRIA_SHORT_DESC": "TXT_KEY_CITY_NAME_VIENNA",
    "TXT_KEY_CIV_AZTEC_SHORT_DESC": "TXT_KEY_CITY_NAME_TENOCHTITLAN",
    "TXT_KEY_CIV_BABYLON_SHORT_DESC": "TXT_KEY_CITY_NAME_BABYLON",
    "TXT_KEY_CIV_BRAZIL_SHORT_DESC": "TXT_KEY_CITY_NAME_RIO_DE_JANEIRO",
    "TXT_KEY_CIV_BYZANTIUM_SHORT_DESC": "TXT_KEY_CITY_NAME_CONSTANTINOPLE",
    "TXT_KEY_CIV_CARTHAGE_SHORT_DESC": "TXT_KEY_CITY_NAME_CARTHAGE",
    "TXT_KEY_CIV_CELTS_SHORT_DESC": "TXT_KEY_CITY_NAME_EDINBURGH",
    "TXT_KEY_CIV_CHINA_SHORT_DESC": "TXT_KEY_CITY_NAME_BEIJING",
    "TXT_KEY_CIV_DENMARK_SHORT_DESC": "TXT_KEY_CITY_NAME_COPENHAGEN",
    "TXT_KEY_CIV_EGYPT_SHORT_DESC": "TXT_KEY_CITY_NAME_THEBES",
    "TXT_KEY_CIV_ENGLAND_SHORT_DESC": "TXT_KEY_CITY_NAME_LONDON",
    "TXT_KEY_CIV_ETHIOPIA_SHORT_DESC": "TXT_KEY_CITY_NAME_ADDIS_ABABA",
    "TXT_KEY_CIV_FRANCE_SHORT_DESC": "TXT_KEY_CITY_NAME_PARIS",
    "TXT_KEY_CIV_GERMANY_SHORT_DESC": "TXT_KEY_CITY_NAME_BERLIN",
    "TXT_KEY_CIV_GREECE_SHORT_DESC": "TXT_KEY_CITY_NAME_ATHENS",
    "TXT_KEY_CIV_HUNS_SHORT_DESC": "TXT_KEY_CITY_NAME_ATTILAS_COURT",
    "TXT_KEY_CIV_INCA_SHORT_DESC": "TXT_KEY_CITY_NAME_CUSCO",
    "TXT_KEY_CIV_INDIA_SHORT_DESC": "TXT_KEY_CITY_NAME_DELHI",
    "TXT_KEY_CIV_INDONESIA_SHORT_DESC": "TXT_KEY_CITY_NAME_JAKARTA",
    "TXT_KEY_CIV_IROQUOIS_SHORT_DESC": "TXT_KEY_CITY_NAME_ONONDAGA",
    "TXT_KEY_CIV_JAPAN_SHORT_DESC": "TXT_KEY_CITY_NAME_KYOTO",
    "TXT_KEY_CIV_KOREA_SHORT_DESC": "TXT_KEY_CITY_NAME_SEOUL",
    "TXT_KEY_CIV_MAYA_SHORT_DESC": "TXT_KEY_CITY_NAME_PALENQUE",
    "TXT_KEY_CIV_MONGOL_SHORT_DESC": "TXT_KEY_CITY_NAME_KARAKORUM",
    "TXT_KEY_CIV_MOROCCO_SHORT_DESC": "TXT_KEY_CITY_NAME_MARRAKECH",
    "TXT_KEY_CIV_NETHERLANDS_SHORT_DESC": "TXT_KEY_CITY_NAME_AMSTERDAM",
    "TXT_KEY_CIV_OTTOMAN_SHORT_DESC": "TXT_KEY_CITY_NAME_ISTANBUL",
    "TXT_KEY_CIV_PERSIA_SHORT_DESC": "TXT_KEY_CITY_NAME_PERSEPOLIS",
    "TXT_KEY_CIV_POLAND_SHORT_DESC": "TXT_KEY_CITY_NAME_WARSAW",
    "TXT_KEY_CIV_POLYNESIA_SHORT_DESC": "TXT_KEY_CITY_NAME_HONOLULU",
    "TXT_KEY_CIV_PORTUGAL_SHORT_DESC": "TXT_KEY_CITY_NAME_LISBON",
    "TXT_KEY_CIV_ROME_SHORT_DESC": "TXT_KEY_CITY_NAME_ROME",
    "TXT_KEY_CIV_RUSSIA_SHORT_DESC": "TXT_KEY_CITY_NAME_MOSCOW",
    "TXT_KEY_CIV_SHOSHONE_SHORT_DESC": "TXT_KEY_CITY_NAME_MOSON_KAHNI",
    "TXT_KEY_CIV_SIAM_SHORT_DESC": "TXT_KEY_CITY_NAME_SUKHOTHAI",
    "TXT_KEY_CIV_SONGHAI_SHORT_DESC": "TXT_KEY_CITY_NAME_GAO",
    "TXT_KEY_CIV_SPAIN_SHORT_DESC": "TXT_KEY_CITY_NAME_MADRID",
    "TXT_KEY_CIV_SWEDEN_SHORT_DESC": "TXT_KEY_CITY_NAME_STOCKHOLM",
    "TXT_KEY_CIV_VENICE_SHORT_DESC": "TXT_KEY_CITY_NAME_VENICE",
    "TXT_KEY_CIV_ZULU_SHORT_DESC": "TXT_KEY_CITY_NAME_ULUNDI",
}


# ---------------------------------------------------------------------------
# Fast Safe Helpers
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


def _mean_or_none(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def _median_or_none(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(np.median(np.asarray(vals, dtype=np.float64)))


def _fmt_num(val: Optional[float], decimals: int = 1, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    if signed:
        return f"{val:+.{decimals}f}"
    return f"{val:.{decimals}f}"


def _fmt_pct(num: float, denom: float, decimals: int = 1) -> str:
    if denom <= 0:
        return "-"
    return f"{100.0 * num / denom:.{decimals}f}%"


def _fmt_rate(val: Optional[float], decimals: int = 1, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    if signed:
        return f"{val:+.{decimals}f}%"
    return f"{val:.{decimals}f}%"


def normalize_victory_type(raw: Any, victory_id: Optional[int] = None) -> str:
    if victory_id is not None and victory_id in VICTORY_ID_TO_CANON:
        return VICTORY_ID_TO_CANON[victory_id]
    s = str(raw or "").strip().lower()
    if not s or s in ("none", "externalcutoff", "external_cutoff", "cutoff", "missing", "-1"):
        return "Cutoff"
    if "space" in s or "science" in s:
        return "Space"
    if "diplo" in s:
        return "Diplo"
    if "dom" in s:
        return "Dom"
    if "cultur" in s:
        return "Culture"
    if "time" in s or "score" in s:
        return "Time"
    return str(raw).strip()


def decode_nn_seat_from_mask(mask_val: Any, seat_swap: str = "", default_seat: int = 0) -> int:
    if mask_val is not None and str(mask_val).strip():
        try:
            m = int(str(mask_val).strip(), 0)
            if m > 0:
                for bit in range(32):
                    if (m >> bit) & 1:
                        return bit
        except ValueError:
            pass
    if seat_swap:
        m = _RE_SEAT_SWAP.search(str(seat_swap))
        if m:
            return int(m.group(1))
    return int(default_seat)


def classify_cap_fall_cause(cap_fall_turn: Optional[int], nn_capital_fell: Optional[bool]) -> str:
    if cap_fall_turn is None:
        if nn_capital_fell:
            return "late_collapse"
        return "survived"
    if cap_fall_turn < 120:
        return "early_rush"
    if cap_fall_turn <= 220:
        return "mid_collapse"
    return "late_collapse"


# ---------------------------------------------------------------------------
# Unified Per-Game Forensic Record
# ---------------------------------------------------------------------------
@dataclass
class GameForensics:
    game_id: str
    source: str  # "csv", "jsonl", "jsonl+csv"
    has_csv: bool = False
    cohort: str = "CSV_Games"
    tier: str = "custom"
    arm_name: str = "default"
    arm_role: str = ""
    map_label: str = "Unknown"
    seed: int = 0
    pair_key: str = ""
    seat_swap: str = ""
    nn_seat: int = 0
    nn_civ: str = ""
    start_era: str = "ERA_ANCIENT"

    # Outcome
    outcome_status: str = "external_cutoff"  # engine_victory, time_victory, external_cutoff, missing
    victory_type: str = "Cutoff"  # Space, Diplo, Dom, Culture, Time, Cutoff
    winner_pid: int = -1
    end_turn: int = 0
    engine_victory_turn: Optional[int] = None
    nn_victory_turn: Optional[int] = None
    nn_won_true_vic: bool = False
    nn_won_time_vic: bool = False
    nn_won_score_vic: bool = False
    nn_won_score: bool = False
    nn_won_vts: Optional[bool] = None
    is_loss: bool = False

    # Survival & Capital
    nn_alive_at_end: Optional[bool] = None
    nn_eliminated: Optional[bool] = None
    nn_elim_turn: Optional[int] = None
    nn_survived_t150: Optional[bool] = None
    nn_survived_t250: Optional[bool] = None
    nn_capital_fell: bool = False
    nn_capital_fall_turn: Optional[int] = None
    cap_fall_cause: str = "survived"

    # Core T100 / EndTurn Econ & Combat (present in BOTH JSONL and CSV)
    c100_nn: Optional[float] = None
    c100_opp: Optional[float] = None
    w100_nn: Optional[float] = None
    w100_opp: Optional[float] = None
    p100_nn: Optional[float] = None
    p100_opp: Optional[float] = None
    won_nn: Optional[float] = None  # Final World Wonders (NN)
    won_opp: Optional[float] = None  # Final World Wonders (Opp mean)
    nn_caps: int = 0
    nn_lost: int = 0

    # A. Growth & Economy Stall Autopsy (CSV)
    curves: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    pop_stall_turns: int = 0
    pop_stall_eval_turns: int = 0
    pop_stall_turns_pct: Optional[float] = None
    pop_stall_longest_streak: int = 0
    pop_stall_example: str = ""
    wasted_happiness_mean: Optional[float] = None
    mean_happiness_t80_plus: Optional[float] = None
    improved_per_pop: Optional[float] = None
    workers_per_city: Optional[float] = None
    workers_per_city_t100: Optional[float] = None
    prod_gap_t150: Optional[float] = None
    prod_gap_t200: Optional[float] = None
    prod_gap_end: Optional[float] = None
    nn_prod_end: Optional[float] = None
    winner_prod_end: Optional[float] = None
    nn_pop_end: Optional[float] = None
    nn_cities_end: Optional[float] = None

    # B. Closing & Wonder-Trap Autopsy
    late_wonders_built: Optional[int] = None
    wonder_hoard_space_loss: bool = False
    wonder_hoard_any_loss: bool = False
    had_tech_or_score_lead_mid: Optional[bool] = None  # CSV exact: T150/T170 tech or score #1
    tech_lead_choke: bool = False  # CSV exact OR JSONL score/vts proxy (tracked via tech_lead_choke_is_csv)
    tech_lead_choke_is_csv: bool = False
    tech_lead_detail: str = ""

    # C. War, Expansion & Survival Autopsy (CSV)
    early_nn_dows: int = 0
    early_suicide_wars: int = 0
    early_suicide_examples: List[str] = field(default_factory=list)
    idle_army_turns: int = 0
    alive_turns: int = 0
    idle_army_rate_pct: Optional[float] = None
    peak_military_units: Optional[int] = None
    nn_total_wars: int = 0
    deadlocked_wars: int = 0
    deadlocked_war_durations: List[int] = field(default_factory=list)
    deadlocked_war_examples: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Input Discovery: CSV Bundles & Eval JSONLs
# ---------------------------------------------------------------------------
@dataclass
class CSVGameBundle:
    game_id: str
    summary_path: Path
    events_path: Optional[Path] = None
    wars_path: Optional[Path] = None
    cities_path: Optional[Path] = None
    stdout_path: Optional[Path] = None
    job_json_path: Optional[Path] = None


def _bundle_from_summary_path(summary_path: Path) -> CSVGameBundle:
    parent = summary_path.parent
    name = summary_path.name
    if name == "summary.csv":
        game_id = parent.name
        ev = parent / "events.csv"
        wa = parent / "wars.csv"
        ci = parent / "cities.csv"
        so = parent / "stdout.txt"
        jj = parent / "job.json"
    elif name.endswith("_summary.csv"):
        prefix = name[: -len("_summary.csv")]
        game_id = prefix or parent.name
        ev = parent / f"{prefix}_events.csv"
        wa = parent / f"{prefix}_wars.csv"
        ci = parent / f"{prefix}_cities.csv"
        so = parent / f"{prefix}_stdout.txt"
        jj = parent / f"{prefix}_job.json"
        if not jj.is_file():
            jj = parent / "job.json"
    else:
        game_id = summary_path.stem
        ev = parent / "events.csv"
        wa = parent / "wars.csv"
        ci = parent / "cities.csv"
        so = parent / "stdout.txt"
        jj = parent / "job.json"

    return CSVGameBundle(
        game_id=game_id,
        summary_path=summary_path,
        events_path=ev if ev.is_file() else None,
        wars_path=wa if wa.is_file() else None,
        cities_path=ci if ci.is_file() else None,
        stdout_path=so if so.is_file() else None,
        job_json_path=jj if jj.is_file() else None,
    )


def discover_inputs(paths: Sequence[str | Path]) -> Tuple[List[Path], List[CSVGameBundle]]:
    """Discover all `.jsonl` files and CSV game bundles across repeatable `--input` paths."""
    jsonl_paths: List[Path] = []
    csv_bundles: List[CSVGameBundle] = []
    seen_jsonl: Set[Path] = set()
    seen_summary: Set[Path] = set()

    for raw in paths:
        p = Path(raw).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        if p.is_file():
            rp = p.resolve()
            if p.suffix.lower() == ".jsonl":
                if rp not in seen_jsonl:
                    seen_jsonl.add(rp)
                    jsonl_paths.append(p)
            elif p.name == "summary.csv" or p.name.endswith("_summary.csv"):
                if rp not in seen_summary:
                    seen_summary.add(rp)
                    csv_bundles.append(_bundle_from_summary_path(p))
            else:
                raise ValueError(f"Unsupported input file (expected .jsonl or *summary.csv): {p}")
        elif p.is_dir():
            # Discover summary.csv and *_summary.csv recursively
            found_csvs: List[Path] = []
            for cand in sorted(p.rglob("*summary.csv")):
                if cand.is_file() and (cand.name == "summary.csv" or cand.name.endswith("_summary.csv")):
                    rp = cand.resolve()
                    if rp not in seen_summary:
                        seen_summary.add(rp)
                        found_csvs.append(cand)
                        csv_bundles.append(_bundle_from_summary_path(cand))
            # If directory contains no CSVs, check for top-level .jsonl files
            if not found_csvs:
                for jp in sorted(p.glob("*.jsonl")):
                    if jp.is_file():
                        rp = jp.resolve()
                        if rp not in seen_jsonl:
                            seen_jsonl.add(rp)
                            jsonl_paths.append(jp)

    return jsonl_paths, csv_bundles


# ---------------------------------------------------------------------------
# Fast CSV Forensic Analyzer
# ---------------------------------------------------------------------------
def _nearest_turn(turns_sorted: Sequence[int], target: int, tol: int = 5, prefer_le: bool = False) -> Optional[int]:
    if not turns_sorted:
        return None
    # Binary search
    lo, hi = 0, len(turns_sorted) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if turns_sorted[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    cands: List[int] = []
    if lo < len(turns_sorted):
        cands.append(turns_sorted[lo])
    if lo > 0:
        cands.append(turns_sorted[lo - 1])
    best: Optional[int] = None
    best_key: Optional[Tuple[int, int, int]] = None
    for t in cands:
        d = abs(t - target)
        if d > tol:
            continue
        # Prefer exact match, then optionally <= target
        le_pen = 0 if (not prefer_le or t <= target) else 1
        key = (0 if d == 0 else 1, le_pen, d)
        if best_key is None or key < best_key:
            best_key = key
            best = t
    return best


def _parse_stdout_game_over(stdout_path: Optional[Path]) -> Optional[Tuple[int, int, str]]:
    if stdout_path is None or not stdout_path.is_file():
        return None
    sig: Optional[Tuple[int, int, str]] = None
    try:
        txt = stdout_path.read_text(encoding="utf-8", errors="replace")
        for m in _RE_STDOUT_GAME_OVER.finditer(txt):
            wt = int(m.group(2))
            vid = int(m.group(3))
            if wt >= 0 and vid >= 0:
                sig = (wt, vid, normalize_victory_type("", vid))
    except Exception:
        return None
    return sig


def _parse_cities_csv_capital(cities_path: Optional[Path], nn_seat: int) -> str:
    """Optional helper: infer NN capital name from `cities.csv` if present."""
    if cities_path is None or not cities_path.is_file():
        return ""
    try:
        with cities_path.open("r", newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return ""
            idx = {h.strip().lower(): i for i, h in enumerate(header)}
            p_i = idx.get("player", idx.get("owner", -1))
            n_i = idx.get("name", idx.get("city", idx.get("city_name", -1)))
            cap_i = idx.get("is_capital", idx.get("capital", -1))
            if p_i < 0 or n_i < 0:
                return ""
            first_city = ""
            for row in reader:
                if len(row) <= max(p_i, n_i):
                    continue
                if _safe_int(row[p_i], -1) != nn_seat:
                    continue
                cname = row[n_i].strip()
                if not cname:
                    continue
                if not first_city:
                    first_city = cname
                if cap_i >= 0 and len(row) > cap_i and _safe_int(row[cap_i], 0) > 0:
                    return cname
            return first_city
    except Exception:
        return ""


def analyze_csv_bundle(
    bundle: CSVGameBundle,
    *,
    default_seat: int = 0,
    explicit_seat: Optional[int] = None,
) -> Optional[GameForensics]:
    """Parse one Civ 5 game CSV bundle (`summary.csv` + optional `events.csv`/`wars.csv`/`cities.csv`)."""
    # Optional job.json metadata
    job_meta: Dict[str, Any] = {}
    if bundle.job_json_path is not None and bundle.job_json_path.is_file():
        try:
            job_meta = json.loads(bundle.job_json_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            job_meta = {}

    if explicit_seat is not None:
        nn_seat = int(explicit_seat)
    elif "nn_player" in job_meta:
        nn_seat = _safe_int(job_meta.get("nn_player"), default_seat)
    elif "nn_mask" in job_meta or "mask" in job_meta:
        nn_seat = decode_nn_seat_from_mask(
            job_meta.get("nn_mask", job_meta.get("mask")),
            str(job_meta.get("seat_swap", "")),
            default_seat=default_seat,
        )
    else:
        nn_seat = decode_nn_seat_from_mask(None, bundle.game_id, default_seat=default_seat)

    # ------------------------------------------------------------------
    # 1. Fast parse of `summary.csv` via csv.reader + integer indices
    # ------------------------------------------------------------------
    if not bundle.summary_path.is_file():
        return None

    # Compact per-(turn, player) tuple for speed:
    # (alive, cities, pop, science, prod, techs, workers, imp_plots, hap, wonders, mil_units, mil_might, score, won)
    rows_by_turn: Dict[int, Dict[int, Tuple[float, ...]]] = defaultdict(dict)
    civ_by_pid: Dict[int, str] = {}
    major_players: Set[int] = set()
    has_hap_col = False
    has_imp_col = False
    has_wrk_col = False
    has_prod_col = False
    has_mil_u_col = False
    has_won_col = False

    try:
        with bundle.summary_path.open("r", newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return None
            hmap = {h.strip().lower(): i for i, h in enumerate(header)}

            def _col(*names: str) -> int:
                for nm in names:
                    if nm in hmap:
                        return hmap[nm]
                return -1

            i_turn = _col("turn")
            i_pid = _col("player")
            if i_turn < 0 or i_pid < 0:
                return None
            i_civ = _col("civ")
            i_alive = _col("alive")
            i_cities = _col("cities")
            i_pop = _col("population", "pop")
            i_sci = _col("science")
            i_prod = _col("production", "prod")
            i_techs = _col("techs")
            i_wrk = _col("workers")
            i_imp = _col("improved_plots", "improved")
            i_hap = _col("happiness")
            i_wond = _col("wonders")
            i_mil_u = _col("military_units", "units")
            i_rec_land = _col("rec_land_units")
            i_rec_nav = _col("rec_naval_units")
            i_mil_m = _col("military_might", "military")
            i_score = _col("score")
            i_won = _col("won")

            has_hap_col = i_hap >= 0
            has_imp_col = i_imp >= 0
            has_wrk_col = i_wrk >= 0
            has_prod_col = i_prod >= 0
            has_mil_u_col = i_mil_u >= 0 or i_rec_land >= 0 or i_rec_nav >= 0
            has_won_col = i_won >= 0

            for row in reader:
                n_cols = len(row)
                if n_cols <= i_turn or n_cols <= i_pid:
                    continue
                t = _safe_int(row[i_turn], -1)
                pid = _safe_int(row[i_pid], -1)
                if t < 0 or pid < 0:
                    continue
                major_players.add(pid)
                if i_civ >= 0 and n_cols > i_civ and pid not in civ_by_pid:
                    cv = row[i_civ].strip()
                    if cv:
                        civ_by_pid[pid] = cv

                alive = _safe_float(row[i_alive], 1.0) if (i_alive >= 0 and n_cols > i_alive) else 1.0
                cities = _safe_float(row[i_cities], 0.0) if (i_cities >= 0 and n_cols > i_cities) else 0.0
                pop = _safe_float(row[i_pop], 0.0) if (i_pop >= 0 and n_cols > i_pop) else 0.0
                sci = _safe_float(row[i_sci], 0.0) if (i_sci >= 0 and n_cols > i_sci) else 0.0
                prod = _safe_float(row[i_prod], 0.0) if (i_prod >= 0 and n_cols > i_prod) else 0.0
                techs = _safe_float(row[i_techs], 0.0) if (i_techs >= 0 and n_cols > i_techs) else 0.0
                wrk = _safe_float(row[i_wrk], 0.0) if (i_wrk >= 0 and n_cols > i_wrk) else 0.0
                imp = _safe_float(row[i_imp], 0.0) if (i_imp >= 0 and n_cols > i_imp) else 0.0
                hap = _safe_float(row[i_hap], 0.0) if (i_hap >= 0 and n_cols > i_hap) else 0.0
                wond = _safe_float(row[i_wond], 0.0) if (i_wond >= 0 and n_cols > i_wond) else 0.0
                if i_mil_u >= 0 and n_cols > i_mil_u:
                    mil_u = _safe_float(row[i_mil_u], 0.0)
                else:
                    rl = _safe_float(row[i_rec_land], 0.0) if (i_rec_land >= 0 and n_cols > i_rec_land) else 0.0
                    rn = _safe_float(row[i_rec_nav], 0.0) if (i_rec_nav >= 0 and n_cols > i_rec_nav) else 0.0
                    mil_u = rl + rn
                mil_m = _safe_float(row[i_mil_m], 0.0) if (i_mil_m >= 0 and n_cols > i_mil_m) else 0.0
                score = _safe_float(row[i_score], 0.0) if (i_score >= 0 and n_cols > i_score) else 0.0
                won = _safe_float(row[i_won], 0.0) if (i_won >= 0 and n_cols > i_won) else 0.0

                rows_by_turn[t][pid] = (
                    alive, cities, pop, sci, prod, techs, wrk, imp, hap, wond, mil_u, mil_m, score, won
                )
    except Exception:
        return None

    if not rows_by_turn:
        return None

    # Indices into the 14-tuple
    (
        I_ALIVE, I_CITIES, I_POP, I_SCI, I_PROD, I_TECHS, I_WRK,
        I_IMP, I_HAP, I_WOND, I_MIL_U, I_MIL_M, I_SCORE, I_WON,
    ) = range(14)

    turns_sorted = sorted(rows_by_turn.keys())
    end_turn = turns_sorted[-1]
    if nn_seat not in major_players and major_players:
        nn_seat = min(major_players)

    # Track per-player last alive turn & NN elimination
    last_alive_turn: Dict[int, int] = {}
    ever_had_city_nn = False
    nn_elim_turn: Optional[int] = None
    nn_turns: List[int] = []
    nn_alive_turns_list: List[int] = []

    for t in turns_sorted:
        tmap = rows_by_turn[t]
        for pid, r in tmap.items():
            if r[I_ALIVE] > 0.5:
                last_alive_turn[pid] = t
        nr = tmap.get(nn_seat)
        if nr is not None:
            nn_turns.append(t)
            if nr[I_CITIES] >= 1.0:
                ever_had_city_nn = True
            is_alive_now = nr[I_ALIVE] > 0.5 and (not ever_had_city_nn or nr[I_CITIES] > 0.0)
            if is_alive_now:
                nn_alive_turns_list.append(t)
            elif nn_elim_turn is None and (nr[I_ALIVE] <= 0.5 or (ever_had_city_nn and nr[I_CITIES] <= 0.0)):
                nn_elim_turn = t

    last_nn_t = nn_turns[-1] if nn_turns else -1
    last_nn_row = rows_by_turn[last_nn_t].get(nn_seat) if last_nn_t >= 0 else None
    nn_alive_at_end = bool(
        last_nn_row is not None and last_nn_row[I_ALIVE] > 0.5 and last_nn_t == end_turn and (not ever_had_city_nn or last_nn_row[I_CITIES] > 0.0)
    )
    nn_eliminated = bool(nn_elim_turn is not None or not nn_alive_at_end)
    if nn_eliminated and nn_elim_turn is None:
        nn_elim_turn = end_turn
    nn_survived_t150 = bool(nn_elim_turn > 150) if nn_elim_turn is not None else nn_alive_at_end
    nn_survived_t250 = bool(nn_elim_turn > 250) if nn_elim_turn is not None else nn_alive_at_end

    # ------------------------------------------------------------------
    # 2. Fast parse of `events.csv` (victory, captures, found, war, peace, wonder)
    # ------------------------------------------------------------------
    ev_victory_sig: Optional[Tuple[int, int, str, int]] = None  # (winner_pid, vid, vtype, turn)
    nn_caps = 0
    nn_lost = 0
    nn_capital_name = ""
    lost_captures: List[Tuple[int, str]] = []
    all_captures: List[Tuple[int, int, int]] = []  # (turn, capturer, victim)
    war_events: List[Tuple[int, str, int, int, str]] = []  # (turn, kind "war"|"peace", a, b, detail)
    nn_late_wonder_events = 0

    if bundle.events_path is not None and bundle.events_path.is_file():
        try:
            with bundle.events_path.open("r", newline="", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    eh = {h.strip().lower(): i for i, h in enumerate(header)}
                    ei_t = eh.get("turn", -1)
                    ei_type = eh.get("type", -1)
                    ei_a = eh.get("a", -1)
                    ei_b = eh.get("b", -1)
                    ei_det = eh.get("detail", -1)
                    ei_vid = eh.get("victory_id", -1)
                    for row in reader:
                        nc = len(row)
                        if ei_type < 0 or nc <= ei_type:
                            continue
                        etype = row[ei_type].strip().lower()
                        t = _safe_int(row[ei_t], -1) if (ei_t >= 0 and nc > ei_t) else -1
                        pa = _safe_int(row[ei_a], -1) if (ei_a >= 0 and nc > ei_a) else -1
                        pb = _safe_int(row[ei_b], -1) if (ei_b >= 0 and nc > ei_b) else -1
                        det = row[ei_det].strip() if (ei_det >= 0 and nc > ei_det) else ""

                        if etype in ("found", "city_found", "founded"):
                            if pa == nn_seat and det and not nn_capital_name:
                                nn_capital_name = det
                        elif etype in ("capture", "city_capture", "raze"):
                            if t >= 0:
                                all_captures.append((t, pa, pb))
                            if pa == nn_seat and pb != nn_seat and (pb in major_players or pb >= 0):
                                nn_caps += 1
                            if pb == nn_seat and pa != nn_seat:
                                nn_lost += 1
                                if t >= 0:
                                    lost_captures.append((t, det))
                        elif etype in ("war", "dow", "declare_war", "war_declared"):
                            low_d = det.lower()
                            if pa >= 0 and pb >= 0 and pa != pb and "peace" not in low_d and "ended" not in low_d:
                                war_events.append((t, "war", pa, pb, det))
                        elif etype in ("peace", "make_peace", "peace_treaty"):
                            if pa >= 0 and pb >= 0 and pa != pb:
                                war_events.append((t, "peace", pa, pb, det))
                        elif etype in ("wonder", "wonder_built", "world_wonder"):
                            if pa == nn_seat and t > 110:
                                nn_late_wonder_events += 1
                        elif etype in ("victory", "win", "game_victory") and pa >= 0:
                            vid: Optional[int] = None
                            if ei_vid >= 0 and nc > ei_vid and row[ei_vid].strip() != "":
                                vid = _safe_int(row[ei_vid], -1)
                            if vid is None and det:
                                m = _RE_VICTORY_ID.search(det)
                                if m:
                                    vid = int(m.group(1))
                            if vid is None and det:
                                vcanon = normalize_victory_type(det)
                                rev = {"Time": 0, "Space": 1, "Dom": 2, "Culture": 3, "Diplo": 4}
                                if vcanon in rev:
                                    vid = rev[vcanon]
                                elif vcanon != "Cutoff":
                                    vid = 99
                            if vid is not None and vid >= 0:
                                ev_victory_sig = (pa, vid, normalize_victory_type(det, vid), t if t >= 0 else end_turn)
        except Exception:
            pass

    # Capital name fallback (cities.csv -> civ_to_capital)
    nn_civ = civ_by_pid.get(nn_seat, "")
    if not nn_capital_name and bundle.cities_path is not None:
        nn_capital_name = _parse_cities_csv_capital(bundle.cities_path, nn_seat)
    if not nn_capital_name and nn_civ:
        nn_capital_name = _FALLBACK_CIV_CAPITAL.get(nn_civ, "")

    lost_captures.sort(key=lambda x: x[0])
    nn_capital_fall_turn: Optional[int] = None
    for ct, det in lost_captures:
        if (nn_capital_name and det == nn_capital_name) or ("capital" in det.lower()):
            nn_capital_fall_turn = ct
            break
    if nn_capital_fall_turn is None and nn_elim_turn is not None:
        prior = [ct for ct, _ in lost_captures if ct <= nn_elim_turn]
        nn_capital_fall_turn = prior[-1] if prior else nn_elim_turn

    nn_capital_fell = nn_capital_fall_turn is not None
    cap_fall_cause = classify_cap_fall_cause(nn_capital_fall_turn, nn_capital_fell)

    # ------------------------------------------------------------------
    # 3. Winner & Victory Resolution (events.csv > stdout.txt > summary.won > score leader)
    # ------------------------------------------------------------------
    final_rows = rows_by_turn[end_turn]
    alive_final = [(pid, r) for pid, r in final_rows.items() if r[I_ALIVE] > 0.5]
    score_winner_pid = max(alive_final, key=lambda x: x[1][I_SCORE])[0] if alive_final else -1
    nn_won_score = bool(score_winner_pid == nn_seat)

    if ev_victory_sig is not None:
        winner_pid, vid, victory_type, _vt = ev_victory_sig
        outcome_status = "engine_victory" if vid > 0 else "time_victory"
    else:
        out_sig = _parse_stdout_game_over(bundle.stdout_path)
        if out_sig is not None:
            winner_pid, vid, victory_type = out_sig
            outcome_status = "engine_victory" if vid > 0 else "time_victory"
        elif has_won_col and any(r[I_WON] > 0.5 for r in final_rows.values()):
            winner_pid = next(pid for pid, r in final_rows.items() if r[I_WON] > 0.5)
            victory_type = "Space"
            outcome_status = "engine_victory"
        else:
            winner_pid = score_winner_pid
            victory_type = "Cutoff"
            outcome_status = "external_cutoff"

    nn_won_true_vic = bool(outcome_status == "engine_victory" and winner_pid == nn_seat)
    nn_won_time_vic = bool(outcome_status == "time_victory" and winner_pid == nn_seat)
    nn_won_score_vic = bool(nn_won_true_vic or nn_won_time_vic)
    engine_victory_turn = end_turn if outcome_status == "engine_victory" else None
    nn_victory_turn = end_turn if nn_won_true_vic else None
    is_loss = (not nn_won_score_vic) if outcome_status in ("engine_victory", "time_victory") else (not nn_won_score)

    # ------------------------------------------------------------------
    # 4. Section A: Curves, PopStallTurns%, WastedHappiness, ImprovedPerPop, ProdGapToWinner
    # ------------------------------------------------------------------
    def _extract_curve_point(t_target: int) -> Optional[Dict[str, Optional[float]]]:
        if end_turn < t_target - 5:
            return None
        t_hit = _nearest_turn(turns_sorted, t_target, tol=5)
        if t_hit is None:
            return None
        r = rows_by_turn[t_hit].get(nn_seat)
        if r is None or r[I_ALIVE] <= 0.5:
            return None
        return {
            "cities": r[I_CITIES],
            "pop": r[I_POP],
            "science": r[I_SCI],
            "production": r[I_PROD] if has_prod_col else None,
            "techs": r[I_TECHS],
            "workers": r[I_WRK] if has_wrk_col else None,
            "improved_plots": r[I_IMP] if has_imp_col else None,
            "happiness": r[I_HAP] if has_hap_col else None,
            "wonders": r[I_WOND],
            "military_units": r[I_MIL_U] if has_mil_u_col else None,
        }

    curves: Dict[str, Dict[str, Optional[float]]] = {}
    for cp in CHECKPOINT_TURNS:
        pt = _extract_curve_point(cp)
        if pt is not None:
            curves[f"T{cp}"] = pt
    if last_nn_row is not None:
        curves["End"] = {
            "cities": last_nn_row[I_CITIES],
            "pop": last_nn_row[I_POP],
            "science": last_nn_row[I_SCI],
            "production": last_nn_row[I_PROD] if has_prod_col else None,
            "techs": last_nn_row[I_TECHS],
            "workers": last_nn_row[I_WRK] if has_wrk_col else None,
            "improved_plots": last_nn_row[I_IMP] if has_imp_col else None,
            "happiness": last_nn_row[I_HAP] if has_hap_col else None,
            "wonders": last_nn_row[I_WOND],
            "military_units": last_nn_row[I_MIL_U] if has_mil_u_col else None,
        }

    # T100 NN vs Opp averages (matches JSONL schema!)
    t100 = _nearest_turn(turns_sorted, 100, tol=5) if end_turn >= 95 else None
    c100_nn = c100_opp = w100_nn = w100_opp = p100_nn = p100_opp = None
    if t100 is not None:
        t100_rows = rows_by_turn[t100]
        nr100 = t100_rows.get(nn_seat)
        if nr100 is not None:
            c100_nn = nr100[I_CITIES]
            w100_nn = nr100[I_WRK] if has_wrk_col else None
            p100_nn = nr100[I_PROD] if has_prod_col else None
        opp100 = [r for pid, r in t100_rows.items() if pid != nn_seat]
        if opp100:
            c100_opp = float(np.mean([r[I_CITIES] for r in opp100]))
            if has_wrk_col:
                w100_opp = float(np.mean([r[I_WRK] for r in opp100]))
            if has_prod_col:
                p100_opp = float(np.mean([r[I_PROD] for r in opp100]))

    won_nn = float(last_nn_row[I_WOND]) if last_nn_row is not None else 0.0
    opp_final = [r for pid, r in final_rows.items() if pid != nn_seat]
    won_opp = float(np.mean([r[I_WOND] for r in opp_final])) if opp_final else None

    # PopStallTurns% (T>=80, 10-turn window pop delta <= 0 while happiness >= +5)
    # WastedHappinessMean (mean max(0, hap - 10) on T>=80)
    # ImprovedPerPop & WorkersPerCity (mid/late T>=80, fallback all alive turns)
    pop_stall_turns = 0
    pop_stall_eval_turns = 0
    cur_streak = 0
    best_streak = 0
    cur_streak_start: Optional[int] = None
    best_streak_span: Optional[Tuple[int, int, float, float, float]] = None  # (t0, t1, p0, p1, mean_hap)
    cur_streak_haps: List[float] = []

    wasted_hap_vals: List[float] = []
    hap_t80_vals: List[float] = []
    imp_per_pop_vals: List[float] = []
    wrk_per_city_vals: List[float] = []
    imp_per_pop_all: List[float] = []
    wrk_per_city_all: List[float] = []

    # Idle army tracking
    idle_army_candidate_turns = 0
    peak_mil_units: Optional[int] = None

    for t in nn_alive_turns_list:
        nr = rows_by_turn[t][nn_seat]
        pop_now = nr[I_POP]
        cit_now = nr[I_CITIES]
        hap_now = nr[I_HAP]
        if has_imp_col:
            ipp = nr[I_IMP] / max(1.0, pop_now)
            imp_per_pop_all.append(ipp)
            if t >= 80:
                imp_per_pop_vals.append(ipp)
        if has_wrk_col:
            wpc = nr[I_WRK] / max(1.0, cit_now)
            wrk_per_city_all.append(wpc)
            if t >= 80:
                wrk_per_city_vals.append(wpc)
        if has_mil_u_col:
            mu = int(round(nr[I_MIL_U]))
            if peak_mil_units is None or mu > peak_mil_units:
                peak_mil_units = mu
            if mu >= 40:
                idle_army_candidate_turns += 1

        if t >= 80 and has_hap_col:
            hap_t80_vals.append(hap_now)
            wasted_hap_vals.append(max(0.0, hap_now - 10.0))

            # 10-turn window lookup (closest turn to t - 10 within [t-15, t-5])
            t_prev = _nearest_turn(nn_alive_turns_list, t - 10, tol=5)
            if t_prev is not None and t_prev < t:
                pop_prev = rows_by_turn[t_prev][nn_seat][I_POP]
                pop_stall_eval_turns += 1
                if (pop_now - pop_prev) <= 0.0 and hap_now >= 5.0:
                    pop_stall_turns += 1
                    if cur_streak == 0:
                        cur_streak_start = t
                        cur_streak_haps = [hap_now]
                    else:
                        cur_streak_haps.append(hap_now)
                    cur_streak += 1
                    if cur_streak > best_streak:
                        best_streak = cur_streak
                        t0 = cur_streak_start if cur_streak_start is not None else t
                        p0 = rows_by_turn[t0][nn_seat][I_POP]
                        best_streak_span = (t0, t, p0, pop_now, float(np.mean(cur_streak_haps)))
                else:
                    cur_streak = 0
                    cur_streak_start = None
                    cur_streak_haps = []

    pop_stall_turns_pct = (100.0 * pop_stall_turns / pop_stall_eval_turns) if pop_stall_eval_turns > 0 else None
    pop_stall_example = ""
    if best_streak_span is not None:
        t0, t1, p0, p1, mh = best_streak_span
        pop_stall_example = f"T{t0}->T{t1} pop {p0:.0f}->{p1:.0f} ({mh:+.0f} hap, {pop_stall_turns}/{pop_stall_eval_turns}t)"

    wasted_happiness_mean = _mean_or_none(wasted_hap_vals)
    mean_happiness_t80_plus = _mean_or_none(hap_t80_vals)
    improved_per_pop = _mean_or_none(imp_per_pop_vals if imp_per_pop_vals else imp_per_pop_all)
    workers_per_city = _mean_or_none(wrk_per_city_vals if wrk_per_city_vals else wrk_per_city_all)
    workers_per_city_t100 = (w100_nn / max(1.0, c100_nn)) if (w100_nn is not None and c100_nn is not None) else None

    # ProdGapToWinner at T150 / T200 / EndTurn
    def _prod_gap_at(t_target: int) -> Optional[float]:
        if not has_prod_col or winner_pid < 0:
            return None
        if t_target != end_turn and end_turn < t_target - 5:
            return None
        t_hit = end_turn if t_target == end_turn else _nearest_turn(turns_sorted, t_target, tol=5)
        if t_hit is None:
            return None
        tmap = rows_by_turn[t_hit]
        wr = tmap.get(winner_pid)
        if wr is None or wr[I_PROD] <= 0.0:
            return None
        nr = tmap.get(nn_seat)
        nn_p = nr[I_PROD] if (nr is not None and nr[I_ALIVE] > 0.5) else 0.0
        return float(nn_p / wr[I_PROD])

    prod_gap_t150 = _prod_gap_at(150)
    prod_gap_t200 = _prod_gap_at(200)
    prod_gap_end = _prod_gap_at(end_turn)
    nn_prod_end = float(last_nn_row[I_PROD]) if (has_prod_col and last_nn_row is not None and nn_alive_at_end) else (0.0 if has_prod_col else None)
    wr_end = final_rows.get(winner_pid)
    winner_prod_end = float(wr_end[I_PROD]) if (has_prod_col and wr_end is not None) else None

    # ------------------------------------------------------------------
    # 5. Section B: Closing & Wonder-Trap Autopsy
    # ------------------------------------------------------------------
    # LateWondersBuilt (T > 110)
    wonders_at_t110 = 0.0
    t110_le = [t for t in nn_turns if t <= 110]
    if t110_le:
        wonders_at_t110 = rows_by_turn[t110_le[-1]][nn_seat][I_WOND]
    summary_late_wonders = max(0, int(round(won_nn - wonders_at_t110))) if end_turn > 110 else 0
    late_wonders_built = max(summary_late_wonders, nn_late_wonder_events)

    wonder_hoard_space_loss = bool(won_nn >= 12.0 and (not nn_won_true_vic) and victory_type == "Space")
    wonder_hoard_any_loss = bool(won_nn >= 12.0 and is_loss)

    # TechLeadChokeRate%: #1 or tied #1 in techs at T150 or T170 (or #1 in score) yet lost Space/engine victory
    had_lead_mid = False
    lead_notes: List[str] = []
    for check_t in (150, 170):
        if end_turn < check_t - 5:
            continue
        th = _nearest_turn(turns_sorted, check_t, tol=5)
        if th is None:
            continue
        tmap = rows_by_turn[th]
        nr = tmap.get(nn_seat)
        if nr is None or nr[I_ALIVE] <= 0.5:
            continue
        alive_rows = [r for r in tmap.values() if r[I_ALIVE] > 0.5]
        if not alive_rows:
            continue
        max_tech = max(r[I_TECHS] for r in alive_rows)
        max_score = max(r[I_SCORE] for r in alive_rows)
        if max_tech > 0 and nr[I_TECHS] >= max_tech - 1e-6:
            had_lead_mid = True
            lead_notes.append(f"T{th} techs={nr[I_TECHS]:.0f}/#{1}")
        elif max_score > 0 and nr[I_SCORE] >= max_score - 1e-6:
            had_lead_mid = True
            lead_notes.append(f"T{th} score={nr[I_SCORE]:.0f}/#{1}")

    if not had_lead_mid and nn_won_score and nn_alive_at_end:
        had_lead_mid = True
        lead_notes.append(f"T{end_turn} score=#1")

    lost_engine_vic = bool(outcome_status == "engine_victory" and not nn_won_true_vic)
    tech_lead_choke = bool(had_lead_mid and lost_engine_vic)
    tech_lead_detail = (", ".join(lead_notes) + f" -> lost {victory_type} T{end_turn}") if lead_notes else ""

    # ------------------------------------------------------------------
    # 6. Section C: EarlySuicideWar, IdleArmy, DeadlockedWar
    # ------------------------------------------------------------------
    early_nn_dows = 0
    early_suicide_wars = 0
    early_suicide_examples: List[str] = []

    # Sort war events chronologically
    war_events.sort(key=lambda x: x[0])

    for t, kind, pa, pb, _det in war_events:
        if kind != "war":
            continue
        if pa == nn_seat and pb in major_players and pb != nn_seat and 0 <= t <= 90:
            early_nn_dows += 1
            t_lookup = _nearest_turn(turns_sorted, t, tol=5, prefer_le=True)
            if t_lookup is not None:
                tmap = rows_by_turn[t_lookup]
                nr = tmap.get(nn_seat)
                tr = tmap.get(pb)
                if nr is not None and tr is not None:
                    # Prefer military_might; fallback to military_units
                    t_mil = tr[I_MIL_M] if tr[I_MIL_M] > 0.0 else tr[I_MIL_U]
                    n_mil = nr[I_MIL_M] if tr[I_MIL_M] > 0.0 else nr[I_MIL_U]
                    if t_mil > 0.0 and n_mil < 0.5 * t_mil:
                        early_suicide_wars += 1
                        ratio = n_mil / t_mil
                        early_suicide_examples.append(
                            f"T{t} DoW vs P{pb} ({n_mil:.0f} vs {t_mil:.0f}, {ratio:.2f}x)"
                        )

    # IdleArmyRate%: turns with military_units >= 40 and 0 cities captured all game
    alive_turns_cnt = len(nn_alive_turns_list)
    if has_mil_u_col:
        idle_army_turns = idle_army_candidate_turns if nn_caps == 0 else 0
        idle_army_rate_pct = (100.0 * idle_army_turns / alive_turns_cnt) if alive_turns_cnt > 0 else 0.0
    else:
        idle_army_turns = 0
        idle_army_rate_pct = None

    # DeadlockedWarRate%: wars lasting >=40 turns with 0 city captures by either side
    # Step 1: Intervals from events.csv
    open_wars: Dict[Tuple[int, int], int] = {}
    event_intervals: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for t, kind, pa, pb, _det in war_events:
        if pa not in major_players or pb not in major_players or pa == pb:
            continue
        pair = (pa, pb) if pa < pb else (pb, pa)
        if kind == "war":
            if pair not in open_wars:
                open_wars[pair] = t
        elif kind == "peace":
            if pair in open_wars:
                st = open_wars.pop(pair)
                if t >= st:
                    event_intervals[pair].append((st, t))

    for pair, st in open_wars.items():
        et = min(last_alive_turn.get(pair[0], end_turn), last_alive_turn.get(pair[1], end_turn), end_turn)
        if et >= st:
            event_intervals[pair].append((st, et))

    # Step 2: Optional wars.csv intervals (merge non-overlapping wars not seen in events.csv)
    if bundle.wars_path is not None and bundle.wars_path.is_file():
        war_turns_by_pair: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        try:
            with bundle.wars_path.open("r", newline="", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    wh = {h.strip().lower(): i for i, h in enumerate(header)}
                    wi_t = wh.get("turn", -1)
                    wi_a = wh.get("a", -1)
                    wi_b = wh.get("b", -1)
                    if wi_t >= 0 and wi_a >= 0 and wi_b >= 0:
                        for row in reader:
                            if len(row) <= max(wi_t, wi_a, wi_b):
                                continue
                            t = _safe_int(row[wi_t], -1)
                            pa = _safe_int(row[wi_a], -1)
                            pb = _safe_int(row[wi_b], -1)
                            if t >= 0 and pa in major_players and pb in major_players and pa != pb:
                                pair = (pa, pb) if pa < pb else (pb, pa)
                                war_turns_by_pair[pair].append(t)
        except Exception:
            pass

        for pair, tlist in war_turns_by_pair.items():
            ts = sorted(set(tlist))
            if not ts:
                continue
            segs: List[Tuple[int, int]] = []
            s0 = prev = ts[0]
            for tt in ts[1:]:
                if tt - prev > 10:
                    segs.append((s0, prev))
                    s0 = tt
                prev = tt
            segs.append((s0, prev))
            existing = event_intervals[pair]
            for s0, s1 in segs:
                overlaps = any(not (s1 < e0 or s0 > e1) for e0, e1 in existing)
                if not overlaps:
                    existing.append((s0, s1))

    # Index captures by unordered pair
    caps_by_pair: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for ct, pa, pb in all_captures:
        if pa >= 0 and pb >= 0 and pa != pb:
            pair = (pa, pb) if pa < pb else (pb, pa)
            caps_by_pair[pair].append(ct)

    nn_total_wars = 0
    deadlocked_wars = 0
    deadlocked_durations: List[int] = []
    deadlocked_examples: List[str] = []

    for pair, segs in event_intervals.items():
        if nn_seat not in pair:
            continue
        other = pair[1] if pair[0] == nn_seat else pair[0]
        pair_caps = caps_by_pair.get(pair, [])
        for st, et in sorted(segs):
            nn_total_wars += 1
            dur = et - st
            caps_in_war = sum(1 for ct in pair_caps if st <= ct <= et)
            if dur >= 40 and caps_in_war == 0:
                deadlocked_wars += 1
                deadlocked_durations.append(dur)
                deadlocked_examples.append(f"vs P{other} T{st}->T{et} ({dur}t, 0 caps)")

    return GameForensics(
        game_id=bundle.game_id,
        source="csv",
        has_csv=True,
        cohort=str(job_meta.get("block") or bundle.summary_path.parent.parent.name or "CSV_Games"),
        tier=str(job_meta.get("tier") or "csv"),
        arm_name=str(job_meta.get("arm_name") or "CSV"),
        arm_role=str(job_meta.get("arm_role") or ""),
        map_label=str(job_meta.get("map_label") or "Unknown"),
        seed=_safe_int(job_meta.get("seed"), 0),
        pair_key=str(job_meta.get("pair_key") or ""),
        seat_swap=str(job_meta.get("seat_swap") or f"seat{nn_seat}"),
        nn_seat=nn_seat,
        nn_civ=nn_civ,
        start_era=str(job_meta.get("start_era") or "ERA_ANCIENT"),
        outcome_status=outcome_status,
        victory_type=victory_type,
        winner_pid=winner_pid,
        end_turn=end_turn,
        engine_victory_turn=engine_victory_turn,
        nn_victory_turn=nn_victory_turn,
        nn_won_true_vic=nn_won_true_vic,
        nn_won_time_vic=nn_won_time_vic,
        nn_won_score_vic=nn_won_score_vic,
        nn_won_score=nn_won_score,
        is_loss=is_loss,
        nn_alive_at_end=nn_alive_at_end,
        nn_eliminated=nn_eliminated,
        nn_elim_turn=nn_elim_turn,
        nn_survived_t150=nn_survived_t150,
        nn_survived_t250=nn_survived_t250,
        nn_capital_fell=nn_capital_fell,
        nn_capital_fall_turn=nn_capital_fall_turn,
        cap_fall_cause=cap_fall_cause,
        c100_nn=c100_nn,
        c100_opp=c100_opp,
        w100_nn=w100_nn,
        w100_opp=w100_opp,
        p100_nn=p100_nn,
        p100_opp=p100_opp,
        won_nn=won_nn,
        won_opp=won_opp,
        nn_caps=nn_caps,
        nn_lost=nn_lost,
        curves=curves,
        pop_stall_turns=pop_stall_turns,
        pop_stall_eval_turns=pop_stall_eval_turns,
        pop_stall_turns_pct=pop_stall_turns_pct,
        pop_stall_longest_streak=best_streak,
        pop_stall_example=pop_stall_example,
        wasted_happiness_mean=wasted_happiness_mean,
        mean_happiness_t80_plus=mean_happiness_t80_plus,
        improved_per_pop=improved_per_pop,
        workers_per_city=workers_per_city,
        workers_per_city_t100=workers_per_city_t100,
        prod_gap_t150=prod_gap_t150,
        prod_gap_t200=prod_gap_t200,
        prod_gap_end=prod_gap_end,
        nn_prod_end=nn_prod_end,
        winner_prod_end=winner_prod_end,
        nn_pop_end=float(last_nn_row[I_POP]) if last_nn_row is not None else None,
        nn_cities_end=float(last_nn_row[I_CITIES]) if last_nn_row is not None else None,
        late_wonders_built=late_wonders_built,
        wonder_hoard_space_loss=wonder_hoard_space_loss,
        wonder_hoard_any_loss=wonder_hoard_any_loss,
        had_tech_or_score_lead_mid=had_lead_mid,
        tech_lead_choke=tech_lead_choke,
        tech_lead_choke_is_csv=True,
        tech_lead_detail=tech_lead_detail,
        early_nn_dows=early_nn_dows,
        early_suicide_wars=early_suicide_wars,
        early_suicide_examples=early_suicide_examples,
        idle_army_turns=idle_army_turns,
        alive_turns=alive_turns_cnt,
        idle_army_rate_pct=idle_army_rate_pct,
        peak_military_units=peak_mil_units,
        nn_total_wars=nn_total_wars,
        deadlocked_wars=deadlocked_wars,
        deadlocked_war_durations=deadlocked_durations,
        deadlocked_war_examples=deadlocked_examples,
    )


# ---------------------------------------------------------------------------
# Eval JSONL Loader & CSV Enrichment Merger
# ---------------------------------------------------------------------------
def parse_jsonl_records(jsonl_paths: Sequence[Path], default_seat: int = 0) -> Tuple[List[GameForensics], int]:
    """Load eval JSONL records into unified `GameForensics` objects. Skips `missing` records."""
    games: List[GameForensics] = []
    skipped_missing = 0

    for jp in jsonl_paths:
        with jp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                status = str(rec.get("outcome_status") or "external_cutoff")
                if status == "missing":
                    skipped_missing += 1
                    continue

                nn_seat = decode_nn_seat_from_mask(
                    rec.get("nn_mask", rec.get("mask")),
                    str(rec.get("seat_swap") or ""),
                    default_seat=default_seat,
                )
                vid = rec.get("victory_id")
                vid_int = _safe_int(vid, -1) if vid is not None else None
                vtype = normalize_victory_type(rec.get("victory_type"), vid_int)
                end_turn = _safe_int(rec.get("end_turn"), 0)
                nn_won_true_vic = bool(rec.get("nn_won_true_vic"))
                nn_won_time_vic = bool(rec.get("nn_won_time_vic"))
                nn_won_score_vic_raw = rec.get("nn_won_score_vic")
                nn_won_score_vic = (
                    bool(nn_won_score_vic_raw)
                    if nn_won_score_vic_raw is not None
                    else bool(nn_won_true_vic or nn_won_time_vic)
                )
                nn_won_score = bool(rec.get("nn_won_score"))
                nn_won_vts = rec.get("nn_won_vts")
                nn_won_vts_b = bool(nn_won_vts) if nn_won_vts is not None else None
                is_loss = not nn_won_score_vic

                cap_turn_raw = rec.get("nn_capital_fall_turn")
                cap_turn = _safe_int(cap_turn_raw, -1) if cap_turn_raw is not None else None
                if cap_turn is not None and cap_turn < 0:
                    cap_turn = None
                cap_fell = bool(rec.get("nn_capital_fell")) if rec.get("nn_capital_fell") is not None else (cap_turn is not None)
                cap_cause = classify_cap_fall_cause(cap_turn, cap_fell)

                c100_nn = _safe_float(rec.get("c100_nn")) if rec.get("c100_nn") is not None else None
                c100_opp = _safe_float(rec.get("c100_opp")) if rec.get("c100_opp") is not None else None
                w100_nn = _safe_float(rec.get("w100_nn")) if rec.get("w100_nn") is not None else None
                w100_opp = _safe_float(rec.get("w100_opp")) if rec.get("w100_opp") is not None else None
                p100_nn = _safe_float(rec.get("p100_nn")) if rec.get("p100_nn") is not None else None
                p100_opp = _safe_float(rec.get("p100_opp")) if rec.get("p100_opp") is not None else None
                won_nn = _safe_float(rec.get("won_nn")) if rec.get("won_nn") is not None else None
                won_opp = _safe_float(rec.get("won_opp")) if rec.get("won_opp") is not None else None
                wpc_t100 = (w100_nn / max(1.0, c100_nn)) if (w100_nn is not None and c100_nn is not None) else None

                wonder_hoard_space_loss = bool(
                    won_nn is not None and won_nn >= 12.0 and (not nn_won_true_vic) and vtype == "Space"
                )
                wonder_hoard_any_loss = bool(won_nn is not None and won_nn >= 12.0 and is_loss)

                # JSONL proxy for Tech/Score-Lead Engine Choke (overwritten by exact T150/T170 when CSV is merged)
                lost_engine_vic = bool(status == "engine_victory" and not nn_won_true_vic)
                had_score_vts_lead = bool(nn_won_score or (nn_won_vts_b is True))
                choke_proxy = bool(had_score_vts_lead and lost_engine_vic)
                lead_tag = "Score+VTS" if (nn_won_score and nn_won_vts_b) else ("Score" if nn_won_score else "VTS")
                choke_detail = f"{lead_tag} #1 yet lost {vtype} T{end_turn}" if choke_proxy else ""

                eng_vt = rec.get("engine_victory_turn")
                nn_vt = rec.get("nn_victory_turn")
                elim_t = rec.get("nn_elim_turn")

                games.append(
                    GameForensics(
                        game_id=str(rec.get("job_id") or f"{jp.stem}_{len(games)}"),
                        source="jsonl",
                        has_csv=False,
                        cohort=str(rec.get("block") or rec.get("cohort") or rec.get("suite") or "Default"),
                        tier=str(rec.get("tier") or "primary"),
                        arm_name=str(rec.get("arm_name") or rec.get("arm") or "default"),
                        arm_role=str(rec.get("arm_role") or ""),
                        map_label=str(rec.get("map_label") or "Unknown"),
                        seed=_safe_int(rec.get("seed"), 0),
                        pair_key=str(rec.get("pair_key") or ""),
                        seat_swap=str(rec.get("seat_swap") or f"seat{nn_seat}"),
                        nn_seat=nn_seat,
                        nn_civ=str(rec.get("nn_civ") or ""),
                        start_era=str(rec.get("start_era") or "ERA_ANCIENT"),
                        outcome_status=status,
                        victory_type=vtype,
                        winner_pid=_safe_int(rec.get("winner_player"), -1),
                        end_turn=end_turn,
                        engine_victory_turn=_safe_int(eng_vt) if eng_vt is not None else (end_turn if status == "engine_victory" else None),
                        nn_victory_turn=_safe_int(nn_vt) if nn_vt is not None else (end_turn if nn_won_true_vic else None),
                        nn_won_true_vic=nn_won_true_vic,
                        nn_won_time_vic=nn_won_time_vic,
                        nn_won_score_vic=nn_won_score_vic,
                        nn_won_score=nn_won_score,
                        nn_won_vts=nn_won_vts_b,
                        is_loss=is_loss,
                        nn_alive_at_end=rec.get("nn_alive_at_end"),
                        nn_eliminated=rec.get("nn_eliminated"),
                        nn_elim_turn=_safe_int(elim_t) if elim_t is not None else None,
                        nn_survived_t150=rec.get("nn_survived_t150"),
                        nn_survived_t250=rec.get("nn_survived_t250"),
                        nn_capital_fell=cap_fell,
                        nn_capital_fall_turn=cap_turn,
                        cap_fall_cause=cap_cause,
                        c100_nn=c100_nn,
                        c100_opp=c100_opp,
                        w100_nn=w100_nn,
                        w100_opp=w100_opp,
                        p100_nn=p100_nn,
                        p100_opp=p100_opp,
                        won_nn=won_nn,
                        won_opp=won_opp,
                        nn_caps=_safe_int(rec.get("nn_caps"), 0),
                        nn_lost=_safe_int(rec.get("nn_lost"), 0),
                        workers_per_city_t100=wpc_t100,
                        wonder_hoard_space_loss=wonder_hoard_space_loss,
                        wonder_hoard_any_loss=wonder_hoard_any_loss,
                        had_tech_or_score_lead_mid=had_score_vts_lead,
                        tech_lead_choke=choke_proxy,
                        tech_lead_choke_is_csv=False,
                        tech_lead_detail=choke_detail,
                    )
                )

    return games, skipped_missing


def merge_csv_into_jsonl(
    jsonl_games: List[GameForensics],
    csv_bundles: Sequence[CSVGameBundle],
    *,
    default_seat: int = 0,
    explicit_seat: Optional[int] = None,
) -> Tuple[List[GameForensics], int]:
    """Enrich JSONL records with matching CSV bundles, and append any unmatched CSV games."""
    if not csv_bundles:
        return jsonl_games, 0

    bundle_by_id: Dict[str, CSVGameBundle] = {b.game_id: b for b in csv_bundles}
    matched_bundle_ids: Set[str] = set()
    enriched_count = 0

    for g in jsonl_games:
        b = bundle_by_id.get(g.game_id)
        if b is None and g.pair_key and g.seat_swap:
            # Fallback substring match (e.g. directory named with pair_key + seat_swap + arm)
            needle_parts = [g.pair_key, g.seat_swap]
            if g.arm_name:
                needle_parts.append(g.arm_name)
            for bid, cand in bundle_by_id.items():
                if bid not in matched_bundle_ids and all(pt in bid for pt in needle_parts):
                    b = cand
                    break
        if b is None:
            continue

        matched_bundle_ids.add(b.game_id)
        cg = analyze_csv_bundle(b, default_seat=g.nn_seat, explicit_seat=g.nn_seat if explicit_seat is None else explicit_seat)
        if cg is None:
            continue

        enriched_count += 1
        g.source = "jsonl+csv"
        g.has_csv = True
        g.curves = cg.curves
        g.pop_stall_turns = cg.pop_stall_turns
        g.pop_stall_eval_turns = cg.pop_stall_eval_turns
        g.pop_stall_turns_pct = cg.pop_stall_turns_pct
        g.pop_stall_longest_streak = cg.pop_stall_longest_streak
        g.pop_stall_example = cg.pop_stall_example
        g.wasted_happiness_mean = cg.wasted_happiness_mean
        g.mean_happiness_t80_plus = cg.mean_happiness_t80_plus
        g.improved_per_pop = cg.improved_per_pop
        g.workers_per_city = cg.workers_per_city
        if g.workers_per_city_t100 is None:
            g.workers_per_city_t100 = cg.workers_per_city_t100
        g.prod_gap_t150 = cg.prod_gap_t150
        g.prod_gap_t200 = cg.prod_gap_t200
        g.prod_gap_end = cg.prod_gap_end
        g.nn_prod_end = cg.nn_prod_end
        g.winner_prod_end = cg.winner_prod_end
        g.nn_pop_end = cg.nn_pop_end
        g.nn_cities_end = cg.nn_cities_end
        g.late_wonders_built = cg.late_wonders_built
        g.had_tech_or_score_lead_mid = cg.had_tech_or_score_lead_mid
        g.tech_lead_choke = cg.tech_lead_choke
        g.tech_lead_choke_is_csv = True
        g.tech_lead_detail = cg.tech_lead_detail
        g.early_nn_dows = cg.early_nn_dows
        g.early_suicide_wars = cg.early_suicide_wars
        g.early_suicide_examples = cg.early_suicide_examples
        g.idle_army_turns = cg.idle_army_turns
        g.alive_turns = cg.alive_turns
        g.idle_army_rate_pct = cg.idle_army_rate_pct
        g.peak_military_units = cg.peak_military_units
        g.nn_total_wars = cg.nn_total_wars
        g.deadlocked_wars = cg.deadlocked_wars
        g.deadlocked_war_durations = cg.deadlocked_war_durations
        g.deadlocked_war_examples = cg.deadlocked_war_examples

    # Append standalone CSV games not matched to JSONL
    out = list(jsonl_games)
    for b in csv_bundles:
        if b.game_id in matched_bundle_ids:
            continue
        cg = analyze_csv_bundle(b, default_seat=default_seat, explicit_seat=explicit_seat)
        if cg is not None:
            out.append(cg)

    return out, enriched_count


# ---------------------------------------------------------------------------
# Automated Failure-Mode Classifier & Top-5 Ranker (Section D)
# ---------------------------------------------------------------------------
@dataclass
class FailureModeSpec:
    key: str
    title: str
    hint: str


FAILURE_SPECS: Tuple[FailureModeSpec, ...] = (
    FailureModeSpec(
        "zero_conquest",
        "Zero Conquest / Expansion",
        "NN captured 0 enemy cities all game (check H4 war targeting, siege production, tactical push)",
    ),
    FailureModeSpec(
        "worker_tile_deficit",
        "Unimproved Tiles / Worker Deficit",
        "Low worker count (<=1 at T100 or <0.5/city) or unimproved tiles (Imp/Pop <0.55); raise Econ/H0 worker priority",
    ),
    FailureModeSpec(
        "capital_collapse",
        "Capital Fall / Military Collapse",
        "Original capital captured (early rush <T120, mid T120..220, or late >T220); check defense/military parity",
    ),
    FailureModeSpec(
        "late_prod_pop_freeze",
        "Late-Game Prod/Pop Freeze",
        "Pop stalled >=20% of T>=80 turns despite >=+5 hap, or severe production gap (<0.65x winner / <0.5x T100 opp)",
    ),
    FailureModeSpec(
        "early_underexpansion",
        "Early Under-Expansion (T100 Cities Deficit)",
        "<=2 cities at T100 or <0.55x opponent city count; raise H0 Settler cadence & expansion chain",
    ),
    FailureModeSpec(
        "engine_closing_failure",
        "Survived Yet Lost Space/Diplo Race",
        "Capital survived to end_turn yet AI closed an engine victory; prioritize Spaceship/Factories/CS-allies",
    ),
    FailureModeSpec(
        "wonder_hoarding",
        "Wonder Hoarding (Wonder-Trap)",
        ">=12 World Wonders (or >=6 late wonders T>110) while losing; cap late-game non-victory wonders",
    ),
    FailureModeSpec(
        "tech_lead_choke",
        "Tech/Score-Lead Engine Choke",
        "#1 in Techs (T150/T170) or Score/VTS yet failed to close engine victory; fix Spaceship/closing pivot",
    ),
    FailureModeSpec(
        "early_suicide_war",
        "Early Suicide War (T<=90 DoW <0.5x Mil)",
        "NN declared war <=T90 while outgunned >2:1; preserve VP H4 DoW floor & military ratio gate",
    ),
    FailureModeSpec(
        "deadlocked_war",
        "Deadlocked Forever-War (>=40t, 0 Caps)",
        "NN war dragged >=40 turns with 0 city captures by either side; tune H4_PEACE exit willingness",
    ),
    FailureModeSpec(
        "idle_army",
        "Idle Giant Army (>=40 Units, 0 Caps)",
        "Fielded >=40 military units with 0 cities captured all game; fix tactical offensive commitment / H6",
    ),
    FailureModeSpec(
        "wasted_happiness",
        "Excess Unconverted Happiness (>+20 Mean T80+)",
        "Mean happiness >+20 on T>=80 without converting headroom into growth/cities; check CityFocus food/growth",
    ),
)
FAILURE_SPEC_MAP: Dict[str, FailureModeSpec] = {s.key: s for s in FAILURE_SPECS}


def classify_game_failures(g: GameForensics) -> Dict[str, Tuple[float, str]]:
    """Return `{failure_key: (severity_score, concrete_example_str)}` triggered on a game."""
    hits: Dict[str, Tuple[float, str]] = {}
    short_id = g.game_id if len(g.game_id) <= 56 else ("..." + g.game_id[-53:])

    # 1. Zero Conquest / Expansion
    if g.nn_caps == 0:
        sev = float(g.end_turn) + (100.0 if (g.peak_military_units or 0) >= 40 else 0.0)
        extra = f", peak_mil={g.peak_military_units}u" if g.peak_military_units is not None else ""
        c100_s = f", T100c={g.c100_nn:.0f}/{g.c100_opp:.1f}" if (g.c100_nn is not None and g.c100_opp is not None) else ""
        hits["zero_conquest"] = (sev, f"{short_id}: 0 caps / {g.nn_lost} lost by T{g.end_turn}{c100_s}{extra}")

    # 2. Unimproved Tiles / Worker Deficit
    imp_low = g.improved_per_pop is not None and g.improved_per_pop < 0.55
    wrk_low_t100 = (g.w100_nn is not None and g.w100_nn <= 1.0) or (
        g.workers_per_city_t100 is not None and g.workers_per_city_t100 < 0.5
    )
    wrk_low_csv = g.workers_per_city is not None and g.workers_per_city < 0.55
    if imp_low or wrk_low_t100 or wrk_low_csv:
        parts = []
        sev = 0.0
        if g.w100_nn is not None:
            opp_w = f" vs {g.w100_opp:.1f}" if g.w100_opp is not None else ""
            parts.append(f"T100 wrk={g.w100_nn:.0f}{opp_w}")
            sev += max(0.0, 4.0 - g.w100_nn) * 10.0
        if g.improved_per_pop is not None:
            parts.append(f"Imp/Pop={g.improved_per_pop:.2f}")
            sev += max(0.0, 0.7 - g.improved_per_pop) * 100.0
        if g.workers_per_city is not None:
            parts.append(f"Wrk/City={g.workers_per_city:.2f}")
        hits["worker_tile_deficit"] = (sev, f"{short_id}: {', '.join(parts)}")

    # 3. Capital Fall / Military Collapse
    if g.nn_capital_fell:
        ct = g.nn_capital_fall_turn
        # Earlier capital fall = higher severity for example ranking
        sev = float(600 - ct) if ct is not None else 100.0
        elim_s = f", elim T{g.nn_elim_turn}" if g.nn_elim_turn is not None else ""
        ct_s = f"T{ct}" if ct is not None else "unknown T"
        hits["capital_collapse"] = (
            sev,
            f"{short_id}: cap fell {ct_s} [{CAP_FALL_LABELS[g.cap_fall_cause]}]{elim_s}, lost={g.nn_lost}",
        )

    # 4. Late-Game Prod/Pop Freeze (CSV exact PopStall / ProdGap; JSONL fallback T100 Prod < 0.5x opp)
    if g.has_csv:
        stall_hit = g.pop_stall_turns_pct is not None and g.pop_stall_turns_pct >= 20.0
        pg200_hit = g.prod_gap_t200 is not None and g.prod_gap_t200 < 0.65
        pgend_hit = g.prod_gap_end is not None and g.prod_gap_end < 0.65
        if stall_hit or pg200_hit or pgend_hit:
            parts = []
            sev = 0.0
            if g.pop_stall_turns_pct is not None and g.pop_stall_turns_pct > 0:
                parts.append(f"PopStall={g.pop_stall_turns_pct:.0f}% ({g.pop_stall_example})")
                sev += g.pop_stall_turns_pct
            if g.prod_gap_t200 is not None:
                parts.append(f"ProdGap@T200={g.prod_gap_t200:.2f}x")
                sev += max(0.0, 1.0 - g.prod_gap_t200) * 80.0
            if g.prod_gap_end is not None:
                parts.append(f"ProdGap@End={g.prod_gap_end:.2f}x")
                sev += max(0.0, 1.0 - g.prod_gap_end) * 80.0
            hits["late_prod_pop_freeze"] = (sev, f"{short_id}: {'; '.join(parts)}")
    else:
        if g.p100_nn is not None and g.p100_opp is not None and g.p100_opp > 0:
            ratio = g.p100_nn / g.p100_opp
            if ratio < 0.5:
                sev = (1.0 - ratio) * 100.0
                hits["late_prod_pop_freeze"] = (
                    sev,
                    f"{short_id}: T100 prod {g.p100_nn:.0f} vs {g.p100_opp:.1f} opp ({ratio:.2f}x), end T{g.end_turn}",
                )

    # 5. Early Under-Expansion (T100 Cities Deficit)
    if g.c100_nn is not None:
        ratio = (g.c100_nn / g.c100_opp) if (g.c100_opp is not None and g.c100_opp > 0) else 1.0
        if g.c100_nn <= 2.0 or ratio < 0.55:
            sev = max(0.0, 4.0 - g.c100_nn) * 25.0 + max(0.0, 1.0 - ratio) * 50.0
            opp_s = f" vs {g.c100_opp:.1f} opp ({ratio:.2f}x)" if g.c100_opp is not None else ""
            hits["early_underexpansion"] = (sev, f"{short_id}: T100 cities={g.c100_nn:.0f}{opp_s}")

    # 6. Survived Yet Lost Space/Diplo Engine Race
    if (not g.nn_capital_fell) and g.outcome_status == "engine_victory" and (not g.nn_won_true_vic):
        sev = float(g.end_turn) + (float(g.won_nn or 0.0) * 5.0)
        w_s = f", wonders={g.won_nn:.0f}" if g.won_nn is not None else ""
        hits["engine_closing_failure"] = (
            sev,
            f"{short_id}: survived to T{g.end_turn}, lost {g.victory_type}{w_s}, caps={g.nn_caps}",
        )

    # 7. Wonder Hoarding
    wond_cnt = g.won_nn or 0.0
    late_w = g.late_wonders_built or 0
    if wond_cnt >= 12.0 or (g.has_csv and late_w >= 6):
        sev = wond_cnt * 10.0 + late_w * 5.0 + (50.0 if g.victory_type == "Space" else 0.0)
        lw_s = f" ({late_w} built T>110)" if g.late_wonders_built is not None else ""
        hits["wonder_hoarding"] = (
            sev,
            f"{short_id}: {wond_cnt:.0f} wonders{lw_s}, lost {g.victory_type} T{g.end_turn}",
        )

    # 8. Tech/Score-Lead Engine Choke
    if g.tech_lead_choke:
        sev = 100.0 + (float(g.won_nn or 0.0) * 2.0)
        hits["tech_lead_choke"] = (sev, f"{short_id}: {g.tech_lead_detail}")

    # 9. Early Suicide War (CSV)
    if g.early_suicide_wars > 0:
        sev = float(g.early_suicide_wars) * 100.0
        ex = g.early_suicide_examples[0] if g.early_suicide_examples else "T<=90 DoW <0.5x mil"
        hits["early_suicide_war"] = (sev, f"{short_id}: {ex}")

    # 10. Deadlocked Forever-War (CSV)
    if g.deadlocked_wars > 0:
        max_dur = max(g.deadlocked_war_durations) if g.deadlocked_war_durations else 40
        sev = float(max_dur) + 20.0 * g.deadlocked_wars
        ex = g.deadlocked_war_examples[0] if g.deadlocked_war_examples else f"{max_dur}t 0 caps"
        hits["deadlocked_war"] = (sev, f"{short_id}: {ex}")

    # 11. Idle Giant Army (CSV)
    if g.idle_army_turns > 0:
        sev = float(g.idle_army_turns) + float(g.peak_military_units or 40)
        hits["idle_army"] = (
            sev,
            f"{short_id}: peak {g.peak_military_units}u, {g.idle_army_turns}/{g.alive_turns}t >=40u, 0 caps",
        )

    # 12. Excess Unconverted Happiness (CSV)
    if g.wasted_happiness_mean is not None and g.wasted_happiness_mean >= 10.0:
        sev = g.wasted_happiness_mean
        mh = g.mean_happiness_t80_plus if g.mean_happiness_t80_plus is not None else (g.wasted_happiness_mean + 10.0)
        hits["wasted_happiness"] = (
            sev,
            f"{short_id}: mean hap {mh:+.1f} on T>=80 (wasted +{g.wasted_happiness_mean:.1f} above +10)",
        )

    return hits


def rank_failure_modes(games: Sequence[GameForensics], top_k: int = 5) -> Dict[str, Any]:
    """Rank failure modes across lost games with concrete turn examples."""
    losses = [g for g in games if g.is_loss]
    n_losses = len(losses)
    any_csv = any(g.has_csv for g in losses)
    counts: Counter = Counter()
    examples_by_key: Dict[str, List[Tuple[float, str]]] = defaultdict(list)

    for g in losses:
        hits = classify_game_failures(g)
        for k, (sev, ex) in hits.items():
            counts[k] += 1
            examples_by_key[k].append((sev, ex))

    ranked: List[Dict[str, Any]] = []
    for k, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        spec = FAILURE_SPEC_MAP[k]
        title = spec.title
        if k == "late_prod_pop_freeze" and not any_csv:
            title = "Early Production Deficit (T100 Prod <0.5x Opp)"
        elif k == "tech_lead_choke" and not any_csv:
            title = "Score/VTS-Lead Engine Choke (JSONL Proxy)"
        top_ex = [ex for _, ex in sorted(examples_by_key[k], key=lambda x: -x[0])[:3]]
        ranked.append(
            {
                "key": k,
                "title": title,
                "count": cnt,
                "n_losses": n_losses,
                "pct_of_losses": round(100.0 * cnt / n_losses, 1) if n_losses > 0 else 0.0,
                "hint": spec.hint,
                "examples": top_ex,
            }
        )

    return {
        "n_games": len(games),
        "n_losses": n_losses,
        "has_csv": any_csv,
        "top5": ranked[:top_k],
        "all_ranked": ranked,
    }


# ---------------------------------------------------------------------------
# Comprehensive Cohort / Slice Metric Aggregator (Sections A, B, C, E)
# ---------------------------------------------------------------------------
def aggregate_forensics(games: Sequence[GameForensics]) -> Dict[str, Any]:
    """Compute all 5 forensic suites over any slice of `GameForensics`."""
    n = len(games)
    csv_games = [g for g in games if g.has_csv]
    wins = [g for g in games if not g.is_loss]
    losses = [g for g in games if g.is_loss]

    # Outcomes
    n_true_vic = sum(1 for g in games if g.nn_won_true_vic)
    n_score_vic = sum(1 for g in games if g.nn_won_score_vic)
    n_time_vic = sum(1 for g in games if g.nn_won_time_vic)
    n_eng_vic_total = sum(1 for g in games if g.outcome_status == "engine_victory")

    # Victory Breakdown (Space, Diplo, Dom, Culture, Time, Cutoff)
    vic_all = Counter(g.victory_type for g in games)
    vic_nn = Counter(g.victory_type for g in games if g.nn_won_score_vic)
    vic_ai = Counter(g.victory_type for g in games if not g.nn_won_score_vic)

    nn_win_turns = [float(g.nn_victory_turn) for g in games if g.nn_won_true_vic and g.nn_victory_turn is not None]
    ai_win_turns = [
        float(g.engine_victory_turn)
        for g in games
        if g.outcome_status == "engine_victory" and (not g.nn_won_true_vic) and g.engine_victory_turn is not None
    ]
    all_eng_turns = [float(g.engine_victory_turn) for g in games if g.engine_victory_turn is not None]

    # CapFallCause breakdown
    cap_all = Counter(g.cap_fall_cause for g in games)
    cap_loss = Counter(g.cap_fall_cause for g in losses)
    cap_fall_turns = [float(g.nn_capital_fall_turn) for g in games if g.nn_capital_fall_turn is not None]
    elim_turns = [float(g.nn_elim_turn) for g in games if g.nn_elim_turn is not None]

    # Core T100 / EndTurn Econ
    def _opt_mean(seq: Iterable[Optional[float]]) -> Optional[float]:
        vals = [float(x) for x in seq if x is not None and math.isfinite(x)]
        return _mean_or_none(vals)

    # A. Curves (from CSV games)
    def _agg_curves(sub: Sequence[GameForensics]) -> Dict[str, Dict[str, Any]]:
        out_c: Dict[str, Dict[str, Any]] = {}
        for label in [f"T{t}" for t in CHECKPOINT_TURNS] + ["End"]:
            pts = [g.curves[label] for g in sub if label in g.curves]
            if not pts:
                continue
            row: Dict[str, Any] = {"n": len(pts)}
            for fld in CURVE_FIELDS:
                vals = [float(p[fld]) for p in pts if p.get(fld) is not None]
                row[fld] = _mean_or_none(vals)
            out_c[label] = row
        return out_c

    # A. Stall & Efficiency metrics
    pop_stall_pcts = [g.pop_stall_turns_pct for g in csv_games if g.pop_stall_turns_pct is not None]
    pop_stall_num = sum(g.pop_stall_turns for g in csv_games)
    pop_stall_den = sum(g.pop_stall_eval_turns for g in csv_games)
    pop_stall_pooled_pct = (100.0 * pop_stall_num / pop_stall_den) if pop_stall_den > 0 else None

    wasted_hap_mean = _opt_mean(g.wasted_happiness_mean for g in csv_games)
    imp_per_pop_mean = _opt_mean(g.improved_per_pop for g in csv_games)
    wrk_per_city_csv = _opt_mean(g.workers_per_city for g in csv_games)
    wrk_per_city_t100 = _opt_mean(g.workers_per_city_t100 for g in games)

    prod_gap = {
        "T150_all": _opt_mean(g.prod_gap_t150 for g in csv_games),
        "T200_all": _opt_mean(g.prod_gap_t200 for g in csv_games),
        "End_all": _opt_mean(g.prod_gap_end for g in csv_games),
        "T150_losses": _opt_mean(g.prod_gap_t150 for g in csv_games if g.is_loss),
        "T200_losses": _opt_mean(g.prod_gap_t200 for g in csv_games if g.is_loss),
        "End_losses": _opt_mean(g.prod_gap_end for g in csv_games if g.is_loss),
    }

    # B. Closing & Wonder-Trap
    late_wonders_mean = _opt_mean(float(g.late_wonders_built) for g in csv_games if g.late_wonders_built is not None)
    space_losses = [g for g in games if (not g.nn_won_true_vic) and g.victory_type == "Space"]
    n_wonder_hoard_space = sum(1 for g in games if g.wonder_hoard_space_loss)
    n_wonder_hoard_any_loss = sum(1 for g in games if g.wonder_hoard_any_loss)

    # TechLeadChoke
    csv_lead_games = [g for g in csv_games if g.had_tech_or_score_lead_mid]
    csv_choke_games = [g for g in csv_games if g.tech_lead_choke]
    all_lead_games = [g for g in games if g.had_tech_or_score_lead_mid]
    all_choke_games = [g for g in games if g.tech_lead_choke]

    # C. War & Expansion (CSV)
    tot_early_dows = sum(g.early_nn_dows for g in csv_games)
    tot_early_suicides = sum(g.early_suicide_wars for g in csv_games)
    games_with_suicide = sum(1 for g in csv_games if g.early_suicide_wars > 0)

    idle_army_pcts = [g.idle_army_rate_pct for g in csv_games if g.idle_army_rate_pct is not None]
    tot_idle_turns = sum(g.idle_army_turns for g in csv_games)
    tot_alive_turns = sum(g.alive_turns for g in csv_games)
    games_with_idle_army = sum(1 for g in csv_games if g.idle_army_turns > 0)

    tot_nn_wars = sum(g.nn_total_wars for g in csv_games)
    tot_deadlocked = sum(g.deadlocked_wars for g in csv_games)
    games_with_deadlock = sum(1 for g in csv_games if g.deadlocked_wars > 0)
    all_deadlock_durs = [d for g in csv_games for d in g.deadlocked_war_durations]

    surv150_vals = [1.0 if g.nn_survived_t150 else 0.0 for g in games if g.nn_survived_t150 is not None]
    surv250_vals = [1.0 if g.nn_survived_t250 else 0.0 for g in games if g.nn_survived_t250 is not None]
    alive_end_vals = [1.0 if g.nn_alive_at_end else 0.0 for g in games if g.nn_alive_at_end is not None]

    return {
        "n_games": n,
        "n_csv_games": len(csv_games),
        "n_wins": len(wins),
        "n_losses": len(losses),
        "true_vic_pct": (100.0 * n_true_vic / n) if n > 0 else 0.0,
        "score_vic_pct": (100.0 * n_score_vic / n) if n > 0 else 0.0,
        "time_vic_pct": (100.0 * n_time_vic / n) if n > 0 else 0.0,
        "n_true_vic": n_true_vic,
        "n_score_vic": n_score_vic,
        "n_engine_vic_total": n_eng_vic_total,
        "med_end_turn": _median_or_none([float(g.end_turn) for g in games]),
        "surv_t150_pct": (100.0 * float(np.mean(surv150_vals))) if surv150_vals else None,
        "surv_t250_pct": (100.0 * float(np.mean(surv250_vals))) if surv250_vals else None,
        "alive_end_pct": (100.0 * float(np.mean(alive_end_vals))) if alive_end_vals else None,
        "t100_econ": {
            "c100_nn": _opt_mean(g.c100_nn for g in games),
            "c100_opp": _opt_mean(g.c100_opp for g in games),
            "w100_nn": _opt_mean(g.w100_nn for g in games),
            "w100_opp": _opt_mean(g.w100_opp for g in games),
            "p100_nn": _opt_mean(g.p100_nn for g in games),
            "p100_opp": _opt_mean(g.p100_opp for g in games),
            "won_nn": _opt_mean(g.won_nn for g in games),
            "won_opp": _opt_mean(g.won_opp for g in games),
            "nn_caps_mean": _mean_or_none([float(g.nn_caps) for g in games]),
            "nn_lost_mean": _mean_or_none([float(g.nn_lost) for g in games]),
            "zero_cap_pct": (100.0 * sum(1 for g in games if g.nn_caps == 0) / n) if n > 0 else 0.0,
            "workers_per_city_t100": wrk_per_city_t100,
        },
        "section_a_growth_stall": {
            "curves_all": _agg_curves(csv_games),
            "curves_wins": _agg_curves([g for g in csv_games if not g.is_loss]),
            "curves_losses": _agg_curves([g for g in csv_games if g.is_loss]),
            "pop_stall_turns_pct_mean": _mean_or_none(pop_stall_pcts),
            "pop_stall_turns_pct_pooled": pop_stall_pooled_pct,
            "pop_stall_turns_num": pop_stall_num,
            "pop_stall_turns_den": pop_stall_den,
            "wasted_happiness_mean": wasted_hap_mean,
            "improved_per_pop": imp_per_pop_mean,
            "workers_per_city": wrk_per_city_csv if wrk_per_city_csv is not None else wrk_per_city_t100,
            "workers_per_city_t100": wrk_per_city_t100,
            "prod_gap_to_winner": prod_gap,
        },
        "section_b_closing_wonder": {
            "late_wonders_built_mean": late_wonders_mean,
            "wonders_nn_mean": _opt_mean(g.won_nn for g in games),
            "wonder_hoard_space_losses_count": n_wonder_hoard_space,
            "space_losses_count": len(space_losses),
            "wonder_hoard_rate_pct_of_space_losses": (
                100.0 * n_wonder_hoard_space / len(space_losses) if space_losses else 0.0
            ),
            "wonder_hoard_rate_pct_of_all_games": (100.0 * n_wonder_hoard_space / n) if n > 0 else 0.0,
            "wonder_hoard_any_loss_count": n_wonder_hoard_any_loss,
            "wonder_hoard_any_loss_pct": (
                100.0 * n_wonder_hoard_any_loss / len(losses) if losses else 0.0
            ),
            "tech_lead_choke_source": "csv_exact_T150_T170" if len(csv_games) == n and n > 0 else (
                "mixed" if csv_games else "jsonl_score_vts_proxy"
            ),
            "tech_lead_choke_count": len(csv_choke_games) if csv_games else len(all_choke_games),
            "tech_lead_games_count": len(csv_lead_games) if csv_games else len(all_lead_games),
            "tech_lead_choke_rate_pct_of_games": (
                (100.0 * len(csv_choke_games) / len(csv_games))
                if csv_games
                else ((100.0 * len(all_choke_games) / n) if n > 0 else 0.0)
            ),
            "tech_lead_choke_rate_pct_of_led": (
                (100.0 * len(csv_choke_games) / len(csv_lead_games))
                if csv_lead_games
                else ((100.0 * len(all_choke_games) / len(all_lead_games)) if all_lead_games else 0.0)
            ),
            "victory_breakdown_all": {k: vic_all.get(k, 0) for k in VICTORY_CANON_ORDER},
            "victory_breakdown_nn_wins": {k: vic_nn.get(k, 0) for k in VICTORY_CANON_ORDER},
            "victory_breakdown_ai_wins": {k: vic_ai.get(k, 0) for k in VICTORY_CANON_ORDER},
            "med_vic_turn_nn": _median_or_none(nn_win_turns),
            "med_vic_turn_ai": _median_or_none(ai_win_turns),
            "med_vic_turn_all_engine": _median_or_none(all_eng_turns),
        },
        "section_c_war_survival": {
            "early_nn_dows": tot_early_dows,
            "early_suicide_wars": tot_early_suicides,
            "games_with_early_suicide_war": games_with_suicide,
            "early_suicide_war_rate_pct_games": (
                100.0 * games_with_suicide / len(csv_games) if csv_games else None
            ),
            "early_suicide_war_rate_pct_dows": (
                100.0 * tot_early_suicides / tot_early_dows if tot_early_dows > 0 else (0.0 if csv_games else None)
            ),
            "idle_army_turns": tot_idle_turns,
            "alive_turns": tot_alive_turns,
            "games_with_idle_army": games_with_idle_army,
            "idle_army_rate_pct_turns": (
                100.0 * tot_idle_turns / tot_alive_turns if tot_alive_turns > 0 else None
            ),
            "idle_army_rate_pct_mean_game": _mean_or_none(idle_army_pcts),
            "idle_army_games_pct": (100.0 * games_with_idle_army / len(csv_games)) if csv_games else None,
            "nn_total_wars": tot_nn_wars,
            "deadlocked_wars": tot_deadlocked,
            "games_with_deadlocked_war": games_with_deadlock,
            "deadlocked_war_rate_pct_wars": (
                100.0 * tot_deadlocked / tot_nn_wars if tot_nn_wars > 0 else (0.0 if csv_games else None)
            ),
            "deadlocked_war_rate_pct_games": (
                100.0 * games_with_deadlock / len(csv_games) if csv_games else None
            ),
            "deadlocked_war_med_duration": _median_or_none([float(d) for d in all_deadlock_durs]),
            "cap_fall_cause_all": {k: cap_all.get(k, 0) for k in CAP_FALL_BUCKETS},
            "cap_fall_cause_losses": {k: cap_loss.get(k, 0) for k in CAP_FALL_BUCKETS},
            "cap_fell_pct": (100.0 * sum(1 for g in games if g.nn_capital_fell) / n) if n > 0 else 0.0,
            "med_cap_fall_turn": _median_or_none(cap_fall_turns),
            "med_elim_turn": _median_or_none(elim_turns),
        },
        "section_d_failures": rank_failure_modes(games, top_k=5),
    }


def _match_arm(g: GameForensics, target: str) -> bool:
    t = target.strip().lower()
    return g.arm_name.lower() == t or (bool(g.arm_role) and g.arm_role.lower() == t)


def build_arm_comparison(
    games: Sequence[GameForensics],
    arm_a: str,
    arm_b: str,
) -> Dict[str, Any]:
    """Build per-cohort forensic delta (`arm_b - arm_a`) across all cohorts containing both arms."""
    cohorts = sorted(set(g.cohort for g in games))
    per_cohort: List[Dict[str, Any]] = []

    for coh in cohorts:
        ga = [g for g in games if g.cohort == coh and _match_arm(g, arm_a)]
        gb = [g for g in games if g.cohort == coh and _match_arm(g, arm_b)]
        if not ga or not gb:
            continue
        sa = aggregate_forensics(ga)
        sb = aggregate_forensics(gb)

        def _delta(va: Optional[float], vb: Optional[float]) -> Optional[float]:
            if va is None or vb is None:
                return None
            return float(vb - va)

        # Failure-mode deltas on losses
        fa_map = {r["key"]: r["pct_of_losses"] for r in sa["section_d_failures"]["all_ranked"]}
        fb_map = {r["key"]: r["pct_of_losses"] for r in sb["section_d_failures"]["all_ranked"]}
        f_keys = sorted(set(fa_map.keys()) | set(fb_map.keys()))
        failure_deltas = [
            {
                "key": k,
                "title": FAILURE_SPEC_MAP[k].title,
                "arm_a_pct": fa_map.get(k, 0.0),
                "arm_b_pct": fb_map.get(k, 0.0),
                "delta_pp": round(fb_map.get(k, 0.0) - fa_map.get(k, 0.0), 1),
            }
            for k in f_keys
        ]
        failure_deltas.sort(key=lambda x: -abs(x["delta_pp"]))

        per_cohort.append(
            {
                "cohort": coh,
                "n_a": len(ga),
                "n_b": len(gb),
                "arm_a": ga[0].arm_name,
                "arm_b": gb[0].arm_name,
                "true_vic_a": sa["true_vic_pct"],
                "true_vic_b": sb["true_vic_pct"],
                "true_vic_delta": sb["true_vic_pct"] - sa["true_vic_pct"],
                "score_vic_a": sa["score_vic_pct"],
                "score_vic_b": sb["score_vic_pct"],
                "score_vic_delta": sb["score_vic_pct"] - sa["score_vic_pct"],
                "c100_delta": _delta(sa["t100_econ"]["c100_nn"], sb["t100_econ"]["c100_nn"]),
                "w100_delta": _delta(sa["t100_econ"]["w100_nn"], sb["t100_econ"]["w100_nn"]),
                "p100_delta": _delta(sa["t100_econ"]["p100_nn"], sb["t100_econ"]["p100_nn"]),
                "wonders_delta": _delta(sa["t100_econ"]["won_nn"], sb["t100_econ"]["won_nn"]),
                "caps_delta": _delta(sa["t100_econ"]["nn_caps_mean"], sb["t100_econ"]["nn_caps_mean"]),
                "lost_delta": _delta(sa["t100_econ"]["nn_lost_mean"], sb["t100_econ"]["nn_lost_mean"]),
                "cap_fell_delta": sb["section_c_war_survival"]["cap_fell_pct"] - sa["section_c_war_survival"]["cap_fell_pct"],
                "med_cap_fall_delta": _delta(
                    sa["section_c_war_survival"]["med_cap_fall_turn"],
                    sb["section_c_war_survival"]["med_cap_fall_turn"],
                ),
                "pop_stall_delta": _delta(
                    sa["section_a_growth_stall"]["pop_stall_turns_pct_pooled"],
                    sb["section_a_growth_stall"]["pop_stall_turns_pct_pooled"],
                ),
                "deadlocked_war_delta": _delta(
                    sa["section_c_war_survival"]["deadlocked_war_rate_pct_wars"],
                    sb["section_c_war_survival"]["deadlocked_war_rate_pct_wars"],
                ),
                "early_suicide_delta": _delta(
                    sa["section_c_war_survival"]["early_suicide_war_rate_pct_games"],
                    sb["section_c_war_survival"]["early_suicide_war_rate_pct_games"],
                ),
                "failure_deltas": failure_deltas[:6],
            }
        )

    return {"arm_a": arm_a, "arm_b": arm_b, "cohorts": per_cohort}


# ---------------------------------------------------------------------------
# Full Report Builder (JSON + Crisp Markdown)
# ---------------------------------------------------------------------------
def build_forensics_report(
    games: Sequence[GameForensics],
    *,
    inputs: Sequence[str],
    skipped_missing: int = 0,
    csv_enriched: int = 0,
    compare: Optional[Tuple[str, str]] = None,
    elapsed_sec: float = 0.0,
) -> Dict[str, Any]:
    overall = aggregate_forensics(games)

    # Strictly separated per-cohort and per-cohort x per-arm breakdowns
    cohorts_ordered = sorted(set(g.cohort for g in games))
    per_cohort: Dict[str, Any] = {}
    cohort_arm_rows: List[Dict[str, Any]] = []

    for coh in cohorts_ordered:
        cg = [g for g in games if g.cohort == coh]
        per_cohort[coh] = aggregate_forensics(cg)
        arms_in_coh = sorted(set(g.arm_name for g in cg))
        for arm in arms_in_coh:
            ag = [g for g in cg if g.arm_name == arm]
            agg = aggregate_forensics(ag)
            cohort_arm_rows.append(
                {
                    "cohort": coh,
                    "arm": arm,
                    "arm_role": ag[0].arm_role,
                    "summary": agg,
                }
            )

    comp_res = build_arm_comparison(games, compare[0], compare[1]) if compare else None

    return {
        "meta": {
            "inputs": list(inputs),
            "total_games": len(games),
            "csv_games": sum(1 for g in games if g.has_csv),
            "jsonl_games": sum(1 for g in games if g.source.startswith("jsonl")),
            "csv_enriched_jsonl": csv_enriched,
            "skipped_missing": skipped_missing,
            "cohorts": cohorts_ordered,
            "arms": sorted(set(g.arm_name for g in games)),
            "elapsed_sec": round(elapsed_sec, 3),
        },
        "overall": overall,
        "per_cohort": per_cohort,
        "cohort_arm_table": cohort_arm_rows,
        "comparison": comp_res,
    }


def _fmt_vic_mix(vdict: Mapping[str, int]) -> str:
    parts = []
    for k, short in (("Space", "Sp"), ("Diplo", "Dip"), ("Dom", "Dom"), ("Culture", "Cul"), ("Time", "Tim"), ("Cutoff", "Cut")):
        v = int(vdict.get(k, 0))
        if v > 0:
            parts.append(f"{short}:{v}")
    return " ".join(parts) if parts else "-"


def render_markdown_report(report: Mapping[str, Any]) -> str:
    meta = report["meta"]
    ov = report["overall"]
    sec_a = ov["section_a_growth_stall"]
    sec_b = ov["section_b_closing_wonder"]
    sec_c = ov["section_c_war_survival"]
    sec_d = ov["section_d_failures"]

    lines: List[str] = []
    lines.append("# Civ 5 Post-Game Gameplay Forensics & Strategic Failure Report")
    lines.append("")
    lines.append(
        f"- **Inputs:** `{', '.join(meta['inputs'])}` | **Runtime:** `{meta['elapsed_sec']:.3f}s`"
    )
    lines.append(
        f"- **Games Analyzed:** `{meta['total_games']}` "
        f"(`csv={meta['csv_games']}`, `jsonl={meta['jsonl_games']}`, `jsonl+csv_enriched={meta['csv_enriched_jsonl']}`, "
        f"`missing_skipped={meta['skipped_missing']}`)"
    )
    lines.append(
        f"- **Outcomes:** `TrueVic={ov['true_vic_pct']:.1f}%` ({ov['n_true_vic']}/{ov['n_games']}) | "
        f"`ScoreVic={ov['score_vic_pct']:.1f}%` ({ov['n_score_vic']}/{ov['n_games']}) | "
        f"`Losses={ov['n_losses']}` | `CapFell={sec_c['cap_fell_pct']:.1f}%` "
        f"(Med CapFall `{_fmt_num(sec_c['med_cap_fall_turn'])}`)"
    )
    lines.append("")

    # ------------------------------------------------------------------
    # Section D: Automated Top-5 Failure-Mode Ranking
    # ------------------------------------------------------------------
    lines.append("## D. Automated Top-5 Failure-Mode Ranking (Across Lost Games)")
    lines.append("")
    if sec_d["n_losses"] == 0:
        lines.append("_Zero lost games in this dataset!_")
    else:
        for rank, item in enumerate(sec_d["top5"], start=1):
            lines.append(
                f"{rank}. **{item['title']} — `{item['pct_of_losses']:.1f}%` of losses** "
                f"(`{item['count']}/{item['n_losses']}`)"
            )
            lines.append(f"   - *Fix focus:* {item['hint']}")
            for ex in item["examples"][:2]:
                lines.append(f"   - *Example:* `{ex}`")
        lines.append("")
        if len(sec_d["all_ranked"]) > 5:
            lines.append("| Rank | Failure Mode | % of Losses | Count | Top Concrete Example |")
            lines.append("| ---: | :--- | ---: | ---: | :--- |")
            for idx, item in enumerate(sec_d["all_ranked"], start=1):
                ex0 = item["examples"][0] if item["examples"] else "-"
                lines.append(
                    f"| {idx} | {item['title']} | {item['pct_of_losses']:.1f}% | "
                    f"{item['count']}/{item['n_losses']} | `{ex0}` |"
                )
    lines.append("")

    # Per-Cohort Top-3 Failures when multiple cohorts exist
    if len(meta["cohorts"]) > 1:
        lines.append("### Per-Cohort Top-3 Failure Modes (Unpooled)")
        lines.append("")
        lines.append("| Cohort | Losses / N | #1 Failure Mode | #2 Failure Mode | #3 Failure Mode |")
        lines.append("| :--- | ---: | :--- | :--- | :--- |")
        for coh in meta["cohorts"]:
            cd = report["per_cohort"][coh]["section_d_failures"]
            top3 = cd["top5"][:3]
            cells = [f"{it['title']} ({it['pct_of_losses']:.0f}%)" for it in top3]
            while len(cells) < 3:
                cells.append("-")
            lines.append(f"| `{coh}` | {cd['n_losses']}/{cd['n_games']} | {cells[0]} | {cells[1]} | {cells[2]} |")
        lines.append("")

    # ------------------------------------------------------------------
    # Section A: Growth & Economy Stall Autopsy
    # ------------------------------------------------------------------
    lines.append("## A. Growth & Economy Stall Autopsy")
    lines.append("")
    lines.append("| Metric | Value | Notes |")
    lines.append("| :--- | ---: | :--- |")
    lines.append(
        f"| **PopStallTurns%** (`T>=80`, 10t dPop<=0 & hap>=+5) | "
        f"`{_fmt_rate(sec_a['pop_stall_turns_pct_pooled'])}` | "
        f"pooled `{sec_a['pop_stall_turns_num']}/{sec_a['pop_stall_turns_den']}` turns "
        f"(mean/game `{_fmt_rate(sec_a['pop_stall_turns_pct_mean'])}`) |"
    )
    lines.append(
        f"| **WastedHappinessMean** (`max(0, hap-10)` on `T>=80`) | "
        f"`{_fmt_num(sec_a['wasted_happiness_mean'])}` | excess happiness above +10 |"
    )
    lines.append(
        f"| **ImprovedPerPop** (`improved_plots / max(1, pop)`) | "
        f"`{_fmt_num(sec_a['improved_per_pop'], 2)}` | mid/late mean (`T>=80`) |"
    )
    lines.append(
        f"| **WorkersPerCity** | `{_fmt_num(sec_a['workers_per_city'], 2)}` | "
        f"T100 `WorkersPerCity={_fmt_num(sec_a['workers_per_city_t100'], 2)}` |"
    )
    pg = sec_a["prod_gap_to_winner"]
    lines.append(
        f"| **ProdGapToWinner** (NN / Winner) | "
        f"`T150:{_fmt_num(pg['T150_all'], 2)}x / T200:{_fmt_num(pg['T200_all'], 2)}x / End:{_fmt_num(pg['End_all'], 2)}x` | "
        f"Losses only: `T150:{_fmt_num(pg['T150_losses'], 2)}x / T200:{_fmt_num(pg['T200_losses'], 2)}x / End:{_fmt_num(pg['End_losses'], 2)}x` |"
    )
    lines.append("")

    if sec_a["curves_all"]:
        lines.append("### Trajectory Curves (NN Mean from `summary.csv`)")
        lines.append("")
        lines.append("| Turn | N | Cities | Pop | Sci | Prod | Techs | Wrk | ImpPlots | Hap | Wonders | MilUnits |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label in [f"T{t}" for t in CHECKPOINT_TURNS] + ["End"]:
            pt = sec_a["curves_all"].get(label)
            if not pt:
                continue
            lines.append(
                f"| `{label}` | {pt['n']} | {_fmt_num(pt['cities'])} | {_fmt_num(pt['pop'])} | "
                f"{_fmt_num(pt['science'])} | {_fmt_num(pt['production'])} | {_fmt_num(pt['techs'])} | "
                f"{_fmt_num(pt['workers'])} | {_fmt_num(pt['improved_plots'])} | {_fmt_num(pt['happiness'], 1, True)} | "
                f"{_fmt_num(pt['wonders'])} | {_fmt_num(pt['military_units'])} |"
            )
        lines.append("")

    # ------------------------------------------------------------------
    # Section B: Closing & Wonder-Trap Autopsy
    # ------------------------------------------------------------------
    lines.append("## B. Closing & Wonder-Trap Autopsy")
    lines.append("")
    lines.append("| Metric | Value | Detail |")
    lines.append("| :--- | ---: | :--- |")
    lines.append(
        f"| **LateWondersBuilt** (`T>110`, CSV) | `{_fmt_num(sec_b['late_wonders_built_mean'])}` | "
        f"Total NN Wonders mean `{_fmt_num(sec_b['wonders_nn_mean'])}` |"
    )
    lines.append(
        f"| **WonderHoardRate%** (`wonders>=12` losing Space Race) | "
        f"`{sec_b['wonder_hoard_rate_pct_of_space_losses']:.1f}%` | "
        f"`{sec_b['wonder_hoard_space_losses_count']}/{sec_b['space_losses_count']}` Space losses "
        f"(`{sec_b['wonder_hoard_any_loss_count']}/{ov['n_losses']}` = `{sec_b['wonder_hoard_any_loss_pct']:.1f}%` of all losses) |"
    )
    lines.append(
        f"| **TechLeadChokeRate%** (`#1` Tech/Score yet lost EngineVic) | "
        f"`{sec_b['tech_lead_choke_rate_pct_of_games']:.1f}%` of games | "
        f"`{sec_b['tech_lead_choke_count']}/{sec_b['tech_lead_games_count']}` led games "
        f"(`{sec_b['tech_lead_choke_rate_pct_of_led']:.1f}%`) [{sec_b['tech_lead_choke_source']}] |"
    )
    lines.append(
        f"| **Median Victory Turn (NN Wins vs AI Wins)** | "
        f"`NN: {_fmt_num(sec_b['med_vic_turn_nn'])} vs AI: {_fmt_num(sec_b['med_vic_turn_ai'])}` | "
        f"All EngineVic med `{_fmt_num(sec_b['med_vic_turn_all_engine'])}` |"
    )
    lines.append(
        f"| **WinnerVictoryBreakdown (All)** | `{_fmt_vic_mix(sec_b['victory_breakdown_all'])}` | "
        f"NN Wins: `{_fmt_vic_mix(sec_b['victory_breakdown_nn_wins'])}` | "
        f"AI Wins: `{_fmt_vic_mix(sec_b['victory_breakdown_ai_wins'])}` |"
    )
    lines.append("")

    # ------------------------------------------------------------------
    # Section C: War, Expansion & Survival Autopsy
    # ------------------------------------------------------------------
    lines.append("## C. War, Expansion & Survival Autopsy")
    lines.append("")
    lines.append("| Metric | Value | Detail |")
    lines.append("| :--- | ---: | :--- |")
    lines.append(
        f"| **EarlySuicideWarRate%** (NN DoW `T<=90` `<0.5x` mil) | "
        f"`{_fmt_rate(sec_c['early_suicide_war_rate_pct_games'])}` of games | "
        f"`{sec_c['early_suicide_wars']}/{sec_c['early_nn_dows']}` early NN DoWs "
        f"(`{_fmt_rate(sec_c['early_suicide_war_rate_pct_dows'])}`) |"
    )
    lines.append(
        f"| **IdleArmyRate%** (`mil_units>=40` & `0` caps all game) | "
        f"`{_fmt_rate(sec_c['idle_army_rate_pct_turns'])}` of alive turns | "
        f"`{sec_c['idle_army_turns']}/{sec_c['alive_turns']}` turns; "
        f"`{sec_c['games_with_idle_army']}/{ov['n_csv_games']}` CSV games (`{_fmt_rate(sec_c['idle_army_games_pct'])}`) |"
    )
    lines.append(
        f"| **DeadlockedWarRate%** (`>=40t` war, `0` caps either side) | "
        f"`{_fmt_rate(sec_c['deadlocked_war_rate_pct_wars'])}` of NN wars | "
        f"`{sec_c['deadlocked_wars']}/{sec_c['nn_total_wars']}` wars; "
        f"`{sec_c['games_with_deadlocked_war']}/{ov['n_csv_games']}` games "
        f"(med dur `{_fmt_num(sec_c['deadlocked_war_med_duration'])}t`) |"
    )
    cf = sec_c["cap_fall_cause_all"]
    cfl = sec_c["cap_fall_cause_losses"]
    n_all = max(1, ov["n_games"])
    n_los = max(1, ov["n_losses"])
    lines.append(
        f"| **CapFallCause (All Games)** | "
        f"`Early:{100*cf['early_rush']/n_all:.1f}% / Mid:{100*cf['mid_collapse']/n_all:.1f}% / Late:{100*cf['late_collapse']/n_all:.1f}% / Surv:{100*cf['survived']/n_all:.1f}%` | "
        f"counts `E:{cf['early_rush']} M:{cf['mid_collapse']} L:{cf['late_collapse']} S:{cf['survived']}` |"
    )
    lines.append(
        f"| **CapFallCause (Losses Only)** | "
        f"`Early:{100*cfl['early_rush']/n_los:.1f}% / Mid:{100*cfl['mid_collapse']/n_los:.1f}% / Late:{100*cfl['late_collapse']/n_los:.1f}% / Surv:{100*cfl['survived']/n_los:.1f}%` | "
        f"Med CapFall `{_fmt_num(sec_c['med_cap_fall_turn'])}` / Med Elim `{_fmt_num(sec_c['med_elim_turn'])}` |"
    )
    lines.append("")

    # ------------------------------------------------------------------
    # Section E: Per-Cohort x Per-Arm Forensic Table
    # ------------------------------------------------------------------
    ca_rows = report["cohort_arm_table"]
    if ca_rows:
        lines.append("## E. Per-Cohort x Per-Arm Forensic Breakdown (Unpooled)")
        lines.append("")
        lines.append(
            "| Cohort | Arm | N | TrueVic% | ScoreVic% | Med VicT (NN/AI) | T100 Cit (NN/Opp) | T100 Wrk (NN/Opp) | "
            "T100 Prod (NN/Opp) | Wonders (NN/Opp) | Caps/Lost | Med CapFall (Fall%) | CapFall (E/M/L/S) | Loss Vic Mix |"
        )
        lines.append(
            "| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
        )
        for row in ca_rows:
            s = row["summary"]
            e = s["t100_econ"]
            sb_r = s["section_b_closing_wonder"]
            wc = s["section_c_war_survival"]
            vb = sb_r["victory_breakdown_ai_wins"]
            cf_r = wc["cap_fall_cause_all"]
            lines.append(
                f"| `{row['cohort']}` | `{row['arm']}` | {s['n_games']} | "
                f"{s['true_vic_pct']:.1f}% | {s['score_vic_pct']:.1f}% | "
                f"{_fmt_num(sb_r['med_vic_turn_nn'])}/{_fmt_num(sb_r['med_vic_turn_ai'])} | "
                f"{_fmt_num(e['c100_nn'])}/{_fmt_num(e['c100_opp'])} | "
                f"{_fmt_num(e['w100_nn'])}/{_fmt_num(e['w100_opp'])} | "
                f"{_fmt_num(e['p100_nn'])}/{_fmt_num(e['p100_opp'])} | "
                f"{_fmt_num(e['won_nn'])}/{_fmt_num(e['won_opp'])} | "
                f"{_fmt_num(e['nn_caps_mean'])}/{_fmt_num(e['nn_lost_mean'])} | "
                f"{_fmt_num(wc['med_cap_fall_turn'])} ({wc['cap_fell_pct']:.0f}%) | "
                f"{cf_r['early_rush']}/{cf_r['mid_collapse']}/{cf_r['late_collapse']}/{cf_r['survived']} | "
                f"{_fmt_vic_mix(vb)} |"
            )
        lines.append("")

        # If CSV forensics are present in cohort_arm_table, add deep CSV table per cohort x arm
        if any(r["summary"]["n_csv_games"] > 0 for r in ca_rows):
            lines.append("### Per-Cohort x Per-Arm Deep CSV Forensics")
            lines.append("")
            lines.append(
                "| Cohort | Arm | CSV_N | PopStall% | WastedHap | Imp/Pop | Wrk/City | "
                "ProdGap(T150/T200/End) | LateWond | WondHoard% | TechChoke% | EarlySuic% | IdleArmy% | DeadlockWar% |"
            )
            lines.append(
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            )
            for row in ca_rows:
                s = row["summary"]
                if s["n_csv_games"] == 0:
                    continue
                sa = s["section_a_growth_stall"]
                sb = s["section_b_closing_wonder"]
                sc = s["section_c_war_survival"]
                pg_r = sa["prod_gap_to_winner"]
                lines.append(
                    f"| `{row['cohort']}` | `{row['arm']}` | {s['n_csv_games']} | "
                    f"{_fmt_rate(sa['pop_stall_turns_pct_pooled'])} | {_fmt_num(sa['wasted_happiness_mean'])} | "
                    f"{_fmt_num(sa['improved_per_pop'], 2)} | {_fmt_num(sa['workers_per_city'], 2)} | "
                    f"{_fmt_num(pg_r['T150_all'], 2)}/{_fmt_num(pg_r['T200_all'], 2)}/{_fmt_num(pg_r['End_all'], 2)} | "
                    f"{_fmt_num(sb['late_wonders_built_mean'])} | "
                    f"{sb['wonder_hoard_rate_pct_of_space_losses']:.1f}% | "
                    f"{sb['tech_lead_choke_rate_pct_of_games']:.1f}% | "
                    f"{_fmt_rate(sc['early_suicide_war_rate_pct_games'])} | "
                    f"{_fmt_rate(sc['idle_army_rate_pct_turns'])} | "
                    f"{_fmt_rate(sc['deadlocked_war_rate_pct_wars'])} |"
                )
            lines.append("")

    # ------------------------------------------------------------------
    # Optional `--compare <armA> <armB>` Forensic Delta Table
    # ------------------------------------------------------------------
    comp = report.get("comparison")
    if comp and comp.get("cohorts"):
        lines.append(f"## Arm Forensic Comparison: `{comp['arm_b']}` minus `{comp['arm_a']}`")
        lines.append("")
        lines.append(
            "| Cohort | N (A/B) | dTrueVic% | dScoreVic% | dT100 Cit | dT100 Wrk | dT100 Prod | "
            "dWonders | dCaps | dLost | dCapFell% | dMedCapFall | Top Failure-Mode Shift |"
        )
        lines.append(
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
        )
        for c in comp["cohorts"]:
            top_shift = "-"
            if c["failure_deltas"]:
                f0 = c["failure_deltas"][0]
                top_shift = f"{f0['title']} ({f0['delta_pp']:+.1f}pp)"
            lines.append(
                f"| `{c['cohort']}` | {c['n_a']}/{c['n_b']} | "
                f"{c['true_vic_delta']:+.1f}% | {c['score_vic_delta']:+.1f}% | "
                f"{_fmt_num(c['c100_delta'], 2, True)} | {_fmt_num(c['w100_delta'], 2, True)} | "
                f"{_fmt_num(c['p100_delta'], 1, True)} | {_fmt_num(c['wonders_delta'], 1, True)} | "
                f"{_fmt_num(c['caps_delta'], 2, True)} | {_fmt_num(c['lost_delta'], 2, True)} | "
                f"{c['cap_fell_delta']:+.1f}% | {_fmt_num(c['med_cap_fall_delta'], 1, True)} | {top_shift} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Post-Game Gameplay Forensics & Strategic Failure Classifier for Civ 5 Neural AI."
    )
    p.add_argument(
        "--input",
        dest="inputs",
        action="append",
        default=[],
        help="Repeatable input path: game CSV dir (*_summary.csv / summary.csv), single *summary.csv, or eval .jsonl.",
    )
    p.add_argument(
        "positional_inputs",
        nargs="*",
        help="Optional positional input paths (equivalent to --input).",
    )
    p.add_argument(
        "--seat",
        type=int,
        default=None,
        help="NN player seat index (default: 0 for CSVs, or auto-detected from JSONL nn_mask / job.json).",
    )
    p.add_argument(
        "--cohort",
        type=str,
        default=None,
        help="Optional cohort/block substring filter.",
    )
    p.add_argument(
        "--compare",
        nargs=2,
        metavar=("ARM_A", "ARM_B"),
        default=None,
        help="Compare two arms (arm_name or arm_role) per cohort, reporting forensic deltas (ARM_B - ARM_A).",
    )
    p.add_argument(
        "--out-md",
        type=str,
        default=None,
        help="Optional output path for Markdown forensic report.",
    )
    p.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional output path for JSON forensic report.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress Markdown output to stdout (still writes --out-md / --out-json).",
    )
    return p


def run_forensics(
    inputs: Sequence[str | Path],
    *,
    seat: Optional[int] = None,
    cohort_filter: Optional[str] = None,
    compare: Optional[Tuple[str, str]] = None,
) -> Dict[str, Any]:
    """Programmatic entrypoint returning the full forensic report dictionary."""
    t0 = time.perf_counter()
    jsonl_paths, csv_bundles = discover_inputs(inputs)
    if not jsonl_paths and not csv_bundles:
        raise ValueError(f"No eval .jsonl or *summary.csv files found in inputs: {inputs}")

    default_seat = 0 if seat is None else int(seat)
    jsonl_games, skipped_missing = parse_jsonl_records(jsonl_paths, default_seat=default_seat)

    if jsonl_games:
        games, enriched = merge_csv_into_jsonl(
            jsonl_games,
            csv_bundles,
            default_seat=default_seat,
            explicit_seat=seat,
        )
    else:
        games = []
        enriched = 0
        for b in csv_bundles:
            cg = analyze_csv_bundle(b, default_seat=default_seat, explicit_seat=seat)
            if cg is not None:
                games.append(cg)

    if cohort_filter:
        cf_low = cohort_filter.strip().lower()
        games = [g for g in games if cf_low in g.cohort.lower()]

    elapsed = time.perf_counter() - t0
    return build_forensics_report(
        games,
        inputs=[str(x) for x in inputs],
        skipped_missing=skipped_missing,
        csv_enriched=enriched,
        compare=compare,
        elapsed_sec=elapsed,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    all_inputs = list(args.inputs or []) + list(args.positional_inputs or [])
    if not all_inputs:
        print("error: at least one --input <path> is required.", file=sys.stderr)
        return 2

    comp = (args.compare[0], args.compare[1]) if args.compare else None
    report = run_forensics(
        all_inputs,
        seat=args.seat,
        cohort_filter=args.cohort,
        compare=comp,
    )
    md = render_markdown_report(report)

    if args.out_md:
        p_md = Path(args.out_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(md, encoding="utf-8")

    if args.out_json:
        p_js = Path(args.out_json)
        p_js.parent.mkdir(parents=True, exist_ok=True)
        p_js.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not args.quiet:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
