#!/usr/bin/env python3
"""Permanent Council-Backed Civ V Gameplay Investigator (`scripts/fc_civ_investigator.py`).

Zero GPU budget! Periodically rotates across all 10 Civ V strategic/tactical domains,
reconstructs recent losses from `eval_games.jsonl` / `fast_screens` / `cf_causal_*`
against Strong Human Deity Quick-Speed benchmarks (T50/T100/T150/T200), maintains a
living Telemetry Blind-Spot Ledger, and convenes the 3-Model Agent Council (Codex +
Claude via stdin raw evidence packet + local structured Gemini synthesis) under three
explicit adversarial roles:
  1. [CIV5_STRATEGIST] — diagnoses earliest consequential mistake & human-Deity gap.
  2. [CAUSAL_SKEPTIC]  — attacks correlation-vs-causation, hunts confounders
                         (e.g. <=45T bkr, survivorship bias), demands cheap CPU CF test.
  3. [LENS_INVENTOR]   — identifies what current logs CANNOT see yet and proposes 1
                         new gameplay telemetry lens/metric to add next.

Outputs:
  - `runs/civ_investigator_latest.md` (atomic overwrite)
  - `runs/civ_investigator_ledger.jsonl` (append-only structured findings)
  - `runs/civ_investigator_state.json` (domain rotation cursor + living blind-spot ledger)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from fc_eval import classify_loss_cause
except ImportError:
    def classify_loss_cause(row: Mapping[str, Any]) -> str:  # type: ignore[misc]
        return str(row.get("loss_cause") or ("win" if row.get("official_win") else "unknown"))

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_MD = REPO_ROOT / "runs" / "civ_investigator_latest.md"
DEFAULT_LEDGER_JSONL = REPO_ROOT / "runs" / "civ_investigator_ledger.jsonl"
DEFAULT_STATE_JSON = REPO_ROOT / "runs" / "civ_investigator_state.json"

CIV5_DOMAINS: Tuple[Dict[str, str], ...] = (
    {
        "id": "military_tactics",
        "name": "Military Tactics",
        "focus": "Unit positioning, ranged vs melee focus-fire, terrain/river defense, embark safety, city siege",
    },
    {
        "id": "military_strategy",
        "name": "Military Strategy",
        "focus": "Early threat detection, defensive mobilization on King/Deity Pangaea, DoW timing, war termination",
    },
    {
        "id": "economy",
        "name": "Economy",
        "focus": "GPT solvency, trade route utilization, unit maintenance discipline, gold buying vs bankruptcy spirals",
    },
    {
        "id": "science",
        "name": "Science",
        "focus": "National College/Library/University/Public School/Lab pacing, GS bulbing, Rocketry/Apollo tech order",
    },
    {
        "id": "expansion",
        "name": "Expansion",
        "focus": "4-city Tradition/Liberty pacing, settler build timing, city-site quality, land vs naval map expansion",
    },
    {
        "id": "diplomacy",
        "name": "Diplomacy",
        "focus": "Peace treaty timing, avoiding multi-front wars, luxury trades, city-state quests & alliances",
    },
    {
        "id": "victory_execution",
        "name": "Victory Execution",
        "focus": "Apollo->SS parts->capital assembly->launch conversion, Domination/Culture/Diplo closing discipline",
    },
    {
        "id": "strategic_adaptation",
        "name": "Strategic Adaptation",
        "focus": "Map-script pivots (Pangaea vs Continents vs Archipelago) and difficulty scaling (Prince->King->Deity)",
    },
    {
        "id": "naval_warfare",
        "name": "Naval Warfare",
        "focus": "Coastal defense, cargo ship escort, embarked land-unit protection, Archipelago power projection",
    },
    {
        "id": "worker_efficiency",
        "name": "Worker Efficiency",
        "focus": "Worker count by T50/T100, luxury-first tile improvement order, chop/farm timing, road upkeep control",
    },
)

HUMAN_DEITY_QUICK_BENCHMARKS: Dict[str, Dict[str, float]] = {
    "t50": {"cities": 3.0, "pop": 10.0, "sci": 18.0, "happiness": 0.0, "workers": 2.0, "gpt": 0.0},
    "t100": {"cities": 4.0, "pop": 28.0, "sci": 85.0, "happiness": 0.0, "workers": 4.0, "techs": 25.0},
    "t150": {"cities": 4.0, "pop": 55.0, "sci": 260.0, "happiness": 0.0, "techs": 38.0},
    "t200": {"cities": 4.0, "pop": 75.0, "sci": 500.0, "techs": 56.0},
}

HUMAN_DEITY_QUICK_MILESTONE_BENCHMARKS: Dict[str, Dict[str, Any]] = {
    "first_expand_turn": {"target": 32.0, "direction": "le", "label": "1st Expand Turn"},
    "nc_turn": {"target": 70.0, "direction": "le", "label": "National College Turn"},
    "edu_turn": {"target": 85.0, "direction": "le", "label": "Education Turn"},
    "sci_theory_turn": {"target": 135.0, "direction": "le", "label": "Scientific Theory Turn"},
    "plastics_turn": {"target": 165.0, "direction": "le", "label": "Plastics Turn"},
    "rocketry_turn": {"target": 185.0, "direction": "le", "label": "Rocketry Turn"},
    "apollo_done_turn": {"target": 195.0, "direction": "le", "label": "Apollo Done Turn"},
    "combat_kd_ratio": {"target": 1.5, "direction": "ge", "label": "Combat K/D Ratio"},
}

XRAY_BLIND_SPOT_RESOLUTIONS: Dict[str, str] = {
    "tactical_combat_exchange_ratio": "RESOLVED by v25_3 X-Ray `unit_killed` telemetry (land/naval/embarked kills, losses, and K/D ratio).",
    "dow_initiator_attribution": "RESOLVED by v25_3 X-Ray `dow` hook (true declarer vs target).",
    "science_milestone_turns": "RESOLVED by v25_3 X-Ray `tech`/`building`/`project` telemetry (NC/Edu/SciTheory/Plastics/Rocketry/Apollo turns).",
}

DEFAULT_BLIND_SPOTS: Tuple[Dict[str, str], ...] = (
    {
        "lens_id": "turn_by_turn_city_queue",
        "domain": "expansion",
        "gap": "eval_games.jsonl lacks per-turn city production queues (settler/granary/NC/SS-part stalls are invisible between 50T snapshots).",
        "status": "OPEN",
    },
    {
        "lens_id": "tactical_combat_exchange_ratio",
        "domain": "military_tactics",
        "gap": "No per-battle damage/kill ratio, embarked land-unit deaths, or avoidable ranged-adjacent-step counts in eval_games.jsonl.",
        "status": "OPEN",
    },
    {
        "lens_id": "worker_idle_and_lux_hookup_turn",
        "domain": "worker_efficiency",
        "gap": "Snapshots count workers but do not record first luxury hookup turn or idle/unimproved worked-tile turns.",
        "status": "OPEN",
    },
    {
        "lens_id": "space_part_transit_and_assembly_delay",
        "domain": "victory_execution",
        "gap": "Missing turn delta from SS part completion to capital assembly (cannot separate unbuilt parts vs stranded/idle parts).",
        "status": "OPEN",
    },
    {
        "lens_id": "trade_route_and_plunder_ledger",
        "domain": "economy",
        "gap": "No count of unused trade route slots or barbarian/rival plunder events driving GPT deficits.",
        "status": "OPEN",
    },
)


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return path


def _load_state(state_path: Path) -> Dict[str, Any]:
    if state_path.exists():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "next_domain_idx": 0,
        "runs_completed": 0,
        "blind_spots": [dict(b) for b in DEFAULT_BLIND_SPOTS],
    }


def _save_state(state_path: Path, state: Dict[str, Any]) -> None:
    _atomic_write_text(state_path, json.dumps(state, indent=2) + "\n")


def select_domain(state: Dict[str, Any], domain_override: str = "") -> Tuple[Dict[str, str], int]:
    if domain_override:
        low = domain_override.strip().lower()
        for idx, d in enumerate(CIV5_DOMAINS):
            if d["id"] == low or d["name"].lower() == low:
                return d, idx
        raise ValueError(f"Unknown Civ5 domain {domain_override!r}; expected one of {[d['id'] for d in CIV5_DOMAINS]}")
    idx = int(state.get("next_domain_idx", 0) or 0) % len(CIV5_DOMAINS)
    return CIV5_DOMAINS[idx], idx


def _discover_recent_game_sources(repo_dir: Path, max_files: int = 4) -> List[Path]:
    runs_dir = repo_dir / "runs"
    if not runs_dir.is_dir():
        return []

    def _latest(patterns: Sequence[str], limit: int) -> List[Path]:
        cands: List[Tuple[float, Path]] = []
        seen: set[Path] = set()
        for pat in patterns:
            for p in runs_dir.glob(pat):
                if p.is_file() and p not in seen:
                    seen.add(p)
                    try:
                        cands.append((p.stat().st_mtime, p))
                    except OSError:
                        continue
        cands.sort(key=lambda item: item[0], reverse=True)
        return [p for _, p in cands[:limit]]

    # Always include full-snapshot eval_games.jsonl FIRST so T50/T100/T150/T200 trajectories are rich
    out: List[Path] = []
    for p in (
        _latest(("virgin_*/eval_games.jsonl", "eval_*/eval_games.jsonl"), 2)
        + _latest(("cf_causal_*/eval_games.jsonl", "cf_*/eval_games.jsonl"), 1)
        + _latest(("fast_screens/*/all_rows.jsonl",), 1)
    ):
        if p not in out:
            out.append(p)
    return out[:max_files]


def _normalize_game_row(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize both full `eval_games.jsonl` rows and compact `fast_screens/*/all_rows.jsonl` rows."""
    r = dict(raw)
    if "difficulty" not in r and "diff" in r:
        r["difficulty"] = r["diff"]
    if "official_win" not in r and "won" in r:
        r["official_win"] = bool(r["won"])
    if "non_time_win" not in r and "nt" in r:
        r["non_time_win"] = bool(r["nt"])
    if "bankrupt_turns" not in r and "bkr" in r:
        r["bankrupt_turns"] = int(r.get("bkr", 0) or 0)
    if "t100_cities" not in r and "t100_c" in r:
        r["t100_cities"] = r["t100_c"]
    if "victory_type" not in r and "vtype" in r:
        r["victory_type"] = r["vtype"]
    if "alive_end" not in r and "alive" in r:
        r["alive_end"] = bool(r["alive"])
    if "ss_parts_added" not in r and "ss_parts" in r:
        r["ss_parts_added"] = r["ss_parts"]
    # Never invent fake apollo_done_turn=250 or end_turn=120/330 when absent — keep None!
    if "apollo_done_turn" not in r:
        r["apollo_done_turn"] = None
    if "cp_leak" not in r and "leak" in r:
        r["cp_leak"] = r["leak"]
    if "end_turn" not in r:
        r["end_turn"] = None
    return r


def _read_jsonl_rows(path: Path, max_rows: int = 600) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return rows
    for raw in lines[:max_rows]:
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def diagnose_earliest_mistake(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Identify the earliest consequential mistake in a lost game vs Quick-speed human Deity benchmarks."""
    snaps = row.get("snapshots") if isinstance(row.get("snapshots"), Mapping) else {}
    t50 = snaps.get("t50") if isinstance(snaps.get("t50"), Mapping) else {}
    t100 = snaps.get("t100") if isinstance(snaps.get("t100"), Mapping) else {}
    t150 = snaps.get("t150") if isinstance(snaps.get("t150"), Mapping) else {}
    t200 = snaps.get("t200") if isinstance(snaps.get("t200"), Mapping) else {}

    def _f(d: Mapping[str, Any], *keys: str) -> Optional[float]:
        for k in keys:
            if d.get(k) is not None:
                try:
                    return float(d[k])
                except (TypeError, ValueError):
                    continue
        return None

    # Check chronologically: T50 -> T100 -> T150 -> T200 -> Terminal
    t50_hap = _f(t50, "happiness", "hap")
    if t50_hap is not None and t50_hap < 0.0:
        return {
            "turn": 50,
            "code": "T50_UNHAPPINESS_TRAP",
            "detail": f"T50 happiness={t50_hap:+.0f} (<0 benchmark), choking growth/combat before T100.",
        }
    t50_workers = _f(t50, "workers")
    if t50_workers is not None and t50_workers < 1.0:
        return {
            "turn": 50,
            "code": "T50_ZERO_WORKERS",
            "detail": "T50 workers=0 (benchmark >=2), leaving luxuries/tiles unimproved.",
        }
    t50_cities = _f(t50, "cities")
    if t50_cities is not None and t50_cities < 2.0:
        return {
            "turn": 50,
            "code": "T50_ONE_CITY_STALL",
            "detail": f"T50 cities={t50_cities:.0f} (benchmark >=3), missed opening settler wave.",
        }

    raw_end_turn = row.get("end_turn")
    end_turn: Optional[int] = int(raw_end_turn) if raw_end_turn is not None else None
    if (bool(row.get("cap_lost", False)) or not bool(t100.get("alive", True))) and (
        end_turn is not None and end_turn <= 120
    ):
        t50_mil = _f(t50, "military_units", "military")
        return {
            "turn": min(100, max(50, end_turn)),
            "code": "EARLY_MILITARY_COLLAPSE",
            "detail": f"Capital fell/eliminated by T{end_turn} (T50 mil={t50_mil}).",
        }

    t100_cities = _f(t100, "cities")
    if t100_cities is None and row.get("t100_cities") is not None:
        t100_cities = float(row["t100_cities"])
    if t100_cities is not None and t100_cities < 3.0:
        return {
            "turn": 100,
            "code": "T100_UNDEREXPANSION",
            "detail": f"T100 cities={t100_cities:.0f} (human Deity Quick benchmark >=4).",
        }
    t100_sci = _f(t100, "sci")
    if t100_sci is not None and t100_sci < 45.0:
        return {
            "turn": 100,
            "code": "T100_SCIENCE_DEFICIT",
            "detail": f"T100 sci={t100_sci:.0f} (benchmark >=85), missing Library/National College timing.",
        }
    t100_gpt = _f(t100, "gpt")
    if t100_gpt is not None and t100_gpt < -10.0:
        return {
            "turn": 100,
            "code": "T100_SOLVENCY_DEFICIT",
            "detail": f"T100 gpt={t100_gpt:+.1f} initiating mid-game bankruptcy drag.",
        }

    t150_sci = _f(t150, "sci")
    if t150_sci is not None and t150_sci < 130.0:
        return {
            "turn": 150,
            "code": "T150_UNIVERSITY_LAG",
            "detail": f"T150 sci={t150_sci:.0f} (benchmark >=260), University/Education timing missed.",
        }

    if row.get("apollo_done_turn") is not None and not bool(row.get("ss_launched", False)):
        end_s = f"T{end_turn}" if end_turn is not None else "game end"
        return {
            "turn": int(row["apollo_done_turn"]),
            "code": "POST_APOLLO_CONVERSION_STALL",
            "detail": (
                f"Apollo finished T{row['apollo_done_turn']} with ss_parts_added={row.get('ss_parts_added', 0)} "
                f"but failed to launch before {end_s}."
            ),
        }

    t200_sci = _f(t200, "sci")
    if t200_sci is None and row.get("t200_sci") is not None:
        t200_sci = float(row["t200_sci"])
    if t200_sci is not None and t200_sci < 250.0:
        return {
            "turn": 200,
            "code": "T200_LATE_SCIENCE_STALL",
            "detail": f"T200 sci={t200_sci:.0f} (benchmark >=500), Public School/Research Lab scaling missing.",
        }

    cause = classify_loss_cause(row)
    end_s = f"T{end_turn}" if end_turn is not None else "unknown turn"
    return {
        "turn": max(1, end_turn) if end_turn is not None else None,
        "code": f"TERMINAL_{cause.upper()}",
        "detail": f"Loss classified as {cause} at {end_s} (bkr={row.get('bankrupt_turns', 0)}T).",
    }


def _row_has_xray(row: Mapping[str, Any]) -> bool:
    if bool(row.get("xray_events_present", False)):
        return True
    for k in (
        "nc_turn", "edu_turn", "sci_theory_turn", "plastics_turn",
        "first_expand_turn", "gs_born_count", "seat_dows_received",
        "units_killed_land", "units_killed_naval", "units_killed_embarked",
        "units_lost_land", "units_lost_naval", "units_lost_embarked",
        "combat_kd_ratio",
    ):
        if row.get(k) is not None:
            return True
    return False


def resolve_xray_blind_spots(
    blind_spots: Sequence[Mapping[str, str]],
    loss_report: Mapping[str, Any],
) -> List[Dict[str, str]]:
    """Mark X-Ray-covered telemetry blind spots as RESOLVED when authoritative v25_3 X-Ray data is present."""
    xs = loss_report.get("xray_summary") if isinstance(loss_report.get("xray_summary"), Mapping) else {}
    xray_games = int(xs.get("xray_games", 0) or 0)
    combat_n = int((xs.get("combat_kd") or {}).get("n_games", 0) or 0)
    dow_n = int((xs.get("dow") or {}).get("n_games", 0) or 0)
    out: List[Dict[str, str]] = []
    for raw in blind_spots:
        b = dict(raw)
        lid = str(b.get("lens_id", "")).strip()
        if xray_games > 0 and lid in XRAY_BLIND_SPOT_RESOLUTIONS:
            if lid == "tactical_combat_exchange_ratio" and combat_n <= 0:
                out.append(b)
                continue
            if lid == "dow_initiator_attribution" and dow_n <= 0:
                out.append(b)
                continue
            b["status"] = "RESOLVED"
            b["resolution"] = XRAY_BLIND_SPOT_RESOLUTIONS[lid]
        out.append(b)
    return out


def reconstruct_recent_losses(
    repo_dir: Path,
    *,
    source_files: Optional[Sequence[Path]] = None,
    max_losses: int = 10,
) -> Dict[str, Any]:
    """Reconstruct recent challenger losses and T50/T100/T150/T200 benchmark gaps."""
    files = list(source_files) if source_files is not None else _discover_recent_game_sources(repo_dir)
    all_rows: List[Dict[str, Any]] = []
    used_sources: List[str] = []
    for p in files:
        rows = _read_jsonl_rows(p)
        if not rows:
            continue
        # Prefer challenger arm when paired rows are present
        cand_rows = [r for r in rows if str(r.get("arm", "challenger")) in ("challenger", "candidate", "")]
        picked = cand_rows if cand_rows else rows
        for r in picked:
            if r.get("rc", 0) == 0:
                r_copy = _normalize_game_row(r)
                r_copy["_source_file"] = str(p)
                all_rows.append(r_copy)
        used_sources.append(str(p))

    loss_rows = [r for r in all_rows if not bool(r.get("official_win", False))]
    cause_counts: collections.Counter[str] = collections.Counter()
    mistake_counts: collections.Counter[str] = collections.Counter()
    reconstructed: List[Dict[str, Any]] = []

    snap_metrics: Dict[str, Dict[str, List[float]]] = {
        tk: collections.defaultdict(list) for tk in ("t50", "t100", "t150", "t200")
    }

    for r in all_rows:
        snaps = r.get("snapshots") if isinstance(r.get("snapshots"), Mapping) else {}
        for tk in ("t50", "t100", "t150", "t200"):
            sd = snaps.get(tk) if isinstance(snaps.get(tk), Mapping) else {}
            for mk in ("cities", "pop", "sci", "happiness", "workers", "techs", "gpt"):
                val = sd.get(mk)
                if val is not None:
                    try:
                        snap_metrics[tk][mk].append(float(val))
                    except (TypeError, ValueError):
                        pass

    for r in loss_rows:
        cause = classify_loss_cause(r)
        cause_counts[cause] += 1
        em = diagnose_earliest_mistake(r)
        mistake_counts[em["code"]] += 1
        if len(reconstructed) < max_losses:
            snaps = r.get("snapshots") if isinstance(r.get("snapshots"), Mapping) else {}
            reconstructed.append({
                "difficulty": r.get("difficulty", "?"),
                "map": r.get("map", "?"),
                "seed": r.get("seed"),
                "end_turn": r.get("end_turn"),
                "loss_cause": cause,
                "earliest_mistake": em,
                "bankrupt_turns": r.get("bankrupt_turns", 0),
                "apollo_done_turn": r.get("apollo_done_turn"),
                "ss_parts_added": r.get("ss_parts_added", 0),
                "xray_events_present": _row_has_xray(r),
                "nc_turn": r.get("nc_turn"),
                "edu_turn": r.get("edu_turn"),
                "sci_theory_turn": r.get("sci_theory_turn"),
                "plastics_turn": r.get("plastics_turn"),
                "rocketry_turn": r.get("rocketry_turn"),
                "first_expand_turn": r.get("first_expand_turn"),
                "gs_born_count": r.get("gs_born_count"),
                "seat_dows_initiated": r.get("seat_dows_initiated"),
                "seat_dows_received": r.get("seat_dows_received"),
                "units_killed_land": r.get("units_killed_land"),
                "units_killed_naval": r.get("units_killed_naval"),
                "units_killed_embarked": r.get("units_killed_embarked"),
                "units_lost_land": r.get("units_lost_land"),
                "units_lost_naval": r.get("units_lost_naval"),
                "units_lost_embarked": r.get("units_lost_embarked"),
                "combat_kd_ratio": r.get("combat_kd_ratio"),
                "t50": snaps.get("t50", {}),
                "t100": snaps.get("t100", {}),
                "t150": snaps.get("t150", {}),
                "t200": snaps.get("t200", {}),
                "source": Path(str(r.get("_source_file", ""))).parent.name,
            })

    benchmark_deltas: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    for tk, bench in HUMAN_DEITY_QUICK_BENCHMARKS.items():
        benchmark_deltas[tk] = {}
        for mk, target in bench.items():
            vals = snap_metrics[tk].get(mk, [])
            mean_v = round(statistics.mean(vals), 2) if vals else None
            benchmark_deltas[tk][mk] = {
                "measured": mean_v,
                "human_deity_quick": target,
                "gap": round(mean_v - target, 2) if mean_v is not None else None,
            }

    # Authoritative v25_3 X-Ray telemetry summary (milestones, DoW attribution, combat K/D)
    xray_rows = [r for r in all_rows if _row_has_xray(r)]
    milestone_deltas: Dict[str, Dict[str, Any]] = {}
    for mk, spec in HUMAN_DEITY_QUICK_MILESTONE_BENCHMARKS.items():
        vals_m: List[float] = []
        for r in xray_rows:
            v = r.get(mk)
            if v is not None:
                try:
                    vals_m.append(float(v))
                except (TypeError, ValueError):
                    pass
        mean_m = round(statistics.mean(vals_m), 2) if vals_m else None
        target_m = float(spec["target"])
        milestone_deltas[mk] = {
            "label": spec["label"],
            "measured": mean_m,
            "achieved_n": len(vals_m),
            "total_xray_n": len(xray_rows),
            "human_deity_quick": target_m,
            "direction": spec["direction"],
            "gap": round(mean_m - target_m, 2) if mean_m is not None else None,
        }

    dow_init_vals = [int(r["seat_dows_initiated"]) for r in xray_rows if r.get("seat_dows_initiated") is not None]
    dow_recv_vals = [int(r["seat_dows_received"]) for r in xray_rows if r.get("seat_dows_received") is not None]
    gs_vals = [int(r["gs_born_count"]) for r in xray_rows if r.get("gs_born_count") is not None]
    kd_rows = [r for r in xray_rows if r.get("units_killed_land") is not None or r.get("combat_kd_ratio") is not None]
    kd_ratios = [float(r["combat_kd_ratio"]) for r in kd_rows if r.get("combat_kd_ratio") is not None]

    xray_summary: Dict[str, Any] = {
        "xray_games": len(xray_rows),
        "milestone_deltas": milestone_deltas,
        "dow": {
            "n_games": len(dow_recv_vals),
            "total_initiated": sum(dow_init_vals),
            "total_received": sum(dow_recv_vals),
            "mean_initiated": round(statistics.mean(dow_init_vals), 2) if dow_init_vals else None,
            "mean_received": round(statistics.mean(dow_recv_vals), 2) if dow_recv_vals else None,
        },
        "gs_born_mean": round(statistics.mean(gs_vals), 2) if gs_vals else None,
        "combat_kd": {
            "n_games": len(kd_rows),
            "mean_kd_ratio": round(statistics.mean(kd_ratios), 3) if kd_ratios else None,
            "units_killed_land": sum(int(r.get("units_killed_land") or 0) for r in kd_rows),
            "units_killed_naval": sum(int(r.get("units_killed_naval") or 0) for r in kd_rows),
            "units_killed_embarked": sum(int(r.get("units_killed_embarked") or 0) for r in kd_rows),
            "units_lost_land": sum(int(r.get("units_lost_land") or 0) for r in kd_rows),
            "units_lost_naval": sum(int(r.get("units_lost_naval") or 0) for r in kd_rows),
            "units_lost_embarked": sum(int(r.get("units_lost_embarked") or 0) for r in kd_rows),
        },
    }

    return {
        "sources": used_sources,
        "total_games": len(all_rows),
        "total_losses": len(loss_rows),
        "loss_cause_counts": dict(cause_counts.most_common()),
        "earliest_mistake_counts": dict(mistake_counts.most_common()),
        "benchmark_deltas": benchmark_deltas,
        "xray_summary": xray_summary,
        "sample_losses": reconstructed,
    }


def build_evidence_packet(
    domain: Mapping[str, str],
    loss_report: Mapping[str, Any],
    blind_spots: Sequence[Mapping[str, str]],
    *,
    ts_utc: str,
) -> str:
    """Build compact inline Raw Evidence Packet for the 3-Model Adversarial Civ V Council."""
    lines = [
        f"# Civ V Gameplay Investigator Raw Evidence Packet ({ts_utc})",
        f"- **Focus Domain:** `{domain['id']}` — {domain['name']} ({domain['focus']})",
        f"- **Data Sources:** `{len(loss_report.get('sources', []))}` file(s) | "
        f"Games=`{loss_report.get('total_games', 0)}` | Losses=`{loss_report.get('total_losses', 0)}`",
        f"- **Loss-Cause Histogram:** `{loss_report.get('loss_cause_counts', {})}`",
        f"- **Earliest-Mistake Histogram:** `{loss_report.get('earliest_mistake_counts', {})}`",
        "",
        "## Quick-Speed Trajectory vs Strong Human Deity Benchmarks",
        "| Turn | Metric | Measured Mean | Human Deity Quick | Gap |",
        "|---|---|---:|---:|---:|",
    ]
    for tk in ("t50", "t100", "t150", "t200"):
        for mk, stats_d in loss_report.get("benchmark_deltas", {}).get(tk, {}).items():
            meas = stats_d.get("measured")
            gap = stats_d.get("gap")
            meas_s = f"{meas:.2f}" if meas is not None else "n/a"
            gap_s = f"{gap:+.2f}" if gap is not None else "n/a"
            lines.append(f"| {tk.upper()} | `{mk}` | {meas_s} | {stats_d.get('human_deity_quick')} | {gap_s} |")

    xray_summary = loss_report.get("xray_summary") if isinstance(loss_report.get("xray_summary"), Mapping) else {}
    xray_games = int(xray_summary.get("xray_games", 0) or 0)
    if xray_games > 0:
        lines.extend([
            "",
            f"## Authoritative X-Ray Telemetry vs Strong Human Deity Quick Benchmarks ({xray_games} games)",
            "| Milestone / Metric | Measured Mean | Achieved | Human Deity Quick | Gap |",
            "|---|---:|---:|---:|---:|",
        ])
        for mk, md in (xray_summary.get("milestone_deltas") or {}).items():
            meas = md.get("measured")
            gap = md.get("gap")
            meas_s = f"{meas:.2f}" if meas is not None else "n/a"
            gap_s = f"{gap:+.2f}" if gap is not None else "n/a"
            target_s = f"{'<=' if md.get('direction') == 'le' else '>='}{md.get('human_deity_quick')}"
            lines.append(
                f"| `{mk}` | {meas_s} | {md.get('achieved_n', 0)}/{md.get('total_xray_n', xray_games)} | {target_s} | {gap_s} |"
            )
        dow_d = xray_summary.get("dow") or {}
        kd_d = xray_summary.get("combat_kd") or {}
        lines.append(
            f"- **True DoW Attribution (`dow`):** initiated={dow_d.get('total_initiated', 0)} "
            f"(mean={dow_d.get('mean_initiated')}) | received={dow_d.get('total_received', 0)} "
            f"(mean={dow_d.get('mean_received')}) | Great Scientists born mean={xray_summary.get('gs_born_mean')}"
        )
        lines.append(
            f"- **Combat K/D (`unit_killed`):** mean_kd={kd_d.get('mean_kd_ratio')} | "
            f"Land K/L={kd_d.get('units_killed_land', 0)}/{kd_d.get('units_lost_land', 0)} | "
            f"Naval K/L={kd_d.get('units_killed_naval', 0)}/{kd_d.get('units_lost_naval', 0)} | "
            f"Embarked K/L={kd_d.get('units_killed_embarked', 0)}/{kd_d.get('units_lost_embarked', 0)}"
        )

    lines.extend(["", "## Reconstructed Recent Losses (Earliest Consequential Mistake)"])
    sample_losses = loss_report.get("sample_losses", [])
    if sample_losses:
        for sl in sample_losses[:8]:
            em = sl.get("earliest_mistake", {})
            t50 = sl.get("t50") or {}
            t100 = sl.get("t100") or {}
            t200 = sl.get("t200") or {}
            end_lbl = f"T{sl.get('end_turn')}" if sl.get("end_turn") is not None else "n/a"
            em_turn_lbl = f"T{em.get('turn')}" if em.get("turn") is not None else "n/a"
            xray_seg = ""
            if sl.get("xray_events_present"):
                def _tl(v: Any) -> str:
                    return f"T{v}" if v is not None else "n/a"
                xray_seg = (
                    f" | XRay(NC={_tl(sl.get('nc_turn'))},Edu={_tl(sl.get('edu_turn'))},"
                    f"SciTh={_tl(sl.get('sci_theory_turn'))},Plast={_tl(sl.get('plastics_turn'))},"
                    f"DoW={sl.get('seat_dows_initiated')}i/{sl.get('seat_dows_received')}r,"
                    f"KD={sl.get('combat_kd_ratio')}"
                    f"[L:{sl.get('units_killed_land')}/{sl.get('units_lost_land')},"
                    f"N:{sl.get('units_killed_naval')}/{sl.get('units_lost_naval')},"
                    f"E:{sl.get('units_killed_embarked')}/{sl.get('units_lost_embarked')}])"
                )
            lines.append(
                f"- `{sl.get('difficulty')}/{sl.get('map')}/s{sl.get('seed')}` ({sl.get('source')}): "
                f"cause=`{sl.get('loss_cause')}` end={end_lbl} bkr={sl.get('bankrupt_turns')}T "
                f"apollo={sl.get('apollo_done_turn')} ss={sl.get('ss_parts_added')} | "
                f"T50(c={t50.get('cities')},hap={t50.get('happiness')},w={t50.get('workers')}) "
                f"T100(c={t100.get('cities')},sci={t100.get('sci')},gpt={t100.get('gpt')}) "
                f"T200(sci={t200.get('sci')}){xray_seg} | "
                f"**Earliest Mistake @ {em_turn_lbl}:** `{em.get('code')}` — {em.get('detail')}"
            )
    else:
        lines.append("- _(No loss rows found in recent eval_games.jsonl / fast_screens)_")

    eff_blind_spots = resolve_xray_blind_spots(blind_spots, loss_report)
    lines.extend(["", "## Living Telemetry Blind-Spot Ledger (Open Gaps)"])
    open_bs = [b for b in eff_blind_spots if str(b.get("status", "OPEN")).upper() == "OPEN"]
    resolved_bs = [b for b in eff_blind_spots if str(b.get("status", "OPEN")).upper() == "RESOLVED"]
    for b in open_bs[:8]:
        lines.append(f"- `{b.get('lens_id')}` [{b.get('domain')}]: {b.get('gap')}")
    if not open_bs:
        lines.append("- None")
    if resolved_bs:
        lines.extend(["", "### Resolved Telemetry Blind Spots (X-Ray Active)"])
        for b in resolved_bs[:8]:
            lines.append(f"- `{b.get('lens_id')}` [RESOLVED]: {b.get('resolution', b.get('gap'))}")
    return "\n".join(lines) + "\n"


def parse_investigator_roles(text: str) -> Dict[str, str]:
    """Parse single-line and multi-line [CIV5_STRATEGIST], [CAUSAL_SKEPTIC], and [LENS_INVENTOR] blocks."""
    found: Dict[str, List[str]] = {}
    if not text:
        return {}
    header_pat = re.compile(
        r"^\s*(?:[#>*•\-]+|\d+[.)])*\s*\*?\*?\[(CIV5_STRATEGIST|CAUSAL_SKEPTIC|LENS_INVENTOR)\]\*?\*?\s*[:\-–]?\s*(.*)$",
        re.IGNORECASE,
    )
    current_role: Optional[str] = None
    for raw in text.splitlines():
        stripped = raw.strip()
        m = header_pat.match(stripped)
        if m:
            current_role = m.group(1).upper()
            body = m.group(2).strip()
            found.setdefault(current_role, [])
            if body:
                found[current_role].append(body)
            continue
        if current_role is not None:
            if not stripped:
                continue
            if stripped.startswith("---") or stripped.startswith("## "):
                current_role = None
                continue
            found[current_role].append(stripped)
    return {role: " ".join(parts).strip() for role, parts in found.items() if parts}


def _synthesize_local_council(
    domain: Mapping[str, str],
    loss_report: Mapping[str, Any],
    blind_spots: Sequence[Mapping[str, str]],
) -> Dict[str, str]:
    """Deterministic structured local synthesis covering all 3 adversarial roles (also used in --dry-run)."""
    top_cause = next(iter(loss_report.get("loss_cause_counts", {}).items()), ("none", 0))
    top_mistake = next(iter(loss_report.get("earliest_mistake_counts", {}).items()), ("NONE", 0))
    t100_bench = loss_report.get("benchmark_deltas", {}).get("t100", {})
    t100_sci_gap = t100_bench.get("sci", {}).get("gap")
    t100_cit_gap = t100_bench.get("cities", {}).get("gap")

    domain_bs = next((b for b in blind_spots if b.get("domain") == domain["id"]), None)
    proposed_lens = (
        f"per_turn_{domain['id']}_telemetry"
        if domain_bs is None
        else f"{domain_bs['lens_id']}_v2"
    )
    proposed_gap = (
        f"Log structured per-turn {domain['name']} decisions/outcomes in eval_games.jsonl "
        f"(currently opaque between 50-turn snapshots)."
        if domain_bs is None
        else f"Instrument `{domain_bs['lens_id']}`: {domain_bs['gap']}"
    )

    return {
        "CIV5_STRATEGIST": (
            f"Domain `{domain['id']}` ({domain['name']}): dominant loss cause is `{top_cause[0]}` ({top_cause[1]} games), "
            f"earliest repeated mistake is `{top_mistake[0]}` ({top_mistake[1]} games). "
            f"Quick-speed T100 gaps vs human Deity: cities_gap={t100_cit_gap}, sci_gap={t100_sci_gap}. "
            f"Target the earliest pre-T100 divergence in {domain['focus'].lower()} rather than patching terminal symptoms."
        ),
        "CAUSAL_SKEPTIC": (
            f"Correlating `{top_cause[0]}` or `<=45T bkr` with losses risks survivorship bias (games that die early have fewer bankrupt turns, "
            f"and games surviving past T250 accumulate late-game GPT deficits). Before any GPU wave, run a paired CPU counterfactual replay "
            f"(`scripts/fc_eval.py --counterfactual-compare`) isolating `{top_mistake[0]}` on the exact losing seeds and require McNemar p<0.05."
        ),
        "LENS_INVENTOR": (
            f"PROPOSED_LENS `{proposed_lens}` ({domain['id']}): {proposed_gap}"
        ),
    }


def _invoke_peer_cli(
    peer: str,
    prompt_with_evidence: str,
    repo_dir: Path,
    timeout_sec: int = 120,
) -> Optional[str]:
    if peer == "codex":
        if not shutil.which("codex"):
            return None
        cmd = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-"]
        res = subprocess.run(
            cmd,
            input=prompt_with_evidence,
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return (res.stdout or "").strip() if res.returncode == 0 and (res.stdout or "").strip() else None
    if peer == "claude":
        if not shutil.which("claude"):
            return None
        cmd = ["claude", "--print", "--allowedTools", "Read,Glob,Grep", "--", prompt_with_evidence]
        res = subprocess.run(
            cmd,
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return (res.stdout or "").strip() if res.returncode == 0 and (res.stdout or "").strip() else None
    return None


def run_investigation(
    repo_dir: Path,
    *,
    domain_override: str = "",
    out_md_path: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
    state_path: Optional[Path] = None,
    source_files: Optional[Sequence[Path]] = None,
    dry_run: bool = False,
    timeout_sec: int = 120,
    peer_runner: Optional[Callable[[str, str, Path, int], Optional[str]]] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Run one complete zero-GPU Council-backed Civ V gameplay investigation."""
    now_ts = time.time() if now_ts is None else float(now_ts)
    ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts))

    eff_out_md = out_md_path if out_md_path is not None else (repo_dir / "runs" / "civ_investigator_latest.md")
    eff_ledger = ledger_path if ledger_path is not None else (repo_dir / "runs" / "civ_investigator_ledger.jsonl")
    eff_state = state_path if state_path is not None else (repo_dir / "runs" / "civ_investigator_state.json")

    state = _load_state(eff_state)
    blind_spots: List[Dict[str, str]] = list(state.get("blind_spots") or [dict(b) for b in DEFAULT_BLIND_SPOTS])
    domain, domain_idx = select_domain(state, domain_override=domain_override)

    loss_report = reconstruct_recent_losses(repo_dir, source_files=source_files)
    blind_spots = resolve_xray_blind_spots(blind_spots, loss_report)
    evidence_md = build_evidence_packet(domain, loss_report, blind_spots, ts_utc=ts_utc)

    council_prompt = (
        "You are part of the permanent 3-Model Adversarial Civ V Gameplay Investigator Council (zero GPU budget).\n"
        f"Focus Domain: {domain['id']} — {domain['name']} ({domain['focus']}).\n"
        "Respond with EXACTLY 3 concise, evidence-cited lines — one per mandatory adversarial role:\n"
        "- [CIV5_STRATEGIST]: Diagnose the earliest consequential Civ V mistake & human-Deity Quick-speed capability gap.\n"
        "- [CAUSAL_SKEPTIC]: Attack correlation-vs-causation, expose confounders (e.g., <=45T bkr, survivorship bias), and demand a specific cheap CPU counterfactual test.\n"
        "- [LENS_INVENTOR]: Identify what current logs CANNOT see yet and propose 1 concrete new gameplay lens/metric to add next (format: `PROPOSED_LENS <lens_id>: <what to log>`).\n\n"
        "---\n\n"
        + evidence_md
    )

    local_roles = _synthesize_local_council(domain, loss_report, blind_spots)
    peer_outputs: Dict[str, Dict[str, str]] = {"local_gemini_synthesis": local_roles}
    raw_peer_texts: Dict[str, str] = {}
    peer_errors: Dict[str, str] = {}

    if not dry_run:
        runner = peer_runner or _invoke_peer_cli

        def _call_one(peer_name: str) -> Tuple[str, Optional[str], Optional[str]]:
            try:
                out = runner(peer_name, council_prompt, repo_dir, timeout_sec)
                if not out:
                    return (peer_name, None, "empty_or_unavailable")
                return (peer_name, out, None)
            except Exception as exc:
                return (peer_name, None, f"{type(exc).__name__}: {exc}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(_call_one, p) for p in ("codex", "claude")]
            for fut in futs:
                peer, raw_txt, err = fut.result()
                if err is not None:
                    peer_errors[peer] = err
                    continue
                if raw_txt:
                    raw_peer_texts[peer] = raw_txt
                    parsed = parse_investigator_roles(raw_txt)
                    if parsed:
                        peer_outputs[peer] = parsed
                    else:
                        peer_errors[peer] = "unparseable_role_output"

    # Extract any newly invented lens into the living Telemetry Blind-Spot Ledger
    new_lenses: List[Dict[str, str]] = []
    existing_lens_ids = {str(b.get("lens_id", "")).strip() for b in blind_spots}
    for peer_name, roles in peer_outputs.items():
        lens_txt = str(roles.get("LENS_INVENTOR", "")).strip()
        if not lens_txt:
            continue
        m = re.search(r"PROPOSED_LENS\s+`?([a-zA-Z0-9_.-]+)`?\s*(?:\([^)]*\))?\s*[:\-–]?\s*(.+)", lens_txt)
        if m:
            lid = m.group(1).strip()
            gap_desc = m.group(2).strip()[:240]
        else:
            lid = f"{domain['id']}_lens_{int(now_ts) % 10000}"
            gap_desc = lens_txt[:240]
        if lid and lid not in existing_lens_ids:
            entry = {
                "lens_id": lid,
                "domain": domain["id"],
                "gap": gap_desc,
                "proposed_by": peer_name,
                "status": "OPEN",
            }
            blind_spots.append(entry)
            new_lenses.append(entry)
            existing_lens_ids.add(lid)

    # Render runs/civ_investigator_latest.md
    md_lines = [
        f"# Civ V Gameplay Investigator Report ({ts_utc})",
        f"- **Domain Rotation:** `{domain_idx + 1}/{len(CIV5_DOMAINS)}` — **`{domain['id']}` ({domain['name']})**",
        f"- **Mode:** `{'dry-run' if dry_run else 'live-3model-council'}` | Peers responded: `{sorted(peer_outputs.keys())}` | Peer failures: `{peer_errors}`",
        f"- **Evidence:** `{loss_report['total_games']}` games / `{loss_report['total_losses']}` losses across `{len(loss_report['sources'])}` source(s)",
        "",
        "## 3-Role Adversarial Council Verdicts",
    ]
    for peer_name, roles in peer_outputs.items():
        md_lines.append(f"### Perspective: `{peer_name}`")
        for rname in ("CIV5_STRATEGIST", "CAUSAL_SKEPTIC", "LENS_INVENTOR"):
            if rname in roles:
                md_lines.append(f"- **[{rname}]** {roles[rname]}")
        md_lines.append("")

    md_lines.append("## Raw Evidence Packet")
    md_lines.append(evidence_md.strip())
    md_lines.append("")
    md_lines.append(f"## Living Telemetry Blind-Spot Ledger ({len(blind_spots)} tracked)")
    for b in blind_spots[-12:]:
        md_lines.append(f"- `{b.get('lens_id')}` [{b.get('domain')}/{b.get('status', 'OPEN')}]: {b.get('gap')}")

    _atomic_write_text(eff_out_md, "\n".join(md_lines) + "\n")

    record = {
        "timestamp_utc": ts_utc,
        "ts": now_ts,
        "domain_id": domain["id"],
        "domain_name": domain["name"],
        "domain_index": domain_idx,
        "dry_run": bool(dry_run),
        "peers_responded": sorted(peer_outputs.keys()),
        "peer_errors": peer_errors,
        "total_games": loss_report["total_games"],
        "total_losses": loss_report["total_losses"],
        "loss_cause_counts": loss_report["loss_cause_counts"],
        "earliest_mistake_counts": loss_report["earliest_mistake_counts"],
        "roles": peer_outputs,
        "new_blind_spots_added": new_lenses,
        "report_md": str(eff_out_md),
    }
    eff_ledger.parent.mkdir(parents=True, exist_ok=True)
    with eff_ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

    # Advance domain rotation cursor (unless overridden) and persist blind spots
    state["next_domain_idx"] = (domain_idx + 1) % len(CIV5_DOMAINS) if not domain_override else state.get("next_domain_idx", 0)
    state["runs_completed"] = int(state.get("runs_completed", 0) or 0) + 1
    state["last_run_utc"] = ts_utc
    state["last_domain_id"] = domain["id"]
    state["blind_spots"] = blind_spots[-40:]
    _save_state(eff_state, state)

    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Permanent Council-Backed Civ V Gameplay Investigator (Zero GPU)")
    ap.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    ap.add_argument("--domain", default="", help="Optional Civ5 domain override (otherwise auto-rotates all 10)")
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=None)
    ap.add_argument("--state", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Skip external claude/codex CLIs; run deterministic local synthesis")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--json", dest="as_json", action="store_true")
    args = ap.parse_args(argv)

    rec = run_investigation(
        args.repo_dir,
        domain_override=args.domain,
        out_md_path=args.out_md,
        ledger_path=args.ledger,
        state_path=args.state,
        dry_run=args.dry_run,
        timeout_sec=args.timeout,
    )
    if args.as_json:
        print(json.dumps(rec, indent=2))
    else:
        print(
            f"[fc_civ_investigator] domain={rec['domain_id']} ({rec['domain_index']+1}/10) "
            f"losses={rec['total_losses']}/{rec['total_games']} peers={rec['peers_responded']} "
            f"new_lenses={len(rec['new_blind_spots_added'])} report={rec['report_md']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
