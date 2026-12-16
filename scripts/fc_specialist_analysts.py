#!/usr/bin/env python3
"""Four Lean Always-On Specialist Analysts (`scripts/fc_specialist_analysts.py`).

Zero extra daemons, $0 extra GCP, event-driven directly inside `fc_director_supervisor.py`'s
`run_cycle()` (and usable standalone via CLI). Zero-torch control-plane safe (stdlib + numpy).

Each of the 4 specialists uses a two-layer architecture:
  - Layer 1 — Deterministic Python Pre-Digester ($0, <5s, pure local reads, never crashes on
    missing files):
      1. `deity_playbook_macro`: T50/T100/T150/T200 macro curves & health alerts vs Quick-speed
         King->Deity targets (`cities`, `pop`, `sci`, `workers`, `wonders`, `bankrupt_turns`,
         `unhappy_turns`, `cap_lost_pct`, `apollo_to_ss_delivery_rate`, `embarked_loss_ratio`,
         `win_modes`), flagging Top-3 binding non-combat gaps.
      2. `subsystem_obs_action_scout`: Latest `batch.npz` + `metrics.json` action pick rates per
         subsystem `SUB 0..14`, `HOLD`/`WAIT` paralysis (`SUB_CITY_PURCHASE >90%`,
         `SUB_DIPLOMACY_PROACTIVE >90%`), wonder pick share, `sub_grad_norm_by_sub`,
         `n_active_subsystems`, low-sample/starved heads (e.g. `SUB_RELIGION`), and `engine_sha256`
         drift tracking.
      3. `search_teacher_curriculum`: Latest `phase1_summary.json` / `phase2/3` distill /
         `h10_summary.json` / `h10_ladder*/` / `stage1_tactical_ei*/` summaries checking
         exogenous-RNG vs policy-action variance, train-vs-holdout balance, `best_of_n` vs
         `ctrl_first_rollout` vs unmodified incumbent search-free lift, and `$/K-D` ROI ->
         verdict in `GO / DISTILL_CHECK / SHIFT_HORIZON / REJECT_TEACHER` (no arbitrary absolute
         K/D bars).
      4. `eval_control_budget_referee`: Inspects `EXPERIMENT_LEDGER.jsonl`, `scientific_registry.db`,
         `budget_state.json`, and active/finished/queued wave manifests for single-variable
         confounder discipline, pooled K/D vs ratio-mean integrity, paired McNemar / Wilson power,
         3-tier L1/L2/L3 promotion readiness, and compliance with the hard reserve floor.
  - Layer 2 — Bounded Event-Gated Read-Only LLM Pass (optional; reuses
    `fc_council_runner.default_council_agent_runner`, rotating `claude`/`codex`/`agy`):
      - Fires ONLY when a concrete trigger changes (new eval artifact, new `engine_sha256` / every
        2 waves, new search/ladder artifact, or new finished/queued wave), persisted via
        `runs/specialist_reports/specialist_state.json` so idle cycles cost $0.
      - Gracefully falls back to `status="deterministic_only"` if LLM runner fails or is disabled.
      - Writes atomic JSON dossiers to `runs/specialist_reports/<specialist>_latest.json` plus a
        compact digest for the Cloud Research Director and both Councils.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sqlite3
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fc_common as common  # noqa: E402
import fc_council_runner as council  # noqa: E402
from fc_lab_coord import read_jsonl, write_json_atomic, write_text_atomic  # noqa: E402

SPECIALIST_NAMES: Tuple[str, ...] = (
    "deity_playbook_macro",
    "subsystem_obs_action_scout",
    "search_teacher_curriculum",
    "eval_control_budget_referee",
)

ROTATING_PROVIDERS: Tuple[str, ...] = ("claude", "codex", "agy")

# Canonical C++ verb IDs (CivFullControlNet.h)
VERB_PROD_TRAIN = 4
VERB_PROD_CONSTRUCT = 5
VERB_PROD_CREATE = 6
VERB_PROD_MAINTAIN = 7
VERB_PURCHASE_HOLD = 12
VERB_CITY_COMBAT_HOLD = 16
VERB_CITY_COMBAT_FIRE = (17, 18, 19)
VERB_SW_WAIT = 39
VERB_UNIT_ATTACK = (44, 45, 46, 47)
VERB_DIPLO_WAIT_REJECT = 48
VERB_GP_SKIP = 56
VERB_UNIT_MOVE = 60
VERB_UNIT_HEAL_FORTIFY = (61, 62)
VERB_UNIT_SKIP = 63

# Quick-speed King -> Deity macro targets (pure empirical reference benchmarks, not hardcoded policy)
QUICK_SPEED_MACRO_TARGETS: Dict[str, Any] = {
    "t50": {"cities": 3.0, "pop": 12.0, "sci": 22.0, "workers": 2.0},
    "t100": {"cities": 4.0, "pop": 32.0, "sci": 95.0, "workers": 4.0},
    "t150": {"cities": 4.5, "pop": 60.0, "sci": 280.0, "wonders_max": 4.0},
    "t200": {"cities": 5.0, "pop": 85.0, "sci": 550.0, "wonders_max": 5.0},
    "health": {
        "bankrupt_turns_max": 8.0,
        "unhappy_turns_max": 15.0,
        "cap_lost_pct_max": 25.0,
        "ss_parts_per_apollo_min": 0.50,
        "embarked_loss_ratio_max": 0.12,
    },
}

# Lab Book §4 budget guardrails
BUDGET_TIERS_USD: Dict[str, float] = {
    "diagnostic_cap": 10.0,
    "tournament_cap": 25.0,
    "fullgame_transfer_cap": 50.0,
    "winning_method_reserve": 20.0,  # Owner unlocked former $262 reserve; enforce only $20 hard floor
    "hard_reserve_floor": 20.0,
}

# Hyperparameter keys monitored for single-variable confounder discipline
CONTROL_CONFIG_KEYS: Tuple[str, ...] = (
    "lr",
    "learning_rate",
    "siege_share",
    "scenario_share",
    "curriculum_share",
    "bptt_len",
    "kl_coef",
    "ent_coef",
    "entropy_coef",
    "clip_eps",
    "dual_anchor_sub12_coef",
    "diff_quota",
    "gamma",
    "gae_lambda",
    "batch_size",
)

_IGNORED_RUN_SUBDIRS = {"specialist_reports", "council_reports", "director_logs", "claims"}
# Engine hashes explicitly rejected by frozen-checkpoint certification (Bug #65: never let
# rejected binaries contaminate specialist digests or automatic routing).
_REJECTED_ENGINE_HASH_PREFIXES: Tuple[str, ...] = ("e4e97239e502",)


def _is_rejected_eval_path(path: Path) -> bool:
    """Return True if an eval_games.jsonl belongs to an invalidated or rejected-binary run."""
    parent = path.parent
    try:
        for child in parent.iterdir():
            if child.is_file() and child.name.upper().startswith("INVALID"):
                return True
    except OSError:
        pass
    try:
        checked = 0
        with path.open("r", encoding="utf-8", errors="replace") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, Mapping):
                    continue
                eh = str(row.get("engine_hash") or row.get("engine_sha256") or "").strip().lower()
                if eh and any(eh.startswith(pref) for pref in _REJECTED_ENGINE_HASH_PREFIXES):
                    return True
                checked += 1
                if checked >= 8:
                    break
    except OSError:
        return False
    return False


def _find_latest_certified_eval_files(runs_dir: Path) -> Tuple[List[Path], List[str]]:
    """Return (certified_eval_files, skipped_rejected_paths) newest-first."""
    candidates = _find_latest_matching(runs_dir, ("eval_games.jsonl", "**/eval_games.jsonl"))
    certified: List[Path] = []
    skipped: List[str] = []
    for p in candidates:
        if _is_rejected_eval_path(p):
            skipped.append(str(p))
        else:
            certified.append(p)
    return certified, skipped


# ============================================================================
# Pure-Stdlib Safe Helpers
# ============================================================================

def _safe_load_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _mean_opt(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(sum(vals)) / float(len(vals)), 3)


def _median_opt(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(statistics.median(vals)), 3)


def _file_sig(path: Optional[Path]) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        st = path.stat()
        return f"{path.name}:{int(st.st_mtime)}:{int(st.st_size)}"
    except OSError:
        return str(path.name)


def _hash_sig(parts: Sequence[str]) -> str:
    clean = [p for p in parts if p]
    if not clean:
        return ""
    raw = "|".join(clean)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _is_ignored_path(path: Path, runs_dir: Path) -> bool:
    try:
        rel = path.relative_to(runs_dir)
    except ValueError:
        return False
    return bool(rel.parts and rel.parts[0] in _IGNORED_RUN_SUBDIRS)


def _find_latest_matching(runs_dir: Path, patterns: Sequence[str]) -> List[Path]:
    if not runs_dir.is_dir():
        return []
    seen: Dict[Path, float] = {}
    for pat in patterns:
        try:
            for p in runs_dir.glob(pat):
                if p.is_file() and not _is_ignored_path(p, runs_dir):
                    try:
                        seen[p] = p.stat().st_mtime
                    except OSError:
                        continue
        except OSError:
            continue
    return [p for p, _ in sorted(seen.items(), key=lambda kv: (-kv[1], str(kv[0])))]


def _wilson_ci(successes: int, total: int, z: float = 1.959964) -> Tuple[Optional[float], Optional[float]]:
    if total <= 0:
        return None, None
    n = float(total)
    p = max(0.0, min(1.0, float(successes) / n))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant pairs (b, c) (Python 3.7+ safe)."""
    n = int(b) + int(c)
    if n <= 0:
        return 1.0
    k = min(int(b), int(c))
    log_half_n = n * math.log(0.5)
    lg_n1 = math.lgamma(n + 1)
    tail = 0.0
    for i in range(k + 1):
        log_p = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_p)
    return round(min(1.0, 2.0 * tail), 6)


def _select_primary_eval_cohort(
    all_valid_rows: Sequence[Mapping[str, Any]],
) -> Tuple[List[Mapping[str, Any]], str, Dict[str, int], int]:
    """Exclude 6-seat H2H mirror rows and isolate a single vs-AI arm for primary macro/K-D metrics (Bug #69)."""
    def _is_h2h_row(r: Mapping[str, Any]) -> bool:
        diff = str(r.get("difficulty") or "").strip().lower()
        arm = str(r.get("arm") or "").strip().lower()
        return diff == "h2h" or arm.startswith("h2h_")

    cohort_counts: Dict[str, int] = collections.Counter()
    for r in all_valid_rows:
        d_lbl = str(r.get("difficulty") or "unspecified").strip().lower() or "unspecified"
        a_lbl = str(r.get("arm") or "default").strip().lower() or "default"
        cohort_counts[f"{a_lbl}:{d_lbl}"] += 1

    non_h2h_rows = [r for r in all_valid_rows if not _is_h2h_row(r)]
    excluded_h2h_rows = len(all_valid_rows) - len(non_h2h_rows)
    if non_h2h_rows:
        arms_present = sorted({str(r.get("arm") or "").strip().lower() for r in non_h2h_rows if r.get("arm")})
        if len(arms_present) > 1 and "challenger" in arms_present:
            selected = [r for r in non_h2h_rows if str(r.get("arm") or "").strip().lower() == "challenger"]
            active_cohort = "challenger (non-h2h)"
        else:
            selected = non_h2h_rows
            active_cohort = f"{arms_present[0]} (non-h2h)" if len(arms_present) == 1 else "all_non_h2h"
    else:
        selected = list(all_valid_rows)
        active_cohort = "all_rows_fallback"
    return selected, active_cohort, dict(cohort_counts), excluded_h2h_rows


def _row_kills_losses(row: Mapping[str, Any]) -> Tuple[int, int]:
    # Match fc_eval._row_combat_kills_losses, including genuine zero-count games.
    if row.get("major_combat_kills") is not None or row.get("major_combat_losses") is not None:
        return (_safe_int(row.get("major_combat_kills"), 0),
                _safe_int(row.get("major_combat_losses"), 0))
    k = 0
    l = 0
    has_split = any(row.get(key) is not None for key in ("units_killed_land", "units_killed_naval", "units_killed_embarked",
                                                         "units_lost_land", "units_lost_naval", "units_lost_embarked"))
    if has_split:
        for key in ("units_killed_land", "units_killed_naval", "units_killed_embarked"):
            k += max(0, _safe_int(row.get(key), 0))
        for key in ("units_lost_land", "units_lost_naval", "units_lost_embarked"):
            l += max(0, _safe_int(row.get(key), 0))
        return k, l
    k = max(0, _safe_int(row.get("kills_total", row.get("major_combat_kills", 0)), 0))
    l = max(0, _safe_int(row.get("losses_total", row.get("major_combat_losses", 0)), 0))
    return k, l


# ============================================================================
# Specialist 1: Deity Playbook & Macro Economy Analyst
# ============================================================================

def digest_deity_playbook_macro(repo_dir: Path, runs_dir: Path) -> Dict[str, Any]:
    """Layer 1: Parse latest eval_games.jsonl / *_summary.json / h10_summary.json for macro curves."""
    eval_files, skipped_evals = _find_latest_certified_eval_files(runs_dir)
    summary_files = [
        p for p in _find_latest_matching(runs_dir, ("*_summary.json", "**/*_summary.json"))
        if p.name not in ("phase1_summary.json", "phase2_summary.json", "phase3_summary.json", "ladder_summary.json")
    ]
    h10_files = _find_latest_matching(runs_dir, ("h10_summary.json", "**/h10_summary.json"))

    latest_eval = eval_files[0] if eval_files else None
    latest_summary = next((p for p in summary_files if p.name != "h10_summary.json"), None)
    latest_h10 = h10_files[0] if h10_files else None

    rows = read_jsonl(latest_eval) if latest_eval else []
    all_valid_rows = [r for r in rows if _safe_int(r.get("rc"), 0) == 0]
    valid_rows, active_cohort, cohort_counts, excluded_h2h_rows = _select_primary_eval_cohort(all_valid_rows)
    diffs_in_active = sorted({str(r.get("difficulty") or "unspecified").strip().lower() for r in valid_rows})
    summary_data = _safe_load_json(latest_summary)
    h10_data = _safe_load_json(latest_h10)

    has_artifacts = bool(valid_rows or summary_data or h10_data)
    sig_parts = [_file_sig(latest_eval), _file_sig(latest_summary), _file_sig(latest_h10)]
    trigger_sig = _hash_sig(sig_parts) if has_artifacts else ""

    curves: Dict[str, Dict[str, Any]] = {}
    curves_all_seats: Dict[str, Dict[str, Any]] = {}
    for tk in ("t50", "t100", "t150", "t200"):
        bucket_alive: Dict[str, List[float]] = {m: [] for m in ("cities", "pop", "sci", "workers", "wonders")}
        bucket_all: Dict[str, List[float]] = {m: [] for m in ("cities", "pop", "sci", "workers", "wonders")}
        alive_count = 0
        total_snap_count = 0
        for r in valid_rows:
            snaps = r.get("snapshots") if isinstance(r.get("snapshots"), Mapping) else {}
            snap = snaps.get(tk) if isinstance(snaps.get(tk), Mapping) else {}
            # Bug #52 Fix: Filter out eliminated seats (alive == False or cities == 0) from primary
            # macro curves so dead seats are never averaged in as zeros; keep all_seats alongside.
            has_any_val = any(
                _safe_float(snap.get(m)) is not None or _safe_float(r.get(f"{tk}_{m}")) is not None
                for m in ("cities", "pop", "sci", "workers", "wonders")
            )
            if not has_any_val:
                continue
            total_snap_count += 1
            snap_alive = snap.get("alive")
            snap_cities = _safe_float(snap.get("cities"))
            if snap_cities is None:
                snap_cities = _safe_float(r.get(f"{tk}_cities"))
            is_alive_at_t = (snap_alive is not False) and (snap_alive != 0) and (
                snap_cities is None or snap_cities > 0.0
            )
            if is_alive_at_t:
                alive_count += 1
            for m in ("cities", "pop", "sci", "workers", "wonders"):
                val = _safe_float(snap.get(m))
                if val is None:
                    val = _safe_float(r.get(f"{tk}_{m}"))
                if val is not None:
                    bucket_all[m].append(val)
                    if is_alive_at_t:
                        bucket_alive[m].append(val)
        curves[tk] = {
            **{
                m: {"mean": _mean_opt(vals), "median": _median_opt(vals), "n": len(vals)}
                for m, vals in bucket_alive.items()
            },
            "alive_n": alive_count,
            "total_n": total_snap_count,
        }
        curves_all_seats[tk] = {
            m: {"mean": _mean_opt(vals), "median": _median_opt(vals), "n": len(vals)}
            for m, vals in bucket_all.items()
        }

    # Game-level health, Space funnel, embarked losses, win modes
    n_games = len(valid_rows)
    bankrupt_vals = [_safe_float(r.get("bankrupt_turns")) for r in valid_rows]
    bankrupt_clean = [v for v in bankrupt_vals if v is not None]
    unhappy_vals = [_safe_float(r.get("unhappy_turns")) for r in valid_rows]
    unhappy_clean = [v for v in unhappy_vals if v is not None]
    bankrupt_rates: List[float] = []
    unhappy_rates: List[float] = []
    for r in valid_rows:
        et = _safe_float(r.get("end_turn"))
        if et is not None and et > 0:
            bt = _safe_float(r.get("bankrupt_turns"))
            if bt is not None:
                bankrupt_rates.append(bt / et)
            ut = _safe_float(r.get("unhappy_turns"))
            if ut is not None:
                unhappy_rates.append(ut / et)

    cap_lost_cnt = sum(1 for r in valid_rows if bool(r.get("cap_lost")))
    cap_lost_pct = round(100.0 * cap_lost_cnt / n_games, 2) if n_games > 0 else None

    apollo_rows = [
        r for r in valid_rows
        if r.get("apollo_done_turn") is not None or bool(r.get("apollo_done"))
    ]
    apollo_games = len(apollo_rows)
    missing_parts = sum(r.get("ss_parts_added") is None for r in apollo_rows)
    conversion_known = apollo_games > 0 and not missing_parts
    ss_parts_total = sum(max(0, _safe_int(r.get("ss_parts_added"), 0)) for r in valid_rows)
    # 6 SS parts required per completed Apollo program
    apollo_to_ss_delivery_rate: Optional[float] = (
        round(float(ss_parts_total) / float(6 * apollo_games), 4) if conversion_known else None
    )
    ss_parts_per_apollo: Optional[float] = (
        round(float(ss_parts_total) / float(apollo_games), 3) if conversion_known else None
    )

    total_kills = 0
    total_losses = 0
    embarked_losses = 0
    for r in valid_rows:
        k_i, l_i = _row_kills_losses(r)
        total_kills += k_i
        total_losses += l_i
        embarked_losses += max(0, _safe_int(r.get("units_lost_embarked"), 0))

    pooled_kd = round(float(total_kills) / float(total_losses), 4) if total_losses > 0 else None
    embarked_loss_ratio = round(float(embarked_losses) / float(total_losses), 4) if total_losses > 0 else None

    win_modes: Dict[str, int] = collections.Counter()
    official_wins = 0
    non_time_wins = 0
    time_wins = 0
    rival_wins = 0
    cities_captured_vals: List[float] = []
    dows_initiated_vals: List[float] = []
    for r in valid_rows:
        if bool(r.get("official_win")):
            official_wins += 1
            vt = str(r.get("victory_type") or "unknown").strip().lower() or "unknown"
            win_modes[vt] += 1
            if bool(r.get("non_time_win")):
                non_time_wins += 1
            elif bool(r.get("time_win")):
                time_wins += 1
        elif bool(r.get("rival_win")):
            rival_wins += 1
        cc_v = _safe_float(r.get("cities_captured"))
        if cc_v is not None:
            cities_captured_vals.append(max(0.0, cc_v))
        dow_v = _safe_float(r.get("seat_dows_initiated"))
        if dow_v is None:
            dow_v = _safe_float(r.get("seat_dows"))
        if dow_v is not None:
            dows_initiated_vals.append(max(0.0, dow_v))

    space_win_modes = ("space", "science", "scientific", "victory_space_race")
    space_wins = sum(cnt for vt, cnt in win_modes.items() if vt in space_win_modes)
    non_space_wins = max(0, official_wins - space_wins)
    non_space_win_pct: Optional[float] = (
        round(100.0 * float(non_space_wins) / float(official_wins), 2)
        if official_wins > 0 else None
    )
    avg_cities_captured = _mean_opt(cities_captured_vals)
    avg_dows_initiated = _mean_opt(dows_initiated_vals)

    # Fallback enrichment from *_summary.json if eval_games.jsonl wasn't present
    if n_games == 0 and summary_data:
        if cap_lost_pct is None:
            v = _safe_float(summary_data.get("cap_lost_pct"))
            if v is None and _safe_float(summary_data.get("cap_lost_frac")) is not None:
                v = round(float(summary_data["cap_lost_frac"]) * 100.0, 2)
            cap_lost_pct = v
        if pooled_kd is None:
            pooled_kd = _safe_float(summary_data.get("pooled_kd") or summary_data.get("combat_kd"))

    h10_fg_digest: Dict[str, Any] = {}
    if isinstance(h10_data.get("fullgame_36"), Mapping):
        arms = h10_data["fullgame_36"].get("arms") or {}
        if isinstance(arms, Mapping):
            for arm_name, st in arms.items():
                if isinstance(st, Mapping):
                    h10_fg_digest[str(arm_name)] = {
                        "n": _safe_int(st.get("n"), 0),
                        "wins": _safe_int(st.get("wins"), 0),
                        "cap_lost_pct": _safe_float(st.get("cap_lost_pct")),
                        "pooled_kd": _safe_float(st.get("pooled_kd")),
                        "apollo_count": _safe_int(st.get("apollo_count"), 0),
                        "ss_parts_added": _safe_int(st.get("ss_parts_added"), 0),
                    }

    health: Dict[str, Any] = {
        "n_valid_games": n_games,
        "active_cohort": active_cohort,
        "difficulties": diffs_in_active,
        "cohort_counts": dict(cohort_counts),
        "excluded_h2h_rows": excluded_h2h_rows,
        "official_wins": official_wins,
        "official_win_pct": round(100.0 * official_wins / n_games, 2) if n_games > 0 else None,
        "non_time_wins": non_time_wins,
        "time_wins": time_wins,
        "rival_wins": rival_wins,
        "win_modes": dict(win_modes),
        "non_space_win_pct": non_space_win_pct,
        "avg_cities_captured": avg_cities_captured,
        "avg_dows_initiated": avg_dows_initiated,
        "bankrupt_turns_mean": _mean_opt(bankrupt_clean),
        "bankrupt_per_alive_turn": _mean_opt(bankrupt_rates),
        "bankrupt_15t_pct": (
            round(100.0 * sum(1 for v in bankrupt_clean if v >= 15.0) / len(bankrupt_clean), 1)
            if bankrupt_clean else None
        ),
        "unhappy_turns_mean": _mean_opt(unhappy_clean),
        "unhappy_per_alive_turn": _mean_opt(unhappy_rates),
        "cap_lost_pct": cap_lost_pct,
        "apollo_games": apollo_games,
        "apollo_missing_parts": missing_parts,
        "ss_parts_added": None if missing_parts else ss_parts_total,
        "ss_parts_per_apollo": ss_parts_per_apollo,
        "apollo_to_ss_delivery_rate": apollo_to_ss_delivery_rate,
        "pooled_kd": pooled_kd,
        "embarked_losses": embarked_losses,
        "total_unit_losses": total_losses,
        "embarked_loss_ratio": embarked_loss_ratio,
    }

    # Evaluate alerts vs Quick-speed King -> Deity targets
    alerts: List[Dict[str, Any]] = []

    def _add_gap_below(
        metric: str, obs: Optional[float], target: float, *, non_combat: bool, detail: str
    ) -> None:
        if obs is None or target <= 0:
            return
        if obs < target:
            gap = round((target - obs) / target, 4)
            sev = "HIGH" if gap >= 0.35 else ("MEDIUM" if gap >= 0.15 else "LOW")
            alerts.append({
                "metric": metric,
                "observed": obs,
                "target": target,
                "direction": "below_target",
                "gap_ratio": gap,
                "severity": sev,
                "non_combat": non_combat,
                "detail": detail,
            })

    def _add_gap_above(
        metric: str, obs: Optional[float], target_max: float, *, non_combat: bool, detail: str
    ) -> None:
        if obs is None or target_max <= 0:
            return
        if obs > target_max:
            gap = round((obs - target_max) / target_max, 4)
            sev = "HIGH" if gap >= 0.50 else ("MEDIUM" if gap >= 0.20 else "LOW")
            alerts.append({
                "metric": metric,
                "observed": obs,
                "target": target_max,
                "direction": "above_max",
                "gap_ratio": gap,
                "severity": sev,
                "non_combat": non_combat,
                "detail": detail,
            })

    for tk in ("t50", "t100", "t150", "t200"):
        t_cfg = QUICK_SPEED_MACRO_TARGETS[tk]
        for m in ("cities", "pop", "sci", "workers"):
            if m in t_cfg:
                obs = curves[tk][m]["mean"]
                _add_gap_below(
                    f"{tk}_{m}", obs, float(t_cfg[m]), non_combat=True,
                    detail=f"{tk.upper()} {m} mean={obs} vs Quick target>={t_cfg[m]}",
                )
        if "wonders_max" in t_cfg:
            obs_w = curves[tk]["wonders"]["mean"]
            _add_gap_above(
                f"{tk}_wonders", obs_w, float(t_cfg["wonders_max"]), non_combat=True,
                detail=f"{tk.upper()} wonders mean={obs_w} exceeds cap<={t_cfg['wonders_max']} (wonder-hoarding risk)",
            )

    h_tgt = QUICK_SPEED_MACRO_TARGETS["health"]
    _add_gap_above(
        "bankrupt_turns", health["bankrupt_turns_mean"], float(h_tgt["bankrupt_turns_max"]), non_combat=True,
        detail=f"Mean bankrupt_turns={health['bankrupt_turns_mean']}T exceeds <={h_tgt['bankrupt_turns_max']}T",
    )
    _add_gap_above(
        "unhappy_turns", health["unhappy_turns_mean"], float(h_tgt["unhappy_turns_max"]), non_combat=True,
        detail=f"Mean unhappy_turns={health['unhappy_turns_mean']}T exceeds <={h_tgt['unhappy_turns_max']}T",
    )
    # The routing threshold is measured in parts per Apollo. Keep the fraction
    # of a full six-part ship as a separate descriptive metric in health.
    _add_gap_below(
        "ss_parts_per_apollo", ss_parts_total / apollo_games if conversion_known else None,
        float(h_tgt["ss_parts_per_apollo_min"]), non_combat=True,
        detail=(
            f"SS parts per Apollo={ss_parts_per_apollo} "
            f"({ss_parts_total} parts across {apollo_games} Apollo games) vs >={h_tgt['ss_parts_per_apollo_min']}"
        ),
    )
    _add_gap_above(
        "cap_lost_pct", cap_lost_pct, float(h_tgt["cap_lost_pct_max"]), non_combat=False,
        detail=f"Capital loss={cap_lost_pct}% exceeds target<={h_tgt['cap_lost_pct_max']}%",
    )
    _add_gap_above(
        "embarked_loss_ratio", embarked_loss_ratio, float(h_tgt["embarked_loss_ratio_max"]), non_combat=False,
        detail=f"Embarked unit loss ratio={embarked_loss_ratio} ({embarked_losses}/{total_losses}) exceeds <={h_tgt['embarked_loss_ratio_max']}",
    )

    sev_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
    non_combat_alerts = sorted(
        [a for a in alerts if a["non_combat"]],
        key=lambda a: (-sev_rank.get(a["severity"], 0), -float(a["gap_ratio"]), a["metric"]),
    )
    top3_non_combat = non_combat_alerts[:3]

    return {
        "specialist": "deity_playbook_macro",
        "has_artifacts": has_artifacts,
        "trigger_sig": trigger_sig,
        "sources": {
            "latest_eval_games": str(latest_eval) if latest_eval else None,
            "latest_summary": str(latest_summary) if latest_summary else None,
            "latest_h10_summary": str(latest_h10) if latest_h10 else None,
        },
        "curves": curves,
        "curves_all_seats": curves_all_seats,
        "health": health,
        "h10_fullgame": h10_fg_digest,
        "alerts": alerts,
        "top3_binding_non_combat_gaps": top3_non_combat,
    }


# ============================================================================
# Specialist 2: Subsystem Observation & Action-Space Scout
# ============================================================================

def digest_subsystem_obs_action_scout(
    repo_dir: Path,
    runs_dir: Path,
    *,
    prev_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Layer 1: Inspect latest batch.npz + metrics.json action rates, paralysis, starvation & engine_sha256."""
    latest_batch = council.find_latest_training_batch(runs_dir)
    if latest_batch is None:
        any_batches = _find_latest_matching(runs_dir, ("batch.npz", "**/batch.npz"))
        latest_batch = any_batches[0] if any_batches else None

    metrics_path: Optional[Path] = None
    iteration = council.training_iteration_dir(latest_batch) if latest_batch else None
    if iteration is not None:
        if (iteration / "metrics.json").is_file():
            metrics_path = iteration / "metrics.json"
    else:
        m_cands = _find_latest_matching(runs_dir, ("online_rl/*/iter_*/metrics.json", "**/metrics.json"))
        metrics_path = m_cands[0] if m_cands else None

    # Track engine_sha256 & wave count across manifests
    manifests = _find_latest_matching(runs_dir, ("online_rl/*/manifest.json", "v*_*/rl_*/manifest.json"))
    unique_shas: List[str] = []
    current_engine_sha = ""
    completed_wave_count = 0
    for mp in manifests:
        m = _safe_load_json(mp)
        if not m:
            continue
        sha = str(m.get("engine_sha256") or "").strip()[:16]
        if sha:
            if (iteration is None and not current_engine_sha) or (iteration and mp.parent == iteration.parent):
                current_engine_sha = sha
            if sha not in unique_shas:
                unique_shas.append(sha)
        st = str(m.get("status") or "").strip().lower()
        if st in ("completed", "halted", "quarantined", "failed"):
            completed_wave_count += 1

    prev_sha = str((prev_state or {}).get("last_engine_sha256") or "").strip()[:16]
    engine_sha_changed = bool(current_engine_sha and prev_sha and current_engine_sha != prev_sha)
    if current_engine_sha and not prev_sha and len(unique_shas) >= 2:
        engine_sha_changed = True

    metrics_data = _safe_load_json(metrics_path)
    sub_grad_norm = metrics_data.get("sub_grad_norm_by_sub")
    if not isinstance(sub_grad_norm, Mapping):
        sub_grad_norm = {}

    per_sub: Dict[str, Dict[str, Any]] = {}
    paralysis_flags: List[Dict[str, Any]] = []
    starved_heads: List[Dict[str, Any]] = []
    alerts: List[Dict[str, Any]] = []
    n_rows = 0
    n_active_subsystems = 0
    wonder_stats: Dict[str, Any] = {
        "prod_decisions": 0,
        "world_wonder_offered": 0,
        "world_wonder_picked": 0,
        "world_wonder_pick_share": None,
        "world_wonder_offer_pick_rate": None,
        "space_offered": 0,
        "space_picked": 0,
        "space_pick_rate": None,
    }

    batch_ok = False
    batch_error = ""
    if latest_batch is not None and latest_batch.is_file():
        try:
            with np.load(latest_batch, allow_pickle=False) as z:
                keys = set(z.files)
                sub_arr = np.asarray(z["sub_id"], dtype=np.int64) if "sub_id" in keys else np.zeros((0,), dtype=np.int64)
                n_rows = int(sub_arr.shape[0])
                has_verbs = "cand_verb" in keys and "cand_mask" in keys
                cand_verb = np.asarray(z["cand_verb"], dtype=np.int64) if has_verbs else None
                cand_mask = np.asarray(z["cand_mask"], dtype=np.bool_) if has_verbs else None
                cand_feat = np.asarray(z["cand_feat"], dtype=np.float32) if "cand_feat" in keys else None
                chosen_idx: Optional[np.ndarray] = None
                for ck in ("chosen_idx", "action", "target"):
                    if ck in keys:
                        chosen_idx = np.asarray(z[ck], dtype=np.int64)
                        break

                batch_ok = n_rows > 0
                for sid in range(15):
                    sname = common.SUBSYSTEM_NAMES[sid]
                    idx = np.nonzero(sub_arr == sid)[0]
                    cnt = int(idx.size)
                    share = round(float(cnt) / float(n_rows), 5) if n_rows > 0 else 0.0
                    if cnt > 0:
                        n_active_subsystems += 1

                    sub_entry: Dict[str, Any] = {
                        "sub_id": sid,
                        "count": cnt,
                        "row_share": share,
                    }

                    if cnt > 0 and cand_verb is not None and cand_mask is not None and chosen_idx is not None:
                        k_max = int(cand_mask.shape[1])
                        ch = chosen_idx[idx]
                        valid_m = (ch >= 0) & (ch < k_max)
                        idx_v = idx[valid_m]
                        ch_v = ch[valid_m]
                        if idx_v.size > 0:
                            is_legal = cand_mask[idx_v, ch_v]
                            idx_v = idx_v[is_legal]
                            ch_v = ch_v[is_legal]
                        if idx_v.size > 0:
                            legal_k = cand_mask[idx_v].sum(axis=1)
                            nontriv = legal_k >= 2
                            idx_nt = idx_v[nontriv] if np.any(nontriv) else idx_v
                            ch_nt = ch_v[nontriv] if np.any(nontriv) else ch_v
                            chosen_verbs = cand_verb[idx_nt, ch_nt]
                            n_nt = int(idx_nt.size)
                            sub_entry["nontrivial_count"] = int(np.sum(nontriv))

                            u_v, u_c = np.unique(chosen_verbs, return_counts=True)
                            top_order = sorted(zip(u_v, u_c), key=lambda kv: -int(kv[1]))
                            sub_entry["top_verb_rates"] = {
                                f"verb_{int(v)}": round(float(c) / float(n_nt), 4) for v, c in top_order[:4]
                            }

                            if sid == common.SUB_CITY_PURCHASE:
                                hold_rate = round(float(np.mean(chosen_verbs == VERB_PURCHASE_HOLD)), 4)
                                sub_entry["hold_rate"] = hold_rate
                                # Repeated prompts (including plot buys) can hide regular spending.
                                if {"episode_id", "turn"} <= keys:
                                    episode = z["episode_id"]
                                    buys = idx_nt[np.isin(chosen_verbs, [13, 14])]
                                    pairs = np.column_stack((episode[buys], z["turn"][buys]))
                                    turns = np.unique(pairs, axis=0)
                                    _, counts = np.unique(turns[:, 0], return_counts=True)
                                    sub_entry.update(
                                        episodes_total=int(np.unique(episode).size),
                                        episodes_buy_unit_or_building=int(counts.size),
                                        episodes_buy_on_multiple_turns=int(np.sum(counts >= 2)),
                                    )
                                if n_nt >= 5 and hold_rate > 0.90:
                                    flag = {
                                        "subsystem": sname,
                                        "code": "PURCHASE_HOLD_PARALYSIS",
                                        "rate": hold_rate,
                                        "threshold": 0.90,
                                        "n": n_nt,
                                    }
                                    paralysis_flags.append(flag)
                                    alerts.append({"severity": "HIGH", **flag})
                            elif sid == common.SUB_DIPLOMACY_PROACTIVE:
                                wait_rate = round(float(np.mean(chosen_verbs == VERB_DIPLO_WAIT_REJECT)), 4)
                                sub_entry["wait_rate"] = wait_rate
                                if n_nt >= 5 and wait_rate > 0.90:
                                    flag = {
                                        "subsystem": sname,
                                        "code": "DIPLOMACY_WAIT_PARALYSIS",
                                        "rate": wait_rate,
                                        "threshold": 0.90,
                                        "n": n_nt,
                                    }
                                    paralysis_flags.append(flag)
                                    alerts.append({"severity": "HIGH", **flag})
                            elif sid == common.SUB_CITY_PRODUCTION and cand_feat is not None and cand_feat.shape[2] > 12:
                                cv_all = cand_verb[idx_v]
                                cm_all = cand_mask[idx_v]
                                cf12_all = cand_feat[idx_v, :, 12]
                                ch_verbs_all = cand_verb[idx_v, ch_v]
                                ch_f12_all = cand_feat[idx_v, ch_v, 12]

                                is_ww_cand = cm_all & (cv_all == VERB_PROD_CONSTRUCT) & (cf12_all > 0.75)
                                ww_offered = int(np.sum(np.any(is_ww_cand, axis=1)))
                                ww_picked = int(np.sum((ch_verbs_all == VERB_PROD_CONSTRUCT) & (ch_f12_all > 0.75)))

                                is_sp_cand = cm_all & np.isin(cv_all, (VERB_PROD_TRAIN, VERB_PROD_CREATE)) & (cf12_all > 0.75)
                                sp_offered = int(np.sum(np.any(is_sp_cand, axis=1)))
                                sp_picked = int(np.sum(np.isin(ch_verbs_all, (VERB_PROD_TRAIN, VERB_PROD_CREATE)) & (ch_f12_all > 0.75)))

                                ww_share = round(float(ww_picked) / float(idx_v.size), 4)
                                ww_off_rate = round(float(ww_picked) / float(ww_offered), 4) if ww_offered > 0 else None
                                sp_rate = round(float(sp_picked) / float(sp_offered), 4) if sp_offered > 0 else None
                                wonder_stats = {
                                    "prod_decisions": int(idx_v.size),
                                    "world_wonder_offered": ww_offered,
                                    "world_wonder_picked": ww_picked,
                                    "world_wonder_pick_share": ww_share,
                                    "world_wonder_offer_pick_rate": ww_off_rate,
                                    "space_offered": sp_offered,
                                    "space_picked": sp_picked,
                                    "space_pick_rate": sp_rate,
                                }
                                sub_entry["world_wonder_pick_share"] = ww_share
                                sub_entry["space_pick_rate"] = sp_rate
                                if idx_v.size >= 10 and ww_share > 0.25:
                                    alerts.append({
                                        "severity": "MEDIUM",
                                        "subsystem": sname,
                                        "code": "WONDER_HOARDING_PICK_SHARE",
                                        "rate": ww_share,
                                        "threshold": 0.25,
                                        "n": int(idx_v.size),
                                    })
                                if sp_offered >= 3 and sp_rate is not None and sp_rate < 0.25:
                                    alerts.append({
                                        "severity": "HIGH",
                                        "subsystem": sname,
                                        "code": "SPACE_APOLLO_LOW_PICK_RATE",
                                        "rate": sp_rate,
                                        "threshold": 0.25,
                                        "n": sp_offered,
                                    })
                            elif sid == common.SUB_CITY_COMBAT:
                                cv_all = cand_verb[idx_nt]
                                cm_all = cand_mask[idx_nt]
                                fire_legal = np.any(cm_all & np.isin(cv_all, VERB_CITY_COMBAT_FIRE), axis=1)
                                n_fl = int(np.sum(fire_legal))
                                if n_fl > 0:
                                    hold_fl = round(float(np.mean(chosen_verbs[fire_legal] == VERB_CITY_COMBAT_HOLD)), 4)
                                    sub_entry["hold_when_fire_legal_rate"] = hold_fl
                                    if n_fl >= 5 and hold_fl > 0.80:
                                        flag = {
                                            "subsystem": sname,
                                            "code": "CITY_COMBAT_HOLD_PARALYSIS",
                                            "rate": hold_fl,
                                            "threshold": 0.80,
                                            "n": n_fl,
                                        }
                                        paralysis_flags.append(flag)
                                        alerts.append({"severity": "HIGH", **flag})
                            elif sid == common.SUB_SETTLER_WORKER:
                                wait_rate = round(float(np.mean(chosen_verbs == VERB_SW_WAIT)), 4)
                                sub_entry["wait_rate"] = wait_rate
                                if n_nt >= 5 and wait_rate > 0.85:
                                    flag = {
                                        "subsystem": sname,
                                        "code": "SETTLER_WORKER_WAIT_PARALYSIS",
                                        "rate": wait_rate,
                                        "threshold": 0.85,
                                        "n": n_nt,
                                    }
                                    paralysis_flags.append(flag)
                                    alerts.append({"severity": "MEDIUM", **flag})
                            elif sid == common.SUB_UNIT_ORDER:
                                sub_entry["attack_rate"] = round(float(np.mean(np.isin(chosen_verbs, VERB_UNIT_ATTACK))), 4)
                                sub_entry["move_rate"] = round(float(np.mean(chosen_verbs == VERB_UNIT_MOVE)), 4)
                                sub_entry["heal_fortify_rate"] = round(float(np.mean(np.isin(chosen_verbs, VERB_UNIT_HEAL_FORTIFY))), 4)
                                sub_entry["skip_rate"] = round(float(np.mean(chosen_verbs == VERB_UNIT_SKIP)), 4)
                                if n_nt >= 10 and sub_entry["skip_rate"] > 0.60:
                                    flag = {
                                        "subsystem": sname,
                                        "code": "UNIT_ORDER_SKIP_PARALYSIS",
                                        "rate": sub_entry["skip_rate"],
                                        "threshold": 0.60,
                                        "n": n_nt,
                                    }
                                    paralysis_flags.append(flag)
                                    alerts.append({"severity": "HIGH", **flag})

                    # Attach gradient norm from metrics.json (accepts int-str key or subsystem name)
                    gn = _safe_float(sub_grad_norm.get(str(sid)))
                    if gn is None:
                        gn = _safe_float(sub_grad_norm.get(f"sub_{sid}"))
                    if gn is None:
                        gn = _safe_float(sub_grad_norm.get(sname))
                    if gn is not None:
                        sub_entry["grad_norm"] = gn

                    # Starved / low-sample head detection
                    starve_reasons: List[str] = []
                    if batch_ok and cnt == 0:
                        starve_reasons.append("zero_samples")
                    elif batch_ok and (cnt < 25 or share < 0.002):
                        starve_reasons.append(f"low_samples({cnt},{share*100:.2f}%)")
                    if gn is not None and gn < 1e-6:
                        starve_reasons.append(f"near_zero_grad({gn:.2e})")
                    if starve_reasons:
                        sh = {"sub_id": sid, "subsystem": sname, "count": cnt, "row_share": share, "grad_norm": gn, "reasons": starve_reasons}
                        starved_heads.append(sh)

                    per_sub[sname] = sub_entry
        except Exception as exc:
            batch_error = f"{type(exc).__name__}:{exc}"

    if engine_sha_changed:
        alerts.append({
            "severity": "MEDIUM",
            "code": "ENGINE_SHA256_CHANGED",
            "previous": prev_sha,
            "current": current_engine_sha,
        })

    has_artifacts = bool(batch_ok or metrics_data or manifests)
    wave_bucket_2 = completed_wave_count // 2
    if current_engine_sha or completed_wave_count > 0:
        # Event gate: fires on new engine_sha256 OR every 2 completed waves
        trigger_sig = _hash_sig([f"sha={current_engine_sha}", f"wave2={wave_bucket_2}"])
    elif batch_ok or metrics_data:
        trigger_sig = _hash_sig([_file_sig(latest_batch), _file_sig(metrics_path)])
    else:
        trigger_sig = ""

    return {
        "specialist": "subsystem_obs_action_scout",
        "has_artifacts": has_artifacts,
        "trigger_sig": trigger_sig,
        "sources": {
            "latest_batch_npz": str(latest_batch) if latest_batch else None,
            "latest_metrics_json": str(metrics_path) if metrics_path else None,
            "manifests_scanned": len(manifests),
        },
        "batch_ok": batch_ok,
        "batch_error": batch_error,
        "n_rows": n_rows,
        "n_active_subsystems": n_active_subsystems,
        "engine_tracking": {
            "current_engine_sha256": current_engine_sha,
            "previous_engine_sha256": prev_sha,
            "engine_sha_changed": engine_sha_changed,
            "unique_engine_shas": unique_shas[:8],
            "completed_wave_count": completed_wave_count,
            "wave_bucket_2": wave_bucket_2,
        },
        "metrics_telemetry": {
            "sub_grad_norm_by_sub": dict(sub_grad_norm),
            "mem_gru_grad_norm": _safe_float(metrics_data.get("mem_gru_grad_norm")),
            "val_max_sub_kl": _safe_float(metrics_data.get("val_max_sub_kl")),
        },
        "wonder_and_space_production": wonder_stats,
        "per_subsystem": per_sub,
        "paralysis_flags": paralysis_flags,
        "starved_heads": starved_heads,
        "alerts": alerts,
    }


# ============================================================================
# Specialist 3: Search, Teacher & Curriculum Analyst
# ============================================================================

def _extract_group_metric(grp: Mapping[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        v = _safe_float(grp.get(k))
        if v is not None:
            return v
    return None


def digest_search_teacher_curriculum(repo_dir: Path, runs_dir: Path) -> Dict[str, Any]:
    """Layer 1: Inspect phase1/phase2/phase3, h10_summary.json, and h10_ladder*/ artifacts."""
    p1_files = _find_latest_matching(
        runs_dir,
        ("stage1_tactical_ei*/**/phase1_summary.json", "**/phase1_summary.json"),
    )
    distill_files = _find_latest_matching(
        runs_dir,
        (
            "stage1_tactical_ei*/**/phase3_summary.json",
            "stage1_tactical_ei*/**/phase2_summary.json",
            "stage1_tactical_ei*/**/distill_summary.json",
            "**/phase3_summary.json",
            "**/phase2_summary.json",
            "**/distill_summary.json",
        ),
    )
    h10_files = _find_latest_matching(runs_dir, ("h10*/**/h10_summary.json", "**/h10_summary.json"))
    ladder_files = _find_latest_matching(
        runs_dir,
        ("h10_ladder*/**/ladder_summary.json", "**/ladder_summary.json"),
    )

    p1_path = p1_files[0] if p1_files else None
    distill_path = distill_files[0] if distill_files else None
    h10_path = h10_files[0] if h10_files else None
    ladder_path = ladder_files[0] if ladder_files else None

    p1 = _safe_load_json(p1_path)
    distill = _safe_load_json(distill_path)
    h10 = _safe_load_json(h10_path)
    ladder = _safe_load_json(ladder_path)

    has_artifacts = bool(p1 or distill or h10 or ladder)
    trigger_sig = (
        _hash_sig([_file_sig(p1_path), _file_sig(distill_path), _file_sig(h10_path), _file_sig(ladder_path)])
        if has_artifacts else ""
    )

    alerts: List[Dict[str, Any]] = []

    # 1. Exogenous-RNG vs policy-action variance (Phase 1 search)
    psf = p1.get("per_save_survival_frac") if isinstance(p1.get("per_save_survival_frac"), Mapping) else {}
    n_saves = _safe_int(psf.get("n_saves"), 0)
    always_lost = _safe_int(psf.get("always_lost"), 0)
    always_surv = _safe_int(psf.get("always_survived"), 0)
    mixed = _safe_int(psf.get("mixed"), 0)
    mixed_frac = round(float(mixed) / float(n_saves), 4) if n_saves > 0 else None
    always_lost_frac = round(float(always_lost) / float(n_saves), 4) if n_saves > 0 else None

    tr_g = p1.get("train_greedy") if isinstance(p1.get("train_greedy"), Mapping) else {}
    tr_s = p1.get("train_search_all_mean") if isinstance(p1.get("train_search_all_mean"), Mapping) else {}
    tr_b = p1.get("train_best_of_n") if isinstance(p1.get("train_best_of_n"), Mapping) else {}
    te_g = p1.get("test_greedy") if isinstance(p1.get("test_greedy"), Mapping) else {}

    tr_g_cap = _extract_group_metric(tr_g, "cap_lost_pct")
    tr_s_cap = _extract_group_metric(tr_s, "cap_lost_pct")
    tr_b_cap = _extract_group_metric(tr_b, "cap_lost_pct")
    te_g_cap = _extract_group_metric(te_g, "cap_lost_pct")

    tr_g_kd = _extract_group_metric(tr_g, "pooled_kd", "combat_kd")
    tr_s_kd = _extract_group_metric(tr_s, "pooled_kd", "combat_kd")
    tr_b_kd = _extract_group_metric(tr_b, "pooled_kd", "combat_kd")

    stoch_worse_than_greedy = bool(
        (tr_s_kd is not None and tr_g_kd is not None and tr_s_kd < tr_g_kd)
        or (tr_s_cap is not None and tr_g_cap is not None and tr_s_cap > tr_g_cap)
    )
    all_or_nothing_dominant = bool(mixed_frac is not None and mixed_frac < 0.45)

    if stoch_worse_than_greedy:
        alerts.append({
            "severity": "MEDIUM",
            "code": "STOCHASTIC_SAMPLING_WORSE_THAN_GREEDY",
            "detail": f"search_mean kd={tr_s_kd} cap={tr_s_cap}% vs greedy kd={tr_g_kd} cap={tr_g_cap}% (selection-bias risk; verify via ctrl_first_rollout)",
        })
    if all_or_nothing_dominant:
        alerts.append({
            "severity": "HIGH",
            "code": "LOW_MIXED_SAVE_SHARE",
            "detail": f"Only {mixed}/{n_saves} ({round((mixed_frac or 0.0)*100, 1)}%) saves mixed; {always_lost} always_lost, {always_surv} always_survived",
        })

    variance_check = {
        "n_saves": n_saves,
        "always_lost": always_lost,
        "always_survived": always_surv,
        "mixed": mixed,
        "mixed_frac": mixed_frac,
        "always_lost_frac": always_lost_frac,
        "greedy_cap_lost_pct": tr_g_cap,
        "search_mean_cap_lost_pct": tr_s_cap,
        "best_of_n_cap_lost_pct": tr_b_cap,
        "greedy_kd": tr_g_kd,
        "search_mean_kd": tr_s_kd,
        "best_of_n_kd": tr_b_kd,
        "best_of_n_kd_lift": round(tr_b_kd - tr_g_kd, 4) if (tr_b_kd is not None and tr_g_kd is not None) else None,
        "stochastic_worse_than_greedy": stoch_worse_than_greedy,
        "all_or_nothing_dominant": all_or_nothing_dominant,
    }

    # 2. Train vs Holdout difficulty balance
    cap_gap_pp = round(abs(tr_g_cap - te_g_cap), 2) if (tr_g_cap is not None and te_g_cap is not None) else None
    if cap_gap_pp is None and isinstance(h10.get("siege_72"), Mapping):
        s72 = h10["siege_72"]
        tr50 = ((s72.get("train_50") or {}).get("arms") or {}).get("w7_greedy") or {}
        te22 = ((s72.get("test_22") or {}).get("arms") or {}).get("w7_greedy") or {}
        tr_g_cap = _extract_group_metric(tr50, "cap_lost_pct")
        te_g_cap = _extract_group_metric(te22, "cap_lost_pct")
        if tr_g_cap is not None and te_g_cap is not None:
            cap_gap_pp = round(abs(tr_g_cap - te_g_cap), 2)
    split_imbalanced = bool(cap_gap_pp is not None and cap_gap_pp >= 10.0)
    if split_imbalanced:
        alerts.append({
            "severity": "MEDIUM",
            "code": "TRAIN_HOLDOUT_DIFFICULTY_IMBALANCE",
            "detail": f"train greedy cap_lost={tr_g_cap}% vs test greedy cap_lost={te_g_cap}% (gap={cap_gap_pp}pp >= 10pp)",
        })
    train_vs_holdout = {
        "train_greedy_cap_lost_pct": tr_g_cap,
        "test_greedy_cap_lost_pct": te_g_cap,
        "cap_lost_gap_pp": cap_gap_pp,
        "imbalanced": split_imbalanced,
    }

    # 3. Search-free distillation transfer check: best_of_n vs ctrl_first_rollout vs unmodified incumbent
    # Supports flexible schema: top-level `held_out` / `test` / `arms` mapping arm_name -> metrics
    arm_map: Dict[str, Mapping[str, Any]] = {}
    for container_key in ("held_out", "test", "test_22", "arms"):
        sub = distill.get(container_key)
        if isinstance(sub, Mapping):
            for k, v in sub.items():
                if isinstance(v, Mapping):
                    arm_map[str(k)] = v
    if not arm_map and distill:
        for k, v in distill.items():
            if isinstance(v, Mapping) and any(mk in v for mk in ("pooled_kd", "combat_kd", "cap_lost_pct")):
                arm_map[str(k)] = v

    def _pick_arm(names: Sequence[str]) -> Optional[Mapping[str, Any]]:
        for nm in names:
            if nm in arm_map:
                return arm_map[nm]
        return None

    arm_best = _pick_arm(("best_of_n", "best_of_n_kl", "ei_kl_anchored", "ei_overfit_pure", "tact_teacher"))
    arm_ctrl = _pick_arm(("ctrl_first_rollout", "ctrl", "selection_free_ctrl"))
    arm_inc = _pick_arm(("incumbent", "w7pi05", "w7_greedy", "baseline"))

    distill_evaluated = arm_best is not None and (arm_ctrl is not None or arm_inc is not None)
    best_kd = _extract_group_metric(arm_best, "pooled_kd", "combat_kd") if arm_best else None
    ctrl_kd = _extract_group_metric(arm_ctrl, "pooled_kd", "combat_kd") if arm_ctrl else None
    inc_kd = _extract_group_metric(arm_inc, "pooled_kd", "combat_kd") if arm_inc else None

    best_cap = _extract_group_metric(arm_best, "cap_lost_pct") if arm_best else None
    ctrl_cap = _extract_group_metric(arm_ctrl, "cap_lost_pct") if arm_ctrl else None
    inc_cap = _extract_group_metric(arm_inc, "cap_lost_pct") if arm_inc else None

    best_ss = _extract_group_metric(arm_best, "ss_parts_added") if arm_best else None
    inc_ss = _extract_group_metric(arm_inc, "ss_parts_added") if arm_inc else None
    space_regression = bool(
        best_ss is not None and inc_ss is not None and inc_ss >= 3.0 and best_ss <= 0.5 * inc_ss
    )

    best_vs_ctrl_kd = round(best_kd - ctrl_kd, 4) if (best_kd is not None and ctrl_kd is not None) else None
    best_vs_inc_kd = round(best_kd - inc_kd, 4) if (best_kd is not None and inc_kd is not None) else None
    best_vs_ctrl_cap_pp = round(ctrl_cap - best_cap, 2) if (best_cap is not None and ctrl_cap is not None) else None
    best_vs_inc_cap_pp = round(inc_cap - best_cap, 2) if (best_cap is not None and inc_cap is not None) else None

    distill_beats_ctrl = bool(
        (best_vs_ctrl_kd is not None and best_vs_ctrl_kd >= 0.03)
        or (best_vs_ctrl_cap_pp is not None and best_vs_ctrl_cap_pp >= 3.0)
    )
    distill_beats_inc = bool(
        (best_vs_inc_kd is not None and best_vs_inc_kd >= 0.03)
        or (best_vs_inc_cap_pp is not None and best_vs_inc_cap_pp >= 3.0)
    )
    if distill_evaluated and space_regression:
        alerts.append({
            "severity": "HIGH",
            "code": "DISTILLATION_SPACE_FUNNEL_REGRESSION",
            "detail": f"Distilled arm ss_parts_added={best_ss} vs incumbent={inc_ss}",
        })

    distillation_check = {
        "evaluated": distill_evaluated,
        "best_of_n_kd": best_kd,
        "ctrl_first_rollout_kd": ctrl_kd,
        "incumbent_kd": inc_kd,
        "best_vs_ctrl_kd_delta": best_vs_ctrl_kd,
        "best_vs_incumbent_kd_delta": best_vs_inc_kd,
        "best_vs_ctrl_cap_saved_pp": best_vs_ctrl_cap_pp,
        "best_vs_incumbent_cap_saved_pp": best_vs_inc_cap_pp,
        "space_regression": space_regression,
    }

    # 4. H10 Teacher Upper Bound (tact_sub vs w7_greedy vs builtin_ai)
    h10_teacher: Dict[str, Any] = {}
    h10_positive_kd_lift = False
    if h10:
        fg_arms = (h10.get("fullgame_36") or {}).get("arms") or {}
        sg_arms = ((h10.get("siege_72") or {}).get("all_72") or {}).get("arms") or {}
        fg_w7 = fg_arms.get("w7_greedy") or {}
        fg_ts = fg_arms.get("tact_sub") or {}
        sg_w7 = sg_arms.get("w7_greedy") or {}
        sg_ts = sg_arms.get("tact_sub") or {}
        fg_kd_delta = None
        if _extract_group_metric(fg_ts, "pooled_kd") is not None and _extract_group_metric(fg_w7, "pooled_kd") is not None:
            fg_kd_delta = round(float(fg_ts["pooled_kd"]) - float(fg_w7["pooled_kd"]), 4)
        sg_kd_delta = None
        if _extract_group_metric(sg_ts, "pooled_kd") is not None and _extract_group_metric(sg_w7, "pooled_kd") is not None:
            sg_kd_delta = round(float(sg_ts["pooled_kd"]) - float(sg_w7["pooled_kd"]), 4)
        h10_positive_kd_lift = bool(
            (fg_kd_delta is not None and fg_kd_delta >= 0.05)
            or (sg_kd_delta is not None and sg_kd_delta >= 0.05)
        )
        h10_teacher = {
            "teacher_recs_total": _safe_int(h10.get("teacher_recs_total"), 0),
            "fullgame_tact_sub_kd_delta": fg_kd_delta,
            "siege_tact_sub_kd_delta": sg_kd_delta,
            "fullgame_w7_ss_parts": _safe_int(fg_w7.get("ss_parts_added"), 0),
            "fullgame_tact_sub_ss_parts": _safe_int(fg_ts.get("ss_parts_added"), 0),
        }

    # 5. Multi-horizon causal ladder analysis
    horizons_out: Dict[str, Dict[str, Any]] = {}
    peak_mixed_horizon: Optional[str] = None
    peak_mixed_pct = -1.0
    peak_lift_horizon: Optional[str] = None
    peak_lift_pp = -999.0
    if isinstance(ladder.get("horizons"), Mapping):
        for h_key, hv in ladder["horizons"].items():
            if not isinstance(hv, Mapping):
                continue
            ms = hv.get("w7_stoch_mixed_stats") or {}
            mpct = _safe_float(ms.get("mixed_pct"))
            w7_cap = _extract_group_metric(hv.get("w7_greedy") or {}, "cap_lost_pct")
            ts_cap = _extract_group_metric(hv.get("tact_sub") or {}, "cap_lost_pct")
            best_cap_h = _extract_group_metric(hv.get("w7_stoch_best") or {}, "cap_lost_pct")
            ts_lift = round(w7_cap - ts_cap, 2) if (w7_cap is not None and ts_cap is not None) else None
            best_lift = round(w7_cap - best_cap_h, 2) if (w7_cap is not None and best_cap_h is not None) else None
            horizons_out[str(h_key)] = {
                "n_saves": _safe_int(hv.get("n_saves"), 0),
                "mixed_pct": mpct,
                "w7_greedy_cap_lost_pct": w7_cap,
                "tact_sub_cap_lost_pct": ts_cap,
                "tact_sub_cap_saved_pp": ts_lift,
                "best_of_n_cap_saved_pp": best_lift,
            }
            if mpct is not None and mpct > peak_mixed_pct:
                peak_mixed_pct = mpct
                peak_mixed_horizon = str(h_key)
            eff_lift = max(
                ts_lift if ts_lift is not None else -999.0,
                best_lift if best_lift is not None else -999.0,
            )
            if eff_lift > peak_lift_pp:
                peak_lift_pp = eff_lift
                peak_lift_horizon = str(h_key)

    # 6. $/K-D ROI calculation
    cost_usd: Optional[float] = None
    for src in (distill, p1, h10, ladder):
        c = _safe_float(src.get("cost_usd") or src.get("spend_usd"))
        if c is not None and c > 0:
            cost_usd = c
            break
    kd_delta_for_roi = best_vs_inc_kd
    if kd_delta_for_roi is None:
        kd_delta_for_roi = h10_teacher.get("fullgame_tact_sub_kd_delta")
    if kd_delta_for_roi is None:
        kd_delta_for_roi = variance_check.get("best_of_n_kd_lift")

    usd_per_0p1_kd: Optional[float] = None
    if cost_usd is not None and kd_delta_for_roi is not None and kd_delta_for_roi > 0.005:
        usd_per_0p1_kd = round(cost_usd / (kd_delta_for_roi / 0.10), 2)

    # 7. Verdict: GO / DISTILL_CHECK / SHIFT_HORIZON / REJECT_TEACHER (NO arbitrary absolute K/D bars!)
    verdict: str
    rationale: str
    if not has_artifacts:
        verdict = "DISTILL_CHECK"
        rationale = "No search/distillation/ladder summaries found yet; run bounded diagnostic first."
    elif distill_evaluated:
        ctrl_ok = True if (arm_ctrl is None) else distill_beats_ctrl
        if ctrl_ok and distill_beats_inc and not space_regression:
            verdict = "GO"
            rationale = (
                f"Search-free student beat incumbent (kd_delta={best_vs_inc_kd}, cap_saved={best_vs_inc_cap_pp}pp) "
                f"and selection-free ctrl (kd_delta={best_vs_ctrl_kd}, cap_saved={best_vs_ctrl_cap_pp}pp) without Space regression."
            )
        else:
            verdict = "REJECT_TEACHER"
            rationale = (
                f"Search-free distillation failed control/incumbent/retention check "
                f"(vs_ctrl_kd={best_vs_ctrl_kd}, vs_inc_kd={best_vs_inc_kd}, space_regression={space_regression})."
            )
    else:
        # Distillation not yet evaluated: separate SHIFT_HORIZON vs DISTILL_CHECK vs REJECT_TEACHER
        has_incremental_signal = bool(
            (variance_check["best_of_n_kd_lift"] is not None and variance_check["best_of_n_kd_lift"] >= 0.05)
            or h10_positive_kd_lift
            or (peak_lift_pp >= 8.0)
        )
        # Check if ladder explicitly shows a much earlier horizon (-30T/-50T/-100T) dominates
        earlier_ladder_dominates = bool(
            peak_lift_horizon in ("-30T", "-50T", "-100T")
            and peak_lift_pp >= 10.0
            and (horizons_out.get("-5T", {}).get("tact_sub_cap_saved_pp") or 0.0) < peak_lift_pp - 5.0
        )
        if earlier_ladder_dominates:
            verdict = "SHIFT_HORIZON"
            rationale = (
                f"Multi-horizon ladder shows earlier horizon {peak_lift_horizon} (+{peak_lift_pp}pp cap saved, "
                f"peak_mixed={peak_mixed_horizon}) outperforms immediate siege horizon."
            )
        elif not has_incremental_signal:
            if all_or_nothing_dominant:
                verdict = "SHIFT_HORIZON"
                rationale = (
                    f"Low mixed-save share ({mixed}/{n_saves}) and no incremental teacher K/D lift; "
                    "move save horizon earlier before defeat is locked in."
                )
            else:
                verdict = "REJECT_TEACHER"
                rationale = "No incremental K/D or survival lift over unmodified incumbent even in search/oracle mode."
        elif all_or_nothing_dominant and not h10_positive_kd_lift and (
            (variance_check["best_of_n_kd_lift"] or 0.0) < 0.15
        ):
            verdict = "SHIFT_HORIZON"
            rationale = (
                f"Only {mixed}/{n_saves} saves mixed (always_lost={always_lost}) with modest search delta; "
                "shift to earlier pre-siege horizon ladder."
            )
        else:
            verdict = "DISTILL_CHECK"
            rationale = (
                "Incremental teacher/search lift observed over incumbent (no arbitrary K/D>=1.0 gate), "
                "but search-free distillation vs ctrl_first_rollout + incumbent has not yet settled learnability."
            )

    return {
        "specialist": "search_teacher_curriculum",
        "has_artifacts": has_artifacts,
        "trigger_sig": trigger_sig,
        "verdict": verdict,
        "verdict_rationale": rationale,
        "sources": {
            "phase1_summary": str(p1_path) if p1_path else None,
            "distill_summary": str(distill_path) if distill_path else None,
            "h10_summary": str(h10_path) if h10_path else None,
            "ladder_summary": str(ladder_path) if ladder_path else None,
        },
        "variance_check": variance_check,
        "train_vs_holdout": train_vs_holdout,
        "distillation_check": distillation_check,
        "h10_teacher": h10_teacher,
        "ladder_check": {
            "horizons": horizons_out,
            "peak_mixed_horizon": peak_mixed_horizon,
            "peak_lift_horizon": peak_lift_horizon,
            "peak_lift_pp": round(peak_lift_pp, 2) if peak_lift_pp > -900.0 else None,
        },
        "usd_per_kd_roi": {
            "cost_usd": cost_usd,
            "kd_delta": kd_delta_for_roi,
            "usd_per_0p1_kd": usd_per_0p1_kd,
        },
        "alerts": alerts,
    }


# ============================================================================
# Specialist 4: Eval Control, Statistics & Budget Referee
# ============================================================================

def _extract_knobs(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not isinstance(cfg, Mapping):
        return out
    for k in CONTROL_CONFIG_KEYS:
        if k in cfg and cfg[k] is not None:
            out[k] = cfg[k]
    nested = cfg.get("config") or cfg.get("hyperparams") or cfg.get("train_args")
    if isinstance(nested, Mapping):
        for k in CONTROL_CONFIG_KEYS:
            if k in nested and nested[k] is not None and k not in out:
                out[k] = nested[k]
    return out


def digest_eval_control_budget_referee(
    repo_dir: Path,
    runs_dir: Path,
    *,
    registry_db: Optional[Path] = None,
) -> Dict[str, Any]:
    """Layer 1: Audit confounders, pooled K/D integrity, statistical power, L1/L2/L3 & the hard reserve floor."""
    ledger_path = runs_dir / "EXPERIMENT_LEDGER.jsonl"
    reg_path = registry_db or (runs_dir / "scientific_registry.db")
    budget_path = runs_dir / "budget_state.json"
    halt_lock = runs_dir / "BUDGET_HALT.lock"
    queue_paths = [p for p in (runs_dir / "queue.json", runs_dir / "experiment_queue.json") if p.is_file()]
    manifests = _find_latest_matching(runs_dir, ("online_rl/*/manifest.json",))
    eval_files, skipped_evals_ref = _find_latest_certified_eval_files(runs_dir)
    h10_files = _find_latest_matching(runs_dir, ("h10_summary.json", "**/h10_summary.json"))

    ledger_rows = read_jsonl(ledger_path) if ledger_path.is_file() else []
    budget_state = _safe_load_json(budget_path)

    # Read SQLite experiments & open bugs
    db_experiments: List[Dict[str, Any]] = []
    open_bug_count = 0
    if reg_path.is_file():
        try:
            conn = sqlite3.connect(str(reg_path), timeout=5.0)
            conn.row_factory = sqlite3.Row
            try:
                db_experiments = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT id, ts_utc, tag, hypothesis, checkpoint, engine_sha, config_json, "
                        "cost_usd, win_rate_pct, cap_lost_frac, combat_kd, apollo_count, ss_parts_added, verdict, notes "
                        "FROM experiments ORDER BY id ASC"
                    ).fetchall()
                ]
                row_b = conn.execute(
                    "SELECT COUNT(*) AS c FROM bugs WHERE lower(coalesce(status, 'open')) = 'open'"
                ).fetchone()
                open_bug_count = int(row_b["c"]) if row_b else 0
            finally:
                conn.close()
        except sqlite3.Error:
            pass

    manifest_recs: List[Dict[str, Any]] = []
    for mp in manifests:
        m = _safe_load_json(mp)
        if not m:
            continue
        manifest_recs.append({
            "lineage_id": str(m.get("lineage_id") or mp.parent.name),
            "status": str(m.get("status") or "unknown").lower(),
            "iteration": _safe_int(m.get("iteration"), 0),
            "spend_usd": _safe_float(m.get("session_spend_usd")) or 0.0,
            "knobs": _extract_knobs(m),
            "mtime": mp.stat().st_mtime if mp.is_file() else 0.0,
            "sig": f"{m.get('lineage_id') or mp.parent.name}:{m.get('status')}:{m.get('iteration')}",
        })
    manifest_recs.sort(key=lambda r: r["mtime"])

    alerts: List[Dict[str, Any]] = []

    # 1. Single-variable confounder discipline
    confounders: List[Dict[str, Any]] = []
    # Check manifests chronologically
    for i in range(1, len(manifest_recs)):
        prev_r, cur_r = manifest_recs[i - 1], manifest_recs[i]
        common_keys = set(prev_r["knobs"].keys()) & set(cur_r["knobs"].keys())
        changed = sorted(k for k in common_keys if prev_r["knobs"][k] != cur_r["knobs"][k])
        if len(changed) >= 2:
            confounders.append({
                "source": "manifest",
                "from": prev_r["lineage_id"],
                "to": cur_r["lineage_id"],
                "changed_vars": changed,
            })
    # Check registry experiments chronologically
    prev_db_knobs: Optional[Tuple[str, Dict[str, Any]]] = None
    for exp in db_experiments:
        try:
            cobj = json.loads(str(exp.get("config_json") or "{}"))
        except (ValueError, TypeError):
            cobj = {}
        knobs = _extract_knobs(cobj) if isinstance(cobj, Mapping) else {}
        if knobs and prev_db_knobs is not None:
            p_tag, p_kn = prev_db_knobs
            ckeys = set(p_kn.keys()) & set(knobs.keys())
            changed = sorted(k for k in ckeys if p_kn[k] != knobs[k])
            if len(changed) >= 2:
                confounders.append({
                    "source": "registry",
                    "from": p_tag,
                    "to": str(exp.get("tag") or exp.get("id")),
                    "changed_vars": changed,
                })
        if knobs:
            prev_db_knobs = (str(exp.get("tag") or exp.get("id")), knobs)

    if confounders:
        alerts.append({
            "severity": "HIGH",
            "code": "MULTI_VARIABLE_CONFOUNDER_DETECTED",
            "count": len(confounders),
            "latest": confounders[-1],
        })

    # 2. Pooled K/D vs Ratio-Mean integrity
    pooled_kd: Optional[float] = None
    ratio_mean_kd: Optional[float] = None
    kd_divergence: Optional[float] = None
    mirage_detected = False
    ledger_missing_raw_kd = 0

    latest_eval = eval_files[0] if eval_files else None
    all_eval_rows = [r for r in (read_jsonl(latest_eval) if latest_eval else []) if _safe_int(r.get("rc"), 0) == 0]
    eval_rows = [
        r for r in all_eval_rows
        if str(r.get("difficulty") or "").strip().lower() != "h2h"
        and not str(r.get("arm") or "").strip().lower().startswith("h2h_")
    ] or all_eval_rows
    kd_eval_rows, _ref_cohort, _ref_cohort_counts, _ref_excl_h2h = _select_primary_eval_cohort(all_eval_rows)
    if kd_eval_rows:
        tot_k = 0
        tot_l = 0
        per_game_ratios: List[float] = []
        for r in kd_eval_rows:
            k_i, l_i = _row_kills_losses(r)
            tot_k += k_i
            tot_l += l_i
            # Bug #251: when major_combat_{kills,losses} are present, compute per-game ratio
            # from the SAME major-civ counters instead of r["combat_kd_ratio"] (which includes
            # barbarian/city-state kills in fc_eval.py and caused false KD mirage alerts).
            has_major_raw = (
                r.get("major_combat_kills") is not None
                or r.get("major_combat_losses") is not None
            )
            if has_major_raw:
                rg = float(k_i) / float(l_i) if l_i > 0 else None
            else:
                rg = _safe_float(r.get("combat_kd_ratio"))
                if rg is None and l_i > 0:
                    rg = float(k_i) / float(l_i)
            if rg is not None:
                per_game_ratios.append(rg)
        if tot_l > 0:
            pooled_kd = round(float(tot_k) / float(tot_l), 4)
        if per_game_ratios:
            ratio_mean_kd = round(float(sum(per_game_ratios)) / float(len(per_game_ratios)), 4)
        if pooled_kd is not None and ratio_mean_kd is not None:
            kd_divergence = round(abs(ratio_mean_kd - pooled_kd), 4)
            if kd_divergence >= 0.10:
                mirage_detected = True
                alerts.append({
                    "severity": "HIGH",
                    "code": "POOLED_VS_RATIO_MEAN_KD_MIRAGE",
                    "detail": f"ratio_mean_kd={ratio_mean_kd} vs true pooled_kd={pooled_kd} (diff={kd_divergence})",
                })

    for lr in ledger_rows:
        has_kd = _safe_float(lr.get("combat_kd") or lr.get("pooled_kd") or lr.get("combat_kd_ratio")) is not None
        has_raw = (
            _safe_float(lr.get("pooled_kills") or lr.get("total_kills")) is not None
            and _safe_float(lr.get("pooled_losses") or lr.get("total_losses")) is not None
        )
        if has_kd and not has_raw:
            ledger_missing_raw_kd += 1
        l_pooled = _safe_float(lr.get("pooled_kd"))
        l_rmean = _safe_float(lr.get("ratio_mean_kd") or lr.get("mean_kd_ratio"))
        if l_pooled is not None and l_rmean is not None and abs(l_rmean - l_pooled) >= 0.10:
            mirage_detected = True
            alerts.append({
                "severity": "HIGH",
                "code": "LEDGER_KD_RATIO_MIRAGE",
                "tag": str(lr.get("tag") or lr.get("wave_id") or ""),
                "detail": f"ledger ratio_mean_kd={l_rmean} vs pooled_kd={l_pooled}",
            })

    # 3. Paired McNemar & Wilson statistical power
    n_eval = len(eval_rows)
    eval_wins = sum(1 for r in eval_rows if bool(r.get("official_win")))
    eval_cap_lost = sum(1 for r in eval_rows if bool(r.get("cap_lost")))
    win_ci = _wilson_ci(eval_wins, n_eval)
    cap_ci = _wilson_ci(eval_cap_lost, n_eval)

    # Check paired McNemar from latest h10_summary.json or paired arms in eval_games.jsonl
    mcnemar_checks: List[Dict[str, Any]] = []
    if h10_files:
        h10 = _safe_load_json(h10_files[0])
        fg_paired = (h10.get("fullgame_36") or {}).get("paired_vs_w7_greedy") or {}
        if isinstance(fg_paired, Mapping):
            for arm_name, pr in fg_paired.items():
                if isinstance(pr, Mapping):
                    b = _safe_int(pr.get("rescued", pr.get("b")), 0)
                    c = _safe_int(pr.get("regressed", pr.get("c")), 0)
                    if b + c > 0:
                        mcnemar_checks.append({
                            "comparison": f"h10_fullgame:{arm_name}_vs_w7_greedy",
                            "rescued": b,
                            "regressed": c,
                            "mcnemar_p": _exact_mcnemar_pvalue(b, c),
                        })
    # Also detect paired arms inside eval_games.jsonl if 2 arms share seeds (preserving baseline-first order)
    arms_order: List[str] = []
    for r in eval_rows:
        a = str(r.get("arm") or "").strip()
        if a and a not in arms_order:
            arms_order.append(a)
    if len(arms_order) == 2:
        a0, a1 = arms_order[0], arms_order[1]
        base_tokens = ("base", "incumbent", "champion", "w7", "ctrl")
        if any(t in a1.lower() for t in base_tokens) and not any(t in a0.lower() for t in base_tokens):
            base_arm, chal_arm = a1, a0
        else:
            base_arm, chal_arm = a0, a1
        by_arm_seed: Dict[str, Dict[int, Dict[str, Any]]] = {base_arm: {}, chal_arm: {}}
        for r in eval_rows:
            a = str(r.get("arm") or "").strip()
            if a in by_arm_seed and r.get("seed") is not None:
                by_arm_seed[a][_safe_int(r.get("seed"), -1)] = r
        shared = sorted(set(by_arm_seed[base_arm]) & set(by_arm_seed[chal_arm]))
        if shared:
            b = sum(
                1 for s in shared
                if bool(by_arm_seed[base_arm][s].get("cap_lost"))
                and not bool(by_arm_seed[chal_arm][s].get("cap_lost"))
            )
            c = sum(
                1 for s in shared
                if not bool(by_arm_seed[base_arm][s].get("cap_lost"))
                and bool(by_arm_seed[chal_arm][s].get("cap_lost"))
            )
            mcnemar_checks.append({
                "comparison": f"eval_paired:{chal_arm}_vs_{base_arm}",
                "n_paired": len(shared),
                "rescued": b,
                "regressed": c,
                "mcnemar_p": _exact_mcnemar_pvalue(b, c),
            })

    if n_eval == 0:
        power_tier = "no_eval_games"
    elif n_eval < 36:
        power_tier = "underpowered_n_lt_36"
        alerts.append({
            "severity": "MEDIUM",
            "code": "UNDERPOWERED_EVAL_PANEL",
            "detail": f"Latest eval has n={n_eval} (<36); cannot resolve moderate win/survival deltas.",
        })
    elif n_eval < 72:
        power_tier = "screen_only_36_71"
    elif n_eval < 100:
        power_tier = "dev_powered_72_99"
    else:
        power_tier = "high_power_100_plus"

    # Sealed seed isolation check (900001..900036)
    sealed_touched = [
        _safe_int(r.get("seed"), 0)
        for r in eval_rows
        if 900001 <= _safe_int(r.get("seed"), 0) <= 900036 and not bool(r.get("sealed_confirmed"))
    ]
    if sealed_touched:
        alerts.append({
            "severity": "HIGH",
            "code": "SEALED_SEEDS_TOUCHED",
            "seeds": sealed_touched[:10],
        })

    # 4. 3-tier L1 / L2 / L3 promotion readiness
    l1_ready = False
    l2_ready = False
    l3_ready = False
    verdicts = [str(e.get("verdict") or "").upper() for e in db_experiments]
    promoted_count = sum(1 for v in verdicts if v == "PROMOTE")
    l1_ready = any(v in ("L1_PASS", "L1_PROMOTE", "PROMOTE") for v in verdicts)
    l2_ready = any(v in ("L2_PASS", "L2_PROMOTE", "PROMOTE") for v in verdicts) or any(
        mc.get("mcnemar_p", 1.0) < 0.05 and mc.get("rescued", 0) > mc.get("regressed", 0) for mc in mcnemar_checks
    )
    l3_ready = promoted_count > 0 and (n_eval >= 72 and eval_wins > 0 and (win_ci[0] or 0.0) >= 0.15)

    # 5. Hard reserve compliance is independent of promotion readiness.
    total_cap = _safe_float(budget_state.get("total_budget_usd")) or 1550.0
    reserve_floor = _safe_float(budget_state.get("reserve_floor_usd")) or BUDGET_TIERS_USD["hard_reserve_floor"]
    remaining = _safe_float(budget_state.get("remaining_budget_usd"))
    eff_spend = _safe_float(budget_state.get("effective_spend_usd"))
    if eff_spend is None:
        eff_spend = _safe_float(budget_state.get("spent_usd"))
    if remaining is None and eff_spend is not None:
        remaining = round(total_cap - eff_spend, 4)
    budget_halted = bool(halt_lock.is_file() or budget_state.get("budget_halted"))

    compliant = None
    headroom = None
    if remaining is not None:
        headroom = round(remaining - reserve_floor, 4)
        compliant = remaining >= reserve_floor
        if not compliant:
            alerts.append({
                "severity": "HIGH",
                "code": "HARD_RESERVE_FLOOR_BREACH",
                "detail": f"remaining=${remaining:.4f} below hard floor=${reserve_floor:.2f}",
            })
        elif remaining <= reserve_floor + 10.0:
            alerts.append({
                "severity": "HIGH",
                "code": "APPROACHING_HARD_RESERVE_FLOOR",
                "detail": f"remaining=${remaining:.2f} near hard floor=${reserve_floor:.2f}",
            })
    if budget_halted:
        alerts.append({
            "severity": "HIGH",
            "code": "BUDGET_HALT_ACTIVE",
            "detail": "BUDGET_HALT.lock or budget_halted=True is active.",
        })

    # Active/finished wave spend sanity vs $10/$25/$50 tier caps
    active_spend = round(sum(m["spend_usd"] for m in manifest_recs if m["status"] == "running"), 2)
    recent_finished = [m for m in manifest_recs if m["status"] in ("completed", "halted", "quarantined", "failed")]

    has_artifacts = bool(ledger_rows or db_experiments or budget_state or manifest_recs or queue_paths or eval_rows)
    sig_parts = [
        _file_sig(ledger_path),
        _file_sig(budget_path),
        f"halt={int(halt_lock.is_file())}",
        f"db_exp={len(db_experiments)}:{open_bug_count}",
        ",".join(m["sig"] for m in manifest_recs[-12:]),
        ",".join(_file_sig(qp) for qp in queue_paths),
    ]
    trigger_sig = _hash_sig(sig_parts) if has_artifacts else ""

    return {
        "specialist": "eval_control_budget_referee",
        "has_artifacts": has_artifacts,
        "trigger_sig": trigger_sig,
        "sources": {
            "ledger_path": str(ledger_path) if ledger_path.is_file() else None,
            "registry_db": str(reg_path) if reg_path.is_file() else None,
            "budget_state_path": str(budget_path) if budget_path.is_file() else None,
            "manifests_count": len(manifest_recs),
            "queue_files": [str(p) for p in queue_paths],
        },
        "confounder_audit": {
            "clean": len(confounders) == 0,
            "confounder_count": len(confounders),
            "confounders": confounders[-5:],
        },
        "kd_integrity": {
            "pooled_kd": pooled_kd,
            "ratio_mean_kd": ratio_mean_kd,
            "divergence": kd_divergence,
            "mirage_detected": mirage_detected,
            "ledger_entries_missing_raw_kd": ledger_missing_raw_kd,
        },
        "statistical_power": {
            "latest_eval_n": n_eval,
            "power_tier": power_tier,
            "win_rate_wilson_95": list(win_ci),
            "cap_lost_wilson_95": list(cap_ci),
            "paired_mcnemar": mcnemar_checks,
            "sealed_seeds_intact": len(sealed_touched) == 0,
        },
        "promotion_readiness": {
            "L1_competency_ready": l1_ready,
            "L2_training_incumbent_ready": l2_ready,
            "L3_official_champion_ready": l3_ready,
            "registry_experiments_total": len(db_experiments),
            "registry_promoted_total": promoted_count,
            "open_bugs": open_bug_count,
        },
        "budget_compliance": {
            "total_budget_usd": total_cap,
            "remaining_budget_usd": remaining,
            "effective_spend_usd": eff_spend,
            "reserve_floor_usd": reserve_floor,
            "budget_halted": budget_halted,
            "active_waves_spend_usd": active_spend,
            "recent_finished_waves": len(recent_finished),
            "tiers_usd": dict(BUDGET_TIERS_USD),
            "spendable_usd": max(0.0, headroom) if headroom is not None else None,
            "hard_floor_compliant": compliant,
            # Compatibility for older dossier readers. No separate scaling reserve.
            "spendable_above_262_reserve_usd": round(headroom, 2) if headroom is not None else None,
            "reserve_262_compliant": compliant,
        },
        "alerts": alerts,
    }


# ============================================================================
# Layer 2 — Bounded Event-Gated Read-Only LLM Synthesis & State Persistence
# ============================================================================

def select_specialist_provider(cycle_idx: int, specialist_name: str) -> str:
    """Rotate read-only LLM provider across `claude`, `codex`, `agy` by cycle & specialist index."""
    idx = SPECIALIST_NAMES.index(specialist_name) if specialist_name in SPECIALIST_NAMES else 0
    return ROTATING_PROVIDERS[(int(cycle_idx) + idx) % len(ROTATING_PROVIDERS)]


def build_specialist_llm_prompt(specialist_name: str, digest: Mapping[str, Any]) -> str:
    """Construct a compact, strictly read-only Layer-2 synthesis prompt from the Layer-1 digest."""
    role_map = {
        "deity_playbook_macro": (
            "Civ V BNW Quick-Speed Deity Playbook & Macro Economy Analyst. "
            "Focus on non-combat macro curves (T50-T200 cities/pop/sci/workers/wonders), "
            "bankruptcy/happiness spirals, embarked losses, Apollo->SS conversion, "
            "and victory-mode diversity (win_modes, non_space_win_pct, avg_cities_captured, avg_dows_initiated)."
        ),
        "subsystem_obs_action_scout": (
            "Full-Control Subsystem Observation & Action-Space Scout. "
            "Focus on SUB 0..14 HOLD/WAIT paralysis, wonder hoarding, gradient starvation "
            "(e.g. SUB_RELIGION), and engine_sha256 feature/action shifts."
        ),
        "search_teacher_curriculum": (
            "Search, Teacher & Curriculum Analyst. "
            "Focus on exogenous-RNG vs policy-action variance, train-vs-holdout balance, "
            "search-free student transfer vs ctrl_first_rollout & unmodified incumbent, "
            "horizon ladder peak, and $/K-D ROI (no arbitrary absolute K/D bars)."
        ),
        "eval_control_budget_referee": (
            "Evaluation Control, Statistical Power & Budget Referee. "
            "Focus on single-variable confounder discipline, pooled K/D vs ratio-mean integrity, "
            "paired McNemar/Wilson power, L1/L2/L3 promotion readiness, and compliance with the hard reserve floor."
        ),
    }
    role = role_map.get(specialist_name, specialist_name)
    # Trim oversized per_subsystem dumps to keep prompt tight and fast
    compact_payload = dict(digest)
    digest_json = json.dumps(compact_payload, sort_keys=True)[:9000]
    return (
        f"You are the always-on CivRL Specialist Analyst: {role}\n"
        f"Below is your Layer-1 deterministic telemetry pre-digest (already computed locally at $0).\n"
        f"Provide a sharp, concise synthesis (max 5 bullet points, <= 250 words total):\n"
        f"  1. Confirm or qualify the top binding signal(s) from the digest.\n"
        f"  2. Identify any hidden confounder, telemetry blind spot, or next cheapest discriminating check.\n"
        f"  3. State one concrete recommendation for the Cloud Research Director.\n\n"
        f"LAYER-1 DETERMINISTIC DIGEST:\n{digest_json}\n\n"
        f"{council.EVIDENCE_TAXONOMY_RULES}"
    )


def _format_one_specialist_line(name: str, dossier: Mapping[str, Any]) -> str:
    st = str(dossier.get("status") or "unknown")
    dig = dossier.get("digest") if isinstance(dossier.get("digest"), Mapping) else {}
    alerts = dig.get("alerts") if isinstance(dig.get("alerts"), list) else []
    high_n = sum(1 for a in alerts if isinstance(a, Mapping) and str(a.get("severity", "")).upper() == "HIGH")

    if name == "deity_playbook_macro":
        top3 = dig.get("top3_binding_non_combat_gaps") or []
        gaps_txt = ", ".join(f"{g.get('metric')}={g.get('observed')}(tgt:{g.get('target')})" for g in top3[:3]) or "none"
        h = dig.get("health") or {}
        div_parts: List[str] = []
        wm = h.get("win_modes")
        if isinstance(wm, Mapping) and wm:
            wm_items = sorted(wm.items(), key=lambda kv: (-_safe_int(kv[1], 0), str(kv[0])))
            div_parts.append("win_modes={" + ",".join(f"{k}:{v}" for k, v in wm_items) + "}")
        elif isinstance(wm, Mapping) and _safe_int(h.get("n_valid_games"), 0) > 0:
            div_parts.append("win_modes={}")
        if h.get("non_space_win_pct") is not None:
            div_parts.append(f"non_space%={h.get('non_space_win_pct')}%")
        if h.get("avg_cities_captured") is not None:
            div_parts.append(f"cap_cities/g={h.get('avg_cities_captured')}")
        if h.get("avg_dows_initiated") is not None:
            div_parts.append(f"dows_init/g={h.get('avg_dows_initiated')}")
        div_txt = (" " + " ".join(div_parts)) if div_parts else ""
        summary = (
            f"n={h.get('n_valid_games', 0)} cap_lost={h.get('cap_lost_pct')}% "
            f"kd={h.get('pooled_kd')} ss_parts_per_apollo={h.get('ss_parts_per_apollo')} ship_fraction={h.get('apollo_to_ss_delivery_rate')}"
            f"{div_txt} "
            f"top3_non_combat_gaps=[{gaps_txt}]"
        )
    elif name == "subsystem_obs_action_scout":
        et = dig.get("engine_tracking") or {}
        pflags = [f.get("code") for f in (dig.get("paralysis_flags") or [])]
        starved = [s.get("subsystem") for s in (dig.get("starved_heads") or [])[:5]]
        summary = (
            f"rows={dig.get('n_rows', 0)} active_subs={dig.get('n_active_subsystems', 0)}/15 "
            f"sha={et.get('current_engine_sha256') or 'none'}(changed={et.get('engine_sha_changed')}) "
            f"paralysis={pflags} starved={starved}"
        )
    elif name == "search_teacher_curriculum":
        vc = dig.get("variance_check") or {}
        lc = dig.get("ladder_check") or {}
        roi = dig.get("usd_per_kd_roi") or {}
        summary = (
            f"verdict={dig.get('verdict')} mixed={vc.get('mixed')}/{vc.get('n_saves')} "
            f"peak_horizon={lc.get('peak_lift_horizon')} usd_per_0.1kd={roi.get('usd_per_0p1_kd')} "
            f"rationale={str(dig.get('verdict_rationale') or '')[:140]}"
        )
    elif name == "eval_control_budget_referee":
        ca = dig.get("confounder_audit") or {}
        ki = dig.get("kd_integrity") or {}
        pr = dig.get("promotion_readiness") or {}
        bc = dig.get("budget_compliance") or {}
        summary = (
            f"confounders={ca.get('confounder_count', 0)} kd_mirage={ki.get('mirage_detected')} "
            f"L1/L2/L3={pr.get('L1_competency_ready')}/{pr.get('L2_training_incumbent_ready')}/{pr.get('L3_official_champion_ready')} "
            f"rem=${bc.get('remaining_budget_usd')} floor=${bc.get('reserve_floor_usd')} floor_ok={bc.get('hard_floor_compliant')}"
        )
    else:
        summary = f"alerts={len(alerts)}"

    llm_txt = str(dossier.get("llm_synthesis") or "").strip()
    llm_bit = f" | LLM({dossier.get('used_provider')}): {llm_txt[:360].replace(chr(10), ' ')}" if llm_txt else ""
    return f"- [{name}] status={st} high_alerts={high_n} | {summary}{llm_bit}"


def format_specialist_compact_digest(dossiers: Mapping[str, Mapping[str, Any]]) -> str:
    """Render a compact multi-line digest suitable for Director and Council prompts."""
    lines = ["ALWAYS-ON SPECIALIST ANALYSTS DIGEST (Layer-1 deterministic + event-gated Layer-2 LLM):"]
    for name in SPECIALIST_NAMES:
        if name in dossiers and isinstance(dossiers[name], Mapping):
            lines.append(_format_one_specialist_line(name, dossiers[name]))
    return "\n".join(lines)


def _run_layer1(
    name: str,
    repo_dir: Path,
    runs_dir: Path,
    registry_db: Path,
    prev_spec_state: Mapping[str, Any],
) -> Dict[str, Any]:
    if name == "deity_playbook_macro":
        return digest_deity_playbook_macro(repo_dir, runs_dir)
    if name == "subsystem_obs_action_scout":
        return digest_subsystem_obs_action_scout(repo_dir, runs_dir, prev_state=prev_spec_state)
    if name == "search_teacher_curriculum":
        return digest_search_teacher_curriculum(repo_dir, runs_dir)
    if name == "eval_control_budget_referee":
        return digest_eval_control_budget_referee(repo_dir, runs_dir, registry_db=registry_db)
    raise ValueError(f"Unknown specialist: {name}")


def run_due_specialists(
    repo_dir: Path,
    runs_dir: Path,
    *,
    registry_db: Optional[Path] = None,
    cycle_idx: int = 0,
    enable_llm: bool = True,
    force: bool = False,
    specialists: Optional[Sequence[str]] = None,
    llm_timeout_sec: int = 120,
    agent_runner: Optional[Callable[[str, str, Path, int], Tuple[bool, str, str]]] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Run all due specialists (Layer-1 deterministic + event-gated Layer-2 read-only LLM).

    Persists trigger signatures in `runs/specialist_reports/specialist_state.json` so unchanged
    cycles skip Layer-2 LLM calls ($0) and reuse cached atomic dossiers.
    """
    now = time.time() if now_ts is None else float(now_ts)
    reg_db = registry_db or (runs_dir / "scientific_registry.db")
    report_dir = runs_dir / "specialist_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    state_path = report_dir / "specialist_state.json"
    digest_path = report_dir / "specialist_digest_latest.md"

    state = _safe_load_json(state_path)
    spec_states: Dict[str, Any] = dict(state.get("specialists") or {}) if isinstance(state.get("specialists"), Mapping) else {}
    target_names = tuple(specialists) if specialists else SPECIALIST_NAMES
    runner = agent_runner or council.default_council_agent_runner

    ran: List[str] = []
    skipped: List[str] = []
    dossiers: Dict[str, Dict[str, Any]] = {}

    triggered_specs: List[Tuple[str, Path, Dict[str, Any], str, bool]] = []
    for name in target_names:
        if name not in SPECIALIST_NAMES:
            raise ValueError(f"Unsupported specialist: {name}")
        prev_st = spec_states.get(name) if isinstance(spec_states.get(name), Mapping) else {}
        prev_sig = str(prev_st.get("last_trigger_sig") or "")
        dossier_path = report_dir / f"{name}_latest.json"

        try:
            digest = _run_layer1(name, repo_dir, runs_dir, reg_db, prev_st)
        except Exception as exc:
            digest = {
                "specialist": name,
                "has_artifacts": False,
                "trigger_sig": "",
                "error": f"{type(exc).__name__}:{exc}",
                "alerts": [],
            }

        cur_sig = str(digest.get("trigger_sig") or "")
        has_artifacts = bool(digest.get("has_artifacts"))

        # Event-gate: fire ONLY when trigger changes (or force=True) and concrete artifacts exist
        trigger_changed = bool(cur_sig and cur_sig != prev_sig)
        should_run = bool(force or trigger_changed)

        if not should_run:
            cached = _safe_load_json(dossier_path)
            if cached:
                cached["reused_cached"] = True
                dossiers[name] = cached
            else:
                baseline = {
                    "specialist": name,
                    "ts": now,
                    "cycle_idx": int(cycle_idx),
                    "status": "no_artifacts" if not has_artifacts else "deterministic_only",
                    "trigger_sig": cur_sig,
                    "requested_provider": None,
                    "used_provider": None,
                    "llm_synthesis": "",
                    "llm_error": "",
                    "report_path": str(dossier_path),
                    "reused_cached": False,
                    "digest": digest,
                }
                write_json_atomic(dossier_path, baseline)
                dossiers[name] = baseline
            skipped.append(name)
            continue

        triggered_specs.append((name, dossier_path, digest, cur_sig, has_artifacts))

    def _run_layer2(item: Tuple[str, Path, Dict[str, Any], str, bool]) -> Tuple[str, Path, Dict[str, Any], str, Optional[str], Optional[str], str, str, str]:
        name, dossier_path, digest, cur_sig, has_artifacts = item
        req_provider: Optional[str] = None
        used_provider: Optional[str] = None
        llm_synthesis = ""
        llm_error = ""
        status = "deterministic_only"
        if enable_llm and (has_artifacts or force):
            req_provider = select_specialist_provider(cycle_idx, name)
            prompt = build_specialist_llm_prompt(name, digest)
            try:
                ok, u_prov, text = runner(req_provider, prompt, repo_dir, int(llm_timeout_sec))
                if ok and str(text or "").strip():
                    status = "ok"
                    used_provider = str(u_prov)
                    llm_synthesis = str(text).strip()[:4000]
                else:
                    status = "deterministic_only"
                    llm_error = str(text or "llm_returned_false")[:300]
            except Exception as exc:
                status = "deterministic_only"
                llm_error = f"{type(exc).__name__}:{exc}"[:300]
        return (name, dossier_path, digest, cur_sig, req_provider, used_provider, llm_synthesis, llm_error, status)

    if len(triggered_specs) > 1 and enable_llm:
        import concurrent.futures as _cf
        with _cf.ThreadPoolExecutor(max_workers=min(4, len(triggered_specs))) as _ex:
            layer2_results = list(_ex.map(_run_layer2, triggered_specs))
    else:
        layer2_results = [_run_layer2(it) for it in triggered_specs]

    for name, dossier_path, digest, cur_sig, req_provider, used_provider, llm_synthesis, llm_error, status in layer2_results:
        dossier = {
            "specialist": name,
            "ts": now,
            "cycle_idx": int(cycle_idx),
            "status": status,
            "trigger_sig": cur_sig,
            "requested_provider": req_provider,
            "used_provider": used_provider,
            "llm_synthesis": llm_synthesis,
            "llm_error": llm_error,
            "report_path": str(dossier_path),
            "reused_cached": False,
            "digest": digest,
        }
        write_json_atomic(dossier_path, dossier)
        dossiers[name] = dossier
        ran.append(name)

        new_st: Dict[str, Any] = {
            "last_trigger_sig": cur_sig,
            "last_run_ts": now,
            "last_status": status,
            "last_report_path": str(dossier_path),
            "last_provider": used_provider or req_provider,
        }
        if name == "subsystem_obs_action_scout":
            et = digest.get("engine_tracking") if isinstance(digest.get("engine_tracking"), Mapping) else {}
            if et.get("current_engine_sha256"):
                new_st["last_engine_sha256"] = str(et["current_engine_sha256"])
            new_st["last_completed_wave_count"] = _safe_int(et.get("completed_wave_count"), 0)
        spec_states[name] = new_st

    # Also include any non-targeted cached dossiers when rendering digest
    for name in SPECIALIST_NAMES:
        if name not in dossiers:
            cached = _safe_load_json(report_dir / f"{name}_latest.json")
            if cached:
                dossiers[name] = cached

    compact_digest = format_specialist_compact_digest(dossiers)
    write_text_atomic(digest_path, compact_digest + "\n")

    state["last_poll_ts"] = now
    state["cycle_idx"] = int(cycle_idx)
    state["specialists"] = spec_states
    state["digest_path"] = str(digest_path)
    write_json_atomic(state_path, state)

    return {
        "ts": now,
        "ran": ran,
        "skipped": skipped,
        "report_dir": str(report_dir),
        "digest_path": str(digest_path),
        "state_path": str(state_path),
        "compact_digest": compact_digest,
        "dossiers": dossiers,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run the 4 Lean Always-On CivRL Specialist Analysts")
    ap.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--runs-dir", type=Path, default=None)
    ap.add_argument("--registry-db", type=Path, default=None)
    ap.add_argument("--cycle-idx", type=int, default=0)
    ap.add_argument("--deterministic-only", action="store_true", help="Run Layer-1 Python pre-digesters only ($0, no LLM)")
    ap.add_argument("--force", action="store_true", help="Ignore trigger deduplication and force re-run")
    ap.add_argument("--specialists", default="", help="Comma-separated subset of specialists to run")
    ap.add_argument("--timeout-sec", type=int, default=120)
    ap.add_argument("--print-digest", action="store_true", help="Print compact markdown/text digest instead of JSON")
    args = ap.parse_args(argv)

    runs_dir = args.runs_dir or (args.repo_dir / "runs")
    chosen = [s.strip() for s in str(args.specialists).split(",") if s.strip()] or None
    res = run_due_specialists(
        repo_dir=args.repo_dir,
        runs_dir=runs_dir,
        registry_db=args.registry_db,
        cycle_idx=args.cycle_idx,
        enable_llm=not args.deterministic_only,
        force=args.force,
        specialists=chosen,
        llm_timeout_sec=args.timeout_sec,
    )
    if args.print_digest:
        print(res["compact_digest"])
    else:
        summary = {
            "ts": res["ts"],
            "ran": res["ran"],
            "skipped": res["skipped"],
            "report_dir": res["report_dir"],
            "digest_path": res["digest_path"],
            "statuses": {k: v.get("status") for k, v in res["dossiers"].items()},
            "compact_digest": res["compact_digest"],
        }
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
