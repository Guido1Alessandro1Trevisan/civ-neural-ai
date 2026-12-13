#!/usr/bin/env python3
"""Automated Causal Loss-Turning-Point Triage & FoW-Safe Counterfactual Manifest Builder.

`$0`-runtime causal diagnostic pipeline for Civ V: BNW (Emperor / Immortal / Dev Deity):
  1. Classifies every valid, zero-leak (`cp_leak == 0`) lost game into 8 interpretable Civ V
     failure modes (`early_conquest_dow`, `midgame_capital_loss`, `bankruptcy_collapse`,
     `happiness_collapse`, `science_tempo_lag`, `passive_turtling`, `embarked_naval_bleed`,
     `late_victory_race_loss`) paired with exact diagnostic reasons and recommended counterfactual
     interventions (`military_deterrence_production`, `economy_gold_stabilization`,
     `expansion_nc_tempo`, `naval_escort_positioning`, `endgame_victory_commit`).
  2. Locates the **earliest consequential turning point** in lost trajectories using a trained
     `PureCivFormerValueCritic` (`V_win`, `cap_risk_20t`) or precomputed critic probability arrays:
     identifies the first recoverable state where `V_win` suffers a sustained drop over `horizon`
     turns or `cap_risk_20t` crosses critical danger before capital loss, setting a pre-blunder
     `fork_turn` for FoW-safe Expert Iteration / ISMCTS teacher rollouts.
  3. Aggregates failure-mode share by difficulty (including Dev Deity) and map type, strictly
     rejecting `cp_leak != 0`, invalid games, protected promotion seeds (`970001..970072`), and
     sealed Deity seeds (`900001..900036`), and outputs a prioritized FoW-safe Counterfactual
     Intervention & Search-Teacher Manifest designed to distill back into a search-free student.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Strictly protected panels: NEVER allowed in triage, counterfactual search, or training manifests.
PROMOTION_PANEL_MIN = 970001
PROMOTION_PANEL_MAX = 970072
SEALED_DEITY_MIN = 900001
SEALED_DEITY_MAX = 900036
PROMOTION_PANEL_SEEDS = frozenset(range(PROMOTION_PANEL_MIN, PROMOTION_PANEL_MAX + 1))
SEALED_DEITY_SEEDS = frozenset(range(SEALED_DEITY_MIN, SEALED_DEITY_MAX + 1))

FAILURE_MODES: Tuple[str, ...] = (
    "early_conquest_dow",
    "midgame_capital_loss",
    "bankruptcy_collapse",
    "happiness_collapse",
    "science_tempo_lag",
    "passive_turtling",
    "embarked_naval_bleed",
    "late_victory_race_loss",
)

INTERVENTIONS: Tuple[str, ...] = (
    "military_deterrence_production",
    "economy_gold_stabilization",
    "expansion_nc_tempo",
    "naval_escort_positioning",
    "endgame_victory_commit",
)

FAILURE_TO_INTERVENTION: Dict[str, str] = {
    "early_conquest_dow": "military_deterrence_production",
    "midgame_capital_loss": "military_deterrence_production",
    "bankruptcy_collapse": "economy_gold_stabilization",
    "happiness_collapse": "economy_gold_stabilization",
    "science_tempo_lag": "expansion_nc_tempo",
    "passive_turtling": "expansion_nc_tempo",
    "embarked_naval_bleed": "naval_escort_positioning",
    "late_victory_race_loss": "endgame_victory_commit",
}

# Priority multipliers reflect leverage for breaking the Immortal/Deity plateau.
_DIFFICULTY_PRIORITY_WEIGHT: Dict[str, float] = {
    "deity": 1.35,
    "dev_deity": 1.35,
    "immortal": 1.15,
    "emperor": 0.95,
}


# ============================================================================
# 1. Strict Vanilla BNW FoW-Hygiene & Protected-Panel Guards
# ============================================================================

def is_protected_seed(seed: int) -> Tuple[bool, Optional[str]]:
    """Return `(True, panel_name)` if `seed` belongs to a protected evaluation panel."""
    s = int(seed)
    if PROMOTION_PANEL_MIN <= s <= PROMOTION_PANEL_MAX:
        return True, "protected_promotion_panel"
    if SEALED_DEITY_MIN <= s <= SEALED_DEITY_MAX:
        return True, "protected_sealed_deity"
    return False, None


def check_fow_and_validity(row: Mapping[str, Any]) -> Tuple[bool, Optional[str]]:
    """Verify a game row passes zero-leak FoW (`cp_leak == 0`) and run-validity checks."""
    cp_leak_raw = row.get("cp_leak", 0)
    if cp_leak_raw is not None:
        try:
            cp_leak = int(cp_leak_raw)
        except (TypeError, ValueError):
            return False, "invalid_cp_leak"
        if cp_leak > 0:
            return False, "cp_leak"
        if cp_leak < 0:
            return False, "missing_audit"
    if bool(row.get("missing_audit", False)):
        return False, "missing_audit"
    rc_raw = row.get("rc", 0)
    if rc_raw is not None:
        try:
            if int(rc_raw) != 0:
                return False, "nonzero_rc"
        except (TypeError, ValueError):
            return False, "nonzero_rc"
    if row.get("summary_valid") is False:
        return False, "summary_invalid"
    return True, None


def _opt_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        v = int(val)
        return v if v >= 0 else None
    except (TypeError, ValueError):
        return None


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def row_is_win(row: Mapping[str, Any]) -> bool:
    """Resolve win status across canonical `fc_eval.py` and compact eval row schemas."""
    for key in ("official_win", "human_won", "won"):
        if key in row and row[key] is not None:
            return bool(row[key])
    if "official_outcome" in row and row["official_outcome"] is not None:
        return int(row["official_outcome"]) > 0
    winner = row.get("winner")
    if winner is not None and winner != "":
        seat = int(row.get("seat", 0) or 0)
        if isinstance(winner, (int, np.integer)):
            return int(winner) == seat
        w_str = str(winner).strip().lower()
        if w_str.isdigit():
            return int(w_str) == seat
        if w_str in ("human", "player", "seat0", "seat_0", "agent"):
            return True
        if w_str in ("ai", "rival", "none", "timeout", "cutoff"):
            return False
    return False


def row_cap_lost(row: Mapping[str, Any]) -> bool:
    """Resolve capital loss across `cap_lost`, `capital_lost`, and `cap_kept` fields."""
    if "cap_lost" in row and row["cap_lost"] is not None:
        return bool(row["cap_lost"])
    if "capital_lost" in row and row["capital_lost"] is not None:
        return bool(row["capital_lost"])
    if "cap_kept" in row and row["cap_kept"] is not None:
        return not bool(row["cap_kept"])
    return False


def _extract_snapshot_num(row: Mapping[str, Any], snap_key: str, field: str, direct_key: str) -> Optional[float]:
    if direct_key in row and row[direct_key] is not None:
        return _opt_float(row[direct_key])
    snaps = row.get("snapshots")
    if isinstance(snaps, Mapping):
        blk = snaps.get(snap_key)
        if isinstance(blk, Mapping) and blk.get(field) is not None:
            return _opt_float(blk.get(field))
    return None


def _normalize_difficulty(raw: Any) -> str:
    s = str(raw or "unknown").strip().lower().replace("-", "_").replace(" ", "_")
    return s or "unknown"


def _normalize_map(raw: Any) -> str:
    s = str(raw or "unknown").strip()
    if not s:
        return "Unknown"
    low = s.lower()
    if low == "pangaea":
        return "Pangaea"
    if low == "continents":
        return "Continents"
    if low == "archipelago":
        return "Archipelago"
    return s


# ============================================================================
# 2. Causal Failure-Mode Classifier (Single Lost Game)
# ============================================================================

def classify_loss_failure_mode(game_row: Mapping[str, Any]) -> Dict[str, Any]:
    """Classify one valid FoW-clean lost game into an interpretable Civ V failure category.

    Returns a structured diagnostic record containing:
      - `failure_mode`: one of `FAILURE_MODES` (or `"win"` if the game was won)
      - `recommended_intervention`: one of `INTERVENTIONS` (or `None` for wins)
      - `diagnostic_reason`: concise metric-grounded explanation
      - `heuristic_fork_turn`: suggested pre-failure counterfactual fork turn
      - `severity_score`: normalized priority weight in `(0, 1]`
      - `metrics`: extracted key telemetry used for attribution

    Raises `ValueError` if the game violates zero-leak FoW (`cp_leak != 0`) or validity gates.
    """
    ok, err = check_fow_and_validity(game_row)
    if not ok:
        raise ValueError(f"Refusing to classify invalid/non-FoW-clean game row (reason={err})")

    if row_is_win(game_row):
        return {
            "failure_mode": "win",
            "recommended_intervention": None,
            "diagnostic_reason": "Game won by agent; no loss failure mode.",
            "heuristic_fork_turn": None,
            "severity_score": 0.0,
            "metrics": {},
        }

    end_turn = _opt_int(game_row.get("end_turn"))
    if end_turn is None:
        end_turn = _opt_int(game_row.get("turn")) or 0
    cap_lost = row_cap_lost(game_row)
    cap_loss_turn = _opt_int(game_row.get("cap_loss_turn", game_row.get("first_capital_loss_turn")))
    eff_cap_turn = cap_loss_turn if (cap_loss_turn is not None and cap_loss_turn > 0) else end_turn

    kills = int(
        game_row.get(
            "major_combat_kills",
            game_row.get(
                "kills",
                int(game_row.get("units_killed_land", 0) or 0)
                + int(game_row.get("units_killed_naval", 0) or 0)
                + int(game_row.get("units_killed_embarked", 0) or 0),
            ),
        )
        or 0
    )
    losses = int(
        game_row.get(
            "major_combat_losses",
            game_row.get(
                "losses",
                int(game_row.get("units_lost_land", 0) or 0)
                + int(game_row.get("units_lost_naval", 0) or 0)
                + int(game_row.get("units_lost_embarked", 0) or 0),
            ),
        )
        or 0
    )
    embarked_losses = int(
        game_row.get("units_lost_embarked", game_row.get("embarked_losses", 0)) or 0
    )
    naval_losses = int(game_row.get("units_lost_naval", game_row.get("naval_losses", 0)) or 0)
    naval_kills = int(game_row.get("units_killed_naval", game_row.get("naval_kills", 0)) or 0)

    bankrupt_turns = int(game_row.get("bankrupt_turns", 0) or 0)
    first_bankrupt_turn = _opt_int(game_row.get("first_bankrupt_turn"))
    min_gpt = _opt_float(game_row.get("min_gpt"))
    if min_gpt is None:
        min_gpt = 0.0
    unhappy_turns = int(game_row.get("unhappy_turns", 0) or 0)

    edu_turn = _opt_int(game_row.get("edu_turn"))
    plastics_turn = _opt_int(game_row.get("plastics_turn"))
    apollo_done_turn = _opt_int(game_row.get("apollo_done_turn"))
    rocketry_turn = _opt_int(game_row.get("rocketry_turn"))
    t150_sci = _extract_snapshot_num(game_row, "t150", "sci", "t150_sci")
    t200_sci = _extract_snapshot_num(game_row, "t200", "sci", "t200_sci")
    t100_cities = _extract_snapshot_num(game_row, "t100", "cities", "t100_cities")
    t200_cities = _extract_snapshot_num(game_row, "t200", "cities", "t200_cities")

    cities_lost = int(game_row.get("cities_lost", 0) or 0)
    cities_captured = int(game_row.get("cities_captured", 0) or 0)
    dows_recv = int(game_row.get("seat_dows_received", game_row.get("seat_dows", 0)) or 0)
    rival_win = bool(game_row.get("rival_win", False))
    victory_type = str(game_row.get("victory_type", "") or "").strip().upper()
    map_name = _normalize_map(game_row.get("map"))
    is_water_map = map_name.lower() in ("archipelago", "continents", "small continents", "islands")

    metrics = {
        "end_turn": end_turn,
        "cap_lost": cap_lost,
        "cap_loss_turn": cap_loss_turn,
        "kills": kills,
        "losses": losses,
        "embarked_losses": embarked_losses,
        "naval_losses": naval_losses,
        "bankrupt_turns": bankrupt_turns,
        "min_gpt": round(min_gpt, 2),
        "unhappy_turns": unhappy_turns,
        "edu_turn": edu_turn,
        "plastics_turn": plastics_turn,
        "apollo_done_turn": apollo_done_turn,
        "t150_sci": t150_sci,
        "t200_sci": t200_sci,
        "cities_lost": cities_lost,
        "dows_received": dows_recv,
    }

    def _result(mode: str, reason: str, fork_turn: int, severity: float) -> Dict[str, Any]:
        return {
            "failure_mode": mode,
            "recommended_intervention": FAILURE_TO_INTERVENTION[mode],
            "diagnostic_reason": reason,
            "heuristic_fork_turn": max(1, int(fork_turn)),
            "severity_score": round(float(np.clip(severity, 0.1, 1.0)), 4),
            "metrics": metrics,
        }

    # 1. Early Conquest / DoW Collapse (capital fell or eliminated <= T140)
    if (cap_lost and 0 < eff_cap_turn <= 140) or (
        not cap_lost and 0 < end_turn <= 130 and (cities_lost > 0 or dows_recv > 0)
    ):
        fork_t = max(20, eff_cap_turn - 25)
        reason = (
            f"Early conquest collapse by T{eff_cap_turn} "
            f"(cap_lost={cap_lost}, kills/losses={kills}/{losses}, dows={dows_recv})."
        )
        return _result("early_conquest_dow", reason, fork_t, 0.95)

    # 2. Embarked / Naval Bleed (un-escorted water crossings or catastrophic naval attrition)
    embarked_share = float(embarked_losses) / max(1.0, float(losses))
    if embarked_losses >= 4 or (embarked_losses >= 3 and embarked_share >= 0.25) or (
        is_water_map and naval_losses >= 6 and naval_losses > int(1.5 * max(1, naval_kills))
    ):
        fork_t = max(40, (eff_cap_turn if cap_lost and eff_cap_turn > 0 else end_turn) - 30)
        reason = (
            f"Naval/embarked unit bleed on {map_name}: embarked_losses={embarked_losses}, "
            f"naval_losses={naval_losses} vs naval_kills={naval_kills} (total losses={losses})."
        )
        return _result("embarked_naval_bleed", reason, fork_t, 0.86)

    # 3. Midgame / Late Capital Loss (> T140 or capital fall without early DoW)
    if cap_lost or (cities_lost >= 2 and end_turn <= 260 and losses > int(1.3 * max(1, kills))):
        ref_t = eff_cap_turn if eff_cap_turn > 0 else max(150, end_turn)
        fork_t = max(50, ref_t - 30)
        reason = (
            f"Mid/late capital collapse around T{ref_t} "
            f"(cap_lost={cap_lost}, cities_lost={cities_lost}, kills/losses={kills}/{losses})."
        )
        return _result("midgame_capital_loss", reason, fork_t, 0.90)

    # 4. Bankruptcy Spiral Collapse
    if bankrupt_turns >= 20 or (bankrupt_turns >= 12 and min_gpt <= -15.0):
        fork_t = (
            max(25, first_bankrupt_turn - 15)
            if first_bankrupt_turn is not None and first_bankrupt_turn > 0
            else max(40, int(0.45 * max(80, end_turn)))
        )
        reason = (
            f"Economic bankruptcy collapse: {bankrupt_turns} bankrupt turns "
            f"(min_gpt={min_gpt:.1f}, first_bankrupt_turn={first_bankrupt_turn})."
        )
        return _result("bankruptcy_collapse", reason, fork_t, 0.84)

    # 5. Chronic Happiness Collapse
    if unhappy_turns >= 25:
        fork_t = max(35, int(0.40 * max(90, end_turn)))
        reason = (
            f"Chronic happiness collapse: {unhappy_turns} unhappy turns suppressing growth/combat."
        )
        return _result("happiness_collapse", reason, fork_t, 0.80)

    # 6. Late Victory Race Loss (reached competitive endgame / Space window yet failed to close)
    reached_endgame = (
        apollo_done_turn is not None
        or plastics_turn is not None
        or rocketry_turn is not None
        or (t200_sci is not None and t200_sci >= 220.0)
        or (t150_sci is not None and t150_sci >= 140.0 and end_turn >= 250)
        or (edu_turn is not None and edu_turn <= 130 and (end_turn >= 260 or rival_win))
    )
    if reached_endgame:
        ref_t = (
            plastics_turn
            if plastics_turn is not None
            else (apollo_done_turn - 20 if apollo_done_turn is not None else max(180, end_turn - 45))
        )
        fork_t = max(140, ref_t - 15)
        reason = (
            f"Lost late victory race at T{end_turn} (victory_type={victory_type or 'LOSS'}, "
            f"plastics_turn={plastics_turn}, apollo_done_turn={apollo_done_turn}, "
            f"t200_sci={t200_sci})."
        )
        return _result("late_victory_race_loss", reason, fork_t, 0.88)

    # 7. Science Tempo Lag (slow Education / weak T150-T200 science curve)
    sci_lag = (
        (edu_turn is not None and edu_turn > 130)
        or (t150_sci is not None and 0.0 < t150_sci < 110.0)
        or (t200_sci is not None and 0.0 < t200_sci < 200.0)
        or (edu_turn is None and end_turn >= 160 and (t150_sci is None or t150_sci < 120.0))
    )
    if sci_lag:
        fork_t = max(35, min(95, (edu_turn - 35) if edu_turn is not None else 75))
        reason = (
            f"Science tempo lag: edu_turn={edu_turn}, t150_sci={t150_sci}, "
            f"t200_sci={t200_sci} (end_turn={end_turn})."
        )
        return _result("science_tempo_lag", reason, fork_t, 0.78)

    # 8. Passive Turtling (survived without collapse, failed to expand or contest win condition)
    fork_t = max(55, min(140, int(0.45 * max(120, end_turn))))
    reason = (
        f"Passive turtling loss at T{end_turn}: no collapse, low expansion/pressure "
        f"(t100_cities={t100_cities}, t200_cities={t200_cities}, "
        f"kills/losses={kills}/{losses}, cities_captured={cities_captured})."
    )
    return _result("passive_turtling", reason, fork_t, 0.70)


# ============================================================================
# 3. Value-Critic Turning-Point Discovery (Earliest Consequential Pivot)
# ============================================================================

def _normalize_shard_rows(
    shard_rows: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    n_expected: int,
) -> Dict[str, np.ndarray]:
    """Normalize either an `.npz`/array dict OR a list of per-row dicts into aligned arrays."""
    if isinstance(shard_rows, Mapping):
        turns = np.asarray(shard_rows["turn"], dtype=np.int32)
        if len(turns) != n_expected:
            raise ValueError(f"shard_rows length {len(turns)} != critic_win_probs length {n_expected}")
        if "source_seed" in shard_rows:
            seeds = np.asarray(shard_rows["source_seed"], dtype=np.int64)
        elif "seed" in shard_rows:
            seeds = np.asarray(shard_rows["seed"], dtype=np.int64)
        else:
            seeds = np.zeros(n_expected, dtype=np.int64)
        ep_ids = (
            np.asarray(shard_rows["episode_id"], dtype=np.int64)
            if "episode_id" in shard_rows
            else seeds.copy()
        )
        outcomes = (
            np.asarray(shard_rows["official_outcome"], dtype=np.int8)
            if "official_outcome" in shard_rows
            else np.zeros(n_expected, dtype=np.int8)
        )
        diff_ids = (
            np.asarray(shard_rows["diff_id"], dtype=np.int32)
            if "diff_id" in shard_rows
            else np.full(n_expected, -1, dtype=np.int32)
        )
        return {
            "turn": turns,
            "seed": seeds,
            "episode_id": ep_ids,
            "official_outcome": outcomes,
            "diff_id": diff_ids,
        }

    rows = list(shard_rows)
    if len(rows) != n_expected:
        raise ValueError(f"shard_rows length {len(rows)} != critic_win_probs length {n_expected}")
    turns = np.array([int(r.get("turn", 0)) for r in rows], dtype=np.int32)
    seeds = np.array([int(r.get("source_seed", r.get("seed", 0))) for r in rows], dtype=np.int64)
    ep_ids = np.array(
        [int(r.get("episode_id", r.get("source_seed", r.get("seed", 0)))) for r in rows],
        dtype=np.int64,
    )
    outcomes = np.array(
        [
            int(r["official_outcome"])
            if "official_outcome" in r and r["official_outcome"] is not None
            else (1 if row_is_win(r) else 0)
            for r in rows
        ],
        dtype=np.int8,
    )
    diff_ids = np.array([int(r.get("diff_id", -1)) for r in rows], dtype=np.int32)
    return {
        "turn": turns,
        "seed": seeds,
        "episode_id": ep_ids,
        "official_outcome": outcomes,
        "diff_id": diff_ids,
    }


def find_critic_turning_points(
    shard_rows: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    critic_win_probs: Sequence[float] | np.ndarray,
    critic_cap_risk_20t: Optional[Sequence[float] | np.ndarray] = None,
    *,
    horizon: int = 15,
    top_k: int = 5,
    cap_risk_threshold: float = 0.50,
    min_v_drop: float = 0.12,
    fork_lead_turns: int = 5,
) -> Dict[str, Any]:
    """Locate the earliest consequential turning point per lost game from Value Critic trajectories.

    Methodology (long-horizon imperfect-information credit assignment):
      - Deduplicates multiple decisions within the same `(episode_id, turn)` using mean `V_win`
        and max `cap_risk_20t`.
      - Filters strictly to lost episodes (`official_outcome <= 0`) and rejects protected seeds
        (`970001..970072` & `900001..900036`).
      - For each turn `t_i`, computes:
          1. **Sustained `V_win` drop** over `[t_i + horizon, t_i + horizon + 5]` to ignore
             one-turn critic noise.
          2. **Critical `cap_risk_20t` threshold crossing** (`>= cap_risk_threshold`) and peak
             risk surge inside `(t_i, t_i + horizon]`.
          3. **Recoverability-weighted consequence score** so an early drop from `0.55 -> 0.22`
             ranks above an already-doomed late drop from `0.06 -> 0.01`.
      - Identifies the **earliest significant turning point** per episode and sets
        `recommended_fork_turn = max(1, turning_point_turn - fork_lead_turns)` so a FoW-safe
        counterfactual teacher branches just before the fatal commitment.
    """
    win_p = np.asarray(critic_win_probs, dtype=np.float64).reshape(-1)
    n = int(win_p.shape[0])
    if n == 0:
        return {
            "n_episodes_analyzed": 0,
            "n_protected_skipped": 0,
            "horizon": int(horizon),
            "episodes": [],
            "by_seed": {},
        }
    if critic_cap_risk_20t is not None:
        cap_r = np.asarray(critic_cap_risk_20t, dtype=np.float64).reshape(-1)
        if cap_r.shape[0] != n:
            raise ValueError(
                f"critic_cap_risk_20t length {cap_r.shape[0]} != critic_win_probs length {n}"
            )
    else:
        cap_r = None

    meta = _normalize_shard_rows(shard_rows, n)
    h = max(1, int(horizon))
    k_top = max(1, int(top_k))
    lead = max(0, int(fork_lead_turns))

    # Group row indices by episode_id
    ep_groups: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        ep_groups[int(meta["episode_id"][idx])].append(idx)

    episodes_out: List[Dict[str, Any]] = []
    by_seed: Dict[int, Dict[str, Any]] = {}
    n_protected_skipped = 0

    for ep_id, idxs in sorted(ep_groups.items()):
        idx_arr = np.asarray(idxs, dtype=np.int64)
        seed = int(meta["seed"][idx_arr[0]])
        prot, _ = is_protected_seed(seed)
        if prot:
            n_protected_skipped += 1
            continue
        # Only analyze lost episodes (official_outcome <= 0)
        if int(np.max(meta["official_outcome"][idx_arr])) > 0:
            continue

        # Aggregate per unique turn in ascending order
        turn_vals = meta["turn"][idx_arr]
        uniq_turns = np.unique(turn_vals)
        if uniq_turns.size < 2:
            continue

        t_list = uniq_turns.astype(np.int64)
        v_list = np.empty(t_list.size, dtype=np.float64)
        r_list = np.zeros(t_list.size, dtype=np.float64) if cap_r is not None else None
        for pos, t_val in enumerate(t_list):
            sel = idx_arr[turn_vals == t_val]
            v_list[pos] = float(np.mean(win_p[sel]))
            if r_list is not None and cap_r is not None:
                r_list[pos] = float(np.max(cap_r[sel]))

        candidates: List[Dict[str, Any]] = []
        for i in range(t_list.size - 1):
            ti = int(t_list[i])
            vi = float(v_list[i])

            # Locate horizon anchor j: first turn >= ti + h, else last turn in episode
            j = int(np.searchsorted(t_list, ti + h, side="left"))
            if j >= t_list.size:
                j = t_list.size - 1
            if j <= i:
                continue
            tj = int(t_list[j])

            # Sustained post-horizon window [tj, tj + min(5, h)] to suppress 1-turn noise
            post_end = int(np.searchsorted(t_list, tj + min(5, h), side="right"))
            post_slice = v_list[j:max(j + 1, post_end)]
            v_after = float(np.mean(post_slice))
            sustained_drop = max(0.0, vi - v_after)

            risk_before = float(r_list[i]) if r_list is not None else 0.0
            risk_peak = float(np.max(r_list[i + 1 : j + 1])) if r_list is not None else 0.0
            risk_rise = max(0.0, risk_peak - risk_before) if r_list is not None else 0.0
            risk_crossed = bool(
                r_list is not None
                and risk_before < float(cap_risk_threshold)
                and risk_peak >= float(cap_risk_threshold)
            )
            # Also catch when risk first crosses threshold right at ti
            if (
                r_list is not None
                and risk_before >= float(cap_risk_threshold)
                and (i == 0 or float(r_list[i - 1]) < float(cap_risk_threshold))
            ):
                risk_crossed = True
                risk_peak = max(risk_peak, risk_before)
                risk_rise = max(risk_rise, risk_before - (float(r_list[i - 1]) if i > 0 else 0.0))

            # Recoverability factor: prioritize decisions where the agent still had real win equity
            recoverability = float(np.clip(vi / 0.25, 0.20, 1.0))
            consequence_score = (sustained_drop + 0.60 * risk_rise) * recoverability
            if risk_crossed:
                consequence_score += 0.15 * recoverability

            trigger = (
                "v_drop_and_cap_risk"
                if (sustained_drop >= float(min_v_drop) and risk_crossed)
                else (
                    "cap_risk_threshold"
                    if risk_crossed
                    else ("sustained_v_drop" if sustained_drop >= float(min_v_drop) else "gradual_drift")
                )
            )
            candidates.append(
                {
                    "turn": ti,
                    "horizon_turn": tj,
                    "recommended_fork_turn": max(1, ti - lead),
                    "v_win_before": round(vi, 5),
                    "v_win_after": round(v_after, 5),
                    "sustained_v_drop": round(sustained_drop, 5),
                    "cap_risk_before": round(risk_before, 5) if r_list is not None else None,
                    "cap_risk_peak": round(risk_peak, 5) if r_list is not None else None,
                    "cap_risk_rise": round(risk_rise, 5) if r_list is not None else None,
                    "cap_risk_crossed": risk_crossed,
                    "recoverability": round(recoverability, 4),
                    "consequence_score": round(consequence_score, 5),
                    "trigger": trigger,
                }
            )

        if not candidates:
            continue

        # Earliest significant turning point (sustained drop >= min_v_drop OR critical cap_risk crossing)
        significant = [
            c
            for c in candidates
            if c["sustained_v_drop"] >= float(min_v_drop) or c["cap_risk_crossed"]
        ]
        by_score = sorted(candidates, key=lambda c: (-c["consequence_score"], c["turn"]))
        sharpest = by_score[0]
        earliest = min(significant, key=lambda c: c["turn"]) if significant else sharpest

        ep_rec: Dict[str, Any] = {
            "episode_id": ep_id,
            "seed": seed,
            "diff_id": int(meta["diff_id"][idx_arr[0]]),
            "n_turns": int(t_list.size),
            "first_turn": int(t_list[0]),
            "last_turn": int(t_list[-1]),
            "earliest_turning_point": earliest,
            "sharpest_turning_point": sharpest,
            "turning_point_turn": int(earliest["turn"]),
            "recommended_fork_turn": int(earliest["recommended_fork_turn"]),
            "top_candidates": by_score[:k_top],
        }
        episodes_out.append(ep_rec)

        # Keep the highest-consequence episode record per seed for quick triage joining
        prev = by_seed.get(seed)
        if prev is None or (
            ep_rec["earliest_turning_point"]["consequence_score"]
            > prev["earliest_turning_point"]["consequence_score"]
        ):
            by_seed[seed] = ep_rec

    episodes_out.sort(
        key=lambda e: (-float(e["earliest_turning_point"]["consequence_score"]), int(e["seed"]))
    )
    return {
        "n_episodes_analyzed": len(episodes_out),
        "n_protected_skipped": n_protected_skipped,
        "horizon": h,
        "cap_risk_threshold": float(cap_risk_threshold),
        "min_v_drop": float(min_v_drop),
        "episodes": episodes_out,
        "by_seed": {str(k): v for k, v in by_seed.items()},
    }


def score_shards_with_critic(
    shard_paths: Sequence[Path],
    critic_pt: Path,
    critic_base_ckpt: Path,
    *,
    horizon: int = 15,
    top_k: int = 5,
    max_rows_per_shard: int = 0,
    batch_size: int = 256,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run frozen `PureCivFormerValueCritic` inference on FoW `.npz` shards and discover turning points."""
    import torch
    import fc_critic_awr_distill as critic_awr
    import fc_train_value_critic as vc

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"
    critic = critic_awr.load_frozen_value_critic(Path(critic_pt), Path(critic_base_ckpt), device=dev)

    chunks: List[Dict[str, np.ndarray]] = []
    req_keys = (
        "world_feat",
        "world_type",
        "world_mask",
        "world_hex_qr",
        "world_rel_packed",
        "mem_prev",
        "turn",
        "diff_id",
        "source_seed",
        "episode_id",
        "official_outcome",
        "world_len",
        "map_w",
    )
    for sp in shard_paths:
        with np.load(str(sp), allow_pickle=False) as z:
            n_tot = int(z["turn"].shape[0])
            sl_end = min(n_tot, int(max_rows_per_shard)) if max_rows_per_shard > 0 else n_tot
            d = {k: np.asarray(z[k][:sl_end]) for k in req_keys if k in z.files}
            if "turn" not in d or len(d["turn"]) == 0:
                continue
            chunks.append(d)

    if not chunks:
        return find_critic_turning_points({"turn": np.zeros(0, dtype=np.int32)}, np.zeros(0))

    l_max = max(int(c["world_feat"].shape[1]) for c in chunks)
    padded = [vc._pad_world_arrays_to_lmax(dict(c), l_max) for c in chunks]
    common = set.intersection(*(set(c.keys()) for c in padded))
    batch = {k: np.concatenate([c[k] for c in padded], axis=0) for k in common}

    win_logits, cap_logits = vc._predict_all(
        critic, batch, device=dev, batch_size=batch_size, use_bf16=use_bf16
    )
    win_prob = 1.0 / (1.0 + np.exp(-np.clip(win_logits, -30.0, 30.0)))
    cap_prob = 1.0 / (1.0 + np.exp(-np.clip(cap_logits, -30.0, 30.0)))

    return find_critic_turning_points(
        batch,
        win_prob,
        cap_prob,
        horizon=horizon,
        top_k=top_k,
    )


# ============================================================================
# 4. Full Causal Triage Report & FoW-Safe Counterfactual Teacher Manifest
# ============================================================================

def _aggregate_group(rows_with_diag: Sequence[Tuple[Mapping[str, Any], Dict[str, Any]]]) -> Dict[str, Any]:
    n_total = len(rows_with_diag)
    wins = sum(1 for _, d in rows_with_diag if d["failure_mode"] == "win")
    losses = n_total - wins
    mode_counts = Counter(
        d["failure_mode"] for _, d in rows_with_diag if d["failure_mode"] != "win"
    )
    interv_counts = Counter(
        d["recommended_intervention"]
        for _, d in rows_with_diag
        if d["recommended_intervention"] is not None
    )
    mode_shares = {
        m: round(float(c) / max(1, losses), 4) for m, c in mode_counts.most_common()
    }
    interv_shares = {
        iv: round(float(c) / max(1, losses), 4) for iv, c in interv_counts.most_common()
    }
    top_mode = mode_counts.most_common(1)[0][0] if mode_counts else None
    top_interv = interv_counts.most_common(1)[0][0] if interv_counts else None
    return {
        "n_valid_games": n_total,
        "n_wins": wins,
        "n_losses": losses,
        "win_rate": round(float(wins) / max(1, n_total), 5),
        "failure_mode_counts": dict(mode_counts),
        "failure_mode_shares": mode_shares,
        "intervention_counts": dict(interv_counts),
        "intervention_shares": interv_shares,
        "top_failure_mode": top_mode,
        "top_intervention": top_interv,
    }


def _difficulty_matches(row_diff: str, allowed: Optional[set[str]]) -> bool:
    if allowed is None:
        return True
    if row_diff in allowed:
        return True
    # Non-sealed "deity" rows correspond to Dev Deity (sealed Deity is always rejected beforehand).
    if "dev_deity" in allowed and row_diff == "deity":
        return True
    if "deity" in allowed and row_diff == "dev_deity":
        return True
    return False


def _lookup_turning_point(
    tp_map: Optional[Mapping[Any, Any]],
    seed: int,
    difficulty: str,
) -> Optional[Mapping[str, Any]]:
    if not tp_map:
        return None
    for key in ((difficulty, seed), f"{difficulty}:{seed}", seed, str(seed)):
        if key in tp_map and isinstance(tp_map[key], Mapping):
            return tp_map[key]
    return None


def build_causal_triage_report(
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    max_targets: int = 30,
    include_difficulties: Optional[Iterable[str]] = None,
    turning_points_by_seed: Optional[Mapping[Any, Any]] = None,
) -> Dict[str, Any]:
    """Build a FoW-verified causal loss triage report and prioritized counterfactual manifest.

    Strictly enforces:
      - `cp_leak == 0` and valid run checks (`summary_valid != False`, `rc == 0`)
      - Zero contamination from protected promotion (`970001..970072`) or sealed Deity
        (`900001..900036`) panels
      - Search-free inference discipline: manifest targets are tagged for FoW-safe teacher
        counterfactual rollouts distilled back into search-free `PureCivFormer`.
    """
    allowed_diffs: Optional[set[str]] = (
        {_normalize_difficulty(d) for d in include_difficulties}
        if include_difficulties is not None
        else None
    )

    rejections: Counter[str] = Counter()
    accepted: List[Tuple[Mapping[str, Any], Dict[str, Any]]] = []
    by_diff_bucket: Dict[str, List[Tuple[Mapping[str, Any], Dict[str, Any]]]] = defaultdict(list)
    by_map_bucket: Dict[str, List[Tuple[Mapping[str, Any], Dict[str, Any]]]] = defaultdict(list)
    dev_deity_bucket: List[Tuple[Mapping[str, Any], Dict[str, Any]]] = []

    for row in eval_rows:
        ok, err = check_fow_and_validity(row)
        if not ok:
            rejections[err or "invalid_row"] += 1
            continue
        if "seed" not in row or row["seed"] is None:
            rejections["missing_seed"] += 1
            continue
        seed = int(row["seed"])
        prot, panel_reason = is_protected_seed(seed)
        if prot:
            rejections[panel_reason or "protected_panel"] += 1
            continue

        diff = _normalize_difficulty(row.get("difficulty"))
        if not _difficulty_matches(diff, allowed_diffs):
            rejections["filtered_difficulty"] += 1
            continue

        diag = classify_loss_failure_mode(row)
        pair = (row, diag)
        accepted.append(pair)
        by_diff_bucket[diff].append(pair)
        by_map_bucket[_normalize_map(row.get("map"))].append(pair)
        if diff in ("deity", "dev_deity"):
            dev_deity_bucket.append(pair)

    overall = _aggregate_group(accepted)
    by_difficulty = {d: _aggregate_group(items) for d, items in sorted(by_diff_bucket.items())}
    by_map = {m: _aggregate_group(items) for m, items in sorted(by_map_bucket.items())}
    dev_deity_summary = _aggregate_group(dev_deity_bucket)

    # Compute failure-mode share bonus so systemic failure clusters get higher distillation priority
    mode_shares = overall["failure_mode_shares"]

    # Build prioritized FoW-safe Counterfactual Intervention & Search-Teacher Manifest
    raw_targets: List[Dict[str, Any]] = []
    for row, diag in accepted:
        if diag["failure_mode"] == "win":
            continue
        seed = int(row["seed"])
        diff = _normalize_difficulty(row.get("difficulty"))
        map_name = _normalize_map(row.get("map"))
        tp = _lookup_turning_point(turning_points_by_seed, seed, diff)

        critic_tp_score = 0.0
        tp_turn: Optional[int] = None
        v_before: Optional[float] = None
        v_after: Optional[float] = None
        cap_risk_peak: Optional[float] = None
        tp_trigger: Optional[str] = None
        if tp is not None:
            earliest = tp.get("earliest_turning_point", tp)
            tp_turn = _opt_int(earliest.get("turn", tp.get("turning_point_turn")))
            fork_turn = _opt_int(
                earliest.get("recommended_fork_turn", tp.get("recommended_fork_turn"))
            ) or int(diag["heuristic_fork_turn"])
            critic_tp_score = float(earliest.get("consequence_score", 0.0) or 0.0)
            v_before = _opt_float(earliest.get("v_win_before"))
            v_after = _opt_float(earliest.get("v_win_after"))
            cap_risk_peak = _opt_float(earliest.get("cap_risk_peak"))
            tp_trigger = str(earliest.get("trigger", "value_critic"))
            tp_source = "value_critic"
        else:
            fork_turn = int(diag["heuristic_fork_turn"])
            tp_source = "telemetry_heuristic"

        diff_w = _DIFFICULTY_PRIORITY_WEIGHT.get(diff, 1.0)
        cluster_share = float(mode_shares.get(diag["failure_mode"], 0.0))
        priority_score = (
            float(diag["severity_score"]) * diff_w
            + 0.35 * cluster_share
            + 0.85 * critic_tp_score
        )

        raw_targets.append(
            {
                "seed": seed,
                "map": map_name,
                "difficulty": diff,
                "is_dev_deity": diff in ("deity", "dev_deity"),
                "failure_mode": diag["failure_mode"],
                "recommended_intervention": diag["recommended_intervention"],
                "diagnostic_reason": diag["diagnostic_reason"],
                "fork_turn": int(fork_turn),
                "turning_point_turn": tp_turn,
                "turning_point_source": tp_source,
                "turning_point_trigger": tp_trigger,
                "critic_consequence_score": round(critic_tp_score, 5) if tp is not None else None,
                "critic_v_win_before": v_before,
                "critic_v_win_after": v_after,
                "critic_cap_risk_peak": cap_risk_peak,
                "end_turn": diag["metrics"]["end_turn"],
                "cap_lost": diag["metrics"]["cap_lost"],
                "priority_score": round(priority_score, 5),
                "fow_safe": True,
                "teacher_distillation_mode": "fow_safe_ismcts_to_search_free_student",
            }
        )

    raw_targets.sort(
        key=lambda t: (-float(t["priority_score"]), int(t["fork_turn"]), int(t["seed"]))
    )
    limit = max(0, int(max_targets))
    top_targets = raw_targets[:limit]

    return {
        "schema_version": "causal_loss_triage_v1",
        "fow_policy": "strict_zero_cp_leak_search_free_student_distillation",
        "protected_panels_excluded": {
            "promotion_panel": [PROMOTION_PANEL_MIN, PROMOTION_PANEL_MAX],
            "sealed_deity": [SEALED_DEITY_MIN, SEALED_DEITY_MAX],
        },
        "input_rows": len(eval_rows),
        "rejected_rows_total": int(sum(rejections.values())),
        "rejections_by_reason": dict(rejections),
        "summary": overall,
        "dev_deity_summary": dev_deity_summary,
        "by_difficulty": by_difficulty,
        "by_map": by_map,
        "n_counterfactual_targets": len(top_targets),
        "top_counterfactual_targets": top_targets,
    }


def load_eval_jsonl_files(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in paths:
        with Path(p).open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rows.append(json.loads(s))
    return rows


def format_concise_summary(report: Mapping[str, Any], out_json: Optional[Path] = None) -> str:
    """Format an actionable <=10-line summary for the Director & Council."""
    s = report["summary"]
    dd = report["dev_deity_summary"]
    rej = report["rejections_by_reason"]
    modes_str = ", ".join(
        f"{m}={c} ({100.0 * s['failure_mode_shares'].get(m, 0.0):.0f}%)"
        for m, c in list(s["failure_mode_counts"].items())[:4]
    ) or "none"
    interv_str = ", ".join(
        f"{iv}={c}" for iv, c in list(s["intervention_counts"].items())[:3]
    ) or "none"
    dd_str = (
        f"{dd['n_wins']}/{dd['n_valid_games']} WR ({100.0 * dd['win_rate']:.1f}%), "
        f"top_loss={dd['top_failure_mode']} -> {dd['top_intervention']}"
        if dd["n_valid_games"] > 0
        else "0 games"
    )
    targets = report.get("top_counterfactual_targets", [])
    top_t = (
        f"seed={targets[0]['seed']} ({targets[0]['difficulty']}/{targets[0]['map']}) "
        f"fork=T{targets[0]['fork_turn']} [{targets[0]['failure_mode']} -> {targets[0]['recommended_intervention']}] "
        f"src={targets[0]['turning_point_source']}"
        if targets
        else "none"
    )
    lines = [
        f"CAUSAL LOSS TRIAGE | valid={s['n_valid_games']} (wins={s['n_wins']}, losses={s['n_losses']}, WR={100.0 * s['win_rate']:.1f}%) | rejected={report['rejected_rows_total']} {rej}",
        f"Top Failure Modes  | {modes_str}",
        f"Top Interventions  | {interv_str}",
        f"Dev Deity Slice    | {dd_str}",
        f"Top CF Target      | {top_t}",
        f"Manifest Ready     | {report['n_counterfactual_targets']} FoW-safe targets -> search-free student distillation"
        + (f" ({out_json})" if out_json is not None else ""),
    ]
    return "\n".join(lines)


# ============================================================================
# 5. CLI Entrypoint
# ============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Automated Causal Loss-Turning-Point Triage & FoW-Safe Counterfactual Manifest"
    )
    parser.add_argument(
        "--eval-jsonl",
        nargs="+",
        type=Path,
        required=True,
        help="One or more eval_games.jsonl files to triage",
    )
    parser.add_argument(
        "--shards",
        nargs="*",
        type=Path,
        default=(),
        help="Optional FoW .npz trajectory shards for Value-Critic turning-point localization",
    )
    parser.add_argument(
        "--critic-pt",
        type=Path,
        default=None,
        help="Optional PureCivFormerValueCritic .pt checkpoint",
    )
    parser.add_argument(
        "--critic-base",
        type=Path,
        default=None,
        help="Base .cvfc checkpoint paired with --critic-pt",
    )
    parser.add_argument("--horizon", type=int, default=15, help="Critic turning-point lookahead turns")
    parser.add_argument("--top-k", type=int, default=5, help="Top candidate turning points per episode")
    parser.add_argument("--max-targets", type=int, default=30, help="Max counterfactual targets in manifest")
    parser.add_argument(
        "--difficulties",
        nargs="*",
        default=None,
        help="Optional difficulty filter (e.g. emperor immortal dev_deity)",
    )
    parser.add_argument("--max-rows-per-shard", type=int, default=0)
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON report path")

    args = parser.parse_args(argv)
    eval_rows = load_eval_jsonl_files(args.eval_jsonl)

    tp_report: Optional[Dict[str, Any]] = None
    tp_by_seed: Optional[Dict[str, Any]] = None
    if args.shards and args.critic_pt is not None:
        if args.critic_base is None:
            raise SystemExit("--critic-base is required when --critic-pt is provided")
        tp_report = score_shards_with_critic(
            args.shards,
            args.critic_pt,
            args.critic_base,
            horizon=args.horizon,
            top_k=args.top_k,
            max_rows_per_shard=args.max_rows_per_shard,
        )
        tp_by_seed = tp_report.get("by_seed")

    report = build_causal_triage_report(
        eval_rows,
        max_targets=args.max_targets,
        include_difficulties=args.difficulties,
        turning_points_by_seed=tp_by_seed,
    )
    if tp_report is not None:
        report["critic_turning_points"] = tp_report

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(format_concise_summary(report, out_json=args.out_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
