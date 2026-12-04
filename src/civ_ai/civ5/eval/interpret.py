#!/usr/bin/env python3
"""Behavioral Interpretability Suite for Civ 5 Neural AI v2 & v3-SimBa.

Reads v2/v3 `.cvtraj` / `.bin` trajectory files (20-byte `TRA2` TrajHeader
`<IHBBBBBBff` contract, 48D Deity Eyes state `s[48]`) plus optional sibling
game CSV/JSON logs (`summary.csv`, `wars.csv`, `events.csv`, `job.json`) and
optional `--checkpoint` (`v3-SimBa` `.pt` or `CVN3` `.cvnn`), and outputs a
concise Markdown + JSON report:
  1. Per-hook (H0..H6) override rate vs. r3 default, decision entropy, and top
     promoted/demoted candidate types.
  2. 10D Personality Trait Lift table (Pearson r & top-vs-bottom quartile effect
     size between each `z` dimension and observable game outcomes/actions).
  3. Iconic Civ Behavioral Diffs + per-civ UU / era power-spike timing.
  4. Plan Memory (`h_plan`, recorded `m[16]` or unrolled `v3` `m[32]`) Mode Clustering.
  5. Human-readable Turn Decision Excerpts (top high-confidence NN overrides).
  6. 48D Deity Eyes observability & threat-conditioned override diagnostics.
  7. Optional v3-SimBa checkpoint probe (32D GRU unroll, live override rate,
     and 10D archetype personality separation across `ARCHETYPES_10D`).
  8. Optional multi-checkpoint comparison (`--compare iter0=... --compare final=...`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure project root is importable when run directly as a script
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from civ_ai.civ5.training.dataset import TrajBatchV2, read_cvtraj_v2  # noqa: E402
from civ_ai.civ5.models.major_v2 import (  # noqa: E402
    D_C,
    D_M,
    D_S,
    D_Z,
    HOOK_NAMES,
    MAX_CANDS,
    NUM_HOOKS,
    Z_DIMS_V2,
)

# Exact Civ 5 Civilizations ID table from equal.db
CIV_ID_TO_NAME: Dict[int, str] = {
    0: "America",
    1: "Arabia",
    2: "Aztec",
    3: "China",
    4: "Egypt",
    5: "England",
    6: "France",
    7: "Germany",
    8: "Greece",
    9: "India",
    10: "Iroquois",
    11: "Japan",
    12: "Ottoman",
    13: "Persia",
    14: "Rome",
    15: "Russia",
    16: "Siam",
    17: "Songhai",
    18: "Minor",
    19: "Barbarian",
    20: "Mongolia",
    21: "Inca",
    22: "Spain",
    23: "Polynesia",
    24: "Denmark",
    25: "Korea",
    26: "Babylon",
    27: "Austria",
    28: "Byzantium",
    29: "Carthage",
    30: "Celts",
    31: "Ethiopia",
    32: "Huns",
    33: "Maya",
    34: "Netherlands",
    35: "Sweden",
    36: "Assyria",
    37: "Brazil",
    38: "Indonesia",
    39: "Morocco",
    40: "Poland",
    41: "Portugal",
    42: "Shoshone",
    43: "Venice",
    44: "Zulu",
}

ICONIC_CIV_IDS: Tuple[int, ...] = (43, 44, 5, 25, 4, 26, 40, 12)

TACTICAL_POSTURE_NAMES: Tuple[str, ...] = (
    "Hedgehog",
    "Counterattack",
    "Attrition",
    "Withdraw",
    "Exploit Flanks",
    "Steamroll",
    "Surgical City Strike",
)

OFFENSIVE_POSTURE_INDICES = {1, 4, 5, 6}  # Counterattack, Exploit Flanks, Steamroll, Surgical City Strike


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


def civ_name(civ_id: int) -> str:
    return CIV_ID_TO_NAME.get(int(civ_id), f"Civ#{int(civ_id)}")


# ---------------------------------------------------------------------------
# Candidate Type Decoder (matches hooks_v2_r3_fast.diff feature packing)
# ---------------------------------------------------------------------------
def decode_candidate_type(hook_id: int, c: np.ndarray) -> str:
    """Decode a 24D candidate feature vector into a human-readable type label."""
    if hook_id == 0:  # HOOK_CITY_PROD
        if c[0] > 0.5:  # Building
            if c[7] >= 0.9:
                return "World Wonder"
            if c[7] >= 0.4:
                return "National Wonder"
            if c[20] >= 0.5 or c[11] >= 0.5:
                return "Defense Bldg"
            if c[16] >= 0.5 or c[18] >= 0.5 or c[13] >= 0.4:
                return "Science/Culture Bldg"
            if c[19] >= 0.5:
                return "Faith Bldg"
            return "Economy/Growth Bldg"
        if c[1] > 0.5 or c[4] > 0.5 or c[5] > 0.5:  # Unit
            if c[8] > 0.5:
                return "Settler"
            if c[22] > 0.5:
                return "Unique Unit"
            if c[9] > 0.5:
                return "Naval Unit"
            if c[17] > 0.5:
                return "Air Unit"
            if c[10] > 0.5:
                return "Ranged Unit" if c[16] > 0.5 else "Melee/Combat Unit"
            return "Civilian Unit"
        if c[2] > 0.5:
            return "Spaceship/Project" if c[13] >= 0.9 else "Project"
        if c[3] > 0.5:
            return "Process"
        return "Other Prod"

    if hook_id == 1:  # HOOK_TECH
        if c[3] > 0.5:
            return "Free Tech"
        if c[4] >= c[5] and c[4] >= 0.4:
            return "Military Tech"
        if c[5] >= 0.4:
            return "Science Tech"
        if c[0] > 0.15:
            return "Next-Era Tech"
        return "Economy/Civic Tech"

    if hook_id == 2:  # HOOK_POLICY
        if c[0] > 0.5:
            return "Branch Opener"
        if c[4] >= c[5] and c[4] >= 0.4:
            return "Offense Policy"
        if c[5] >= 0.4:
            return "Science Policy"
        if c[1] > 0.5:
            return "Mid/Late Tier Policy"
        return "Early Policy"

    if hook_id == 3:  # HOOK_MILITARY_NAVAL_OP
        if c[1] > 0.5:
            return "Naval Op"
        if c[2] > 0.5:
            return "Combined Op"
        if c[3] > 0.5:
            return "Air Op"
        return "Land Op"

    if hook_id == 4:  # HOOK_WAR_DEC_PEACE
        if c[0] > 0.5:
            return "Peace Willingness"
        # Mode 0: Major Civ Approach (higher cand index or negative posture -> war/hostile)
        if c[1] > 0.5 or c[2] > 0.5:
            return "War/Hostile Approach"
        return "Peace/Neutral Approach"

    if hook_id == 5:  # HOOK_SETTLE
        if c[5] > 0.5:
            return "Overseas Site"
        if c[1] > 0.5 and c[2] > 0.5:
            return "Coastal+River Site"
        if c[1] > 0.5:
            return "Coastal Site"
        if c[2] > 0.5 and c[3] > 0.5:
            return "River+Hills Site"
        if c[2] > 0.5:
            return "River Site"
        return "Inland Site"

    if hook_id == 6:  # HOOK_TACTICAL_TEMPO
        p_idx = int(np.argmax(c[:7])) if np.max(c[:7]) > 0.5 else 0
        posture = TACTICAL_POSTURE_NAMES[p_idx]
        zone = "Naval" if c[7] > 0.5 else "Land"
        return f"{posture} ({zone})"

    return f"Hook{hook_id}_Cand"


# ---------------------------------------------------------------------------
# Trajectory & Game Log Loading
# ---------------------------------------------------------------------------
def _find_traj_files(root: Path) -> List[Path]:
    if root.is_file():
        return [root]
    found: List[Path] = []
    for ext in ("*.cvtraj", "*.bin"):
        found.extend(root.rglob(ext))
    return sorted(set(found))


def _load_game_csv_outcomes(game_dir: Path) -> Dict[int, Dict[str, float]]:
    """Parse final-turn per-player outcomes from `summary.csv` and `wars.csv` in `game_dir`."""
    summary_path = game_dir / "summary.csv"
    if not summary_path.exists():
        return {}
    rows_by_turn: Dict[int, List[Dict[str, str]]] = {}
    try:
        with open(summary_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t = _safe_int(row.get("turn"))
                rows_by_turn.setdefault(t, []).append(row)
    except Exception:
        return {}
    if not rows_by_turn:
        return {}

    final_rows = rows_by_turn[max(rows_by_turn.keys())]
    war_partners: Dict[int, set] = {}
    wars_path = game_dir / "wars.csv"
    if wars_path.exists():
        try:
            with open(wars_path, "r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    pa = _safe_int(row.get("a"), -1)
                    pb = _safe_int(row.get("b"), -1)
                    if pa >= 0 and pb >= 0 and pa != pb:
                        war_partners.setdefault(pa, set()).add(pb)
                        war_partners.setdefault(pb, set()).add(pa)
        except Exception:
            pass

    out: Dict[int, Dict[str, float]] = {}
    for r in final_rows:
        pid = _safe_int(r.get("player"), -1)
        if pid < 0:
            continue
        out[pid] = {
            "cities": _safe_float(r.get("cities")),
            "population": _safe_float(r.get("population")),
            "techs": _safe_float(r.get("techs")),
            "wonders": _safe_float(r.get("wonders")),
            "science": _safe_float(r.get("science")),
            "military_might": _safe_float(r.get("military_might")),
            "naval_units": _safe_float(r.get("rec_naval_units")),
            "wars": float(len(war_partners.get(pid, set())))
            if war_partners
            else _safe_float(r.get("wars")),
            "score": _safe_float(r.get("score")),
        }
    return out


def load_directory_bundle(traj_dir: Path) -> Tuple[TrajBatchV2, np.ndarray, Dict[Tuple[int, int], Dict[str, float]]]:
    """Load all v2 trajectory files under `traj_dir` and any sibling game CSV outcomes.

    Returns `(batch, game_ids, csv_outcomes_by_game_player)`.
    """
    files = _find_traj_files(traj_dir)
    batches: List[TrajBatchV2] = []
    game_ids_list: List[np.ndarray] = []
    csv_outcomes: Dict[Tuple[int, int], Dict[str, float]] = {}

    for g_idx, fp in enumerate(files):
        try:
            b = read_cvtraj_v2(fp)
        except Exception:
            continue
        if len(b) == 0:
            continue
        batches.append(b)
        game_ids_list.append(np.full(len(b), g_idx, dtype=np.int32))
        g_csv = _load_game_csv_outcomes(fp.parent)
        for pid, metrics in g_csv.items():
            csv_outcomes[(g_idx, pid)] = metrics

    if not batches:
        empty = TrajBatchV2(
            turn=np.zeros(0, dtype=np.int32),
            player_id=np.zeros(0, dtype=np.int32),
            civ_id=np.zeros(0, dtype=np.int64),
            hook_id=np.zeros(0, dtype=np.int64),
            num_cands=np.zeros(0, dtype=np.int32),
            chosen_idx=np.zeros(0, dtype=np.int64),
            temp=np.zeros(0, dtype=np.float32),
            log_prob=np.zeros(0, dtype=np.float32),
            z=np.zeros((0, D_Z), dtype=np.float32),
            m=np.zeros((0, D_M), dtype=np.float32),
            s=np.zeros((0, D_S), dtype=np.float32),
            base_scores=np.zeros((0, MAX_CANDS), dtype=np.float32),
            cands=np.zeros((0, MAX_CANDS, D_C), dtype=np.float32),
            cand_mask=np.zeros((0, MAX_CANDS), dtype=bool),
        )
        return empty, np.zeros(0, dtype=np.int32), {}

    merged = TrajBatchV2(
        turn=np.concatenate([b.turn for b in batches]),
        player_id=np.concatenate([b.player_id for b in batches]),
        civ_id=np.concatenate([b.civ_id for b in batches]),
        hook_id=np.concatenate([b.hook_id for b in batches]),
        num_cands=np.concatenate([b.num_cands for b in batches]),
        chosen_idx=np.concatenate([b.chosen_idx for b in batches]),
        temp=np.concatenate([b.temp for b in batches]),
        log_prob=np.concatenate([b.log_prob for b in batches]),
        z=np.concatenate([b.z for b in batches], axis=0),
        m=np.concatenate([b.m for b in batches], axis=0),
        s=np.concatenate([b.s for b in batches], axis=0),
        base_scores=np.concatenate([b.base_scores for b in batches], axis=0),
        cands=np.concatenate([b.cands for b in batches], axis=0),
        cand_mask=np.concatenate([b.cand_mask for b in batches], axis=0),
    )
    return merged, np.concatenate(game_ids_list), csv_outcomes


# ---------------------------------------------------------------------------
# Analysis 1: Per-Hook Override Rate, Entropy & Promoted/Demoted Types
# ---------------------------------------------------------------------------
def _r3_default_indices(batch: TrajBatchV2) -> np.ndarray:
    masked = np.where(batch.cand_mask, batch.base_scores, -1e30)
    return np.argmax(masked, axis=1)


def _shannon_entropy_from_counts(counts: Counter) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    h = 0.0
    for v in counts.values():
        if v > 0:
            p = v / tot
            h -= p * math.log(p)
    return h


def analyze_hooks(batch: TrajBatchV2) -> Dict[str, Any]:
    n = len(batch)
    if n == 0:
        return {"total_decisions": 0, "overall_override_rate": 0.0, "hooks": {}}

    r3_idx = _r3_default_indices(batch)
    multi = batch.num_cands > 1
    overridden = multi & (batch.chosen_idx != r3_idx)

    hooks_out: Dict[str, Any] = {}
    for h in range(NUM_HOOKS):
        h_name = HOOK_NAMES[h]
        h_mask = batch.hook_id == h
        h_count = int(np.sum(h_mask))
        if h_count == 0:
            hooks_out[f"H{h}_{h_name}"] = {
                "hook_id": h,
                "name": h_name,
                "decisions": 0,
                "multi_cand_decisions": 0,
                "override_rate": 0.0,
                "mean_neg_log_prob": 0.0,
                "choice_type_entropy": 0.0,
                "top_promoted": [],
                "top_demoted": [],
            }
            continue

        h_indices = np.flatnonzero(h_mask)
        h_multi = int(np.sum(multi[h_indices]))
        h_over = int(np.sum(overridden[h_indices]))
        ov_rate = (h_over / h_multi) if h_multi > 0 else 0.0

        lp = batch.log_prob[h_indices]
        valid_lp = lp[np.isfinite(lp)]
        mean_nlp = float(-np.mean(valid_lp)) if len(valid_lp) > 0 else 0.0

        chosen_types: Counter = Counter()
        promoted: Counter = Counter()
        demoted: Counter = Counter()

        for i in h_indices:
            ci = int(batch.chosen_idx[i])
            ri = int(r3_idx[i])
            c_lbl = decode_candidate_type(h, batch.cands[i, ci])
            chosen_types[c_lbl] += 1
            if overridden[i]:
                r_lbl = decode_candidate_type(h, batch.cands[i, ri])
                promoted[c_lbl] += 1
                demoted[r_lbl] += 1

        hooks_out[f"H{h}_{h_name}"] = {
            "hook_id": h,
            "name": h_name,
            "decisions": h_count,
            "multi_cand_decisions": h_multi,
            "override_rate": round(ov_rate, 4),
            "mean_neg_log_prob": round(mean_nlp, 4),
            "choice_type_entropy": round(_shannon_entropy_from_counts(chosen_types), 4),
            "top_promoted": [{"type": k, "count": int(v)} for k, v in promoted.most_common(3)],
            "top_demoted": [{"type": k, "count": int(v)} for k, v in demoted.most_common(3)],
        }

    tot_multi = int(np.sum(multi))
    return {
        "total_decisions": n,
        "multi_cand_decisions": tot_multi,
        "overall_override_rate": round(float(np.sum(overridden)) / tot_multi, 4) if tot_multi > 0 else 0.0,
        "hooks": hooks_out,
    }


# ---------------------------------------------------------------------------
# Analysis 2: 10D Personality Trait Lift Table
# ---------------------------------------------------------------------------
def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0
    dx = x - np.mean(x)
    dy = y - np.mean(y)
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(dx * dy) / denom)


def _quartile_cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4:
        return 0.0
    q25, q75 = np.percentile(x, [25.0, 75.0])
    hi = y[x >= q75]
    lo = y[x <= q25]
    if len(hi) == 0 or len(lo) == 0:
        return 0.0
    pooled_std = math.sqrt(0.5 * (float(np.var(hi)) + float(np.var(lo))))
    if pooled_std < 1e-9:
        return 0.0
    return float((np.mean(hi) - np.mean(lo)) / pooled_std)


def analyze_personality_lift(
    batch: TrajBatchV2,
    game_ids: np.ndarray,
    csv_outcomes: Dict[Tuple[int, int], Dict[str, float]],
) -> Dict[str, Any]:
    """Correlate each of the 10 `z` dimensions with per-(game, player) observable outcomes."""
    n = len(batch)
    if n == 0:
        return {"n_player_episodes": 0, "metrics": [], "traits": {}}

    # Group records by (game_id, player_id)
    groups: Dict[Tuple[int, int], List[int]] = {}
    for i in range(n):
        groups.setdefault((int(game_ids[i]), int(batch.player_id[i])), []).append(i)

    metric_names = ("wars", "cities", "naval_share", "wonders", "techs", "population", "tactical_offense")
    z_rows: List[np.ndarray] = []
    m_rows: List[List[float]] = []

    for key, idxs in groups.items():
        arr = np.array(idxs, dtype=np.int64)
        z_mean = np.mean(batch.z[arr], axis=0)
        last_i = int(arr[int(np.argmax(batch.turn[arr]))])
        s_last = batch.s[last_i]
        s_all = batch.s[arr]

        csv_m = csv_outcomes.get(key)
        if csv_m is not None:
            wars = csv_m["wars"]
            cities = csv_m["cities"]
            wonders = csv_m["wonders"]
            techs = csv_m["techs"]
            pop = csv_m["population"]
            naval_share = float(np.mean(s_all[:, 27]))
            if naval_share == 0.0 and csv_m["naval_units"] > 0:
                naval_share = csv_m["naval_units"] / max(1.0, csv_m["naval_units"] + csv_m["cities"])
        else:
            # Decode directly from empire state vector s[0..35]
            wars = float(np.mean(s_all[:, 16] * 3.0))
            cities = float(math.expm1(max(0.0, float(s_last[2])) * 3.0))
            pop = float(math.expm1(max(0.0, float(s_last[3])) * 5.0))
            techs = float(max(0.0, (float(s_last[14]) + 0.5) * 40.0))
            wonders = float(max(0.0, float(s_last[24]) * 8.0))
            naval_share = float(np.mean(s_all[:, 27]))

        # Tactical offensive tempo from H6 choices
        h6_idxs = arr[batch.hook_id[arr] == 6]
        if len(h6_idxs) > 0:
            off_hits = 0
            for idx_i in h6_idxs:
                ci = int(batch.chosen_idx[idx_i])
                p_idx = int(np.argmax(batch.cands[idx_i, ci, :7]))
                if p_idx in OFFENSIVE_POSTURE_INDICES:
                    off_hits += 1
            tact_off = off_hits / len(h6_idxs)
        else:
            tact_off = 0.0

        z_rows.append(z_mean)
        m_rows.append([wars, cities, naval_share, wonders, techs, pop, tact_off])

    Z = np.stack(z_rows, axis=0)  # [E, 10]
    M = np.array(m_rows, dtype=np.float64)  # [E, 7]

    traits: Dict[str, Any] = {}
    for d, z_name in enumerate(Z_DIMS_V2):
        zv = Z[:, d]
        per_metric: Dict[str, Dict[str, float]] = {}
        best_metric = ""
        best_abs_r = -1.0
        for mi, m_name in enumerate(metric_names):
            r = _pearson_r(zv, M[:, mi])
            d_eff = _quartile_cohen_d(zv, M[:, mi])
            per_metric[m_name] = {"r": round(r, 3), "cohen_d": round(d_eff, 3)}
            if abs(r) > best_abs_r:
                best_abs_r = abs(r)
                best_metric = m_name
        traits[z_name] = {
            "dim": d,
            "top_correlated_metric": best_metric,
            "metrics": per_metric,
        }

    return {
        "n_player_episodes": len(groups),
        "metrics": list(metric_names),
        "traits": traits,
    }


# ---------------------------------------------------------------------------
# Analysis 3: Iconic Civ Behavioral Diffs
# ---------------------------------------------------------------------------
def analyze_civ_diffs(batch: TrajBatchV2) -> Dict[str, Any]:
    if len(batch) == 0:
        return {"civs": []}

    r3_idx = _r3_default_indices(batch)
    multi = batch.num_cands > 1
    overridden = multi & (batch.chosen_idx != r3_idx)

    present_ids = sorted(set(int(c) for c in np.unique(batch.civ_id)))
    # Put iconic civs first, then remaining sorted by decision count
    ordered_ids = [c for c in ICONIC_CIV_IDS if c in present_ids]
    others = [c for c in present_ids if c not in ordered_ids]
    others.sort(key=lambda c: int(np.sum(batch.civ_id == c)), reverse=True)
    ordered_ids.extend(others[:12])

    rows: List[Dict[str, Any]] = []
    for cid in ordered_ids:
        mask = batch.civ_id == cid
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            continue
        s_sub = batch.s[idxs]
        m_cnt = int(np.sum(multi[idxs]))
        ov_rate = float(np.sum(overridden[idxs])) / m_cnt if m_cnt > 0 else 0.0

        # H0 wonder pick share & UU/era power-spike timing (s[31]=uuEraActive, s[32]=uuEraNext)
        h0_idxs = idxs[batch.hook_id[idxs] == 0]
        wonder_picks = 0
        uu_active_h0 = 0
        uu_unit_picks = 0
        for i in h0_idxs:
            ci = int(batch.chosen_idx[i])
            if batch.cands[i, ci, 0] > 0.5 and batch.cands[i, ci, 7] >= 0.9:
                wonder_picks += 1
            if batch.s[i, 31] > 0.5:
                uu_active_h0 += 1
                if batch.cands[i, ci, 1] > 0.5 and batch.cands[i, ci, 22] > 0.5:
                    uu_unit_picks += 1
        wonder_pick_rate = (wonder_picks / len(h0_idxs)) if len(h0_idxs) > 0 else 0.0
        uu_unit_pick_rate = (uu_unit_picks / uu_active_h0) if uu_active_h0 > 0 else None

        uu_active_mask = s_sub[:, 31] > 0.5
        uu_next_mask = s_sub[:, 32] > 0.5
        uu_active_war_rate = (
            round(float(np.mean(s_sub[uu_active_mask, 16] > 0.05)), 3)
            if int(np.sum(uu_active_mask)) > 0
            else None
        )
        uu_inactive_war_rate = (
            round(float(np.mean(s_sub[~uu_active_mask, 16] > 0.05)), 3)
            if int(np.sum(~uu_active_mask)) > 0
            else None
        )

        cities_est = np.expm1(np.maximum(0.0, s_sub[:, 2]) * 3.0)
        techs_est = np.maximum(0.0, (s_sub[:, 14] + 0.5) * 40.0)
        wonders_est = np.maximum(0.0, s_sub[:, 24] * 8.0)

        rows.append(
            {
                "civ_id": cid,
                "civ_name": civ_name(cid),
                "iconic": cid in ICONIC_CIV_IDS,
                "decisions": int(len(idxs)),
                "coastal_city_share": round(float(np.mean(s_sub[:, 22])), 3),
                "naval_unit_share": round(float(np.mean(s_sub[:, 27])), 3),
                "mean_cities": round(float(np.mean(cities_est)), 2),
                "war_rate": round(float(np.mean(s_sub[:, 16] > 0.05)), 3),
                "mean_wonders": round(float(np.mean(wonders_est)), 2),
                "wonder_pick_rate": round(wonder_pick_rate, 3),
                "mean_techs": round(float(np.mean(techs_est)), 1),
                "override_rate": round(ov_rate, 3),
                "uu_active_share": round(float(np.mean(uu_active_mask)), 3),
                "uu_next_share": round(float(np.mean(uu_next_mask)), 3),
                "uu_active_war_rate": uu_active_war_rate,
                "uu_inactive_war_rate": uu_inactive_war_rate,
                "uu_unit_pick_rate": round(uu_unit_pick_rate, 3) if uu_unit_pick_rate is not None else None,
            }
        )
    return {"civs": rows}


# ---------------------------------------------------------------------------
# Analysis 4: Plan Memory (h_plan / m[16]) Mode Clustering (k-means++ & PCA)
# ---------------------------------------------------------------------------
def _kmeans_pp(X: np.ndarray, k: int, seed: int = 42, max_iter: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    centers = np.empty((k, d), dtype=np.float64)
    centers[0] = X[int(rng.integers(0, n))]

    for c_i in range(1, k):
        dists = np.min(
            np.sum((X[:, None, :] - centers[None, :c_i, :]) ** 2, axis=2),
            axis=1,
        )
        tot = float(np.sum(dists))
        if tot <= 1e-12:
            centers[c_i] = X[int(rng.integers(0, n))]
        else:
            probs = dists / tot
            centers[c_i] = X[int(rng.choice(n, p=probs))]

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_i in range(k):
            pts = X[labels == c_i]
            if len(pts) > 0:
                centers[c_i] = np.mean(pts, axis=0)
    return labels, centers


def analyze_plan_memory(
    batch: TrajBatchV2,
    n_clusters: int = 4,
    m_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    n = len(batch)
    if n == 0:
        return {"n_samples": 0, "m_dim": 0, "pca_explained_variance": [], "modes": []}

    M = (m_override if m_override is not None else batch.m).astype(np.float64)
    # Subsample deterministically if huge for fast clustering
    if n > 20000:
        rng = np.random.default_rng(42)
        sel = np.sort(rng.choice(n, size=20000, replace=False))
    else:
        sel = np.arange(n)

    M_sub = M[sel]
    M_centered = M_sub - np.mean(M_sub, axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(M_centered, full_matrices=False)
    var_tot = float(np.sum(sv ** 2))
    pca_evr = [round(float((s ** 2) / var_tot), 4) for s in sv[:3]] if var_tot > 1e-12 else [0.0, 0.0, 0.0]

    labels, centers = _kmeans_pp(M_sub, k=n_clusters, seed=42)
    turns = batch.turn[sel]
    s_sub = batch.s[sel]
    z_sub = batch.z[sel]

    early_mask = turns < 60
    mid_mask = (turns >= 60) & (turns < 140)
    late_mask = turns >= 140

    modes: List[Dict[str, Any]] = []
    for c_i in range(len(centers)):
        cm = labels == c_i
        cnt = int(np.sum(cm))
        if cnt == 0:
            continue
        mean_turn = float(np.mean(turns[cm]))
        mean_cities = float(np.mean(np.expm1(np.maximum(0.0, s_sub[cm, 2]) * 3.0)))
        war_rate = float(np.mean(s_sub[cm, 16] > 0.05))
        naval_share = float(np.mean(s_sub[cm, 27]))
        mean_wonders = float(np.mean(np.maximum(0.0, s_sub[cm, 24] * 8.0)))
        dom_z_idx = int(np.argmax(np.mean(z_sub[cm], axis=0)))

        # Heuristic plain-English mode tag based on centroid profile
        if war_rate >= 0.45:
            tag = "Active War / Conquest"
        elif naval_share >= 0.30:
            tag = "Maritime / Naval Focus"
        elif mean_wonders >= 2.0:
            tag = "Wonder / Culture Tall"
        elif mean_turn < 60:
            tag = "Early Expansion / Setup"
        else:
            tag = "Macro Scaling / Tech"

        modes.append(
            {
                "cluster_id": c_i,
                "label": tag,
                "count": cnt,
                "share": round(cnt / len(sel), 4),
                "early_share": round(float(np.sum(cm & early_mask)) / max(1, int(np.sum(early_mask))), 3),
                "mid_share": round(float(np.sum(cm & mid_mask)) / max(1, int(np.sum(mid_mask))), 3),
                "late_share": round(float(np.sum(cm & late_mask)) / max(1, int(np.sum(late_mask))), 3),
                "mean_turn": round(mean_turn, 1),
                "mean_cities": round(mean_cities, 2),
                "war_rate": round(war_rate, 3),
                "naval_share": round(naval_share, 3),
                "mean_wonders": round(mean_wonders, 2),
                "dominant_trait": Z_DIMS_V2[dom_z_idx],
                "centroid_norm": round(float(np.linalg.norm(centers[c_i])), 3),
            }
        )
    modes.sort(key=lambda r: r["mean_turn"])
    return {
        "n_samples": int(len(sel)),
        "m_dim": int(M.shape[1]),
        "pca_explained_variance": pca_evr,
        "modes": modes,
    }


# ---------------------------------------------------------------------------
# Analysis 6: 48D Deity Eyes Observability & Threat-Conditioned Overrides
# ---------------------------------------------------------------------------
def analyze_deity_eyes(batch: TrajBatchV2) -> Dict[str, Any]:
    """Summarize 48D Deity Eyes state features (s[12,17,31,32,35..47]) and threat-conditioned overrides."""
    n = len(batch)
    if n == 0 or batch.s.shape[1] < 48:
        return {"available": False, "n_records": n}

    s = batch.s
    r3_idx = _r3_default_indices(batch)
    multi = batch.num_cands > 1
    overridden = multi & (batch.chosen_idx != r3_idx)

    threat_hi = s[:, 17] >= 0.5
    hi_multi = int(np.sum(multi & threat_hi))
    lo_multi = int(np.sum(multi & (~threat_hi)))

    non_city = batch.hook_id != 0
    nc_cnt = int(np.sum(non_city))
    if nc_cnt > 0:
        s_nc = s[non_city]
        non_city_stats: Dict[str, Any] = {
            "n_non_city_records": nc_cnt,
            "mean_global_rank_norm": round(float(np.mean(s_nc[:, 36])), 3),
            "mean_score_ratio": round(float(np.mean(s_nc[:, 37])), 3),
            "mean_tradition_policies": round(float(np.mean(s_nc[:, 40] * 6.0)), 2),
            "mean_progress_policies": round(float(np.mean(s_nc[:, 41] * 6.0)), 2),
            "mean_authority_policies": round(float(np.mean(s_nc[:, 42] * 6.0)), 2),
            "mean_ranged_share": round(float(np.mean(s_nc[:, 43])), 3),
            "mean_siege_share": round(float(np.mean(s_nc[:, 44])), 3),
            "mean_worker_trade_ratio": round(float(np.mean(s_nc[:, 45])), 3),
            "mean_dup_lux_types": round(float(np.mean(s_nc[:, 46] * 5.0)), 2),
            "mean_happiness_pressure": round(float(np.mean(s_nc[:, 47])), 3),
        }
    else:
        non_city_stats = {"n_non_city_records": 0}

    return {
        "available": True,
        "n_records": n,
        "mean_tech_gap": round(float(np.mean(s[:, 12])), 3),
        "mean_border_threat": round(float(np.mean(s[:, 17])), 3),
        "high_threat_share": round(float(np.mean(threat_hi)), 3),
        "mean_nearest_mil_ratio": round(float(np.mean(s[:, 35])), 3),
        "uu_era_active_share": round(float(np.mean(s[:, 31] > 0.5)), 3),
        "uu_era_next_share": round(float(np.mean(s[:, 32] > 0.5)), 3),
        "override_rate_high_threat": round(float(np.sum(overridden & threat_hi)) / hi_multi, 4) if hi_multi > 0 else None,
        "override_rate_calm": round(float(np.sum(overridden & (~threat_hi))) / lo_multi, 4) if lo_multi > 0 else None,
        "non_city_hooks": non_city_stats,
    }


# ---------------------------------------------------------------------------
# Analysis 7: Optional v3-SimBa Checkpoint Probe (CVN3 / .pt)
# ---------------------------------------------------------------------------
def _load_v3_checkpoint(ckpt_path: Path):
    """Load CivNeuralPolicyNetV3 from either a CVN3 .cvnn binary or a .pt checkpoint."""
    import torch
    from civ_ai.civ5.models.major_v3 import CVNN_V3_MAGIC, CivNeuralPolicyNetV3, load_cvnn_v3

    model = CivNeuralPolicyNetV3()
    with open(ckpt_path, "rb") as f:
        head = f.read(4)
    if len(head) == 4 and struct.unpack("<I", head)[0] == CVNN_V3_MAGIC:
        load_cvnn_v3(model, ckpt_path)
        fmt = "CVN3"
    else:
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = (
            raw.get("model_state_dict")
            or raw.get("state_dict")
            or raw.get("model")
            or raw
        ) if isinstance(raw, dict) else raw
        if not isinstance(sd, dict):
            raise ValueError(f"Unsupported v3 checkpoint structure in {ckpt_path}")
        cleaned = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in sd.items() if isinstance(v, torch.Tensor)}
        model.load_state_dict(cleaned, strict=False)
        fmt = "PT"
    model.eval()
    return model, fmt


def analyze_v3_checkpoint(
    ckpt_path: Path,
    batch: TrajBatchV2,
    game_ids: np.ndarray,
    n_clusters: int = 4,
    max_eval: int = 2048,
) -> Dict[str, Any]:
    """Probe a v3-SimBa (.pt or CVN3 .cvnn) checkpoint on TRA2 trajectories.

    Computes:
      1. Full 32D Plan Memory GRU unroll & strategic mode clustering.
      2. Live v3-SimBa per-hook override rate vs r3 and decision entropy.
      3. 10D Personality Separation across the 10 canonical ARCHETYPES_10D
         (mean pairwise TV distance & symmetric KL across real game states).
    """
    import torch
    import torch.nn.functional as F
    from civ_ai.civ5.models.major_v3 import ARCHETYPES_10D, BETA_MAX, BETA_MIN

    model, fmt = _load_v3_checkpoint(ckpt_path)
    n = len(batch)
    if n == 0:
        return {"checkpoint": str(ckpt_path), "format": fmt, "n_eval": 0}

    # Group indices per (game_id, player_id) ordered by turn for 32D Plan Memory GRU unroll
    groups: Dict[Tuple[int, int], List[int]] = {}
    for i in range(n):
        groups.setdefault((int(game_ids[i]), int(batch.player_id[i])), []).append(i)
    traj_indices: List[np.ndarray] = []
    for idxs in groups.values():
        arr = np.asarray(idxs, dtype=np.int64)
        order = np.argsort(batch.turn[arr], kind="stable")
        traj_indices.append(arr[order])

    with torch.no_grad():
        s_all = torch.from_numpy(batch.s)
        z_all = torch.from_numpy(batch.z)
        civ_all = torch.from_numpy(batch.civ_id)
        turn_all = torch.from_numpy(batch.turn)
        m32_all = model.unroll_plan_memory(
            s_all, z_all, civ_all, turn=turn_all, traj_indices=traj_indices
        )
        m32_np = m32_all.cpu().numpy()

    plan_memory_32d = analyze_plan_memory(batch, n_clusters=n_clusters, m_override=m32_np)

    # Subsample multi-candidate decisions for fast CPU inference evaluation
    multi_idxs = np.flatnonzero(batch.num_cands > 1)
    if len(multi_idxs) > max_eval:
        rng = np.random.default_rng(42)
        eval_idxs = np.sort(rng.choice(multi_idxs, size=max_eval, replace=False))
    else:
        eval_idxs = multi_idxs

    r3_idx = _r3_default_indices(batch)
    hook_override_v3: Dict[str, Dict[str, Any]] = {}
    overall_ov = 0.0
    mean_ent = 0.0

    if len(eval_idxs) > 0:
        with torch.no_grad():
            hook_t = torch.from_numpy(batch.hook_id[eval_idxs])
            civ_t = torch.from_numpy(batch.civ_id[eval_idxs])
            z_t = torch.from_numpy(batch.z[eval_idxs])
            m_t = m32_all[eval_idxs]
            s_t = torch.from_numpy(batch.s[eval_idxs])
            base_t = torch.from_numpy(batch.base_scores[eval_idxs])
            cands_t = torch.from_numpy(batch.cands[eval_idxs])
            mask_t = torch.from_numpy(batch.cand_mask[eval_idxs])

            logits, _, _ = model(
                hook_t, civ_t, z_t, m_t, s_t, base_t, cands_t,
                cand_mask=mask_t, sparse_hooks=True,
            )
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            ent = -(probs * torch.where(mask_t, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
            pred_idx = torch.argmax(logits, dim=-1).cpu().numpy()

        r3_eval = r3_idx[eval_idxs]
        ov_arr = pred_idx != r3_eval
        overall_ov = float(np.mean(ov_arr))
        mean_ent = float(ent.mean().item())
        h_eval = batch.hook_id[eval_idxs]
        for h in range(NUM_HOOKS):
            hm = h_eval == h
            cnt = int(np.sum(hm))
            if cnt > 0:
                hook_override_v3[f"H{h}_{HOOK_NAMES[h]}"] = {
                    "n_eval": cnt,
                    "override_rate": round(float(np.mean(ov_arr[hm])), 4),
                    "mean_entropy": round(float(ent.cpu().numpy()[hm].mean()), 4),
                }

    # 10D Personality Separation across ARCHETYPES_10D on a fixed probe batch
    probe_n = min(128, len(eval_idxs))
    archetype_names = list(ARCHETYPES_10D.keys())
    sep_summary: Dict[str, Any] = {"n_probe_states": probe_n, "mean_pairwise_tv": 0.0, "top_divergent_pairs": []}
    if probe_n > 0:
        p_idxs = eval_idxs[:probe_n]
        with torch.no_grad():
            hook_p = torch.from_numpy(batch.hook_id[p_idxs])
            civ_p = torch.from_numpy(batch.civ_id[p_idxs])
            m_p = m32_all[p_idxs]
            s_p = torch.from_numpy(batch.s[p_idxs])
            base_p = torch.from_numpy(batch.base_scores[p_idxs])
            cands_p = torch.from_numpy(batch.cands[p_idxs])
            mask_p = torch.from_numpy(batch.cand_mask[p_idxs])

            arch_probs: List[np.ndarray] = []
            for a_name in archetype_names:
                z_vec = torch.from_numpy(ARCHETYPES_10D[a_name]).unsqueeze(0).expand(probe_n, -1)
                lg, _, _ = model(
                    hook_p, civ_p, z_vec, m_p, s_p, base_p, cands_p,
                    cand_mask=mask_p, sparse_hooks=True,
                )
                arch_probs.append(F.softmax(lg, dim=-1).cpu().numpy())

        pair_tvs: List[Tuple[float, str, str]] = []
        for i_a in range(len(archetype_names)):
            for i_b in range(i_a + 1, len(archetype_names)):
                tv = float(0.5 * np.abs(arch_probs[i_a] - arch_probs[i_b]).sum(axis=-1).mean())
                pair_tvs.append((tv, archetype_names[i_a], archetype_names[i_b]))
        pair_tvs.sort(key=lambda x: x[0], reverse=True)
        sep_summary = {
            "n_probe_states": probe_n,
            "mean_pairwise_tv": round(float(np.mean([x[0] for x in pair_tvs])), 5) if pair_tvs else 0.0,
            "max_pairwise_tv": round(float(pair_tvs[0][0]), 5) if pair_tvs else 0.0,
            "top_divergent_pairs": [
                {"archetype_a": a, "archetype_b": b, "mean_tv": round(tv, 5)}
                for tv, a, b in pair_tvs[:5]
            ],
        }

    betas = model.beta.detach().clamp(BETA_MIN, BETA_MAX).cpu().numpy().tolist()
    return {
        "checkpoint": str(ckpt_path),
        "format": fmt,
        "actor_params": model.count_actor_params(),
        "beta": [round(float(b), 4) for b in betas],
        "gamma_attn": round(float(model.cand_attn.gamma_attn.detach().reshape(-1)[0].item()), 5),
        "n_eval": int(len(eval_idxs)),
        "overall_override_rate": round(overall_ov, 4),
        "mean_entropy": round(mean_ent, 4),
        "per_hook": hook_override_v3,
        "personality_separation": sep_summary,
        "plan_memory_32d": plan_memory_32d,
    }


# ---------------------------------------------------------------------------
# Analysis 5: Human-Readable Turn Decision Excerpts
# ---------------------------------------------------------------------------
def extract_decision_excerpts(batch: TrajBatchV2, top_n: int = 12) -> List[Dict[str, Any]]:
    if len(batch) == 0:
        return []
    r3_idx = _r3_default_indices(batch)
    over_idxs = np.flatnonzero((batch.num_cands > 1) & (batch.chosen_idx != r3_idx))
    if len(over_idxs) == 0:
        return []

    # Score overrides by confidence exp(log_prob) * relative base-score gap
    scored: List[Tuple[float, int]] = []
    for i in over_idxs:
        lp = float(batch.log_prob[i])
        prob = math.exp(lp) if (math.isfinite(lp) and lp <= 0.0) else 0.5
        ci = int(batch.chosen_idx[i])
        ri = int(r3_idx[i])
        b_r3 = float(batch.base_scores[i, ri])
        b_ch = float(batch.base_scores[i, ci])
        gap = max(0.0, b_r3 - b_ch) / max(1.0, abs(b_r3))
        scored.append((prob * (1.0 + gap), int(i)))

    scored.sort(key=lambda x: x[0], reverse=True)
    excerpts: List[Dict[str, Any]] = []
    for _, i in scored[:top_n]:
        h = int(batch.hook_id[i])
        ci = int(batch.chosen_idx[i])
        ri = int(r3_idx[i])
        lp = float(batch.log_prob[i])
        prob = math.exp(lp) if (math.isfinite(lp) and lp <= 0.0) else 0.5
        r3_lbl = decode_candidate_type(h, batch.cands[i, ri])
        nn_lbl = decode_candidate_type(h, batch.cands[i, ci])
        cname = civ_name(int(batch.civ_id[i]))
        cities = int(round(math.expm1(max(0.0, float(batch.s[i, 2])) * 3.0)))
        wars = int(round(max(0.0, float(batch.s[i, 16]) * 3.0)))
        naval_pct = int(round(float(batch.s[i, 27]) * 100.0))
        coastal_pct = int(round(float(batch.s[i, 22]) * 100.0))
        b_r3 = float(batch.base_scores[i, ri])
        b_ch = float(batch.base_scores[i, ci])

        text = (
            f"Turn {int(batch.turn[i])} | {cname} (P{int(batch.player_id[i])}) | "
            f"H{h} {HOOK_NAMES[h]} | Overrode r3 default \"{r3_lbl}\" (base={b_r3:.1f}) -> "
            f"chose \"{nn_lbl}\" (base={b_ch:.1f}, p={prob:.2f}) "
            f"[Empire: {cities} cities, {coastal_pct}% coastal, {wars} war(s), {naval_pct}% naval]"
        )
        excerpts.append(
            {
                "turn": int(batch.turn[i]),
                "player_id": int(batch.player_id[i]),
                "civ_name": cname,
                "hook": f"H{h}_{HOOK_NAMES[h]}",
                "r3_default": r3_lbl,
                "nn_choice": nn_lbl,
                "r3_base_score": round(b_r3, 2),
                "nn_base_score": round(b_ch, 2),
                "prob": round(prob, 4),
                "text": text,
            }
        )
    return excerpts


# ---------------------------------------------------------------------------
# Full Single-Run & Multi-Checkpoint Report Builders
# ---------------------------------------------------------------------------
def analyze_directory(
    traj_dir: Path,
    n_clusters: int = 4,
    top_excerpts: int = 12,
    checkpoint: Optional[Path] = None,
) -> Dict[str, Any]:
    batch, game_ids, csv_outcomes = load_directory_bundle(traj_dir)
    out: Dict[str, Any] = {
        "traj_dir": str(traj_dir),
        "n_records": len(batch),
        "n_games": int(len(np.unique(game_ids))) if len(game_ids) > 0 else 0,
        "hook_analysis": analyze_hooks(batch),
        "personality_lift": analyze_personality_lift(batch, game_ids, csv_outcomes),
        "civ_diffs": analyze_civ_diffs(batch),
        "plan_memory": analyze_plan_memory(batch, n_clusters=n_clusters),
        "excerpts": extract_decision_excerpts(batch, top_n=top_excerpts),
        "deity_eyes": analyze_deity_eyes(batch),
    }
    if checkpoint is not None:
        out["v3_checkpoint_probe"] = analyze_v3_checkpoint(
            checkpoint, batch, game_ids, n_clusters=n_clusters
        )
    return out


def render_interpret_markdown(
    primary: Dict[str, Any],
    comparisons: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    lines: List[str] = [
        "# Civ 5 Neural AI v2/v3-SimBa — Behavioral Interpretability Report",
        "",
        f"- **Source:** `{primary['traj_dir']}`",
        f"- **Records:** {primary['n_records']:,} across {primary['n_games']} trajectory file(s)",
        f"- **Overall Override Rate vs. r3:** {primary['hook_analysis']['overall_override_rate'] * 100:.1f}%",
        "",
    ]

    # Optional Checkpoint Comparison
    if comparisons:
        lines += [
            "## Checkpoint Progression Comparison",
            "",
            "| Checkpoint | Records | Overall Override% | H0 Prod% | H1 Tech% | H3 MilOp% | H4 War% | H6 Tempo% |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, rep in comparisons.items():
            ha = rep["hook_analysis"]
            hk = ha["hooks"]
            def _ov(k: str) -> str:
                return f"{hk.get(k, {}).get('override_rate', 0.0) * 100:.1f}%"
            lines.append(
                f"| {label} | {rep['n_records']:,} | {ha['overall_override_rate'] * 100:.1f}% | "
                f"{_ov('H0_CITY_PROD')} | {_ov('H1_TECH')} | {_ov('H3_MILITARY_NAVAL_OP')} | "
                f"{_ov('H4_WAR_DEC_PEACE')} | {_ov('H6_TACTICAL_TEMPO')} |"
            )
        lines.append("")

    # 1. Per-Hook Table
    lines += [
        "## 1. Per-Hook Override Rate, Entropy & Promoted / Demoted Types",
        "",
        "| Hook | Decisions | Override% | Entropy (-log p) | Type H | Top Promoted | Top Demoted |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for h_key, h_info in primary["hook_analysis"]["hooks"].items():
        prom = ", ".join(f"{x['type']} ({x['count']})" for x in h_info["top_promoted"]) or "-"
        demo = ", ".join(f"{x['type']} ({x['count']})" for x in h_info["top_demoted"]) or "-"
        lines.append(
            f"| {h_key} | {h_info['decisions']:,} | {h_info['override_rate'] * 100:.1f}% | "
            f"{h_info['mean_neg_log_prob']:.3f} | {h_info['choice_type_entropy']:.2f} | {prom} | {demo} |"
        )
    lines.append("")

    # 2. 10D Personality Trait Lift
    pl = primary["personality_lift"]
    lines += [
        f"## 2. 10D Personality Trait Lift (`n={pl['n_player_episodes']}` player-episodes)",
        "",
        "| Trait (`z` dim) | Wars (r / d) | Cities (r / d) | Naval (r / d) | Wonders (r / d) | Techs (r / d) | Pop (r / d) | Tact. Off (r / d) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for z_name, t_info in pl.get("traits", {}).items():
        ms = t_info["metrics"]
        def _cell(m: str) -> str:
            v = ms[m]
            return f"{v['r']:+.2f} / {v['cohen_d']:+.2f}"
        lines.append(
            f"| `{z_name}` | {_cell('wars')} | {_cell('cities')} | {_cell('naval_share')} | "
            f"{_cell('wonders')} | {_cell('techs')} | {_cell('population')} | {_cell('tactical_offense')} |"
        )
    lines.append("")

    # 3. Iconic Civ Behavioral Diffs (+ UU / Era Timing)
    lines += [
        "## 3. Iconic Civ Behavioral Diffs & UU/Era Timing",
        "",
        "| Civ | Decisions | Coastal% | Naval% | Cities | War Rate | Wonders | Wonder Pick% | Techs | UU Active% (War%) | Override% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for row in primary["civ_diffs"].get("civs", []):
        star = " *" if row["iconic"] else ""
        uu_act = row.get("uu_active_share", 0.0) * 100.0
        uu_war = row.get("uu_active_war_rate")
        uu_str = f"{uu_act:.0f}% ({uu_war * 100:.0f}%)" if uu_war is not None else f"{uu_act:.0f}% (-)"
        lines.append(
            f"| {row['civ_name']}{star} | {row['decisions']:,} | {row['coastal_city_share'] * 100:.1f}% | "
            f"{row['naval_unit_share'] * 100:.1f}% | {row['mean_cities']:.1f} | {row['war_rate'] * 100:.1f}% | "
            f"{row['mean_wonders']:.1f} | {row['wonder_pick_rate'] * 100:.1f}% | "
            f"{row['mean_techs']:.1f} | {uu_str} | {row['override_rate'] * 100:.1f}% |"
        )
    lines.append("")

    # 4. Plan Memory Mode Clustering
    pm = primary["plan_memory"]
    evr_str = ", ".join(f"PC{i + 1}={v * 100:.1f}%" for i, v in enumerate(pm.get("pca_explained_variance", [])))
    lines += [
        f"## 4. Plan Memory (`h_plan`) Strategic Mode Clustering (`n={pm['n_samples']:,}`, PCA: {evr_str})",
        "",
        "| Mode | Label | Share | Early / Mid / Late | Mean Turn | Cities | War% | Naval% | Wonders | Dominant Trait |",
        "| ---: | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for m in pm.get("modes", []):
        lines.append(
            f"| C{m['cluster_id']} | {m['label']} | {m['share'] * 100:.1f}% | "
            f"{m['early_share'] * 100:.0f}% / {m['mid_share'] * 100:.0f}% / {m['late_share'] * 100:.0f}% | "
            f"{m['mean_turn']:.1f} | {m['mean_cities']:.1f} | {m['war_rate'] * 100:.1f}% | "
            f"{m['naval_share'] * 100:.1f}% | {m['mean_wonders']:.1f} | `{m['dominant_trait']}` |"
        )
    lines.append("")

    # 5. Human-Readable Turn Decision Excerpts
    lines += [
        "## 5. Top High-Confidence NN Override Excerpts",
        "",
    ]
    if primary.get("excerpts"):
        for ex in primary["excerpts"]:
            lines.append(f"- {ex['text']}")
    else:
        lines.append("- No multi-candidate overrides observed.")
    lines.append("")

    # 6. 48D Deity Eyes Observability
    de = primary.get("deity_eyes")
    if de and de.get("available"):
        ov_hi = f"{de['override_rate_high_threat'] * 100:.1f}%" if de.get("override_rate_high_threat") is not None else "-"
        ov_lo = f"{de['override_rate_calm'] * 100:.1f}%" if de.get("override_rate_calm") is not None else "-"
        lines += [
            "## 6. 48D Deity Eyes Observability & UU/Era Power Spikes",
            "",
            f"- **Empire threat & tech gap**: mean `techGap`=`{de['mean_tech_gap']:+.3f}`, "
            f"mean `borderThreat`=`{de['mean_border_threat']:.3f}` (high-threat share `{de['high_threat_share'] * 100:.1f}%`), "
            f"mean `nearestMilRatio`=`{de['mean_nearest_mil_ratio']:+.3f}`",
            f"- **UU power-spike windows**: `uuEraActive`=`{de['uu_era_active_share'] * 100:.1f}%`, "
            f"`uuEraNext`=`{de['uu_era_next_share'] * 100:.1f}%`",
            f"- **Threat-conditioned overrides**: High-threat override=`{ov_hi}` vs Calm override=`{ov_lo}`",
        ]
        nc = de.get("non_city_hooks", {})
        if nc.get("n_non_city_records", 0) > 0:
            lines.append(
                f"- **Non-city hooks (`H1..H6`, n={nc['n_non_city_records']:,})**: "
                f"mean rank=`{nc['mean_global_rank_norm']:.3f}`, score ratio=`{nc['mean_score_ratio']:.3f}`, "
                f"openers (Trad/Prog/Auth)=`{nc['mean_tradition_policies']:.2f}/{nc['mean_progress_policies']:.2f}/{nc['mean_authority_policies']:.2f}`, "
                f"army (ranged/siege)=`{nc['mean_ranged_share'] * 100:.1f}%/{nc['mean_siege_share'] * 100:.1f}%`, "
                f"dup lux=`{nc['mean_dup_lux_types']:.2f}`, happiness pressure=`{nc['mean_happiness_pressure']:+.3f}`"
            )
        lines.append("")

    # 7. Optional v3-SimBa Checkpoint Probe
    v3p = primary.get("v3_checkpoint_probe")
    if v3p:
        sep = v3p.get("personality_separation", {})
        pm32 = v3p.get("plan_memory_32d", {})
        evr32 = ", ".join(f"PC{i + 1}={v * 100:.1f}%" for i, v in enumerate(pm32.get("pca_explained_variance", [])))
        lines += [
            f"## 7. v3-SimBa Checkpoint Probe (`{v3p.get('format')}`, `{v3p.get('actor_params', 0):,}` actor params)",
            "",
            f"- **Checkpoint:** `{v3p['checkpoint']}` | `gamma_attn`=`{v3p.get('gamma_attn', 0.0):+.5f}` | `beta`=`{v3p.get('beta', [])}`",
            f"- **Live v3-SimBa Eval (`n={v3p.get('n_eval', 0):,}`)**: overall override vs r3=`{v3p.get('overall_override_rate', 0.0) * 100:.1f}%`, mean entropy=`{v3p.get('mean_entropy', 0.0):.3f}`",
            f"- **10D Personality Separation (`n={sep.get('n_probe_states', 0)}` states across 10 archetypes)**: "
            f"mean pairwise TV=`{sep.get('mean_pairwise_tv', 0.0):.4f}`, max pairwise TV=`{sep.get('max_pairwise_tv', 0.0):.4f}`",
            f"- **Unrolled 32D Plan Memory (`m[32]`)**: `{len(pm32.get('modes', []))}` modes (PCA: {evr32})",
            "",
        ]

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Civ 5 Neural AI v2/v3-SimBa — Behavioral Interpretability Suite")
    ap.add_argument("--traj-dir", type=str, required=True, help="Directory (or file) with TRA2 .cvtraj/.bin files")
    ap.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional v3-SimBa checkpoint (.pt or CVN3 .cvnn) to probe 32D Plan Memory, live overrides & 10D personality separation",
    )
    ap.add_argument(
        "--compare",
        action="append",
        default=[],
        help="Optional checkpoint comparison entries formatted as LABEL=DIR (repeatable)",
    )
    ap.add_argument("--clusters", type=int, default=4, help="Number of k-means clusters for h_plan (default 4)")
    ap.add_argument("--top-excerpts", type=int, default=12, help="Number of top override excerpts (default 12)")
    ap.add_argument("--out", type=str, required=True, help="Output directory for interpret_report.{md,json}")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    primary = analyze_directory(
        Path(args.traj_dir),
        n_clusters=args.clusters,
        top_excerpts=args.top_excerpts,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
    )

    comparisons: Dict[str, Dict[str, Any]] = {}
    for item in args.compare:
        if "=" not in item:
            ap.error(f"--compare entry must be LABEL=DIR, got {item!r}")
        lbl, path_str = item.split("=", 1)
        comparisons[lbl.strip()] = analyze_directory(
            Path(path_str.strip()),
            n_clusters=args.clusters,
            top_excerpts=min(5, args.top_excerpts),
        )

    full_json: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "primary": primary,
    }
    if comparisons:
        full_json["comparisons"] = comparisons

    (out_dir / "interpret_report.json").write_text(json.dumps(full_json, indent=2), encoding="utf-8")
    md = render_interpret_markdown(primary, comparisons=comparisons or None)
    (out_dir / "interpret_report.md").write_text(md, encoding="utf-8")
    print(f"Wrote {out_dir / 'interpret_report.md'} and {out_dir / 'interpret_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
