#!/usr/bin/env python3
"""H0 -> H5 Expansion-Chain, Venice-Safety, Worker-Need, Siege-Need, and Wonder Audit.

Fast reusable diagnostic script accepting any combination of:
  - Game directories containing `traj_v2.cvtraj` / `traj.cvtraj` (+ optional `summary.csv`, `events.csv`)
  - Parent directories recursively containing multiple game directories and/or `COEV1BIN` `.bin` blobs
  - Individual `.cvtraj` or `COEV1BIN` `.bin` files

Metrics traced:
  1. H0 -> H5 Expansion Chain:
       settler legal (cities < 6, pop >= 2, !Venice, !puppet)
       -> in H0 shortlist (VP vs low-weight/W12-injected split)
       -> H0 chosen
       -> H5 settle evaluation
       -> city founded (excluding starting turn-1 capital & military captures)
  2. Venice Safety Check:
       Verifies Venice (`s[28] > 0.5` or `VENICE` in `summary.csv`) NEVER receives
       Settler shortlist injection, never chooses Settler in H0, and never triggers H5.
  3. Worker-Need Diagnostic:
       Measures unimproved tiles, worked-tile deficit, `workers < cities + 1` share,
       stalled/idle worker turns (`workers > 0` & unimproved tiles >= 2 with no
       `improved_plots` gain over a rolling window), and H0 Worker shortlist/choice rate.
  4. Siege-Need Diagnostic:
       When H3 targets a defended city (`c[9] >= 0.30`, plus strong `>= 0.45`),
       measures zero-siege rate (`s[44] == 0`), mean siege share, and H0 Siege follow-through.
  5. Wonder Completion vs Loss Rate:
       Traces H0 WorldWonder choices (`is_bldg & c[7] > 0.75`) forward against
       `summary.csv` `wonders` (or `s[24]` fallback) to separate completed, beaten-by-rival,
       abandoned, and game-end-truncated attempts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from civ_ai.civ5.training.coev_episode_parser import COEV1_MAGIC, unpack_episode_coev1
from civ_ai.civ5.training.dataset import TrajBatchV2, read_cvtraj_v2

# Major hook IDs (matching CivNeuralPolicyV3.h / major_v3.py)
HOOK_CITY_PROD = 0
HOOK_MILITARY_NAVAL = 3
HOOK_SETTLE = 5


@dataclass
class GameSource:
    tag: str
    traj_path: Optional[Path] = None
    coev1_path: Optional[Path] = None
    summary_csv: Optional[Path] = None
    events_csv: Optional[Path] = None


@dataclass
class PlayerTurnStats:
    turn: int
    civ: str
    alive: int
    cities: int
    population: int
    land: int
    wonders: int
    workers: int
    improved_plots: int
    wars: int


def _load_major_from_coev1(bin_path: Path) -> Optional[TrajBatchV2]:
    ep = unpack_episode_coev1(
        bin_path.read_bytes(),
        parse_cs_barb=False,
        parse_tact_diplo=False,
        parse_civics=False,
        parse_econ=False,
    )
    if ep is None or ep.major_game is None or ep.major_game.traj is None:
        return None
    tr = ep.major_game.traj
    n = int(tr.turn.shape[0])
    nc = tr.num_cands.astype(np.int32)
    if tr.base_scores is not None and tr.cands is not None and tr.cand_mask is not None:
        base_scores = tr.base_scores.astype(np.float32)
        cands = tr.cands.astype(np.float32)
        cand_mask = tr.cand_mask.astype(bool)
    else:
        assert tr.flat_base is not None and tr.flat_cands is not None
        flat_b = tr.flat_base.astype(np.float32)
        flat_c = tr.flat_cands.astype(np.float32)
        base_scores = np.zeros((n, 16), dtype=np.float32)
        cands = np.zeros((n, 16, 24), dtype=np.float32)
        cand_mask = np.zeros((n, 16), dtype=bool)
        off = 0
        for i in range(n):
            k = int(nc[i])
            base_scores[i, :k] = flat_b[off : off + k]
            cands[i, :k] = flat_c[off : off + k]
            cand_mask[i, :k] = True
            off += k
    m_arr = tr.m.astype(np.float32) if tr.m is not None else np.zeros((n, 16), dtype=np.float32)
    return TrajBatchV2(
        turn=tr.turn.astype(np.int32),
        player_id=tr.player_id.astype(np.int32),
        civ_id=tr.civ_id.astype(np.int64),
        hook_id=tr.hook_id.astype(np.int64),
        num_cands=nc,
        chosen_idx=tr.chosen_idx.astype(np.int64),
        temp=tr.temp.astype(np.float32),
        log_prob=tr.log_prob.astype(np.float32),
        z=tr.z.astype(np.float32),
        m=m_arr,
        s=tr.s.astype(np.float32),
        base_scores=base_scores,
        cands=cands,
        cand_mask=cand_mask,
    )


def discover_game_sources(paths: Sequence[Path], max_games: int = 0) -> List[GameSource]:
    """Discover game directories, `.cvtraj` files, and `COEV1BIN` `.bin` episodes."""
    sources: List[GameSource] = []
    seen_dirs: Set[Path] = set()

    def _add_traj_file(fp: Path) -> None:
        parent = fp.parent.resolve()
        if parent in seen_dirs:
            return
        seen_dirs.add(parent)
        s_csv = parent / "summary.csv"
        e_csv = parent / "events.csv"
        sources.append(
            GameSource(
                tag=parent.name,
                traj_path=fp,
                summary_csv=s_csv if s_csv.exists() else None,
                events_csv=e_csv if e_csv.exists() else None,
            )
        )

    for p in paths:
        if p.is_file():
            head = p.read_bytes()[:8]
            if head == COEV1_MAGIC:
                s_csv = p.parent / "summary.csv"
                e_csv = p.parent / "events.csv"
                sources.append(
                    GameSource(
                        tag=p.stem,
                        coev1_path=p,
                        summary_csv=s_csv if s_csv.exists() else None,
                        events_csv=e_csv if e_csv.exists() else None,
                    )
                )
            else:
                _add_traj_file(p)
        elif p.is_dir():
            # Direct game directory check first
            direct_traj = None
            for nm in ("traj_v2.cvtraj", "traj.cvtraj"):
                cand = p / nm
                if cand.is_file():
                    direct_traj = cand
                    break
            if direct_traj is not None:
                _add_traj_file(direct_traj)
                continue

            for fp in sorted(p.rglob("*")):
                if not fp.is_file():
                    continue
                if fp.name in ("traj_v2.cvtraj", "traj.cvtraj"):
                    _add_traj_file(fp)
                elif fp.suffix == ".bin" and fp.stat().st_size >= 8 and fp.read_bytes()[:8] == COEV1_MAGIC:
                    sources.append(GameSource(tag=fp.stem, coev1_path=fp))

    if max_games > 0 and len(sources) > max_games:
        sources = sources[:max_games]
    return sources


def _parse_summary_csv(path: Path) -> Dict[int, Dict[int, PlayerTurnStats]]:
    """Return `summary[player_id][turn] = PlayerTurnStats`."""
    by_p: Dict[int, Dict[int, PlayerTurnStats]] = defaultdict(dict)
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                turn = int(row["turn"])
                pid = int(row["player"])
            except (KeyError, ValueError):
                continue
            by_p[pid][turn] = PlayerTurnStats(
                turn=turn,
                civ=str(row.get("civ", "")),
                alive=int(row.get("alive", 1) or 0),
                cities=int(row.get("cities", 0) or 0),
                population=int(row.get("population", 0) or 0),
                land=int(row.get("land", 0) or 0),
                wonders=int(row.get("wonders", 0) or 0),
                workers=int(row.get("workers", 0) or 0),
                improved_plots=int(row.get("improved_plots", 0) or 0),
                wars=int(row.get("wars", 0) or 0),
            )
    return by_p


def _parse_captures_csv(path: Path) -> Dict[Tuple[int, int], int]:
    """Return `captures[(player_id, turn)] = num_cities_captured` from `events.csv`."""
    caps: Dict[Tuple[int, int], int] = defaultdict(int)
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("type") != "capture":
                continue
            try:
                turn = int(row["turn"])
                attacker = int(row["a"])
            except (KeyError, ValueError):
                continue
            caps[(attacker, turn)] += 1
    return caps


def _decode_num_cities(s_val: float) -> int:
    return max(0, int(round(math.expm1(max(0.0, float(s_val)) * 3.0))))


def _decode_city_pop(s_val: float) -> int:
    return max(0, int(round(math.expm1(max(0.0, float(s_val)) * 4.0))))


def _decode_est_turns(c6_val: float) -> int:
    return max(1, int(round(math.expm1(max(0.0, float(c6_val)) * 4.0))))


def _phase_name(turn: int) -> str:
    if turn <= 80:
        return "early_le80"
    if turn <= 160:
        return "mid_81_160"
    return "late_gt160"


def audit_game_batch(
    tag: str,
    batch: TrajBatchV2,
    summary_by_p: Optional[Dict[int, Dict[int, PlayerTurnStats]]] = None,
    captures: Optional[Dict[Tuple[int, int], int]] = None,
    defended_str_norm: float = 0.30,
    strong_str_norm: float = 0.45,
    idle_worker_window: int = 8,
) -> Dict[str, Any]:
    """Audit a single game's trajectory (+ optional summary/events CSVs)."""
    n = len(batch)
    traced_players: Set[int] = set(int(p) for p in np.unique(batch.player_id)) if n > 0 else set()
    all_summary_players: Set[int] = set(summary_by_p.keys()) if summary_by_p else set()
    cap_map = captures or {}

    # Detect Venice players from BOTH s[28] (IsNoAnnexing) and summary.csv civ strings
    venice_players: Set[int] = set()
    if n > 0:
        v_rows = np.flatnonzero(batch.s[:, 28] > 0.5)
        for pid in np.unique(batch.player_id[v_rows]):
            venice_players.add(int(pid))
    if summary_by_p:
        for pid, tmap in summary_by_p.items():
            for st in tmap.values():
                if "VENICE" in st.civ.upper():
                    venice_players.add(int(pid))
                break

    # Max turn observed in this game
    max_turn_traj = int(batch.turn.max()) if n > 0 else 0
    max_turn_sum = 0
    if summary_by_p:
        for tmap in summary_by_p.values():
            if tmap:
                max_turn_sum = max(max_turn_sum, max(tmap.keys()))
    max_turn = max(max_turn_traj, max_turn_sum)

    # ---- 1. Reconstruct city-founded turns & per-(player, turn) wonders ----
    founded_turns_by_p: Dict[int, List[int]] = defaultdict(list)
    wonders_by_pt: Dict[int, Dict[int, int]] = defaultdict(dict)

    if summary_by_p:
        for pid, tmap in summary_by_p.items():
            turns_sorted = sorted(tmap.keys())
            prev_cities: Optional[int] = None
            for t in turns_sorted:
                st = tmap[t]
                wonders_by_pt[pid][t] = st.wonders
                if prev_cities is not None and t >= 2 and st.cities > prev_cities:
                    dc = st.cities - prev_cities
                    n_cap = cap_map.get((pid, t), 0)
                    n_founded = max(0, dc - n_cap)
                    for _ in range(n_founded):
                        founded_turns_by_p[pid].append(t)
                prev_cities = st.cities
    elif n > 0:
        # Fallback: reconstruct cities & wonders directly from s[2] & s[24] in .cvtraj
        for pid in sorted(traced_players):
            p_idx = np.flatnonzero(batch.player_id == pid)
            order = np.argsort(batch.turn[p_idx], kind="stable")
            p_idx = p_idx[order]
            prev_c: Optional[int] = None
            last_t = -1
            for r in p_idx:
                t = int(batch.turn[r])
                c_now = _decode_num_cities(float(batch.s[r, 2]))
                w_now = int(round(max(0.0, float(batch.s[r, 24])) * 8.0))
                wonders_by_pt[pid][t] = max(wonders_by_pt[pid].get(t, 0), w_now)
                if t != last_t:
                    if prev_c is not None and t >= 2 and c_now > prev_c:
                        for _ in range(c_now - prev_c):
                            founded_turns_by_p[pid].append(t)
                    prev_c = c_now
                    last_t = t

    # ---- 2. H5 Settle evaluations by player ----
    h5_idx = np.flatnonzero(batch.hook_id == HOOK_SETTLE) if n > 0 else np.empty(0, dtype=np.int64)
    h5_turns_by_p: Dict[int, List[int]] = defaultdict(list)
    h5_unique_pt: Set[Tuple[int, int]] = set()
    venice_h5_calls = 0
    venice_h5_violations: List[Dict[str, Any]] = []
    for r in h5_idx:
        pid = int(batch.player_id[r])
        t = int(batch.turn[r])
        h5_turns_by_p[pid].append(t)
        h5_unique_pt.add((pid, t))
        if pid in venice_players or float(batch.s[r, 28]) > 0.5:
            venice_h5_calls += 1
            venice_h5_violations.append({"game": tag, "player": pid, "turn": t, "hook": "H5_SETTLE"})

    # ---- 3. H0 Expansion Chain + Venice Safety + H0 Worker/Siege/Wonder events ----
    h0_idx = np.flatnonzero(batch.hook_id == HOOK_CITY_PROD) if n > 0 else np.empty(0, dtype=np.int64)

    phases = ("early_le80", "mid_81_160", "late_gt160")
    exp_phase = {
        ph: {
            "h0_total": 0,
            "settler_legal": 0,
            "in_shortlist_given_legal": 0,
            "injected_in_shortlist_given_legal": 0,
            "h0_chosen_given_legal": 0,
            "vp_chosen_given_legal": 0,
            "h0_chosen_with_h5_followup": 0,
            "h0_chosen_with_city_founded": 0,
        }
        for ph in phases
    }

    venice_h0_total = 0
    venice_settler_in_shortlist = 0
    venice_settler_injected = 0
    venice_settler_chosen = 0
    venice_violations: List[Dict[str, Any]] = list(venice_h5_violations)

    h0_worker_need_rows = 0
    h0_worker_in_shortlist_when_needed = 0
    h0_worker_chosen_when_needed = 0
    h0_worker_vp_chosen_when_needed = 0

    # Store H0 siege availability by (player, turn) for H3 cross-link
    h0_siege_by_p: Dict[int, List[Tuple[int, bool, bool]]] = defaultdict(list)
    # Store H0 WorldWonder choices for completion vs loss audit
    wonder_picks_by_p: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    for r in h0_idx:
        pid = int(batch.player_id[r])
        t = int(batch.turn[r])
        k = int(batch.num_cands[r])
        if k <= 0:
            continue
        ch = int(batch.chosen_idx[r])
        c = batch.cands[r, :k]
        b = batch.base_scores[r, :k]
        b_cen = np.clip(b - float(b.max()), -3.5, 0.0)
        vp_pick = int(np.argmax(b_cen))

        is_bldg = c[:, 0] > 0.5
        is_unit = (c[:, 1] > 0.5) | (c[:, 4] > 0.5) | (c[:, 5] > 0.5)
        is_settler = is_unit & (c[:, 8] > 0.5)
        is_siege = is_unit & (c[:, 12] > 0.5)
        is_worker = is_unit & (c[:, 14] > 0.5)
        is_wonder = is_bldg & (c[:, 7] > 0.75)

        s_row = batch.s[r]
        is_venice = (pid in venice_players) or (float(s_row[28]) > 0.5)
        is_puppet = float(s_row[44]) > 0.5
        num_cities = _decode_num_cities(float(s_row[2]))
        city_pop = _decode_city_pop(float(s_row[40]))
        if summary_by_p and pid in summary_by_p and t in summary_by_p[pid]:
            num_cities = summary_by_p[pid][t].cities

        settler_present = bool(is_settler.any())
        settler_chosen = bool(0 <= ch < k and is_settler[ch])
        settler_vp = bool(is_settler[vp_pick])
        # Detect low-weight W12 fallback injection (~log(1/20) = -2.9957)
        settler_injected = False
        if settler_present:
            s_slots = np.flatnonzero(is_settler)
            if bool((b_cen[s_slots] <= -2.95).any()):
                settler_injected = True

        # Venice safety check (every H0 row for Venice)
        if is_venice:
            venice_h0_total += 1
            if settler_present:
                venice_settler_in_shortlist += 1
                if settler_injected:
                    venice_settler_injected += 1
                if settler_chosen:
                    venice_settler_chosen += 1
                venice_violations.append(
                    {
                        "game": tag,
                        "player": pid,
                        "turn": t,
                        "injected": settler_injected,
                        "chosen": settler_chosen,
                    }
                )

        # Expansion funnel (settler legal = !Venice & !puppet & cities < 6 & pop >= 2)
        ph = _phase_name(t)
        ep_st = exp_phase[ph]
        ep_st["h0_total"] += 1
        settler_legal = (not is_venice) and (not is_puppet) and (num_cities < 6) and (city_pop >= 2)
        if settler_legal:
            ep_st["settler_legal"] += 1
            if settler_present:
                ep_st["in_shortlist_given_legal"] += 1
                if settler_injected:
                    ep_st["injected_in_shortlist_given_legal"] += 1
            if settler_chosen:
                ep_st["h0_chosen_given_legal"] += 1
                # Check H5 followup within [t, t + 25]
                if any(t <= ht <= t + 25 for ht in h5_turns_by_p.get(pid, ())):
                    ep_st["h0_chosen_with_h5_followup"] += 1
                # Check city founded within [t + 1, t + 35]
                if any(t < ft <= t + 35 for ft in founded_turns_by_p.get(pid, ())):
                    ep_st["h0_chosen_with_city_founded"] += 1
            if settler_vp:
                ep_st["vp_chosen_given_legal"] += 1

        # Worker-need H0 cross-check
        need_worker = False
        if summary_by_p and pid in summary_by_p and t in summary_by_p[pid]:
            pst = summary_by_p[pid][t]
            need_worker = (pst.cities >= 1) and (pst.workers < pst.cities + 1)
        else:
            # Fallback when summary.csv absent: early/mid low city-pop empire
            need_worker = (num_cities >= 1) and (t <= 140)
        if need_worker and not is_puppet:
            h0_worker_need_rows += 1
            if bool(is_worker.any()):
                h0_worker_in_shortlist_when_needed += 1
            if bool(0 <= ch < k and is_worker[ch]):
                h0_worker_chosen_when_needed += 1
            if bool(is_worker[vp_pick]):
                h0_worker_vp_chosen_when_needed += 1

        # Siege availability record
        h0_siege_by_p[pid].append((t, bool(is_siege.any()), bool(0 <= ch < k and is_siege[ch])))

        # Wonder pick record
        if 0 <= ch < k and bool(is_wonder[ch]):
            est_t = _decode_est_turns(float(c[ch, 6]))
            wonder_picks_by_p[pid].append((t, est_t))

    # Venice non-capture city acquisitions (Merchant of Venice CS purchases; informational only)
    venice_city_acquisitions_non_capture = sum(len(founded_turns_by_p.get(pid, ())) for pid in venice_players)

    # Aggregate expansion totals across phases
    exp_total = {k: sum(exp_phase[ph][k] for ph in phases) for k in exp_phase[phases[0]].keys()}
    traced_cities_founded = sum(len(founded_turns_by_p.get(pid, ())) for pid in traced_players)
    traced_h5_calls = len(h5_idx)
    traced_h5_unique_turns = len(h5_unique_pt)

    # ---- 4. Worker-Need Diagnostic (from summary.csv) ----
    worker_eval_players = traced_players if (summary_by_p and (traced_players & all_summary_players)) else all_summary_players
    worker_turns = 0
    worker_under_cap_turns = 0
    worker_idle_turns = 0
    worker_zero_improved_with_workers_turns = 0
    sum_unimproved_tiles = 0.0
    sum_unimproved_ratio = 0.0
    sum_worked_deficit = 0.0
    sum_workers_per_city = 0.0

    if summary_by_p:
        for pid in sorted(worker_eval_players):
            tmap = summary_by_p.get(pid)
            if not tmap:
                continue
            turns_sorted = sorted(tmap.keys())
            imp_hist: Dict[int, int] = {t: tmap[t].improved_plots for t in turns_sorted}
            for t in turns_sorted:
                st = tmap[t]
                if not st.alive or st.cities <= 0:
                    continue
                worker_turns += 1
                workable_land = max(0, st.land - st.cities)
                unimproved = max(0, workable_land - st.improved_plots)
                unimp_ratio = float(unimproved) / float(max(1, workable_land))
                worked_def = max(0, st.population - st.improved_plots)
                sum_unimproved_tiles += float(unimproved)
                sum_unimproved_ratio += unimp_ratio
                sum_worked_deficit += float(worked_def)
                sum_workers_per_city += float(st.workers) / float(max(1, st.cities))
                if st.workers < st.cities + 1:
                    worker_under_cap_turns += 1
                if st.workers > 0 and st.improved_plots == 0 and unimproved >= 2:
                    worker_zero_improved_with_workers_turns += 1
                # Rolling window stalled-improvement check (workers present + unimproved land, zero gain over W turns)
                t_prev = t - idle_worker_window
                if st.workers > 0 and unimproved >= 2 and t_prev in imp_hist:
                    if st.improved_plots <= imp_hist[t_prev]:
                        worker_idle_turns += 1

    # ---- 5. Siege-Need Diagnostic (H3 targeting defended cities) ----
    h3_idx = np.flatnonzero(batch.hook_id == HOOK_MILITARY_NAVAL) if n > 0 else np.empty(0, dtype=np.int64)
    h3_total = len(h3_idx)
    h3_defended = 0
    h3_strong = 0
    h3_defended_zero_siege = 0
    h3_strong_zero_siege = 0
    h3_defended_siege_share_sum = 0.0
    h3_defended_h0_windows = 0
    h3_defended_h0_siege_in_shortlist = 0
    h3_defended_h0_siege_chosen = 0

    for r in h3_idx:
        pid = int(batch.player_id[r])
        t = int(batch.turn[r])
        k = int(batch.num_cands[r])
        ch = int(batch.chosen_idx[r])
        if not (0 <= ch < k):
            continue
        tgt_str = float(batch.cands[r, ch, 9])
        siege_share = float(batch.s[r, 44])
        if tgt_str >= defended_str_norm:
            h3_defended += 1
            h3_defended_siege_share_sum += siege_share
            if siege_share <= 1e-4:
                h3_defended_zero_siege += 1
                # Check if player's H0 in [t - 5, t + 15] had Siege in shortlist / chose Siege
                win_h0 = [x for x in h0_siege_by_p.get(pid, ()) if (t - 5) <= x[0] <= (t + 15)]
                if win_h0:
                    h3_defended_h0_windows += 1
                    if any(x[1] for x in win_h0):
                        h3_defended_h0_siege_in_shortlist += 1
                    if any(x[2] for x in win_h0):
                        h3_defended_h0_siege_chosen += 1
        if tgt_str >= strong_str_norm:
            h3_strong += 1
            if siege_share <= 1e-4:
                h3_strong_zero_siege += 1

    # ---- 6. Wonder Completion vs Loss Rate ----
    wonder_attempts = 0
    wonder_completed = 0
    wonder_lost_rival = 0
    wonder_abandoned = 0
    wonder_truncated_end = 0
    wonder_est_turns_completed: List[int] = []
    wonder_est_turns_lost: List[int] = []

    for pid, picks in wonder_picks_by_p.items():
        picks_sorted = sorted(picks, key=lambda x: x[0])
        # Deduplicate repeated H0 picks within 4 turns into distinct attempts
        attempts: List[Tuple[int, int]] = []
        for t_pick, est_t in picks_sorted:
            if not attempts or (t_pick - attempts[-1][0]) > 4:
                attempts.append((t_pick, est_t))

        w_map = wonders_by_pt.get(pid, {})
        w_turns = sorted(w_map.keys())
        for t_start, est_t in attempts:
            wonder_attempts += 1
            # Baseline wonder count at or just before t_start
            w_base = 0
            for wt in w_turns:
                if wt <= t_start:
                    w_base = w_map[wt]
                else:
                    break
            horizon = t_start + max(est_t + 6, 25)
            completed = False
            for wt in w_turns:
                if t_start < wt <= horizon and w_map[wt] > w_base:
                    completed = True
                    break
            if completed:
                wonder_completed += 1
                wonder_est_turns_completed.append(est_t)
                continue
            if t_start + est_t > max_turn:
                wonder_truncated_end += 1
                continue
            # Check if any rival completed a wonder during (t_start, t_start + est_t + 4]
            rival_took = False
            rival_hi = t_start + est_t + 4
            for other_pid, ow_map in wonders_by_pt.items():
                if other_pid == pid:
                    continue
                ow_turns = sorted(ow_map.keys())
                ow_base = 0
                for wt in ow_turns:
                    if wt <= t_start:
                        ow_base = ow_map[wt]
                    elif wt <= rival_hi and ow_map[wt] > ow_base:
                        rival_took = True
                        break
                if rival_took:
                    break
            if rival_took:
                wonder_lost_rival += 1
            else:
                wonder_abandoned += 1
            wonder_est_turns_lost.append(est_t)

    return {
        "tag": tag,
        "has_summary_csv": summary_by_p is not None,
        "max_turn": max_turn,
        "traced_players": sorted(traced_players),
        "expansion": {
            "total": exp_total,
            "by_phase": exp_phase,
            "h5_calls": traced_h5_calls,
            "h5_unique_player_turns": traced_h5_unique_turns,
            "cities_founded_post_cap": traced_cities_founded,
        },
        "venice_safety": {
            "venice_players": sorted(venice_players),
            "h0_decisions": venice_h0_total,
            "settler_in_shortlist": venice_settler_in_shortlist,
            "settler_injected": venice_settler_injected,
            "settler_chosen": venice_settler_chosen,
            "h5_settle_calls": venice_h5_calls,
            "city_acquisitions_non_capture": venice_city_acquisitions_non_capture,
            "passed": (
                venice_settler_in_shortlist == 0
                and venice_settler_injected == 0
                and venice_settler_chosen == 0
                and venice_h5_calls == 0
            ),
            "violations": venice_violations,
        },
        "worker_need": {
            "summary_player_turns": worker_turns,
            "under_cap_turns": worker_under_cap_turns,
            "idle_worker_turns": worker_idle_turns,
            "zero_improved_with_workers_turns": worker_zero_improved_with_workers_turns,
            "sum_unimproved_tiles": sum_unimproved_tiles,
            "sum_unimproved_ratio": sum_unimproved_ratio,
            "sum_worked_deficit": sum_worked_deficit,
            "sum_workers_per_city": sum_workers_per_city,
            "h0_need_rows": h0_worker_need_rows,
            "h0_in_shortlist": h0_worker_in_shortlist_when_needed,
            "h0_chosen": h0_worker_chosen_when_needed,
            "h0_vp_chosen": h0_worker_vp_chosen_when_needed,
        },
        "siege_need": {
            "h3_total": h3_total,
            "h3_defended": h3_defended,
            "h3_strong": h3_strong,
            "h3_defended_zero_siege": h3_defended_zero_siege,
            "h3_strong_zero_siege": h3_strong_zero_siege,
            "h3_defended_siege_share_sum": h3_defended_siege_share_sum,
            "h3_defended_h0_windows": h3_defended_h0_windows,
            "h3_defended_h0_siege_in_shortlist": h3_defended_h0_siege_in_shortlist,
            "h3_defended_h0_siege_chosen": h3_defended_h0_siege_chosen,
        },
        "wonders": {
            "attempts": wonder_attempts,
            "completed": wonder_completed,
            "lost_to_rival": wonder_lost_rival,
            "abandoned": wonder_abandoned,
            "truncated_at_end": wonder_truncated_end,
            "est_turns_completed": wonder_est_turns_completed,
            "est_turns_lost": wonder_est_turns_lost,
        },
    }


def aggregate_reports(reports: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-game audit dictionaries into a single summary dict."""
    phases = ("early_le80", "mid_81_160", "late_gt160")
    exp_keys = (
        "h0_total",
        "settler_legal",
        "in_shortlist_given_legal",
        "injected_in_shortlist_given_legal",
        "h0_chosen_given_legal",
        "vp_chosen_given_legal",
        "h0_chosen_with_h5_followup",
        "h0_chosen_with_city_founded",
    )
    exp_total = {k: sum(r["expansion"]["total"][k] for r in reports) for k in exp_keys}
    exp_phase = {
        ph: {k: sum(r["expansion"]["by_phase"][ph][k] for r in reports) for k in exp_keys}
        for ph in phases
    }

    all_venice_violations: List[Dict[str, Any]] = []
    for r in reports:
        all_venice_violations.extend(r["venice_safety"]["violations"])

    v_tot = {
        "games_with_venice": sum(1 for r in reports if len(r["venice_safety"]["venice_players"]) > 0),
        "h0_decisions": sum(r["venice_safety"]["h0_decisions"] for r in reports),
        "settler_in_shortlist": sum(r["venice_safety"]["settler_in_shortlist"] for r in reports),
        "settler_injected": sum(r["venice_safety"]["settler_injected"] for r in reports),
        "settler_chosen": sum(r["venice_safety"]["settler_chosen"] for r in reports),
        "h5_settle_calls": sum(r["venice_safety"]["h5_settle_calls"] for r in reports),
        "city_acquisitions_non_capture": sum(r["venice_safety"]["city_acquisitions_non_capture"] for r in reports),
        "violations": all_venice_violations,
    }
    v_tot["passed"] = (
        v_tot["settler_in_shortlist"] == 0
        and v_tot["settler_injected"] == 0
        and v_tot["settler_chosen"] == 0
        and v_tot["h5_settle_calls"] == 0
    )

    w_keys = (
        "summary_player_turns",
        "under_cap_turns",
        "idle_worker_turns",
        "zero_improved_with_workers_turns",
        "sum_unimproved_tiles",
        "sum_unimproved_ratio",
        "sum_worked_deficit",
        "sum_workers_per_city",
        "h0_need_rows",
        "h0_in_shortlist",
        "h0_chosen",
        "h0_vp_chosen",
    )
    w_tot = {k: sum(r["worker_need"][k] for r in reports) for k in w_keys}

    s_keys = (
        "h3_total",
        "h3_defended",
        "h3_strong",
        "h3_defended_zero_siege",
        "h3_strong_zero_siege",
        "h3_defended_siege_share_sum",
        "h3_defended_h0_windows",
        "h3_defended_h0_siege_in_shortlist",
        "h3_defended_h0_siege_chosen",
    )
    s_tot = {k: sum(r["siege_need"][k] for r in reports) for k in s_keys}

    est_comp: List[int] = []
    est_lost: List[int] = []
    for r in reports:
        est_comp.extend(r["wonders"]["est_turns_completed"])
        est_lost.extend(r["wonders"]["est_turns_lost"])
    wn_tot = {
        "attempts": sum(r["wonders"]["attempts"] for r in reports),
        "completed": sum(r["wonders"]["completed"] for r in reports),
        "lost_to_rival": sum(r["wonders"]["lost_to_rival"] for r in reports),
        "abandoned": sum(r["wonders"]["abandoned"] for r in reports),
        "truncated_at_end": sum(r["wonders"]["truncated_at_end"] for r in reports),
        "mean_est_turns_completed": float(np.mean(est_comp)) if est_comp else 0.0,
        "mean_est_turns_lost": float(np.mean(est_lost)) if est_lost else 0.0,
    }
    resolved = wn_tot["completed"] + wn_tot["lost_to_rival"] + wn_tot["abandoned"]
    wn_tot["resolved"] = resolved
    wn_tot["completion_rate"] = float(wn_tot["completed"]) / float(max(1, resolved)) if resolved > 0 else 0.0
    wn_tot["loss_rate"] = float(wn_tot["lost_to_rival"] + wn_tot["abandoned"]) / float(max(1, resolved)) if resolved > 0 else 0.0

    return {
        "num_games": len(reports),
        "games_with_summary_csv": sum(1 for r in reports if r["has_summary_csv"]),
        "expansion": {
            "total": exp_total,
            "by_phase": exp_phase,
            "h5_calls": sum(r["expansion"]["h5_calls"] for r in reports),
            "h5_unique_player_turns": sum(r["expansion"]["h5_unique_player_turns"] for r in reports),
            "cities_founded_post_cap": sum(r["expansion"]["cities_founded_post_cap"] for r in reports),
        },
        "venice_safety": v_tot,
        "worker_need": w_tot,
        "siege_need": s_tot,
        "wonders": wn_tot,
    }


def _pct(num: float, den: float) -> str:
    if den <= 0:
        return "   -- "
    return f"{100.0 * float(num) / float(den):5.1f}%"


def print_report(agg: Dict[str, Any], elapsed_s: float) -> None:
    print("=" * 92)
    print(
        f"EXPANSION CHAIN & VENICE-SAFETY DIAGNOSTIC "
        f"({agg['num_games']} games, summary.csv in {agg['games_with_summary_csv']}/{agg['num_games']})"
    )
    print("=" * 92)

    # 1. H0 -> H5 -> City Founded
    ex = agg["expansion"]
    et = ex["total"]
    print("\n1. H0 -> H5 -> CITY FOUNDED EXPANSION FUNNEL (legal: cities<6, pop>=2, !Venice, !puppet)")
    hdr = f"{'Phase':14s} {'H0_N':>7s} {'Legal':>7s} {'InH0%':>7s} {'Inj%':>6s} {'VPpk%':>7s} {'H0pk%':>7s} {'->H5%':>7s} {'->Fnd%':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for label, d in [
        ("ALL", et),
        ("Early <=80", ex["by_phase"]["early_le80"]),
        ("Mid 81-160", ex["by_phase"]["mid_81_160"]),
        ("Late >160", ex["by_phase"]["late_gt160"]),
    ]:
        leg = d["settler_legal"]
        ins = d["in_shortlist_given_legal"]
        ch = d["h0_chosen_given_legal"]
        print(
            f"{label:14s} {d['h0_total']:7d} {leg:7d} "
            f"{_pct(ins, leg):>7s} {_pct(d['injected_in_shortlist_given_legal'], leg):>6s} "
            f"{_pct(d['vp_chosen_given_legal'], leg):>7s} {_pct(ch, leg):>7s} "
            f"{_pct(d['h0_chosen_with_h5_followup'], ch):>7s} {_pct(d['h0_chosen_with_city_founded'], ch):>7s}"
        )
    print(
        f"  Totals: H5_calls={ex['h5_calls']} (unique player-turns={ex['h5_unique_player_turns']}), "
        f"cities_founded_post_cap={ex['cities_founded_post_cap']}"
    )

    # 2. Venice Safety
    vs = agg["venice_safety"]
    status = "PASS (0 violations)" if vs["passed"] else f"FAIL ({len(vs['violations'])} violations!)"
    print(f"\n2. VENICE SAFETY CHECK: {status}")
    print(
        f"  games_with_venice={vs['games_with_venice']} | H0_decisions={vs['h0_decisions']} | "
        f"settler_in_H0={vs['settler_in_shortlist']} (injected={vs['settler_injected']}, chosen={vs['settler_chosen']}) | "
        f"H5_calls={vs['h5_settle_calls']} | MoV/peaceful_city_acquisitions={vs['city_acquisitions_non_capture']}"
    )
    for v in vs["violations"][:5]:
        print(f"    VIOLATION: {v}")

    # 3. Worker-Need
    wn = agg["worker_need"]
    print("\n3. WORKER-NEED DIAGNOSTIC (Unimproved Tiles vs Idle Workers)")
    pt = wn["summary_player_turns"]
    if pt > 0:
        print(
            f"  summary_player_turns={pt} | avg_workers/city={wn['sum_workers_per_city'] / pt:.2f} | "
            f"under_cap(w<c+1)={_pct(wn['under_cap_turns'], pt)} | "
            f"avg_unimproved_tiles={wn['sum_unimproved_tiles'] / pt:.1f} ({100.0 * wn['sum_unimproved_ratio'] / pt:.1f}%)"
        )
        print(
            f"  avg_worked_tile_deficit={wn['sum_worked_deficit'] / pt:.1f} | "
            f"idle_worker_turns(8t_stall)={_pct(wn['idle_worker_turns'], pt)} ({wn['idle_worker_turns']}) | "
            f"workers>0_zero_improved={_pct(wn['zero_improved_with_workers_turns'], pt)}"
        )
    else:
        print("  (No summary.csv present; reporting H0 Worker shortlist/choice only)")
    print(
        f"  H0 when Worker needed: N={wn['h0_need_rows']} | in_shortlist={_pct(wn['h0_in_shortlist'], wn['h0_need_rows'])} | "
        f"VP_pick={_pct(wn['h0_vp_chosen'], wn['h0_need_rows'])} | H0_chosen={_pct(wn['h0_chosen'], wn['h0_need_rows'])}"
    )

    # 4. Siege-Need
    sg = agg["siege_need"]
    print("\n4. SIEGE-NEED DIAGNOSTIC (H3 Targeting Defended Cities)")
    h3d = sg["h3_defended"]
    mean_sh = (sg["h3_defended_siege_share_sum"] / h3d) if h3d > 0 else 0.0
    print(
        f"  H3_total={sg['h3_total']} | defended_targets(str>=1500)={h3d} | "
        f"zero_siege={_pct(sg['h3_defended_zero_siege'], h3d)} ({sg['h3_defended_zero_siege']}/{h3d}) | "
        f"mean_siege_share={100.0 * mean_sh:.1f}%"
    )
    print(
        f"  strong_targets(str>=2250)={sg['h3_strong']} | "
        f"zero_siege_on_strong={_pct(sg['h3_strong_zero_siege'], sg['h3_strong'])}"
    )
    h0w = sg["h3_defended_h0_windows"]
    print(
        f"  H0 war-window follow-through (when 0 siege): windows={h0w} | "
        f"siege_in_H0={_pct(sg['h3_defended_h0_siege_in_shortlist'], h0w)} | "
        f"siege_chosen={_pct(sg['h3_defended_h0_siege_chosen'], h0w)}"
    )

    # 5. Wonders
    wd = agg["wonders"]
    print("\n5. WORLD WONDER COMPLETION VS LOSS RATE")
    print(
        f"  attempts={wd['attempts']} | resolved={wd['resolved']} (truncated_at_end={wd['truncated_at_end']}) | "
        f"completed={wd['completed']} ({100.0 * wd['completion_rate']:.1f}%) | "
        f"lost_to_rival={wd['lost_to_rival']} | abandoned={wd['abandoned']} "
        f"(total_loss={100.0 * wd['loss_rate']:.1f}%)"
    )
    if wd["completed"] > 0 or (wd["lost_to_rival"] + wd["abandoned"]) > 0:
        print(
            f"  mean_est_build_turns: completed={wd['mean_est_turns_completed']:.1f}t vs "
            f"lost/abandoned={wd['mean_est_turns_lost']:.1f}t"
        )

    print(f"\n[audit_expansion_chain] Completed in {elapsed_s:.2f}s")


def run_audit(
    paths: Sequence[Path],
    max_games: int = 0,
    defended_str_norm: float = 0.30,
    strong_str_norm: float = 0.45,
    idle_worker_window: int = 8,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    sources = discover_game_sources(paths, max_games=max_games)
    reports: List[Dict[str, Any]] = []
    for src in sources:
        if src.coev1_path is not None:
            batch = _load_major_from_coev1(src.coev1_path)
            if batch is None:
                continue
        elif src.traj_path is not None:
            batch = read_cvtraj_v2(src.traj_path)
        else:
            continue
        summary_by_p = _parse_summary_csv(src.summary_csv) if src.summary_csv is not None else None
        captures = _parse_captures_csv(src.events_csv) if src.events_csv is not None else None
        reports.append(
            audit_game_batch(
                src.tag,
                batch,
                summary_by_p=summary_by_p,
                captures=captures,
                defended_str_norm=defended_str_norm,
                strong_str_norm=strong_str_norm,
                idle_worker_window=idle_worker_window,
            )
        )
    return aggregate_reports(reports), reports


def main() -> int:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(
        description="Trace H0->H5 expansion funnel, Venice safety, Worker-need, Siege-need, and Wonder completion."
    )
    ap.add_argument(
        "inputs",
        type=Path,
        nargs="*",
        help="Game directories, trajectory files (.cvtraj), or COEV1BIN (.bin) files.",
    )
    ap.add_argument("--max-games", type=int, default=0, help="Max games to audit (0=all).")
    ap.add_argument(
        "--defended-str-norm",
        type=float,
        default=0.30,
        help="Normalized H3 c[9] city strength threshold for defended cities (default 0.30 = 1500).",
    )
    ap.add_argument(
        "--strong-str-norm",
        type=float,
        default=0.45,
        help="Normalized H3 c[9] city strength threshold for strong/walled cities (default 0.45 = 2250).",
    )
    ap.add_argument(
        "--idle-worker-window",
        type=int,
        default=8,
        help="Turn window with zero improved_plots gain to flag stalled/idle workers (default 8).",
    )
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    ap.add_argument(
        "--strict-venice",
        action="store_true",
        help="Exit non-zero (code 2) if ANY Venice Settler injection or H5 violation is detected.",
    )
    args = ap.parse_args()

    inputs = list(args.inputs)
    if not inputs:
        for cand in (
            REPO_ROOT / "weights/v3_e5/sample_trajs",
            REPO_ROOT / "weights/w10a_harvest/eval_out/traces",
        ):
            if cand.exists():
                inputs.append(cand)
                break

    if not inputs:
        print("ERROR: No input game directories or trajectories found.", file=sys.stderr)
        return 1

    agg, per_game = run_audit(
        inputs,
        max_games=args.max_games,
        defended_str_norm=args.defended_str_norm,
        strong_str_norm=args.strong_str_norm,
        idle_worker_window=args.idle_worker_window,
    )
    elapsed = time.perf_counter() - t0
    print_report(agg, elapsed)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"aggregate": agg, "per_game": per_game}, indent=2),
            encoding="utf-8",
        )
        print(f"[audit_expansion_chain] Wrote JSON -> {args.json_out}")

    if args.strict_venice and not agg["venice_safety"]["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
