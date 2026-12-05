#!/usr/bin/env python3
"""Audit exact Settler legality (`CvCity::canTrain(UNIT_SETTLER)`) vs CP top-16 H0 shortlist omission.

Verifies on existing `.cvtraj` / `COEV1BIN` / `.tar.gz` trajectory archives:
  1. Exact `%` of early-expansion turns where `UNIT_SETTLER` was legally trainable by Civ 5 core
     engine rules (`CvCity::canTrain` + `CvPlayer::canTrainUnit`) yet OMITTED from CP's top-16
     shortlist in `CvCityStrategyAI::ChooseProduction`.
  2. Decomposition of omissions into:
       - `K < 16`: strictly deleted by CP's heuristic gates (`CheckUnitBuildSanity` / `GetWeight==0`)
         before top-16 truncation even applied.
       - `K == 16`: deleted by CP heuristics or evicted by the 16-candidate cap.
  3. Sensitivity across exact CP legality gates:
       - Core CP gate: `!IsNoAnnexing (Venice) & !IsPuppet & pop >= 2 & !IsEmpireVeryUnhappy (happy > -10)`
       - Unfiltered happiness check (`!Venice & !puppet & pop >= 2`)
       - Strict `no_active_settler_window` (excludes cities within estimated build time of a prior
         H0 Settler choice, and uses `ENT1` own-settler tokens when present)
       - VP pop threshold (`pop >= 4`) sensitivity
  4. Overall H0 shortlist saturation (`mean K`, `% K == 16`) by game phase.

Usage:
  uv run python scripts/audit_settler_legality.py
  uv run python scripts/audit_settler_legality.py --dataset w10a=weights/w10a_harvest/eval_out/traces
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import tarfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from civ_ai.civ5.training.coev_episode_parser import COEV1_MAGIC, unpack_episode_coev1
from civ_ai.civ5.training.dataset import TrajBatchV2, read_cvtraj_v2, read_cvtraj_v2_bytes

HOOK_CITY_PROD = 0
CP_VERY_UNHAPPY_THRESHOLD = -10.0  # CvPlayer::IsEmpireVeryUnhappy() in CP/BNW


@dataclass
class LoadedGame:
    tag: str
    batch: TrajBatchV2
    cities_by_pt: Optional[Dict[Tuple[int, int], int]] = None
    venice_from_csv: Optional[Set[int]] = None


def _decode_num_cities(s2: np.ndarray) -> np.ndarray:
    return np.maximum(0, np.rint(np.expm1(np.maximum(0.0, s2.astype(np.float64)) * 3.0))).astype(np.int32)


def _decode_city_pop(s40: np.ndarray) -> np.ndarray:
    return np.maximum(0, np.rint(np.expm1(np.maximum(0.0, s40.astype(np.float64)) * 4.0))).astype(np.int32)


def _decode_est_turns(c6: float) -> int:
    return max(1, int(round(math.expm1(max(0.0, float(c6)) * 4.0))))


def _parse_summary_text(text: str) -> Tuple[Dict[Tuple[int, int], int], Set[int]]:
    cities_by_pt: Dict[Tuple[int, int], int] = {}
    venice_pids: Set[int] = set()
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        try:
            turn = int(row["turn"])
            pid = int(row["player"])
            cities = int(row.get("cities", 0) or 0)
        except (KeyError, ValueError):
            continue
        cities_by_pt[(pid, turn)] = cities
        if "VENICE" in str(row.get("civ", "")).upper():
            venice_pids.add(pid)
    return cities_by_pt, venice_pids


def _load_coev1(bin_path: Path) -> Optional[TrajBatchV2]:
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
    max_k = max(16, int(nc.max())) if n > 0 else 16
    if tr.base_scores is not None and tr.cands is not None and tr.cand_mask is not None:
        base_scores = tr.base_scores.astype(np.float32)
        cands = tr.cands.astype(np.float32)
        cand_mask = tr.cand_mask.astype(bool)
    else:
        assert tr.flat_base is not None and tr.flat_cands is not None
        flat_b = tr.flat_base.astype(np.float32)
        flat_c = tr.flat_cands.astype(np.float32)
        base_scores = np.zeros((n, max_k), dtype=np.float32)
        cands = np.zeros((n, max_k, 24), dtype=np.float32)
        cand_mask = np.zeros((n, max_k), dtype=bool)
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


def load_games_from_path(root: Path, max_games: int = 0) -> List[LoadedGame]:
    """Load all trajectory games from a file, directory, or `.tar.gz` archive set."""
    games: List[LoadedGame] = []
    if not root.exists():
        return games

    def _hit_cap() -> bool:
        return max_games > 0 and len(games) >= max_games

    if root.is_file():
        if root.name.endswith(".tar.gz") or root.name.endswith(".tgz"):
            games.extend(_load_games_from_tar(root, max_games))
        elif root.suffix == ".bin" and root.stat().st_size >= 8 and root.read_bytes()[:8] == COEV1_MAGIC:
            b = _load_coev1(root)
            if b is not None and len(b) > 0:
                games.append(LoadedGame(tag=root.stem, batch=b))
        else:
            b = read_cvtraj_v2(root)
            s_csv = root.parent / "summary.csv"
            c_map, v_set = _parse_summary_text(s_csv.read_text(encoding="utf-8", errors="replace")) if s_csv.is_file() else (None, None)
            games.append(LoadedGame(tag=root.name, batch=b, cities_by_pt=c_map, venice_from_csv=v_set))
        return games

    # Directory walk: handle .cvtraj, .bin, and .tar.gz archives
    seen_dirs: Set[Path] = set()
    for fp in sorted(root.rglob("*")):
        if _hit_cap():
            break
        if not fp.is_file():
            continue
        if fp.name in ("traj_v2.cvtraj", "traj.cvtraj") or fp.suffix == ".cvtraj":
            if fp.name in ("tact.cvtraj", "diplo.cvtraj", "civics.cvtraj", "econ.cvtraj"):
                continue
            parent = fp.parent.resolve()
            if fp.name in ("traj_v2.cvtraj", "traj.cvtraj") and parent in seen_dirs:
                continue
            seen_dirs.add(parent)
            b = read_cvtraj_v2(fp)
            if len(b) == 0:
                continue
            s_csv = fp.parent / "summary.csv"
            c_map, v_set = _parse_summary_text(s_csv.read_text(encoding="utf-8", errors="replace")) if s_csv.is_file() else (None, None)
            games.append(LoadedGame(tag=fp.parent.name, batch=b, cities_by_pt=c_map, venice_from_csv=v_set))
        elif fp.name.endswith(".tar.gz") or fp.name.endswith(".tgz"):
            rem = (max_games - len(games)) if max_games > 0 else 0
            games.extend(_load_games_from_tar(fp, rem))
        elif fp.suffix == ".bin" and fp.stat().st_size >= 8 and fp.read_bytes()[:8] == COEV1_MAGIC:
            b = _load_coev1(fp)
            if b is not None and len(b) > 0:
                games.append(LoadedGame(tag=fp.stem, batch=b))
    return games


def _load_games_from_tar(tar_path: Path, max_games: int = 0) -> List[LoadedGame]:
    games: List[LoadedGame] = []
    trajs_by_dir: Dict[str, bytes] = {}
    summaries_by_dir: Dict[str, str] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            base = Path(name).name
            parent = str(Path(name).parent)
            if base in ("traj_v2.cvtraj", "traj.cvtraj"):
                f = tf.extractfile(member)
                if f is not None:
                    trajs_by_dir[parent] = f.read()
            elif base == "summary.csv":
                f = tf.extractfile(member)
                if f is not None:
                    summaries_by_dir[parent] = f.read().decode("utf-8", errors="replace")
    for parent in sorted(trajs_by_dir.keys()):
        if max_games > 0 and len(games) >= max_games:
            break
        raw = trajs_by_dir[parent]
        if not raw:
            continue
        b = read_cvtraj_v2_bytes(raw, source=f"{tar_path.name}:{parent}")
        if len(b) == 0:
            continue
        c_map, v_set = _parse_summary_text(summaries_by_dir[parent]) if parent in summaries_by_dir else (None, None)
        games.append(LoadedGame(tag=f"{tar_path.stem}/{parent}", batch=b, cities_by_pt=c_map, venice_from_csv=v_set))
    return games


def _make_bucket() -> Dict[str, int]:
    return {
        "h0_rows": 0,
        "settler_legal": 0,
        "in_shortlist": 0,
        "in_shortlist_natural": 0,
        "in_shortlist_w12_inj": 0,
        "omitted": 0,
        "omitted_k_lt16": 0,
        "omitted_k_eq16": 0,
        "h0_chosen": 0,
        "vp_argmax": 0,
        "legal_no_active_settler": 0,
        "omitted_no_active_settler": 0,
        "legal_pop4": 0,
        "omitted_pop4": 0,
        "legal_ignore_happy": 0,
        "omitted_ignore_happy": 0,
        "k_sum": 0,
        "k_eq16": 0,
    }


def _pct(num: int, den: int) -> float:
    return (100.0 * float(num) / float(den)) if den > 0 else 0.0


def audit_dataset(label: str, games: Sequence[LoadedGame]) -> Dict[str, Any]:
    windows = (
        "early_le60_c_lt4",
        "early_le80_c_lt6",
        "early_le100_c_lt6",
        "mid_81_160_c_lt6",
        "all_turns_c_lt6",
        "all_turns_all_cities",
    )
    buckets: Dict[str, Dict[str, int]] = {w: _make_bucket() for w in windows}
    phase_k: Dict[str, Dict[str, int]] = {
        "early_le80": {"n": 0, "k_sum": 0, "k_eq16": 0},
        "mid_81_160": {"n": 0, "k_sum": 0, "k_eq16": 0},
        "late_gt160": {"n": 0, "k_sum": 0, "k_eq16": 0},
    }
    venice_check = {"h0_rows": 0, "settler_in_shortlist": 0, "settler_chosen": 0}
    ent_settler_check = {
        "early_le80_c_lt6_legal_with_ent": 0,
        "early_le80_c_lt6_legal_ent_zero_settlers": 0,
        "early_le80_c_lt6_omitted_ent_zero_settlers": 0,
        "early_le80_c_lt6_cp_omitted_or_w12inj_ent_zero_settlers": 0,
        "early_le80_c_lt6_legal_ent_has_settler": 0,
        "early_le80_c_lt6_omitted_ent_has_settler": 0,
        "early_le80_c_lt6_cp_omitted_or_w12inj_ent_has_settler": 0,
    }

    total_h0 = 0
    total_games_used = 0
    has_any_ent = False

    for g in games:
        b = g.batch
        n = len(b)
        if n == 0:
            continue
        h0_idx = np.flatnonzero(b.hook_id == HOOK_CITY_PROD)
        if len(h0_idx) == 0:
            continue
        total_games_used += 1
        total_h0 += int(len(h0_idx))

        # Optional ENT1 own-settler count per snapshot (strict check of settlers in flight!)
        snap_own_settlers: Optional[np.ndarray] = None
        if (
            b.step_to_snap is not None
            and b.ent_units_flat is not None
            and b.ent_unit_offsets is not None
            and len(b.ent_unit_offsets) >= 2
        ):
            has_any_ent = True
            n_snaps = len(b.ent_unit_offsets) - 1
            snap_own_settlers = np.zeros(n_snaps, dtype=np.int32)
            for si in range(n_snaps):
                u0 = int(b.ent_unit_offsets[si])
                u1 = int(b.ent_unit_offsets[si + 1])
                if u1 > u0:
                    uf = b.ent_units_flat[u0:u1]
                    # unit[0] == +1.0 (own), unit[5] == 1.0 (is_settler)
                    snap_own_settlers[si] = int(np.sum((uf[:, 0] > 0.5) & (uf[:, 5] > 0.5)))

        # Detect whether s[28] is binary `cannotSettle` (post-W9c schema) vs continuous legacy feature (w8d)
        s28_vals = b.s[:, 28]
        s28_is_binary = bool(np.all((np.abs(s28_vals) < 1e-4) | (np.abs(s28_vals - 1.0) < 1e-4)))

        venice_pids: Set[int] = set(g.venice_from_csv or ())
        if s28_is_binary:
            v_rows = np.flatnonzero(s28_vals > 0.5)
            for pid in np.unique(b.player_id[v_rows]):
                venice_pids.add(int(pid))

        # Sort H0 rows by (player_id, turn) to track recent H0 settler picks (in-progress build window)
        order = np.lexsort((b.turn[h0_idx], b.player_id[h0_idx]))
        h0_sorted = h0_idx[order]

        s_h0 = b.s[h0_sorted]
        num_cities_arr = _decode_num_cities(s_h0[:, 2])
        city_pop_arr = _decode_city_pop(s_h0[:, 40])
        happy_arr = s_h0[:, 9].astype(np.float64) * 25.0

        # Track per-player recent settler build completion horizon [t_start, t_start + est_turns]
        last_settler_until_by_p: Dict[int, int] = defaultdict(lambda: -999)

        for local_i, r in enumerate(h0_sorted):
            pid = int(b.player_id[r])
            t = int(b.turn[r])
            k = int(b.num_cands[r])
            if k <= 0:
                continue
            ch = int(b.chosen_idx[r])
            c = b.cands[r, :k]
            bs = b.base_scores[r, :k]
            b_cen = np.clip(bs - float(bs.max()), -3.5, 0.0)
            vp_pick = int(np.argmax(b_cen))

            is_unit = (c[:, 1] > 0.5) | (c[:, 4] > 0.5) | (c[:, 5] > 0.5)
            is_settler = is_unit & (c[:, 8] > 0.5)
            settler_present = bool(is_settler.any())
            settler_chosen = bool(0 <= ch < k and is_settler[ch])
            settler_vp = bool(is_settler[vp_pick])
            settler_w12_inj = False
            if settler_present:
                s_slots = np.flatnonzero(is_settler)
                settler_w12_inj = bool((b_cen[s_slots] <= -2.95).any())

            is_venice = (pid in venice_pids) or (s28_is_binary and float(b.s[r, 28]) > 0.5)
            is_puppet = float(b.s[r, 44]) > 0.5
            city_pop = int(city_pop_arr[local_i])
            happy = float(happy_arr[local_i])
            num_cities = int(num_cities_arr[local_i])
            if g.cities_by_pt is not None and (pid, t) in g.cities_by_pt:
                num_cities = g.cities_by_pt[(pid, t)]

            # Phase K stats
            ph = "early_le80" if t <= 80 else ("mid_81_160" if t <= 160 else "late_gt160")
            phase_k[ph]["n"] += 1
            phase_k[ph]["k_sum"] += k
            if k >= 16:
                phase_k[ph]["k_eq16"] += 1

            if is_venice:
                venice_check["h0_rows"] += 1
                if settler_present:
                    venice_check["settler_in_shortlist"] += 1
                if settler_chosen:
                    venice_check["settler_chosen"] += 1

            # Exact CP engine legality gates (CvCity::canTrain + CvPlayer::canTrainUnit):
            #   1. Major civ (all H0 rows are major civs)
            #   2. !IsNoAnnexing (not Venice)
            #   3. !IsPuppet (puppets cannot train non-work-rate units)
            #   4. city_pop >= 2 (CP CITY_MIN_SIZE_FOR_SETTLERS == 2)
            #   5. !IsEmpireVeryUnhappy (CP VERY_UNHAPPY_CANT_TRAIN_SETTLERS == 1; happy > -10)
            # Note: Razing / Resistance cities do not produce or invoke ChooseProduction.
            not_very_unhappy = happy > (CP_VERY_UNHAPPY_THRESHOLD + 0.25)
            legal_ignore_happy = (not is_venice) and (not is_puppet) and (city_pop >= 2)
            settler_legal = legal_ignore_happy and not_very_unhappy
            legal_pop4 = (not is_venice) and (not is_puppet) and (city_pop >= 4) and not_very_unhappy

            in_recent_settler_window = t <= last_settler_until_by_p[pid]
            ent_has_settler: Optional[bool] = None
            if snap_own_settlers is not None and b.step_to_snap is not None:
                si = int(b.step_to_snap[r])
                if 0 <= si < len(snap_own_settlers):
                    ent_has_settler = bool(snap_own_settlers[si] > 0)

            no_active_settler = (not in_recent_settler_window) and (ent_has_settler is not True)

            if settler_legal and t <= 80 and num_cities < 6 and ent_has_settler is not None:
                ent_settler_check["early_le80_c_lt6_legal_with_ent"] += 1
                cp_naturally_omitted = (not settler_present) or settler_w12_inj
                if ent_has_settler:
                    ent_settler_check["early_le80_c_lt6_legal_ent_has_settler"] += 1
                    if not settler_present:
                        ent_settler_check["early_le80_c_lt6_omitted_ent_has_settler"] += 1
                    if cp_naturally_omitted:
                        ent_settler_check["early_le80_c_lt6_cp_omitted_or_w12inj_ent_has_settler"] += 1
                else:
                    ent_settler_check["early_le80_c_lt6_legal_ent_zero_settlers"] += 1
                    if not settler_present:
                        ent_settler_check["early_le80_c_lt6_omitted_ent_zero_settlers"] += 1
                    if cp_naturally_omitted:
                        ent_settler_check["early_le80_c_lt6_cp_omitted_or_w12inj_ent_zero_settlers"] += 1

            active_windows: List[str] = ["all_turns_all_cities"]
            if num_cities < 6:
                active_windows.append("all_turns_c_lt6")
                if t <= 60 and num_cities < 4:
                    active_windows.append("early_le60_c_lt4")
                if t <= 80:
                    active_windows.append("early_le80_c_lt6")
                if t <= 100:
                    active_windows.append("early_le100_c_lt6")
                if 81 <= t <= 160:
                    active_windows.append("mid_81_160_c_lt6")

            for wname in active_windows:
                bk = buckets[wname]
                bk["h0_rows"] += 1
                bk["k_sum"] += k
                if k >= 16:
                    bk["k_eq16"] += 1
                if legal_ignore_happy:
                    bk["legal_ignore_happy"] += 1
                    if not settler_present:
                        bk["omitted_ignore_happy"] += 1
                if legal_pop4:
                    bk["legal_pop4"] += 1
                    if not settler_present:
                        bk["omitted_pop4"] += 1
                if settler_legal:
                    bk["settler_legal"] += 1
                    if settler_present:
                        bk["in_shortlist"] += 1
                        if settler_w12_inj:
                            bk["in_shortlist_w12_inj"] += 1
                        else:
                            bk["in_shortlist_natural"] += 1
                    else:
                        bk["omitted"] += 1
                        if k < 16:
                            bk["omitted_k_lt16"] += 1
                        else:
                            bk["omitted_k_eq16"] += 1
                    if settler_chosen:
                        bk["h0_chosen"] += 1
                    if settler_vp:
                        bk["vp_argmax"] += 1
                    if no_active_settler:
                        bk["legal_no_active_settler"] += 1
                        if not settler_present:
                            bk["omitted_no_active_settler"] += 1

            if settler_chosen:
                est_t = _decode_est_turns(float(c[ch, 6]))
                last_settler_until_by_p[pid] = max(last_settler_until_by_p[pid], t + min(est_t, 20))

    summary_windows: Dict[str, Dict[str, Any]] = {}
    for wname, bk in buckets.items():
        leg = bk["settler_legal"]
        om = bk["omitted"]
        summary_windows[wname] = {
            **bk,
            "mean_k": round(float(bk["k_sum"]) / max(1, bk["h0_rows"]), 2),
            "pct_k_eq16": round(_pct(bk["k_eq16"], bk["h0_rows"]), 2),
            "in_shortlist_pct": round(_pct(bk["in_shortlist"], leg), 2),
            "in_shortlist_natural_pct": round(_pct(bk["in_shortlist_natural"], leg), 2),
            "in_shortlist_w12_inj_pct": round(_pct(bk["in_shortlist_w12_inj"], leg), 2),
            "omitted_pct": round(_pct(om, leg), 2),
            "omitted_k_lt16_of_omitted_pct": round(_pct(bk["omitted_k_lt16"], om), 2),
            "omitted_k_eq16_of_omitted_pct": round(_pct(bk["omitted_k_eq16"], om), 2),
            "h0_chosen_pct": round(_pct(bk["h0_chosen"], leg), 2),
            "vp_argmax_pct": round(_pct(bk["vp_argmax"], leg), 2),
            "omitted_no_active_settler_pct": round(_pct(bk["omitted_no_active_settler"], bk["legal_no_active_settler"]), 2),
            "omitted_pop4_pct": round(_pct(bk["omitted_pop4"], bk["legal_pop4"]), 2),
            "omitted_ignore_happy_pct": round(_pct(bk["omitted_ignore_happy"], bk["legal_ignore_happy"]), 2),
        }

    phase_summary = {
        ph: {
            "n": v["n"],
            "mean_k": round(float(v["k_sum"]) / max(1, v["n"]), 2),
            "pct_k_eq16": round(_pct(v["k_eq16"], v["n"]), 2),
        }
        for ph, v in phase_k.items()
    }

    return {
        "label": label,
        "games": total_games_used,
        "h0_rows": total_h0,
        "has_ent1": has_any_ent,
        "venice_check": venice_check,
        "phase_k": phase_summary,
        "windows": summary_windows,
        "ent_settler_check": ent_settler_check if has_any_ent else None,
    }


def _print_report(results: Sequence[Dict[str, Any]]) -> None:
    print("=" * 108)
    print("W14 SETTLER LEGALITY vs CP TOP-16 SHORTLIST OMISSION AUDIT")
    print("Exact CP gate: !IsNoAnnexing(Venice) & !IsPuppet & city_pop >= 2 & !IsEmpireVeryUnhappy(happy > -10)")
    print("=" * 108)
    for res in results:
        print(f"\n[{res['label']}] games={res['games']}  H0_rows={res['h0_rows']}  has_ENT1={res['has_ent1']}")
        pk = res["phase_k"]
        print(
            "  H0 Shortlist Saturation: "
            f"T<=80 meanK={pk['early_le80']['mean_k']:.2f} (K=16: {pk['early_le80']['pct_k_eq16']:.1f}%) | "
            f"T81-160 meanK={pk['mid_81_160']['mean_k']:.2f} (K=16: {pk['mid_81_160']['pct_k_eq16']:.1f}%) | "
            f"T>160 meanK={pk['late_gt160']['mean_k']:.2f} (K=16: {pk['late_gt160']['pct_k_eq16']:.1f}%)"
        )
        vc = res["venice_check"]
        print(
            f"  Venice Safety: H0={vc['h0_rows']}  settler_in_shortlist={vc['settler_in_shortlist']}  "
            f"settler_chosen={vc['settler_chosen']}"
        )
        hdr = (
            f"  {'Window':20s} {'H0':>6s} {'Legal':>6s} {'InList%':>8s} {'Nat%':>7s} {'W12%':>6s} "
            f"{'OMIT%':>7s} {'Omit<16':>8s} {'Omit=16':>8s} {'NoActOm%':>9s} {'Pop4Om%':>8s} {'H0Ch%':>6s}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for wname, w in res["windows"].items():
            print(
                f"  {wname:20s} {w['h0_rows']:6d} {w['settler_legal']:6d} "
                f"{w['in_shortlist_pct']:7.2f}% {w['in_shortlist_natural_pct']:6.2f}% "
                f"{w['in_shortlist_w12_inj_pct']:5.2f}% {w['omitted_pct']:6.2f}% "
                f"{w['omitted_k_lt16']:8d} {w['omitted_k_eq16']:8d} "
                f"{w['omitted_no_active_settler_pct']:8.2f}% {w['omitted_pop4_pct']:7.2f}% "
                f"{w['h0_chosen_pct']:5.2f}%"
            )
        if res["ent_settler_check"] is not None:
            ec = res["ent_settler_check"]
            z_leg = ec["early_le80_c_lt6_legal_ent_zero_settlers"]
            z_om = ec["early_le80_c_lt6_omitted_ent_zero_settlers"]
            z_cp = ec["early_le80_c_lt6_cp_omitted_or_w12inj_ent_zero_settlers"]
            h_leg = ec["early_le80_c_lt6_legal_ent_has_settler"]
            h_om = ec["early_le80_c_lt6_omitted_ent_has_settler"]
            h_cp = ec["early_le80_c_lt6_cp_omitted_or_w12inj_ent_has_settler"]
            print(
                "  ENT1 Ground-Truth Settlers-in-Flight Split (T<=80, cities<6, legal): "
                f"0 in flight: {z_om}/{z_leg} final-omitted ({_pct(z_om, z_leg):.2f}%), "
                f"{z_cp}/{z_leg} CP-naturally-omitted ({_pct(z_cp, z_leg):.2f}%) | "
                f">=1 in flight: {h_om}/{h_leg} final-omitted ({_pct(h_om, h_leg):.2f}%), "
                f"{h_cp}/{h_leg} CP-naturally-omitted ({_pct(h_cp, h_leg):.2f}%)"
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit Settler legality vs CP H0 top-16 shortlist omission.")
    ap.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Named dataset `label=path` (repeatable). Defaults to w10a, w8d, w9c, test_v4_2L.",
    )
    ap.add_argument("--max-games", type=int, default=0, help="Optional cap on games per dataset (0 = all).")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    t0 = time.time()
    specs: List[Tuple[str, Path]] = []
    if args.dataset:
        for item in args.dataset:
            if "=" in item:
                lbl, pstr = item.split("=", 1)
                specs.append((lbl, Path(pstr)))
            else:
                p = Path(item)
                specs.append((p.name, p))
    else:
        defaults = [
            ("w10a_eval", REPO_ROOT / "weights/w10a_harvest/eval_out/traces"),
            ("w8d_6b_cert", REPO_ROOT / "weights/v3_e8/eval_w8d_6b_cert"),
            ("w9c_eval", REPO_ROOT / "weights/w9c_harvest/eval_out/traces"),
            ("test_v4_2L", Path("/tmp/w14_ref/test_v4_2L.cvtraj")),
        ]
        for lbl, p in defaults:
            if p.exists():
                specs.append((lbl, p))

    results: List[Dict[str, Any]] = []
    for lbl, path in specs:
        games = load_games_from_path(path, max_games=args.max_games)
        if not games:
            print(f"[WARN] No trajectory games found for {lbl} at {path}", file=sys.stderr)
            continue
        results.append(audit_dataset(lbl, games))

    _print_report(results)
    print(f"\nCompleted in {time.time() - t0:.2f}s.")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote JSON report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
