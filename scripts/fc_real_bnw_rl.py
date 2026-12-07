#!/usr/bin/env python3
"""Zero-Sim-Gap Real-BNW On-Policy Fleet PPO / CISPO Collector & Trainer (`scripts/fc_real_bnw_rl.py`).

Two clean subcommands:
  1. `collect` (runs on `civ5-controller`, pure NumPy, drives N Spot CPU VMs with unconditional auto-stop):
     - Runs fresh on-policy stochastic (`--temp 0.20`) unmodified-BNW games across any difficulty mix
       (e.g. `prince:18,king:24,emperor:12,deity:6`, plus optional `--include-selfplay 18`).
     - Computes exact per-turn Real-BNW discounted returns combining:
         * Official terminal outcome (`+1.0` Win, `+0.40` Non-Time bonus, `-1.0` Loss / Eliminated)
         * Real-empire zero-wonder potential delta (cities, pop, science, production, techs, workers)
         * Explicit anti-bankruptcy penalty (`-0.015` per bankrupt turn) & city-loss penalty (`-0.12` per city lost)
         * Space funnel bonus (`+0.25` Apollo, `+0.20` per SS part built/added)
     - Packs exact `PureCivFormer` tensors + exact C++ `old_logp` + `returns` + `turn_rewards` into `.npz`.

  2. `train` (runs on `civ5-rl-learner`, 1xA100 per arm in Discovery Mode or multi-epoch PPO/CISPO):
     - Trains `PureCivFormer Deep-128` directly on the collected on-policy Real-BNW `.npz` batch
       with strict FP32 PPO/CISPO ratio clipping against exact C++ `old_logp`, HL-Gauss value head,
       optional `--space-bank` supervised CE (Apollo / SS parts), and optional `--preserve-bank`
       Real-BNW Policy Preservation KL (`--preserve-coef`).
     - Exports `.cvfc v1` with ZERO architecture or FoW change (`cp_leak = 0`).
"""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import contextlib
import csv
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_build_preserve_bank as bm  # noqa: E402
import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402


DIFF_HANDICAP = {
    "prince": "HANDICAP_PRINCE",
    "king": "HANDICAP_KING",
    "emperor": "HANDICAP_EMPEROR",
    "immortal": "HANDICAP_IMMORTAL",
    "deity": "HANDICAP_DEITY",
    "selfplay": "HANDICAP_PRINCE",
}


DIFF_TO_ID = {
    "prince": 0,
    "king": 1,
    "emperor": 2,
    "immortal": 3,
    "deity": 4,
    "selfplay": 5,
}


def compute_turn_returns_from_game(
    summary_csv: Path,
    events_csv: Path,
    fct1_path: Path,
    *,
    gamma_turn: float = 0.992,
    reward_mode: str = "default",
) -> Tuple[Dict[int, float], Dict[str, Any]]:
    """Compute per-turn discounted return `G(turn)` for Seat 0 from real unmodified BNW outputs."""
    e_info = fc_eval.parse_events_csv(events_csv, seat=0)
    s_info = fc_eval.parse_summary_csv(summary_csv, seat=0)
    f_info = fc_eval.parse_fct1_space_funnel(fct1_path, seat=0) if fct1_path.is_file() else {}

    seat_rows: Dict[int, Dict[str, str]] = {}
    if summary_csv.is_file():
        with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                pid = int(fc_eval._fv(row, "player", "seat", default=-1))
                t = int(fc_eval._fv(row, "turn", default=-1))
                if pid == 0 and t >= 0:
                    seat_rows[t] = row

    turns = sorted(seat_rows.keys())
    if not turns:
        return {}, {"won": False, "end_turn": 0, "bankrupt_turns": 0}

    end_turn = turns[-1]
    winner = int(e_info.get("winner", -1))
    vtype = str(e_info.get("victory_type", "NONE"))
    won = bool(e_info.get("official_ended", False) and winner == 0)
    non_time_win = bool(won and vtype not in ("TIME", "NONE", ""))
    term_snap = s_info["snapshots"]["terminal"]
    alive_end = bool(term_snap.get("alive", False))
    vts_rank = int(s_info.get("zero_wonder_vts_rank", 6))

    # Per-turn potential & shaping rewards (strictly zero-wonder real empire!)
    turn_r: Dict[int, float] = {}
    prev_pot = 0.0
    prev_cities = 1
    cum_shape = 0.0
    SHAPE_CAP = 0.45  # Shaping can NEVER outweigh a real official victory (+1.0)!

    for idx_t, t in enumerate(turns):
        r = seat_rows[t]
        cities = fc_eval._fv(r, "cities")
        pop = fc_eval._fv(r, "population", "pop")
        sci = fc_eval._fv(r, "science")
        prod = fc_eval._fv(r, "production", "prod")
        techs = fc_eval._fv(r, "techs")
        workers = fc_eval._fv(r, "workers")
        mil = fc_eval._fv(r, "military_might", "might")
        treasury = fc_eval._fv(r, "gold", "treasury")
        gpt = fc_eval._fv(r, "gold_per_turn", "gpt", "net_gpt")
        hap = fc_eval._fv(r, "happiness")

        if reward_mode == "non_time_v2":
            # Strictly zero-wonder high-velocity Science/Pop/Tech/Mil potential for beating King/Emperor/Deity
            pot = (
                0.055 * min(cities, 6.0)
                + 0.0045 * min(pop, 180.0)
                + 0.0040 * min(sci / (1.0 + 0.05 * max(0.0, cities - 1.0)), 800.0)
                + 0.0022 * min(prod, 350.0)
                + 0.015 * min(techs, 80.0)
                + 0.020 * min(workers, 8.0)
                + 0.0018 * min(mil, 600.0)
            )
        else:
            pot = (
                0.055 * min(cities, 6.0)
                + 0.0035 * min(pop, 140.0)
                + 0.0028 * min(sci / (1.0 + 0.05 * max(0.0, cities - 1.0)), 600.0)
                + 0.0018 * min(prod, 300.0)
                + 0.010 * min(techs, 80.0)
                + 0.015 * min(workers, 8.0)
                + 0.0012 * min(mil, 600.0)
            )
        step_r = (pot - prev_pot) if idx_t > 0 else 0.0
        prev_pot = pot

        # Explicit anti-bankruptcy & unhappiness discipline (kills 50T bankruptcy & 15-city spam!)
        if treasury <= 0.0 and gpt < 0.0:
            step_r -= 0.032
        elif gpt >= 0.0 and treasury >= 30.0:
            step_r += 0.002
        if hap < 0.0:
            step_r -= 0.008
        # City capture / city loss signal
        if idx_t > 0 and cities < prev_cities:
            step_r -= 0.18 * (prev_cities - cities)
        elif idx_t > 0 and cities > prev_cities:
            step_r += 0.06 * (cities - prev_cities)
        prev_cities = cities

        # Clamp cumulative shaping cleanly (never outweighs official win/loss!)
        if cum_shape + step_r > 0.65:
            step_r = max(0.0, 0.65 - cum_shape)
        elif cum_shape + step_r < -0.75:
            step_r = min(0.0, -0.75 - cum_shape)
        cum_shape += step_r
        turn_r[t] = step_r

    # Add Space funnel milestone credit if Apollo/SS parts were built
    ap_t = f_info.get("apollo_done_turn")
    if ap_t is not None and turns:
        nearest = min(turns, key=lambda x: abs(x - int(ap_t)))
        ap_bonus = (0.25 + 0.20 * max(0.0, (300.0 - float(ap_t)) / 100.0)) if reward_mode == "non_time_v2" else 0.15
        turn_r[nearest] = turn_r.get(nearest, 0.0) + ap_bonus
    ss_p = int(f_info.get("ss_parts_picked", 0))
    if ss_p > 0:
        ss_bonus = min(0.45, 0.08 * ss_p) if reward_mode == "non_time_v2" else min(0.30, 0.05 * ss_p)
        turn_r[end_turn] = turn_r.get(end_turn, 0.0) + ss_bonus

    # Terminal outcome reward (dominates shaping!)
    if reward_mode == "non_time_v2":
        t200_sci_v = float(s_info["snapshots"]["t200"].get("sci", 0.0))
        bankr_t = float(s_info.get("bankrupt_turns", 0))
        sci_vel = 0.25 * min(1.0, t200_sci_v / 450.0)
        solv_term = (0.10 if bankr_t <= 10.0 else -0.25 * min(1.0, bankr_t / 80.0))
        if won and non_time_win:
            # Massive reward for genuine Non-Time Victory + speed bonus + solvency bonus!
            term_r = 1.65 + 0.45 * max(0.0, (330.0 - float(end_turn)) / 150.0) + max(0.0, solv_term)
        elif won:
            # Time Victory: ONLY positive if real zero-wonder VTS #1; penalize Wonder-padded Time wins!
            term_r = ((0.45 + sci_vel) if vts_rank == 1 else (-0.10 + 0.5 * sci_vel)) + solv_term
        elif not alive_end:
            surv_bonus = 0.35 * min(1.0, float(end_turn) / 250.0)
            term_r = -1.10 + surv_bonus + 0.5 * min(0.0, solv_term)
        else:
            rank_bonus = {1: 0.20, 2: -0.10, 3: -0.30, 4: -0.50, 5: -0.65, 6: -0.80}.get(vts_rank, -0.65)
            term_r = rank_bonus + sci_vel + solv_term
    else:
        if won:
            term_r = 1.35 if non_time_win else 1.00
        elif not alive_end:
            # Penalize early death strongly while rewarding longer survival on King/Emperor/Deity
            surv_bonus = 0.25 * min(1.0, float(end_turn) / 250.0)
            term_r = -1.00 + surv_bonus
        else:
            # Survived to game end without winning: rank-graded outcome in [-0.75, +0.15]
            rank_bonus = {1: 0.15, 2: -0.15, 3: -0.35, 4: -0.50, 5: -0.65, 6: -0.75}.get(vts_rank, -0.65)
            term_r = rank_bonus
    turn_r[end_turn] = turn_r.get(end_turn, 0.0) + term_r

    # Discounted return-to-go per turn
    G_by_turn: Dict[int, float] = {}
    running_g = 0.0
    for t in reversed(turns):
        running_g = turn_r[t] + gamma_turn * running_g
        G_by_turn[t] = float(max(-1.25, min(1.25, running_g)))

    meta = {
        "won": won,
        "non_time_win": non_time_win,
        "vtype": vtype,
        "alive_end": alive_end,
        "end_turn": end_turn,
        "vts_rank": vts_rank,
        "bankrupt_turns": int(s_info.get("bankrupt_turns", 0)),
        "t200_sci": float(s_info["snapshots"]["t200"].get("sci", 0)),
        "term_r": round(term_r, 3),
        "g_turn0": round(G_by_turn.get(turns[0], 0.0), 4),
    }
    return G_by_turn, meta


def parse_fct1_with_returns(
    fct1_path: Path,
    G_by_turn: Dict[int, float],
    *,
    seed: int,
    unit_order_keep_prob: float = 0.25,
    micro_keep_prob: float = 0.10,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """Parse Seat-0 decisions from `.fct1(.gz)` with exact `old_logp` and per-turn return `G_t`."""
    if not G_by_turn:
        return []
    raw = gzip.open(fct1_path, "rb").read() if str(fct1_path).endswith(".gz") else fct1_path.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(mv)
    if n_bytes < bm._HDR.size:
        return []
    magic, ver, dw, dc, fdtype, _ = bm._HDR.unpack_from(mv, 0)
    if magic != bm.FCT1_MAGIC or ver != bm.FCT1_VERSION or dw != bm.D_WORLD_IN or dc != bm.D_CAND_IN:
        return []
    is_fp16 = fdtype == bm.FCT1_DTYPE_FP16
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    mem_plan_bytes = (bm.D_MEM + bm.N_PLANS) * f_sz
    act_feat_bytes = bm.D_ACT_IN * f_sz

    sorted_turns = sorted(G_by_turn.keys())
    pos = bm._HDR.size
    worlds: Dict[int, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []

    while pos + 4 <= n_bytes:
        (ftype,) = bm._FTYPE.unpack_from(mv, pos)
        pos += 4
        if ftype == bm.FCT1_FRAME_WORLD:
            if pos + bm._WMETA.size + bm._WORLD_FIXED_TAIL > n_bytes:
                break
            w_epoch, turn, seat, map_w, map_h, wrap_x, _na, has_mp, _ = bm._WMETA.unpack_from(mv, pos)
            pos += bm._WMETA.size
            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos + bm.L_WORLD)
            n_active = int(np.count_nonzero(mask_u8))
            feat_bytes = n_active * bm.D_WORLD_IN * f_sz
            extra = mem_plan_bytes if has_mp != 0 else 0
            if pos + bm._WORLD_FIXED_TAIL + feat_bytes + extra > n_bytes:
                break
            if int(seat) != 0:
                pos += bm._WORLD_FIXED_TAIL + feat_bytes + extra
                continue

            type_id = np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos).copy()
            pos += bm.L_WORLD
            mask = (np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos) != 0).copy()
            pos += bm.L_WORLD
            hex_qr = np.frombuffer(mv, dtype="<i2", count=bm.L_WORLD * 2, offset=pos).reshape(bm.L_WORLD, 2).copy()
            pos += bm._HEX_QR_BYTES
            rel_packed = np.frombuffer(mv, dtype=np.uint8, count=bm._REL_PACKED_BYTES, offset=pos).copy()
            pos += bm._REL_PACKED_BYTES
            feat = np.zeros((bm.L_WORLD, bm.D_WORLD_IN), dtype=np.float16)
            if n_active > 0:
                av = np.frombuffer(mv, dtype=f_dt, count=n_active * bm.D_WORLD_IN, offset=pos)
                feat[mask] = av.astype(np.float16, copy=False).reshape(n_active, bm.D_WORLD_IN)
                pos += feat_bytes
            mem_prev = np.zeros((bm.D_MEM,), dtype=np.float16)
            if has_mp != 0:
                # C++ CivFullControlNet.h writes exact `cache.mem_prev_used` into world frame!
                mem_prev = np.frombuffer(mv, dtype=f_dt, count=bm.D_MEM, offset=pos).astype(np.float16).copy()
                pos += extra
            eff_map_w = int(map_w) if (wrap_x != 0 and map_w > 0) else 0
            worlds[int(w_epoch)] = {
                "world_feat": feat,
                "world_type": type_id,
                "world_mask": mask,
                "world_hex_qr": hex_qr,
                "world_rel_packed": rel_packed,
                "mem_prev": mem_prev,
                "map_w": eff_map_w,
            }
        elif ftype == bm.FCT1_FRAME_DECISION:
            if pos + bm._DMETA.size + act_feat_bytes > n_bytes:
                break
            (
                turn, seat, sub_id, _is_t, _orig, num_cands, w_epoch,
                act_q, act_r, chosen_idx, _res, log_prob, _ve,
            ) = bm._DMETA.unpack_from(mv, pos)
            pos += bm._DMETA.size
            k = int(num_cands)
            cands_bytes = k * (1 + 1 + 4 + bm.D_CAND_IN * f_sz)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                break
            if int(seat) != 0 or k < 2 or k > bm.MAX_CANDS or chosen_idx < 0 or chosen_idx >= k:
                pos += act_feat_bytes + cands_bytes
                continue
            # Subsample high-volume micro/no-op subsystems unconditionally (state-only, NEVER action-dependent!)
            # so RESEARCH(0), CITY_PRODUCTION(1), PURCHASE(3), CITY_COMBAT(4), CONQUEST(5), POLICY(6),
            # RELIGION(7), TRADE_ROUTE(8), MIL_OP(10), ESPIONAGE(13), GREAT_PEOPLE(14) get 100% coverage!
            sid_i = int(sub_id)
            if sid_i == 11 and unit_order_keep_prob < 1.0 and rng.random() > unit_order_keep_prob:
                pos += act_feat_bytes + cands_bytes
                continue
            if sid_i in (2, 9, 12) and micro_keep_prob < 1.0 and rng.random() > micro_keep_prob:
                pos += act_feat_bytes + cands_bytes
                continue
            w = worlds.get(int(w_epoch))
            if w is None or not math.isfinite(float(log_prob)):
                pos += act_feat_bytes + cands_bytes
                continue

            act_feat = np.frombuffer(mv, dtype=f_dt, count=bm.D_ACT_IN, offset=pos).astype(np.float16).copy()
            pos += act_feat_bytes
            cv = np.frombuffer(mv, dtype=np.uint8, count=k, offset=pos).copy()
            pos += k
            cp = np.frombuffer(mv, dtype=np.int8, count=k, offset=pos).copy()
            pos += k
            cr = np.frombuffer(mv, dtype="<i2", count=k * 2, offset=pos).reshape(k, 2).copy()
            pos += k * 4
            cf = np.frombuffer(mv, dtype=f_dt, count=k * bm.D_CAND_IN, offset=pos).astype(np.float16).reshape(k, bm.D_CAND_IN).copy()
            pos += k * bm.D_CAND_IN * f_sz

            g_t = G_by_turn.get(int(turn))
            if g_t is None:
                # Nearest recorded turn
                idx_s = min(len(sorted_turns) - 1, int(np.searchsorted(sorted_turns, int(turn))))
                g_t = G_by_turn[sorted_turns[idx_s]]

            records.append(
                {
                    "w": w,
                    "sub_id": int(sub_id),
                    "turn": int(turn),
                    "seed": int(seed),
                    "act_feat": act_feat,
                    "act_qr": np.array([act_q, act_r], dtype=np.int16),
                    "k": k,
                    "cand_verb": cv,
                    "cand_ptr": cp,
                    "cand_rel_qr": cr,
                    "cand_feat": cf,
                    "chosen_idx": int(chosen_idx),
                    "old_logp": float(log_prob),
                    "ret": float(g_t),
                }
            )
        elif ftype == bm.FCT1_FRAME_OUTCOME:
            pos += bm._OUTCOME.size
        else:
            break
    return records


def pack_rl_batch_npz(samples: List[Dict[str, Any]], out_path: Path, max_cands: int = 64) -> Dict[str, Any]:
    N = len(samples)
    K = max(2, min(max_cands, max((s["k"] for s in samples), default=2)))
    wf = np.zeros((N, bm.L_WORLD, bm.D_WORLD_IN), dtype=np.float16)
    wt = np.zeros((N, bm.L_WORLD), dtype=np.uint8)
    wm = np.zeros((N, bm.L_WORLD), dtype=np.bool_)
    wqr = np.zeros((N, bm.L_WORLD, 2), dtype=np.int16)
    wrel_p = np.zeros((N, bm._REL_PACKED_BYTES), dtype=np.uint8)
    mp = np.zeros((N, bm.D_MEM), dtype=np.float16)
    af = np.zeros((N, bm.D_ACT_IN), dtype=np.float16)
    aqr = np.zeros((N, 2), dtype=np.int16)
    sid = np.zeros((N,), dtype=np.uint8)
    cf = np.zeros((N, K, bm.D_CAND_IN), dtype=np.float16)
    cv = np.zeros((N, K), dtype=np.uint8)
    cp = np.full((N, K), -1, dtype=np.int8)
    cr = np.zeros((N, K, 2), dtype=np.int16)
    cm = np.zeros((N, K), dtype=np.bool_)
    chosen = np.zeros((N,), dtype=np.int16)
    old_lp = np.zeros((N,), dtype=np.float32)
    ret = np.zeros((N,), dtype=np.float32)
    map_w = np.zeros((N,), dtype=np.int16)
    seeds = np.zeros((N,), dtype=np.int32)
    turns = np.zeros((N,), dtype=np.int16)
    diff_ids = np.zeros((N,), dtype=np.uint8)
    has_cap_risk = any(("cap_risk_20t_label" in s and "cap_risk_20t_valid" in s) for s in samples)
    cap_lbl = np.full((N,), -1.0, dtype=np.float32) if has_cap_risk else None
    cap_val = np.zeros((N,), dtype=np.bool_) if has_cap_risk else None

    sub_counts: Dict[int, int] = {i: 0 for i in range(bm.N_SUBSYSTEMS)}
    for i, s in enumerate(samples):
        w = s["w"]
        wf[i] = w["world_feat"]
        wt[i] = w["world_type"]
        wm[i] = w["world_mask"]
        wqr[i] = w["world_hex_qr"]
        wrel_p[i] = w["world_rel_packed"]
        mp[i] = w["mem_prev"]
        af[i] = s["act_feat"]
        aqr[i] = s["act_qr"]
        sid[i] = s["sub_id"]
        sub_counts[int(s["sub_id"])] += 1
        k = s["k"]
        cf[i, :k] = s["cand_feat"]
        cv[i, :k] = s["cand_verb"]
        cp[i, :k] = s["cand_ptr"]
        cr[i, :k] = s["cand_rel_qr"]
        cm[i, :k] = True
        chosen[i] = s["chosen_idx"]
        old_lp[i] = s["old_logp"]
        ret[i] = s["ret"]
        map_w[i] = w["map_w"]
        seeds[i] = s["seed"]
        turns[i] = s["turn"]
        diff_ids[i] = int(s.get("diff_id", 0))
        if cap_lbl is not None and cap_val is not None:
            if "cap_risk_20t_label" in s and "cap_risk_20t_valid" in s:
                cap_lbl[i] = float(s["cap_risk_20t_label"])
                cap_val[i] = bool(s["cap_risk_20t_valid"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: Dict[str, Any] = dict(
        world_feat=wf, world_type=wt, world_mask=wm, world_hex_qr=wqr,
        world_rel_packed=wrel_p, mem_prev=mp, act_feat=af, act_qr=aqr,
        sub_id=sid, cand_feat=cf, cand_verb=cv, cand_ptr=cp, cand_rel_qr=cr,
        cand_mask=cm, chosen_idx=chosen, old_logp=old_lp, returns=ret,
        map_w=map_w, seed=seeds, turn=turns, diff_id=diff_ids,
    )
    if cap_lbl is not None and cap_val is not None:
        save_kwargs["cap_risk_20t_label"] = cap_lbl
        save_kwargs["cap_risk_20t_valid"] = cap_val
    np.savez(out_path, **save_kwargs)
    return {
        "path": str(out_path),
        "n_samples": N,
        "max_k": K,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "mean_ret": round(float(ret.mean()) if N > 0 else 0.0, 4),
        "std_ret": round(float(ret.std()) if N > 0 else 0.0, 4),
        "sub_counts": sub_counts,
    }


def _collect_shard_on_vm(
    vm: Dict[str, Any],
    *,
    shard_idx: int,
    jobs: List[Tuple[int, str, str, str, int]],
    turns: int,
    temp: float,
    temp_schedule: Optional[List[float]],
    macro_eps: float,
    ckpt_name: str,
    opp_name: Optional[str],
    binary: str,
    db_path: str,
    lua_root: str,
    local_raw_dir: Path,
) -> None:
    ip = vm["ip"]
    rr = vm["remote_root"]
    runner_py = f"""
import concurrent.futures, gzip, os, shutil, subprocess
from pathlib import Path

jobs = {jobs!r}
out_dir = Path("{rr}/rl_raw")
out_dir.mkdir(parents=True, exist_ok=True)
work_root = Path("/dev/shm/fc_rl_collect_{shard_idx}")
work_root.mkdir(parents=True, exist_ok=True)

lua_root = Path("{lua_root}")
lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    sd = lua_root / sub
    if sd.is_dir():
        lua_flags.extend(["--scripts", str(sd)])

def run_one(job):
    seed, diff, oh, map_name, rep = job
    tag = f"{{diff}}_s{{seed}}_r{{rep}}" if rep >= 0 else f"{{diff}}_s{{seed}}"
    gdir = work_root / tag
    if gdir.exists():
        shutil.rmtree(gdir)
    gdir.mkdir(parents=True, exist_ok=True)
    db = gdir / "equal.db"
    shutil.copyfile("{db_path}", db)
    fct1 = gdir / "g.fct1"
    sum_csv = gdir / "summary.csv"
    ev_csv = gdir / "events.csv"
    wars_csv = gdir / "wars.csv"

    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"

    env["CIV5_FC_WEIGHTS"] = "{rr}/weights/{ckpt_name}"
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    _t_sched = {temp_schedule!r}
    _eff_t = _t_sched[rep % len(_t_sched)] if (_t_sched and rep >= 0) else {temp:.3f}
    env["CIV5_FC_TEMP"] = f"{{_eff_t:.3f}}"
    if {macro_eps:.4f} > 0.0:
        env["CIV5_FC_MACRO_EPS"] = "{macro_eps:.4f}"
    env["CIV5_FC_SEED"] = str(((seed * 2654435761) ^ ((rep + 7) * 0x9E3779B97F4A7C15) ^ (len(diff) * 131)) & 0xFFFFFFFFFFFFFFFF)
    env["CIV5_FC_FCT1_PATH"] = str(fct1)
    env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"

    if diff == "selfplay":
        env["CIV5_FULL_CONTROL_MASK"] = "63"
        if {opp_name!r}:
            env["CIV5_FC_OPP_WEIGHTS"] = "{rr}/weights/{opp_name or ckpt_name}"
        env["CIV5_NN_MASK"] = "0"
    elif oh != "HANDICAP_PRINCE":
        env["CIV5_FULL_CONTROL_MASK"] = "1"
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_FULL_CONTROL_MASK"] = "1"
        env["CIV5_NN_MASK"] = "0"

    cmd = [
        "{binary}", "--db", str(db), "--text-db", "", "--logs", "",
        *lua_flags, "--map", map_name, "--size", "WORLDSIZE_SMALL",
        "--speed", "GAMESPEED_QUICK", "--handicap", "HANDICAP_PRINCE",
        "--players", "6", "--turns", "{turns}", "--seed", str(seed),
        "--summary", str(sum_csv), "--events", str(ev_csv), "--wars", str(wars_csv),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    if r.returncode != 0 or not fct1.exists() or fct1.stat().st_size < 100 or not sum_csv.exists():
        shutil.rmtree(gdir, ignore_errors=True)
        return f"FAIL:{{tag}}:rc={{r.returncode}}"
    with open(fct1, "rb") as fin, gzip.open(out_dir / f"{{tag}}.fct1.gz", "wb", compresslevel=1) as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)
    shutil.copyfile(sum_csv, out_dir / f"{{tag}}.summary.csv")
    if ev_csv.exists():
        shutil.copyfile(ev_csv, out_dir / f"{{tag}}.events.csv")
    shutil.rmtree(gdir, ignore_errors=True)
    return f"OK:{{tag}}"

with concurrent.futures.ThreadPoolExecutor(max_workers=min(48, max(1, len(jobs)))) as ex:
    res = list(ex.map(run_one, jobs))
ok = sum(1 for x in res if x.startswith("OK:"))
print(f"DONE ok={{ok}}/{{len(jobs)}}")
"""
    t0 = time.monotonic()
    r = subprocess.run([*fleet._ssh_base(ip), f"python3 - <<'PY'\n{runner_py}\nPY"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Collect shard {shard_idx} ({vm['name']}) failed:\n{r.stderr[-600:]}\n{r.stdout[-600:]}")
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "scp", "-q", "-i", fleet.SSH_KEY,
            "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no",
            f"guido@{ip}:{rr}/rl_raw/*",
            str(local_raw_dir) + "/",
        ],
        check=True,
    )
    print(f"[bnw-rl] shard {shard_idx} ({vm['name']}, {len(jobs)} games) done in {time.monotonic() - t0:.1f}s ({r.stdout.strip()})", flush=True)


def cmd_collect(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)
    opp = Path(args.opp_checkpoint) if args.opp_checkpoint else None

    maps = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]
    all_jobs: List[Tuple[int, str, str, str, int]] = []
    cur_seed = int(args.seed_start)
    group_k = max(1, int(args.group_k))
    for spec in args.mix.split(","):
        spec = spec.strip()
        if not spec:
            continue
        diff, cnt_s = spec.split(":")
        diff = diff.strip().lower()
        cnt = int(cnt_s)
        oh = DIFF_HANDICAP[diff]
        for i in range(cnt):
            for rep in range(group_k):
                all_jobs.append((cur_seed, diff, oh, maps[i % len(maps)], rep if group_k > 1 else -1))
            cur_seed += 1

    if not args.skip_record:
        run_id = (getattr(args, "run_id", "") or "").strip() or os.environ.get("CIV5_LAB_RUN_ID", "").strip() or f"bnwrl_{int(time.time())}_{os.getpid()}"
        off = max(0, min(int(args.fleet_offset), len(fleet.DEFAULT_FLEET) - 1))
        target_vms = list(fleet.DEFAULT_FLEET[off : off + max(1, min(args.vms, len(fleet.DEFAULT_FLEET) - off))])
        started_vms: List[Tuple[str, str]] = list(target_vms)
        try:
            ready_vms: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_vms)) as ex:
                futs = {
                    ex.submit(
                        fleet._start_and_prepare_vm,
                        name, zone,
                        binary=fleet.DEFAULT_BIN,
                        checkpoint=ckpt,
                        champion=opp,
                        run_id=run_id,
                    ): (name, zone)
                    for name, zone in target_vms
                }
                for fut in concurrent.futures.as_completed(futs):
                    name, zone = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:
                        print(f"[bnw-rl] WARN: {name} ({zone}) prep failed ({exc}); continuing with remaining VMs.", flush=True)
                        res = None
                    if res is not None and res.get("usable"):
                        ready_vms.append(res)
            if not ready_vms:
                raise RuntimeError("No Spot CPU VMs came online!")

            n_v = len(ready_vms)
            sharded: List[List[Tuple[int, str, str, str, int]]] = [[] for _ in range(n_v)]
            for idx, j in enumerate(all_jobs):
                sharded[idx % n_v].append(j)
            temp_sched = [float(x) for x in args.temp_schedule.split(",") if x.strip()] if args.temp_schedule else None
            print(f"[bnw-rl] Collecting {len(all_jobs)} real-BNW games across {n_v} VMs (temp={args.temp}, sched={temp_sched}, reward={args.reward_mode})...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_v) as ex:
                futs = [
                    ex.submit(
                        _collect_shard_on_vm,
                        ready_vms[i],
                        shard_idx=i,
                        jobs=sharded[i],
                        turns=args.turns,
                        temp=args.temp,
                        temp_schedule=temp_sched,
                        macro_eps=args.macro_eps,
                        ckpt_name=ckpt.name,
                        opp_name=(opp.name if opp else None),
                        binary=fleet.DEFAULT_BIN,
                        db_path=fleet.DEFAULT_DB,
                        lua_root=fleet.DEFAULT_LUA,
                        local_raw_dir=raw_dir,
                    )
                    for i in range(n_v) if sharded[i]
                ]
                ok_shards = 0
                fail_msgs: List[str] = []
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        fut.result()
                        ok_shards += 1
                    except Exception as exc:
                        print(f"[bnw-rl] WARN: Spot shard preempted/failed ({exc}); continuing with remaining shards.", flush=True)
                        fail_msgs.append(str(exc))
                if ok_shards == 0 or ok_shards < max(1, int(0.60 * len(futs))):
                    raise RuntimeError(f"Too many collect shards failed ({len(fail_msgs)}/{len(futs)}): {fail_msgs[:2]}")
        finally:
            if started_vms:
                print(f"[bnw-rl] Unconditionally stopping {len(started_vms)} Spot CPU VMs...", flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(started_vms)) as ex:
                    list(ex.map(lambda nz: fleet._stop_vm(nz[0], nz[1]), started_vms))
                print("[bnw-rl] All Spot CPU VMs STOPPED ($0.00/hr).", flush=True)

    # Parse all collected games into a single on-policy PPO `.npz` batch
    rng = np.random.default_rng(args.seed_start)
    all_recs: List[Dict[str, Any]] = []
    game_metas: List[Dict[str, Any]] = []
    seed_re = re.compile(r"([a-z]+)_s(\d+)(?:_r(\d+))?\.fct1\.gz$")
    for f in sorted(raw_dir.glob("*.fct1.gz")):
        m = seed_re.search(f.name)
        if not m:
            continue
        diff, s_num = m.group(1), int(m.group(2))
        rep_num = int(m.group(3)) if m.group(3) is not None else 0
        stem = f.name[:-len(".fct1.gz")]
        sum_csv = raw_dir / f"{stem}.summary.csv"
        ev_csv = raw_dir / f"{stem}.events.csv"
        G_by_turn, meta = compute_turn_returns_from_game(
            sum_csv, ev_csv, f, gamma_turn=args.gamma_turn, reward_mode=args.reward_mode,
        )
        meta["diff"] = diff
        meta["seed"] = s_num
        meta["rep"] = rep_num
        game_metas.append(meta)
        recs = parse_fct1_with_returns(
            f, G_by_turn, seed=s_num,
            unit_order_keep_prob=args.unit_keep_prob,
            micro_keep_prob=args.micro_keep_prob,
            rng=rng,
        )
        cap_ev = extract_capital_events_from_game(sum_csv, ev_csv, seat=0)
        rec_turns = [int(r["turn"]) for r in recs]
        cap_lbls, cap_vals = compute_capital_captured_within_20t_labels(
            rec_turns,
            max_observed_turn=int(cap_ev["max_observed_turn"]),
            capital_capture_turns=cap_ev["capital_capture_turns"],
            capital_recapture_turns=cap_ev["capital_recapture_turns"],
            capital_held_by_turn=cap_ev["capital_held_by_turn"],
            horizon=20,
        )
        did = DIFF_TO_ID.get(diff, 0)
        for idx_r, rec in enumerate(recs):
            rec["diff_id"] = did
            rec["cap_risk_20t_label"] = float(cap_lbls[idx_r])
            rec["cap_risk_20t_valid"] = bool(cap_vals[idx_r])
        all_recs.extend(recs)

    if args.max_samples > 0 and len(all_recs) > args.max_samples:
        idx = rng.choice(len(all_recs), size=args.max_samples, replace=False)
        all_recs = [all_recs[int(i)] for i in idx]

    batch_npz = out_dir / "real_bnw_rl_batch.npz"
    b_meta = pack_rl_batch_npz(all_recs, batch_npz)
    wins = sum(1 for g in game_metas if g["won"])
    nt_wins = sum(1 for g in game_metas if g["non_time_win"])
    time_wins = sum(1 for g in game_metas if g["won"] and not g["non_time_win"])
    unfinished = sum(1 for g in game_metas if g.get("vtype", "NONE") in ("NONE", ""))
    by_diff: Dict[str, Dict[str, Any]] = {}
    for dname in sorted({g["diff"] for g in game_metas}):
        dg = [g for g in game_metas if g["diff"] == dname]
        # Compute K-rollout CRN same-seed outcome_variance_rate (Guido steering #3)
        by_seed: Dict[int, List[Dict[str, Any]]] = {}
        for g in dg:
            by_seed.setdefault(int(g["seed"]), []).append(g)
        multi = [gs for gs in by_seed.values() if len(gs) >= 2]
        win_var_g = sum(1 for gs in multi if len({bool(x["won"]) for x in gs}) > 1)
        out_var_g = sum(1 for gs in multi if len({(bool(x["won"]), str(x.get("vtype", "NONE"))) for x in gs}) > 1)
        vtype_cnt: Dict[str, int] = {}
        for g in dg:
            vt = str(g.get("vtype", "NONE"))
            if g["won"]:
                vtype_cnt[f"WIN_{vt}"] = vtype_cnt.get(f"WIN_{vt}", 0) + 1
        by_diff[dname] = {
            "n": len(dg),
            "wins": sum(1 for g in dg if g["won"]),
            "nt_wins": sum(1 for g in dg if g["non_time_win"]),
            "time_wins": sum(1 for g in dg if g["won"] and not g["non_time_win"]),
            "unfinished": sum(1 for g in dg if g.get("vtype", "NONE") in ("NONE", "")),
            "win_vtypes": vtype_cnt,
            "n_groups": len(multi),
            "win_variance_rate": round(100.0 * win_var_g / max(1, len(multi)), 1) if multi else 0.0,
            "outcome_variance_rate": round(100.0 * out_var_g / max(1, len(multi)), 1) if multi else 0.0,
            "mean_t200_sci": round(float(np.mean([g["t200_sci"] for g in dg])), 1),
            "mean_bankr_t": round(float(np.mean([g["bankrupt_turns"] for g in dg])), 1),
        }
    collect_run_id, collect_trace_id = _resolve_run_trace_context(getattr(args, "run_id", ""))
    flip_frac = compute_outcome_flip_fraction(
        [(g["diff"], int(g["seed"])) for g in game_metas],
        [(bool(g["won"]), str(g.get("vtype", "NONE"))) for g in game_metas],
    )
    summary = {
        "run_id": collect_run_id,
        "trace_id": collect_trace_id,
        "checkpoint": str(ckpt),
        "mix": args.mix,
        "temp": args.temp,
        "n_games": len(game_metas),
        "wins": wins,
        "non_time_wins": nt_wins,
        "time_wins": time_wins,
        "unfinished_cutoffs": unfinished,
        "fraction_groups_with_outcome_flip": round(flip_frac, 4),
        "mean_t200_sci": round(float(np.mean([g["t200_sci"] for g in game_metas])), 1) if game_metas else 0.0,
        "mean_bankr_t": round(float(np.mean([g["bankrupt_turns"] for g in game_metas])), 1) if game_metas else 0.0,
        "by_diff": by_diff,
        "batch": b_meta,
    }
    (out_dir / "collect_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


class AdaptiveKLController:
    """Adaptive KL penalty controller for `preserve_kl` / `ema_kl` regularization.

    Adjusts coefficient `beta` after each epoch/update:
      - If `measured_kl > factor * target_kl`: `beta = min(kl_max, beta * factor)`
      - If `measured_kl < target_kl / factor`: `beta = max(kl_min, beta / factor)`
      - Otherwise: `beta` stays unchanged.
    """

    def __init__(
        self,
        init_beta: float,
        target_kl: float = 0.02,
        kl_min: float = 0.02,
        kl_max: float = 1.0,
        factor: float = 1.5,
    ) -> None:
        if float(target_kl) <= 0.0:
            raise ValueError(f"target_kl must be > 0, got {target_kl}")
        if float(kl_min) < 0.0 or float(kl_max) < float(kl_min):
            raise ValueError(f"Invalid [kl_min, kl_max] bounds: [{kl_min}, {kl_max}]")
        if float(factor) <= 1.0:
            raise ValueError(f"factor must be > 1.0, got {factor}")
        self.target_kl = float(target_kl)
        self.kl_min = float(kl_min)
        self.kl_max = float(kl_max)
        self.factor = float(factor)
        self.beta = float(max(self.kl_min, min(self.kl_max, float(init_beta))))
        self.history: List[Dict[str, float]] = []

    def update(self, measured_kl: float) -> float:
        """Update `beta` from measured epoch KL and return the updated `beta`."""
        kl = float(measured_kl)
        if not math.isfinite(kl):
            return self.beta
        prev = self.beta
        if kl > self.factor * self.target_kl:
            self.beta = min(self.kl_max, self.beta * self.factor)
        elif kl < self.target_kl / self.factor:
            self.beta = max(self.kl_min, self.beta / self.factor)
        self.history.append({"measured_kl": kl, "prev_beta": prev, "new_beta": self.beta})
        return self.beta


def _cf_pairwise_chunk_loss(
    lp_safe: Any,
    sc_safe: Any,
    vm: Any,
    gid: Any,
    *,
    tau: float,
    margin_f: float,
    scale_f: float,
) -> Tuple[Any, int]:
    """Compute per-group weighted pairwise Bradley-Terry loss sums on one 1D chunk."""
    import torch
    import torch.nn.functional as F

    same_g = gid.unsqueeze(1) == gid.unsqueeze(0)
    ds = sc_safe.unsqueeze(1) - sc_safe.unsqueeze(0)
    pair_mask = same_g & vm.unsqueeze(1) & vm.unsqueeze(0) & (ds > margin_f)
    if not bool(pair_mask.any().item()):
        return lp_safe.sum() * 0.0, 0

    w = torch.where(pair_mask, torch.sigmoid(ds / tau), torch.zeros_like(ds))
    dlp = (lp_safe.unsqueeze(1) - lp_safe.unsqueeze(0)) * scale_f
    pl = torch.where(pair_mask, F.softplus(-dlp), torch.zeros_like(dlp))

    uniq_g, inv = torch.unique(gid, return_inverse=True)
    n_g = int(uniq_g.shape[0])
    row_w = w.sum(dim=1)
    row_wl = (w * pl).sum(dim=1)
    g_w = torch.zeros((n_g,), dtype=torch.float32, device=lp_safe.device).scatter_add_(0, inv, row_w)
    g_wl = torch.zeros((n_g,), dtype=torch.float32, device=lp_safe.device).scatter_add_(0, inv, row_wl)
    active = g_w > 0.0
    n_active = int(active.sum().item())
    if n_active == 0:
        return lp_safe.sum() * 0.0, 0
    return (g_wl[active] / g_w[active]).sum(), n_active


def compute_cf_ranking_loss(
    log_probs: Any,
    scores: Any,
    group_ids: Optional[Any] = None,
    *,
    valid_mask: Optional[Any] = None,
    temp: float = 0.25,
    margin: float = 0.0,
    scale: float = 1.0,
    max_group_size: int = 256,
) -> Any:
    """Strict-FP32 pairwise Bradley-Terry counterfactual ranking distillation loss.

    Works even when terminal win variance is 0% (e.g., all K Deity branches lose)
    by ranking branches within each `(seed, save_turn)` group using continuous
    outcome scores `s_1..s_K`:
      - Active pairs `(i, j)` share a group, are valid, and satisfy `s_i > s_j + margin`.
      - Pair weight: `w_ij = sigmoid((s_i - s_j) / temp)`.
      - Pairwise loss: `softplus(-scale * (log_pi(a_i|x) - log_pi(a_j|x)))`.
      - Aggregated as per-group weighted mean averaged across active groups.

    Supports either:
      - 2D inputs `(G, K)` (G counterfactual groups of K branches, `group_ids=None`), or
      - 1D inputs `(N,)` with optional integer `group_ids` of shape `(N,)` (all elements
        treated as a single group when `group_ids is None`).

    Guarantees strict FP32 math, masking to valid legal decisions, and exact `0.0`
    loss with exact `0.0` gradient (zero NaN) when `K < 2` or all scores tie.
    """
    import torch
    import torch.nn.functional as F

    tau = float(temp)
    margin_f = float(margin)
    scale_f = float(scale)
    if tau <= 0.0:
        raise ValueError(f"temp must be > 0, got {temp}")
    if margin_f < 0.0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if scale_f <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")

    dev = log_probs.device
    ac_ctx = (
        torch.amp.autocast(device_type=dev.type, enabled=False)
        if dev.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with ac_ctx:
        lp = log_probs.float()
        sc = scores.to(device=dev, dtype=torch.float32)
        if lp.shape != sc.shape:
            raise ValueError(f"log_probs shape {tuple(lp.shape)} != scores shape {tuple(sc.shape)}")
        if lp.numel() == 0:
            return lp.sum() * 0.0

        if valid_mask is None:
            vm = torch.isfinite(lp) & torch.isfinite(sc)
        else:
            vm_in = valid_mask.to(device=dev, dtype=torch.bool)
            if vm_in.shape != lp.shape:
                raise ValueError(f"valid_mask shape {tuple(vm_in.shape)} != log_probs shape {tuple(lp.shape)}")
            vm = vm_in & torch.isfinite(lp) & torch.isfinite(sc)

        lp_safe = torch.where(vm, lp, torch.zeros_like(lp))
        sc_safe = torch.where(vm, sc, torch.zeros_like(sc))
        zero_loss = lp_safe.sum() * 0.0

        if lp.ndim == 2:
            if lp.shape[1] < 2:
                return zero_loss
            ds = sc_safe.unsqueeze(2) - sc_safe.unsqueeze(1)
            pair_mask = vm.unsqueeze(2) & vm.unsqueeze(1) & (ds > margin_f)
            if not bool(pair_mask.any().item()):
                return zero_loss
            w = torch.where(pair_mask, torch.sigmoid(ds / tau), torch.zeros_like(ds))
            dlp = (lp_safe.unsqueeze(2) - lp_safe.unsqueeze(1)) * scale_f
            pl = torch.where(pair_mask, F.softplus(-dlp), torch.zeros_like(dlp))
            g_w = w.sum(dim=(1, 2))
            g_wl = (w * pl).sum(dim=(1, 2))
            active = g_w > 0.0
            if not bool(active.any().item()):
                return zero_loss
            return (g_wl[active] / g_w[active]).mean()

        if lp.ndim != 1:
            raise ValueError(f"compute_cf_ranking_loss expects 1D or 2D tensors, got {lp.ndim}D")

        n = int(lp.shape[0])
        if n < 2 or int(vm.sum().item()) < 2:
            return zero_loss

        if group_ids is None:
            gid = torch.zeros((n,), dtype=torch.long, device=dev)
        else:
            gid = group_ids.to(device=dev, dtype=torch.long)
            if gid.shape != lp.shape:
                raise ValueError(f"group_ids shape {tuple(gid.shape)} != log_probs shape {tuple(lp.shape)}")

        if n <= 1024:
            loss_sum, n_active = _cf_pairwise_chunk_loss(
                lp_safe, sc_safe, vm, gid, tau=tau, margin_f=margin_f, scale_f=scale_f,
            )
            return (loss_sum / float(n_active)) if n_active > 0 else zero_loss

        # Large-batch path: sort by group_id so identical groups stay contiguous in bounded memory.
        order = torch.argsort(gid)
        gid_s = gid[order]
        lp_s = lp_safe[order]
        sc_s = sc_safe[order]
        vm_s = vm[order]
        uniq_g, counts = torch.unique_consecutive(gid_s, return_counts=True)
        counts_list = counts.tolist()
        total_loss = zero_loss
        total_active = 0
        pos = 0
        chunk_start = 0
        chunk_len = 0
        cap = max(2, int(max_group_size))

        for c in counts_list:
            if c > cap:
                # Flush any accumulated small-group chunk first.
                if chunk_len > 0:
                    ls, na = _cf_pairwise_chunk_loss(
                        lp_s[chunk_start : chunk_start + chunk_len],
                        sc_s[chunk_start : chunk_start + chunk_len],
                        vm_s[chunk_start : chunk_start + chunk_len],
                        gid_s[chunk_start : chunk_start + chunk_len],
                        tau=tau, margin_f=margin_f, scale_f=scale_f,
                    )
                    total_loss = total_loss + ls
                    total_active += na
                    chunk_len = 0
                # Evenly subsample oversized single group to cap memory cleanly.
                sub = torch.linspace(pos, pos + c - 1, steps=cap, device=dev).long()
                ls, na = _cf_pairwise_chunk_loss(
                    lp_s[sub], sc_s[sub], vm_s[sub], gid_s[sub],
                    tau=tau, margin_f=margin_f, scale_f=scale_f,
                )
                total_loss = total_loss + ls
                total_active += na
                pos += c
                chunk_start = pos
                continue

            if chunk_len > 0 and chunk_len + c > 1024:
                ls, na = _cf_pairwise_chunk_loss(
                    lp_s[chunk_start : chunk_start + chunk_len],
                    sc_s[chunk_start : chunk_start + chunk_len],
                    vm_s[chunk_start : chunk_start + chunk_len],
                    gid_s[chunk_start : chunk_start + chunk_len],
                    tau=tau, margin_f=margin_f, scale_f=scale_f,
                )
                total_loss = total_loss + ls
                total_active += na
                chunk_start = pos
                chunk_len = 0

            if chunk_len == 0:
                chunk_start = pos
            chunk_len += c
            pos += c

        if chunk_len > 0:
            ls, na = _cf_pairwise_chunk_loss(
                lp_s[chunk_start : chunk_start + chunk_len],
                sc_s[chunk_start : chunk_start + chunk_len],
                vm_s[chunk_start : chunk_start + chunk_len],
                gid_s[chunk_start : chunk_start + chunk_len],
                tau=tau, margin_f=margin_f, scale_f=scale_f,
            )
            total_loss = total_loss + ls
            total_active += na

        return (total_loss / float(total_active)) if total_active > 0 else zero_loss


def _grouped_randperm(group_ids: Any) -> Any:
    """Randomly permute counterfactual groups while keeping each group contiguous."""
    import torch

    n = int(group_ids.shape[0])
    if n <= 1:
        return torch.arange(n, device=group_ids.device, dtype=torch.long)
    uniq, inv = torch.unique(group_ids, return_inverse=True)
    g_perm = torch.randperm(int(uniq.shape[0]), device=group_ids.device)
    r_perm = torch.randperm(n, device=group_ids.device)
    shuffled_keys = g_perm[inv[r_perm]]
    order = torch.argsort(shuffled_keys, stable=True)
    return r_perm[order]


SUBSYSTEM_NAMES: Dict[int, str] = {
    0: "SUB_RESEARCH",
    1: "SUB_CITY_PRODUCTION",
    2: "SUB_CITY_CITIZENS",
    3: "SUB_CITY_PURCHASE",
    4: "SUB_CITY_COMBAT",
    5: "SUB_CITY_CONQUEST",
    6: "SUB_POLICY_CIVICS",
    7: "SUB_RELIGION",
    8: "SUB_TRADE_ROUTE",
    9: "SUB_SETTLER_WORKER",
    10: "SUB_MILITARY_OP",
    11: "SUB_UNIT_ORDER",
    12: "SUB_DIPLOMACY_PROACTIVE",
    13: "SUB_ESPIONAGE_CONGRESS",
    14: "SUB_GREAT_PEOPLE",
}


def _to_numpy_array(x: Any, *, dtype: Optional[Any] = None) -> np.ndarray:
    if hasattr(x, "detach"):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def compute_policy_drift_by_subsystem(
    policy_logits: Any,
    ref_logits: Any,
    cand_mask: Any,
    sub_ids: Any,
    *,
    n_subsystems: int = 15,
) -> Dict[int, Optional[float]]:
    """Compute per-subsystem KL(p_ref || p_policy) across `sub_id 0..n_subsystems-1` in FP32.

    Returns `{sub_id: mean_kl}` with `None` for subsystems that have zero valid samples.
    Accepts PyTorch tensors or NumPy arrays.
    """
    pol = _to_numpy_array(policy_logits, dtype=np.float64)
    ref = _to_numpy_array(ref_logits, dtype=np.float64)
    mask = _to_numpy_array(cand_mask, dtype=np.bool_)
    sids = _to_numpy_array(sub_ids, dtype=np.int64).reshape(-1)

    if pol.ndim != 2 or ref.shape != pol.shape or mask.shape != pol.shape:
        raise ValueError(
            f"Expected 2D matching shapes for policy_logits/ref_logits/cand_mask, got "
            f"{pol.shape}, {ref.shape}, {mask.shape}"
        )
    if sids.shape[0] != pol.shape[0]:
        raise ValueError(f"sub_ids length {sids.shape[0]} != batch size {pol.shape[0]}")

    out: Dict[int, Optional[float]] = {i: None for i in range(int(n_subsystems))}
    if pol.shape[0] == 0:
        return out

    valid_row = mask.any(axis=-1)
    kl_sums = np.zeros((int(n_subsystems),), dtype=np.float64)
    kl_cnts = np.zeros((int(n_subsystems),), dtype=np.int64)

    if np.any(valid_row):
        pol_v = pol[valid_row]
        ref_v = ref[valid_row]
        m_v = mask[valid_row]
        s_v = sids[valid_row]

        # Strict masked log-softmax in float64 for numerical stability
        pol_m = np.where(m_v, pol_v, -1e9)
        ref_m = np.where(m_v, ref_v, -1e9)
        pol_m = pol_m - np.max(pol_m, axis=-1, keepdims=True)
        ref_m = ref_m - np.max(ref_m, axis=-1, keepdims=True)

        pol_exp = np.where(m_v, np.exp(pol_m), 0.0)
        ref_exp = np.where(m_v, np.exp(ref_m), 0.0)
        pol_lse = np.log(np.maximum(pol_exp.sum(axis=-1, keepdims=True), 1e-30))
        ref_lse = np.log(np.maximum(ref_exp.sum(axis=-1, keepdims=True), 1e-30))

        pol_lp = pol_m - pol_lse
        ref_lp = ref_m - ref_lse
        ref_p = ref_exp / np.maximum(ref_exp.sum(axis=-1, keepdims=True), 1e-30)

        kl_per_row = np.where(m_v, ref_p * (ref_lp - pol_lp), 0.0).sum(axis=-1)
        kl_per_row = np.maximum(0.0, kl_per_row)
        finite_row = np.isfinite(kl_per_row)

        for sid_i, kl_i, ok in zip(s_v.tolist(), kl_per_row.tolist(), finite_row.tolist()):
            if ok and 0 <= sid_i < int(n_subsystems):
                kl_sums[sid_i] += kl_i
                kl_cnts[sid_i] += 1

    for i in range(int(n_subsystems)):
        if kl_cnts[i] > 0:
            out[i] = round(float(kl_sums[i] / kl_cnts[i]), 6)
    return out


def compute_outcome_flip_stats(
    group_ids: Any,
    outcomes: Any,
    *,
    min_group_size: int = 2,
) -> Dict[str, Any]:
    """Compute how many save/seed groups flipped official outcome across alternative actions."""
    if hasattr(group_ids, "detach"):
        g_list = group_ids.detach().cpu().tolist()
    elif isinstance(group_ids, np.ndarray):
        g_list = group_ids.tolist()
    else:
        g_list = list(group_ids)

    if hasattr(outcomes, "detach"):
        o_list = outcomes.detach().cpu().tolist()
    elif isinstance(outcomes, np.ndarray):
        o_list = outcomes.tolist()
    else:
        o_list = list(outcomes)

    if len(g_list) != len(o_list):
        raise ValueError(f"group_ids length {len(g_list)} != outcomes length {len(o_list)}")

    min_sz = max(2, int(min_group_size))
    grouped: Dict[Any, List[Any]] = {}
    for gid, out_v in zip(g_list, o_list):
        key = tuple(gid) if isinstance(gid, list) else gid
        val = tuple(out_v) if isinstance(out_v, list) else out_v
        grouped.setdefault(key, []).append(val)

    eligible = [vals for vals in grouped.values() if len(vals) >= min_sz]
    flipped = sum(1 for vals in eligible if len(set(vals)) > 1)
    frac = float(flipped) / float(len(eligible)) if eligible else 0.0
    return {
        "fraction_groups_with_outcome_flip": frac,
        "flipped_groups": flipped,
        "eligible_groups": len(eligible),
        "total_groups": len(grouped),
    }


def compute_outcome_flip_fraction(
    group_ids: Any,
    outcomes: Any,
    *,
    min_group_size: int = 2,
) -> float:
    """Return fraction of save/seed groups where alternative actions changed the official outcome."""
    return float(
        compute_outcome_flip_stats(group_ids, outcomes, min_group_size=min_group_size)[
            "fraction_groups_with_outcome_flip"
        ]
    )


def compute_explained_variance(y_pred: Any, y_true: Any) -> float:
    """Standard CleanRL explained variance: `1 - Var(y_true - y_pred) / Var(y_true)`."""
    yp = _to_numpy_array(y_pred, dtype=np.float64).reshape(-1)
    yt = _to_numpy_array(y_true, dtype=np.float64).reshape(-1)
    if yp.shape != yt.shape:
        raise ValueError(f"y_pred shape {yp.shape} != y_true shape {yt.shape}")
    finite = np.isfinite(yp) & np.isfinite(yt)
    yp = yp[finite]
    yt = yt[finite]
    if yt.size < 2:
        return 0.0
    var_y = float(np.var(yt))
    if var_y <= 1e-12:
        return 0.0
    var_diff = float(np.var(yt - yp))
    return float(1.0 - var_diff / var_y)


def compute_sample_reuse_stats(unique_decisions: int, optimizer_samples: int) -> Dict[str, Any]:
    """Track unique decisions vs total optimizer samples and sample reuse ratio."""
    uniq = max(0, int(unique_decisions))
    opt_s = max(0, int(optimizer_samples))
    ratio = float(opt_s) / float(max(1, uniq))
    return {
        "unique_decisions": uniq,
        "optimizer_samples": opt_s,
        "sample_reuse_ratio": round(ratio, 4),
    }


def count_unique_decisions(data: Mapping[str, Any]) -> int:
    """Count unique decisions in a loaded RL batch mapping."""
    for uid_key in ("decision_id", "sample_uid"):
        if uid_key in data:
            return int(np.unique(_to_numpy_array(data[uid_key])).size)
    if "sub_id" in data:
        return int(len(data["sub_id"]))
    return 0


class _NoOpSummaryWriter:
    """Graceful no-op fallback when `--tb-dir` is omitted or TensorBoard is not installed."""

    enabled: bool = False

    def add_scalar(self, tag: str, scalar_value: float, global_step: Optional[int] = None) -> None:
        return None

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


def create_tb_writer(tb_dir: Optional[str]) -> Any:
    """Create a TensorBoard `SummaryWriter` when `tb_dir` is set and installed, else no-op."""
    if not tb_dir or not str(tb_dir).strip():
        return _NoOpSummaryWriter()
    try:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore
    except Exception:
        return _NoOpSummaryWriter()
    out_dir = Path(tb_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir))
    writer.enabled = True
    return writer


def _resolve_run_trace_context(cli_run_id: str = "") -> Tuple[str, str]:
    run_id = (cli_run_id or "").strip() or os.environ.get("CIV5_LAB_RUN_ID", "").strip()
    trace_id = os.environ.get("CIV5_OTEL_TRACE_ID", "").strip()
    return run_id, trace_id


def _append_metrics_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, separators=(",", ":")) + "\n")
        fp.flush()


def _infer_captures_from_held_map(held_map: Mapping[int, bool]) -> List[int]:
    """Infer capital capture turns from `True -> False` transitions in a `{turn: held}` timeline."""
    captures: List[int] = []
    prev_held: Optional[bool] = None
    for t_k in sorted(int(k) for k in held_map.keys()):
        cur_held = bool(held_map[t_k])
        if prev_held is True and not cur_held:
            captures.append(t_k)
        prev_held = cur_held
    return captures


def _compute_single_seat_cap_risk_labels(
    turns_arr: np.ndarray,
    *,
    max_observed_turn: int,
    capital_capture_turns: Optional[Sequence[int]],
    capital_held_by_turn: Optional[Union[Sequence[bool], np.ndarray, Mapping[int, bool]]],
    capital_recapture_turns: Sequence[int],
    initial_capital_held: bool,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n = int(turns_arr.shape[0])
    labels = np.full((n,), -1.0, dtype=np.float32)
    valid = np.zeros((n,), dtype=np.bool_)
    if n == 0:
        return labels, valid

    max_obs = int(max_observed_turn)
    if capital_capture_turns is None:
        if isinstance(capital_held_by_turn, Mapping):
            cap_turns = sorted({int(t) for t in _infer_captures_from_held_map(capital_held_by_turn)})
        else:
            cap_turns = []
    else:
        cap_turns = sorted({int(t) for t in capital_capture_turns})
    recap_turns = sorted({int(t) for t in capital_recapture_turns})

    # Determine whether seat holds its capital at each transition turn t
    if capital_held_by_turn is None:
        # Build chronological state timeline: capture (0) processed before recapture (1) on the same turn
        events: List[Tuple[int, int]] = [(t_c, 0) for t_c in cap_turns] + [(t_r, 1) for t_r in recap_turns]
        events.sort(key=lambda x: (x[0], x[1]))
        ev_turns = [e[0] for e in events]
        ev_states: List[bool] = [bool(e[1] == 1) for e in events]
        held_arr = np.empty((n,), dtype=np.bool_)
        for i in range(n):
            t_i = int(turns_arr[i])
            pos = bisect.bisect_right(ev_turns, t_i)
            held_arr[i] = ev_states[pos - 1] if pos > 0 else bool(initial_capital_held)
    elif isinstance(capital_held_by_turn, Mapping):
        hm_int = {int(k): bool(v) for k, v in capital_held_by_turn.items()}
        hm_keys = sorted(hm_int.keys())
        held_arr = np.empty((n,), dtype=np.bool_)
        for i in range(n):
            t_i = int(turns_arr[i])
            if t_i in hm_int:
                held_arr[i] = hm_int[t_i]
            else:
                pos = bisect.bisect_right(hm_keys, t_i)
                held_arr[i] = hm_int[hm_keys[pos - 1]] if pos > 0 else bool(initial_capital_held)
    else:
        held_arr = _to_numpy_array(capital_held_by_turn, dtype=np.bool_).reshape(-1)
        if held_arr.shape[0] != n:
            raise ValueError(
                f"capital_held_by_turn length {held_arr.shape[0]} != turns length {n}"
            )

    # Apply strict right-censored labeling rules
    for i in range(n):
        if not bool(held_arr[i]):
            # Rule 1: seat does NOT currently hold its capital at turn t -> UNKNOWN (-1.0, False)
            continue
        t_i = int(turns_arr[i])
        t_end = t_i + horizon
        # Rule 2: capital IS captured at any t_cap with t < t_cap <= t + horizon -> (1.0, True)
        pos = bisect.bisect_right(cap_turns, t_i)
        if pos < len(cap_turns) and cap_turns[pos] <= t_end:
            labels[i] = 1.0
            valid[i] = True
        elif max_obs >= t_end:
            # Rule 3: no capture in (t, t + horizon] AND fully observed through t + horizon -> (0.0, True)
            labels[i] = 0.0
            valid[i] = True
        # Rule 4: no capture AND max_observed_turn < t + horizon -> right-censored UNKNOWN (-1.0, False)
    return labels, valid


def compute_capital_captured_within_20t_labels(
    turns: Union[Sequence[int], np.ndarray],
    *,
    max_observed_turn: int,
    capital_capture_turns: Optional[Union[Sequence[int], Mapping[int, Sequence[int]]]] = None,
    capital_held_by_turn: Optional[
        Union[Sequence[bool], np.ndarray, Mapping[int, bool], Mapping[Tuple[int, int], bool], Mapping[int, Mapping[int, bool]]]
    ] = None,
    capital_recapture_turns: Union[Sequence[int], Mapping[int, Sequence[int]]] = (),
    initial_capital_held: Union[bool, Mapping[int, bool]] = True,
    seats: Optional[Union[Sequence[int], np.ndarray]] = None,
    horizon: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute precise right-censored labels for `capital_captured_within_20t`.

    Target definition: "Will my currently held capital be captured at least once in the next
    `horizon` (default 20) turns?"

    Strict rules for every transition `(seat, turn t)` in an episode with `max_observed_turn`:
      1. If `seat` does NOT currently hold its capital at turn `t`: `valid=False, label=-1.0`.
      2. If `seat`'s capital IS captured at any `t_cap` with `t < t_cap <= t + horizon`:
         `valid=True, label=1.0`.
      3. If NO capture occurs in `(t, t + horizon]` AND `max_observed_turn >= t + horizon`:
         `valid=True, label=0.0`.
      4. If NO capture occurs AND `max_observed_turn < t + horizon` (right-censored cutoff):
         `valid=False, label=-1.0` (NEVER falsely labeled `0.0`).

    Returns:
        `(labels, valid_mask)` where `labels` is `float32` in `{-1.0, 0.0, 1.0}` and
        `valid_mask` is `bool_`, both of shape `(len(turns),)`.
    """
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    turns_arr = _to_numpy_array(turns, dtype=np.int64).reshape(-1)
    n = int(turns_arr.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.bool_)

    if seats is None:
        if isinstance(capital_capture_turns, Mapping):
            raise ValueError("capital_capture_turns cannot be a per-seat Mapping when seats is None")
        if isinstance(capital_recapture_turns, Mapping):
            raise ValueError("capital_recapture_turns cannot be a per-seat Mapping when seats is None")
        init_h = bool(initial_capital_held) if not isinstance(initial_capital_held, Mapping) else True
        return _compute_single_seat_cap_risk_labels(
            turns_arr,
            max_observed_turn=max_observed_turn,
            capital_capture_turns=capital_capture_turns,
            capital_held_by_turn=capital_held_by_turn,  # type: ignore[arg-type]
            capital_recapture_turns=capital_recapture_turns,
            initial_capital_held=init_h,
            horizon=h,
        )

    seats_arr = _to_numpy_array(seats, dtype=np.int64).reshape(-1)
    if seats_arr.shape[0] != n:
        raise ValueError(f"seats length {seats_arr.shape[0]} != turns length {n}")

    labels = np.full((n,), -1.0, dtype=np.float32)
    valid = np.zeros((n,), dtype=np.bool_)

    held_seq: Optional[np.ndarray] = None
    if capital_held_by_turn is not None and not isinstance(capital_held_by_turn, Mapping):
        held_seq = _to_numpy_array(capital_held_by_turn, dtype=np.bool_).reshape(-1)
        if held_seq.shape[0] != n:
            raise ValueError(f"capital_held_by_turn length {held_seq.shape[0]} != turns length {n}")

    for s_id in np.unique(seats_arr).tolist():
        idx = np.flatnonzero(seats_arr == int(s_id))
        if isinstance(capital_capture_turns, Mapping):
            s_caps: Optional[Sequence[int]] = capital_capture_turns.get(int(s_id), ())
        else:
            s_caps = capital_capture_turns
        if isinstance(capital_recapture_turns, Mapping):
            s_recaps: Sequence[int] = capital_recapture_turns.get(int(s_id), ())
        else:
            s_recaps = capital_recapture_turns
        s_init = (
            bool(initial_capital_held.get(int(s_id), True))
            if isinstance(initial_capital_held, Mapping)
            else bool(initial_capital_held)
        )

        s_held: Optional[Union[Sequence[bool], np.ndarray, Mapping[int, bool]]]
        if held_seq is not None:
            s_held = held_seq[idx]
        elif isinstance(capital_held_by_turn, Mapping):
            if int(s_id) in capital_held_by_turn and isinstance(capital_held_by_turn[int(s_id)], Mapping):
                s_held = capital_held_by_turn[int(s_id)]  # type: ignore[assignment]
            else:
                # Extract (seat, turn) -> bool entries for this seat if present
                s_map: Dict[int, bool] = {}
                for k_m, v_m in capital_held_by_turn.items():
                    if isinstance(k_m, tuple) and len(k_m) == 2 and int(k_m[0]) == int(s_id):
                        s_map[int(k_m[1])] = bool(v_m)
                s_held = s_map if s_map else None
        else:
            s_held = None

        s_lbl, s_val = _compute_single_seat_cap_risk_labels(
            turns_arr[idx],
            max_observed_turn=max_observed_turn,
            capital_capture_turns=s_caps,
            capital_held_by_turn=s_held,
            capital_recapture_turns=s_recaps,
            initial_capital_held=s_init,
            horizon=h,
        )
        labels[idx] = s_lbl
        valid[idx] = s_val

    return labels, valid


def compute_binary_calibration_metrics(
    probs: Any,
    labels: Any,
    valid_mask: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute pure-NumPy binary calibration metrics (`auroc`, `brier`, `bce`, `pos_rate`, `n_valid`, `n_censored`).

    Strictly ignores invalid/censored/sentinel rows (`valid_mask == False`, non-finite, or label outside `[0, 1]`).
    Exact tie-aware AUROC via Mann-Whitney U midranks (zero sklearn dependency).
    """
    p = _to_numpy_array(probs, dtype=np.float64).reshape(-1)
    y = _to_numpy_array(labels, dtype=np.float64).reshape(-1)
    if p.shape != y.shape:
        raise ValueError(f"probs shape {p.shape} != labels shape {y.shape}")

    n_total = int(p.size)
    if valid_mask is None:
        vm = np.ones((n_total,), dtype=np.bool_)
    else:
        vm = _to_numpy_array(valid_mask, dtype=np.bool_).reshape(-1)
        if vm.shape != p.shape:
            raise ValueError(f"valid_mask shape {vm.shape} != probs shape {p.shape}")

    eff_valid = vm & np.isfinite(p) & np.isfinite(y) & (y >= 0.0) & (y <= 1.0)
    n_valid = int(np.sum(eff_valid))
    n_censored = int(n_total - n_valid)

    if n_valid == 0:
        return {
            "auroc": float("nan"),
            "brier": float("nan"),
            "bce": float("nan"),
            "pos_rate": float("nan"),
            "n_valid": 0,
            "n_censored": n_censored,
        }

    p_v = np.clip(p[eff_valid], 0.0, 1.0)
    y_v = y[eff_valid]

    brier = float(np.mean((p_v - y_v) ** 2))
    p_eps = np.clip(p_v, 1e-7, 1.0 - 1e-7)
    bce = float(-np.mean(y_v * np.log(p_eps) + (1.0 - y_v) * np.log(1.0 - p_eps)))
    pos_rate = float(np.mean(y_v))

    y_pos = y_v >= 0.5
    n_pos = int(np.sum(y_pos))
    n_neg = int(n_valid - n_pos)
    if n_pos == 0 or n_neg == 0:
        auroc = float("nan")
    else:
        order = np.argsort(p_v, kind="mergesort")
        p_sorted = p_v[order]
        y_sorted = y_pos[order]
        diff = np.empty(n_valid + 1, dtype=np.bool_)
        diff[0] = True
        diff[-1] = True
        if n_valid > 1:
            diff[1:-1] = p_sorted[1:] != p_sorted[:-1]
        run_starts = np.flatnonzero(diff[:-1])
        run_ends = np.flatnonzero(diff[1:]) + 1
        avg_ranks = 0.5 * (run_starts + run_ends + 1)
        ranks = np.repeat(avg_ranks, run_ends - run_starts)
        rank_sum_pos = float(np.sum(ranks[y_sorted]))
        u_stat = rank_sum_pos - 0.5 * float(n_pos) * float(n_pos + 1)
        auroc = float(u_stat / float(n_pos * n_neg))

    return {
        "auroc": auroc,
        "brier": brier,
        "bce": bce,
        "pos_rate": pos_rate,
        "n_valid": n_valid,
        "n_censored": n_censored,
    }


def compute_masked_cap_risk_bce_loss(
    logits: Any,
    labels: Any,
    valid_mask: Any,
) -> Any:
    """Strict-FP32 masked BCEWithLogitsLoss for right-censored `capital_captured_within_20t`.

    Strictly ignores rows with `valid_mask == False`, sentinel labels (`< 0`), or non-finite
    labels (including NaN/Inf in masked-out rows), returning graph-connected exact `0.0` loss
    and exact `0.0` gradient when zero rows are valid.
    """
    import torch
    import torch.nn.functional as F

    dev = logits.device
    ac_ctx = (
        torch.amp.autocast(device_type=dev.type, enabled=False)
        if dev.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with ac_ctx:
        lg = logits.float().reshape(-1)
        y = labels.to(device=dev, dtype=torch.float32).reshape(-1)
        vm_in = valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
        if lg.shape != y.shape or lg.shape != vm_in.shape:
            raise ValueError(
                f"Shape mismatch: logits {tuple(lg.shape)}, labels {tuple(y.shape)}, valid_mask {tuple(vm_in.shape)}"
            )
        eff_valid = vm_in & torch.isfinite(y) & (y >= 0.0) & (y <= 1.0)
        if not bool(eff_valid.any().item()):
            return lg.sum() * 0.0
        # Sanitize invalid rows BEFORE BCE so NaN/sentinel values can never enter backward!
        y_safe = torch.where(eff_valid, y, torch.zeros_like(y))
        lg_safe = torch.where(eff_valid, lg, torch.zeros_like(lg))
        per_row = F.binary_cross_entropy_with_logits(lg_safe, y_safe, reduction="none")
        m = eff_valid.to(dtype=torch.float32)
        return (per_row * m).sum() / m.sum().clamp(min=1.0)


def extract_capital_events_from_game(
    summary_csv: Path,
    events_csv: Path,
    *,
    seat: int = 0,
) -> Dict[str, Any]:
    """Extract `max_observed_turn`, capital capture/recapture turns, and optional held map from BNW CSVs."""
    max_obs = 0
    explicit_held: Dict[int, bool] = {}
    seat_alive_turns: Dict[int, bool] = {}
    if summary_csv.is_file():
        with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                t = int(fc_eval._fv(row, "turn", default=-1))
                if t >= 0:
                    max_obs = max(max_obs, t)
                pid = int(fc_eval._fv(row, "player", "seat", default=-1))
                if pid == seat and t >= 0:
                    for hkey in ("capital_held", "holds_capital", "has_capital"):
                        if hkey in row and row[hkey] not in (None, ""):
                            explicit_held[t] = bool(fc_eval._fv(row, hkey) >= 0.5)
                            break
                    cities = int(fc_eval._fv(row, "cities", default=1))
                    al_raw = row.get("alive", None)
                    alive = (cities > 0) and (al_raw in (None, "") or int(float(al_raw)) == 1)
                    seat_alive_turns[t] = alive

    capture_turns: List[int] = []
    recapture_turns: List[int] = []
    if events_csv.is_file():
        with open(events_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                t = int(fc_eval._fv(row, "turn", default=-1))
                if t >= 0:
                    max_obs = max(max_obs, t)
                etype = str(row.get("type", row.get("event", ""))).strip().lower()
                det = str(row.get("detail", row.get("extra", "")))
                det_l = det.lower()
                a_id = int(fc_eval._fv(row, "a", "player", "winner", default=-1))
                b_id = int(fc_eval._fv(row, "b", "from_player", "old_owner", "loser", default=-1))
                is_cap = ("capital" in det_l) or ("cap=1" in det_l) or ("orig_cap=1" in det_l)
                if etype in ("capture", "city_capture", "city_captured", "city_lost") and is_cap and t >= 0:
                    is_loss = (
                        (b_id == seat)
                        or (f"from={seat}" in det_l)
                        or (f"old_owner={seat}" in det_l)
                        or (f"loser={seat}" in det_l)
                        or (etype == "city_lost" and b_id < 0 and a_id == seat)
                    )
                    if is_loss:
                        capture_turns.append(t)
                    elif a_id == seat and (
                        (f"orig_owner={seat}" in det_l)
                        or ("own_capital" in det_l)
                        or ("recapture" in det_l)
                        or ("liberated" in det_l)
                    ):
                        recapture_turns.append(t)

    # If no explicit held column but seat died (0 cities) without a logged capture event, treat as non-held from elimination
    held_map: Optional[Dict[int, bool]] = explicit_held if explicit_held else None
    if held_map is None and seat_alive_turns and not capture_turns:
        if any(not al for al in seat_alive_turns.values()):
            held_map = dict(seat_alive_turns)

    return {
        "max_observed_turn": int(max_obs),
        "capital_capture_turns": sorted(set(capture_turns)),
        "capital_recapture_turns": sorted(set(recapture_turns)),
        "capital_held_by_turn": held_map,
    }


def resolve_cap_risk_targets_from_batch(
    data: Mapping[str, Any],
    *,
    horizon: int = 20,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Resolve `(cap_risk_20t_label, cap_risk_20t_valid)` from a loaded RL `.npz` batch.

    Uses precomputed `cap_risk_20t_label` & `cap_risk_20t_valid` when present, or computes
    exact right-censored labels from episode trajectory metadata (`turn`, `max_observed_turn`,
    and `capital_capture_turn` / `capital_captured_turn` / `capital_held`).
    """
    if "cap_risk_20t_label" in data and "cap_risk_20t_valid" in data:
        lbl = _to_numpy_array(data["cap_risk_20t_label"], dtype=np.float32).reshape(-1)
        val = _to_numpy_array(data["cap_risk_20t_valid"], dtype=np.bool_).reshape(-1)
        if lbl.shape != val.shape:
            raise ValueError(f"cap_risk_20t_label shape {lbl.shape} != cap_risk_20t_valid shape {val.shape}")
        val_eff = val & np.isfinite(lbl) & (lbl >= 0.0) & (lbl <= 1.0)
        lbl_eff = np.where(val_eff, lbl, np.float32(-1.0)).astype(np.float32, copy=False)
        return lbl_eff, val_eff

    has_meta = (
        "turn" in data
        and "max_observed_turn" in data
        and any(k in data for k in ("capital_capture_turn", "capital_captured_turn", "capital_held"))
    )
    if not has_meta:
        return None

    turns = _to_numpy_array(data["turn"], dtype=np.int64).reshape(-1)
    n = int(turns.shape[0])
    max_obs = _to_numpy_array(data["max_observed_turn"], dtype=np.int64).reshape(-1)
    if max_obs.shape[0] != n:
        raise ValueError(f"max_observed_turn length {max_obs.shape[0]} != turn length {n}")

    cap_key = "capital_capture_turn" if "capital_capture_turn" in data else (
        "capital_captured_turn" if "capital_captured_turn" in data else None
    )
    cap_turn_arr = _to_numpy_array(data[cap_key], dtype=np.int64).reshape(-1) if cap_key is not None else None
    cap_held_arr = (
        _to_numpy_array(data["capital_held"], dtype=np.bool_).reshape(-1)
        if "capital_held" in data
        else None
    )
    recap_arr = (
        _to_numpy_array(data["capital_recapture_turn"], dtype=np.int64).reshape(-1)
        if "capital_recapture_turn" in data
        else None
    )

    if "episode_id" in data:
        ep_ids = _to_numpy_array(data["episode_id"], dtype=np.int64).reshape(-1)
    elif "seed" in data:
        seeds = _to_numpy_array(data["seed"], dtype=np.int64).reshape(-1)
        dids = (
            _to_numpy_array(data["diff_id"], dtype=np.int64).reshape(-1)
            if "diff_id" in data
            else np.zeros((n,), dtype=np.int64)
        )
        ep_ids = dids * 100_000_000 + seeds
    else:
        ep_ids = np.zeros((n,), dtype=np.int64)

    out_lbl = np.full((n,), -1.0, dtype=np.float32)
    out_val = np.zeros((n,), dtype=np.bool_)
    for ep_v in np.unique(ep_ids).tolist():
        idx = np.flatnonzero(ep_ids == int(ep_v))
        ep_max = int(np.max(max_obs[idx]))
        ep_caps: Optional[List[int]] = None
        if cap_turn_arr is not None:
            ep_caps = sorted({int(x) for x in cap_turn_arr[idx].tolist() if int(x) >= 0})
        ep_recaps: List[int] = (
            sorted({int(x) for x in recap_arr[idx].tolist() if int(x) >= 0})
            if recap_arr is not None
            else []
        )
        ep_held = cap_held_arr[idx] if cap_held_arr is not None else None
        lbl_e, val_e = compute_capital_captured_within_20t_labels(
            turns[idx],
            max_observed_turn=ep_max,
            capital_capture_turns=ep_caps,
            capital_held_by_turn=ep_held,
            capital_recapture_turns=ep_recaps,
            horizon=horizon,
        )
        out_lbl[idx] = lbl_e
        out_val[idx] = val_e
    return out_lbl, out_val


def cmd_train(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary, hl_gauss_loss, load_cvfc_binary
    from civ_ai.civ5.training.fc_gpu_rl_trainer import (
        RealBNWPreservationBank,
        _autocast_ctx,
        _unpack_rel_2bit_gpu,
        freeze_unused_bc_aux_heads,
        freeze_world_backbone,
    )
    from fc_space_imitation_train import SpaceDemoTensorBank

    torch.manual_seed(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"

    model = load_cvfc_binary(args.init_cvfc, device=dev)
    assert isinstance(model, PureCivFormer)
    model.use_sdpa = True
    freeze_unused_bc_aux_heads(model)
    # Keep cap_risk_20t_head frozen during critic warm-fit (unfrozen below if --cap-risk-aux-coef > 0)
    if hasattr(model.training_heads, "cap_risk_20t_head"):
        for p in model.training_heads.cap_risk_20t_head.parameters():
            p.requires_grad_(False)
    if args.freeze_backbone:
        freeze_world_backbone(model)

    ref_path = args.ref_cvfc or args.init_cvfc
    ref_model = load_cvfc_binary(ref_path, device=dev).eval()
    ref_model.use_sdpa = True
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Load one or more collected real-BNW RL `.npz` batches
    batch_paths = [Path(p.strip()) for p in args.rl_batch.split(",") if p.strip()]
    raw_shards: List[Dict[str, np.ndarray]] = []
    for bp in batch_paths:
        with np.load(bp) as z:
            shard = {k: z[k] for k in z.files}
            n_bp = int(shard["sub_id"].shape[0])
            if "diff_id" not in shard:
                shard["diff_id"] = np.zeros((n_bp,), dtype=np.uint8)
            raw_shards.append(shard)
    if any(("cap_risk_20t_label" in s and "cap_risk_20t_valid" in s) for s in raw_shards):
        for s in raw_shards:
            n_bp = int(s["sub_id"].shape[0])
            if "cap_risk_20t_label" not in s or "cap_risk_20t_valid" not in s:
                s["cap_risk_20t_label"] = np.full((n_bp,), -1.0, dtype=np.float32)
                s["cap_risk_20t_valid"] = np.zeros((n_bp,), dtype=np.bool_)
    arrays: Dict[str, List[np.ndarray]] = {}
    for s in raw_shards:
        for k, v in s.items():
            arrays.setdefault(k, []).append(v)
    data = {k: np.concatenate(v, axis=0) for k, v in arrays.items() if sum(len(x) for x in v) == sum(len(x) for x in arrays["sub_id"])}
    N = int(data["sub_id"].shape[0])
    feat_dt = torch.bfloat16 if use_bf16 else torch.float32

    wf = torch.from_numpy(data["world_feat"].astype(np.float32, copy=False)).to(dev, dtype=feat_dt)
    wt = torch.from_numpy(data["world_type"].astype(np.uint8, copy=False)).to(dev)
    wm = torch.from_numpy(data["world_mask"].astype(np.bool_, copy=False)).to(dev)
    wqr = torch.from_numpy(data["world_hex_qr"].astype(np.int16, copy=False)).to(dev)
    wrel_p = torch.from_numpy(data["world_rel_packed"].astype(np.uint8, copy=False)).to(dev)
    mp = torch.from_numpy(data["mem_prev"].astype(np.float32, copy=False)).to(dev, dtype=feat_dt)
    af = torch.from_numpy(data["act_feat"].astype(np.float32, copy=False)).to(dev, dtype=feat_dt)
    aqr = torch.from_numpy(data["act_qr"].astype(np.int16, copy=False)).to(dev)
    sid = torch.from_numpy(data["sub_id"].astype(np.uint8, copy=False)).to(dev)
    cf = torch.from_numpy(data["cand_feat"].astype(np.float32, copy=False)).to(dev, dtype=feat_dt)
    cv = torch.from_numpy(data["cand_verb"].astype(np.uint8, copy=False)).to(dev)
    cp = torch.from_numpy(data["cand_ptr"].astype(np.int8, copy=False)).to(dev)
    cr = torch.from_numpy(data["cand_rel_qr"].astype(np.int16, copy=False)).to(dev)
    cm = torch.from_numpy(data["cand_mask"].astype(np.bool_, copy=False)).to(dev)
    act = torch.from_numpy(data["chosen_idx"].astype(np.int64, copy=False)).to(dev)
    ret = torch.from_numpy(data["returns"].astype(np.float32, copy=False)).to(dev)
    diff_id = (
        torch.from_numpy(data["diff_id"].astype(np.int64, copy=False)).to(dev)
        if "diff_id" in data
        else torch.zeros((N,), dtype=torch.int64, device=dev)
    )
    mw_arr = data["map_w"].astype(np.int64) if "map_w" in data else np.full((N,), 66, dtype=np.int64)
    map_w = int(np.bincount(np.maximum(mw_arr, 0)).argmax()) if N > 0 else 66

    # Recompute exact init-policy log_prob, reference logits (for Moving R-NaD KL magnet & subsystem drift!), and baseline V(s)
    old_lp = torch.empty((N,), dtype=torch.float32, device=dev)
    old_val = torch.empty((N,), dtype=torch.float32, device=dev)
    ref_logits_anchor = torch.empty((N, int(cm.shape[1])), dtype=torch.float16, device=dev)
    old_logits_ref: Optional[torch.Tensor] = (
        torch.empty((N, int(cm.shape[1])), dtype=torch.float16, device=dev)
        if args.ema_kl_coef > 0.0
        else None
    )
    same_ref_as_init = (not args.ref_cvfc) or (Path(args.ref_cvfc).resolve() == Path(args.init_cvfc).resolve())
    beh_lp = (
        torch.from_numpy(data["old_logp"].astype(np.float32, copy=False)).to(dev)
        if ("old_logp" in data and args.use_behavior_logp)
        else None
    )
    model.eval()
    with torch.no_grad():
        for s in range(0, N, 512):
            e = min(N, s + 512)
            wrel = _unpack_rel_2bit_gpu(wrel_p[s:e])
            H_w, mem_n, _ = model.encode_world(
                wf[s:e].float(), wt[s:e], wm[s:e], wqr[s:e],
                world_rel=wrel, mem_prev=mp[s:e].float(), map_w=map_w, use_sdpa=True,
            )
            lg = model.score_actions(
                H_w, wm[s:e], wqr[s:e], af[s:e].float(), aqr[s:e], sid[s:e],
                cf[s:e].float(), cv[s:e], cp[s:e], cr[s:e], cm[s:e], map_w=map_w, use_sdpa=True,
            ).float()
            lg_fp16 = lg.clamp(-1e3, 1e3).to(torch.float16)
            if old_logits_ref is not None:
                old_logits_ref[s:e] = lg_fp16
            if same_ref_as_init:
                ref_logits_anchor[s:e] = lg_fp16
            else:
                H_ref, _, _ = ref_model.encode_world(
                    wf[s:e].float(), wt[s:e], wm[s:e], wqr[s:e],
                    world_rel=wrel, mem_prev=mp[s:e].float(), map_w=map_w, use_sdpa=True,
                )
                lg_ref = ref_model.score_actions(
                    H_ref, wm[s:e], wqr[s:e], af[s:e].float(), aqr[s:e], sid[s:e],
                    cf[s:e].float(), cv[s:e], cp[s:e], cr[s:e], cm[s:e], map_w=map_w, use_sdpa=True,
                ).float()
                ref_logits_anchor[s:e] = lg_ref.clamp(-1e3, 1e3).to(torch.float16)
            lp_all = F.log_softmax(lg.masked_fill(~cm[s:e], -1e9), dim=-1)
            old_lp[s:e] = lp_all.gather(1, act[s:e].unsqueeze(1)).squeeze(1)
            cr_out = model.compute_critic_and_aux(
                H_w, wm[s:e], mem_n, rl_critic_only=True,
                world_summary=getattr(model, "_last_pma_summary", None),
            )
            old_val[s:e] = cr_out["v_win"].float()

    # Warm-fit critic head for 1 quick epoch so advantages are well-centered (critic-only!)
    critic_params = [p for p in model.training_heads.parameters() if p.requires_grad]
    if critic_params:
        opt_c = torch.optim.AdamW(critic_params, lr=5e-4, weight_decay=1e-4, fused=(dev.type == "cuda"))
        model.train()
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, args.minibatch_size):
            idx = perm[s : s + args.minibatch_size]
            opt_c.zero_grad(set_to_none=True)
            wrel = _unpack_rel_2bit_gpu(wrel_p[idx])
            with torch.no_grad():
                with _autocast_ctx(dev, use_bf16):
                    H_w, mem_n, _ = model.encode_world(
                        wf[idx], wt[idx], wm[idx], wqr[idx],
                        world_rel=wrel, mem_prev=mp[idx], map_w=map_w, use_sdpa=True,
                    )
                    ws_pma = getattr(model, "_last_pma_summary", None)
            cr_out = model.compute_critic_and_aux(
                H_w.detach().float(), wm[idx], mem_n.detach().float(),
                grad_scale_factor=0.0, rl_critic_only=True,
                world_summary=(ws_pma.detach().float() if ws_pma is not None else None),
            )
            v_l = hl_gauss_loss(
                cr_out["v_win_logits"].float(),
                ret[idx].clamp(-1.25, 1.25),
                model.training_heads.win_supports,
                model.training_heads.win_sigma,
            )
            v_l.backward()
            opt_c.step()

        model.eval()
        with torch.no_grad():
            for s in range(0, N, 512):
                e = min(N, s + 512)
                wrel = _unpack_rel_2bit_gpu(wrel_p[s:e])
                H_w, mem_n, _ = model.encode_world(
                    wf[s:e].float(), wt[s:e], wm[s:e], wqr[s:e],
                    world_rel=wrel, mem_prev=mp[s:e].float(), map_w=map_w, use_sdpa=True,
                )
                old_val[s:e] = model.compute_critic_and_aux(
                    H_w, wm[s:e], mem_n, rl_critic_only=True,
                    world_summary=getattr(model, "_last_pma_summary", None),
                )["v_win"].float()

    # Per-seed CRN GRPO advantage normalization when multiple rollouts exist per (diff, seed),
    # falling back to per-difficulty normalization otherwise! Eliminates 100% of map-spawn variance!
    raw_adv = ret - old_val
    seed_t = torch.from_numpy(data["seed"].astype(np.int64, copy=False)).to(dev)
    adv = torch.zeros_like(raw_adv)
    if args.crn_grpo:
        group_key = diff_id * 100_000_000 + seed_t
        uniq_g = torch.unique(group_key)
        for gk in uniq_g.tolist():
            m_g = group_key == int(gk)
            if int(m_g.sum().item()) >= 32:
                r_g = ret[m_g]
                a_g = raw_adv[m_g]
                grpo_g = (r_g - r_g.mean()) / (r_g.std() + 0.10)
                crit_g = (a_g - a_g.mean()) / (a_g.std() + 1e-6)
                adv[m_g] = 0.65 * grpo_g + 0.35 * crit_g
            else:
                adv[m_g] = (raw_adv[m_g] - raw_adv.mean()) / (raw_adv.std() + 1e-6)
    else:
        for did_v in torch.unique(diff_id).tolist():
            m_d = diff_id == int(did_v)
            if int(m_d.sum().item()) >= 16:
                a_d = raw_adv[m_d]
                adv[m_d] = (a_d - a_d.mean()) / (a_d.std() + 1e-6)
            else:
                adv[m_d] = (raw_adv[m_d] - raw_adv.mean()) / (raw_adv.std() + 1e-6)
    adv = adv.clamp(-4.0, 4.0)

    # Counterfactual outcome scores & group IDs for optional `--cf-rank-coef > 0`
    cf_score_key = next((k for k in ("cf_score", "outcome_score", "branch_score") if k in data), None)
    cf_scores = (
        torch.from_numpy(data[cf_score_key].astype(np.float32, copy=False)).to(dev)
        if cf_score_key is not None
        else ret
    )
    cf_gid_key = next((k for k in ("cf_group_id", "save_group_id", "group_id") if k in data), None)
    if cf_gid_key is not None:
        cf_group_id = torch.from_numpy(data[cf_gid_key].astype(np.int64, copy=False)).to(dev)
    else:
        turn_key = "save_turn" if "save_turn" in data else ("turn" if "turn" in data else None)
        turn_t = (
            torch.from_numpy(data[turn_key].astype(np.int64, copy=False)).to(dev)
            if turn_key is not None
            else torch.zeros((N,), dtype=torch.int64, device=dev)
        )
        cf_group_id = ((diff_id * 10_000_000_000 + seed_t) * 2048 + turn_t) * 32 + sid.to(torch.int64)

    preserve = (
        RealBNWPreservationBank(args.preserve_bank, ref_model=ref_model, device=dev, use_bf16=use_bf16)
        if (args.preserve_bank and args.preserve_coef > 0.0)
        else None
    )
    space_tr = SpaceDemoTensorBank(Path(args.space_bank), dev, use_bf16=use_bf16) if (args.space_bank and args.space_coef > 0.0) else None

    eff_target_kl = (
        (0.02 if args.adaptive_kl else 0.03)
        if args.target_kl is None
        else float(args.target_kl)
    )
    preserve_kl_ctrl: Optional[AdaptiveKLController] = (
        AdaptiveKLController(
            args.preserve_coef,
            target_kl=eff_target_kl,
            kl_min=args.kl_min,
            kl_max=args.kl_max,
        )
        if (args.adaptive_kl and preserve is not None)
        else None
    )
    ema_kl_ctrl: Optional[AdaptiveKLController] = (
        AdaptiveKLController(
            args.ema_kl_coef,
            target_kl=eff_target_kl,
            kl_min=args.kl_min,
            kl_max=args.kl_max,
        )
        if (args.adaptive_kl and old_logits_ref is not None and args.ema_kl_coef > 0.0)
        else None
    )

    cap_risk_coef = float(getattr(args, "cap_risk_aux_coef", 0.0))
    cap_risk_targets = resolve_cap_risk_targets_from_batch(data, horizon=20)
    cap_risk_active = (cap_risk_coef > 0.0) and (cap_risk_targets is not None)
    cap_risk_label_t: Optional[torch.Tensor] = None
    cap_risk_valid_t: Optional[torch.Tensor] = None
    if cap_risk_active and cap_risk_targets is not None:
        cap_risk_label_t = torch.from_numpy(cap_risk_targets[0].astype(np.float32, copy=False)).to(dev)
        cap_risk_valid_t = torch.from_numpy(cap_risk_targets[1].astype(np.bool_, copy=False)).to(dev)
        for p in model.training_heads.aux_trunk.parameters():
            p.requires_grad_(True)
        for p in model.training_heads.cap_risk_20t_head.parameters():
            p.requires_grad_(True)
    elif cap_risk_coef > 0.0 and cap_risk_targets is None:
        print(
            f"[bnw-rl-train] WARN: --cap-risk-aux-coef={cap_risk_coef} requested but batch has no "
            "cap_risk_20t_label/valid or trajectory metadata; skipping cap-risk aux.",
            flush=True,
        )

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4, eps=1e-5, fused=(dev.type == "cuda"))

    run_id, trace_id = _resolve_run_trace_context(getattr(args, "run_id", ""))
    unique_decisions = count_unique_decisions(data)
    outcome_key = next((k for k in ("official_outcome", "outcome", "won") if k in data), None)
    outcome_flip_frac: Optional[float] = (
        round(compute_outcome_flip_fraction(cf_group_id, data[outcome_key]), 6)
        if outcome_key is not None
        else None
    )
    out_p = Path(args.out_cvfc)
    metrics_jsonl_arg = getattr(args, "metrics_jsonl", "")
    metrics_jsonl_path = Path(metrics_jsonl_arg) if metrics_jsonl_arg else (out_p.parent / "train_metrics.jsonl")
    tb_writer = create_tb_writer(getattr(args, "tb_dir", ""))

    otel_cm: Any = contextlib.nullcontext()
    if run_id or trace_id:
        try:
            import fc_otel_trace  # noqa: E402
            _tracer = fc_otel_trace.LabTracer(
                run_id=run_id or None,
                trace_id=trace_id or None,
                service_name="fc_real_bnw_rl.train",
            )
            run_id = _tracer.run_id
            trace_id = _tracer.trace_id
            otel_cm = _tracer.span(
                "rl.train",
                attributes={
                    "n_samples": N,
                    "unique_decisions": unique_decisions,
                    "epochs": int(args.epochs),
                    "loss": str(args.loss),
                },
            )
        except Exception:
            otel_cm = contextlib.nullcontext()

    t0 = time.perf_counter()
    model.train()
    stats_last: Dict[str, Any] = {}
    cum_optimizer_samples = 0
    try:
      with otel_cm:
        for ep in range(1, args.epochs + 1):
            perm = _grouped_randperm(cf_group_id) if args.cf_rank_coef > 0.0 else torch.randperm(N, device=dev)
            acc = {
                "pg": 0.0, "vf": 0.0, "cf": 0.0, "cap_risk": 0.0, "kl": 0.0, "clip": 0.0, "ent": 0.0,
                "ema_kl": 0.0, "pres": 0.0, "sp": 0.0, "n": 0,
            }
            sub_kl_sum = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.float64)
            sub_kl_cnt = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.int64)
            ep_v_preds: List[np.ndarray] = []
            ep_v_trues: List[np.ndarray] = []
            ep_cap_probs: List[np.ndarray] = []
            ep_cap_labels: List[np.ndarray] = []
            ep_cap_valid: List[np.ndarray] = []
            cur_preserve_coef = preserve_kl_ctrl.beta if preserve_kl_ctrl is not None else float(args.preserve_coef)
            cur_ema_kl_coef = ema_kl_ctrl.beta if ema_kl_ctrl is not None else float(args.ema_kl_coef)
            for s in range(0, N, args.minibatch_size):
                idx = perm[s : s + args.minibatch_size]
                cum_optimizer_samples += int(idx.shape[0])
                opt.zero_grad(set_to_none=True)
                wrel = _unpack_rel_2bit_gpu(wrel_p[idx])
                with _autocast_ctx(dev, use_bf16):
                    if args.freeze_backbone:
                        with torch.no_grad():
                            H_w, mem_n, _ = model.encode_world(
                                wf[idx], wt[idx], wm[idx], wqr[idx],
                                world_rel=wrel, mem_prev=mp[idx], map_w=map_w, use_sdpa=True,
                            )
                    else:
                        H_w, mem_n, _ = model.encode_world(
                            wf[idx], wt[idx], wm[idx], wqr[idx],
                            world_rel=wrel, mem_prev=mp[idx], map_w=map_w, use_sdpa=True,
                        )
                    lg = model.score_actions(
                        H_w, wm[idx], wqr[idx], af[idx], aqr[idx], sid[idx],
                        cf[idx], cv[idx], cp[idx], cr[idx], cm[idx], map_w=map_w, use_sdpa=True,
                    )
                    cr_out = model.compute_critic_and_aux(
                        H_w, wm[idx], mem_n, rl_critic_only=True,
                        include_cap_risk=cap_risk_active,
                        world_summary=getattr(model, "_last_pma_summary", None),
                    )

                cf_v = 0.0
                cap_risk_v = 0.0
                ema_kl_v = 0.0
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    lg_f = lg.float()
                    lp_all = F.log_softmax(lg_f.masked_fill(~cm[idx], -1e9), dim=-1)
                    probs = lp_all.exp()
                    new_lp = lp_all.gather(1, act[idx].unsqueeze(1)).squeeze(1)
                    ent = -torch.where(cm[idx], probs * lp_all, torch.zeros_like(probs)).sum(dim=-1).mean()
                    log_ratio = (new_lp - old_lp[idx]).clamp(-10.0, 10.0)
                    ratio = log_ratio.exp()
                    r_clip = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps)
                    clip_frac = ((ratio - 1.0).abs() > float(args.clip_eps)).float().mean()
                    # Optional V-Trace importance weight against exact C++ behavior log_prob
                    if beh_lp is not None:
                        rho_is = (old_lp[idx] - beh_lp[idx]).clamp(-6.0, 2.0).exp().clamp(max=1.2)
                        adv_eff = adv[idx] * rho_is
                    else:
                        adv_eff = adv[idx]
                    if args.loss == "cispo":
                        pg_loss = -(r_clip.detach() * adv_eff.detach() * new_lp).mean()
                    elif args.loss == "awr":
                        # Advantage-Weighted Regression: strictly positive weights exp(beta * adv), zero negative push instability!
                        w_awr = torch.exp((adv_eff.detach() * float(args.awr_beta)).clamp(-4.0, 3.0))
                        w_awr = w_awr / w_awr.mean().clamp(min=1e-6)
                        pg_loss = -(w_awr * new_lp).mean()
                    else:
                        pg_loss = -torch.minimum(ratio * adv_eff, r_clip * adv_eff).mean()
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    v_loss = hl_gauss_loss(
                        cr_out["v_win_logits"].float(),
                        ret[idx].clamp(-1.25, 1.25),
                        model.training_heads.win_supports,
                        model.training_heads.win_sigma,
                    )
                    loss = pg_loss + float(args.vf_coef) * v_loss - float(args.ent_coef) * ent
                    if cap_risk_active and cap_risk_label_t is not None and cap_risk_valid_t is not None:
                        cap_lg = cr_out["cap_risk_20t_logit"].float()
                        cap_loss = compute_masked_cap_risk_bce_loss(
                            cap_lg, cap_risk_label_t[idx], cap_risk_valid_t[idx]
                        )
                        loss = loss + cap_risk_coef * cap_loss
                        cap_risk_v = float(cap_loss.item())
                        with torch.no_grad():
                            ep_cap_probs.append(torch.sigmoid(cap_lg.detach()).cpu().numpy())
                            ep_cap_labels.append(cap_risk_label_t[idx].detach().cpu().numpy())
                            ep_cap_valid.append(cap_risk_valid_t[idx].detach().cpu().numpy())
                    if args.cf_rank_coef > 0.0:
                        cf_valid = (cm[idx].sum(dim=-1) >= 2) & cm[idx].gather(1, act[idx].unsqueeze(1)).squeeze(1)
                        cf_loss = compute_cf_ranking_loss(
                            new_lp,
                            cf_scores[idx],
                            cf_group_id[idx],
                            valid_mask=cf_valid,
                            temp=float(args.cf_rank_temp),
                            margin=float(args.cf_rank_margin),
                        )
                        loss = loss + float(args.cf_rank_coef) * cf_loss
                        cf_v = float(cf_loss.item())
                    # Moving R-NaD KL magnet to init_model on the current real-BNW batch (zero stale v20 anchor, zero unchecked drift!)
                    if old_logits_ref is not None and cur_ema_kl_coef > 0.0:
                        ref_lg = old_logits_ref[idx].float().masked_fill(~cm[idx], -1e9)
                        ref_p = F.softmax(ref_lg, dim=-1)
                        ref_lp = F.log_softmax(ref_lg, dim=-1)
                        ema_kl = torch.where(cm[idx], ref_p * (ref_lp - lp_all), torch.zeros_like(ref_p)).sum(dim=-1).clamp(min=0.0).mean()
                        loss = loss + cur_ema_kl_coef * ema_kl
                        ema_kl_v = float(ema_kl.item())

                    # Accumulate per-subsystem policy drift vs reference anchor & critic predictions
                    with torch.no_grad():
                        anc_lg = ref_logits_anchor[idx].float().masked_fill(~cm[idx], -1e9)
                        anc_p = F.softmax(anc_lg, dim=-1)
                        anc_lp = F.log_softmax(anc_lg, dim=-1)
                        row_kl = torch.where(cm[idx], anc_p * (anc_lp - lp_all.detach()), torch.zeros_like(anc_p)).sum(dim=-1).clamp(min=0.0)
                        row_kl_np = row_kl.cpu().numpy()
                        row_sid_np = sid[idx].cpu().numpy()
                        for sid_i, kl_i in zip(row_sid_np.tolist(), row_kl_np.tolist()):
                            if math.isfinite(kl_i) and 0 <= sid_i < bm.N_SUBSYSTEMS:
                                sub_kl_sum[sid_i] += kl_i
                                sub_kl_cnt[sid_i] += 1
                        ep_v_preds.append(cr_out["v_win"].detach().float().cpu().numpy())
                        ep_v_trues.append(ret[idx].detach().float().cpu().numpy())

                pres_v = 0.0
                if preserve is not None:
                    p_kl = preserve.sample_kl_loss(
                        model, args.preserve_batch, use_bf16=use_bf16, freeze_backbone=args.freeze_backbone
                    )
                    loss = loss + cur_preserve_coef * p_kl
                    pres_v = float(p_kl.item())

                sp_v = 0.0
                if space_tr is not None:
                    sp_idx = torch.randint(0, space_tr.N, (min(128, space_tr.N),), device=dev)
                    # Turn-invariant augmentation: randomize world_feat[:, 0, 0] (turn/330) across [0.15, 0.98]
                    # on half of samples so ERA_FUTURE Space closing fires 100% at Turn-0 T240..T325!
                    orig_t0 = space_tr.world_feat[sp_idx, 0, 0].clone()
                    if args.space_turn_aug:
                        aug_t = torch.empty((sp_idx.shape[0],), device=dev, dtype=orig_t0.dtype).uniform_(0.15, 0.98)
                        use_aug = torch.rand((sp_idx.shape[0],), device=dev) < 0.70
                        space_tr.world_feat[sp_idx, 0, 0] = torch.where(use_aug, aug_t, orig_t0)
                    sp_lg = space_tr.forward_idx(model, sp_idx, use_bf16=use_bf16, freeze_backbone=args.freeze_backbone)
                    if args.space_turn_aug:
                        space_tr.world_feat[sp_idx, 0, 0] = orig_t0
                    sp_lg = sp_lg.masked_fill(~space_tr.cand_mask[sp_idx], -1e9)
                    sp_ce = F.cross_entropy(sp_lg, space_tr.chosen_idx[sp_idx])
                    loss = loss + float(args.space_coef) * sp_ce
                    sp_v = float(sp_ce.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()

                acc["pg"] += float(pg_loss.item())
                acc["vf"] += float(v_loss.item())
                acc["cf"] += cf_v
                acc["cap_risk"] += cap_risk_v
                acc["kl"] += float(approx_kl.item())
                acc["clip"] += float(clip_frac.item())
                acc["ent"] += float(ent.item())
                acc["ema_kl"] += ema_kl_v
                acc["pres"] += pres_v
                acc["sp"] += sp_v
                acc["n"] += 1

            d = max(1, acc["n"])
            mean_approx_kl = acc["kl"] / d
            mean_ema_kl = acc["ema_kl"] / d
            ev_val = (
                compute_explained_variance(np.concatenate(ep_v_preds), np.concatenate(ep_v_trues))
                if ep_v_preds
                else 0.0
            )
            reuse_stats = compute_sample_reuse_stats(unique_decisions, cum_optimizer_samples)
            policy_drift_by_sub: Dict[int, Optional[float]] = {
                i: (round(float(sub_kl_sum[i] / sub_kl_cnt[i]), 6) if sub_kl_cnt[i] > 0 else None)
                for i in range(bm.N_SUBSYSTEMS)
            }
            stats_last = {
                "epoch": ep,
                "pg_loss": round(acc["pg"] / d, 5),
                "v_loss": round(acc["vf"] / d, 5),
                "approx_kl": round(mean_approx_kl, 5),
                "clip_fraction": round(acc["clip"] / d, 5),
                "entropy": round(acc["ent"] / d, 5),
                "explained_variance": round(ev_val, 5),
                "preserve_kl": round(acc["pres"] / d, 6),
                "space_ce": round(acc["sp"] / d, 5),
                **reuse_stats,
                "fraction_groups_with_outcome_flip": outcome_flip_frac,
                "policy_drift_by_subsystem": policy_drift_by_sub,
            }
            if args.cf_rank_coef > 0.0:
                stats_last["cf_rank_loss"] = round(acc["cf"] / d, 5)
            if cap_risk_active and ep_cap_probs:
                cap_m = compute_binary_calibration_metrics(
                    np.concatenate(ep_cap_probs),
                    np.concatenate(ep_cap_labels),
                    np.concatenate(ep_cap_valid),
                )
                n_cap_tot = int(cap_m["n_valid"]) + int(cap_m["n_censored"])
                stats_last["cap_risk_20t_loss"] = round(acc["cap_risk"] / d, 5)
                stats_last["cap_risk_20t_brier"] = (
                    round(float(cap_m["brier"]), 5) if math.isfinite(cap_m["brier"]) else None
                )
                stats_last["cap_risk_20t_auroc"] = (
                    round(float(cap_m["auroc"]), 5) if math.isfinite(cap_m["auroc"]) else None
                )
                stats_last["cap_risk_20t_valid_frac"] = round(float(cap_m["n_valid"]) / float(max(1, n_cap_tot)), 5)
                stats_last["cap_risk_20t_censored_frac"] = round(
                    float(cap_m["n_censored"]) / float(max(1, n_cap_tot)), 5
                )
            if args.adaptive_kl:
                measured_kl = mean_ema_kl if (ema_kl_ctrl is not None) else mean_approx_kl
                if preserve_kl_ctrl is not None:
                    stats_last["preserve_beta"] = round(preserve_kl_ctrl.update(measured_kl), 5)
                if ema_kl_ctrl is not None:
                    stats_last["ema_kl_beta"] = round(ema_kl_ctrl.update(measured_kl), 5)

            jsonl_rec: Dict[str, Any] = {
                "timestamp_unix": round(time.time(), 3),
                "run_id": run_id,
                "trace_id": trace_id,
                **stats_last,
            }
            _append_metrics_jsonl(metrics_jsonl_path, jsonl_rec)

            tb_writer.add_scalar("losses/pg_loss", stats_last["pg_loss"], ep)
            tb_writer.add_scalar("losses/v_loss", stats_last["v_loss"], ep)
            tb_writer.add_scalar("losses/entropy", stats_last["entropy"], ep)
            tb_writer.add_scalar("diagnostics/approx_kl", stats_last["approx_kl"], ep)
            tb_writer.add_scalar("diagnostics/clip_fraction", stats_last["clip_fraction"], ep)
            tb_writer.add_scalar("diagnostics/explained_variance", stats_last["explained_variance"], ep)
            tb_writer.add_scalar("diagnostics/unique_decisions", stats_last["unique_decisions"], ep)
            tb_writer.add_scalar("diagnostics/optimizer_samples", stats_last["optimizer_samples"], ep)
            tb_writer.add_scalar("diagnostics/sample_reuse_ratio", stats_last["sample_reuse_ratio"], ep)
            if outcome_flip_frac is not None:
                tb_writer.add_scalar("diagnostics/fraction_groups_with_outcome_flip", outcome_flip_frac, ep)
            if cap_risk_active and "cap_risk_20t_loss" in stats_last:
                tb_writer.add_scalar("losses/cap_risk_20t_loss", stats_last["cap_risk_20t_loss"], ep)
                if stats_last.get("cap_risk_20t_brier") is not None:
                    tb_writer.add_scalar("diagnostics/cap_risk_20t_brier", stats_last["cap_risk_20t_brier"], ep)
                if stats_last.get("cap_risk_20t_auroc") is not None:
                    tb_writer.add_scalar("diagnostics/cap_risk_20t_auroc", stats_last["cap_risk_20t_auroc"], ep)
                tb_writer.add_scalar("diagnostics/cap_risk_20t_valid_frac", stats_last["cap_risk_20t_valid_frac"], ep)
                tb_writer.add_scalar(
                    "diagnostics/cap_risk_20t_censored_frac", stats_last["cap_risk_20t_censored_frac"], ep
                )
            for sid_i, kl_val in policy_drift_by_sub.items():
                if kl_val is not None:
                    tb_writer.add_scalar(
                        f"policy_drift/{sid_i:02d}_{SUBSYSTEM_NAMES.get(sid_i, sid_i)}",
                        kl_val,
                        ep,
                    )

            print(f"[bnw-rl-train] ep {ep}/{args.epochs} {stats_last}", flush=True)
            stop_kl = (4.0 * eff_target_kl) if args.adaptive_kl else eff_target_kl
            if eff_target_kl > 0 and stats_last["approx_kl"] > stop_kl:
                print(f"[bnw-rl-train] Early stop at ep {ep}: approx_kl {stats_last['approx_kl']:.5f} > {stop_kl}", flush=True)
                break
    finally:
        tb_writer.flush()
        tb_writer.close()

    out_p.parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(model, out_p)
    rep = {
        "run_id": run_id,
        "trace_id": trace_id,
        "n_samples": N,
        "unique_decisions": unique_decisions,
        "optimizer_samples": cum_optimizer_samples,
        "sample_reuse_ratio": compute_sample_reuse_stats(unique_decisions, cum_optimizer_samples)["sample_reuse_ratio"],
        "fraction_groups_with_outcome_flip": outcome_flip_frac,
        "wall_s": round(time.perf_counter() - t0, 2),
        "out_cvfc": str(out_p),
        "metrics_jsonl": str(metrics_jsonl_path),
        "last_epoch": stats_last,
    }
    if args.metrics_json:
        mp_out = Path(args.metrics_json)
        mp_out.parent.mkdir(parents=True, exist_ok=True)
        mp_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[bnw-rl-train] Exported -> {out_p} ({rep['wall_s']}s)", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Real-BNW On-Policy Fleet PPO / CISPO Collector & Trainer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--opp-checkpoint", default="")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--mix", default="prince:18,king:24,emperor:12,deity:6")
    c.add_argument("--group-k", type=int, default=1, help="Identical-map CRN GRPO rollouts per seed (e.g. 4 eliminates map-luck variance!)")
    c.add_argument("--seed-start", type=int, default=840001)
    c.add_argument("--turns", type=int, default=360)
    c.add_argument("--temp", type=float, default=0.20)
    c.add_argument("--temp-schedule", default="", help="Optional comma-separated per-rep CRN temperature schedule (e.g. 0.15,0.25,0.35,0.45)")
    c.add_argument("--macro-eps", type=float, default=0.0, help="CIV5_FC_MACRO_EPS exploration on macro subsystems (keep 0.0 unless V-Trace IS enabled)")
    c.add_argument("--reward-mode", choices=("default", "non_time_v2"), default="default", help="default vs non_time_v2 (kills Wonder-padded Time wins, rewards fast Space/Non-Time wins)")
    c.add_argument("--gamma-turn", type=float, default=0.992)
    c.add_argument("--unit-keep-prob", type=float, default=0.12)
    c.add_argument("--micro-keep-prob", type=float, default=0.10, help="Subsample rate for repetitive CITIZENS(2)/SETTLER_WORKER(9)/DIPLO_PRO(12) so macro gets 8x more gradient share")
    c.add_argument("--max-samples", type=int, default=90000)
    c.add_argument("--vms", type=int, default=5)
    c.add_argument("--fleet-offset", type=int, default=0)
    c.add_argument("--skip-record", action="store_true")
    c.add_argument("--run-id", default="", help="Optional canonical run_id (defaults to CIV5_LAB_RUN_ID)")

    t = sub.add_parser("train")
    t.add_argument("--init-cvfc", required=True)
    t.add_argument("--ref-cvfc", default="")
    t.add_argument("--rl-batch", required=True, help="Comma-separated .npz real-BNW RL batch path(s)")
    t.add_argument("--preserve-bank", default="")
    t.add_argument("--preserve-coef", type=float, default=0.50)
    t.add_argument("--preserve-batch", type=int, default=512)
    t.add_argument("--space-bank", default="")
    t.add_argument("--space-coef", type=float, default=0.25)
    t.add_argument("--loss", choices=("ppo", "cispo", "awr"), default="ppo")
    t.add_argument("--crn-grpo", action="store_true", help="Compute exact same-seed CRN GRPO group-relative advantages (0.65*group + 0.35*critic)")
    t.add_argument("--awr-beta", type=float, default=1.0)
    t.add_argument("--space-turn-aug", action="store_true", help="Augment turn fraction on Space demo bank so ERA_FUTURE generalizes to Turn-0 T240..T325")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--minibatch-size", type=int, default=1024)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--clip-eps", type=float, default=0.15)
    t.add_argument("--ent-coef", type=float, default=0.005)
    t.add_argument("--vf-coef", type=float, default=0.5, help="Value head loss weight lambda_2")
    t.add_argument("--cap-risk-aux-coef", type=float, default=0.0, help="Weight for training-only right-censored capital_captured_within_20t auxiliary BCE loss (0.0 disables)")
    t.add_argument("--cf-rank-coef", type=float, default=0.0, help="Counterfactual ranking distillation weight lambda_1 (0.0 disables)")
    t.add_argument("--cf-rank-temp", type=float, default=0.25, help="Temperature tau for counterfactual pairwise weights sigmoid((s_i - s_j)/tau)")
    t.add_argument("--cf-rank-margin", type=float, default=0.0, help="Minimum score margin s_i > s_j + margin for counterfactual ranking pairs")
    t.add_argument("--ema-kl-coef", type=float, default=0.0, help="Moving R-NaD KL magnet to init_model on the current real-BNW batch (prevents drift without stale v20 anchor)")
    t.add_argument("--use-behavior-logp", action="store_true", help="Apply V-Trace IS weight exp(old_lp - behavior_logp) to protect against high-temp/macro-eps off-policy noise")
    t.add_argument("--adaptive-kl", action="store_true", help="Enable AdaptiveKLController to adjust preserve/ema KL beta after each epoch")
    t.add_argument("--target-kl", type=float, default=None, help="Target KL (default 0.02 with --adaptive-kl, 0.03 otherwise)")
    t.add_argument("--kl-min", type=float, default=0.02, help="Lower floor on KL beta when --adaptive-kl is enabled")
    t.add_argument("--kl-max", type=float, default=1.0, help="Upper ceiling on KL beta when --adaptive-kl is enabled")
    t.add_argument("--freeze-backbone", action="store_true")
    t.add_argument("--out-cvfc", required=True)
    t.add_argument("--metrics-json", default="")
    t.add_argument("--metrics-jsonl", default="", help="Per-epoch diagnostics JSONL path (default: <out-cvfc-dir>/train_metrics.jsonl)")
    t.add_argument("--tb-dir", default="", help="Optional TensorBoard log directory (gracefully no-op if tensorboard unavailable)")
    t.add_argument("--run-id", default="", help="Optional canonical run_id (defaults to CIV5_LAB_RUN_ID)")
    t.add_argument("--seed", type=int, default=42)

    args = ap.parse_args(argv)
    if args.cmd == "collect":
        return cmd_collect(args)
    return cmd_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
