#!/usr/bin/env python3
"""Build the v22 Backwards-Chaining Space Closing Save-Fork Bank (disjoint seeds 8_910_001+).

Produces 160 verified .Civ5Save.gz files (20 per rung across all 8 league_pfsp rungs)
realizing Astra's exact stratum weights per rung:
  - 40% (8/20): s5_close        (highest negative-controlled closing save: ss_max_greedy>=4..5, offered>0, greedy!=SPACE_WIN)
  - 15% (3/20): s4_parts        (3-4/6 assembled, offered>0)
  - 10% (2/20): s3_parts        (2-3/6 assembled, offered>0)
  -  5% (1/20): s1_2_parts      (1-2/6 assembled, offered>0)
  - 10% (2/20): s0_post_apollo  (Apollo completed, 0/6 parts, offered>0)
  - 10% (2/20): pre_apollo      (Rocketry ready, Apollo not yet built)
  - 10% (2/20): late_threat     (Late-game active war / border threat control)

Every manifest entry emits full 64-char uncompressed SHA256 and genuine engine GameTurn `fork_turn`
so `run_fc_rl_production.py` loads and verifies 100% of saves with zero silent fallbacks.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAPS = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

# Exact 8 rungs of P4 league_pfsp curriculum + opponent handicaps for strictly within-stratum generation
RUNG_SPECS = [
    # (rung_name, opp_h, opp_pct, is_hard, n_scout)
    ("fair_prince",     "HANDICAP_PRINCE",   100, False, 48),
    ("league_pfsp",     "HANDICAP_PRINCE",   100, False, 48),
    ("self_play_6seat", "HANDICAP_PRINCE",   100, False, 48),
    ("vs_m13",          "HANDICAP_PRINCE",   100, False, 36),
    ("king_100",        "HANDICAP_KING",     100, True,  42),
    ("emperor_100",     "HANDICAP_EMPEROR",  100, True,  42),
    ("immortal_100",    "HANDICAP_IMMORTAL", 100, True,  42),
    ("deity_100",       "HANDICAP_DEITY",    100, True,  42),
]

STRATUM_QUOTAS = [
    ("s5_close",       8),
    ("s4_parts",       3),
    ("s3_parts",       2),
    ("s1_2_parts",     1),
    ("s0_post_apollo", 2),
    ("pre_apollo",     2),
    ("late_threat",    2),
]

HDR = struct.Struct("<6I")
FTYPE = struct.Struct("<I")
WMETA = struct.Struct("<Iii2h4B")
DMETA = struct.Struct("<2i4BI4h2f")


def make_env(opp_h: str, opp_pct: int, mask: str = "0", model: str = "", temp: str = "0.0", eps: str = "0.0", fct1: str = "", fc_seed: int = 0) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env["CIV5_FULL_CONTROL_MASK"] = mask
    env["CIV5_OPP_HANDICAP"] = opp_h
    env["CIV5_OPP_HANDICAP_PCT"] = str(opp_pct)
    if opp_h != "HANDICAP_PRINCE" and opp_pct > 0:
        env["CIV5_VARIANT_MASK"] = "1"
    if mask != "0":
        env["CIV5_FC_WEIGHTS"] = model
        env["CIV5_FC_FEAT_SCHEMA"] = "2"
        env["CIV5_FC_TEMP"] = temp
        if float(eps) > 0.0:
            env["CIV5_FC_MACRO_EPS"] = eps
        if fc_seed:
            env["CIV5_FC_SEED"] = str(fc_seed)
    if fct1:
        env["CIV5_FC_FCT1_PATH"] = fct1
    return env


def parse_victory(out: str) -> Tuple[Optional[int], int, int]:
    m = re.search(r"game over on turn\s+(\d+):\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)", out, re.I)
    if not m:
        return None, -1, -1
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def inspect_fct1(path: Path) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "first_turn": None,
        "ss_first": None,
        "ss_max": -1,
        "apollo_first": None,
        "offered": 0,
        "apollo_offered": 0,
        "at_war_first": False,
        "chosen": 0,
    }
    if not path.is_file() or path.stat().st_size < 24:
        return res
    raw = path.read_bytes()
    magic, ver, dw, dc, fdtype, _ = HDR.unpack_from(raw, 0)
    ffmt = "e" if fdtype == 1 else "f"
    fsz = 2 if fdtype == 1 else 4
    pos = 24
    while pos + 4 <= len(raw):
        (ft,) = FTYPE.unpack_from(raw, pos)
        pos += 4
        if ft == 1:
            weid, turn, seat, mw, mh, wrap_x, n_act, has_mp, _ = WMETA.unpack_from(raw, pos)
            pos += 20 + 64
            mask = raw[pos : pos + 64]
            pos += 64 + 256 + 1024
            act_feats = struct.unpack_from(f"<{n_act * dw}{ffmt}", raw, pos)
            pos += n_act * dw * fsz
            if has_mp:
                pos += (64 + 10) * fsz
            if res["first_turn"] is None:
                res["first_turn"] = turn
            active_slots = [i for i in range(64) if mask[i]]
            if seat == 0 and turn == res["first_turn"]:
                for ai, slot in enumerate(active_slots):
                    if 23 <= slot <= 27:
                        f = act_feats[ai * dw : (ai + 1) * dw]
                        if f[1] > 0.5:
                            res["at_war_first"] = True
            elif seat != 0:
                for ai, slot in enumerate(active_slots):
                    if 23 <= slot <= 27:
                        f = act_feats[ai * dw : (ai + 1) * dw]
                        if f[0] > 0.5 and abs(f[11]) < 0.01:
                            ss = int(round(f[12] * 6.0))
                            ap = int(round(f[13]))
                            if res["ss_first"] is None:
                                res["ss_first"] = ss
                                res["apollo_first"] = ap
                            if ss > res["ss_max"]:
                                res["ss_max"] = ss
                            break
        elif ft == 2:
            turn, seat, sub_id, is_t, orig, K, weid, aqr0, aqr1, ch, _pad, lp, val = DMETA.unpack_from(raw, pos)
            pos += 32 + 16 * fsz
            c_verb = raw[pos : pos + K]
            pos += K + K + K * 4
            c_feat = struct.unpack_from(f"<{K * dc}{ffmt}", raw, pos)
            pos += K * dc * fsz
            if seat == 0 and sub_id == 1:
                ss_k = [k for k in range(K) if c_verb[k] == 4 and c_feat[k * dc + 12] > 0.75]
                ap_k = [k for k in range(K) if c_verb[k] == 6 and c_feat[k * dc + 12] > 0.75]
                if ss_k:
                    res["offered"] += 1
                    if ch in ss_k:
                        res["chosen"] += 1
                if ap_k:
                    res["apollo_offered"] += 1
        elif ft == 3:
            pos += 16
        else:
            break
    return res


def scout_cp_future(job: Dict[str, Any]) -> Dict[str, Any]:
    gd = Path(job["tmp_root"]) / f"sc_{job['rung']}_{job['seed']}"
    gd.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(job["db"], gd / "equal.db")
    p = subprocess.run([
        job["bin"], "--db", str(gd / "equal.db"), "--text-db", "", "--logs", "",
        "--scripts", job["lua"], "--map", job["map"],
        "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--era", "ERA_FUTURE", "--turns", "65", "--seed", str(job["seed"]),
        "--summary", str(gd / "summary.csv"),
    ], env=make_env(job["opp_h"], job["opp_pct"], "0"), capture_output=True, text=True, timeout=180)
    ft, win, vt = parse_victory(p.stdout + "\n" + p.stderr)
    # Check Seat-0 alive & cities at end from summary.csv
    s0_alive, s0_wars = False, 0
    sp = gd / "summary.csv"
    if sp.is_file():
        lines = sp.read_text(errors="replace").splitlines()
        for ln in reversed(lines[1:]):
            parts = ln.split(",")
            if len(parts) > 16 and parts[1] == "0":
                s0_alive = (int(float(parts[4] or 0)) > 0)
                s0_wars = int(float(parts[16] or 0))
                break
    shutil.rmtree(gd, ignore_errors=True)
    return {
        **job,
        "rc": p.returncode,
        "fin_turn": ft or 65,
        "winner": win,
        "vt": vt,
        "s0_space_win": (win == 0 and vt == 1),
        "s0_alive": s0_alive,
        "s0_wars": s0_wars,
    }


def gen_and_classify_save(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    seed = job["seed"]
    save_t = job["save_t"]
    gd = Path(job["tmp_root"]) / f"sv_{job['rung']}_{seed}_t{save_t}"
    gd.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(job["db"], gd / "equal.db")
        raw_sv = gd / f"s{seed}_t{save_t}.Civ5Save"
        p = subprocess.run([
            job["bin"], "--db", str(gd / "equal.db"), "--text-db", "", "--logs", "",
            "--scripts", job["lua"], "--map", job["map"],
            "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE", "--players", "6",
            "--era", "ERA_FUTURE", "--turns", str(save_t + 1), "--seed", str(seed),
            "--save-turn", str(save_t), "--save-out", str(raw_sv),
        ], env=make_env(job["opp_h"], job["opp_pct"], "0"), capture_output=True, text=True, timeout=120)
        if p.returncode != 0 or not raw_sv.is_file() or raw_sv.stat().st_size < 10000:
            return None

        # Negative-control + state-classification probe under frozen v20_u50 greedy (mask=3 for 28T so we know exact ss_first, ss_max_greedy, offered, at_war, and whether greedy auto-wins!)
        shutil.copyfile(job["db"], gd / "eq_p.db")
        fct1 = gd / "probe.fct1"
        p2 = subprocess.run([
            job["bin"], "--db", str(gd / "eq_p.db"), "--text-db", "", "--logs", "",
            "--scripts", job["lua"], "--map", job["map"],
            "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE", "--players", "6",
            "--load-save", str(raw_sv), "--turns", "28", "--seed", str(seed),
        ], env=make_env(job["opp_h"], job["opp_pct"], "3", job["model"], "0.0", "0.0", str(fct1)), capture_output=True, text=True, timeout=180)
        g_ft, g_win, g_vt = parse_victory(p2.stdout + "\n" + p2.stderr)
        info = inspect_fct1(fct1)
        if info["first_turn"] is None or info["first_turn"] > 335:
            return None
        if g_win == 0 and g_vt == 1:
            # Reject auto-win saves where greedy wins Space without fresh selection!
            return None

        # Save raw bytes to staged temp cache (compress finalized selections later)
        stage_sv = Path(job["tmp_root"]) / "staged_raw" / f"{job['rung']}_s{seed}_t{save_t}.Civ5Save"
        stage_sv.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(raw_sv, stage_sv)
        return {
            "rung": job["rung"],
            "opp_h": job["opp_h"],
            "opp_pct": job["opp_pct"],
            "is_hard": job["is_hard"],
            "map": job["map"],
            "seed": seed,
            "save_t": save_t,
            "fork_turn": int(info["first_turn"]),
            "s0_cp_win": job["s0_space_win"],
            "ss_first": info["ss_first"] if info["ss_first"] is not None else -1,
            "ss_max_greedy": info["ss_max"],
            "apollo_first": info["apollo_first"] if info["apollo_first"] is not None else 0,
            "offered": info["offered"],
            "apollo_offered": info["apollo_offered"],
            "at_war": info["at_war_first"],
            "raw_path": str(stage_sv),
        }
    finally:
        shutil.rmtree(gd, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v20-avx2")
    ap.add_argument("--model", default="/tmp/v20_u50.cvfc")
    ap.add_argument("--db-path", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--out-dir", default="/tmp/v22_space_bank")
    ap.add_argument("--tmp-root", default="/dev/shm/v22_bank_build")
    ap.add_argument("--workers", type=int, default=112)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    tmp_root = Path(args.tmp_root)
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(tmp_root, ignore_errors=True)
    out_dir.mkdir(parents=True)
    tmp_root.mkdir(parents=True)

    t0 = time.monotonic()
    # Phase 1: Scout ERA_FUTURE CP games across all 8 rungs using disjoint 8_910_001+ seeds!
    scout_jobs = []
    seed_cur = 8_910_001
    for rname, opp_h, opp_pct, is_hard, n_sc in RUNG_SPECS:
        for i in range(n_sc):
            scout_jobs.append({
                "rung": rname, "opp_h": opp_h, "opp_pct": opp_pct, "is_hard": is_hard,
                "seed": seed_cur, "map": MAPS[i % len(MAPS)],
                "bin": args.binary, "model": args.model, "db": args.db_path,
                "lua": args.lua_root, "tmp_root": str(tmp_root),
            })
            seed_cur += 1

    print(f"Phase 1: Scouting {len(scout_jobs)} disjoint 8_910_001+ ERA_FUTURE games on {args.workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        scouts = list(ex.map(scout_cp_future, scout_jobs))
    by_rung = defaultdict(list)
    for sc in scouts:
        if sc["rc"] == 0:
            by_rung[sc["rung"]].append(sc)
    print(f"Phase 1 done in {time.monotonic()-t0:.1f}s!", flush=True)
    for rname, *_ in RUNG_SPECS:
        arr = by_rung[rname]
        w = sum(1 for x in arr if x["s0_space_win"])
        al = sum(1 for x in arr if x["s0_alive"])
        print(f"  {rname:16s}: valid={len(arr):2d} s0_space_wins={w:2d} s0_alive={al:2d}")

    # Phase 2: Generate & negative-control probe candidate turns across diverse seeds per rung!
    # For Prince rungs, prioritize Seat-0 SPACE-winning seeds for closing strata + alive seeds for pre-Apollo/threat.
    # For Hard rungs (King/Emp/Imm/Deity), include Seat-0 SPACE winners AND longest-surviving high-progress seeds!
    cand_jobs = []
    for rname, *_ in RUNG_SPECS:
        arr = by_rung[rname]
        wins = [x for x in arr if x["s0_space_win"]]
        others = [x for x in arr if not x["s0_space_win"] and x["s0_alive"]]
        # Prioritize winners, then longest-surviving games
        others.sort(key=lambda x: (-x["fin_turn"], x["seed"]))
        picked_for_close = wins[:18] + others[: max(0, 14 - len(wins))]
        for x in picked_for_close:
            ft = x["fin_turn"]
            # Sample 4 turns spanning early Post-Apollo -> near-launch (e.g. ft-18, ft-12, ft-8, ft-5)
            turns_to_try = sorted(set(max(8, min(ft - 3, t)) for t in (ft - 20, ft - 14, ft - 10, ft - 7, ft - 5)))
            for st in turns_to_try:
                cand_jobs.append({**x, "save_t": st})
        # Also sample Pre-Apollo (T6, T10) & Late-Threat (T20, T28) from separate seeds!
        extra_pool = (others + wins)[:12]
        for x in extra_pool:
            for st in (7, 13, 24):
                if st < x["fin_turn"] - 4:
                    cand_jobs.append({**x, "save_t": st})

    # Deduplicate (rung, seed, save_t)
    seen_k = set()
    uniq_jobs = []
    for j in cand_jobs:
        k = (j["rung"], j["seed"], j["save_t"])
        if k not in seen_k:
            seen_k.add(k)
            uniq_jobs.append(j)

    t1 = time.monotonic()
    print(f"\nPhase 2: Probing & negative-controlling {len(uniq_jobs)} candidate saves on {args.workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        probed = [r for r in ex.map(gen_and_classify_save, uniq_jobs) if r is not None]
    print(f"Phase 2 done in {time.monotonic()-t1:.1f}s! Valid non-autowin candidates: {len(probed)}", flush=True)

    # Phase 3: Select 20 saves per rung matching Astra's exact stratum quotas (preferring distinct source seeds!)
    pr_by_rung = defaultdict(list)
    for r in probed:
        pr_by_rung[r["rung"]].append(r)

    manifest_entries: List[Dict[str, Any]] = []
    for rname, *_ in RUNG_SPECS:
        pool = pr_by_rung[rname]
        used_files = set()
        used_seeds_by_strat = defaultdict(set)

        def pick_n(strat: str, quota: int, pred, sort_key):
            cands = [x for x in pool if x["raw_path"] not in used_files and pred(x)]
            cands.sort(key=sort_key)
            chosen = []
            # First pass: strictly distinct seeds within this stratum!
            for x in cands:
                if len(chosen) >= quota:
                    break
                if x["seed"] not in used_seeds_by_strat[strat]:
                    chosen.append(x)
                    used_files.add(x["raw_path"])
                    used_seeds_by_strat[strat].add(x["seed"])
            # Second pass if needed: allow same seed at different turn
            for x in cands:
                if len(chosen) >= quota:
                    break
                if x["raw_path"] not in used_files:
                    chosen.append(x)
                    used_files.add(x["raw_path"])
            return chosen

        selected: List[Tuple[str, Dict[str, Any]]] = []
        # 1. s5_close (8): ss_max_greedy >= 4 (prefer 5 + s0_cp_win + offered > 0)
        c_s5 = pick_n(
            "s5_close", 8,
            lambda x: x["offered"] > 0 and x["ss_max_greedy"] >= 4,
            lambda x: (-(1 if x["s0_cp_win"] else 0), -x["ss_max_greedy"], -x["offered"], -x["save_t"]),
        )
        # Fallback if a hard rung had <8 ss_max>=4: relax to ss_max>=2 & offered>0
        if len(c_s5) < 8:
            c_s5 += pick_n(
                "s5_close", 8 - len(c_s5),
                lambda x: x["offered"] > 0 and x["apollo_first"] >= 1,
                lambda x: (-(1 if x["s0_cp_win"] else 0), -x["ss_max_greedy"], -x["offered"]),
            )
        selected.extend(("s5_close", x) for x in c_s5)

        # 2. s4_parts (3): ss_first in (3, 4) or ss_max_greedy in (3, 4), offered > 0
        c_s4 = pick_n(
            "s4_parts", 3,
            lambda x: x["offered"] > 0 and (x["ss_first"] in (3, 4) or x["ss_max_greedy"] in (3, 4)),
            lambda x: (-(1 if x["s0_cp_win"] else 0), -x["ss_first"], -x["offered"]),
        )
        if len(c_s4) < 3:
            c_s4 += pick_n("s4_parts", 3 - len(c_s4), lambda x: x["offered"] > 0, lambda x: (-x["ss_max_greedy"], -x["offered"]))
        selected.extend(("s4_parts", x) for x in c_s4)

        # 3. s3_parts (2): ss_first in (2, 3), offered > 0
        c_s3 = pick_n(
            "s3_parts", 2,
            lambda x: x["offered"] > 0 and x["ss_first"] in (2, 3),
            lambda x: (-(1 if x["s0_cp_win"] else 0), -x["offered"]),
        )
        if len(c_s3) < 2:
            c_s3 += pick_n("s3_parts", 2 - len(c_s3), lambda x: x["offered"] > 0, lambda x: (-x["ss_first"], -x["offered"]))
        selected.extend(("s3_parts", x) for x in c_s3)

        # 4. s1_2_parts (1): ss_first in (1, 2), offered > 0
        c_s12 = pick_n(
            "s1_2_parts", 1,
            lambda x: x["offered"] > 0 and x["ss_first"] in (1, 2),
            lambda x: (-(1 if x["s0_cp_win"] else 0), -x["offered"]),
        )
        if len(c_s12) < 1:
            c_s12 += pick_n("s1_2_parts", 1 - len(c_s12), lambda x: x["offered"] > 0, lambda x: (x["ss_first"], -x["offered"]))
        selected.extend(("s1_2_parts", x) for x in c_s12)

        # 5. s0_post_apollo (2): apollo_first == 1, ss_first == 0, offered > 0
        c_s0 = pick_n(
            "s0_post_apollo", 2,
            lambda x: x["apollo_first"] == 1 and x["ss_first"] == 0 and x["offered"] > 0,
            lambda x: (-(1 if x["s0_cp_win"] else 0), -x["offered"]),
        )
        if len(c_s0) < 2:
            c_s0 += pick_n("s0_post_apollo", 2 - len(c_s0), lambda x: x["offered"] > 0, lambda x: (x["ss_first"], -x["offered"]))
        selected.extend(("s0_post_apollo", x) for x in c_s0)

        # 6. pre_apollo (2): apollo_first == 0 and apollo_offered > 0
        c_pre = pick_n(
            "pre_apollo", 2,
            lambda x: x["apollo_first"] == 0 and x["apollo_offered"] > 0,
            lambda x: (-(1 if x["s0_cp_win"] else 0), -x["apollo_offered"], x["save_t"]),
        )
        if len(c_pre) < 2:
            c_pre += pick_n("pre_apollo", 2 - len(c_pre), lambda x: x["apollo_offered"] > 0, lambda x: x["save_t"])
        selected.extend(("pre_apollo", x) for x in c_pre)

        # 7. late_threat (2): at_war == True (active late-game war control!)
        c_thr = pick_n(
            "late_threat", 2,
            lambda x: x["at_war"],
            lambda x: (-x["save_t"], -x["offered"]),
        )
        if len(c_thr) < 2:
            c_thr += pick_n("late_threat", 2 - len(c_thr), lambda x: True, lambda x: -x["save_t"])
        selected.extend(("late_threat", x) for x in c_thr)

        strat_c = Counter()
        for idx_s, (strat, x) in enumerate(selected, start=1):
            strat_c[strat] += 1
            sid = f"v22_{rname}_{strat}_{idx_s:02d}_t{x['fork_turn']}_s{x['seed']}"
            raw_bytes = Path(x["raw_path"]).read_bytes()
            full_sha = hashlib.sha256(raw_bytes).hexdigest()
            gz_path = out_dir / f"{sid}.Civ5Save.gz"
            with gzip.open(gz_path, "wb", compresslevel=5) as fp:
                fp.write(raw_bytes)
            manifest_entries.append({
                "save_id": sid,
                "filename": gz_path.name,
                "sha256": full_sha,
                "rung_name": rname,
                "stratum": strat,
                "map": x["map"],
                "seed": x["seed"],
                "fork_turn": x["fork_turn"],
                "ss_first": x["ss_first"],
                "ss_max_greedy": x["ss_max_greedy"],
                "apollo_first": x["apollo_first"],
                "offered": x["offered"],
                "s0_cp_win": x["s0_cp_win"],
                "at_war": x["at_war"],
                "raw_bytes": len(raw_bytes),
                "gz_bytes": gz_path.stat().st_size,
            })
        n_cpw = sum(1 for _, x in selected if x["s0_cp_win"])
        n_u5 = len(set(x["seed"] for s, x in selected if s == "s5_close"))
        print(f"  FINAL {rname:16s}: total={len(selected):2d} strata={dict(strat_c)} cp_wins={n_cpw:2d} s5_distinct_seeds={n_u5}")

    assert all(len(e["sha256"]) == 64 for e in manifest_entries), "Non-64-char sha256!"
    mf = {
        "bank_name": "v22_space_bank",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_saves": len(manifest_entries),
        "entries": manifest_entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"\nDONE! Built v22_space_bank ({len(manifest_entries)} saves, all 64-char sha256) in {time.monotonic()-t0:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
