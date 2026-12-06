#!/usr/bin/env python3
"""Fishtest-Style Head-to-Head Neural Elo & Fail-Fast Self-Play Inspection Gate.

Evaluates candidate `cand.cvfc` directly against:
  1. Head-to-Head vs historical anchor `anchor.cvfc` using Per-Seat `CIV5_FC_OPP_WEIGHTS`
     (paired A-as-Seat0 vs B-as-Seats1..5 AND swapped B-as-Seat0 vs A-as-Seats1..5 mirrors
     on identical seeds, 100% symmetric Prince 6-civ FFA!).
  2. Fair Prince & King CP Grounding Anchors (prevents league overfitting / CP regression).

Reports:
  - Head-to-Head Neural Win Rate (Seat 0 vs 5 copies -> 16.7% = 0 Elo parity, >16.7% = positive Elo!)
  - Paired Win/Loss/Draw & Net Elo Delta (plus paired A vs B win ratio!)
  - Behavioral Health Check: Cities Founded / Captured / Lost, Major Wars Fought,
    T200 Science, T200 Wonders, Non-Time Victories, and PASS / FAIL_FAST verdict!
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

MAPS = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")


def run_match(job: Dict[str, Any]) -> Dict[str, Any]:
    gdir = Path(job["work_dir"]) / f"{job['kind']}_{job['seed']}"
    gdir.mkdir(parents=True, exist_ok=True)
    sum_csv = gdir / "summary.csv"
    ev_csv = gdir / "events.csv"
    wars_csv = gdir / "wars.csv"
    local_db = gdir / "equal.db"
    shutil.copyfile(job["db_path"], local_db)

    cmd = [
        job["binary"],
        "--db", str(local_db),
        "--text-db", "",
        "--logs", "",
        "--scripts", job["lua_root"],
        "--map", job["map"],
        "--size", "WORLDSIZE_SMALL",
        "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE",
        "--players", "6",
        "--turns", str(job["turns"]),
        "--seed", str(job["seed"]),
        "--summary", str(sum_csv),
        "--events", str(ev_csv),
        "--wars", str(wars_csv),
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env["CIV5_FULL_CONTROL_MASK"] = str(job["fc_mask"])
    env["CIV5_FC_WEIGHTS"] = job["seat0_model"]
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = str(job["temp"])
    if job.get("opp_model"):
        env["CIV5_FC_OPP_WEIGHTS"] = job["opp_model"]
        env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"
    if job.get("opp_handicap") and job["opp_handicap"] != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = job["opp_handicap"]
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"

    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    dt = time.monotonic() - t0
    out = p.stdout + "\n" + p.stderr

    vt_map = {0: "TIME", 1: "SPACE", 2: "DOM", 3: "CULT", 4: "DIPLO"}
    winner_seat = -1
    vic_type = "CUTOFF"
    m_v = re.search(r"game over on turn\s+\d+:\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)", out, re.I)
    if m_v:
        winner_seat = int(m_v.group(1))
        vic_type = vt_map.get(int(m_v.group(2)), f"VT_{m_v.group(2)}")

    rows_by_t: Dict[int, List[Dict[str, str]]] = {}
    s0_rows: List[Dict[str, str]] = []
    if sum_csv.is_file():
        with open(sum_csv, "r", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                t = int(float(r.get("turn", 0) or 0))
                rows_by_t.setdefault(t, []).append(r)
                if int(float(r.get("player", -1) or -1)) == 0:
                    s0_rows.append(r)

    summary_valid = bool(rows_by_t and s0_rows)
    end_t = max(rows_by_t.keys()) if rows_by_t else 0
    s0_200 = next((r for r in s0_rows if int(float(r.get("turn", 0) or 0)) == 200), None)
    alive_t200 = (s0_200 is not None and int(float(s0_200.get("cities", 0) or 0)) > 0)
    s0_end = s0_rows[-1] if s0_rows else {}

    # Compute zero-wonder VTS rank of Seat 0
    vts_rank = 6
    if end_t in rows_by_t:
        lr = rows_by_t[end_t]
        def _fv(r: Dict[str, str], k: str) -> float:
            try:
                return float(r.get(k, 0) or 0)
            except Exception:
                return 0.0
        ts = max(1e-6, sum(max(0.0, _fv(r, "science")) for r in lr))
        tc = max(1e-6, sum(max(0.0, _fv(r, "cities")) for r in lr))
        tm = max(1e-6, sum(max(0.0, _fv(r, "military_might")) for r in lr))
        tp = max(1e-6, sum(max(0.0, _fv(r, "production")) for r in lr))
        tpop = max(1e-6, sum(max(0.0, _fv(r, "population")) for r in lr))
        tt = max(1e-6, sum(max(0.0, _fv(r, "techs")) for r in lr))
        scored = []
        for r in lr:
            pid = int(_fv(r, "player"))
            al = int(_fv(r, "alive")) == 1 and _fv(r, "cities") > 0
            vv = -1.0 if not al else (
                0.24 * _fv(r, "science") / ts + 0.18 * _fv(r, "cities") / tc +
                0.18 * _fv(r, "military_might") / tm + 0.15 * _fv(r, "production") / tp +
                0.15 * _fv(r, "population") / tpop + 0.10 * _fv(r, "techs") / tt
            )
            scored.append((vv, pid))
        scored.sort(reverse=True)
        for rk, (vv, pid) in enumerate(scored, start=1):
            if pid == 0:
                vts_rank = 6 if vv < 0 else rk
                break

    caps_by_s0 = lost_by_s0 = s0_wars = 0
    if ev_csv.is_file():
        for ln in ev_csv.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
            parts = ln.split(",")
            if len(parts) < 5:
                continue
            a = int(parts[2]) if parts[2].lstrip("-").isdigit() else -1
            b = int(parts[4]) if parts[4].lstrip("-").isdigit() else -1
            if parts[1] == "capture":
                if a == 0: caps_by_s0 += 1
                if b == 0: lost_by_s0 += 1
            elif parts[1] == "war" and ln.endswith(",declared") and (a == 0 or b == 0) and 0 <= a < 6 and 0 <= b < 6:
                s0_wars += 1

    local_db.unlink(missing_ok=True)
    return {
        "kind": job["kind"],
        "seed": job["seed"],
        "rc": p.returncode,
        "summary_valid": summary_valid,
        "dt_s": round(dt, 1),
        "end_turn": end_t,
        "winner_seat": winner_seat,
        "vic_type": vic_type,
        "s0_win": (winner_seat == 0),
        "s0_nt_win": (winner_seat == 0 and vic_type != "TIME"),
        "s0_vts_rk1": (vts_rank == 1),
        "s0_vts_rank": vts_rank,
        "alive_t200": alive_t200,
        "t200_c": int(float(s0_200.get("cities", 0) or 0)) if s0_200 else 0,
        "t200_sci": int(float(s0_200.get("science", 0) or 0)) if s0_200 else 0,
        "t200_wnd": int(float(s0_200.get("wonders", 0) or 0)) if s0_200 else 0,
        "caps_by_s0": caps_by_s0,
        "lost_by_s0": lost_by_s0,
        "s0_wars": s0_wars,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--cand", required=True, help="Candidate .cvfc checkpoint")
    ap.add_argument("--anchor", required=True, help="Earlier league anchor .cvfc checkpoint")
    ap.add_argument("--db-path", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--seed-start", type=int, default=750001)
    ap.add_argument("--n-seeds", type=int, default=12)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--work-dir", default="/tmp/fc_fishtest_gate")
    ap.add_argument("--out-json", default="/tmp/fc_fishtest_gate.json")
    args = ap.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    jobs: List[Dict[str, Any]] = []
    for i, s in enumerate(seeds):
        mp = MAPS[i % len(MAPS)]
        # 1. H2H Cand (Seat 0) vs 5x Anchor (Seats 1..5)
        jobs.append(dict(kind="h2h_cand_s0", seed=s, map=mp, fc_mask=63, seat0_model=args.cand, opp_model=args.anchor, temp=0.0, opp_handicap="HANDICAP_PRINCE", binary=args.binary, db_path=args.db_path, lua_root=args.lua_root, turns=args.turns, work_dir=args.work_dir))
        # 2. H2H Swapped: Anchor (Seat 0) vs 5x Cand (Seats 1..5)
        jobs.append(dict(kind="h2h_anc_s0", seed=s, map=mp, fc_mask=63, seat0_model=args.anchor, opp_model=args.cand, temp=0.0, opp_handicap="HANDICAP_PRINCE", binary=args.binary, db_path=args.db_path, lua_root=args.lua_root, turns=args.turns, work_dir=args.work_dir))
        # 3. Fair Prince CP Grounding
        jobs.append(dict(kind="cp_fp", seed=s, map=mp, fc_mask=1, seat0_model=args.cand, opp_model="", temp=0.0, opp_handicap="HANDICAP_PRINCE", binary=args.binary, db_path=args.db_path, lua_root=args.lua_root, turns=args.turns, work_dir=args.work_dir))
        # 4. King CP Grounding
        jobs.append(dict(kind="cp_king", seed=s, map=mp, fc_mask=1, seat0_model=args.cand, opp_model="", temp=0.0, opp_handicap="HANDICAP_KING", binary=args.binary, db_path=args.db_path, lua_root=args.lua_root, turns=args.turns, work_dir=args.work_dir))

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        results = list(ex.map(run_match, jobs))
    wall_s = time.monotonic() - t0

    print(f"\n=== FISHTEST HEAD-TO-HEAD NEURAL ELO & FAIL-FAST GATE ({len(results)} games in {wall_s:.1f}s) ===")
    summary: Dict[str, Any] = {}
    for kind in ("h2h_cand_s0", "h2h_anc_s0", "cp_fp", "cp_king"):
        rs = [r for r in results if r["kind"] == kind and r["rc"] == 0 and r.get("summary_valid", False)]
        n = max(1, len(rs))
        w = sum(r["s0_win"] for r in rs)
        nt = sum(r["s0_nt_win"] for r in rs)
        rk1 = sum(r["s0_vts_rk1"] for r in rs)
        avg_rk = statistics.mean(r["s0_vts_rank"] for r in rs) if rs else 6.0
        rs_t200 = [r for r in rs if r.get("alive_t200", False)]
        c200 = statistics.mean(r["t200_c"] for r in rs_t200) if rs_t200 else 0.0
        s200 = statistics.mean(r["t200_sci"] for r in rs_t200) if rs_t200 else 0.0
        w200 = statistics.mean(r["t200_wnd"] for r in rs_t200) if rs_t200 else 0.0
        caps = sum(r["caps_by_s0"] for r in rs)
        lost = sum(r["lost_by_s0"] for r in rs)
        wars = statistics.mean(r["s0_wars"] for r in rs) if rs else 0.0
        summary[kind] = dict(n=len(rs), alive_t200=len(rs_t200), off_win=w, nt_win=nt, vts_rk1=rk1, avg_rk=round(avg_rk, 2), c200=round(c200, 2), s200=round(s200, 1), w200=round(w200, 2), caps=caps, lost=lost, wars=round(wars, 2))
        print(f"  {kind:12s} (N={len(rs):2d}, a200={len(rs_t200):2d}): off_win={w}/{len(rs)} ({100*w/n:4.1f}%) nt={nt} vts_rk1={rk1}/{len(rs)} ({100*rk1/n:4.1f}%) avg_rk={avg_rk:.2f} | T200(c={c200:.2f}, sci={s200:.1f}, wnd={w200:.2f}) | cap/lost={caps}/{lost} s0_wars={wars:.2f}/g")

    # Strict Paired Head-to-Head Scoring: require complete (cand_s0, anc_s0) pairs per seed!
    c_by_s = {r["seed"]: r for r in results if r["kind"] == "h2h_cand_s0" and r["rc"] == 0 and r.get("summary_valid", False)}
    a_by_s = {r["seed"]: r for r in results if r["kind"] == "h2h_anc_s0" and r["rc"] == 0 and r.get("summary_valid", False)}
    common_seeds = sorted(set(c_by_s.keys()) & set(a_by_s.keys()))
    pair_w = pair_l = pair_d = 0
    for s in common_seeds:
        cr, ar = c_by_s[s], a_by_s[s]
        c_key = (1 if cr["s0_win"] else 0, -cr["s0_vts_rank"])
        a_key = (1 if ar["s0_win"] else 0, -ar["s0_vts_rank"])
        if c_key > a_key:
            pair_w += 1
        elif c_key < a_key:
            pair_l += 1
        else:
            pair_d += 1
    p_h2h = (pair_w + 0.5 * pair_d + 0.5) / max(1.0, len(common_seeds) + 1.0)
    elo_delta = 400.0 * math.log10(p_h2h / max(1e-6, 1.0 - p_h2h))
    c_avg = summary["h2h_cand_s0"]["avg_rk"]
    a_avg = summary["h2h_anc_s0"]["avg_rk"]
    print(f"\n  PAIRED H2H NEURAL ELO ({len(common_seeds)}/{args.n_seeds} pairs): W/L/D = {pair_w}/{pair_l}/{pair_d} | avg_rank {c_avg:.2f} vs {a_avg:.2f} -> est {elo_delta:+.0f} Elo")

    # Fail-Fast Red Flags (including King CP regression & incomplete pairs)
    flags = []
    if len(common_seeds) < max(4, args.n_seeds // 2):
        flags.append("INCOMPLETE_H2H_PAIRS")
    if elo_delta < -35.0 or (c_avg > a_avg + 0.25 and pair_w <= pair_l):
        flags.append("H2H_ELO_REGRESSION")
    if summary["h2h_cand_s0"]["wars"] < 0.15 and summary["h2h_cand_s0"]["nt_win"] == 0:
        flags.append("PASSIVE_MIRROR_COLLUSION")
    if summary["cp_fp"]["s200"] < 140.0 and summary["cp_fp"]["vts_rk1"] < 2:
        flags.append("CP_FP_REGRESSION")
    if summary["cp_king"]["alive_t200"] < max(2, args.n_seeds // 4) and summary["cp_king"]["off_win"] == 0:
        flags.append("CP_KING_COLLAPSE")
    verdict = "PASS" if not flags else f"FAIL_FAST({','.join(flags)})"
    print(f"  VERDICT: {verdict}")

    Path(args.out_json).write_text(json.dumps({"summary": summary, "paired_wld": [pair_w, pair_l, pair_d], "elo_delta": round(elo_delta, 1), "verdict": verdict, "results": results}, indent=2))
    return 0 if not flags else 2


if __name__ == "__main__":
    raise SystemExit(main())
