#!/usr/bin/env python3
"""Scientific-Rigor Complete-Game (360T) Matched Evaluation Suite.

Runs matched complete-game (360T) evaluations on fresh untouched validation seeds
(default: 720001..720018; sealed 900001..900036 ONLY when --sealed is explicitly passed),
separating:
  - Engineering effect: u60(v13) vs u60(v15)
  - Pure RL learning effect: u60(v15) vs v15_uXX(v15)

Outputs raw complete-game tables with 95% Wilson CIs:
  checkpoint | engine | seeds | difficulty | alive_T200 | alive_end |
  official_win% (non-time / time) | rival_win% | median_end_turn |
  t100_c | t200_c | t200_sci | vts_rank1% | cp_leak | s0_dows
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
from typing import Any, Dict, List, Tuple


MAPS = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
DIFF_MAP = {
    "FP": ("HANDICAP_PRINCE", 100),
    "KING": ("HANDICAP_KING", 100),
    "EMP": ("HANDICAP_EMPEROR", 100),
    "IMM": ("HANDICAP_IMMORTAL", 100),
    "DEITY": ("HANDICAP_DEITY", 100),
}


def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def compute_zero_wonder_vts_ranks(last_rows: List[Dict[str, str]]) -> Dict[int, int]:
    """Unified Zero-Wonder Real-Empire VTS share ranker (100% identical to Training VTS — P0-6 Fix!)."""
    def _fv(r: Dict[str, str], *keys: str) -> float:
        for k in keys:
            if k in r and r[k] not in (None, ""):
                try:
                    return float(r[k])
                except Exception:
                    pass
        return 0.0

    tot_sci = max(1e-6, sum(max(0.0, _fv(r, "science")) for r in last_rows))
    tot_cit = max(1e-6, sum(max(0.0, _fv(r, "cities")) for r in last_rows))
    tot_mil = max(1e-6, sum(max(0.0, _fv(r, "military_might", "might")) for r in last_rows))
    tot_prd = max(1e-6, sum(max(0.0, _fv(r, "production")) for r in last_rows))
    tot_pop = max(1e-6, sum(max(0.0, _fv(r, "population", "pop")) for r in last_rows))
    tot_tec = max(1e-6, sum(max(0.0, _fv(r, "techs")) for r in last_rows))

    scored = []
    for r in last_rows:
        pid = int(_fv(r, "player", "seat"))
        c_i = max(0.0, _fv(r, "cities"))
        al_raw = r.get("alive", None)
        is_alive = (c_i > 0.0) and (al_raw in (None, "") or int(float(al_raw)) == 1)
        if not is_alive:
            vv = -1.0
        else:
            vv = (
                0.24 * (max(0.0, _fv(r, "science")) / tot_sci)
                + 0.18 * (c_i / tot_cit)
                + 0.18 * (max(0.0, _fv(r, "military_might", "might")) / tot_mil)
                + 0.15 * (max(0.0, _fv(r, "production")) / tot_prd)
                + 0.15 * (max(0.0, _fv(r, "population", "pop")) / tot_pop)
                + 0.10 * (max(0.0, _fv(r, "techs")) / tot_tec)
            )
        scored.append((vv, pid))
    scored.sort(reverse=True)
    return {pid: (6 if vv < 0.0 else rk) for rk, (vv, pid) in enumerate(scored, start=1)}


def run_single_game(job: Dict[str, Any]) -> Dict[str, Any]:
    gdir = Path(job["work_dir"]) / f"{job['tag']}_{job['diff']}_{job['seed']}"
    gdir.mkdir(parents=True, exist_ok=True)
    sum_csv = gdir / "summary.csv"
    ev_csv = gdir / "events.csv"
    wars_csv = gdir / "wars.csv"
    local_db = gdir / "equal.db"
    shutil.copyfile(job["db_path"], local_db)

    hcap, hpct = DIFF_MAP[job["diff"]]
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
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    env["CIV5_FC_WEIGHTS"] = job["model"]
    env["CIV5_FC_FEAT_SCHEMA"] = str(job.get("feat_schema", 2))
    env["CIV5_FC_TEMP"] = "0.0"
    if job.get("record_fct1"):
        env["CIV5_FC_FCT1_PATH"] = str(gdir / "g.fct1")
        env["CIV5_FC_AUDIT_PATH"] = str(gdir / "audit.json")
    if hcap != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = hcap
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(hpct)
    else:
        env["CIV5_NN_MASK"] = "0"

    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=job["timeout"])
        rc = p.returncode
        out = p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired:
        rc = -9
        out = "TIMEOUT"
    dt = time.monotonic() - t0

    m_own = re.search(r"neural_ownership_pct=([0-9.]+)%.*cp_leak=(\d+).*unhandled=(\d+)", out)
    own_pct = float(m_own.group(1)) if m_own else 0.0
    cp_leak = int(m_own.group(2)) if m_own else -1
    unhandled = int(m_own.group(3)) if m_own else -1

    # Detect official victory from stdout (`game over on turn T: winning team W, victory type V`) or events.csv
    vt_map = {0: "TIME", 1: "SPACE", 2: "DOM", 3: "CULT", 4: "DIPLO"}
    vic_type = "CUTOFF"
    winner_seat = -1
    m_v = re.search(r"game over on turn\s+\d+:\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)", out, re.I)
    if m_v:
        winner_seat = int(m_v.group(1))
        vic_type = vt_map.get(int(m_v.group(2)), f"VT_{m_v.group(2)}")

    rows_by_turn: Dict[int, List[Dict[str, str]]] = {}
    s0_rows: List[Dict[str, str]] = []
    if sum_csv.is_file():
        with open(sum_csv, "r", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                t = int(float(row.get("turn", 0) or 0))
                rows_by_turn.setdefault(t, []).append(row)
                if int(float(row.get("player", -1) or -1)) == 0:
                    s0_rows.append(row)

    end_turn = max(rows_by_turn.keys()) if rows_by_turn else 0
    s0_t100 = next((r for r in s0_rows if int(float(r.get("turn", 0) or 0)) == 100), None)
    s0_t200 = next((r for r in s0_rows if int(float(r.get("turn", 0) or 0)) == 200), None)
    s0_end = s0_rows[-1] if s0_rows else None

    reached_t200 = (s0_t200 is not None)
    alive_end = int(float(s0_end.get("alive", 0) or 0)) == 1 if s0_end else False
    alive_t200_strict = (int(float(s0_t200.get("alive", 0) or 0)) == 1) if reached_t200 else False
    ended_pre_t200_alive = (not reached_t200) and alive_end
    # Distinguish pre-T200 game endings (e.g. T194 rival Diplo win while Seat 0 is alive!) from pre-T200 eliminations!
    alive_t200 = alive_t200_strict or ended_pre_t200_alive
    t100_c = int(float(s0_t100.get("cities", 0) or 0)) if s0_t100 else 0
    s0_200_or_end = s0_t200 if reached_t200 else s0_end
    t200_c = int(float(s0_200_or_end.get("cities", 0) or 0)) if s0_200_or_end else 0
    t200_sci = int(float(s0_200_or_end.get("science", 0) or 0)) if s0_200_or_end else 0
    t200_wnd = int(float(s0_200_or_end.get("wonders", 0) or 0)) if s0_200_or_end else 0
    end_wnd = int(float(s0_end.get("wonders", 0) or 0)) if s0_end else 0

    # Parse events.csv for official victory / s0 DoWs / eliminations
    s0_dows = 0
    if ev_csv.is_file():
        for ln in ev_csv.read_text(encoding="utf-8", errors="replace").splitlines():
            if ",war,0," in ln and ln.endswith(",declared"):
                s0_dows += 1
            parts = ln.split(",")
            if len(parts) >= 4 and parts[1] == "victory":
                winner_seat = int(parts[2])
                m_vid = re.search(r"victory_id=(-?\d+)", ln)
                if m_vid:
                    vic_type = vt_map.get(int(m_vid.group(1)), f"VT_{m_vid.group(1)}")
                else:
                    vic_type = parts[-1].strip().upper() or "OFFICIAL"

    # Also check summary.csv winner column & Time victory at turn == 330/360
    if winner_seat < 0 and end_turn in rows_by_turn:
        for r in rows_by_turn[end_turn]:
            if str(r.get("winner", r.get("won", ""))).strip().lower() in ("1", "true", "yes"):
                winner_seat = int(float(r.get("player", -1) or -1))
                vic_type = "TIME" if end_turn >= 330 else "OFFICIAL"
                break

    # Compute unified zero-wonder VTS share rank at end_turn (100% identical to Training VTS!)
    vts_rank = 6
    if end_turn in rows_by_turn:
        rk_map = compute_zero_wonder_vts_ranks(rows_by_turn[end_turn])
        vts_rank = rk_map.get(0, 6)

    official_win = (winner_seat == 0)
    time_win = official_win and ("TIME" in vic_type)
    non_time_win = official_win and (not time_win)
    rival_win = (winner_seat > 0)

    if not job["keep_artifacts"]:
        shutil.rmtree(gdir, ignore_errors=True)
    else:
        local_db.unlink(missing_ok=True)

    return {
        "tag": job["tag"],
        "diff": job["diff"],
        "seed": job["seed"],
        "map": job["map"],
        "rc": rc,
        "dt_s": round(dt, 1),
        "end_turn": end_turn,
        "reached_t200": reached_t200,
        "alive_t200_strict": alive_t200_strict,
        "ended_pre_t200_alive": ended_pre_t200_alive,
        "alive_t200": alive_t200,
        "alive_end": alive_end,
        "winner_seat": winner_seat,
        "vic_type": vic_type,
        "official_win": official_win,
        "non_time_win": non_time_win,
        "time_win": time_win,
        "rival_win": rival_win,
        "t100_c": t100_c,
        "t200_c": t200_c,
        "t200_sci": t200_sci,
        "t200_wnd": t200_wnd,
        "end_wnd": end_wnd,
        "vts_rank": vts_rank,
        "own_pct": own_pct,
        "cp_leak": cp_leak,
        "unhandled": unhandled,
        "s0_dows": s0_dows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--engine", default="v15")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db-path", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--diffs", default="FP,KING,EMP,DEITY")
    ap.add_argument("--seed-start", type=int, default=720001)
    ap.add_argument("--seed-count", type=int, default=18)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--workers", type=int, default=72)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--work-dir", default="/tmp/fc_eval_360t")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--feat-schema", type=int, default=2)
    ap.add_argument("--keep-artifacts", action="store_true")
    ap.add_argument("--record-fct1", action="store_true", help="Record g.fct1 + audit.json for exact Science-Funnel & Nuance diagnostics")
    ap.add_argument("--sealed", action="store_true", help="Explicitly required to touch 900001..900036")
    args = ap.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
    if any(900001 <= s <= 900036 for s in seeds) and not args.sealed:
        raise SystemExit("REFUSING to touch sealed seeds 900001..900036 without --sealed!")

    diffs = [d.strip().upper() for d in args.diffs.split(",") if d.strip()]
    jobs = []
    for diff in diffs:
        for i, s in enumerate(seeds):
            jobs.append({
                "tag": args.tag,
                "diff": diff,
                "seed": s,
                "map": MAPS[i % len(MAPS)],
                "binary": args.binary,
                "model": args.model,
                "db_path": args.db_path,
                "lua_root": args.lua_root,
                "turns": args.turns,
                "timeout": args.timeout,
                "work_dir": args.work_dir,
                "feat_schema": args.feat_schema,
                "keep_artifacts": args.keep_artifacts,
                "record_fct1": args.record_fct1,
            })

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        results = list(ex.map(run_single_game, jobs))
    wall_s = time.monotonic() - t0

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"args": vars(args), "wall_s": round(wall_s, 1), "results": results}, indent=2))

    seed_rng = f"{seeds[0]}..{seeds[-1]}"
    print(f"\nDONE {len(results)} complete {args.turns}T games in {wall_s:.1f}s")
    print("| checkpoint | engine | seeds | diff | alive_T200 (preT200_end) | alive_end | official_win% (95% CI) | non_time / time | rival_win% | med_end_T | t100_c | t200_c | t200_sci | t200_wnd | vts_rk1% | leaks | dows |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for diff in diffs:
        rs = [r for r in results if r["diff"] == diff and r["rc"] == 0]
        n = len(rs)
        if n == 0:
            continue
        at200_strict = sum(r["alive_t200_strict"] for r in rs)
        n_early_alive = sum(r["ended_pre_t200_alive"] for r in rs)
        at200 = sum(r["alive_t200"] for r in rs)
        aend = sum(r["alive_end"] for r in rs)
        ow = sum(r["official_win"] for r in rs)
        ntw = sum(r["non_time_win"] for r in rs)
        tw = sum(r["time_win"] for r in rs)
        rw = sum(r["rival_win"] for r in rs)
        v1 = sum(r["vts_rank"] == 1 for r in rs)
        lo, hi = wilson_ci_95(ow, n)
        med_t = statistics.median(r["end_turn"] for r in rs)
        mt100 = statistics.mean(r["t100_c"] for r in rs)
        mt200 = statistics.mean(r["t200_c"] for r in rs)
        msci = statistics.mean(r["t200_sci"] for r in rs)
        mwnd = statistics.mean(r["t200_wnd"] for r in rs)
        leaks = sum(max(0, r["cp_leak"]) for r in rs)
        mdow = statistics.mean(r["s0_dows"] for r in rs)
        t200_str = f"{at200}/{n} ({100*at200/n:.1f}%)" + (f" [+{n_early_alive}<T200]" if n_early_alive > 0 else "")
        print(
            f"| {args.tag} | {args.engine} | {seed_rng} | {diff} | {t200_str} | "
            f"{aend}/{n} ({100*aend/n:.1f}%) | {ow}/{n} {100*ow/n:.1f}% [{100*lo:.1f},{100*hi:.1f}] | "
            f"{ntw}/{tw} | {100*rw/n:.1f}% | {med_t:.0f} | {mt100:.2f} | {mt200:.2f} | {msci:.1f} | {mwnd:.2f} | "
            f"{100*v1/n:.1f}% | {leaks} | {mdow:.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
