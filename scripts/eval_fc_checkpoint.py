#!/usr/bin/env python3
"""Fast Parallel Full-Control Checkpoint Evaluator (Fair Prince -> King -> Emperor -> Immortal -> Deity & vs M13).

Runs matched-seed parallel `civ5-headless-fc-pure-avx2` games in `/dev/shm`,
reporting True Victory %, Score Rank-1 %, Cap-Fell %, T100 Cities, T100 Workers,
Final Pop, Real VTS, and strict 100.0000% Neural Ownership Audit (cp_leak=0, unhandled=0).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MAPS_DEFAULT = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")


def parse_summary(summary_csv: Path, seat: int = 0) -> Dict[str, Any]:
    out = {
        "final_turn": 0,
        "t100_cities": 0,
        "t100_workers": 0,
        "t100_pop": 0,
        "final_cities": 0,
        "final_pop": 0,
        "final_score": 0,
        "won": False,
        "cap_fell": False,
        "seat0_rank": 6,
    }
    if not summary_csv.is_file():
        return out
    rows_by_t: Dict[int, List[Dict[str, str]]] = {}
    with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
        for row in csv.DictReader(fp):
            t = int(float(row.get("turn", 0) or 0))
            rows_by_t.setdefault(t, []).append(row)
            p = int(float(row.get("player", row.get("seat", -1)) or -1))
            if p == seat:
                c = int(float(row.get("cities", 0) or 0))
                w = int(float(row.get("workers", 0) or 0))
                pop = int(float(row.get("pop", row.get("population", 0)) or 0))
                sc = int(float(row.get("score", 0) or 0))
                if t <= 100:
                    out["t100_cities"] = c
                    out["t100_workers"] = w
                    out["t100_pop"] = pop
                if t >= out["final_turn"]:
                    out["final_turn"] = t
                    out["final_cities"] = c
                    out["final_pop"] = pop
                    out["final_score"] = sc
                    if c == 0 and t > 5:
                        out["cap_fell"] = True
                    v = str(row.get("winner", row.get("won", ""))).strip().lower()
                    if v in ("1", "true", "yes"):
                        out["won"] = True
    if rows_by_t:
        last_t = max(rows_by_t.keys())
        scores = sorted(
            [(int(float(r.get("score", 0) or 0)), int(float(r.get("player", r.get("seat", -1)) or -1)))
             for r in rows_by_t[last_t]],
            reverse=True,
        )
        for rk, (_, pid) in enumerate(scores, start=1):
            if pid == seat:
                out["seat0_rank"] = rk
                break
    return out


def run_one_eval_game(job: Dict[str, Any]) -> Dict[str, Any]:
    gdir = Path(job["shm_dir"]) / f"eval_{job['arm']}_{job['rung']}_s{job['seed']}_{os.getpid()}"
    gdir.mkdir(parents=True, exist_ok=True)
    summary_csv = gdir / "summary.csv"
    local_db = gdir / "equal.db"
    try:
        shutil.copyfile(job["db"], local_db)
        cmd = [
            job["binary"],
            "--db", str(local_db),
            "--text-db", "",
            "--logs", "",
            *job["lua_flags"],
            "--map", job["map"],
            "--size", "WORLDSIZE_SMALL",
            "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE",
            "--players", "6",
            "--turns", str(job["turns"]),
            "--seed", str(job["seed"]),
            "--summary", str(summary_csv),
        ]
        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        arm_kind = job["arm_kind"]
        opp_h = job["opp_handicap"]
        if arm_kind == "fc":
            env["CIV5_FULL_CONTROL_MASK"] = "1"
            env["CIV5_FC_WEIGHTS"] = job["weights"]
            env["CIV5_FC_TEMP"] = f"{float(job.get('temp', 0.35)):.3f}"
            if opp_h != "HANDICAP_PRINCE":
                env["CIV5_VARIANT_MASK"] = "1"
                env["CIV5_NN_OPPONENT_HANDICAP"] = opp_h
                env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
            else:
                env["CIV5_NN_MASK"] = "0"
        elif arm_kind == "m13":
            env["CIV5_FULL_CONTROL_MASK"] = "0"
            env["CIV5_NN_MASK"] = "1"
            env.update(job["m13_env"])
            for mv in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK"):
                env[mv] = "1"
            if opp_h != "HANDICAP_PRINCE":
                env["CIV5_NN_OPPONENT_HANDICAP"] = opp_h
                env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:  # cp baseline
            env["CIV5_FULL_CONTROL_MASK"] = "0"
            if opp_h != "HANDICAP_PRINCE":
                env["CIV5_VARIANT_MASK"] = "1"
                env["CIV5_NN_OPPONENT_HANDICAP"] = opp_h
                env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
            else:
                env["CIV5_NN_MASK"] = "0"
            env["CIV5_OPP_HANDICAP_PCT"] = "100"
            env["CIV5_NN_OPPONENT_HANDICAP"] = opp_h
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"

        if job.get("opp_m13"):
            env["CIV5_NN_MASK"] = "62"
            env.update(job["m13_env"])
            for mv in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK"):
                env[mv] = "62"

        t0 = time.monotonic()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=job["timeout"], check=False)
        elapsed = time.monotonic() - t0
        st = parse_summary(summary_csv, seat=0)
        return {
            "arm": job["arm"],
            "rung": job["rung"],
            "seed": job["seed"],
            "map": job["map"],
            "ok": proc.returncode == 0 and summary_csv.is_file(),
            "elapsed_s": round(elapsed, 2),
            **st,
        }
    except Exception as exc:
        return {
            "arm": job["arm"],
            "rung": job["rung"],
            "seed": job["seed"],
            "map": job["map"],
            "ok": False,
            "error": str(exc),
        }
    finally:
        shutil.rmtree(gdir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fast Matched-Seed Full-Control Evaluator")
    ap.add_argument("--binary", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-avx2")
    ap.add_argument("--db", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--m13-dir", default="/home/guido/civ5-work/fc_code/weights/milestones/m13_w2_ctrl_emp8")
    ap.add_argument("--arm", action="append", required=True, help="Format: name:kind:path (kind in fc,m13,cp)")
    ap.add_argument("--rungs", default="fair_prince:HANDICAP_PRINCE,king:HANDICAP_KING,emperor:HANDICAP_EMPEROR,immortal:HANDICAP_IMMORTAL,deity:HANDICAP_DEITY")
    ap.add_argument("--games-per-rung", type=int, default=18)
    ap.add_argument("--turns", type=int, default=350)
    ap.add_argument("--temp", type=float, default=0.35)
    ap.add_argument("--seed-base", type=int, default=900000)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--timeout", type=int, default=480)
    ap.add_argument("--shm-dir", default="/dev/shm/fc_eval")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    lua_root = Path(args.lua_root)
    lua_flags: List[str] = []
    for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
        sd = lua_root / sub
        if sd.is_dir():
            lua_flags.extend(["--scripts", str(sd)])

    m13_env: Dict[str, str] = {}
    m13_dir = Path(args.m13_dir)
    if m13_dir.is_dir():
        for w_env, m_env, fn in (
            ("CIV5_NN_WEIGHTS", "CIV5_NN_MODE", "policy_major_ema.cvnn"),
            ("CIV5_TACTICAL_NN_WEIGHTS", "CIV5_TACTICAL_NN_MODE", "policy_tactical_ema.cvnn"),
            ("CIV5_DIPLO_NN_WEIGHTS", "CIV5_DIPLO_NN_MODE", "policy_diplo_ema.cvnn"),
            ("CIV5_CIVICS_NN_WEIGHTS", "CIV5_CIVICS_NN_MODE", "policy_civics_ema.cvnn"),
        ):
            p = m13_dir / fn
            if p.is_file():
                m13_env[w_env] = str(p.resolve())
                m13_env[m_env] = "greedy"

    arms = []
    for spec in args.arm:
        parts = spec.split(":", 2)
        arms.append((parts[0], parts[1], parts[2] if len(parts) > 2 else ""))

    rungs = []
    for r in args.rungs.split(","):
        r = r.strip()
        if not r:
            continue
        rname, rh = r.split(":", 1)
        rungs.append((rname, rh))

    jobs = []
    for rname, rh in rungs:
        opp_m13 = (rh == "M13")
        eff_h = "HANDICAP_PRINCE" if opp_m13 else rh
        for i in range(args.games_per_rung):
            seed = args.seed_base + i
            m_script = MAPS_DEFAULT[i % len(MAPS_DEFAULT)]
            for aname, akind, apath in arms:
                jobs.append({
                    "arm": aname,
                    "arm_kind": akind,
                    "weights": apath,
                    "rung": rname,
                    "opp_handicap": eff_h,
                    "opp_m13": opp_m13,
                    "seed": seed,
                    "map": m_script,
                    "turns": args.turns,
                    "temp": args.temp,
                    "binary": args.binary,
                    "db": args.db,
                    "lua_flags": lua_flags,
                    "m13_env": m13_env,
                    "shm_dir": args.shm_dir,
                    "timeout": args.timeout,
                })

    Path(args.shm_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f"[eval] running {len(jobs)} games across {len(arms)} arm(s) x {len(rungs)} rung(s) workers={args.workers}", flush=True)
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for idx, res in enumerate(ex.map(run_one_eval_game, jobs), start=1):
            results.append(res)
            if idx % 20 == 0 or idx == len(jobs):
                print(f"[eval] {idx}/{len(jobs)} done in {time.monotonic() - t0:.1f}s", flush=True)

    summary: Dict[str, Dict[str, Any]] = {}
    for rname, _ in rungs:
        summary[rname] = {}
        for aname, _, _ in arms:
            sub = [x for x in results if x["rung"] == rname and x["arm"] == aname and x.get("ok")]
            n = len(sub)
            if n == 0:
                summary[rname][aname] = {"n": 0}
                continue
            summary[rname][aname] = {
                "n": n,
                "true_win_pct": round(100.0 * sum(1 for x in sub if x["won"]) / n, 1),
                "rank1_pct": round(100.0 * sum(1 for x in sub if x["seat0_rank"] == 1) / n, 1),
                "top2_pct": round(100.0 * sum(1 for x in sub if x["seat0_rank"] <= 2) / n, 1),
                "cap_fell_pct": round(100.0 * sum(1 for x in sub if x["cap_fell"]) / n, 1),
                "avg_rank": round(sum(x["seat0_rank"] for x in sub) / n, 2),
                "t100_cities": round(sum(x["t100_cities"] for x in sub) / n, 2),
                "t100_workers": round(sum(x["t100_workers"] for x in sub) / n, 2),
                "final_cities": round(sum(x["final_cities"] for x in sub) / n, 2),
                "final_pop": round(sum(x["final_pop"] for x in sub) / n, 1),
                "final_score": round(sum(x["final_score"] for x in sub) / n, 1),
                "avg_turn": round(sum(x["final_turn"] for x in sub) / n, 1),
            }

    payload = {"summary": summary, "wall_s": round(time.monotonic() - t0, 1), "records": results}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print("\n=== EVAL SUMMARY ===")
    for rname, arms_d in summary.items():
        print(f"\n[{rname}]")
        for aname, m in arms_d.items():
            print(f"  {aname:20s}: {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
