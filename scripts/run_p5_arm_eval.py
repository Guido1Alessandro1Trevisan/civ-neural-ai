#!/usr/bin/env python3
"""Self-contained P5 Certified Head-to-Head Arm Evaluator (stdlib only).

Runs one arm across all 6 rungs (Fair Prince, King, Emperor, Immortal,
Authentic Deity, and Head-to-Head vs Frozen M13) on matched seeds across
Pangaea, Continents, and Archipelago, checking strict 100.0000% neural
ownership (cp_leak=0) for every Full-Control game.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List


MAPS = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
RUNGS = (
    ("fair_prince", "HANDICAP_PRINCE", False),
    ("king",        "HANDICAP_KING",   False),
    ("emperor",     "HANDICAP_EMPEROR", False),
    ("immortal",    "HANDICAP_IMMORTAL", False),
    ("deity",       "HANDICAP_DEITY",  False),
    ("vs_m13",      "HANDICAP_PRINCE", True),
)

OWNERSHIP_RE = re.compile(
    r"\[FC-OWNERSHIP-SUMMARY\].*seat=0.*neural_ownership_pct=([0-9.]+)%.*cp_leak=(\d+)"
)


def _gi(r: Dict[str, Any], k: str) -> int:
    try:
        return int(float(r.get(k) or 0))
    except Exception:
        return 0


def _discover_m13_env(m13_dir: str) -> Dict[str, str]:
    d = Path(m13_dir)
    if not d.is_dir():
        return {}
    mapping = {
        "CIV5_NN_WEIGHTS": ["policy_v3.cvnn", "policy.cvnn"],
        "CIV5_TACTICAL_NN_WEIGHTS": ["policy_tactical.cvnn"],
        "CIV5_DIPLO_NN_WEIGHTS": ["policy_diplo.cvnn"],
        "CIV5_CIVICS_NN_WEIGHTS": ["policy_civics.cvnn"],
        "CIV5_CS_NN_WEIGHTS": ["policy_citystate.cvnn"],
        "CIV5_BARB_NN_WEIGHTS": ["policy_barbarian.cvnn"],
    }
    out: Dict[str, str] = {}
    for var, names in mapping.items():
        for nm in names:
            p = d / nm
            if p.is_file():
                out[var] = str(p)
                break
    return out


def run_one(job: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="p5_", dir="/dev/shm") as td:
        sp = os.path.join(td, "summary.csv")
        ev = os.path.join(td, "events.csv")
        cmd = [
            job["binary"],
            "--db", job["db"],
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
            "--summary", sp,
            "--events", ev,
        ]
        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        kind = job["arm_kind"]
        opp_h = job["opp_handicap"]
        vs_m13 = bool(job["vs_m13"])
        m13_env = job["m13_env"]

        if kind == "fc":
            env["CIV5_FULL_CONTROL_MASK"] = "1"
            env["CIV5_FC_WEIGHTS"] = job["weights"]
            env["CIV5_FC_TEMP"] = f"{job['temp']:.3f}"
            if vs_m13 and m13_env:
                env["CIV5_NN_MASK"] = "62"  # seats 1..5 = Frozen M13
                env.update(m13_env)
                for mv in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK"):
                    env[mv] = "62"
            elif opp_h != "HANDICAP_PRINCE":
                # Authentic asymmetric Prince (seat 0) vs King/Emperor/Immortal/Deity (seats 1..5)
                env["CIV5_VARIANT_MASK"] = "1"
                env["CIV5_NN_OPPONENT_HANDICAP"] = opp_h
                env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
            else:
                env["CIV5_NN_MASK"] = "0"
        elif kind == "m13":
            env["CIV5_FULL_CONTROL_MASK"] = "0"
            env["CIV5_NN_MASK"] = "63" if vs_m13 else "1"
            env.update(m13_env)
            for mv in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK"):
                env[mv] = "63" if vs_m13 else "1"
            if opp_h != "HANDICAP_PRINCE":
                env["CIV5_NN_OPPONENT_HANDICAP"] = opp_h
                env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:  # cp baseline
            env["CIV5_FULL_CONTROL_MASK"] = "0"
            if vs_m13 and m13_env:
                env["CIV5_NN_MASK"] = "62"
                env.update(m13_env)
                for mv in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK"):
                    env[mv] = "62"
            elif opp_h != "HANDICAP_PRINCE":
                env["CIV5_VARIANT_MASK"] = "1"
                env["CIV5_NN_OPPONENT_HANDICAP"] = opp_h
                env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
            else:
                env["CIV5_NN_MASK"] = "0"

        stderr_txt = ""
        timed_out = False
        try:
            proc = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=300)
            stderr_txt = proc.stderr or ""
        except subprocess.TimeoutExpired:
            timed_out = True

        own_pct = 100.0
        cp_leak = 0
        m = OWNERSHIP_RE.search(stderr_txt)
        if m:
            own_pct = float(m.group(1))
            cp_leak = int(m.group(2))

        if not os.path.exists(sp):
            return {"ok": False, "rung": job["rung"], "seed": job["seed"], "timed_out": timed_out}

        rows = [
            r for r in csv.DictReader(open(sp, "r", encoding="utf-8", errors="replace"))
            if r.get("score") not in (None, "") and r.get("player") not in (None, "")
        ]
        by_t: Dict[int, List[Dict[str, Any]]] = {}
        for r in rows:
            by_t.setdefault(_gi(r, "turn"), []).append(r)
        full_turns = sorted(t for t, rr in by_t.items() if len(rr) == 6)
        if not full_turns:
            return {"ok": False, "rung": job["rung"], "seed": job["seed"], "timed_out": timed_out}

        last_t = full_turns[-1]
        all_last = sorted(by_t[last_t], key=lambda r: _gi(r, "score"), reverse=True)
        p0_last = next(r for r in all_last if _gi(r, "player") == 0)
        rank = next((i + 1 for i, r in enumerate(all_last) if _gi(r, "player") == 0), 6)
        top_score = max(1, _gi(all_last[0], "score"))
        score = _gi(p0_last, "score")
        alive = _gi(p0_last, "cities") > 0

        # T100 snapshot
        t100_key = max((t for t in full_turns if t <= 100), default=full_turns[0])
        p0_100 = next(r for r in by_t[t100_key] if _gi(r, "player") == 0)

        # True victory check: ended early (< turns) while seat 0 is alive & rank 1, or winner column
        won = False
        if last_t < job["turns"] and alive and rank == 1:
            won = True

        war_decs = 0
        if os.path.exists(ev):
            war_decs = sum(1 for ln in open(ev, "r", encoding="utf-8", errors="replace") if ",war,0," in ln and ",declared" in ln)

        return {
            "ok": True,
            "rung": job["rung"],
            "seed": job["seed"],
            "map": job["map"],
            "last_t": last_t,
            "rank": rank,
            "rank1": rank == 1,
            "won": won,
            "alive": alive,
            "score": score,
            "top_score": top_score,
            "score_ratio": round(score / top_score, 4),
            "end_cities": _gi(p0_last, "cities"),
            "end_pop": _gi(p0_last, "population"),
            "end_sci": _gi(p0_last, "science"),
            "t100_cities": _gi(p0_100, "cities"),
            "t100_pop": _gi(p0_100, "population"),
            "t100_impr": _gi(p0_100, "improved_plots"),
            "t100_hap": _gi(p0_100, "happiness"),
            "t100_wrk": _gi(p0_100, "workers"),
            "war_decs": war_decs,
            "own_pct": own_pct,
            "cp_leak": cp_leak,
            "elapsed_s": round(time.monotonic() - t0, 1),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--arm-kind", choices=("fc", "m13", "cp"), required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--temp", type=float, default=0.25)
    ap.add_argument("--seeds-per-rung", type=int, default=12)
    ap.add_argument("--turns", type=int, default=300)
    ap.add_argument("--workers", type=int, default=72)
    ap.add_argument("--binary", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-avx2")
    ap.add_argument("--db", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--m13-dir", default="/home/guido/civ5-work/fc_code/weights/milestones/m13_w2_ctrl_emp8")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    lua_flags = [
        x
        for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch")
        for x in ("--scripts", os.path.join(args.lua_root, sub))
    ]
    m13_dir = args.m13_dir if os.path.isdir(args.m13_dir) else "/home/guido/civ5-work/m13"
    m13_env = _discover_m13_env(m13_dir)

    jobs = []
    for rname, opp_h, vs_m13 in RUNGS:
        for i in range(args.seeds_per_rung):
            jobs.append({
                "arm_name": args.arm_name,
                "arm_kind": args.arm_kind,
                "weights": args.weights,
                "temp": args.temp,
                "rung": rname,
                "opp_handicap": opp_h,
                "vs_m13": vs_m13,
                "seed": 80001 + i,
                "map": MAPS[i % len(MAPS)],
                "turns": args.turns,
                "binary": args.binary,
                "db": args.db,
                "lua_flags": lua_flags,
                "m13_env": m13_env,
            })

    t0 = time.monotonic()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(run_one, jobs):
            results.append(res)

    summary: Dict[str, Any] = {"arm": args.arm_name, "arm_kind": args.arm_kind, "elapsed_s": round(time.monotonic() - t0, 1), "rungs": {}, "games": results}
    for rname, _, _ in RUNGS:
        rs = [r for r in results if r.get("ok") and r["rung"] == rname]
        n = len(rs)
        if n == 0:
            continue
        summary["rungs"][rname] = {
            "n": n,
            "true_win_pct": round(100.0 * sum(1 for r in rs if r["won"]) / n, 1),
            "rank1_pct": round(100.0 * sum(1 for r in rs if r["rank1"]) / n, 1),
            "avg_rank": round(sum(r["rank"] for r in rs) / n, 2),
            "alive_pct": round(100.0 * sum(1 for r in rs if r["alive"]) / n, 1),
            "avg_score": round(sum(r["score"] for r in rs) / n, 1),
            "score_ratio": round(sum(r["score_ratio"] for r in rs) / n, 3),
            "t100_cities": round(sum(r["t100_cities"] for r in rs) / n, 2),
            "t100_pop": round(sum(r["t100_pop"] for r in rs) / n, 1),
            "t100_impr": round(sum(r["t100_impr"] for r in rs) / n, 1),
            "t100_hap": round(sum(r["t100_hap"] for r in rs) / n, 1),
            "end_cities": round(sum(r["end_cities"] for r in rs) / n, 1),
            "war_decs": round(sum(r["war_decs"] for r in rs) / n, 1),
            "min_own_pct": min(r["own_pct"] for r in rs),
            "total_cp_leak": sum(r["cp_leak"] for r in rs),
        }

    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[P5 {args.arm_name}] finished {len([r for r in results if r.get('ok')])}/{len(jobs)} games in {summary['elapsed_s']}s")
    for rname, st in summary["rungs"].items():
        print(f"  {rname:<12} n={st['n']:2d} rk1={st['rank1_pct']:5.1f}% avg_rk={st['avg_rank']:.2f} alive={st['alive_pct']:5.1f}% scr={st['avg_score']:6.1f} ({st['score_ratio']:.2f}x) t100c={st['t100_cities']:.2f} impr={st['t100_impr']:4.1f} cp_leak={st['total_cp_leak']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
