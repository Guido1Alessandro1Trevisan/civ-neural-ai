#!/usr/bin/env python3
"""Genuine-Ending Fresh-Map Evaluator (Experiment #1).

Runs PureCivFormer checkpoints to GENUINE official Civ 5 endings (--turns 360 on
Quick speed, where Time Victory triggers at Turn 330) on fresh unseen seeds,
recording BOTH Turn-200 standings (Score rank & Zero-Wonder VTS rank) AND
official endings (strictly separating non-time victories, official Time victories,
eliminations, and harness cutoffs).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MAPS_DEFAULT = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
VICTORY_NAMES = {
    0: "VICTORY_TIME",
    1: "VICTORY_SPACE",
    2: "VICTORY_DOMINATION",
    3: "VICTORY_CULTURAL",
    4: "VICTORY_DIPLOMATIC",
}
_GAME_OVER_RE = re.compile(r"game over on turn (\d+): winning team (-?\d+), victory type (-?\d+)")


def _fv(row: Dict[str, str], *keys: str) -> float:
    for k in keys:
        if k in row and row[k] not in ("", None):
            try:
                return float(row[k])
            except Exception:
                pass
    return 0.0


def _rank_rows_at_turn(rows: List[Dict[str, str]], seat: int = 0) -> Tuple[int, int, Dict[str, Any]]:
    """Return (score_rank, vts_rank, seat0_info) at a given turn snapshot."""
    if not rows:
        return 6, 6, {"alive": False, "score": 0, "cities": 0, "pop": 0, "sci": 0}
    # Score rank
    sc_sorted = sorted(
        [(int(_fv(r, "score")), int(_fv(r, "alive")), int(_fv(r, "player", "seat"))) for r in rows],
        key=lambda x: (x[1], x[0]),
        reverse=True,
    )
    sc_rk = 6
    for rk, (_sc, al, pid) in enumerate(sc_sorted, start=1):
        if pid == seat:
            sc_rk = 6 if al <= 0 else rk
            break

    # Zero-Wonder Real Empire VTS rank
    alive_rows = [r for r in rows if _fv(r, "alive") > 0 and _fv(r, "cities") > 0]
    tot_sci = max(1.0, sum(max(0.0, _fv(r, "science")) for r in alive_rows))
    tot_cit = max(1.0, sum(max(0.0, _fv(r, "cities")) for r in alive_rows))
    tot_mil = max(1.0, sum(max(0.0, _fv(r, "military_might", "might")) for r in alive_rows))
    tot_prd = max(1.0, sum(max(0.0, _fv(r, "production")) for r in alive_rows))
    tot_pop = max(1.0, sum(max(0.0, _fv(r, "population", "pop")) for r in alive_rows))
    tot_tec = max(1.0, sum(max(0.0, _fv(r, "techs")) for r in alive_rows))

    vts_list: List[Tuple[float, int]] = []
    s0_info = {"alive": False, "score": 0, "cities": 0, "pop": 0, "sci": 0, "techs": 0}
    for r in rows:
        pid = int(_fv(r, "player", "seat"))
        al = (_fv(r, "alive") > 0 and _fv(r, "cities") > 0)
        if pid == seat:
            s0_info = {
                "alive": al,
                "score": int(_fv(r, "score")),
                "cities": int(_fv(r, "cities")),
                "pop": int(_fv(r, "population", "pop")),
                "sci": int(_fv(r, "science")),
                "techs": int(_fv(r, "techs")),
            }
        if not al:
            vv = -1.0
        else:
            vv = (
                0.24 * (max(0.0, _fv(r, "science")) / tot_sci)
                + 0.18 * (max(0.0, _fv(r, "cities")) / tot_cit)
                + 0.18 * (max(0.0, _fv(r, "military_might", "might")) / tot_mil)
                + 0.15 * (max(0.0, _fv(r, "production")) / tot_prd)
                + 0.15 * (max(0.0, _fv(r, "population", "pop")) / tot_pop)
                + 0.10 * (max(0.0, _fv(r, "techs")) / tot_tec)
            )
        vts_list.append((vv, pid))
    vts_list.sort(reverse=True)
    vts_rk = 6
    for rk, (vv, pid) in enumerate(vts_list, start=1):
        if pid == seat:
            vts_rk = 6 if vv < 0.0 else rk
            break
    return sc_rk, vts_rk, s0_info


def run_one(job: Dict[str, Any]) -> Dict[str, Any]:
    gdir = Path(job["shm_dir"]) / f"ge_{job['arm']}_{job['rung']}_s{job['seed']}_{os.getpid()}"
    gdir.mkdir(parents=True, exist_ok=True)
    summary_csv = gdir / "summary.csv"
    events_csv = gdir / "events.csv"
    local_db = gdir / "equal.db"
    t0 = time.perf_counter()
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
            "--events", str(events_csv),
        ]
        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        env["CIV5_FULL_CONTROL_MASK"] = "1"
        env["CIV5_FC_WEIGHTS"] = job["weights"]
        env["CIV5_FC_TEMP"] = f"{float(job['temp']):.3f}"
        if job.get("tactical_sub_weights"):
            env["CIV5_FC_TACTICAL_SUBSTITUTE"] = "1"
            env["CIV5_FULL_CONTROL_STRICT"] = "0"
            env["CIV5_TACTICAL_NN_WEIGHTS"] = job["tactical_sub_weights"]
            env["CIV5_TACTICAL_NN_MODE"] = "greedy"
            env["CIV5_TACTICAL_NN_MASK"] = "1"
        if job["opp_handicap"] != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = "1"
            env["CIV5_NN_OPPONENT_HANDICAP"] = job["opp_handicap"]
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:
            env["CIV5_NN_MASK"] = "0"

        proc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=job["timeout"])
        out_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")

        official_ended = False
        winner_team = -1
        victory_id = -1
        end_turn = 0
        m = _GAME_OVER_RE.search(out_txt)
        if m:
            official_ended = True
            end_turn = int(m.group(1))
            winner_team = int(m.group(2))
            victory_id = int(m.group(3))

        # Parse summary CSV for T200 and final turn
        rows_by_t: Dict[int, List[Dict[str, str]]] = {}
        if summary_csv.is_file():
            with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
                for row in csv.DictReader(fp):
                    t = int(float(row.get("turn", 0) or 0))
                    rows_by_t.setdefault(t, []).append(row)

        turns_sorted = sorted(rows_by_t.keys())
        last_t = turns_sorted[-1] if turns_sorted else 0
        if not official_ended:
            end_turn = last_t

        t200_key = 200 if 200 in rows_by_t else (max((t for t in turns_sorted if t <= 200), default=0))
        t200_sc_rk, t200_vts_rk, t200_s0 = _rank_rows_at_turn(rows_by_t.get(t200_key, []), seat=0)
        fin_sc_rk, fin_vts_rk, fin_s0 = _rank_rows_at_turn(rows_by_t.get(last_t, []), seat=0)

        # Parse events.csv for victory line (if stdout was buffered), Seat 0 DoWs, and capital/city losses
        seat0_dows = 0
        seat0_cities_lost = 0
        seat0_cap_lost = False
        if events_csv.is_file():
            with open(events_csv, "r", encoding="utf-8", errors="replace") as fp:
                for row in csv.DictReader(fp):
                    etype = str(row.get("type", ""))
                    if (not official_ended) and etype == "victory":
                        official_ended = True
                        end_turn = int(float(row.get("turn", end_turn) or end_turn))
                        winner_team = int(float(row.get("a", -1) or -1))
                        det = str(row.get("detail", ""))
                        vm = re.search(r"victory_id=(-?\d+)", det)
                        if vm:
                            victory_id = int(vm.group(1))
                    elif etype == "war":
                        try:
                            a_id = int(float(row.get("a", -1) or -1))
                            b_id = int(float(row.get("b", -1) or -1))
                        except Exception:
                            a_id, b_id = -1, -1
                        det = str(row.get("detail", ""))
                        # Count proactive war declarations by Seat 0 against major civs (b < 22)
                        if a_id == 0 and 0 < b_id < 22 and "declared" in det:
                            seat0_dows += 1
                    elif etype in ("city_capture", "city_captured", "capture"):
                        try:
                            b_id = int(float(row.get("b", -1) or -1))
                        except Exception:
                            b_id = -1
                        det = str(row.get("detail", "")).lower()
                        if b_id == 0:
                            seat0_cities_lost += 1
                            if "capital" in det:
                                seat0_cap_lost = True
        if not fin_s0["alive"]:
            seat0_cap_lost = True

        vic_name = VICTORY_NAMES.get(victory_id, f"VICTORY_{victory_id}") if official_ended else "HARNESS_CUTOFF"
        return {
            "arm": job["arm"],
            "rung": job["rung"],
            "seed": job["seed"],
            "map": job["map"],
            "rc": proc.returncode,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "official_ended": official_ended,
            "end_turn": end_turn,
            "winner_team": winner_team,
            "victory_type": vic_name,
            "seat0_official_win": bool(official_ended and winner_team == 0),
            "seat0_non_time_win": bool(official_ended and winner_team == 0 and victory_id != 0),
            "seat0_time_win": bool(official_ended and winner_team == 0 and victory_id == 0),
            "seat0_dows": seat0_dows,
            "seat0_cities_lost": seat0_cities_lost,
            "seat0_cap_lost": seat0_cap_lost,
            "t200_turn": t200_key,
            "t200_sc_rk": t200_sc_rk,
            "t200_vts_rk": t200_vts_rk,
            "t200_alive": t200_s0["alive"],
            "t200_score": t200_s0["score"],
            "t200_sci": t200_s0["sci"],
            "t200_cities": t200_s0["cities"],
            "t200_pop": t200_s0["pop"],
            "fin_sc_rk": fin_sc_rk,
            "fin_vts_rk": fin_vts_rk,
            "fin_alive": fin_s0["alive"],
            "fin_score": fin_s0["score"],
            "fin_sci": fin_s0["sci"],
            "fin_cities": fin_s0["cities"],
            "fin_pop": fin_s0["pop"],
            "fin_techs": fin_s0["techs"],
        }
    except Exception as exc:
        return {
            "arm": job["arm"],
            "rung": job["rung"],
            "seed": job["seed"],
            "map": job["map"],
            "rc": -1,
            "error": str(exc),
        }
    finally:
        shutil.rmtree(gdir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--lua-root", required=True)
    ap.add_argument("--arm", action="append", required=True, help="label=path_to_cvfc")
    ap.add_argument("--rungs", default="fair_prince:HANDICAP_PRINCE,king:HANDICAP_KING")
    ap.add_argument("--seed-base", type=int, default=700001)
    ap.add_argument("--games-per-rung", type=int, default=18)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--temp", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--shm-dir", default="/dev/shm/fc_ge_eval")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    lua_root = Path(args.lua_root)
    lua_flags: List[str] = []
    for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
        sd = lua_root / sub
        if sd.is_dir():
            lua_flags.extend(["--scripts", str(sd)])
    if not lua_flags:
        lua_flags.extend(["--scripts", str(lua_root)])

    arms: List[Tuple[str, str, str]] = []
    for a in args.arm:
        lbl, rest = a.split("=", 1)
        if "@tact:" in rest:
            wpath, tact_path = rest.split("@tact:", 1)
        else:
            wpath, tact_path = rest, ""
        arms.append((lbl, wpath, tact_path))
    rungs = [tuple(r.split(":", 1)) for r in args.rungs.split(",") if r.strip()]

    jobs: List[Dict[str, Any]] = []
    for lbl, wpath, tact_path in arms:
        for rname, hcap in rungs:
            for g in range(args.games_per_rung):
                jobs.append({
                    "arm": lbl,
                    "weights": wpath,
                    "tactical_sub_weights": tact_path,
                    "rung": rname,
                    "opp_handicap": hcap,
                    "seed": args.seed_base + g,
                    "map": MAPS_DEFAULT[g % len(MAPS_DEFAULT)],
                    "binary": args.binary,
                    "db": args.db,
                    "lua_flags": lua_flags,
                    "turns": args.turns,
                    "temp": args.temp,
                    "timeout": args.timeout,
                    "shm_dir": args.shm_dir,
                })

    Path(args.shm_dir).mkdir(parents=True, exist_ok=True)
    print(f"[ge-eval] running {len(jobs)} genuine-ending ({args.turns}T) games across {len(arms)} arm(s) x {len(rungs)} rung(s) workers={args.workers}", flush=True)
    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            records.append(f.result())
            if i % 12 == 0 or i == len(jobs):
                print(f"[ge-eval] {i}/{len(jobs)} done in {time.perf_counter()-t0:.1f}s", flush=True)

    # Summarize strictly separating official endings vs harness cutoffs AND T200 conversion!
    summary: Dict[str, Any] = {}
    for rname, _ in rungs:
        summary[rname] = {}
        print(f"\n=== [{rname}] (fresh seeds {args.seed_base}..{args.seed_base+args.games_per_rung-1}, {args.turns}T) ===")
        for lbl, _, _ in arms:
            rs = [r for r in records if r["arm"] == lbl and r["rung"] == rname and r.get("rc") == 0]
            n = max(1, len(rs))
            off_end = sum(1 for r in rs if r["official_ended"])
            off_win = sum(1 for r in rs if r["seat0_official_win"])
            nt_win  = sum(1 for r in rs if r["seat0_non_time_win"])
            tm_win  = sum(1 for r in rs if r["seat0_time_win"])
            cutoffs = len(rs) - off_end
            alive_end = sum(1 for r in rs if r["fin_alive"])
            alive_200 = sum(1 for r in rs if r["t200_alive"])
            t200_rk1  = [r for r in rs if r["t200_sc_rk"] == 1]
            t200_top2 = [r for r in rs if r["t200_sc_rk"] <= 2]
            t200_vts1 = [r for r in rs if r["t200_vts_rk"] == 1]
            t200_vts2 = [r for r in rs if r["t200_vts_rk"] <= 2]
            vic_dist: Dict[str, int] = {}
            for r in rs:
                k = f"{'S0_' if r['seat0_official_win'] else 'AI_'}{r['victory_type']}" if r["official_ended"] else "HARNESS_CUTOFF"
                vic_dist[k] = vic_dist.get(k, 0) + 1
            st = {
                "n": len(rs),
                "official_ended": off_end,
                "harness_cutoffs": cutoffs,
                "official_win_pct": round(100.0 * off_win / n, 1),
                "non_time_win_pct": round(100.0 * nt_win / n, 1),
                "time_win_pct": round(100.0 * tm_win / n, 1),
                "alive_t200_pct": round(100.0 * alive_200 / n, 1),
                "alive_end_pct": round(100.0 * alive_end / n, 1),
                "cap_lost_pct": round(100.0 * sum(1 for r in rs if r.get("seat0_cap_lost")) / n, 1),
                "avg_s0_dows": round(sum(r.get("seat0_dows", 0) for r in rs) / n, 2),
                "t200_sc_rk1": len(t200_rk1),
                "t200_sc_rk1_conv": f"{sum(1 for r in t200_rk1 if r['seat0_official_win'])}/{len(t200_rk1)}",
                "t200_sc_top2_conv": f"{sum(1 for r in t200_top2 if r['seat0_official_win'])}/{len(t200_top2)}",
                "t200_vts_rk1_conv": f"{sum(1 for r in t200_vts1 if r['seat0_official_win'])}/{len(t200_vts1)}",
                "t200_vts_top2_conv": f"{sum(1 for r in t200_vts2 if r['seat0_official_win'])}/{len(t200_vts2)}",
                "avg_end_turn": round(sum(r["end_turn"] for r in rs) / n, 1),
                "avg_t200_score": round(sum(r["t200_score"] for r in rs) / n, 1),
                "avg_fin_score": round(sum(r["fin_score"] for r in rs) / n, 1),
                "avg_fin_sci": round(sum(r["fin_sci"] for r in rs) / n, 1),
                "avg_fin_techs": round(sum(r["fin_techs"] for r in rs) / n, 1),
                "vic_dist": vic_dist,
            }
            summary[rname][lbl] = st
            print(f"  {lbl:16s}: {st}", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as fp:
        json.dump({"summary": summary, "records": records}, fp, indent=2)
    print(f"\n[ge-eval] saved {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
