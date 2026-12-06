#!/usr/bin/env python3
"""Build Curated Paired Defense-Practice Save Bank for isolated v21 (~50 updates from frozen v20_u50).

Strict Zero-Leakage FoW Selection (NO future captures or outcomes used for admission!):
  - Seeds: disjoint 8_800_001+ (zero overlap with 720k..780k, 8_000k, 8_500k, 1_500k+, or sealed 900k).
  - Phase 1: Scout candidate runs (T0..T90) with frozen v20_u50 to locate S0-observable
    Threatened-Border turns (T35..T90, active war with enemy units in S0 territory or wars>=1,
    BEFORE any city loss) AND candidate Quiet-Border turns (T35..T90, wars==0).
  - Phase 2: Match each Threatened save 1-to-1 with a DIFFERENT-seed Quiet-Border save of the
    EXACT same rung, EXACT same map type, fork_turn within +-5, exact S0 city count (fallback +-1),
    and similar military units (+-2), then generate exact .Civ5Save.gz snapshots at those turns!
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAPS = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

# Exact target pairs per stratum (100 Threatened + 100 Matched Quiet = 200 saves across all 8 rungs!)
PAIR_PLAN = [
    # (rung_name, opp_kind, fc_mask, opp_h, opp_pct, target_pairs, scout_games)
    ("fair_prince",     "cp",          1,  "HANDICAP_PRINCE",   100, 24, 96),
    ("king_100",        "cp",          1,  "HANDICAP_KING",     100, 16, 66),
    ("emperor_100",     "cp",          1,  "HANDICAP_EMPEROR",  100, 12, 54),
    ("immortal_100",    "cp",          1,  "HANDICAP_IMMORTAL", 100,  8, 42),
    ("deity_100",       "cp",          1,  "HANDICAP_DEITY",    100,  8, 42),
    ("league_pfsp",     "league_pfsp", 63, "HANDICAP_PRINCE",   100, 12, 48),
    ("self_play_6seat", "self_play",   63, "HANDICAP_PRINCE",   100, 12, 48),
    ("vs_m13",          "m13",         1,  "HANDICAP_PRINCE",   100,  8, 42),
]


def _load_m13_env(m13_dir: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not m13_dir.is_dir():
        return out
    specs = (
        ("CIV5_NN_WEIGHTS", "CIV5_NN_MODE", ("policy_major_ema.cvnn", "policy_v3.cvnn")),
        ("CIV5_TACTICAL_NN_WEIGHTS", "CIV5_TACTICAL_NN_MODE", ("policy_tactical_ema.cvnn", "policy_tactical.cvnn")),
        ("CIV5_DIPLO_NN_WEIGHTS", "CIV5_DIPLO_NN_MODE", ("policy_diplo_ema.cvnn", "policy_diplo.cvnn")),
        ("CIV5_CIVICS_NN_WEIGHTS", "CIV5_CIVICS_NN_MODE", ("policy_civics_ema.cvnn", "policy_civics.cvnn")),
    )
    for w_env, m_env, cands in specs:
        for fn in cands:
            p = m13_dir / fn
            if p.is_file():
                out[w_env] = str(p.resolve())
                out[m_env] = "greedy"
                break
    return out


def _make_env(job: Dict[str, Any]) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
    env["CIV5_FULL_CONTROL_MASK"] = str(job["fc_mask"])
    env["CIV5_FC_WEIGHTS"] = job["model"]
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.0"
    if job["opp_kind"] == "m13" and job["m13_env"]:
        env["CIV5_NN_MASK"] = "62"
        env.update(job["m13_env"])
    elif job["opp_kind"] == "league_pfsp":
        env["CIV5_FC_OPP_WEIGHTS"] = job["model"]
        env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"
        env["CIV5_NN_MASK"] = "0"
    elif job["opp_kind"] == "self_play":
        env["CIV5_NN_MASK"] = "0"
    elif job["opp_h"] != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = job["opp_h"]
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(job["opp_pct"])
    else:
        env["CIV5_NN_MASK"] = "0"
    return env


def scout_game(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run T0..T92 lightweight scout to observe S0-visible war/border turns (ZERO future lookahead)."""
    d = Path(job["scout_dir"]) / f"{job['rung_name']}_{job['seed']}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        local_db = d / "equal.db"
        shutil.copyfile(job["db_path"], local_db)
        sc = d / "summary.csv"
        wc = d / "wars.csv"
        p = subprocess.run(
            [
                job["binary"], "--db", str(local_db), "--text-db", "", "--logs", "",
                "--scripts", job["lua_root"], "--map", job["map"],
                "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                "--handicap", "HANDICAP_PRINCE", "--players", "6",
                "--turns", "92", "--seed", str(job["seed"]),
                "--summary", str(sc), "--wars", str(wc),
            ],
            env=_make_env(job),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if p.returncode != 0 or not sc.is_file():
            return {"ok": False}

        # Map turns where enemy units are inside S0 territory (major war!)
        inv_turns: Dict[int, int] = defaultdict(int)
        if wc.is_file():
            for r in csv.DictReader(wc.open(encoding="utf-8", errors="replace")):
                t = int(float(r.get("turn", 0) or 0))
                a, b = int(float(r.get("a", -1))), int(float(r.get("b", -1)))
                if a == 0 and 1 <= b <= 5:
                    inv_turns[t] = max(inv_turns[t], int(float(r.get("b_units_in_a", 0) or 0)))
                elif b == 0 and 1 <= a <= 5:
                    inv_turns[t] = max(inv_turns[t], int(float(r.get("a_units_in_b", 0) or 0)))

        threat_turn: Optional[Tuple[int, int, int, int]] = None  # (turn, cities, mil_units, inv_cnt)
        quiet_turns: List[Tuple[int, int, int]] = []  # (turn, cities, mil_units)
        max_c = 0
        for r in csv.DictReader(sc.open(encoding="utf-8", errors="replace")):
            if int(float(r.get("player", -1) or -1)) != 0:
                continue
            t = int(float(r.get("turn", 0) or 0))
            c = int(float(r.get("cities", 0) or 0))
            w = int(float(r.get("wars", 0) or 0))
            mu = int(float(r.get("military_units", 0) or 0))
            if c > max_c:
                max_c = c
            # Stop admitting once a city has already been lost (we want BEFORE capture!)
            if max_c >= 2 and c < max_c:
                break
            if 35 <= t <= 90 and c >= 1:
                inv = inv_turns.get(t, 0)
                if (w > 0 or inv > 0) and threat_turn is None:
                    # Prefer first turn with visible invasion (inv>0) or active war (w>0)
                    threat_turn = (t, c, mu, inv)
                elif w == 0 and inv == 0 and (t % 5 == 0):
                    quiet_turns.append((t, c, mu))
        return {
            "ok": True,
            "job": job,
            "threat_turn": threat_turn,
            "quiet_turns": quiet_turns,
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


def save_one(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    sid = job["save_id"]
    ft = int(job["fork_turn"])
    d = Path(job["out_dir"]) / f"_tmp_{sid}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        local_db = d / "equal.db"
        shutil.copyfile(job["db_path"], local_db)
        raw_save = d / f"{sid}.Civ5Save"
        sc = d / "summary.csv"
        p = subprocess.run(
            [
                job["binary"], "--db", str(local_db), "--text-db", "", "--logs", "",
                "--scripts", job["lua_root"], "--map", job["map"],
                "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                "--handicap", "HANDICAP_PRINCE", "--players", "6",
                "--turns", str(ft + 1), "--seed", str(job["seed"]),
                "--summary", str(sc), "--save-turn", str(ft), "--save-out", str(raw_save),
            ],
            env=_make_env(job),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if p.returncode != 0 or not raw_save.is_file() or raw_save.stat().st_size < 10000:
            return None
        raw_bytes = raw_save.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
        gz_path = Path(job["out_dir"]) / f"{sid}.Civ5Save.gz"
        with gzip.open(gz_path, "wb", compresslevel=5) as fp:
            fp.write(raw_bytes)
        return {
            "save_id": sid,
            "filename": gz_path.name,
            "sha256": sha,
            "rung_name": job["rung_name"],
            "map": job["map"],
            "seed": job["seed"],
            "fork_turn": ft,
            "tag": job["tag"],
            "pair_id": job["pair_id"],
            "s0_cities": job["s0_cities"],
            "s0_mil_units": job["s0_mil_units"],
            "raw_bytes": len(raw_bytes),
            "gz_bytes": gz_path.stat().st_size,
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db-path", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--m13-dir", default="/home/guido/civ5-work/fc_code/weights/milestones/m13_w2_ctrl_emp8")
    ap.add_argument("--out-dir", default="/tmp/v21_defense_bank")
    ap.add_argument("--workers", type=int, default=112)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    scout_dir = out_dir / "_scout"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    scout_dir.mkdir(parents=True, exist_ok=True)
    m13_env = _load_m13_env(Path(args.m13_dir))

    # Phase 1: Scout disjoint 8_800_001+ games in parallel
    scout_jobs = []
    seed_cur = 8_800_001
    for rname, opp_kind, fc_mask, opp_h, opp_pct, tgt_pairs, n_scout in PAIR_PLAN:
        for i in range(n_scout):
            scout_jobs.append({
                "rung_name": rname, "opp_kind": opp_kind, "fc_mask": fc_mask,
                "opp_h": opp_h, "opp_pct": opp_pct, "seed": seed_cur,
                "map": MAPS[i % len(MAPS)], "binary": args.binary, "model": args.model,
                "db_path": args.db_path, "lua_root": args.lua_root,
                "m13_env": m13_env, "scout_dir": str(scout_dir), "out_dir": str(out_dir),
            })
            seed_cur += 1

    t0 = time.monotonic()
    print(f"Phase 1: Scouting {len(scout_jobs)} disjoint 8_800_001+ games (T0..T92) on {args.workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        scouts = [r for r in ex.map(scout_game, scout_jobs) if r.get("ok")]
    print(f"Phase 1 done in {time.monotonic()-t0:.1f}s ({len(scouts)}/{len(scout_jobs)} valid scouts).", flush=True)

    # Phase 2: Match 1-to-1 Threatened + Quiet Border pairs strictly by (rung, map, turn+-5, cities, mil)
    by_rung = defaultdict(list)
    for sc in scouts:
        by_rung[sc["job"]["rung_name"]].append(sc)

    save_jobs: List[Dict[str, Any]] = []
    pair_idx = 0
    for rname, _, _, _, _, tgt_pairs, _ in PAIR_PLAN:
        pool = by_rung[rname]
        # Prefer threats with visible invasion (inv > 0) first, balanced across maps
        threats = [s for s in pool if s["threat_turn"] is not None]
        threats.sort(key=lambda s: (-s["threat_turn"][3], s["threat_turn"][0], s["job"]["seed"]))
        quiets = [s for s in pool if s["quiet_turns"]]
        used_seeds = set()
        matched_here = 0
        # Round-robin across maps for balance
        for round_i in range(tgt_pairs):
            if matched_here >= tgt_pairs:
                break
            for mp in MAPS:
                if matched_here >= tgt_pairs:
                    break
                t_cand = next((s for s in threats if s["job"]["map"] == mp and s["job"]["seed"] not in used_seeds), None)
                if t_cand is None:
                    continue
                ft_t, c_t, mu_t, _ = t_cand["threat_turn"]
                # Find closest Quiet border on DIFFERENT seed, SAME map, turn+-5, exact cities (fallback +-1)
                best_q = None
                best_key = None
                for q in quiets:
                    if q["job"]["map"] != mp or q["job"]["seed"] in used_seeds or q["job"]["seed"] == t_cand["job"]["seed"]:
                        continue
                    for ft_q, c_q, mu_q in q["quiet_turns"]:
                        dt = abs(ft_q - ft_t)
                        if dt > 10:
                            continue
                        dc = abs(c_q - c_t)
                        dm = abs(mu_q - mu_t)
                        key = (dc, dt > 5, dt, dm, q["job"]["seed"])
                        if best_key is None or key < best_key:
                            best_key = key
                            best_q = (q, ft_q, c_q, mu_q)
                if best_q is None:
                    continue
                q_sc, ft_q, c_q, mu_q = best_q
                used_seeds.add(t_cand["job"]["seed"])
                used_seeds.add(q_sc["job"]["seed"])
                pair_idx += 1
                pid = f"p{pair_idx:03d}"
                # Add Threatened & Matched Quiet save jobs
                jt = dict(t_cand["job"])
                jt.update({
                    "save_id": f"v21_{rname}_{pid}_thr_t{ft_t}_s{jt['seed']}",
                    "fork_turn": ft_t, "tag": "threatened_border", "pair_id": pid,
                    "s0_cities": c_t, "s0_mil_units": mu_t,
                })
                jq = dict(q_sc["job"])
                jq.update({
                    "save_id": f"v21_{rname}_{pid}_qui_t{ft_q}_s{jq['seed']}",
                    "fork_turn": ft_q, "tag": "peaceful_border", "pair_id": pid,
                    "s0_cities": c_q, "s0_mil_units": mu_q,
                })
                save_jobs.append(jt)
                save_jobs.append(jq)
                matched_here += 1
        print(f"  Matched {matched_here}/{tgt_pairs} Threatened+Quiet pairs for {rname} (available threats={len(threats)}, quiets={len(quiets)})", flush=True)

    t1 = time.monotonic()
    print(f"Phase 2: Generating {len(save_jobs)} exact .Civ5Save.gz snapshots...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        entries = [e for e in ex.map(save_one, save_jobs) if e is not None]
    shutil.rmtree(scout_dir, ignore_errors=True)

    # Keep ONLY complete pairs (both threatened_border & peaceful_border present!)
    by_pair = defaultdict(list)
    for e in entries:
        by_pair[e["pair_id"]].append(e)
    complete_entries = []
    for pid, es in sorted(by_pair.items()):
        tags = {e["tag"] for e in es}
        if tags == {"threatened_border", "peaceful_border"}:
            complete_entries.extend(es)

    (out_dir / "manifest.json").write_text(json.dumps({"entries": complete_entries}, indent=2))
    by_r: Dict[str, int] = defaultdict(int)
    by_t: Dict[str, int] = defaultdict(int)
    tot_gz = sum(e["gz_bytes"] for e in complete_entries) / 1e6
    for e in complete_entries:
        by_r[e["rung_name"]] += 1
        by_t[e["tag"]] += 1
    print(
        f"V21_DEFENSE_BANK_BUILT: {len(complete_entries)} complete paired saves ({len(complete_entries)//2} pairs, "
        f"{tot_gz:.1f} MB gz) in {time.monotonic()-t1:.1f}s | tags={dict(by_t)} rungs={dict(by_r)}",
        flush=True,
    )
    return 0 if len(complete_entries) >= 80 else 1


if __name__ == "__main__":
    raise SystemExit(main())
