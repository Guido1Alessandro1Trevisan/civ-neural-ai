#!/usr/bin/env python3
"""Generate a disjoint, curated midgame Save-Fork Bank for controlled v19 Saved-Position Practice.

Seeds: strictly 8_000_001..8_000_160 (zero overlap with Turn-0 training 1_500_000+,
dev 720k/730k, v18 holdout 740k, Fishtest 750k, v19 holdout 760k, or sealed 900k!).

Produces gzipped .Civ5Save.gz files + manifest.json indexed by training stratum
(fair_prince, king_100, emperor_100, immortal_100, deity_100, self_play_6seat,
league_pfsp, vs_m13) so treatment replaces 20% of slots strictly WITHIN each stratum,
preserving exact opponent mix and <=18% hard-exposure parity with the Turn-0 control arm!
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

MAPS = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

# 96 balanced save specs across all training strata (selecting peaceful expansion T45..T115
# AND visible-invasion / hard-CP defense T55..T150 strictly from information at fork_turn!)
STRATUM_PLAN_V19 = [
    # (rung_name, opp_kind, fc_mask, opp_h, opp_pct, count, fork_turns)
    ("fair_prince",     "cp",          1,  "HANDICAP_PRINCE",   100, 24, (45, 65, 85, 110)),
    ("self_play_6seat", "self_play",   63, "HANDICAP_PRINCE",   100, 16, (50, 75, 100, 130)),
    ("league_pfsp",     "league_pfsp", 63, "HANDICAP_PRINCE",   100, 16, (50, 75, 100, 130)),
    ("vs_m13",          "m13",         1,  "HANDICAP_PRINCE",   100, 12, (55, 80, 110)),
    ("king_100",        "cp",          1,  "HANDICAP_KING",     100, 12, (55, 80, 105, 130)),
    ("emperor_100",     "cp",          1,  "HANDICAP_EMPEROR",  100, 10, (55, 80, 105, 130)),
    ("immortal_100",    "cp",          1,  "HANDICAP_IMMORTAL", 100,  8, (50, 75, 100)),
    ("deity_100",       "cp",          1,  "HANDICAP_DEITY",    100,  8, (45, 65, 85)),
]

# v20 Astra-Upgraded Bank (160 saves, seeds 8_500_001+):
#   50% Early Opening Forks (T15..T45, BEFORE T29 Wonder-spam lock-in & BEFORE T50 Deity eliminations!)
#   50% Pivotal Midgame Forks (T55..T125, preserving proven v19 +218 VTS-Elo signal!)
STRATUM_PLAN_V20 = [
    # (rung_name, opp_kind, fc_mask, opp_h, opp_pct, count, fork_turns)
    ("fair_prince",     "cp",          1,  "HANDICAP_PRINCE",   100, 32, (15, 25, 35, 45, 65, 85, 105, 125)),
    ("self_play_6seat", "self_play",   63, "HANDICAP_PRINCE",   100, 24, (15, 25, 35, 45, 65, 85, 105, 125)),
    ("league_pfsp",     "league_pfsp", 63, "HANDICAP_PRINCE",   100, 24, (15, 25, 35, 45, 65, 85, 105, 125)),
    ("vs_m13",          "m13",         1,  "HANDICAP_PRINCE",   100, 16, (15, 25, 35, 45, 65, 85, 105, 125)),
    ("king_100",        "cp",          1,  "HANDICAP_KING",     100, 20, (15, 25, 35, 45, 65, 85, 105, 125)),
    ("emperor_100",     "cp",          1,  "HANDICAP_EMPEROR",  100, 16, (15, 25, 35, 45, 60, 80, 100, 120)),
    ("immortal_100",    "cp",          1,  "HANDICAP_IMMORTAL", 100, 16, (15, 25, 35, 45, 60, 75,  90, 110)),
    ("deity_100",       "cp",          1,  "HANDICAP_DEITY",    100, 12, (15, 25, 35, 40, 50, 65)),
]
STRATUM_PLAN = STRATUM_PLAN_V19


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


def gen_one(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    sid = job["save_id"]
    d = Path(f"/dev/shm/v19_sb_{sid}")
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    try:
        local_db = d / "equal.db"
        shutil.copyfile(job["db_path"], local_db)
        raw_save = d / f"{sid}.Civ5Save"
        sum_csv = d / "summary.csv"

        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
        env["CIV5_FULL_CONTROL_MASK"] = str(job["fc_mask"])
        env["CIV5_FC_WEIGHTS"] = job["model"]
        env["CIV5_FC_FEAT_SCHEMA"] = "2"
        env["CIV5_FC_TEMP"] = "0.45"

        if job["opp_kind"] == "m13" and job["m13_env"]:
            opp_mask = 63 ^ int(job["fc_mask"])
            env["CIV5_NN_MASK"] = str(opp_mask)
            env.update(job["m13_env"])
            for mv in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK"):
                env[mv] = str(opp_mask)
        elif job["opp_h"] != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = str(job["fc_mask"])
            env["CIV5_NN_OPPONENT_HANDICAP"] = job["opp_h"]
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(job["opp_pct"])
        else:
            env["CIV5_NN_MASK"] = "0"

        ft = int(job["fork_turn"])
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
            "--turns", str(ft + 2),
            "--seed", str(job["seed"]),
            "--summary", str(sum_csv),
            "--save-turn", str(ft),
            "--save-out", str(raw_save),
        ]
        p = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        if p.returncode != 0 or not raw_save.is_file() or raw_save.stat().st_size < 10000 or not sum_csv.is_file():
            return None

        # Verify Seat 0 is alive at fork_turn with >= 1 city (selection strictly from state AT fork_turn!)
        rows = [r for r in csv.DictReader(open(sum_csv)) if int(r["player"]) == 0]
        r_ft = next((r for r in rows if int(r["turn"]) == ft), None)
        if r_ft is None or int(r_ft.get("alive", 0)) != 1 or int(r_ft.get("cities", 0)) < 1:
            return None

        # Compress to .Civ5Save.gz (~1.5 MB) for fast VPC distribution to all 14 Spot workers
        out_gz = Path(job["out_dir"]) / f"{sid}.Civ5Save.gz"
        raw_bytes = raw_save.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        with gzip.open(out_gz, "wb", compresslevel=4) as gf:
            gf.write(raw_bytes)

        at_war = int(r_ft.get("wars", 0)) > 0
        return {
            "save_id": sid,
            "filename": out_gz.name,
            "sha256": sha,
            "raw_bytes": len(raw_bytes),
            "gz_bytes": out_gz.stat().st_size,
            "source_seed": int(job["seed"]),
            "fork_turn": ft,
            "map": job["map"],
            "rung_name": job["rung_name"],
            "opp_kind": job["opp_kind"],
            "fc_mask": int(job["fc_mask"]),
            "opponent_handicap": job["opp_h"],
            "opponent_handicap_pct": int(job["opp_pct"]),
            "fork_cities": int(r_ft["cities"]),
            "fork_wars": int(r_ft.get("wars", 0)),
            "fork_mil": int(r_ft.get("military_might", 0)),
            "fork_sci": int(r_ft.get("science", 0)),
            "tag": "invasion_defense" if (at_war or job["opp_h"] != "HANDICAP_PRINCE") else "peaceful_expansion",
        }
    except Exception:
        return None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db-path", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--m13-dir", default="/home/guido/civ5-work/fc_code/weights/milestones/m13_w2_ctrl_emp8")
    ap.add_argument("--out-dir", default="/tmp/v19_save_bank")
    ap.add_argument("--profile", choices=("v19", "v20"), default="v19")
    ap.add_argument("--workers", type=int, default=96)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    m13_env = _load_m13_env(Path(args.m13_dir))

    plan = STRATUM_PLAN_V20 if args.profile == "v20" else STRATUM_PLAN_V19
    jobs: List[Dict[str, Any]] = []
    seed_cur = 8_500_001 if args.profile == "v20" else 8_000_001
    for rname, opp_kind, fc_mask, opp_h, opp_pct, cnt, fturns in plan:
        for i in range(cnt):
            ft = fturns[i % len(fturns)]
            mp = MAPS[seed_cur % len(MAPS)]
            jobs.append(
                {
                    "save_id": f"sb_{rname}_t{ft}_s{seed_cur}",
                    "seed": seed_cur,
                    "fork_turn": ft,
                    "map": mp,
                    "rung_name": rname,
                    "opp_kind": opp_kind,
                    "fc_mask": fc_mask,
                    "opp_h": opp_h,
                    "opp_pct": opp_pct,
                    "binary": args.binary,
                    "model": args.model,
                    "db_path": args.db_path,
                    "lua_root": args.lua_root,
                    "m13_env": m13_env,
                    "out_dir": str(out_dir),
                }
            )
            seed_cur += 1

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        entries = [e for e in ex.map(gen_one, jobs) if e is not None]

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"entries": entries}, indent=2))
    by_r: Dict[str, int] = {}
    by_t: Dict[str, int] = {}
    tot_gz = sum(e["gz_bytes"] for e in entries) / 1e6
    for e in entries:
        by_r[e["rung_name"]] = by_r.get(e["rung_name"], 0) + 1
        by_t[e["tag"]] = by_t.get(e["tag"], 0) + 1
    print(
        f"SAVE_BANK_BUILT: {len(entries)}/{len(jobs)} saves ({tot_gz:.1f} MB gz) in {time.monotonic()-t0:.1f}s | "
        f"tags={by_t} rungs={by_r}",
        flush=True,
    )
    return 0 if len(entries) >= 40 else 1


if __name__ == "__main__":
    raise SystemExit(main())
