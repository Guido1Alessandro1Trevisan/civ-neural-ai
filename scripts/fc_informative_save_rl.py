#!/usr/bin/env python3
"""Adaptive 2->4 Branch Backward Informative-Save Real-BNW RL (`scripts/fc_informative_save_rl.py`).

Implements Guido's Steering #3 ("Rome Wasn't Built in One Turn" backward save-fork curriculum):
  1. `harvest`: Plays the verified incumbent across disjoint seeds (890001+) on Prince/King/Emperor/Deity
     and saves `.Civ5Save` checkpoints at informative decision horizons (Deity/Emperor early defense T65,
     midgame econ/sci pivot T125, endgame closing T185/T210/T220) where Seat 0 is alive & active.
  2. `collect-branches`: Runs **2 branches first** (`temp=0.22, 0.34`) from each identical `.Civ5Save`
     to natural endings (`--turns 240`, zero artificial T360 truncation!). ONLY where the 2 branches are
     consequential (different official win/loss, different victory type/survival, or `|G0 - G1| >= 0.18`),
     expands to **4 branches** (`+temp=0.16, 0.42`). Packs a macro-balanced CRN GRPO `.npz` batch
     directly trainable by `scripts/fc_real_bnw_rl.py train` with fixed-anchor `preserve_kl > 0`!

All Spot CPU VMs are unconditionally stopped in `finally:`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fc_eval_fleet as fleet
import fc_real_bnw_rl as bnw_rl


def _harvest_shard(
    vm: Dict[str, Any],
    *,
    shard_idx: int,
    jobs: List[Tuple[int, str, str, str, int, str]],
    ckpt_name: str,
    local_save_dir: Path,
) -> List[Dict[str, Any]]:
    """Run baseline games to target save turns on a Spot VM and download live `.Civ5Save` files."""
    ip = vm["ip"]
    rr = vm["remote_root"]
    runner = f"""
import concurrent.futures, csv, json, os, shutil, subprocess
from pathlib import Path

BIN = "{fleet.DEFAULT_BIN}"
DB = "{fleet.DEFAULT_DB}"
LUA = Path("{fleet.DEFAULT_LUA}")
W = "{rr}/weights/{ckpt_name}"
JOBS = {jobs!r}
OUT_SAVES = Path("{rr}/saves_out")
OUT_SAVES.mkdir(parents=True, exist_ok=True)

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

def run_one(job):
    seed, diff, oh, mp, save_t, horizon = job
    tag = f"{{diff}}_{{horizon}}_s{{seed}}_t{{save_t}}"
    work = Path(f"/dev/shm/harvest_{shard_idx}/{{tag}}")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    db = work / "equal.db"
    shutil.copyfile(DB, db)
    sv = OUT_SAVES / f"{{tag}}.Civ5Save"
    sc = work / "sum.csv"
    ev = work / "ev.csv"

    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env["CIV5_FC_WEIGHTS"] = W
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.0"
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    if oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"

    cmd = [
        BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
        "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(save_t + 2), "--seed", str(seed),
        "--save-turn", str(save_t), "--save-out", str(sv),
        "--summary", str(sc), "--events", str(ev),
    ]
    subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    last_s0 = {{}}
    ended_early = False
    if ev.exists():
        for row in csv.DictReader(open(ev, errors="replace")):
            if "VICTORY" in (row.get("event") or "").upper() or row.get("victory_type"):
                ended_early = True
    if sc.exists():
        for row in csv.DictReader(open(sc, errors="replace")):
            if str(row.get("player", row.get("seat", ""))) == "0":
                last_s0 = row
    cities = int(float(last_s0.get("cities", 0) or 0))
    sci = float(last_s0.get("science", 0) or 0)
    pop = int(float(last_s0.get("population", last_s0.get("pop", 0)) or 0))
    gold = float(last_s0.get("gold", last_s0.get("treasury", 0)) or 0)
    gpt = float(last_s0.get("gold_per_turn", last_s0.get("gpt", 0)) or 0)
    ok = sv.exists() and (not ended_early) and (cities >= 1)
    if horizon == "endgame" and sci < 110.0:
        ok = False
    if horizon == "midgame" and cities < 2:
        ok = False
    if not ok and sv.exists():
        sv.unlink()
    shutil.rmtree(work, ignore_errors=True)
    return {{
        "tag": tag, "save_file": f"{{tag}}.Civ5Save", "seed": seed, "diff": diff, "oh": oh,
        "map": mp, "save_t": save_t, "horizon": horizon, "ok": ok,
        "cities": cities, "pop": pop, "sci": round(sci, 1), "gold": round(gold, 1), "gpt": round(gpt, 1),
    }}

with concurrent.futures.ThreadPoolExecutor(max_workers=min(40, max(1, len(JOBS)))) as ex:
    rows = list(ex.map(run_one, JOBS))
print(json.dumps(rows))
"""
    r = subprocess.run([*fleet._ssh_base(ip), f"python3 - <<'PY'\n{runner}\nPY"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Harvest shard {shard_idx} ({vm['name']}) failed:\n{r.stderr[-600:]}")
    lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
    rows = json.loads(lines[-1])
    ok_rows = [x for x in rows if x.get("ok")]
    if ok_rows:
        local_save_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "scp", "-q", "-i", fleet.SSH_KEY,
                "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no",
                f"guido@{ip}:{rr}/saves_out/*.Civ5Save",
                str(local_save_dir) + "/",
            ],
            check=True,
        )
    print(f"[save-harvest] shard {shard_idx} ({vm['name']}): kept {len(ok_rows)}/{len(rows)} live informative saves", flush=True)
    return ok_rows


def cmd_harvest(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    save_dir = out_dir / "saves"
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)

    # Disjoint informative-save jobs across Prince, King, Emperor, Deity & 3 horizons
    maps = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]
    jobs: List[Tuple[int, str, str, str, int, str]] = []
    cur = int(args.seed_start)
    specs = [
        # (diff, handicap, n_seeds, [(save_t, horizon), ...])
        ("deity", "HANDICAP_DEITY", args.n_deity, [(65, "defense"), (125, "midgame"), (180, "endgame")]),
        ("emperor", "HANDICAP_EMPEROR", args.n_emperor, [(75, "defense"), (135, "midgame"), (195, "endgame")]),
        ("king", "HANDICAP_KING", args.n_king, [(125, "midgame"), (215, "endgame")]),
        ("prince", "HANDICAP_PRINCE", args.n_prince, [(215, "endgame")]),
    ]
    for diff, oh, cnt, hlist in specs:
        for i in range(cnt):
            mp = maps[i % len(maps)]
            for save_t, hname in hlist:
                jobs.append((cur, diff, oh, mp, save_t, hname))
            cur += 1

    run_id = f"harvest_{int(time.time())}_{os.getpid()}"
    off = max(0, min(int(args.fleet_offset), len(fleet.DEFAULT_FLEET) - 1))
    target_vms = list(fleet.DEFAULT_FLEET[off : off + max(1, min(args.vms, len(fleet.DEFAULT_FLEET) - off))])
    started_vms = list(target_vms)
    all_saved: List[Dict[str, Any]] = []
    try:
        ready_vms: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_vms)) as ex:
            futs = {
                ex.submit(fleet._start_and_prepare_vm, n, z, binary=fleet.DEFAULT_BIN, checkpoint=ckpt, champion=None, run_id=run_id): (n, z)
                for n, z in target_vms
            }
            for fut in concurrent.futures.as_completed(futs):
                try:
                    res = fut.result()
                except Exception as exc:
                    print(f"[save-harvest] WARN prep failed: {exc}", flush=True)
                    res = None
                if res and res.get("usable"):
                    ready_vms.append(res)
        if not ready_vms:
            raise RuntimeError("No Spot VMs came online for harvest!")

        sharded: List[List[Tuple[int, str, str, str, int, str]]] = [[] for _ in range(len(ready_vms))]
        for idx, j in enumerate(jobs):
            sharded[idx % len(ready_vms)].append(j)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ready_vms)) as ex:
            futs = [
                ex.submit(_harvest_shard, ready_vms[i], shard_idx=i, jobs=sharded[i], ckpt_name=ckpt.name, local_save_dir=save_dir)
                for i in range(len(ready_vms)) if sharded[i]
            ]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    all_saved.extend(fut.result())
                except Exception as exc:
                    print(f"[save-harvest] WARN shard failed: {exc}", flush=True)
    finally:
        print(f"[save-harvest] Unconditionally stopping {len(started_vms)} Spot VMs...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(started_vms)) as ex:
            list(ex.map(lambda nz: fleet._stop_vm(nz[0], nz[1]), started_vms))
        print("[save-harvest] All Spot VMs STOPPED ($0.00/hr).", flush=True)

    # Summary by diff x horizon
    by_dh: Dict[str, int] = {}
    for x in all_saved:
        k = f"{x['diff']}_{x['horizon']}"
        by_dh[k] = by_dh.get(k, 0) + 1
    manifest = {"checkpoint": str(ckpt), "n_saves": len(all_saved), "by_diff_horizon": by_dh, "saves": sorted(all_saved, key=lambda x: x["tag"])}
    (out_dir / "save_bank_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[save-harvest] DONE: {len(all_saved)} informative saves -> {by_dh}", flush=True)
    return 0


def _collect_branches_shard(
    vm: Dict[str, Any],
    *,
    shard_idx: int,
    saves: List[Dict[str, Any]],
    save_dir: Path,
    ckpt_name: str,
    local_raw_dir: Path,
    pass1_temps: Tuple[float, float],
    pass2_temps: Tuple[float, float],
    ret_diff_thresh: float,
    iter_salt: int,
) -> Dict[str, Any]:
    """Run Adaptive 2->4 branch CRN rollouts from identical `.Civ5Save` files on a Spot VM."""
    ip = vm["ip"]
    rr = vm["remote_root"]
    subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {rr}/saves_in {rr}/branch_raw"], check=True)
    local_files = [save_dir / s["save_file"] for s in saves if (save_dir / s["save_file"]).is_file()]
    if not local_files:
        return {"n_saves": 0, "n_expanded": 0, "n_games": 0}
    fleet._scp_to(local_files, ip, f"{rr}/saves_in/")

    runner = f"""
import concurrent.futures, csv, gzip, json, os, shutil, subprocess
from pathlib import Path

BIN = "{fleet.DEFAULT_BIN}"
DB = "{fleet.DEFAULT_DB}"
LUA = Path("{fleet.DEFAULT_LUA}")
W = "{rr}/weights/{ckpt_name}"
SAVES = {saves!r}
SAVE_IN = Path("{rr}/saves_in")
OUT_RAW = Path("{rr}/branch_raw")
P1_TEMPS = {list(pass1_temps)!r}
P2_TEMPS = {list(pass2_temps)!r}
THRESH = {ret_diff_thresh:.4f}
SALT = {iter_salt}

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

def quick_eval_outcome(ev_csv, sum_csv):
    won, vtype, end_t, official = False, "NONE", 0, False
    if ev_csv.exists():
        for row in csv.DictReader(open(ev_csv, errors="replace")):
            ev = (row.get("event") or row.get("type") or "").upper()
            if "VICTORY" in ev or "GAME_END" in ev or row.get("victory_type"):
                try:
                    w = int(float(row.get("winner", row.get("player", -1))))
                except Exception:
                    w = -1
                vt = (row.get("victory_type") or row.get("detail") or row.get("value") or "").upper()
                vt_map = {{"VICTORY_ID=0": "TIME", "VICTORY_ID=1": "SPACE", "VICTORY_ID=2": "DOM", "VICTORY_ID=3": "CULT", "VICTORY_ID=4": "DIPLO"}}
                vt = vt_map.get(vt, vt)
                if w >= 0 or vt not in ("", "NONE"):
                    won, vtype, official = (w == 0), vt, True
                    try:
                        end_t = max(end_t, int(float(row.get("turn", 0))))
                    except Exception:
                        pass
    last = {{}}
    if sum_csv.exists():
        for row in csv.DictReader(open(sum_csv, errors="replace")):
            if str(row.get("player", row.get("seat", ""))) == "0":
                last = row
                try:
                    end_t = max(end_t, int(float(row.get("turn", 0))))
                except Exception:
                    pass
    alive = int(float(last.get("cities", 0) or 0)) > 0
    sci = float(last.get("science", 0) or 0)
    # Fast scalar proxy for adaptive expansion check (exact returns computed on controller!)
    score = (1.5 if (won and vtype != "TIME") else (0.5 if won else (-1.0 + 0.35 * min(1.0, end_t / 250.0) if not alive else -0.3 + 0.4 * min(1.0, sci / 400.0))))
    return {{"won": won, "vtype": vtype, "alive": alive, "end_t": end_t, "sci": sci, "proxy": score}}

def run_branch(sv_info, rep, temp_v):
    sv_path = SAVE_IN / sv_info["save_file"]
    # Encode unique seed id per save so CRN group-relative advantage groups by exact save!
    grp_seed = sv_info["group_id"]
    tag = f"{{sv_info['diff']}}_s{{grp_seed}}_r{{rep}}"
    work = Path(f"/dev/shm/br_{shard_idx}/{{tag}}")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    db = work / "equal.db"
    shutil.copyfile(DB, db)
    fct1, sc, ev = work / "g.fct1", work / "sum.csv", work / "ev.csv"

    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env["CIV5_FC_WEIGHTS"] = W
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = f"{{temp_v:.3f}}"
    env["CIV5_FC_SEED"] = str(((grp_seed * 2654435761) ^ ((rep + 13 + SALT * 7) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF)
    env["CIV5_FC_FCT1_PATH"] = str(fct1)
    env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    oh = sv_info["oh"]
    if oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"

    cmd = [
        BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
        "--load-save", str(sv_path), "--turns", "240",
        "--seed", str(sv_info["seed"] + 101 * (rep + 1) + 17 * SALT),
        "--summary", str(sc), "--events", str(ev),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    ok = (r.returncode == 0 and fct1.exists() and fct1.stat().st_size > 100 and sc.exists())
    out_m = quick_eval_outcome(ev, sc) if ok else {{"won": False, "vtype": "FAIL", "alive": False, "end_t": 0, "sci": 0, "proxy": -1.5}}
    if ok:
        with open(fct1, "rb") as fin, gzip.open(OUT_RAW / f"{{tag}}.fct1.gz", "wb", compresslevel=1) as fout:
            shutil.copyfileobj(fin, fout, length=1024 * 1024)
        shutil.copyfile(sc, OUT_RAW / f"{{tag}}.summary.csv")
        if ev.exists():
            shutil.copyfile(ev, OUT_RAW / f"{{tag}}.events.csv")
    shutil.rmtree(work, ignore_errors=True)
    return ok, out_m

# Pass 1: 2 branches per save in parallel across all cores!
p1_jobs = [(sv, r_i, P1_TEMPS[r_i]) for sv in SAVES for r_i in range(2)]
p1_res = {{}}
with concurrent.futures.ThreadPoolExecutor(max_workers=min(48, max(1, len(p1_jobs)))) as ex:
    futs = {{ex.submit(run_branch, sv, r_i, tv): (sv["group_id"], r_i) for sv, r_i, tv in p1_jobs}}
    for fut in concurrent.futures.as_completed(futs):
        gid, r_i = futs[fut]
        p1_res.setdefault(gid, {{}})[r_i] = fut.result()

# Adaptive Gate: spend +2 extra branches ONLY where Pass 1 is consequential!
p2_jobs = []
expanded_gids = []
for sv in SAVES:
    gid = sv["group_id"]
    pair = p1_res.get(gid, {{}})
    if 0 in pair and 1 in pair and pair[0][0] and pair[1][0]:
        m0, m1 = pair[0][1], pair[1][1]
        conseq = (
            (m0["won"] != m1["won"])
            or (m0["won"] or m1["won"])
            or (m0["alive"] != m1["alive"])
            or (m0["vtype"] != m1["vtype"])
            or (abs(m0["proxy"] - m1["proxy"]) >= THRESH)
        )
        if conseq:
            expanded_gids.append(gid)
            p2_jobs.append((sv, 2, P2_TEMPS[0]))
            p2_jobs.append((sv, 3, P2_TEMPS[1]))

p2_ok = 0
if p2_jobs:
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(48, max(1, len(p2_jobs)))) as ex:
        for ok, _ in ex.map(lambda j: run_branch(*j), p2_jobs):
            if ok:
                p2_ok += 1

p1_ok = sum(1 for d in p1_res.values() for ok, _ in d.values() if ok)
print(json.dumps({{"n_saves": len(SAVES), "n_expanded": len(expanded_gids), "p1_ok": p1_ok, "p2_ok": p2_ok}}))
"""
    t0 = time.monotonic()
    r = subprocess.run([*fleet._ssh_base(ip), f"python3 - <<'PY'\n{runner}\nPY"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Branch shard {shard_idx} ({vm['name']}) failed:\n{r.stderr[-600:]}")
    lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
    stats = json.loads(lines[-1])
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "scp", "-q", "-i", fleet.SSH_KEY,
            "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no",
            f"guido@{ip}:{rr}/branch_raw/*",
            str(local_raw_dir) + "/",
        ],
        check=True,
    )
    print(
        f"[save-branches] shard {shard_idx} ({vm['name']}): {stats['p1_ok']+stats['p2_ok']} games "
        f"(expanded {stats['n_expanded']}/{stats['n_saves']} consequential saves) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return stats


def cmd_collect_branches(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.save_manifest).read_text(encoding="utf-8"))
    save_dir = Path(args.save_manifest).parent / "saves"
    saves: List[Dict[str, Any]] = manifest["saves"]
    # Assign unique integer group_id per save so CRN GRPO groups strictly by exact save!
    for i, sv in enumerate(saves):
        sv["group_id"] = 950000 + i

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)

    run_id = f"savebr_{int(time.time())}_{os.getpid()}"
    off = max(0, min(int(args.fleet_offset), len(fleet.DEFAULT_FLEET) - 1))
    target_vms = list(fleet.DEFAULT_FLEET[off : off + max(1, min(args.vms, len(fleet.DEFAULT_FLEET) - off))])
    started_vms = list(target_vms)
    shard_stats: List[Dict[str, Any]] = []
    try:
        ready_vms: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_vms)) as ex:
            futs = {
                ex.submit(fleet._start_and_prepare_vm, n, z, binary=fleet.DEFAULT_BIN, checkpoint=ckpt, champion=None, run_id=run_id): (n, z)
                for n, z in target_vms
            }
            for fut in concurrent.futures.as_completed(futs):
                try:
                    res = fut.result()
                except Exception as exc:
                    print(f"[save-branches] WARN prep failed: {exc}", flush=True)
                    res = None
                if res and res.get("usable"):
                    ready_vms.append(res)
        if not ready_vms:
            raise RuntimeError("No Spot VMs came online for save branching!")

        sharded: List[List[Dict[str, Any]]] = [[] for _ in range(len(ready_vms))]
        for idx, sv in enumerate(saves):
            sharded[idx % len(ready_vms)].append(sv)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ready_vms)) as ex:
            futs = [
                ex.submit(
                    _collect_branches_shard,
                    ready_vms[i],
                    shard_idx=i,
                    saves=sharded[i],
                    save_dir=save_dir,
                    ckpt_name=ckpt.name,
                    local_raw_dir=raw_dir,
                    pass1_temps=(0.22, 0.34),
                    pass2_temps=(0.15, 0.42),
                    ret_diff_thresh=args.conseq_thresh,
                    iter_salt=args.iter_salt,
                )
                for i in range(len(ready_vms)) if sharded[i]
            ]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    shard_stats.append(fut.result())
                except Exception as exc:
                    print(f"[save-branches] WARN shard failed: {exc}", flush=True)
    finally:
        print(f"[save-branches] Unconditionally stopping {len(started_vms)} Spot VMs...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(started_vms)) as ex:
            list(ex.map(lambda nz: fleet._stop_vm(nz[0], nz[1]), started_vms))
        print("[save-branches] All Spot VMs STOPPED ($0.00/hr).", flush=True)

    # Pack exact same-save CRN GRPO `.npz` batch using fc_real_bnw_rl.py's exact non_time_v2 parser!
    rng = np.random.default_rng(950000 + args.iter_salt)
    all_recs: List[Dict[str, Any]] = []
    game_metas: List[Dict[str, Any]] = []
    seed_re = re.compile(r"([a-z]+)_s(\d+)_r(\d+)\.fct1\.gz$")
    for f in sorted(raw_dir.glob("*.fct1.gz")):
        m = seed_re.search(f.name)
        if not m:
            continue
        diff, g_num, rep_num = m.group(1), int(m.group(2)), int(m.group(3))
        stem = f.name[:-len(".fct1.gz")]
        G_by_turn, meta = bnw_rl.compute_turn_returns_from_game(
            raw_dir / f"{stem}.summary.csv",
            raw_dir / f"{stem}.events.csv",
            f,
            gamma_turn=args.gamma_turn,
            reward_mode="non_time_v2",
        )
        meta["diff"] = diff
        meta["seed"] = g_num
        meta["rep"] = rep_num
        game_metas.append(meta)
        recs = bnw_rl.parse_fct1_with_returns(
            f, G_by_turn, seed=g_num,
            unit_order_keep_prob=args.unit_keep_prob,
            micro_keep_prob=args.micro_keep_prob,
            rng=rng,
        )
        did = bnw_rl.DIFF_TO_ID.get(diff, 0)
        for rec in recs:
            rec["diff_id"] = did
        all_recs.extend(recs)

    if args.max_samples > 0 and len(all_recs) > args.max_samples:
        idx = rng.choice(len(all_recs), size=args.max_samples, replace=False)
        all_recs = [all_recs[int(i)] for i in idx]

    batch_npz = out_dir / "save_branches_rl_batch.npz"
    b_meta = bnw_rl.pack_rl_batch_npz(all_recs, batch_npz)

    by_diff: Dict[str, Dict[str, Any]] = {}
    for dname in sorted({g["diff"] for g in game_metas}):
        dg = [g for g in game_metas if g["diff"] == dname]
        by_seed: Dict[int, List[Dict[str, Any]]] = {}
        for g in dg:
            by_seed.setdefault(int(g["seed"]), []).append(g)
        multi = [gs for gs in by_seed.values() if len(gs) >= 2]
        win_var = sum(1 for gs in multi if len({bool(x["won"]) for x in gs}) > 1)
        out_var = sum(1 for gs in multi if len({(bool(x["won"]), str(x.get("vtype", "NONE"))) for x in gs}) > 1)
        by_diff[dname] = {
            "n": len(dg),
            "wins": sum(1 for g in dg if g["won"]),
            "nt_wins": sum(1 for g in dg if g["non_time_win"]),
            "time_wins": sum(1 for g in dg if g["won"] and not g["non_time_win"]),
            "unfinished": sum(1 for g in dg if g.get("vtype", "NONE") in ("NONE", "")),
            "n_groups": len(multi),
            "win_variance_rate": round(100.0 * win_var / max(1, len(multi)), 1) if multi else 0.0,
            "outcome_variance_rate": round(100.0 * out_var / max(1, len(multi)), 1) if multi else 0.0,
            "mean_bankr_t": round(float(np.mean([g["bankrupt_turns"] for g in dg])), 1),
        }

    tot_saves = sum(s.get("n_saves", 0) for s in shard_stats)
    tot_exp = sum(s.get("n_expanded", 0) for s in shard_stats)
    summary = {
        "checkpoint": str(ckpt),
        "n_saves_input": tot_saves,
        "n_saves_expanded_to_4": tot_exp,
        "consequential_rate_pct": round(100.0 * tot_exp / max(1, tot_saves), 1),
        "n_games": len(game_metas),
        "wins": sum(1 for g in game_metas if g["won"]),
        "non_time_wins": sum(1 for g in game_metas if g["non_time_win"]),
        "by_diff": by_diff,
        "batch": b_meta,
    }
    (out_dir / "branches_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Adaptive 2->4 Branch Backward Informative-Save Real-BNW RL")
    sub = ap.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("harvest")
    h.add_argument("--checkpoint", required=True)
    h.add_argument("--out-dir", required=True)
    h.add_argument("--seed-start", type=int, default=890001)
    h.add_argument("--n-deity", type=int, default=18)
    h.add_argument("--n-emperor", type=int, default=12)
    h.add_argument("--n-king", type=int, default=18)
    h.add_argument("--n-prince", type=int, default=12)
    h.add_argument("--vms", type=int, default=5)
    h.add_argument("--fleet-offset", type=int, default=1)

    b = sub.add_parser("collect-branches")
    b.add_argument("--checkpoint", required=True)
    b.add_argument("--save-manifest", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--conseq-thresh", type=float, default=0.18)
    b.add_argument("--iter-salt", type=int, default=1)
    b.add_argument("--gamma-turn", type=float, default=0.996)
    b.add_argument("--unit-keep-prob", type=float, default=0.22)
    b.add_argument("--micro-keep-prob", type=float, default=0.14)
    b.add_argument("--max-samples", type=int, default=140000)
    b.add_argument("--vms", type=int, default=6)
    b.add_argument("--fleet-offset", type=int, default=0)

    args = ap.parse_args(argv)
    if args.cmd == "harvest":
        return cmd_harvest(args)
    return cmd_collect_branches(args)


if __name__ == "__main__":
    raise SystemExit(main())
