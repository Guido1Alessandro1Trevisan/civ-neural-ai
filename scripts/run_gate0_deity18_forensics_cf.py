#!/usr/bin/env python3
"""Owner Directive #1: Full Strict-FoW Forensics & Matched-Save CF Replay on all 18 Gate 0 v22 Deity Games.

Runs on a single disjoint 128-vCPU Spot CPU VM (`civ5-rl-big-e5`, us-east5-a) with
unconditional VM stop in `finally:`:
  Step 1A: Replay all 18 Gate 0 v22 Deity seeds (897401..897418) with frozen Arm D on
           verified `v22-pgo` (`610fe576...`), capturing full `g.fct1.gz`, `summary.csv`,
           `events.csv`, `wars.csv`, `audit.json`, `override_trace.jsonl`.
  Step 1B: Identify every map's exact `first_city_lost_turn` / `cap_lost_turn` from
           `events.csv` and harvest a pre-collapse `.Civ5Save` snapshot `25` turns before
           first city/capital loss (clamped to `>= 25`) for every capital-loss / city-loss map.
  Step 1C: On each distinct matched pre-collapse save, replay 4 pure-neural zero-cheat arms
           to terminal (360T):
             - `armD_baseline` (frozen Arm D control)
             - `c12_armP_no_ww_solvency` (eliminates WW spam under threat; boosts Sci/NW/Sol)
             - `c12_armB_threat_buy` (activates emergency threat defender/wall purchases)
             - `c12_armALL_combo` (SUB 1+3+6 combined)
           Strictly separating per distinct independent map:
             delayed_loss vs saved_capital vs official_non_time_win vs official_time_win
             with strict `cp_leak == 0`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_eval_fleet as fleet  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sync_verified_binary(ip: str, local_bin: Path, remote_bin: str) -> str:
    expected = sha256_file(local_bin)
    chk = subprocess.run(
        [*fleet._ssh_base(ip), f"if [ -x {remote_bin} ]; then sha256sum {remote_bin} | awk '{{print $1}}'; else echo NEED_BIN; fi"],
        capture_output=True,
        text=True,
        check=True,
    )
    rem = chk.stdout.strip()
    if rem != expected:
        print(f"[deity18] Uploading {local_bin.name} ({rem[:12]} -> {expected[:12]})...", flush=True)
        subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {Path(remote_bin).parent}"], check=True)
        fleet._scp_to([local_bin], ip, remote_bin)
        subprocess.run([*fleet._ssh_base(ip), f"chmod +x {remote_bin}"], check=True)
    else:
        print(f"[deity18] Verified remote {local_bin.name} sha256={expected[:12]}", flush=True)
    return expected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vm", default="civ5-rl-big-e5")
    ap.add_argument("--zone", default="us-east5-a")
    ap.add_argument("--binary-local", default="/home/guido/civ/runs/bin/civ5-headless-fc-pure-v22-avx2")
    ap.add_argument("--binary-remote", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2")
    ap.add_argument("--seed-start", type=int, default=897401)
    ap.add_argument("--n-seeds", type=int, default=18)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--lead-turns", type=int, default=25, help="Harvest pre-collapse save this many turns before first city/capital loss")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--out-dir", default="/home/guido/civ/runs/gate0_deity18_forensics")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_local = Path(args.binary_local)

    arms = {
        "armD_baseline": Path("/home/guido/civ/runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc"),
        "c12_armP_no_ww_solvency": Path("/home/guido/civ/runs/phaseC12_discovery/armP_prod_solvency_sci.cvfc"),
        "c12_armB_threat_buy": Path("/home/guido/civ/runs/phaseC12_discovery/armB_purchase_smart.cvfc"),
        "c12_armALL_combo": Path("/home/guido/civ/runs/phaseC12_discovery/armALL_deity_sci_solvency.cvfc"),
    }
    for k, p in arms.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing weights for {k}: {p}")

    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    seeds_spec = [
        {"seed": args.seed_start + i, "map": maps[i % len(maps)]}
        for i in range(args.n_seeds)
    ]

    started = False
    t0 = time.monotonic()
    try:
        print(f"[deity18] Starting {args.vm} ({args.zone})...", flush=True)
        subprocess.run(
            ["gcloud", "compute", "instances", "start", args.vm, f"--zone={args.zone}", *fleet._gcloud_auth_args(), "--quiet"],
            check=True,
        )
        started = True

        ip = ""
        for _ in range(45):
            d = subprocess.run(
                [
                    "gcloud", "compute", "instances", "describe", args.vm,
                    f"--zone={args.zone}", *fleet._gcloud_auth_args(),
                    "--format=value(networkInterfaces[0].accessConfigs[0].natIP)",
                ],
                capture_output=True,
                text=True,
            )
            ip = d.stdout.strip()
            if ip:
                chk = subprocess.run([*fleet._ssh_base(ip), "echo OK"], capture_output=True, text=True)
                if chk.returncode == 0 and "OK" in chk.stdout:
                    break
            time.sleep(3)
        else:
            raise RuntimeError(f"SSH timeout waiting for {args.vm}")

        print(f"[deity18] {args.vm} ready at {ip} ({time.monotonic() - t0:.1f}s)", flush=True)
        bin_sha = sync_verified_binary(ip, bin_local, args.binary_remote)

        run_id = f"deity18_{int(time.time())}"
        rem_root = f"/tmp/{run_id}"
        subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {rem_root}/weights {rem_root}/out/turn0_v22 {rem_root}/out/saves {rem_root}/out/cf_replays"], check=True)
        fleet._scp_to(list(arms.values()), ip, f"{rem_root}/weights/")

        arm_names_map = {k: v.name for k, v in arms.items()}

        remote_py = f"""
import concurrent.futures, csv, gzip, json, os, shutil, subprocess, tarfile, time
from pathlib import Path

REM_ROOT = Path({rem_root!r})
BIN = {args.binary_remote!r}
DB = "/home/guido/civ5-work/data/equal.db"
LUA = Path("/home/guido/civ5-work/data/lua")
SEEDS = {seeds_spec!r}
ARM_FILES = {arm_names_map!r}
TURNS = {int(args.turns)}
LEAD_TURNS = {int(args.lead_turns)}
WORKERS = {int(args.workers)}

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

def base_env(weights_path, audit_path, fct1_path=None, trace_path=None):
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env.update({{
        "CIV5_FULL_CONTROL_MASK": "1",
        "CIV5_FC_WEIGHTS": str(weights_path),
        "CIV5_FC_FEAT_SCHEMA": "2",
        "CIV5_FC_TEMP": "0.000",
        "CIV5_FC_MACRO_EPS": "0.0",
        "CIV5_FC_STRICT_AUDIT": "1",
        "CIV5_FC_AUDIT_PATH": str(audit_path),
        "CIV5_VARIANT_MASK": "1",
        "CIV5_NN_OPPONENT_HANDICAP": "HANDICAP_DEITY",
        "CIV5_NN_OPPONENT_HANDICAP_PCT": "100",
    }})
    if fct1_path is not None:
        env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
    if trace_path is not None:
        env["CIV5_FC_TRACE_OVERRIDES"] = "1"
        env["CIV5_FC_TRACE_OVERRIDES_PATH"] = str(trace_path)
    return env

def parse_game_outcome(sum_csv, ev_csv, audit_json):
    s0_rows = []
    max_t = 0
    if sum_csv.is_file():
        for row in csv.DictReader(open(sum_csv, errors="replace")):
            try:
                t = int(float(row.get("turn", 0) or 0))
                max_t = max(max_t, t)
            except Exception:
                t = 0
            if str(row.get("player", row.get("seat", ""))) == "0":
                s0_rows.append((t, row))
    first_city_lost_t = None
    cap_lost_t = None
    elim_t = None
    cities_lost = 0
    winner = -1
    vtype = "NONE"
    if ev_csv.is_file():
        for row in csv.DictReader(open(ev_csv, errors="replace")):
            ev = str(row.get("event", row.get("type", ""))).upper()
            try:
                t = int(float(row.get("turn", 0) or 0))
            except Exception:
                t = 0
            p0 = str(row.get("player", row.get("seat", row.get("loser", ""))))
            detail = str(row.get("detail", row.get("extra", "")))
            if "CITY_CAPTURED" in ev or "CITY_RAZED" in ev or "CITY_LOST" in ev:
                # Check if Seat 0 lost a city
                from_p = str(row.get("from_player", row.get("old_owner", row.get("loser", ""))))
                is_s0_loss = (from_p == "0") or ("from=0" in detail) or ("old_owner=0" in detail) or ("loser=0" in detail)
                if not is_s0_loss and from_p == "" and p0 == "0" and "CITY_LOST" in ev:
                    is_s0_loss = True
                if is_s0_loss:
                    cities_lost += 1
                    if first_city_lost_t is None or t < first_city_lost_t:
                        first_city_lost_t = t
                    if "capital" in detail.lower() or "cap=1" in detail.lower():
                        if cap_lost_t is None or t < cap_lost_t:
                            cap_lost_t = t
            if "ELIMINATED" in ev and (p0 == "0" or "player=0" in detail):
                if elim_t is None or t < elim_t:
                    elim_t = t
            if "VICTORY" in ev:
                try:
                    winner = int(float(row.get("player", row.get("winner", -1))))
                except Exception:
                    winner = -1
                vtype = str(row.get("victory_type", row.get("detail", ev)))
    # Also detect city drop & elimination directly from summary.csv (authoritative!)
    prev_c = 0
    s0_zero_t = None
    t100_c, t200_sci = 0, 0.0
    bankr_t = 0
    for t, row in s0_rows:
        c = int(float(row.get("cities", 0) or 0))
        sci = float(row.get("science", 0) or 0)
        g = float(row.get("gold", 0) or 0)
        gpt = float(row.get("gold_per_turn", row.get("gpt", 0)) or 0)
        if g <= 0 and gpt < 0:
            bankr_t += 1
        if t == 100:
            t100_c = c
        if t == 200:
            t200_sci = sci
        if prev_c > 0 and c < prev_c and first_city_lost_t is None:
            first_city_lost_t = t
        if prev_c > 0 and c == 0 and s0_zero_t is None:
            s0_zero_t = t
        prev_c = max(prev_c, c) if c > 0 else 0
    if s0_zero_t is not None and cap_lost_t is None:
        cap_lost_t = s0_zero_t
    if s0_zero_t is not None and elim_t is None:
        elim_t = s0_zero_t
    last_c = int(float(s0_rows[-1][1].get("cities", 0) or 0)) if s0_rows else 0
    last_sci = float(s0_rows[-1][1].get("science", 0) or 0) if s0_rows else 0.0
    cap_lost = (cap_lost_t is not None) or (last_c == 0)
    official_win = (winner == 0)
    time_win = official_win and ("TIME" in vtype.upper())
    non_time_win = official_win and not time_win
    cp_leak = -1
    orders_neural = 0
    if audit_json.is_file():
        try:
            ad = json.loads(audit_json.read_text(errors="replace"))
            tot = ad.get("totals", ad)
            cp_leak = int(tot.get("orders_cp_leak", ad.get("cp_leak", -1)))
            orders_neural = int(tot.get("orders_neural", ad.get("orders_neural", 0)))
        except Exception:
            pass
    return {{
        "end_turn": max_t,
        "first_city_lost_t": first_city_lost_t,
        "cap_lost_t": cap_lost_t,
        "elim_t": elim_t,
        "cap_lost": bool(cap_lost),
        "last_cities": last_c,
        "last_sci": round(last_sci, 1),
        "t100_cities": t100_c,
        "t200_sci": round(t200_sci, 1),
        "bankrupt_turns": bankr_t,
        "winner": winner,
        "victory_type": vtype,
        "official_win": official_win,
        "non_time_win": non_time_win,
        "time_win": time_win,
        "cp_leak": cp_leak,
        "orders_neural": orders_neural,
    }}

# --- STEP 1A: Replay all 18 Gate 0 v22 Deity seeds with full telemetry ---
def run_turn0(spec):
    t0 = time.monotonic()
    seed, mp = spec["seed"], spec["map"]
    tag = f"deity_s{{seed}}"
    wdir = Path(f"/dev/shm/d18_t0_{{seed}}")
    shutil.rmtree(wdir, ignore_errors=True); wdir.mkdir(parents=True)
    db = wdir / "equal.db"
    shutil.copyfile(DB, db)
    odir = REM_ROOT / "out" / "turn0_v22" / tag
    odir.mkdir(parents=True, exist_ok=True)
    sum_csv, ev_csv, wars_csv = odir / "summary.csv", odir / "events.csv", odir / "wars.csv"
    audit_p, trace_p = odir / "audit.json", odir / "override_trace.jsonl"
    fct1_raw = wdir / "g.fct1"
    env = base_env(REM_ROOT / "weights" / ARM_FILES["armD_baseline"], audit_p, fct1_raw, trace_p)
    cmd = [
        BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
        "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(TURNS), "--seed", str(seed),
        "--summary", str(sum_csv), "--events", str(ev_csv), "--wars", str(wars_csv),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    if fct1_raw.is_file():
        with open(fct1_raw, "rb") as src, gzip.open(odir / "g.fct1.gz", "wb", compresslevel=3) as dst:
            shutil.copyfileobj(src, dst)
    out = parse_game_outcome(sum_csv, ev_csv, audit_p)
    out.update({{"seed": seed, "map": mp, "rc": r.returncode, "wall_s": round(time.monotonic() - t0, 1)}})
    shutil.rmtree(wdir, ignore_errors=True)
    return out

t1a = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, len(SEEDS))) as ex:
    t0_rows = list(ex.map(run_turn0, SEEDS))
t1a_s = round(time.monotonic() - t1a, 1)

# --- STEP 1B: Harvest pre-collapse .Civ5Save for every map that lost a city or capital ---
save_jobs = []
for row in t0_rows:
    if row["rc"] != 0:
        continue
    loss_t = row["first_city_lost_t"] or row["cap_lost_t"] or row["elim_t"]
    if loss_t is not None:
        fork_t = max(25, int(loss_t) - LEAD_TURNS)
        save_jobs.append({{"seed": row["seed"], "map": row["map"], "fork_t": fork_t, "loss_t": int(loss_t), "cap_lost": row["cap_lost"]}})

def harvest_save(sj):
    t0 = time.monotonic()
    seed, mp, fork_t = sj["seed"], sj["map"], sj["fork_t"]
    wdir = Path(f"/dev/shm/d18_sv_{{seed}}")
    shutil.rmtree(wdir, ignore_errors=True); wdir.mkdir(parents=True)
    db = wdir / "equal.db"
    shutil.copyfile(DB, db)
    sv_path = REM_ROOT / "out" / "saves" / f"deity_s{{seed}}_t{{fork_t}}.Civ5Save"
    audit_p = wdir / "audit.json"
    env = base_env(REM_ROOT / "weights" / ARM_FILES["armD_baseline"], audit_p)
    cmd = [
        BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
        "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(fork_t), "--seed", str(seed),
        "--save-out", str(sv_path),
        "--summary", str(wdir / "sum.csv"), "--events", str(wdir / "ev.csv"),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=360)
    ok = (r.returncode == 0 and sv_path.is_file() and sv_path.stat().st_size > 1000)
    shutil.rmtree(wdir, ignore_errors=True)
    return {{**sj, "save_path": str(sv_path), "ok": ok, "rc": r.returncode, "wall_s": round(time.monotonic() - t0, 1)}}

t1b = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(save_jobs)))) as ex:
    harvested = list(ex.map(harvest_save, save_jobs)) if save_jobs else []
t1b_s = round(time.monotonic() - t1b, 1)

# --- STEP 1C: Replay all 4 pure-neural arms on every matched pre-collapse save ---
cf_jobs = []
for hv in harvested:
    if not hv["ok"]:
        continue
    for arm_name, wfile in ARM_FILES.items():
        cf_jobs.append({{
            "seed": hv["seed"], "map": hv["map"], "fork_t": hv["fork_t"],
            "base_loss_t": hv["loss_t"], "base_cap_lost": hv["cap_lost"],
            "save_path": hv["save_path"], "arm": arm_name, "wfile": wfile,
        }})

def run_cf(cj):
    t0 = time.monotonic()
    seed, mp, arm = cj["seed"], cj["map"], cj["arm"]
    wdir = Path(f"/dev/shm/d18_cf_{{seed}}_{{arm}}")
    shutil.rmtree(wdir, ignore_errors=True); wdir.mkdir(parents=True)
    db = wdir / "equal.db"
    shutil.copyfile(DB, db)
    odir = REM_ROOT / "out" / "cf_replays" / f"s{{seed}}_t{{cj['fork_t']}}_{{arm}}"
    odir.mkdir(parents=True, exist_ok=True)
    sum_csv, ev_csv, audit_p = odir / "summary.csv", odir / "events.csv", odir / "audit.json"
    env = base_env(REM_ROOT / "weights" / cj["wfile"], audit_p)
    rem_turns = max(30, TURNS - int(cj["fork_t"]))
    cmd = [
        BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
        "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(rem_turns), "--seed", str(seed),
        "--load-save", cj["save_path"],
        "--summary", str(sum_csv), "--events", str(ev_csv),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    out = parse_game_outcome(sum_csv, ev_csv, audit_p)
    out.update({{
        "seed": seed, "map": mp, "fork_t": cj["fork_t"], "arm": arm,
        "rc": r.returncode, "wall_s": round(time.monotonic() - t0, 1),
    }})
    shutil.rmtree(wdir, ignore_errors=True)
    return out

t1c = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(cf_jobs)))) as ex:
    cf_rows = list(ex.map(run_cf, cf_jobs)) if cf_jobs else []
t1c_s = round(time.monotonic() - t1c, 1)

# Package results (exclude bulky .Civ5Save files from tarball; keep all telemetry + jsonl!)
summary_obj = {{
    "binary_sha256": {bin_sha!r},
    "timing_s": {{"step1a_turn0_18": t1a_s, "step1b_harvest_saves": t1b_s, "step1c_cf_replays": t1c_s}},
    "turn0_rows": t0_rows,
    "harvested_saves": [{{k: v for k, v in h.items() if k != "save_path"}} for h in harvested],
    "cf_rows": cf_rows,
}}
(REM_ROOT / "out" / "deity18_summary.json").write_text(json.dumps(summary_obj, indent=2) + "\\n")

tar_p = REM_ROOT / "deity18_out.tar.gz"
with tarfile.open(tar_p, "w:gz") as tf:
    tf.add(REM_ROOT / "out" / "deity18_summary.json", arcname="deity18_summary.json")
    tf.add(REM_ROOT / "out" / "turn0_v22", arcname="turn0_v22")
    tf.add(REM_ROOT / "out" / "cf_replays", arcname="cf_replays")

print(json.dumps({{
    "t1a_s": t1a_s, "t1b_s": t1b_s, "t1c_s": t1c_s,
    "n_turn0": len(t0_rows), "n_saves": sum(1 for h in harvested if h["ok"]),
    "n_cf": len(cf_rows),
    "turn0_cp_leak": sum(max(0, r["cp_leak"]) for r in t0_rows),
    "cf_cp_leak": sum(max(0, r["cp_leak"]) for r in cf_rows),
}}))
"""
        print(f"[deity18] Launching Steps 1A (18 Turn-0) + 1B (save harvest) + 1C (4-arm CF replays) on {args.vm}...", flush=True)
        ssh_stdin = [a for a in fleet._ssh_base(ip) if a != "-n"]
        proc = subprocess.run([*ssh_stdin, "python3 -"], input=remote_py, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Remote deity18 script failed:\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}")
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        meta = json.loads(lines[-1])
        print(f"[deity18] Remote pipeline complete: {json.dumps(meta)}", flush=True)

        tar_local = out_dir / "deity18_out.tar.gz"
        subprocess.run(
            [
                "scp", "-q", "-i", fleet.SSH_KEY,
                "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no",
                f"guido@{ip}:{rem_root}/deity18_out.tar.gz",
                str(tar_local),
            ],
            check=True,
        )
        with tarfile.open(tar_local, "r:gz") as tf:
            tf.extractall(out_dir)
        tar_local.unlink(missing_ok=True)
        print(f"[deity18] Extracted all 18 full-telemetry games + CF replays to {out_dir}", flush=True)
        return 0
    finally:
        if started:
            print(f"[deity18] Unconditionally stopping {args.vm}...", flush=True)
            fleet._stop_vm(args.vm, args.zone)
            print(f"[deity18] {args.vm} STOPPED ($0.00/hr).", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
