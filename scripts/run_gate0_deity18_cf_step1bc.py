#!/usr/bin/env python3
"""Owner Directive #1 Steps 1B+1C: Harvest Pre-Collapse Saves & Run Matched-Save CF Replays on all 16 Gate 0 v22 Deity City/Capital-Loss Maps.

Uses `--save-turn <fork_t> --save-out <path> --turns <fork_t + 1>` on a single disjoint
128-vCPU Spot CPU VM (`civ5-rl-big-w4`, us-west4-a), replays 4 matched pure-neural arms
(`armD_baseline`, `c12_armP_no_ww_solvency`, `c12_armB_threat_buy`, `c12_armALL_combo`)
to terminal (360T), strictly separates delayed_loss vs saved_capital vs official_win
per distinct independent map with `cp_leak == 0`, and unconditionally stops VM in `finally:`.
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
        print(f"[deity18-cf] Uploading {local_bin.name} ({rem[:12]} -> {expected[:12]})...", flush=True)
        subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {Path(remote_bin).parent}"], check=True)
        fleet._scp_to([local_bin], ip, remote_bin)
        subprocess.run([*fleet._ssh_base(ip), f"chmod +x {remote_bin}"], check=True)
    else:
        print(f"[deity18-cf] Verified remote {local_bin.name} sha256={expected[:12]}", flush=True)
    return expected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vm", default="civ5-rl-big-w4")
    ap.add_argument("--zone", default="us-west4-a")
    ap.add_argument("--binary-local", default="/home/guido/civ/runs/bin/civ5-headless-fc-pure-v22-avx2")
    ap.add_argument("--binary-remote", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2")
    ap.add_argument("--step1a-summary", default="/home/guido/civ/runs/gate0_deity18_forensics/deity18_summary.json")
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--lead-turns", type=int, default=25)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--resume-remote-dir", default="", help="Optional existing /tmp/deity18cf_* dir to reuse saves & finished replays")
    ap.add_argument("--out-dir", default="/home/guido/civ/runs/gate0_deity18_forensics")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s1a = json.loads(Path(args.step1a_summary).read_text(encoding="utf-8"))

    save_jobs: List[Dict[str, Any]] = []
    for row in sorted(s1a["turn0_rows"], key=lambda x: int(x["seed"])):
        loss_t = row.get("first_city_lost_t") or row.get("cap_lost_t") or row.get("elim_t")
        if loss_t is not None:
            fork_t = max(25, int(loss_t) - int(args.lead_turns))
            save_jobs.append(
                {
                    "seed": int(row["seed"]),
                    "map": str(row["map"]),
                    "fork_t": fork_t,
                    "first_city_lost_t": int(loss_t),
                    "cap_lost_t": row.get("cap_lost_t"),
                    "cap_lost": bool(row.get("cap_lost", False)),
                }
            )
    print(f"[deity18-cf] Loaded {len(save_jobs)} distinct city/capital-loss maps ({sum(1 for j in save_jobs if j['cap_lost'])} capital losses)", flush=True)

    arms = {
        "armD_baseline": Path("/home/guido/civ/runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc"),
        "c12_armP_no_ww_solvency": Path("/home/guido/civ/runs/phaseC12_discovery/armP_prod_solvency_sci.cvfc"),
        "c12_armB_threat_buy": Path("/home/guido/civ/runs/phaseC12_discovery/armB_purchase_smart.cvfc"),
        "c12_armALL_combo": Path("/home/guido/civ/runs/phaseC12_discovery/armALL_deity_sci_solvency.cvfc"),
    }
    arm_names_map = {k: v.name for k, v in arms.items()}

    started = False
    t0 = time.monotonic()
    try:
        print(f"[deity18-cf] Starting {args.vm} ({args.zone})...", flush=True)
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

        print(f"[deity18-cf] {args.vm} ready at {ip} ({time.monotonic() - t0:.1f}s)", flush=True)
        bin_sha = sync_verified_binary(ip, Path(args.binary_local), args.binary_remote)

        run_id = f"deity18cf_{int(time.time())}"
        rem_root = args.resume_remote_dir.strip() or f"/tmp/{run_id}"
        subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {rem_root}/weights {rem_root}/out/saves {rem_root}/out/cf_replays"], check=True)
        fleet._scp_to(list(arms.values()), ip, f"{rem_root}/weights/")

        remote_py = f"""
import concurrent.futures, csv, json, os, shutil, subprocess, tarfile, time
from pathlib import Path

REM_ROOT = Path({rem_root!r})
BIN = {args.binary_remote!r}
DB = "/home/guido/civ5-work/data/equal.db"
LUA = Path("/home/guido/civ5-work/data/lua")
SAVE_JOBS = {save_jobs!r}
ARM_FILES = {arm_names_map!r}
TURNS = {int(args.turns)}
WORKERS = {int(args.workers)}

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

def base_env(weights_path, audit_path):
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
    return env

def parse_outcome(sum_csv, ev_csv, audit_json):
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
                from_p = str(row.get("from_player", row.get("old_owner", row.get("loser", ""))))
                is_s0_loss = (from_p == "0") or ("from=0" in detail) or ("old_owner=0" in detail) or ("loser=0" in detail)
                if not is_s0_loss and from_p == "" and p0 == "0" and "CITY_LOST" in ev:
                    is_s0_loss = True
                if is_s0_loss:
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
    prev_c = 0
    s0_zero_t = None
    t200_sci = 0.0
    bankr_t = 0
    for t, row in s0_rows:
        c = int(float(row.get("cities", 0) or 0))
        sci = float(row.get("science", 0) or 0)
        g = float(row.get("gold", 0) or 0)
        gpt = float(row.get("gold_per_turn", row.get("gpt", 0)) or 0)
        if g <= 0 and gpt < 0:
            bankr_t += 1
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
        "end_turn": max_t, "first_city_lost_t": first_city_lost_t,
        "cap_lost_t": cap_lost_t, "elim_t": elim_t, "cap_lost": bool(cap_lost),
        "last_cities": last_c, "last_sci": round(last_sci, 1), "t200_sci": round(t200_sci, 1),
        "bankrupt_turns": bankr_t, "winner": winner, "victory_type": vtype,
        "official_win": official_win, "non_time_win": non_time_win, "time_win": time_win,
        "cp_leak": cp_leak, "orders_neural": orders_neural,
    }}

def harvest_save(sj):
    t0 = time.monotonic()
    seed, mp, fork_t = sj["seed"], sj["map"], sj["fork_t"]
    sv_path = REM_ROOT / "out" / "saves" / f"deity_s{{seed}}_t{{fork_t}}.Civ5Save"
    if sv_path.is_file() and sv_path.stat().st_size > 1000:
        return {{**sj, "save_path": str(sv_path), "ok": True, "rc": 0, "wall_s": 0.0}}
    wdir = Path(f"/dev/shm/d18cf_sv_{{seed}}")
    shutil.rmtree(wdir, ignore_errors=True); wdir.mkdir(parents=True)
    db = wdir / "equal.db"
    shutil.copyfile(DB, db)
    env = base_env(REM_ROOT / "weights" / ARM_FILES["armD_baseline"], wdir / "audit.json")
    cmd = [
        BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
        "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(fork_t + 1), "--seed", str(seed),
        "--save-turn", str(fork_t), "--save-out", str(sv_path),
        "--summary", str(wdir / "sum.csv"), "--events", str(wdir / "ev.csv"),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    ok = (r.returncode == 0 and sv_path.is_file() and sv_path.stat().st_size > 1000)
    shutil.rmtree(wdir, ignore_errors=True)
    return {{**sj, "save_path": str(sv_path), "ok": ok, "rc": r.returncode, "wall_s": round(time.monotonic() - t0, 1)}}

t1b = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, len(SAVE_JOBS))) as ex:
    harvested = list(ex.map(harvest_save, SAVE_JOBS))
t1b_s = round(time.monotonic() - t1b, 1)

cf_jobs = []
for hv in harvested:
    if not hv["ok"]:
        continue
    for arm_name, wfile in ARM_FILES.items():
        cf_jobs.append({{
            "seed": hv["seed"], "map": hv["map"], "fork_t": hv["fork_t"],
            "save_path": hv["save_path"], "arm": arm_name, "wfile": wfile,
        }})

def run_cf(cj):
    t0 = time.monotonic()
    seed, mp, arm = cj["seed"], cj["map"], cj["arm"]
    odir = REM_ROOT / "out" / "cf_replays" / f"s{{seed}}_t{{cj['fork_t']}}_{{arm}}"
    odir.mkdir(parents=True, exist_ok=True)
    sum_csv, ev_csv, audit_p = odir / "summary.csv", odir / "events.csv", odir / "audit.json"
    if sum_csv.is_file() and audit_p.is_file() and sum_csv.stat().st_size > 200 and audit_p.stat().st_size > 50:
        out = parse_outcome(sum_csv, ev_csv, audit_p)
        out.update({{
            "seed": seed, "map": mp, "fork_t": cj["fork_t"], "arm": arm,
            "rc": 0, "wall_s": 0.0, "reused": True,
        }})
        return out
    wdir = Path(f"/dev/shm/d18cf_run_{{seed}}_{{arm}}")
    shutil.rmtree(wdir, ignore_errors=True); wdir.mkdir(parents=True)
    db = wdir / "equal.db"
    shutil.copyfile(DB, db)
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
    try:
        r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1200)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = 124
    out = parse_outcome(sum_csv, ev_csv, audit_p)
    out.update({{
        "seed": seed, "map": mp, "fork_t": cj["fork_t"], "arm": arm,
        "rc": rc, "wall_s": round(time.monotonic() - t0, 1),
    }})
    shutil.rmtree(wdir, ignore_errors=True)
    return out

t1c = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(cf_jobs)))) as ex:
    cf_rows = list(ex.map(run_cf, cf_jobs)) if cf_jobs else []
t1c_s = round(time.monotonic() - t1c, 1)

out_obj = {{
    "binary_sha256": {bin_sha!r},
    "timing_s": {{"step1b_harvest_saves": t1b_s, "step1c_cf_replays": t1c_s}},
    "harvested_saves": [{{k: v for k, v in h.items() if k != "save_path"}} for h in harvested],
    "cf_rows": cf_rows,
}}
(REM_ROOT / "out" / "deity18_cf_summary.json").write_text(json.dumps(out_obj, indent=2) + "\\n")

tar_p = REM_ROOT / "deity18_cf_out.tar.gz"
with tarfile.open(tar_p, "w:gz") as tf:
    tf.add(REM_ROOT / "out" / "deity18_cf_summary.json", arcname="deity18_cf_summary.json")
    tf.add(REM_ROOT / "out" / "cf_replays", arcname="cf_replays")

print(json.dumps({{
    "t1b_s": t1b_s, "t1c_s": t1c_s,
    "n_saves_ok": sum(1 for h in harvested if h["ok"]),
    "n_cf_ok": sum(1 for r in cf_rows if r["rc"] == 0),
    "cf_cp_leak": sum(max(0, r["cp_leak"]) for r in cf_rows),
}}))
"""
        print(f"[deity18-cf] Launching Step 1B ({len(save_jobs)} saves) + Step 1C ({len(save_jobs)*4} matched CF replays) on {args.vm}...", flush=True)
        ssh_stdin = [a for a in fleet._ssh_base(ip) if a != "-n"]
        proc = subprocess.run([*ssh_stdin, "python3 -"], input=remote_py, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Remote deity18-cf failed:\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}")
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        meta = json.loads(lines[-1])
        print(f"[deity18-cf] Complete: {json.dumps(meta)}", flush=True)

        tar_local = out_dir / "deity18_cf_out.tar.gz"
        subprocess.run(
            [
                "scp", "-q", "-i", fleet.SSH_KEY,
                "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no",
                f"guido@{ip}:{rem_root}/deity18_cf_out.tar.gz",
                str(tar_local),
            ],
            check=True,
        )
        with tarfile.open(tar_local, "r:gz") as tf:
            tf.extractall(out_dir)
        tar_local.unlink(missing_ok=True)
        print(f"[deity18-cf] Extracted matched CF replays to {out_dir}", flush=True)
        return 0
    finally:
        if started:
            print(f"[deity18-cf] Unconditionally stopping {args.vm}...", flush=True)
            fleet._stop_vm(args.vm, args.zone)
            print(f"[deity18-cf] {args.vm} STOPPED ($0.00/hr).", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
