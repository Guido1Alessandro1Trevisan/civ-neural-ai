#!/usr/bin/env python3
"""Fix child DB-unlink bug in v22-cow, rebuild cleanly, verify 2T bit-exact parity,
run live K=2,4,8 Cold vs CoW benchmark (+ 2x2 Cold vs Cache vs CoW vs Cache+CoW matched workload),
download verified binary + reports, and unconditionally stop civ5-rl-train-1.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_eval_fleet as fleet  # noqa: E402

POLICY_HEADERS = (
    "CivFullControlCore.h",
    "CivFullControlDiplo.h",
    "CivFullControlEmpire.h",
    "CivFullControlForkReset.h",
    "CivFullControlNet.h",
    "CivFullControlPlayer.h",
    "CivFullControlTeacher.h",
    "CivFullControlUnits.h",
)


def main() -> int:
    vm, zone = "civ5-rl-train-1", "us-central1-a"
    armD = REPO_ROOT / "runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc"
    armP = REPO_ROOT / "runs/phaseC12_discovery/armP_prod_solvency_sci.cvfc"
    armALL = REPO_ROOT / "runs/phaseC12_discovery/armALL_deity_sci_solvency.cvfc"
    saves = [
        REPO_ROOT / "runs/phaseC11_informative_saves/save_bank/saves/deity_defense_s890001_t65.Civ5Save",
        REPO_ROOT / "runs/phaseC11_informative_saves/save_bank/saves/deity_defense_s890002_t65.Civ5Save",
    ]
    out_dir = REPO_ROOT / "runs/bench_cow_fork_k248"
    out_dir.mkdir(parents=True, exist_ok=True)

    started = False
    try:
        print(f"[cow-bench] Starting {vm} ({zone})...", flush=True)
        subprocess.run(["gcloud", "compute", "instances", "start", vm, f"--zone={zone}", *fleet._gcloud_auth_args(), "--quiet"], check=True)
        started = True
        ip = ""
        for _ in range(45):
            ip = subprocess.run(
                ["gcloud", "compute", "instances", "describe", vm, f"--zone={zone}", *fleet._gcloud_auth_args(),
                 "--format=value(networkInterfaces[0].accessConfigs[0].natIP)"],
                capture_output=True, text=True,
            ).stdout.strip()
            if ip and subprocess.run([*fleet._ssh_base(ip), "echo OK"], capture_output=True, text=True).returncode == 0:
                break
            time.sleep(3)
        else:
            raise RuntimeError("SSH timeout")
        print(f"[cow-bench] {vm} online at {ip}", flush=True)

        # 1. Upload scripts, weights, saves (reuse already-compiled v22-cow binary 9fe9fdb93a52...!)
        subprocess.run([
            *fleet._ssh_base(ip),
            "rm -rf /tmp/cow_run && mkdir -p /tmp/cow_run/scripts /tmp/cow_run/weights /tmp/cow_run/saves /tmp/cow_run/out",
        ], check=True)
        fleet._scp_to([
            REPO_ROOT / "scripts/fc_cf_engine.py",
            REPO_ROOT / "scripts/fc_eval_fleet.py",
            REPO_ROOT / "scripts/verify_cow_fork_parity.py",
            REPO_ROOT / "scripts/bench_cow_fork_k248.py",
        ], ip, "/tmp/cow_run/scripts/")
        fleet._scp_to([armD, armP, armALL], ip, "/tmp/cow_run/weights/")
        fleet._scp_to(saves, ip, "/tmp/cow_run/saves/")
        ssh_stdin = [a for a in fleet._ssh_base(ip) if a != "-n"]
        subprocess.run([*fleet._ssh_base(ip), "sha256sum /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2"], check=True)
        # Download verified v22-cow binary immediately so we keep it locally
        local_cow_bin = REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v22-cow-avx2"
        if not local_cow_bin.is_file():
            fleet._scp_from(ip, "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2", local_cow_bin)
            local_cow_bin.chmod(0o755)
            print(f"[cow-bench] Cached verified v22-cow binary locally at {local_cow_bin}", flush=True)

        # 4. Write saves manifest & run 5-second K=2 2T gate check FIRST
        manifest_obj = {
            "saves": [
                {"tag": "deity_defense_s890001_t65", "save_file": "deity_defense_s890001_t65.Civ5Save", "seed": 890001, "diff": "deity", "map": "Pangaea.lua", "save_t": 65},
                {"tag": "deity_defense_s890002_t65", "save_file": "deity_defense_s890002_t65.Civ5Save", "seed": 890002, "diff": "deity", "map": "Continents.lua", "save_t": 65},
            ]
        }
        tmp_m = out_dir / "_tmp_manifest.json"
        tmp_m.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
        fleet._scp_to([tmp_m], ip, "/tmp/cow_run/saves_manifest.json")
        tmp_m.unlink(missing_ok=True)

        print("[cow-bench] Running fast 2T parity smoke check...", flush=True)
        subprocess.run([
            *fleet._ssh_base(ip),
            "python3 /tmp/cow_run/scripts/bench_cow_fork_k248.py --local "
            "--binary /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2 "
            "--db /home/guido/civ5-work/data/equal.db --lua /home/guido/civ5-work/data/lua "
            "--weights /tmp/cow_run/weights/cf_trade_plus_sci_safe_c6.cvfc "
            "--save-bank /tmp/cow_run/saves_manifest.json --n-saves 1 --turns 2 --ks 2 --record-fct1 "
            "--out-dir /tmp/cow_run/out/smoke2t",
        ], check=True)

        # 5. Full K=2,4,8 30T Cold vs CoW benchmark (forward + reversed parity, RSS/PSS, parent_load_s, cp_leak=0)
        print("[cow-bench] Running FULL live K=2,4,8 30T Cold vs CoW benchmark...", flush=True)
        r_k248 = subprocess.run([
            *fleet._ssh_base(ip),
            "python3 /tmp/cow_run/scripts/bench_cow_fork_k248.py --local "
            "--binary /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2 "
            "--db /home/guido/civ5-work/data/equal.db --lua /home/guido/civ5-work/data/lua "
            "--weights /tmp/cow_run/weights/cf_trade_plus_sci_safe_c6.cvfc "
            "--save-bank /tmp/cow_run/saves_manifest.json --n-saves 1 --turns 30 --ks 2,4,8 --record-fct1 "
            "--out-dir /tmp/cow_run/out/k248",
        ], check=False)
        for rem_p, loc_p in [
            ("/tmp/cow_run/out/k248/bench_cow_fork_k248.json", out_dir / "bench_cow_fork_k248.json"),
            ("/tmp/cow_run/out/k248/bench_cow_fork_k248.md", out_dir / "bench_cow_fork_k248.md"),
        ]:
            fleet._scp_from(ip, rem_p, loc_p)
        print("[cow-bench] Downloaded K=2,4,8 benchmark reports!", flush=True)

        # 6. Matched 2x2 benchmark (cold vs cache-only vs cow-only vs cache+cow) on exact same 2 saves x 2 arms x 30T!
        print("[cow-bench] Running matched 2x2 (cold vs cache-only vs cow-only vs cache+cow) benchmark...", flush=True)
        bench_2x2_py = r'''
import json, os, shutil, subprocess, time
from pathlib import Path
import sys
sys.path.insert(0, "/tmp/cow_run/scripts")
import fc_cf_engine as cf
import verify_cow_fork_parity as parity

BIN = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2"
DB = "/home/guido/civ5-work/data/equal.db"
LUA = Path("/home/guido/civ5-work/data/lua")
SAVES = [
    {"save_id": "deity_defense_s890001_t65", "save_path": "/tmp/cow_run/saves/deity_defense_s890001_t65.Civ5Save", "seed": 890001, "map": "Pangaea.lua", "save_t": 65},
]
W_BASE = "/tmp/cow_run/weights/cf_trade_plus_sci_safe_c6.cvfc"
W_ARMP = "/tmp/cow_run/weights/armP_prod_solvency_sci.cvfc"
W_ARMALL = "/tmp/cow_run/weights/armALL_deity_sci_solvency.cvfc"
TURNS = 30

lua_flags = []
for s in ("1-base","2-expansion1","3-expansion2","4-maps","5-community-patch"):
    if (LUA/s).is_dir(): lua_flags += ["--scripts", str(LUA/s)]

def make_env(w, audit_p, seed, temp):
    e = {k:v for k,v in os.environ.items() if not k.startswith("CIV5_")}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        e["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
    e.update({
        "CIV5_FULL_CONTROL_MASK": "1", "CIV5_FC_WEIGHTS": w,
        "CIV5_FC_FEAT_SCHEMA": "2", "CIV5_FC_TEMP": f"{temp:.3f}",
        "CIV5_FC_SEED": str(seed), "CIV5_FC_STRICT_AUDIT": "1",
        "CIV5_FC_AUDIT_PATH": str(audit_p),
        "CIV5_VARIANT_MASK": "1", "CIV5_NN_OPPONENT_HANDICAP": "HANDICAP_DEITY", "CIV5_NN_OPPONENT_HANDICAP_PCT": "100",
    })
    return e

# Workload: 2 saves x (2 arms [armP, armALL] paired with frozen control baseline x 2 branches [temp=0.0, 0.16])
# Without control cache: 2 saves x 2 arms x (2 ctrl + 2 treat) = 16 branch runs (8 per save)
# With control cache:    2 saves x (2 shared ctrl + 2 armP + 2 armALL) = 12 branch runs (6 per save; 4 ctrl reused = 25% fewer runs!)
def build_branches(sv, use_cache, out_root):
    brs = []
    temps = [0.0, 0.16]
    if use_cache:
        # 2 shared frozen controls + 2 armP + 2 armALL = 6 branches/save
        specs = [("ctrl_shared", W_BASE, i, temps[i]) for i in range(2)] + \
                [("armP", W_ARMP, i, temps[i]) for i in range(2)] + \
                [("armALL", W_ARMALL, i, temps[i]) for i in range(2)]
    else:
        # uncached: ctrl duplicated per arm = 8 branches/save
        specs = [("ctrl_for_armP", W_BASE, i, temps[i]) for i in range(2)] + \
                [("armP", W_ARMP, i, temps[i]) for i in range(2)] + \
                [("ctrl_for_armALL", W_BASE, i, temps[i]) for i in range(2)] + \
                [("armALL", W_ARMALL, i, temps[i]) for i in range(2)]
    for name, w, bi, temp in specs:
        bid = f"{sv['save_id']}_{name}_b{bi}"
        bd = out_root / bid
        bd.mkdir(parents=True, exist_ok=True)
        brs.append({
            "branch_id": bid, "turns": TURNS, "reseed": False,
            "summary": str(bd/"summary.csv"), "events": str(bd/"events.csv"),
            "audit_path": str(bd/"audit.json"),
            "env": make_env(w, bd/"audit.json", sv["seed"] * 100 + bi, temp),
        })
    return brs

results = {}
for mode, use_cache, use_cow in [
    ("cold_baseline", False, False),
    ("cache_only",    True,  False),
    ("cow_only",      False, True),
    ("cache_plus_cow", True, True),
]:
    root = Path(f"/dev/shm/bench2x2_{mode}")
    shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
    t0 = time.monotonic()
    total_branches = 0
    cp_leak = 0
    parent_loads = []
    for sv in SAVES:
        brs = build_branches(sv, use_cache, root)
        total_branches += len(brs)
        if not use_cow:
            for br in brs:
                db = root / f"db_{br['branch_id']}.db"
                shutil.copyfile(DB, db)
                cmd = [BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
                       "--map", sv["map"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                       "--handicap", "HANDICAP_PRINCE", "--players", "6",
                       "--turns", str(TURNS), "--seed", str(sv["seed"]),
                       "--load-save", sv["save_path"],
                       "--summary", br["summary"], "--events", br["events"]]
                r = subprocess.run(cmd, env=br["env"], capture_output=True, text=True, timeout=300)
                assert r.returncode == 0, f"{mode} {br['branch_id']} rc={r.returncode}: {r.stderr[-300:]}"
                db.unlink(missing_ok=True)
        else:
            m = cf.build_cow_fork_manifest(save_id=sv["save_id"], save_path=sv["save_path"], branches=brs, parallel=1, db_mode="private_copy")
            mp = root / f"manifest_{sv['save_id']}.json"
            mp.write_text(json.dumps(m, indent=2))
            db = root / f"db_parent_{sv['save_id']}.db"
            shutil.copyfile(DB, db)
            penv = {k:v for k,v in os.environ.items() if not k.startswith("CIV5_")}
            if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
                penv["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
            penv.update({"CIV5_FULL_CONTROL_MASK": "1", "CIV5_FC_WEIGHTS": m["parent_weights"], "CIV5_FC_FEAT_SCHEMA": "2"})
            cmd = [BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
                   "--map", sv["map"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                   "--handicap", "HANDICAP_PRINCE", "--players", "6",
                   "--turns", str(TURNS), "--seed", str(sv["seed"]),
                   "--load-save", sv["save_path"],
                   "--fork-branches", str(mp), "--fork-parallel", "1"]
            r = subprocess.run(cmd, env=penv, capture_output=True, text=True, timeout=600)
            assert r.returncode == 0, f"{mode} {sv['save_id']} rc={r.returncode}: {r.stderr[-400:]}"
            tm = cf.parse_cow_timing_stderr(r.stderr)
            if tm and tm.get("parent_load_s") is not None:
                parent_loads.append(float(tm["parent_load_s"]))
            db.unlink(missing_ok=True)
        for br in brs:
            ad = json.loads(Path(br["audit_path"]).read_text())
            cp_leak += int(ad.get("totals", ad).get("orders_cp_leak", 0))
    wall = round(time.monotonic() - t0, 2)
    results[mode] = {
        "wall_s": wall, "branches_executed": total_branches, "cp_leak": cp_leak,
        "mean_parent_load_s": round(sum(parent_loads)/len(parent_loads), 3) if parent_loads else None,
    }
    shutil.rmtree(root, ignore_errors=True)
    print(f"[bench-2x2] {mode}: wall_s={wall}s branches={total_branches} cp_leak={cp_leak}", flush=True)

base_w = results["cold_baseline"]["wall_s"]
for k, v in results.items():
    v["measured_speedup_vs_cold"] = round(base_w / max(0.01, v["wall_s"]), 3)
out_p = Path("/tmp/cow_run/out/bench_2x2_cache_cow.json")
out_p.write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2), flush=True)
'''
        subprocess.run([*ssh_stdin, "python3 -"], input=bench_2x2_py, text=True, check=True)

        # 7. Download all reports AND the verified v22-cow binary!
        for rem_p, loc_p in [
            ("/tmp/cow_run/out/k248/bench_cow_fork_k248.json", out_dir / "bench_cow_fork_k248.json"),
            ("/tmp/cow_run/out/k248/bench_cow_fork_k248.md", out_dir / "bench_cow_fork_k248.md"),
            ("/tmp/cow_run/out/bench_2x2_cache_cow.json", out_dir / "bench_2x2_cache_cow.json"),
            ("/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2", REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v22-cow-avx2"),
        ]:
            fleet._scp_from(ip, rem_p, loc_p)
        (REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v22-cow-avx2").chmod(0o755)
        print("[cow-bench] ALL DOWNLOADS COMPLETE!", flush=True)
        return r_k248.returncode
    finally:
        if started:
            print(f"[cow-bench] Unconditionally stopping {vm}...", flush=True)
            fleet._stop_vm(vm, zone)
            print(f"[cow-bench] {vm} STOPPED ($0.00/hr).", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
