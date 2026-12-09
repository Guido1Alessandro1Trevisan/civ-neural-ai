#!/usr/bin/env python3
"""Build & Strict Bit-Exact Parity Gate-0 Verify `v25_3` X-Ray Telemetry Binary.

Verifies:
  1. Applies `cpp/patches/v25_3_xray_events.diff` cleanly onto `src-v23-deb12` on `civ5-rl-train-1`
     (purely additive sparse `events.csv` telemetry: true `dow` declarer, `tech`, `building`,
     `project`, `ss_part_added`, `city_found`, `gp_born`, and `unit_killed` with `domain|unit_class|embarked`).
  2. Incremental Ninja build in `build-v23-deb12` -> `runs/bin/civ5-headless-fc-pure-v25_3-avx2`
     with `max_glibc <= (2, 36)` and verified SHA256.
  3. Paired 3-seed Gate-0 (`v25_2` vs `v25_3` on `s16m_v3` across Pangaea + Continents + Archipelago):
     - `all_rc0 == True`, `cp_leak == 0`
     - 100% byte-for-byte identical `summary.csv` on every seed (zero gameplay/RNG/feature/policy drift!)
     - Non-zero authoritative X-Ray events (`dow` including `declarer != 0` attacking `target == 0`,
       `tech`, `building`, `gp_born`, `city_found`, `unit_killed`).
  4. Unconditionally STOPS `civ5-rl-train-1` and releases its VM claim in `finally`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval_fleet as fleet  # noqa: E402

OWNER = "xray_v25_3_build"
CLAIM_TTL = 1800
BUILD_VM = ("civ5-rl-train-1", "us-central1-a")

PATCH_DIFF = REPO_ROOT / "cpp/patches/v25_3_xray_events.diff"
LOCAL_BIN_DIR = REPO_ROOT / "runs/bin"
LOCAL_V25_2_BIN = LOCAL_BIN_DIR / "civ5-headless-fc-pure-v25_2-avx2"
LOCAL_V25_3_BIN = LOCAL_BIN_DIR / "civ5-headless-fc-pure-v25_3-avx2"
S16M_V3_CVFC = REPO_ROOT / "runs/fast_screens/s16m_ties_v25_merge/s16m_v3_ties70_v3_v2_v1.cvfc"
OUT_DIR = REPO_ROOT / "runs/v25_3_gate0"

PAIRED_SEEDS: List[Tuple[int, str, str, int]] = [
    (925301, "Pangaea.lua", "HANDICAP_EMPEROR", 260),
    (925302, "Continents.lua", "HANDICAP_KING", 260),
    (925303, "Archipelago.lua", "HANDICAP_EMPEROR", 260),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def claim_vm(vm: str, note: str) -> None:
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/fc_lab_coord.py"),
            "claim",
            vm,
            "--owner",
            OWNER,
            "--ttl",
            str(CLAIM_TTL),
            "--pid",
            str(os.getpid()),
            "--note",
            note,
        ],
        check=True,
    )


def release_vm(vm: str) -> None:
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/fc_lab_coord.py"),
            "release",
            vm,
            "--owner",
            OWNER,
        ],
        check=False,
    )


def start_vm_wait_ssh(vm: str, zone: str) -> str:
    print(f"[v25_3] Starting {vm} ({zone})...", flush=True)
    subprocess.run(
        ["gcloud", "compute", "instances", "start", vm, f"--zone={zone}", *fleet._gcloud_auth_args(), "--quiet"],
        check=True,
    )
    ip = ""
    for _ in range(30):
        r = subprocess.run(
            [
                "gcloud",
                "compute",
                "instances",
                "describe",
                vm,
                f"--zone={zone}",
                *fleet._gcloud_auth_args(),
                "--format=value(networkInterfaces[0].networkIP)",
            ],
            capture_output=True,
            text=True,
        )
        ip = (r.stdout or "").strip()
        if ip:
            break
        time.sleep(2)
    if not ip:
        raise RuntimeError(f"Could not resolve internal IP for {vm}")
    for _ in range(45):
        r = subprocess.run([*fleet._ssh_base(ip), "echo OK"], capture_output=True, text=True)
        if r.returncode == 0 and "OK" in (r.stdout or ""):
            print(f"[v25_3] {vm} online at {ip}", flush=True)
            return ip
        time.sleep(2)
    raise RuntimeError(f"SSH timeout on {vm} ({ip})")


def stop_vm_verify(vm: str, zone: str) -> str:
    print(f"[v25_3] Stopping {vm} ({zone})...", flush=True)
    subprocess.run(
        ["gcloud", "compute", "instances", "stop", vm, f"--zone={zone}", *fleet._gcloud_auth_args(), "--quiet"],
        check=False,
    )
    status = "UNKNOWN"
    for _ in range(40):
        r = subprocess.run(
            [
                "gcloud",
                "compute",
                "instances",
                "describe",
                vm,
                f"--zone={zone}",
                *fleet._gcloud_auth_args(),
                "--format=value(status)",
            ],
            capture_output=True,
            text=True,
        )
        status = (r.stdout or "").strip()
        if status == "TERMINATED":
            break
        time.sleep(2)
    print(f"[v25_3] {vm} status={status}", flush=True)
    return status


def run_ssh_py(ip: str, code: str) -> str:
    ssh_stdin = [a for a in fleet._ssh_base(ip) if a != "-n"]
    r = subprocess.run([*ssh_stdin, "python3 -"], input=code, text=True, capture_output=True)
    if r.stdout:
        print(r.stdout, end="", flush=True)
    if r.stderr:
        print(r.stderr, end="", file=sys.stderr, flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"Remote python failed on {ip} (rc={r.returncode})")
    return r.stdout


def build_and_verify(ip: str, vm: str) -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assert PATCH_DIFF.is_file(), f"Missing patch: {PATCH_DIFF}"
    assert LOCAL_V25_2_BIN.is_file(), f"Missing v25_2 baseline binary: {LOCAL_V25_2_BIN}"
    assert S16M_V3_CVFC.is_file(), f"Missing weights: {S16M_V3_CVFC}"

    subprocess.run(
        [*fleet._ssh_base(ip), "mkdir -p /tmp/v25_3_stg/weights /tmp/v25_3_stg/runs /home/guido/civ5-work/bin"],
        check=True,
    )
    fleet._scp_to([PATCH_DIFF], ip, "/tmp/v25_3_stg/")
    fleet._scp_to([S16M_V3_CVFC], ip, "/tmp/v25_3_stg/weights/")

    # Ensure v25_2 baseline binary exists on build VM
    ref_v25_2_sha = sha256_file(LOCAL_V25_2_BIN)
    remote_v25_2 = f"/home/guido/civ5-work/bin/{LOCAL_V25_2_BIN.name}"
    chk = subprocess.run(
        [*fleet._ssh_base(ip), f"if [ -x {remote_v25_2} ]; then sha256sum {remote_v25_2} | awk '{{print $1}}'; else echo MISS; fi"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if chk != ref_v25_2_sha:
        fleet._scp_to([LOCAL_V25_2_BIN], ip, "/home/guido/civ5-work/bin/")
        subprocess.run([*fleet._ssh_base(ip), f"chmod +x {remote_v25_2}"], check=True)

    remote_v25_3 = f"/home/guido/civ5-work/bin/{LOCAL_V25_3_BIN.name}"
    build_py = f"""
import hashlib, json, os, shutil, subprocess, time
from pathlib import Path

work = Path("/home/guido/civ5-work")
src = work / "src-v23-deb12"
bld = work / "build-v23-deb12"
patch_file = Path("/tmp/v25_3_stg/{PATCH_DIFF.name}")

assert src.is_dir() and (bld / "build.ninja").is_file(), "Missing src-v23-deb12 / build-v23-deb12"

# Apply patch idempotently (skip if CivXrayHooks.h already applied)
hooks_h = src / "cpd/CvGameCoreDLL_Expansion2/CivXrayHooks.h"
if not hooks_h.is_file():
    rp = subprocess.run(["patch", "-p1", "-d", str(src), "-i", str(patch_file)], capture_output=True, text=True)
    if rp.returncode != 0:
        raise RuntimeError(f"patch failed: {{rp.stdout}} {{rp.stderr}}")

t0 = time.monotonic()
nproc = str(os.cpu_count() or 64)
rb = subprocess.run(["cmake", "--build", str(bld), "--target", "civ5-headless", "-j", nproc], capture_output=True, text=True)
if rb.returncode != 0:
    print("STDOUT:", rb.stdout[-4000:])
    print("STDERR:", rb.stderr[-4000:])
    raise RuntimeError("Incremental Ninja build failed")
build_s = round(time.monotonic() - t0, 2)

built = next(bld.rglob("civ5-headless"))
dst = Path({remote_v25_3!r})
shutil.copyfile(built, dst)
dst.chmod(0o755)
sha = hashlib.sha256(dst.read_bytes()).hexdigest()
glibc_syms = subprocess.run(
    ["bash", "-lc", f"readelf -V {{dst}} 2>/dev/null | grep -oE 'GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?' | sort -u"],
    capture_output=True, text=True,
).stdout.splitlines()
max_glibc = sorted([tuple(int(x) for x in s.split("_")[1].split(".")) for s in glibc_syms])[-1] if glibc_syms else (0, 0)
assert max_glibc <= (2, 36), f"GLIBC too new: {{max_glibc}}"
print("JSON_BUILD_META:" + json.dumps({{"build_s": build_s, "v25_3_sha": sha, "bytes": dst.stat().st_size, "max_glibc": list(max_glibc)}}))
"""
    out_bld = run_ssh_py(ip, build_py)
    bld_meta = json.loads(next(ln[len("JSON_BUILD_META:"):] for ln in reversed(out_bld.splitlines()) if ln.startswith("JSON_BUILD_META:")))

    LOCAL_BIN_DIR.mkdir(parents=True, exist_ok=True)
    fleet._scp_from(ip, remote_v25_3, LOCAL_V25_3_BIN)
    LOCAL_V25_3_BIN.chmod(0o755)
    local_sha = sha256_file(LOCAL_V25_3_BIN)
    assert local_sha == bld_meta["v25_3_sha"], f"SHA mismatch: {local_sha} != {bld_meta['v25_3_sha']}"

    weights_remote = f"/tmp/v25_3_stg/weights/{S16M_V3_CVFC.name}"
    gate0_py = f"""
import concurrent.futures, csv, hashlib, json, os, shutil, subprocess, time
from collections import Counter
from pathlib import Path

work = Path("/home/guido/civ5-work")
lua = work / "data" / "lua"
lf = []
for s in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (lua / s).is_dir():
        lf += ["--scripts", str(lua / s)]

OUT = Path("/tmp/v25_3_stg/runs")
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)

def run_one(arm: str, binary: str, seed: int, map_name: str, opp_hcap: str, turns: int) -> dict:
    tag = f"{{arm}}_{{map_name.replace('.lua','').lower()}}_{{seed}}"
    gdir = OUT / tag
    gdir.mkdir(parents=True, exist_ok=True)
    db_dst = gdir / "equal.db"
    shutil.copyfile(work / "data" / "equal.db", db_dst)
    sum_p, ev_p, wars_p, aud_p = gdir / "summary.csv", gdir / "events.csv", gdir / "wars.csv", gdir / "audit.json"
    cmd = [
        binary, "--db", str(db_dst), "--text-db", "", "--logs", "", *lf,
        "--map", map_name, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6", "--turns", str(turns), "--seed", str(seed),
        "--summary", str(sum_p), "--events", str(ev_p), "--wars", str(wars_p),
    ]
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env.update({{
        "CIV5_FULL_CONTROL_MASK": "1",
        "CIV5_FC_WEIGHTS": {weights_remote!r},
        "CIV5_FC_FEAT_SCHEMA": "2",
        "CIV5_FC_TEMP": "0.000",
        "CIV5_FC_AUDIT_PATH": str(aud_p),
        "CIV5_FC_V23_INTERFACE": "1",
        "CIV5_FC_V24_PLAN_PERSIST": "1",
        "CIV5_FC_V24_PLAN_EMA": "0.15",
        "CIV5_FC_V24_RIVAL_OBS": "1",
        "CIV5_FC_V25_NAVAL_ECON": "1",
        "CIV5_FC_V25_SAFE_EMERG_SS": "0",
        "CIV5_VARIANT_MASK": "1",
        "CIV5_NN_OPPONENT_HANDICAP": opp_hcap,
        "CIV5_NN_OPPONENT_HANDICAP_PCT": "100",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }})
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    db_dst.unlink(missing_ok=True)
    cp_leak = -1
    if aud_p.is_file():
        ad = json.loads(aud_p.read_text(encoding="utf-8"))
        cp_leak = int((ad.get("totals") or {{}}).get("orders_cp_leak", ad.get("cp_leak", -1)))
    sb = sum_p.read_bytes() if sum_p.is_file() else b""
    ev_c = Counter()
    dow_rec = 0
    if ev_p.is_file():
        with open(ev_p, "r", encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                et = (row.get("type") or "").strip().lower()
                ev_c[et] += 1
                if et == "dow" and int(row.get("a", -1)) != 0 and int(row.get("b", -1)) == 0:
                    dow_rec += 1
    return {{
        "arm": arm, "seed": seed, "map": map_name, "rc": r.returncode, "cp_leak": cp_leak,
        "summary_sha256": hashlib.sha256(sb).hexdigest(), "summary_bytes": len(sb),
        "ev_counts": dict(ev_c), "dow_rec_s0": dow_rec,
    }}

jobs = []
for s, m, h, t in {PAIRED_SEEDS!r}:
    jobs.append(("v25_2", {remote_v25_2!r}, s, m, h, t))
    jobs.append(("v25_3", {remote_v25_3!r}, s, m, h, t))

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    res = [f.result() for f in [ex.submit(run_one, *j) for j in jobs]]

by = {{(r["arm"], r["seed"]): r for r in res}}
assert all(r["rc"] == 0 and r["cp_leak"] == 0 for r in res), f"RC/leak failure: {{res}}"
parity = []
tot_ev = Counter()
dow_rec_tot = 0
for s, m, h, t in {PAIRED_SEEDS!r}:
    r2, r3 = by[("v25_2", s)], by[("v25_3", s)]
    exact = (r2["summary_sha256"] == r3["summary_sha256"]) and (r2["summary_bytes"] > 0)
    assert exact, f"Bit-exact parity failed on seed {{s}}: {{r2['summary_sha256']}} != {{r3['summary_sha256']}}"
    parity.append({{"seed": s, "map": m, "bit_exact": exact, "sha": r3["summary_sha256"]}})
    tot_ev.update(r3["ev_counts"])
    dow_rec_tot += r3["dow_rec_s0"]
for req in ("dow", "tech", "building", "gp_born", "city_found", "unit_killed"):
    assert tot_ev.get(req, 0) > 0, f"Missing X-Ray event {{req}}"
assert dow_rec_tot > 0, "Expected at least one dow with declarer != 0 attacking seat 0"
print("JSON_GATE0:" + json.dumps({{"parity": parity, "ev_counts": dict(tot_ev), "dow_rec_s0": dow_rec_tot}}))
"""
    out_g0 = run_ssh_py(ip, gate0_py)
    g0_meta = json.loads(next(ln[len("JSON_GATE0:"):] for ln in reversed(out_g0.splitlines()) if ln.startswith("JSON_GATE0:")))
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "binary_path": str(LOCAL_V25_3_BIN),
        "binary_sha256": local_sha,
        "build_meta": bld_meta,
        "gate0": g0_meta,
    }
    (OUT_DIR / "gate0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    vm, zone = BUILD_VM
    claim_vm(vm, "Build and Gate-0 bit-exact verify v25_3 X-Ray telemetry binary")
    try:
        ip = start_vm_wait_ssh(vm, zone)
        build_and_verify(ip, vm)
        return 0
    finally:
        try:
            stop_vm_verify(vm, zone)
        finally:
            release_vm(vm)


if __name__ == "__main__":
    raise SystemExit(main())
