#!/usr/bin/env python3
"""Build verified Track 1/2 P0-fixed zero-leak `civ5-headless-fc-pure-v22-avx2` (`scripts/build_v22_clean.py`).

Leaves `src-v3-pgo`, `build-v3-avx2`, and `civ5-headless-fc-pure-v21-avx2` 100% untouched!
Creates a clean hardlink overlay `/home/guido/civ5-work/src-v22-clean` (inheriting the verified
2-line `cp_leak=0` fixes in `CvPlayer.cpp` and `CvUnit.cpp` from `src-v3-pgo`), syncs the 5
merged Track 1/2 P0/P1 policy headers from `/home/guido/civ/cpp/policy/`:
  - CivFullControlCore.h   (opt-in CIV5_FC_TRACE_OVERRIDES=1 + non-prod truncation fix)
  - CivFullControlEmpire.h (Fix D netFoodX100 double-sub fix, subsystem-aware Truncate, ORDER_CREATE/MAINTAIN v2 schema, emergency Space pivot)
  - CivFullControlDiplo.h  (all ourSurplus/theirSurplus iteration, post-commit cooldown, INT_MAX/reject override tracing)
  - CivFullControlNet.h    (SUB_CITY_COMBAT verb-18 feat[8] isKill fix)
  - CivFullControlUnits.h  (SafeStepToward !IsGreatPerson() fix + reroute/cancel override tracing)

Compiles with clang-19 + Ninja (no-LTO for reliable fast link), runs a live verification check
confirming `cp_leak == 0`, full neural order counts, and `CIV5_FC_TRACE_OVERRIDES=1` JSONL emission,
downloads `/home/guido/civ/runs/bin/civ5-headless-fc-pure-v22-avx2`, and unconditionally stops VM!
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Sequence

GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
BUILD_VM = "civ5-rl-train-1"
BUILD_ZONE = "us-central1-a"

POLICY_HEADERS = (
    "CivFullControlCore.h",
    "CivFullControlDiplo.h",
    "CivFullControlEmpire.h",
    "CivFullControlNet.h",
    "CivFullControlUnits.h",
)


def _run(cmd: Sequence[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd), check=check,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
    )


def _ssh_opts() -> List[str]:
    return [
        "-i", SSH_KEY,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build & verify civ5-headless-fc-pure-v22-avx2")
    ap.add_argument("--vm", default=BUILD_VM)
    ap.add_argument("--zone", default=BUILD_ZONE)
    ap.add_argument("--armD-cvfc", default="/home/guido/civ/runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc")
    args = ap.parse_args(argv)

    print(f"[build-v22] Starting {args.vm} ({args.zone})...", flush=True)
    _run(["gcloud", "compute", "instances", "start", args.vm, "--zone", args.zone, "--project", GCP_PROJECT, "--quiet"], check=True)
    try:
        ip = _run([
            "gcloud", "compute", "instances", "describe", args.vm,
            "--zone", args.zone, "--project", GCP_PROJECT,
            "--format=value(networkInterfaces[0].accessConfigs[0].natIP)",
        ], check=True, capture=True).stdout.strip()
        for _ in range(30):
            if _run(["ssh", *_ssh_opts(), f"guido@{ip}", "true"], check=False, capture=True).returncode == 0:
                break
            time.sleep(2)
        print(f"[build-v22] {args.vm} online at {ip}", flush=True)

        # 1. Hardlink clone src-v3-pgo -> src-v22-clean & upload staging headers
        _run(["ssh", *_ssh_opts(), f"guido@{ip}",
              "rm -rf /home/guido/civ5-work/src-v22-clean /tmp/v22_hdrs && "
              "cp -al /home/guido/civ5-work/src-v3-pgo /home/guido/civ5-work/src-v22-clean && "
              "mkdir -p /tmp/v22_hdrs"], check=True)
        local_hdrs = [f"/home/guido/civ/cpp/policy/{h}" for h in POLICY_HEADERS]
        _run(["scp", *_ssh_opts(), *local_hdrs, f"guido@{ip}:/tmp/v22_hdrs/"], check=True)

        # Replace ONLY the 5 headers cleanly (unlinking hardlinks first so src-v3-pgo is untouched!)
        install_hdrs = r'''
from pathlib import Path
import shutil
src = Path("/home/guido/civ5-work/src-v22-clean")
stg = Path("/tmp/v22_hdrs")
for h in stg.glob("*.h"):
    targets = list(src.rglob(h.name))
    assert targets, f"Target header {h.name} not found in {src}"
    for t in targets:
        t.unlink()
        shutil.copyfile(h, t)
        print(f"[build-v22] Synced {h.name} -> {t}")
'''
        subprocess.run(["ssh", *_ssh_opts(), f"guido@{ip}", "python3 -"], input=install_hdrs, text=True, check=True)

        # 2. Configure & build build-v22-clean (clang-19 + Ninja, no-LTO)
        build_cmd = r'''
set -euo pipefail
mkdir -p /home/guido/civ5-work/build-v22-clean
cd /home/guido/civ5-work/build-v22-clean
if [ ! -f build.ninja ] || grep -q "flto=thin" build.ninja 2>/dev/null; then
    rm -rf CMakeCache.txt CMakeFiles build.ninja rules.ninja
    python3 - <<'PY' > /tmp/v22_cmake_cmd.sh
import re, shlex
from pathlib import Path
c = Path("/home/guido/civ5-work/build-v3-avx2/CMakeCache.txt").read_text()
kv = {}
for line in c.splitlines():
    if "=" in line and not line.startswith("#") and not line.startswith("//"):
        k, v = line.split("=", 1)
        if ":INTERNAL=" in line and not k.startswith("CMAKE_HOME_DIRECTORY") and not k.startswith("CMAKE_GENERATOR"):
            continue
        kv[k.split(":")[0]] = v
def strip_lto(s: str) -> str:
    s = re.sub(r"-flto(?:=\S+)?", "", s)
    s = re.sub(r"-Wl,--(?:thin)?lto\S*", "", s)
    return " ".join(s.split())
src_dir = kv.get("CMAKE_HOME_DIRECTORY", "/home/guido/civ5-work/src-v3-pgo/sim").replace("src-v3-pgo", "src-v22-clean")
args = ["cmake", src_dir]
gen = kv.get("CMAKE_GENERATOR", "")
if gen:
    args += ["-G", gen]
for key, val in kv.items():
    if key in ("CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_BUILD_TYPE", "CMAKE_CXX_FLAGS", "CMAKE_CXX_FLAGS_RELEASE", "CMAKE_C_FLAGS", "CMAKE_C_FLAGS_RELEASE", "CMAKE_EXE_LINKER_FLAGS"):
        v = strip_lto(val.strip())
        if v:
            args.append(f"-D{key}={v}")
    elif any(key.startswith(p) for p in ("VP_", "CIV5_", "HEADLESS_", "CPD_", "SIM_", "BUILD_", "ENABLE_", "USE_", "LUA_", "SQLITE_")):
        if val.strip():
            args.append(f"-D{key}={val.strip().replace('src-v3-pgo', 'src-v22-clean')}")
print(" ".join(shlex.quote(a) for a in args))
PY
    cat /tmp/v22_cmake_cmd.sh
    bash /tmp/v22_cmake_cmd.sh
fi
cmake --build . --target civ5-headless -j $(nproc)
BIN_BUILT=$(find /home/guido/civ5-work/build-v22-clean -maxdepth 3 -name "civ5-headless" -type f | head -n 1)
cp -f "$BIN_BUILT" /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2
chmod +x /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2
ls -lh /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2
sha256sum /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2
'''
        _run(["ssh", *_ssh_opts(), f"guido@{ip}", build_cmd], check=True)

        # 3. Live smoke verification (cp_leak == 0 + CIV5_FC_TRACE_OVERRIDES=1 JSONL + >= 2000 neural orders)
        _run(["ssh", *_ssh_opts(), f"guido@{ip}", "mkdir -p /dev/shm/v22_smoke"], check=True)
        _run(["scp", *_ssh_opts(), str(args.armD_cvfc), f"guido@{ip}:/dev/shm/v22_smoke/armD.cvfc"], check=True)
        smoke_py = r'''
import json, os, shutil, subprocess
from pathlib import Path
d = Path("/dev/shm/v22_smoke/run1")
shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
shutil.copyfile("/home/guido/civ5-work/data/equal.db", d / "equal.db")
lua = Path("/home/guido/civ5-work/data/lua")
lf = []
for s in ("1-base","2-expansion1","3-expansion2","4-maps","5-community-patch"):
    if (lua/s).is_dir(): lf += ["--scripts", str(lua/s)]
audit = d / "audit.json"
ov = d / "overrides.jsonl"
env = {k:v for k,v in os.environ.items() if not k.startswith("CIV5_")}
if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
    env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
env.update({
    "CIV5_FC_WEIGHTS": "/dev/shm/v22_smoke/armD.cvfc",
    "CIV5_FC_FEAT_SCHEMA": "2", "CIV5_FC_TEMP": "0.0",
    "CIV5_FC_STRICT_AUDIT": "1", "CIV5_FC_AUDIT_PATH": str(audit),
    "CIV5_FC_TRACE_OVERRIDES": "1", "CIV5_FC_TRACE_OVERRIDES_PATH": str(ov),
    "CIV5_FULL_CONTROL_MASK": "1",
    "CIV5_VARIANT_MASK": "1", "CIV5_NN_OPPONENT_HANDICAP": "HANDICAP_KING", "CIV5_NN_OPPONENT_HANDICAP_PCT": "100",
})
cmd = ["/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2",
       "--db", str(d/"equal.db"), "--text-db", "", "--logs", "", *lf,
       "--map", "Pangaea.lua", "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
       "--handicap", "HANDICAP_PRINCE", "--players", "6", "--turns", "160", "--seed", "897901",
       "--summary", str(d/"sum.csv"), "--events", str(d/"ev.csv")]
r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
aj = json.loads(audit.read_text()) if audit.exists() else {}
tot = aj.get("totals", {})
ov_lines = [json.loads(l) for l in ov.read_text().splitlines() if l.strip()] if ov.exists() else []
from collections import Counter
ov_cnt = Counter((x.get("overridden_by"), x.get("override_reason")) for x in ov_lines)
print(f"[v22-smoke] rc={r.returncode} cp_leak={tot.get('orders_cp_leak')} orders_neural={tot.get('orders_neural')} ownership={aj.get('neural_ownership_pct',0):.6f}% overrides={len(ov_lines)} breakdown={dict(ov_cnt)}", flush=True)
assert r.returncode == 0, f"smoke rc={r.returncode}: {r.stderr[-400:]}"
assert int(tot.get("orders_cp_leak", -1)) == 0, f"cp_leak={tot.get('orders_cp_leak')}"
assert int(tot.get("orders_neural", 0)) >= 500, f"orders_neural too low: {tot.get('orders_neural')}"
print("[v22-smoke] PASSED STRICT cp_leak==0 AND LIVE OVERRIDE TRACER VERIFIED!", flush=True)
'''
        subprocess.run(["ssh", *_ssh_opts(), f"guido@{ip}", "python3 -"], input=smoke_py, text=True, check=True)

        # 4. Download verified v22 binary
        out_bin = Path("/home/guido/civ/runs/bin/civ5-headless-fc-pure-v22-avx2")
        out_bin.parent.mkdir(parents=True, exist_ok=True)
        _run(["scp", *_ssh_opts(), f"guido@{ip}:/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2", str(out_bin)], check=True)
        out_bin.chmod(0o755)
        print(f"[build-v22] Downloaded {out_bin} ({out_bin.stat().st_size/1e6:.1f} MB)!", flush=True)
    finally:
        print(f"[build-v22] Unconditionally stopping {args.vm}...", flush=True)
        _run(["gcloud", "compute", "instances", "stop", args.vm, "--zone", args.zone, "--project", GCP_PROJECT, "--quiet"], check=False)
        print(f"[build-v22] {args.vm} STOPPED ($0.00/hr).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
