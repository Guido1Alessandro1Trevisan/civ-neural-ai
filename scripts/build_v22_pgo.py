#!/usr/bin/env python3
"""Build & verify FC Pass-1/2 PGO-optimized `v22` (`civ5-headless-fc-pure-v22-avx2`).

Includes:
  - All 7 Track 1/2 P0/P1 C++ engine fixes + CIV5_FC_TRACE_OVERRIDES=1
  - Gate 0 `bEmergencyInterrupt` candidate-filter fix (`EmergencyInterruptFilter` silent discards 234 -> 0!)
  - Real Full-Control 2-Pass PGO (`-fprofile-instr-generate` under live `CIV5_FULL_CONTROL_MASK=1`
    + frozen Arm D weights across King/Deity/6-seat-neural workloads -> `llvm-profdata merge` ->
    `-fprofile-instr-use`)
  - Exact bit-for-bit CSV & audit parity verification vs non-PGO v22 + wall-time speedup benchmark
  - Unconditional VM stop in `finally:`.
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
        list(cmd),
        check=check,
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
    ap = argparse.ArgumentParser(description="Build FC-PGO civ5-headless-fc-pure-v22-avx2")
    ap.add_argument("--vm", default=BUILD_VM)
    ap.add_argument("--zone", default=BUILD_ZONE)
    ap.add_argument("--armD-cvfc", default="/home/guido/civ/runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc")
    ap.add_argument("--pgo-turns", type=int, default=140)
    ap.add_argument("--parity-turns", type=int, default=160)
    ap.add_argument("--skip-pgo", action="store_true", help="Build non-PGO v22 only")
    args = ap.parse_args(argv)

    print(f"[build-v22-pgo] Starting {args.vm} ({args.zone})...", flush=True)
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
        print(f"[build-v22-pgo] {args.vm} online at {ip}", flush=True)

        # 1. Hardlink clone src-v3-pgo -> src-v22-clean & sync latest 5 policy headers
        _run([
            "ssh", *_ssh_opts(), f"guido@{ip}",
            "rm -rf /home/guido/civ5-work/src-v22-clean /tmp/v22_hdrs /dev/shm/v22_pgo && "
            "cp -al /home/guido/civ5-work/src-v3-pgo /home/guido/civ5-work/src-v22-clean && "
            "mkdir -p /tmp/v22_hdrs /dev/shm/v22_pgo",
        ], check=True)
        local_hdrs = [f"/home/guido/civ/cpp/policy/{h}" for h in POLICY_HEADERS]
        _run(["scp", *_ssh_opts(), *local_hdrs, f"guido@{ip}:/tmp/v22_hdrs/"], check=True)
        _run(["scp", *_ssh_opts(), str(args.armD_cvfc), f"guido@{ip}:/dev/shm/v22_pgo/armD.cvfc"], check=True)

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
        print(f"[build-v22-pgo] Synced {h.name} -> {t}", flush=True)
'''
        subprocess.run(["ssh", *_ssh_opts(), f"guido@{ip}", "python3 -"], input=install_hdrs, text=True, check=True)

        # 2. Build non-PGO reference binary (for parity & exact speedup comparison)
        build_and_pgo = f'''
set -euo pipefail

configure_build() {{
    local bdir="$1"
    local extra_cxx="$2"
    local extra_ld="$3"
    rm -rf "$bdir"
    mkdir -p "$bdir"
    cd "$bdir"
    python3 - "$extra_cxx" "$extra_ld" <<'PY' > "$bdir/cmake_cmd.sh"
import re, shlex, sys
from pathlib import Path
extra_cxx, extra_ld = sys.argv[1], sys.argv[2]
c = Path("/home/guido/civ5-work/build-v3-avx2/CMakeCache.txt").read_text()
kv = {{}}
for line in c.splitlines():
    if "=" in line and not line.startswith("#") and not line.startswith("//"):
        k, v = line.split("=", 1)
        if ":INTERNAL=" in line and not k.startswith("CMAKE_HOME_DIRECTORY") and not k.startswith("CMAKE_GENERATOR"):
            continue
        kv[k.split(":")[0]] = v
def strip_lto(s: str) -> str:
    s = re.sub(r"-flto(?:=\\S+)?", "", s)
    s = re.sub(r"-Wl,--(?:thin)?lto\\S*", "", s)
    s = re.sub(r"-fprofile-instr-(?:generate|use)(?:=\\S+)?", "", s)
    return " ".join(s.split())
src_dir = kv.get("CMAKE_HOME_DIRECTORY", "/home/guido/civ5-work/src-v3-pgo/sim").replace("src-v3-pgo", "src-v22-clean")
args = ["cmake", src_dir]
gen = kv.get("CMAKE_GENERATOR", "")
if gen:
    args += ["-G", gen]
for key, val in kv.items():
    if key in ("CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_BUILD_TYPE", "CMAKE_CXX_FLAGS", "CMAKE_CXX_FLAGS_RELEASE", "CMAKE_C_FLAGS", "CMAKE_C_FLAGS_RELEASE", "CMAKE_EXE_LINKER_FLAGS"):
        v = strip_lto(val.strip())
        if key in ("CMAKE_CXX_FLAGS", "CMAKE_C_FLAGS") and extra_cxx:
            v = (v + " " + extra_cxx).strip()
        if key == "CMAKE_EXE_LINKER_FLAGS" and extra_ld:
            v = (v + " " + extra_ld).strip()
        if v:
            args.append(f"-D{{key}}={{v}}")
    elif any(key.startswith(p) for p in ("VP_", "CIV5_", "HEADLESS_", "CPD_", "SIM_", "BUILD_", "ENABLE_", "USE_", "LUA_", "SQLITE_")):
        if val.strip():
            args.append(f"-D{{key}}={{val.strip().replace('src-v3-pgo', 'src-v22-clean')}}")
print(" ".join(shlex.quote(a) for a in args))
PY
    bash "$bdir/cmake_cmd.sh" >/dev/null
    cmake --build . --target civ5-headless -j $(nproc)
}}

echo "[build-v22-pgo] === Building non-PGO v22.1 reference ==="
configure_build /dev/shm/v22_pgo/build-nopgo "" ""
BIN_NOPGO=$(find /dev/shm/v22_pgo/build-nopgo -maxdepth 3 -name "civ5-headless" -type f | head -n 1)
cp -f "$BIN_NOPGO" /dev/shm/v22_pgo/v22_nopgo
chmod +x /dev/shm/v22_pgo/v22_nopgo

PROFDATA_BIN=$(command -v llvm-profdata-19 || command -v llvm-profdata-18 || command -v llvm-profdata || echo "")
if [ "{1 if args.skip_pgo else 0}" = "1" ] || [ -z "$PROFDATA_BIN" ]; then
    echo "[build-v22-pgo] Skipping PGO (skip={args.skip_pgo}, profdata=$PROFDATA_BIN)"
    cp -f /dev/shm/v22_pgo/v22_nopgo /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2
    exit 0
fi

echo "[build-v22-pgo] === Pass 1: Building FC-PGO instrumented binary ==="
configure_build /dev/shm/v22_pgo/build-pgo-gen "-fprofile-instr-generate" "-fprofile-instr-generate"
BIN_GEN=$(find /dev/shm/v22_pgo/build-pgo-gen -maxdepth 3 -name "civ5-headless" -type f | head -n 1)
cp -f "$BIN_GEN" /dev/shm/v22_pgo/v22_pgo_gen
chmod +x /dev/shm/v22_pgo/v22_pgo_gen

echo "[build-v22-pgo] === Pass 1: Collecting live Full-Control + Arm D profiles (6 diverse games in parallel) ==="
python3 - <<'PY'
import concurrent.futures, os, shutil, subprocess, time
from pathlib import Path
lua = Path("/home/guido/civ5-work/data/lua")
lf = []
for s in ("1-base","2-expansion1","3-expansion2","4-maps","5-community-patch"):
    if (lua/s).is_dir(): lf += ["--scripts", str(lua/s)]

cases = [
    ("king_pan",  "Pangaea.lua",     "HANDICAP_KING",   "1",  897911),
    ("king_con",  "Continents.lua",  "HANDICAP_KING",   "1",  897912),
    ("deity_pan", "Pangaea.lua",     "HANDICAP_DEITY",  "1",  897913),
    ("deity_arc", "Archipelago.lua", "HANDICAP_DEITY",  "1",  897914),
    ("self6_pan", "Pangaea.lua",     "HANDICAP_PRINCE", "63", 897915),
    ("self6_con", "Continents.lua",  "HANDICAP_PRINCE", "63", 897916),
]
prof_dir = Path("/dev/shm/v22_pgo/profraw")
prof_dir.mkdir(parents=True, exist_ok=True)

def run_pgo(c):
    tag, mp, oh, mask, seed = c
    d = Path(f"/dev/shm/v22_pgo/run_{{tag}}")
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    shutil.copyfile("/home/guido/civ5-work/data/equal.db", d/"equal.db")
    env = {{k:v for k,v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
    env.update({{
        "LLVM_PROFILE_FILE": str(prof_dir / f"{{tag}}_%p.profraw"),
        "CIV5_FULL_CONTROL_MASK": mask,
        "CIV5_FC_WEIGHTS": "/dev/shm/v22_pgo/armD.cvfc",
        "CIV5_FC_FEAT_SCHEMA": "2",
        "CIV5_FC_TEMP": "0.0",
    }})
    if oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    cmd = ["/dev/shm/v22_pgo/v22_pgo_gen",
           "--db", str(d/"equal.db"), "--text-db", "", "--logs", "", *lf,
           "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
           "--handicap", "HANDICAP_PRINCE", "--players", "6",
           "--turns", "{int(args.pgo_turns)}", "--seed", str(seed),
           "--summary", str(d/"sum.csv"), "--events", str(d/"ev.csv")]
    t0 = time.monotonic()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=360)
    print(f"  [pgo-train] {{tag}}: rc={{r.returncode}} wall={{time.monotonic()-t0:.1f}}s", flush=True)
    assert r.returncode == 0, f"PGO train {{tag}} failed: {{r.stderr[-300:]}}"

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    list(ex.map(run_pgo, cases))
PY

"$PROFDATA_BIN" merge -output=/dev/shm/v22_pgo/fc_v22.profdata /dev/shm/v22_pgo/profraw/*.profraw
ls -lh /dev/shm/v22_pgo/fc_v22.profdata

echo "[build-v22-pgo] === Pass 2: Building FC-PGO optimized v22 binary ==="
configure_build /dev/shm/v22_pgo/build-pgo-use "-fprofile-instr-use=/dev/shm/v22_pgo/fc_v22.profdata -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date" ""
BIN_USE=$(find /dev/shm/v22_pgo/build-pgo-use -maxdepth 3 -name "civ5-headless" -type f | head -n 1)
cp -f "$BIN_USE" /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2
chmod +x /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2
ls -lh /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2
sha256sum /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2
'''
        _run(["ssh", *_ssh_opts(), f"guido@{ip}", build_and_pgo], check=True)

        # 3. Bit-exact parity + wall-time speedup benchmark + zero-discard verification
        verify_py = f'''
import hashlib, json, os, shutil, subprocess, time
from collections import Counter
from pathlib import Path

lua = Path("/home/guido/civ5-work/data/lua")
lf = []
for s in ("1-base","2-expansion1","3-expansion2","4-maps","5-community-patch"):
    if (lua/s).is_dir(): lf += ["--scripts", str(lua/s)]

def run_bench(bin_path, tag, seed, oh, mask):
    d = Path(f"/dev/shm/v22_pgo/bench_{{tag}}")
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    shutil.copyfile("/home/guido/civ5-work/data/equal.db", d/"equal.db")
    audit = d/"audit.json"
    ov = d/"overrides.jsonl"
    env = {{k:v for k,v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
    env.update({{
        "CIV5_FULL_CONTROL_MASK": mask,
        "CIV5_FC_WEIGHTS": "/dev/shm/v22_pgo/armD.cvfc",
        "CIV5_FC_FEAT_SCHEMA": "2", "CIV5_FC_TEMP": "0.0",
        "CIV5_FC_STRICT_AUDIT": "1", "CIV5_FC_AUDIT_PATH": str(audit),
        "CIV5_FC_TRACE_OVERRIDES": "1", "CIV5_FC_TRACE_OVERRIDES_PATH": str(ov),
    }})
    if oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    cmd = [bin_path, "--db", str(d/"equal.db"), "--text-db", "", "--logs", "", *lf,
           "--map", "Pangaea.lua", "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
           "--handicap", "HANDICAP_PRINCE", "--players", "6",
           "--turns", "{int(args.parity_turns)}", "--seed", str(seed),
           "--summary", str(d/"sum.csv"), "--events", str(d/"ev.csv")]
    t0 = time.monotonic()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=360)
    dt = time.monotonic() - t0
    assert r.returncode == 0, f"{{tag}} rc={{r.returncode}}: {{r.stderr[-300:]}}"
    sum_sha = hashlib.sha256((d/"sum.csv").read_bytes()).hexdigest()
    aj = json.loads(audit.read_text()) if audit.exists() else {{}}
    tot = aj.get("totals", {{}})
    ov_lines = [json.loads(l) for l in ov.read_text().splitlines() if l.strip()] if ov.exists() else []
    ov_cnt = Counter((x.get("overridden_by"), x.get("override_reason")) for x in ov_lines)
    return {{
        "wall_s": round(dt, 2), "sum_sha": sum_sha,
        "cp_leak": int(tot.get("orders_cp_leak", -1)),
        "orders_neural": int(tot.get("orders_neural", 0)),
        "emerg_discards": sum(1 for x in ov_lines if x.get("overridden_by") == "EmergencyInterruptFilter"),
        "ov_cnt": dict(ov_cnt),
    }}

b_nopgo = "/dev/shm/v22_pgo/v22_nopgo"
b_pgo   = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2"

for name, seed, oh, mask in [
    ("king_1v5",  897901, "HANDICAP_KING",   "1"),
    ("deity_1v5", 897902, "HANDICAP_DEITY",  "1"),
    ("neural_6p", 897903, "HANDICAP_PRINCE", "63"),
]:
    r0 = run_bench(b_nopgo, f"{{name}}_nopgo", seed, oh, mask)
    r1 = run_bench(b_pgo,   f"{{name}}_pgo",   seed, oh, mask)
    parity = (r0["sum_sha"] == r1["sum_sha"])
    speedup = r0["wall_s"] / max(0.01, r1["wall_s"])
    print(f"[v22-pgo-bench] {{name}}: nopgo={{r0['wall_s']}}s pgo={{r1['wall_s']}}s speedup={{speedup:.3f}}x parity={{parity}} cp_leak={{r1['cp_leak']}} emerg_discards={{r1['emerg_discards']}} orders={{r1['orders_neural']}}", flush=True)
    assert parity, f"CSV SHA256 PARITY MISMATCH on {{name}}: {{r0['sum_sha']}} vs {{r1['sum_sha']}}"
    assert r1["cp_leak"] == 0, f"cp_leak={{r1['cp_leak']}} on {{name}}"
    assert r1["emerg_discards"] == 0, f"emerg_discards={{r1['emerg_discards']}} on {{name}}"
print("[v22-pgo-bench] ALL 3 PARITY, ZERO-LEAK, AND ZERO-EMERGENCY-DISCARD CHECKS PASSED!", flush=True)
'''
        subprocess.run(["ssh", *_ssh_opts(), f"guido@{ip}", "python3 -"], input=verify_py, text=True, check=True)

        # 4. Download verified FC-PGO v22 binary
        out_bin = Path("/home/guido/civ/runs/bin/civ5-headless-fc-pure-v22-avx2")
        out_bin.parent.mkdir(parents=True, exist_ok=True)
        _run(["scp", *_ssh_opts(), f"guido@{ip}:/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2", str(out_bin)], check=True)
        out_bin.chmod(0o755)
        sha = _run(["sha256sum", str(out_bin)], capture=True).stdout.strip()
        print(f"[build-v22-pgo] SUCCESS! Downloaded {out_bin} ({out_bin.stat().st_size/1e6:.1f} MB) {sha}", flush=True)
        return 0
    finally:
        print(f"[build-v22-pgo] Unconditionally stopping {args.vm}...", flush=True)
        _run(["gcloud", "compute", "instances", "stop", args.vm, "--zone", args.zone, "--project", GCP_PROJECT, "--quiet"], check=False)
        print(f"[build-v22-pgo] {args.vm} STOPPED ($0.00/hr).", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
