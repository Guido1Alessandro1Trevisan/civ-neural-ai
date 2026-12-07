#!/usr/bin/env python3
"""Build & live-verify `v22-cow` (`civ5-headless-fc-pure-v22-cow-avx2`) with Safe Post-Save-Load fork() CoW.

Applies `cpp/patches/headless_cow_fork.diff` + syncs all `cpp/policy/CivFullControl*.h`
headers (including `CivFullControlForkReset.h` and our Gate 0 `bEmergencyInterrupt` fix)
onto a clean hardlink overlay `/home/guido/civ5-work/src-v22-cow`, compiles with clang-19
+ Ninja, runs `scripts/verify_cow_fork_parity.py --mode live` on a real `.Civ5Save` to
prove byte-for-byte cold-vs-CoW parity (`sum.csv`, `ev.csv`, `audit.json`, `.fct1`,
`override_trace.jsonl`) + measured wall-time CoW speedup, downloads the verified binary
to `/home/guido/civ/runs/bin/civ5-headless-fc-pure-v22-cow-avx2`, and unconditionally stops VM!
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
    "CivFullControlForkReset.h",
    "CivFullControlNet.h",
    "CivFullControlPlayer.h",
    "CivFullControlTeacher.h",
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
    ap = argparse.ArgumentParser(description="Build & live-verify v22-cow binary")
    ap.add_argument("--vm", default=BUILD_VM)
    ap.add_argument("--zone", default=BUILD_ZONE)
    ap.add_argument("--armD-cvfc", default="/home/guido/civ/runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc")
    ap.add_argument("--test-save", default="/home/guido/civ/runs/phaseC11_informative_saves/save_bank/saves/deity_defense_s890001_t65.Civ5Save")
    ap.add_argument("--parity-turns", type=int, default=12)
    args = ap.parse_args(argv)

    print(f"[build-v22-cow] Starting {args.vm} ({args.zone})...", flush=True)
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
        print(f"[build-v22-cow] {args.vm} online at {ip}", flush=True)

        # 1. Hardlink clone src-v3-pgo -> src-v22-cow, sync headers + patch + parity script
        _run([
            "ssh", *_ssh_opts(), f"guido@{ip}",
            "rm -rf /home/guido/civ5-work/src-v22-cow /tmp/v22_cow_stg /dev/shm/v22_cow_parity && "
            "cp -al /home/guido/civ5-work/src-v3-pgo /home/guido/civ5-work/src-v22-cow && "
            "mkdir -p /tmp/v22_cow_stg/hdrs /dev/shm/v22_cow_parity",
        ], check=True)
        local_hdrs = [f"/home/guido/civ/cpp/policy/{h}" for h in POLICY_HEADERS]
        _run(["scp", *_ssh_opts(), *local_hdrs, f"guido@{ip}:/tmp/v22_cow_stg/hdrs/"], check=True)
        _run([
            "scp", *_ssh_opts(),
            "/home/guido/civ/cpp/patches/headless_cow_fork.diff",
            "/home/guido/civ/scripts/fc_cf_engine.py",
            "/home/guido/civ/scripts/verify_cow_fork_parity.py",
            str(args.armD_cvfc),
            str(args.test_save),
            f"guido@{ip}:/tmp/v22_cow_stg/",
        ], check=True)

        install_and_patch = r'''
import shutil, subprocess
from pathlib import Path

src = Path("/home/guido/civ5-work/src-v22-cow")
stg = Path("/tmp/v22_cow_stg/hdrs")
core_targets = list(src.rglob("CivFullControlCore.h"))
assert core_targets, "CivFullControlCore.h not found in src-v22-cow"
policy_dirs = sorted({t.parent for t in core_targets})
for h in sorted(stg.glob("*.h")):
    for pdir in policy_dirs:
        dst = pdir / h.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        shutil.copyfile(h, dst)
        print(f"[build-v22-cow] Installed {h.name} -> {dst}", flush=True)

# Unlink host files before patching so hardlinked src-v3-pgo stays 100% untouched!
sim_dir = src / "sim"
for rel in ("host/engine.cpp", "host/headless.h", "host/main.cpp"):
    p = sim_dir / rel
    assert p.is_file(), f"Missing {p}"
    data = p.read_bytes()
    p.unlink()
    p.write_bytes(data)

# Apply headless_cow_fork.diff cleanly (with deterministic anchor fallback if only Hunk #7 tail has context drift)
r = subprocess.run(
    ["patch", "-p1", "--forward", "--no-backup-if-mismatch", "-i", "/tmp/v22_cow_stg/headless_cow_fork.diff"],
    cwd=str(sim_dir),
    capture_output=True,
    text=True,
)
print(r.stdout, flush=True)
if r.returncode != 0:
    print(r.stderr, flush=True)
    main_cpp = sim_dir / "host/main.cpp"
    rej = sim_dir / "host/main.cpp.rej"
    txt = main_cpp.read_text(encoding="utf-8")
    if rej.is_file() and "OnGameEndFullControl" in rej.read_text(encoding="utf-8"):
        assert "CivFC::OnGameEndFullControl(final_turn);" in txt, "Missing OnGameEndFullControl anchor"
        if "CivFC::ForkReset::OnChildExitFlush()" not in txt:
            txt = txt.replace(
                "CivFC::OnGameEndFullControl(final_turn);",
                "CivFC::OnGameEndFullControl(final_turn);\n"
                "    if (g_is_fork_child) {\n"
                "        CivFC::ForkReset::OnChildExitFlush();\n"
                "    } else {\n"
                "        const double cold_total_wall_s = std::max(0.0, CivFC::ForkReset::MonotonicWallSeconds() - g_proc_start_wall_s);\n"
                "        CivFC::ForkReset::EmitColdTimingLine(g_cold_load_wall_s, cold_total_wall_s);\n"
                "    }",
                1,
            )
        # Replace final unlink(run_db.c_str()) before cleanup_cache_dir()
        anchor_tail = "unlink(run_db.c_str());\n    headless::cleanup_cache_dir();"
        if anchor_tail in txt:
            txt = txt.replace(
                anchor_tail,
                "if (g_is_fork_child) {\n"
                "        if (database) database->Close();\n"
                "        if (!g_child_run_db.empty()) unlink(g_child_run_db.c_str());\n"
                "    } else {\n"
                "        unlink(run_db.c_str());\n"
                "    }\n"
                "    headless::cleanup_cache_dir();",
                1,
            )
        else:
            # Handle slightly different tail spacing
            idx = txt.rfind("unlink(run_db.c_str());")
            assert idx != -1, "Missing final unlink(run_db.c_str())"
            txt = (
                txt[:idx]
                + "if (g_is_fork_child) {\n"
                  "        if (database) database->Close();\n"
                  "        if (!g_child_run_db.empty()) unlink(g_child_run_db.c_str());\n"
                  "    } else {\n"
                  "        unlink(run_db.c_str());\n"
                  "    }"
                + txt[idx + len("unlink(run_db.c_str());"):]
            )
        txt = txt.replace("std::fflush(stdout);\n    _exit(0);", "std::fflush(NULL);\n    _exit(0);", 1)
        main_cpp.write_text(txt, encoding="utf-8")
        rej.unlink(missing_ok=True)
        print("[build-v22-cow] Applied Hunk #7 tail anchors cleanly!", flush=True)
    else:
        raise RuntimeError(f"patch failed rc={r.returncode}")
final_main = (sim_dir / "host/main.cpp").read_text(encoding="utf-8")
for sym in ("OnChildExitFlush", "EmitCowTimingLine", "EmitColdTimingLine", "g_child_run_db", "fork_branches"):
    assert sym in final_main, f"Missing expected symbol in patched host/main.cpp: {sym}"
print("[build-v22-cow] headless_cow_fork.diff applied & all symbols verified!", flush=True)
'''
        subprocess.run(["ssh", *_ssh_opts(), f"guido@{ip}", "python3 -"], input=install_and_patch, text=True, check=True)

        # 2. Configure & compile build-v22-cow
        build_cmd = r'''
set -euo pipefail
mkdir -p /dev/shm/build-v22-cow
cd /dev/shm/build-v22-cow
rm -rf CMakeCache.txt CMakeFiles build.ninja rules.ninja
python3 - <<'PY' > /tmp/v22_cow_cmake.sh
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
    s = re.sub(r"-fprofile-instr-(?:generate|use)(?:=\S+)?", "", s)
    return " ".join(s.split())
src_dir = kv.get("CMAKE_HOME_DIRECTORY", "/home/guido/civ5-work/src-v3-pgo/sim").replace("src-v3-pgo", "src-v22-cow")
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
            args.append(f"-D{key}={val.strip().replace('src-v3-pgo', 'src-v22-cow')}")
print(" ".join(shlex.quote(a) for a in args))
PY
bash /tmp/v22_cow_cmake.sh >/dev/null
cmake --build . --target civ5-headless -j $(nproc)
BIN_BUILT=$(find /dev/shm/build-v22-cow -maxdepth 3 -name "civ5-headless" -type f | head -n 1)
cp -f "$BIN_BUILT" /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2
chmod +x /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2
ls -lh /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2
sha256sum /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2
'''
        _run(["ssh", *_ssh_opts(), f"guido@{ip}", build_cmd], check=True)

        # 3. Live byte-for-byte Cold vs Fork-CoW parity & speedup benchmark on real .Civ5Save!
        w_name = Path(args.armD_cvfc).name
        s_name = Path(args.test_save).name
        live_cmd = (
            f"python3 /tmp/v22_cow_stg/verify_cow_fork_parity.py --mode live "
            f"--binary /home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2 "
            f"--db /home/guido/civ5-work/data/equal.db "
            f"--lua-root /home/guido/civ5-work/data/lua "
            f"--save /tmp/v22_cow_stg/{s_name} "
            f"--weights /tmp/v22_cow_stg/{w_name} "
            f"--turns {int(args.parity_turns)} "
            f"--n-branches 4 --parallel 4 "
            f"--out-dir /dev/shm/v22_cow_parity"
        )
        print("[build-v22-cow] Running live 4-branch Cold vs CoW Fork parity & speedup benchmark...", flush=True)
        _run(["ssh", *_ssh_opts(), f"guido@{ip}", live_cmd], check=True)

        # 4. Download verified v22-cow binary
        out_bin = Path("/home/guido/civ/runs/bin/civ5-headless-fc-pure-v22-cow-avx2")
        out_bin.parent.mkdir(parents=True, exist_ok=True)
        _run(["scp", *_ssh_opts(), f"guido@{ip}:/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-cow-avx2", str(out_bin)], check=True)
        out_bin.chmod(0o755)
        sha = _run(["sha256sum", str(out_bin)], capture_output=True).stdout.strip()
        print(f"[build-v22-cow] SUCCESS! Downloaded {out_bin} ({out_bin.stat().st_size/1e6:.1f} MB) {sha}", flush=True)
        return 0
    finally:
        print(f"[build-v22-cow] Unconditionally stopping {args.vm}...", flush=True)
        _run(["gcloud", "compute", "instances", "stop", args.vm, "--zone", args.zone, "--project", GCP_PROJECT, "--quiet"], check=False)
        print(f"[build-v22-cow] {args.vm} STOPPED ($0.00/hr).", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
