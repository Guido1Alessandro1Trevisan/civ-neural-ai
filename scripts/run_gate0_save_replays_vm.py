#!/usr/bin/env python3
"""Gate 0 Phase A: Paired v21 vs v22 Save Replays with CIV5_FC_TRACE_OVERRIDES=1 on a Spot CPU VM.

Runs a stratified set of King & Deity saves (defense + midgame + endgame) for
30 additional turns on BOTH verified `v21` and `v22` binaries using identical
frozen Arm D weights, collects `override_trace.jsonl`, `g.fct1.gz`, `audit.json`,
`summary.csv`, and `events.csv` into `<out-dir>/{v21,v22}/save_replays/<save_id>/`,
and unconditionally stops the Spot CPU VM in `finally:`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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


def select_stratified_saves(manifest_path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = raw.get("saves", raw) if isinstance(raw, dict) else raw
    quotas = [
        ("deity", "defense", 4),
        ("deity", "midgame", 4),
        ("deity", "endgame", 2),
        ("king", "midgame", 3),
        ("king", "endgame", 3),
    ]
    selected: List[Dict[str, Any]] = []
    for diff, horizon, quota in quotas:
        hits = [
            it for it in items
            if str(it.get("diff", it.get("difficulty", ""))).lower() == diff
            and str(it.get("horizon", "")).lower() == horizon
        ]
        for it in hits[:quota]:
            sf = it.get("save_file") or Path(str(it.get("save_path", ""))).name
            local_p = manifest_path.parent / "saves" / sf
            if not local_p.is_file():
                local_p = manifest_path.parent / sf
            if not local_p.is_file():
                raise FileNotFoundError(f"Missing save file: {local_p}")
            selected.append(
                {
                    "save_id": str(it.get("tag", it.get("save_id", local_p.stem))),
                    "save_file": local_p.name,
                    "local_path": str(local_p),
                    "seed": int(it.get("seed", 890001)),
                    "difficulty": diff,
                    "handicap": str(it.get("oh", "HANDICAP_DEITY" if diff == "deity" else "HANDICAP_KING")),
                    "map": str(it.get("map", "Pangaea.lua")),
                    "save_t": int(it.get("save_t", 0)),
                    "horizon": horizon,
                }
            )
    return selected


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
        print(f"[gate0-a] Uploading {local_bin.name} ({rem[:12]} -> {expected[:12]})...", flush=True)
        subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {Path(remote_bin).parent}"], check=True)
        fleet._scp_to([local_bin], ip, remote_bin)
        subprocess.run([*fleet._ssh_base(ip), f"chmod +x {remote_bin}"], check=True)
        chk2 = subprocess.run(
            [*fleet._ssh_base(ip), f"sha256sum {remote_bin} | awk '{{print $1}}'"],
            capture_output=True,
            text=True,
            check=True,
        )
        if chk2.stdout.strip() != expected:
            raise RuntimeError(f"Remote SHA256 mismatch after upload for {remote_bin}")
    else:
        print(f"[gate0-a] Verified remote {local_bin.name} sha256={expected[:12]}", flush=True)
    return expected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vm", default="civ5-rl-big-s1")
    ap.add_argument("--zone", default="us-south1-a")
    ap.add_argument("--v21-local", default="/home/guido/civ/runs/bin/civ5-headless-fc-pure-v21-avx2")
    ap.add_argument("--v22-local", default="/home/guido/civ/runs/bin/civ5-headless-fc-pure-v22-avx2")
    ap.add_argument("--v21-remote", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2")
    ap.add_argument("--v22-remote", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2")
    ap.add_argument("--weights", default="/home/guido/civ/runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc")
    ap.add_argument("--save-bank", default="/home/guido/civ/runs/phaseC11_informative_saves/save_bank/save_bank_manifest.json")
    ap.add_argument("--replay-turns", type=int, default=30)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-dir", default="/home/guido/civ/runs/v21_vs_v22_funnel")
    args = ap.parse_args()

    v21_local = Path(args.v21_local)
    v22_local = Path(args.v22_local)
    weights_local = Path(args.weights)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saves = select_stratified_saves(Path(args.save_bank))
    print(f"[gate0-a] Selected {len(saves)} stratified saves (King/Deity defense+midgame+endgame)", flush=True)

    started = False
    t0 = time.monotonic()
    try:
        print(f"[gate0-a] Starting {args.vm} ({args.zone})...", flush=True)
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
            raise RuntimeError(f"Timeout waiting for SSH on {args.vm}")

        print(f"[gate0-a] {args.vm} ready at {ip} ({time.monotonic() - t0:.1f}s)", flush=True)
        v21_sha = sync_verified_binary(ip, v21_local, args.v21_remote)
        v22_sha = sync_verified_binary(ip, v22_local, args.v22_remote)
        if v21_sha == v22_sha:
            raise RuntimeError("v21 and v22 binaries have identical SHA256!")
        w_sha = sha256_file(weights_local)

        run_id = f"gate0a_{int(time.time())}"
        rem_root = f"/tmp/{run_id}"
        subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {rem_root}/saves {rem_root}/weights {rem_root}/out"], check=True)
        fleet._scp_to([weights_local], ip, f"{rem_root}/weights/")
        fleet._scp_to([Path(s["local_path"]) for s in saves], ip, f"{rem_root}/saves/")

        jobs = []
        for arm, bin_p in (("v21", args.v21_remote), ("v22", args.v22_remote)):
            for s in saves:
                jobs.append(
                    {
                        "arm": arm,
                        "binary": bin_p,
                        "save_id": s["save_id"],
                        "save_file": s["save_file"],
                        "seed": s["seed"],
                        "handicap": s["handicap"],
                        "map": s["map"],
                        "save_t": s["save_t"],
                    }
                )

        remote_py = f"""
import concurrent.futures, gzip, json, os, shutil, subprocess, tarfile, time
from pathlib import Path

REM_ROOT = Path({rem_root!r})
WEIGHTS = str(REM_ROOT / "weights" / {weights_local.name!r})
DB = "/home/guido/civ5-work/data/equal.db"
LUA = Path("/home/guido/civ5-work/data/lua")
JOBS = {jobs!r}
REPLAY_TURNS = {int(args.replay_turns)}
WORKERS = {int(args.workers)}

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

def run_one(j):
    t0 = time.monotonic()
    arm = j["arm"]
    sid = j["save_id"]
    wdir = Path(f"/dev/shm/gate0a_{{arm}}_{{sid}}")
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)
    db = wdir / "equal.db"
    shutil.copyfile(DB, db)
    out_sdir = REM_ROOT / "out" / arm / "save_replays" / sid
    out_sdir.mkdir(parents=True, exist_ok=True)

    sum_csv = out_sdir / "summary.csv"
    ev_csv = out_sdir / "events.csv"
    wars_csv = out_sdir / "wars.csv"
    audit_path = out_sdir / "audit.json"
    fct1_raw = wdir / "g.fct1"
    trace_path = out_sdir / "override_trace.jsonl"

    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env.update({{
        "CIV5_FULL_CONTROL_MASK": "1",
        "CIV5_FC_WEIGHTS": WEIGHTS,
        "CIV5_FC_FEAT_SCHEMA": "2",
        "CIV5_FC_TEMP": "0.000",
        "CIV5_FC_MACRO_EPS": "0.0",
        "CIV5_FC_STRICT_AUDIT": "1",
        "CIV5_FC_TRACE_OVERRIDES": "1",
        "CIV5_FC_TRACE_OVERRIDES_PATH": str(trace_path),
        "CIV5_FC_AUDIT_PATH": str(audit_path),
        "CIV5_FC_FCT1_PATH": str(fct1_raw),
        "CIV5_VARIANT_MASK": "1",
        "CIV5_NN_OPPONENT_HANDICAP": j["handicap"],
        "CIV5_NN_OPPONENT_HANDICAP_PCT": "100",
    }})

    cmd = [
        j["binary"],
        "--db", str(db), "--text-db", "", "--logs", "",
        *lua_flags,
        "--map", j["map"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(REPLAY_TURNS),
        "--seed", str(j["seed"]),
        "--load-save", str(REM_ROOT / "saves" / j["save_file"]),
        "--summary", str(sum_csv), "--events", str(ev_csv), "--wars", str(wars_csv),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    if fct1_raw.is_file():
        with open(fct1_raw, "rb") as src, gzip.open(out_sdir / "g.fct1.gz", "wb", compresslevel=3) as dst:
            shutil.copyfileobj(src, dst)
    trace_lines = sum(1 for _ in open(trace_path, "rb")) if trace_path.is_file() else 0
    cp_leak = -1
    orders_neural = -1
    if audit_path.is_file():
        try:
            ad = json.loads(audit_path.read_text(errors="replace"))
            cp_leak = int(ad.get("cp_leak", -1))
            orders_neural = int(ad.get("orders_neural", -1))
        except Exception:
            pass
    shutil.rmtree(wdir, ignore_errors=True)
    return {{
        "arm": arm, "save_id": sid, "rc": r.returncode,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "trace_lines": trace_lines, "cp_leak": cp_leak, "orders_neural": orders_neural,
        "stderr_tail": r.stderr[-200:] if r.returncode != 0 else "",
    }}

t_start = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, len(JOBS))) as ex:
    rows = list(ex.map(run_one, JOBS))
tar_p = REM_ROOT / "gate0a_out.tar.gz"
with tarfile.open(tar_p, "w:gz") as tf:
    tf.add(REM_ROOT / "out", arcname=".")
print(json.dumps({{"wall_s": round(time.monotonic() - t_start, 1), "rows": rows}}))
"""
        print(f"[gate0-a] Launching {len(jobs)} parallel 30T paired replays on {args.vm}...", flush=True)
        ssh_stdin = [a for a in fleet._ssh_base(ip) if a != "-n"]
        proc = subprocess.run([*ssh_stdin, "python3 -"], input=remote_py, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Remote Gate 0 Phase A failed:\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}")
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        res = json.loads(lines[-1])
        bad = [r for r in res["rows"] if r["rc"] != 0]
        print(f"[gate0-a] Completed {len(res['rows'])} replays in {res['wall_s']}s (failures={len(bad)})", flush=True)
        for arm in ("v21", "v22"):
            arows = [r for r in res["rows"] if r["arm"] == arm]
            print(
                f"  {arm}: ok={sum(1 for r in arows if r['rc']==0)}/{len(arows)} "
                f"cp_leak={sum(max(0, r['cp_leak']) for r in arows)} "
                f"orders_neural={sum(max(0, r['orders_neural']) for r in arows)} "
                f"trace_lines={sum(r['trace_lines'] for r in arows)}",
                flush=True,
            )
        if bad:
            print(f"[gate0-a] Sample failure: {bad[0]}", flush=True)

        tar_local = out_dir / "gate0a_out.tar.gz"
        subprocess.run(
            [
                "scp", "-q", "-i", fleet.SSH_KEY,
                "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no",
                f"guido@{ip}:{rem_root}/gate0a_out.tar.gz",
                str(tar_local),
            ],
            check=True,
        )
        with tarfile.open(tar_local, "r:gz") as tf:
            tf.extractall(out_dir)
        tar_local.unlink(missing_ok=True)
        (out_dir / "gate0a_summary.json").write_text(
            json.dumps(
                {
                    "v21_sha256": v21_sha,
                    "v22_sha256": v22_sha,
                    "weights_sha256": w_sha,
                    "wall_s": res["wall_s"],
                    "rows": res["rows"],
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        print(f"[gate0-a] Extracted Phase A artifacts to {out_dir}/{{v21,v22}}/save_replays/", flush=True)
        return 0 if not bad else 2
    finally:
        if started:
            print(f"[gate0-a] Unconditionally stopping {args.vm}...", flush=True)
            fleet._stop_vm(args.vm, args.zone)
            print(f"[gate0-a] {args.vm} STOPPED ($0.00/hr).", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
