#!/usr/bin/env python3
"""Engineer D: 50-Loss Counterfactual Causal Matrix & Balanced 36-Seed Arm D Cache.

Executes TWO empirical runs back-to-back on atomically claimed Spot CPU VMs from the
allowed 6-VM pool (civ5-rl-big-e4, civ5-rl-big-w4n, civ5-rl-big-c1, civ5-rl-big-e1,
civ5-rl-big-w4, civ5-rl-big-s1; NEVER touches civ5-rl-train-1 or any GPU VM):

  Run 2 (Phase 1) — Balanced 36-Seed v25 Arm D Screen Cache (72 games):
    - Frozen Arm D (runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc)
    - 36 fresh balanced seeds (930101..930136: 12 Pangaea, 12 Continents, 12 Archipelago)
    - Active-signal difficulties: Prince (36g) + King (36g) = 72 games
    - Exact pinned v25 env flags, temp=0.0, turns=360, strict audit (cp_leak=0, rc=0)
    - Outputs:
        runs/fast_screens/v25_armD_balanced36_cache.jsonl
        runs/fast_screens/v25_armD_balanced36_cache_summary.json

  Run 1 (Phase 2) — cf_causal_50loss_v1 Engine-Backed Counterfactual Causal Matrix:
    - Strongest v25 checkpoint: s16m_v3_ties70_v3_v2_v1.cvfc
    - 49 real v25 loss candidates -> targeting >=48 verified real losses:
        * 25 King Pangaea (11 virgin_s16m_v3_v25_912301 losses + 14 fresh KP seeds 931001..931014) @ T70
        * 12 Emperor (6 Pangaea + 6 Continents virgin losses) @ T70
        * 12 Deity (4 Pangaea + 4 Continents + 4 Archipelago virgin losses) @ T50
        * + 12 King Pangaea T40 horizon sub-cohort (11 virgin KP + 931001) @ T40
    - Stage 2A: Harvest .civ5snap checkpoints via --save-turn (with pre-save sum/events)
    - Stage 2B: Linux fork() CoW multi-branch counterfactuals (--fork-branches) from
                EXACT identical .civ5snap across 5 orthogonal interventions (+ I1+I2 on 12 KP):
        * CTRL: unmodified frozen s16m_v3 continuation
        * I1_MIL_PROD_15T: 15T PLAN_BIAS=buy_defender, SUB 1+3 (0x000A), strength=4.0 -> neural resume
        * I2_REPOS_DEF_15T: 15T PLAN_BIAS=reposition_units, SUB 10+11 (0x0C00), strength=4.0 -> neural resume
        * I3_TACTICAL_SUB: CIV5_FC_TACTICAL_SUBSTITUTE=1 from T_ckpt (pure tactical micro ceiling, 100% neural macro)
        * I4_SCRIPT_SCI_DEF: 25T CIV5_FC_REPLAY_SCRIPT (legal defense/science tech & building priority) -> neural resume
        * I12_BUY_AND_REPOS_15T (on 12 KP T70 & T40): 15T buy_and_reposition (0x0C0A), strength=4.0 -> neural resume
    - Outputs:
        runs/cf_causal_50loss_v1/save_harvest.jsonl
        runs/cf_causal_50loss_v1/all_branches.jsonl
        runs/cf_causal_50loss_v1/causal_summary.json
        runs/cf_causal_50loss_v1/causal_report.md

Unconditional try/finally cleans remote /tmp & /dev/shm shards, stops VMs we booted,
and releases all atomic claims.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval_fleet as fleet  # noqa: E402
import fc_lab_coord as coord  # noqa: E402

# ============================================================================
# Constants & Pinned v25 Configuration
# ============================================================================
OWNER_ID = "engD_cf_causal_50loss_and_bal36"
CLAIM_TTL_S = 2400
CLAIMS_DIR = REPO_ROOT / "runs" / "claims"
GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")

# Strictly allowed 6-VM Spot CPU pool ONLY (NEVER train-1 or GPU VMs)
ALLOWED_SPOT_VMS: Tuple[Tuple[str, str, int, float], ...] = (
    ("civ5-rl-big-e4", "us-east4-b", 96, 0.68),
    ("civ5-rl-big-w4n", "us-west4-b", 96, 0.68),
    ("civ5-rl-big-c1", "us-central1-c", 96, 0.68),
    ("civ5-rl-big-e1", "us-east1-c", 96, 0.68),
    ("civ5-rl-big-w4", "us-west4-a", 128, 0.90),
    ("civ5-rl-big-s1", "us-south1-a", 128, 0.90),
)

LOCAL_V25_BIN = REPO_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v25-avx2"
EXPECTED_V25_SHA256 = "5437b5b5c281b5709c7dd69618c3e14a6b3442316e1883f29e10c7ddb20b530f"
REMOTE_PERSISTENT_BIN = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25-avx2"
REMOTE_DB = "/home/guido/civ5-work/data/equal.db"
REMOTE_LUA = "/home/guido/civ5-work/data/lua"
REMOTE_WORK_ROOT = "/tmp/engD_cf50"

CKPT_ARM_D = REPO_ROOT / "runs" / "cf_discovery_prep" / "cf_trade_plus_sci_safe_c6.cvfc"
CKPT_S16M_V3 = (
    REPO_ROOT / "runs" / "fast_screens" / "s16m_ties_v25_merge" / "s16m_v3_ties70_v3_v2_v1.cvfc"
)
VIRGIN_S16M_JSONL = REPO_ROOT / "runs" / "virgin_s16m_v3_v25_912301" / "eval_games.jsonl"

OUT_CAUSAL_DIR = REPO_ROOT / "runs" / "cf_causal_50loss_v1"
OUT_BAL36_JSONL = REPO_ROOT / "runs" / "fast_screens" / "v25_armD_balanced36_cache.jsonl"
OUT_BAL36_SUMMARY = REPO_ROOT / "runs" / "fast_screens" / "v25_armD_balanced36_cache_summary.json"

V25_PINNED_ENV: Dict[str, str] = {
    "CIV5_FC_V23_INTERFACE": "1",
    "CIV5_FC_V24_PLAN_PERSIST": "1",
    "CIV5_FC_V24_PLAN_EMA": "0.15",
    "CIV5_FC_V24_RIVAL_OBS": "1",
    "CIV5_FC_V25_NAVAL_ECON": "1",
    "CIV5_FC_FEAT_SCHEMA": "2",
    "CIV5_FC_STRICT_AUDIT": "1",
}

MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
DIFF_HANDICAP: Dict[str, str] = {
    "prince": "HANDICAP_PRINCE",
    "king": "HANDICAP_KING",
    "emperor": "HANDICAP_EMPEROR",
    "deity": "HANDICAP_DEITY",
}
TURNS_LIMIT = 360

# Balanced 36-seed fresh screen cache (strictly disjoint from 899401..899418 and 912301..912336)
BAL36_SEED_START = 930101
BAL36_SEED_COUNT = 36  # 12P + 12C + 12A

# Fresh extra King Pangaea loss candidates to supplement the 11 virgin KP losses -> >=24 KP losses
EXTRA_KP_SEED_START = 931001
EXTRA_KP_SEED_COUNT = 14


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _gcloud(args: List[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["gcloud", *args, f"--project={GCP_PROJECT}"],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _vm_status_and_ip(name: str, zone: str) -> Tuple[str, str]:
    r = _gcloud(
        [
            "compute", "instances", "describe", name,
            f"--zone={zone}",
            "--format=value(status,networkInterfaces[0].networkIP)",
        ],
        timeout=30,
    )
    if r.returncode != 0:
        return "UNKNOWN", ""
    parts = (r.stdout or "").strip().split()
    if len(parts) >= 2:
        return parts[0].strip(), parts[1].strip()
    if len(parts) == 1:
        return parts[0].strip(), ""
    return "UNKNOWN", ""


def _ssh_cmd(ip: str, cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh",
            "-i", fleet.SSH_KEY,
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=6",
            f"guido@{ip}",
            cmd,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _ssh_py_stdin(ip: str, py_code: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh",
            "-i", fleet.SSH_KEY,
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=20",
            "-o", "ServerAliveCountMax=10",
            f"guido@{ip}",
            "python3 -u -",
        ],
        input=py_code,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _scp_to_vm(local_path: Path, ip: str, remote_path: str, timeout: int = 120) -> None:
    r = subprocess.run(
        [
            "scp",
            "-i", fleet.SSH_KEY,
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15",
            str(local_path),
            f"guido@{ip}:{remote_path}",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(f"scp {local_path} -> {ip}:{remote_path} failed: {r.stderr[:400]}")


def claim_and_prepare_vms(target_count: int = 2, wait_timeout_s: int = 180) -> List[Dict[str, Any]]:
    """Atomically claim up to target_count VMs from ALLOWED_SPOT_VMS, boot if needed, stage weights."""
    claimed: List[Dict[str, Any]] = []
    t_deadline = time.monotonic() + wait_timeout_s

    while len(claimed) < target_count:
        for vm_name, zone, vcpus, rate_hr in ALLOWED_SPOT_VMS:
            if any(v["name"] == vm_name for v in claimed):
                continue
            ok = coord.claim_resource(
                CLAIMS_DIR,
                vm_name,
                owner=OWNER_ID,
                ttl_sec=float(CLAIM_TTL_S),
                note=f"Engineer D cf_causal_50loss + balanced36 cache [{zone}]",
            )
            if ok is True:
                status, ip = _vm_status_and_ip(vm_name, zone)
                _log(f"[claim] Claimed {vm_name} ({zone}, {vcpus} vCPU, ${rate_hr:.2f}/hr, status={status})")
                claimed.append(
                    {
                        "name": vm_name,
                        "zone": zone,
                        "vcpus": vcpus,
                        "rate_hr": rate_hr,
                        "initial_status": status,
                        "ip": ip,
                        "started_by_us": False,
                        "ready_ts": None,
                    }
                )
                if len(claimed) >= target_count:
                    break
        if len(claimed) >= target_count:
            break
        if time.monotonic() >= t_deadline:
            break
        _log(f"[claim] Waiting for free VMs in allowed pool ({len(claimed)}/{target_count} claimed)...")
        time.sleep(10)

    if not claimed:
        raise RuntimeError("Could not claim any VM from ALLOWED_SPOT_VMS!")

    def _boot_and_stage(vm: Dict[str, Any]) -> Dict[str, Any]:
        name, zone = vm["name"], vm["zone"]
        status, ip = _vm_status_and_ip(name, zone)
        if status != "RUNNING":
            _log(f"[boot] Starting {name} ({zone})...")
            r = _gcloud(["compute", "instances", "start", name, f"--zone={zone}"], timeout=180)
            if r.returncode != 0:
                raise RuntimeError(f"Failed to start {name} ({zone}): {r.stderr[:400]}")
            vm["started_by_us"] = True
            status, ip = _vm_status_and_ip(name, zone)
        vm["ip"] = ip
        t0 = time.monotonic()
        for _ in range(45):
            if not vm["ip"]:
                _, vm["ip"] = _vm_status_and_ip(name, zone)
            if vm["ip"]:
                chk = _ssh_cmd(vm["ip"], "echo OK", timeout=12)
                if chk.returncode == 0 and "OK" in chk.stdout:
                    break
            time.sleep(3)
        else:
            raise RuntimeError(f"SSH timeout waiting for {name} ({vm['ip']})")

        vm["ready_ts"] = time.monotonic()
        setup_cmd = (
            f"mkdir -p {REMOTE_WORK_ROOT}/weights {REMOTE_WORK_ROOT}/saves {REMOTE_WORK_ROOT}/scripts && "
            f"sha256sum {REMOTE_PERSISTENT_BIN} 2>/dev/null || echo MISSING"
        )
        r = _ssh_cmd(vm["ip"], setup_cmd, timeout=30)
        sha_line = (r.stdout or "").strip().split()
        got_sha = sha_line[0] if sha_line else "MISSING"
        if got_sha != EXPECTED_V25_SHA256:
            _log(f"[stage] {name}: uploading v25 binary (got={got_sha[:12]})...")
            _ssh_cmd(vm["ip"], "mkdir -p /home/guido/civ5-work/bin", timeout=15)
            _scp_to_vm(LOCAL_V25_BIN, vm["ip"], REMOTE_PERSISTENT_BIN, timeout=180)
            _ssh_cmd(vm["ip"], f"chmod +x {REMOTE_PERSISTENT_BIN}", timeout=15)
            r2 = _ssh_cmd(vm["ip"], f"sha256sum {REMOTE_PERSISTENT_BIN}", timeout=30)
            got_sha2 = (r2.stdout or "").strip().split()[0]
            if got_sha2 != EXPECTED_V25_SHA256:
                raise RuntimeError(f"{name}: binary sha mismatch after upload: {got_sha2}")

        _scp_to_vm(CKPT_ARM_D, vm["ip"], f"{REMOTE_WORK_ROOT}/weights/{CKPT_ARM_D.name}")
        _scp_to_vm(CKPT_S16M_V3, vm["ip"], f"{REMOTE_WORK_ROOT}/weights/{CKPT_S16M_V3.name}")
        _scp_to_vm(REPO_ROOT / "scripts" / "fc_eval.py", vm["ip"], f"{REMOTE_WORK_ROOT}/scripts/fc_eval.py")
        _log(
            f"[ready] {name} ({zone}, {vm['ip']}, {vm['vcpus']} vCPU, sha={EXPECTED_V25_SHA256[:12]}) "
            f"ready in {time.monotonic() - t0:.1f}s"
        )
        return vm

    ready_vms: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(claimed)) as ex:
        futs = {ex.submit(_boot_and_stage, vm): vm for vm in claimed}
        for fut in concurrent.futures.as_completed(futs):
            vm = futs[fut]
            try:
                ready_vms.append(fut.result())
            except Exception as exc:
                _log(f"[WARN] Failed preparing {vm['name']}: {exc}")
                coord.release_claim(CLAIMS_DIR, vm["name"], owner=OWNER_ID)

    if not ready_vms:
        raise RuntimeError("No Spot VMs became ready!")
    ready_vms.sort(key=lambda v: v["name"])
    return ready_vms


def cleanup_and_release_vms(vms: Sequence[Dict[str, Any]]) -> None:
    """Clean remote /tmp & /dev/shm shards, stop VMs we started, release claims."""
    def _one_clean(vm: Dict[str, Any]) -> None:
        name, zone, ip = vm["name"], vm["zone"], vm.get("ip", "")
        if ip:
            try:
                _ssh_cmd(
                    ip,
                    f"rm -rf {REMOTE_WORK_ROOT} /dev/shm/engD_cf50* /dev/shm/civ5-fork-* 2>/dev/null || true",
                    timeout=30,
                )
            except Exception as exc:
                _log(f"[cleanup] {name} remote rm warning: {exc}")
        if vm.get("started_by_us"):
            _log(f"[cleanup] Stopping Spot VM {name} ({zone}) we booted...")
            r = _gcloud(["compute", "instances", "stop", name, f"--zone={zone}", "--quiet"], timeout=180)
            if r.returncode != 0:
                _log(f"[cleanup] WARN stop {name}: {r.stderr[:250]}")
        coord.release_claim(CLAIMS_DIR, name, owner=OWNER_ID)
        _log(f"[cleanup] Released claim for {name}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(vms))) as ex:
        list(ex.map(_one_clean, vms))


# ============================================================================
# Phase 1 (Run 2): Balanced 36-Seed v25 Arm D Screen Cache (72 games)
# ============================================================================
def run_balanced36_armd_cache(vms: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    _log("=== PHASE 1 (Run 2): Balanced 36-Seed v25 Arm D Screen Cache (72 games: 36 Prince + 36 King) ===")
    t0 = time.monotonic()

    jobs: List[Dict[str, Any]] = []
    for diff in ("prince", "king"):
        for idx in range(BAL36_SEED_COUNT):
            seed = BAL36_SEED_START + idx
            mp = MAPS[idx % 3]
            jobs.append(
                {
                    "difficulty": diff,
                    "opp_handicap": DIFF_HANDICAP[diff],
                    "seed": seed,
                    "map": mp,
                    "turns": TURNS_LIMIT,
                    "ckpt_name": CKPT_ARM_D.name,
                }
            )

    shards: List[List[Dict[str, Any]]] = [[] for _ in vms]
    for i, j in enumerate(jobs):
        shards[i % len(vms)].append(j)

    def _run_shard(vm: Dict[str, Any], shard_idx: int, shard_jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not shard_jobs:
            return []
        max_workers = max(1, min(len(shard_jobs), vm["vcpus"] // 2))
        py_code = f"""
import concurrent.futures, json, os, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "{REMOTE_WORK_ROOT}/scripts")
import fc_eval

BIN = "{REMOTE_PERSISTENT_BIN}"
DB = Path("{REMOTE_DB}")
LUA = Path("{REMOTE_LUA}")
WEIGHTS = "{REMOTE_WORK_ROOT}/weights/{CKPT_ARM_D.name}"
EXPECTED_SHA = "{EXPECTED_V25_SHA256}"
JOBS = {json.dumps(shard_jobs)}
MAX_WORKERS = {max_workers}
SHM_ROOT = Path("/dev/shm/engD_cf50_bal36_s{shard_idx}")
shutil.rmtree(SHM_ROOT, ignore_errors=True)
SHM_ROOT.mkdir(parents=True, exist_ok=True)

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

def one(job):
    d = SHM_ROOT / f"b_{{job['difficulty']}}_s{{job['seed']}}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    t_s = time.monotonic()
    try:
        shutil.copyfile(DB, d / "equal.db")
        sc, ev, aud, fct1 = d / "sum.csv", d / "ev.csv", d / "audit.json", d / "g.fct1"
        env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
        if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
            env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
            env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
            env["MIMALLOC_PURGE_DELAY"] = "-1"
        env.update({json.dumps(V25_PINNED_ENV)})
        env.update({{
            "CIV5_FULL_CONTROL_MASK": "1",
            "CIV5_FC_WEIGHTS": WEIGHTS,
            "CIV5_FC_TEMP": "0.000",
            "CIV5_FC_RECORD_SEAT0_ONLY": "1",
            "CIV5_FC_SEED": str(job["seed"]),
            "CIV5_FC_AUDIT_PATH": str(aud),
            "CIV5_FC_FCT1_PATH": str(fct1),
        }})
        if job["opp_handicap"] != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = "1"
            env["CIV5_NN_OPPONENT_HANDICAP"] = job["opp_handicap"]
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:
            env["CIV5_NN_MASK"] = "0"

        cmd = [
            BIN, "--db", str(d / "equal.db"), "--text-db", "", "--logs", "", *lua_flags,
            "--map", job["map"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE", "--players", "6",
            "--turns", str(job["turns"]), "--seed", str(job["seed"]),
            "--summary", str(sc), "--events", str(ev),
        ]
        out_txt = ""
        try:
            pr = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
            rc = int(pr.returncode)
            out_txt = (pr.stdout or "") + "\\n" + (pr.stderr or "")
        except subprocess.TimeoutExpired:
            rc = 124

        e0 = fc_eval.parse_events_csv(ev, seat=0) if ev.is_file() else {{}}
        s0 = fc_eval.parse_summary_csv(sc, seat=0) if sc.is_file() else {{}}
        a0 = fc_eval.parse_audit_json(aud, stdout_text=out_txt, seat=0)
        f0 = fc_eval.parse_fct1_space_funnel(fct1, seat=0) if fct1.is_file() else {{}}

        cp_leak = int(a0.get("cp_leak", -1))
        off = bool(e0.get("official_ended", False))
        winner = int(e0.get("winner", -1))
        vtype = str(e0.get("victory_type", "CUTOFF")).upper()
        m_go = fc_eval._GAME_OVER_RE.search(out_txt)
        if m_go:
            off = True
            winner = int(m_go.group(2))
            vtype = fc_eval.VICTORY_ID_TO_NAME.get(int(m_go.group(3)), f"VT_{{m_go.group(3)}}")
        elif (not off) and int(s0.get("summary_winner", -1)) >= 0:
            off = True
            winner = int(s0["summary_winner"])
            vtype = "TIME" if int(s0.get("end_turn", 0)) >= 330 else "OFFICIAL"

        won = bool(off and winner == 0)
        nt = bool(won and ("TIME" not in vtype.upper()))
        snaps = s0.get("snapshots", {{}})
        term_alive = bool(snaps.get("terminal", {{}}).get("alive", False))
        cap_lost = bool(e0.get("cap_lost", False) or (not term_alive))
        t200_sci = float(snaps.get("t200", {{}}).get("sci", 0.0) or 0.0)
        t100_cities = int(snaps.get("t100", {{}}).get("cities", 0) or 0)
        seat_dows = int(e0.get("seat_dows", 0) or 0)
        bkr = int(s0.get("bankrupt_turns", 0) or 0)
        vts_score = round(float(s0.get("zero_wonder_vts", 0.0) or 0.0), 4)
        apollo_done = bool((f0.get("apollo_done_turn") is not None) or (won and vtype.upper() == "SPACE"))
        end_turn = int(e0.get("end_turn", s0.get("end_turn", 0)) or 0)
        cities_lost = int(e0.get("cities_lost", 0) or 0)

        return {{
            "arm": "champion",
            "difficulty": job["difficulty"],
            "seed": int(job["seed"]),
            "official_win": won,
            "non_time_win": nt,
            "victory_type": vtype,
            "cap_lost": cap_lost,
            "bankrupt_turns": bkr,
            "t200_sci": t200_sci,
            "t100_cities": t100_cities,
            "seat_dows": seat_dows,
            "cp_leak": cp_leak,
            "rc": rc,
            "snapshots": {{"terminal": {{"alive": term_alive}}}},
            "map": job["map"],
            "apollo_done": apollo_done,
            "vts_score": vts_score,
            "engine_sha256": EXPECTED_SHA,
            "v24_ema": 0.15,
            "v24_rival_obs": True,
            "v25_naval_econ": True,
            "end_turn": end_turn,
            "cities_lost": cities_lost,
            "elapsed_s": round(time.monotonic() - t_s, 2),
        }}
    finally:
        shutil.rmtree(d, ignore_errors=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
    rows = list(ex.map(one, JOBS))
shutil.rmtree(SHM_ROOT, ignore_errors=True)
print("__JSON_RESULT__" + json.dumps(rows))
"""
        r = _ssh_py_stdin(vm["ip"], py_code, timeout=1200)
        if r.returncode != 0:
            raise RuntimeError(f"bal36 shard {shard_idx} on {vm['name']} rc={r.returncode}: {r.stderr[-600:]}")
        for line in reversed(r.stdout.splitlines()):
            if line.startswith("__JSON_RESULT__"):
                return json.loads(line[len("__JSON_RESULT__"):])
        raise RuntimeError(f"bal36 shard {shard_idx} missing __JSON_RESULT__: stdout={r.stdout[-300:]}")

    all_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(vms)) as ex:
        futs = [ex.submit(_run_shard, vms[i], i, shards[i]) for i in range(len(vms))]
        for fut in concurrent.futures.as_completed(futs):
            all_rows.extend(fut.result())

    diff_order = {"prince": 0, "king": 1}
    all_rows.sort(key=lambda r: (diff_order.get(r["difficulty"], 9), int(r["seed"])))

    OUT_BAL36_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_BAL36_JSONL, "w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row) + "\n")

    def _agg(rs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rs)
        if n == 0:
            return {"n": 0}
        wins = sum(1 for r in rs if r["official_win"])
        nt = sum(1 for r in rs if r["non_time_win"])
        capl = sum(1 for r in rs if r["cap_lost"])
        ap = sum(1 for r in rs if r.get("apollo_done"))
        dows = sum(1 for r in rs if int(r.get("seat_dows", 0)) > 0)
        return {
            "n": n,
            "official_wins": wins,
            "official_win_pct": round(100.0 * wins / n, 1),
            "non_time_wins": nt,
            "non_time_win_pct": round(100.0 * nt / n, 1),
            "cap_lost": capl,
            "cap_lost_pct": round(100.0 * capl / n, 1),
            "apollo_done": ap,
            "t200_sci_mean": round(statistics.mean(float(r["t200_sci"]) for r in rs), 1),
            "bkr_mean": round(statistics.mean(float(r["bankrupt_turns"]) for r in rs), 1),
            "vts_mean": round(statistics.mean(float(r["vts_score"]) for r in rs), 4),
            "t100_cities_mean": round(statistics.mean(float(r["t100_cities"]) for r in rs), 2),
            "dow_games": dows,
            "total_cp_leak": sum(max(0, int(r["cp_leak"])) for r in rs),
            "nonzero_rc": sum(1 for r in rs if int(r["rc"]) != 0),
        }

    wall_s = round(time.monotonic() - t0, 2)
    by_diff = {d: _agg([r for r in all_rows if r["difficulty"] == d]) for d in ("prince", "king")}
    by_diff_map = {}
    for d in ("prince", "king"):
        for mp in MAPS:
            by_diff_map[f"{d}_{mp.replace('.lua', '')}"] = _agg(
                [r for r in all_rows if r["difficulty"] == d and r["map"] == mp]
            )

    summary = {
        "tag": "v25_armD_balanced36_cache",
        "checkpoint": str(CKPT_ARM_D),
        "binary": str(LOCAL_V25_BIN),
        "engine_sha256": EXPECTED_V25_SHA256,
        "engine_env": dict(V25_PINNED_ENV),
        "seed_range": [BAL36_SEED_START, BAL36_SEED_START + BAL36_SEED_COUNT - 1],
        "map_balance": {mp: sum(1 for r in all_rows if r["difficulty"] == "prince" and r["map"] == mp) for mp in MAPS},
        "total_games": len(all_rows),
        "total_cp_leak": sum(max(0, int(r["cp_leak"])) for r in all_rows),
        "nonzero_rc": sum(1 for r in all_rows if int(r["rc"]) != 0),
        "wall_s": wall_s,
        "by_difficulty": by_diff,
        "by_difficulty_map": by_diff_map,
        "output_jsonl": str(OUT_BAL36_JSONL),
    }
    OUT_BAL36_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log(
        f"[Phase 1 DONE in {wall_s:.1f}s] 72 games | cp_leak={summary['total_cp_leak']} | rc!=0={summary['nonzero_rc']} | "
        f"Prince WR={by_diff['prince']['official_win_pct']}% ({by_diff['prince']['official_wins']}/36, NT={by_diff['prince']['non_time_wins']}) | "
        f"King WR={by_diff['king']['official_win_pct']}% ({by_diff['king']['official_wins']}/36, NT={by_diff['king']['non_time_wins']})"
    )
    return summary


# ============================================================================
# Phase 2 (Run 1): cf_causal_50loss_v1 Engine-Backed Counterfactual Causal Matrix
# ============================================================================
def build_loss_cohort() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build primary 49-save loss cohort + 12-save King Pangaea T40 horizon cohort."""
    rows = [
        json.loads(line)
        for line in open(VIRGIN_S16M_JSONL, encoding="utf-8")
        if json.loads(line).get("arm") == "challenger"
    ]

    primary: List[Dict[str, Any]] = []

    # 1. King Pangaea: all 11 virgin losses + 14 fresh King Pangaea candidates = 25 candidates (>=24 verified losses)
    kp_virgin = [
        r for r in rows
        if r["difficulty"] == "king" and r["map"] == "Pangaea.lua" and not r["official_win"]
    ]
    kp_virgin.sort(key=lambda r: int(r["seed"]))
    for r in kp_virgin:
        primary.append(
            {
                "case_id": f"king_P_s{r['seed']}_t70",
                "seed": int(r["seed"]),
                "difficulty": "king",
                "opp_handicap": DIFF_HANDICAP["king"],
                "map": "Pangaea.lua",
                "save_t": 70,
                "cohort": "primary",
                "source": "virgin_s16m_v3",
                "orig_cap_lost": bool(r.get("cap_lost", False)),
                "orig_loss_cause": str(r.get("loss_cause", "")),
                "orig_end_turn": int(r.get("end_turn", 0)),
                "include_i12": True,
            }
        )

    for i in range(EXTRA_KP_SEED_COUNT):
        seed = EXTRA_KP_SEED_START + i
        primary.append(
            {
                "case_id": f"king_P_s{seed}_t70",
                "seed": seed,
                "difficulty": "king",
                "opp_handicap": DIFF_HANDICAP["king"],
                "map": "Pangaea.lua",
                "save_t": 70,
                "cohort": "primary",
                "source": "fresh_kp_supplement",
                "orig_cap_lost": None,
                "orig_loss_cause": "fresh_candidate",
                "orig_end_turn": None,
                "include_i12": (i == 0),
            }
        )

    # 2. Emperor: 6 Pangaea + 6 Continents real losses (prefer alive@t100 so 100% alive@t70)
    for mp, mp_code in (("Pangaea.lua", "P"), ("Continents.lua", "C")):
        emp_sub = [
            r for r in rows
            if r["difficulty"] == "emperor" and r["map"] == mp and not r["official_win"]
        ]
        emp_sub.sort(
            key=lambda r: (
                0 if (r.get("snapshots", {}).get("t100", {}) or {}).get("alive", False) else 1,
                int(r["seed"]),
            )
        )
        for r in emp_sub[:6]:
            primary.append(
                {
                    "case_id": f"emperor_{mp_code}_s{r['seed']}_t70",
                    "seed": int(r["seed"]),
                    "difficulty": "emperor",
                    "opp_handicap": DIFF_HANDICAP["emperor"],
                    "map": mp,
                    "save_t": 70,
                    "cohort": "primary",
                    "source": "virgin_s16m_v3",
                    "orig_cap_lost": bool(r.get("cap_lost", False)),
                    "orig_loss_cause": str(r.get("loss_cause", "")),
                    "orig_end_turn": int(r.get("end_turn", 0)),
                    "include_i12": False,
                }
            )

    # 3. Deity: 4 Pangaea + 4 Continents + 4 Archipelago real losses @ T50 (100% alive@t50!)
    for mp, mp_code in (("Pangaea.lua", "P"), ("Continents.lua", "C"), ("Archipelago.lua", "A")):
        deity_sub = [
            r for r in rows
            if r["difficulty"] == "deity" and r["map"] == mp and not r["official_win"]
        ]
        deity_sub.sort(key=lambda r: int(r["seed"]))
        for r in deity_sub[:4]:
            primary.append(
                {
                    "case_id": f"deity_{mp_code}_s{r['seed']}_t50",
                    "seed": int(r["seed"]),
                    "difficulty": "deity",
                    "opp_handicap": DIFF_HANDICAP["deity"],
                    "map": mp,
                    "save_t": 50,
                    "cohort": "primary",
                    "source": "virgin_s16m_v3",
                    "orig_cap_lost": bool(r.get("cap_lost", False)),
                    "orig_loss_cause": str(r.get("loss_cause", "")),
                    "orig_end_turn": int(r.get("end_turn", 0)),
                    "include_i12": False,
                }
            )

    # 4. Horizon sub-cohort: 12 King Pangaea losses (11 virgin KP + 931001) at T40
    horizon_t40: List[Dict[str, Any]] = []
    for c in primary[:12]:
        horizon_t40.append(
            {
                "case_id": f"king_P_s{c['seed']}_t40",
                "seed": c["seed"],
                "difficulty": "king",
                "opp_handicap": DIFF_HANDICAP["king"],
                "map": "Pangaea.lua",
                "save_t": 40,
                "cohort": "horizon_t40",
                "source": c["source"],
                "orig_cap_lost": c["orig_cap_lost"],
                "orig_loss_cause": c["orig_loss_cause"],
                "orig_end_turn": c["orig_end_turn"],
                "include_i12": True,
            }
        )

    return primary, horizon_t40


def make_replay_script_jsonl(save_t: int, window_turns: int = 25) -> str:
    """Legal science & defensive tech/building priority script for [save_t, save_t + window_turns]."""
    t0 = int(save_t)
    t1 = int(save_t + window_turns)
    cmds = [
        {"subsystem": "SUB_RESEARCH", "min_turn": t0, "max_turn": t1, "exact_turn": False, "consume_once": False, "seat": 0, "tag": "TECH_CONSTRUCTION"},
        {"subsystem": "SUB_RESEARCH", "min_turn": t0, "max_turn": t1, "exact_turn": False, "consume_once": False, "seat": 0, "tag": "TECH_PHILOSOPHY"},
        {"subsystem": "SUB_RESEARCH", "min_turn": t0, "max_turn": t1, "exact_turn": False, "consume_once": False, "seat": 0, "tag": "TECH_EDUCATION"},
        {"subsystem": "SUB_RESEARCH", "min_turn": t0, "max_turn": t1, "exact_turn": False, "consume_once": False, "seat": 0, "tag": "TECH_MACHINERY"},
        {"subsystem": "SUB_RESEARCH", "min_turn": t0, "max_turn": t1, "exact_turn": False, "consume_once": False, "seat": 0, "tag": "TECH_MASONRY"},
        {"subsystem": "SUB_CITY_PRODUCTION", "min_turn": t0, "max_turn": t1, "exact_turn": False, "consume_once": False, "seat": 0, "tag": "BUILDING_WALLS"},
        {"subsystem": "SUB_CITY_PRODUCTION", "min_turn": t0, "max_turn": t1, "exact_turn": False, "consume_once": False, "seat": 0, "tag": "BUILDING_NATIONAL_COLLEGE"},
        {"subsystem": "SUB_CITY_PRODUCTION", "min_turn": t0, "max_turn": t1, "exact_turn": False, "consume_once": False, "seat": 0, "tag": "BUILDING_UNIVERSITY"},
        {"subsystem": "SUB_CITY_PRODUCTION", "min_turn": t0, "max_turn": t1, "exact_turn": False, "consume_once": False, "seat": 0, "tag": "BUILDING_LIBRARY"},
    ]
    return "\n".join(json.dumps(c) for c in cmds) + "\n"


def run_cf_causal_matrix(vms: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    _log("=== PHASE 2 (Run 1): cf_causal_50loss_v1 Engine-Backed Counterfactual Causal Matrix ===")
    t_phase2 = time.monotonic()
    OUT_CAUSAL_DIR.mkdir(parents=True, exist_ok=True)

    primary, horizon_t40 = build_loss_cohort()
    all_cases = primary + horizon_t40
    _log(
        f"[cohort] Primary={len(primary)} saves (25 KP@T70 + 12 Emp@T70 + 12 Deity@T50) + "
        f"Horizon_T40={len(horizon_t40)} saves (12 KP@T40) = {len(all_cases)} total saves"
    )

    shards: List[List[Dict[str, Any]]] = [[] for _ in vms]
    for i, c in enumerate(all_cases):
        shards[i % len(vms)].append(c)

    replay_scripts = {
        40: make_replay_script_jsonl(40, 25),
        50: make_replay_script_jsonl(50, 25),
        70: make_replay_script_jsonl(70, 25),
    }

    def _run_vm_causal_shard(
        vm: Dict[str, Any], shard_idx: int, shard_cases: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if not shard_cases:
            return [], []
        phys_cores = max(1, vm["vcpus"] // 2)
        harvest_workers = min(len(shard_cases), phys_cores)
        per_grp_par = 4 if phys_cores >= 48 else 2
        outer_workers = max(1, min(len(shard_cases), phys_cores // per_grp_par))

        py_code = f"""
import concurrent.futures, json, os, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "{REMOTE_WORK_ROOT}/scripts")
import fc_eval

BIN = "{REMOTE_PERSISTENT_BIN}"
DB = Path("{REMOTE_DB}")
LUA = Path("{REMOTE_LUA}")
WEIGHTS = "{REMOTE_WORK_ROOT}/weights/{CKPT_S16M_V3.name}"
V25_ENV = json.loads({json.dumps(json.dumps(V25_PINNED_ENV))})
CASES = json.loads({json.dumps(json.dumps(shard_cases))})
REPLAY_SCRIPTS = json.loads({json.dumps(json.dumps({str(k): v for k, v in replay_scripts.items()}))})
TURNS_LIMIT = {TURNS_LIMIT}
HARVEST_WORKERS = {harvest_workers}
OUTER_WORKERS = {outer_workers}
PER_GRP_PAR = {per_grp_par}

SHM_ROOT = Path("/dev/shm/engD_cf50_causal_s{shard_idx}")
SAVE_ROOT = Path("{REMOTE_WORK_ROOT}/saves/s{shard_idx}")
SCRIPT_ROOT = Path("{REMOTE_WORK_ROOT}/scripts/s{shard_idx}")
shutil.rmtree(SHM_ROOT, ignore_errors=True)
shutil.rmtree(SAVE_ROOT, ignore_errors=True)
SHM_ROOT.mkdir(parents=True, exist_ok=True)
SAVE_ROOT.mkdir(parents=True, exist_ok=True)
SCRIPT_ROOT.mkdir(parents=True, exist_ok=True)

script_paths = {{}}
for t_str, txt in REPLAY_SCRIPTS.items():
    p = SCRIPT_ROOT / f"replay_sci_def_t{{t_str}}.jsonl"
    p.write_text(txt, encoding="utf-8")
    script_paths[int(t_str)] = str(p)

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

def base_env_for_case(case):
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env.update(V25_ENV)
    env.update({{
        "CIV5_FULL_CONTROL_MASK": "1",
        "CIV5_FC_WEIGHTS": WEIGHTS,
        "CIV5_FC_TEMP": "0.000",
        "CIV5_FC_RECORD_SEAT0_ONLY": "1",
        "CIV5_FC_SEED": str(case["seed"]),
    }})
    if case["opp_handicap"] != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = case["opp_handicap"]
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"
    return env

def harvest_one(case):
    cid = case["case_id"]
    save_t = int(case["save_t"])
    d = SHM_ROOT / f"harv_{{cid}}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    snap_path = SAVE_ROOT / f"{{cid}}.civ5snap"
    t0 = time.monotonic()
    try:
        shutil.copyfile(DB, d / "equal.db")
        sc, ev, aud = d / "pre_sum.csv", d / "pre_ev.csv", d / "pre_audit.json"
        env = base_env_for_case(case)
        env["CIV5_FC_AUDIT_PATH"] = str(aud)
        cmd = [
            BIN, "--db", str(d / "equal.db"), "--text-db", "", "--logs", "", *lua_flags,
            "--map", case["map"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE", "--players", "6",
            "--turns", str(save_t + 1), "--seed", str(case["seed"]),
            "--save-turn", str(save_t), "--save-out", str(snap_path),
            "--summary", str(sc), "--events", str(ev),
        ]
        pr = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
        out_txt = (pr.stdout or "") + "\\n" + (pr.stderr or "")
        e0 = fc_eval.parse_events_csv(ev, seat=0) if ev.is_file() else {{}}
        s0 = fc_eval.parse_summary_csv(sc, seat=0) if sc.is_file() else {{}}
        a0 = fc_eval.parse_audit_json(aud, stdout_text=out_txt, seat=0)
        snaps = s0.get("snapshots", {{}})
        term = snaps.get("terminal", {{}})
        return {{
            "case_id": cid,
            "seed": case["seed"],
            "difficulty": case["difficulty"],
            "map": case["map"],
            "save_t": save_t,
            "cohort": case["cohort"],
            "rc": int(pr.returncode),
            "cp_leak": int(a0.get("cp_leak", -1)),
            "snap_exists": snap_path.is_file() and snap_path.stat().st_size > 1024,
            "snap_bytes": snap_path.stat().st_size if snap_path.is_file() else 0,
            "alive_at_save": bool(term.get("alive", False)),
            "cities_at_save": int(term.get("cities", 0) or 0),
            "mil_units_at_save": int(term.get("military_units", 0) or 0),
            "sci_at_save": float(term.get("sci", 0.0) or 0.0),
            "pre_bankrupt_turns": int(s0.get("bankrupt_turns", 0) or 0),
            "pre_cities_lost": int(e0.get("cities_lost", 0) or 0),
            "pre_cap_lost": bool(e0.get("cap_lost", False)),
            "elapsed_s": round(time.monotonic() - t0, 2),
        }}
    finally:
        shutil.rmtree(d, ignore_errors=True)

t_h0 = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=HARVEST_WORKERS) as ex:
    harvest_rows = list(ex.map(harvest_one, CASES))
harv_map = {{r["case_id"]: r for r in harvest_rows}}
print(f"[shard {shard_idx}] Harvested {{len(harvest_rows)}} saves in {{time.monotonic()-t_h0:.1f}}s (ok={{sum(1 for r in harvest_rows if r['snap_exists'] and r['rc']==0)}})", file=sys.stderr, flush=True)

def build_arms_for_case(case):
    t = int(case["save_t"])
    arms = [
        ("CTRL", {{}}),
        ("I1_MIL_PROD_15T", {{
            "CIV5_FC_PLAN_START_TURN": str(t),
            "CIV5_FC_PLAN_END_TURN": str(t + 15),
            "CIV5_FC_PLAN_SUB_MASK": "0x000A",
            "CIV5_FC_PLAN_BIAS": "buy_defender",
            "CIV5_FC_PLAN_BIAS_STRENGTH": "4.0",
        }}),
        ("I2_REPOS_DEF_15T", {{
            "CIV5_FC_PLAN_START_TURN": str(t),
            "CIV5_FC_PLAN_END_TURN": str(t + 15),
            "CIV5_FC_PLAN_SUB_MASK": "0x0C00",
            "CIV5_FC_PLAN_BIAS": "reposition_units",
            "CIV5_FC_PLAN_BIAS_STRENGTH": "4.0",
        }}),
        ("I3_TACTICAL_SUB", {{
            "CIV5_FC_TACTICAL_SUBSTITUTE": "1",
        }}),
        ("I4_SCRIPT_SCI_DEF", {{
            "CIV5_FC_REPLAY_SCRIPT": script_paths[t],
        }}),
    ]
    if case.get("include_i12"):
        arms.append(("I12_BUY_AND_REPOS_15T", {{
            "CIV5_FC_PLAN_START_TURN": str(t),
            "CIV5_FC_PLAN_END_TURN": str(t + 15),
            "CIV5_FC_PLAN_SUB_MASK": "0x0C0A",
            "CIV5_FC_PLAN_BIAS": "buy_and_reposition",
            "CIV5_FC_PLAN_BIAS_STRENGTH": "4.0",
        }}))
    return arms

def run_cow_case(case):
    cid = case["case_id"]
    h = harv_map[cid]
    snap_path = SAVE_ROOT / f"{{cid}}.civ5snap"
    if not h["snap_exists"]:
        return []
    save_t = int(case["save_t"])
    sim_turns = max(1, TURNS_LIMIT - save_t)
    gdir = SHM_ROOT / f"cow_{{cid}}"
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        db = gdir / "equal.db"
        shutil.copyfile(DB, db)
        arms = build_arms_for_case(case)
        branches = []
        meta = []
        for idx, (arm_name, extra_env) in enumerate(arms):
            bdir = gdir / f"b{{idx}}_{{arm_name}}"
            bdir.mkdir(parents=True, exist_ok=True)
            sc, ev, aud = bdir / "sum.csv", bdir / "ev.csv", bdir / "audit.json"
            benv = {{
                **V25_ENV,
                "CIV5_FULL_CONTROL_MASK": "1",
                "CIV5_FC_WEIGHTS": WEIGHTS,
                "CIV5_FC_TEMP": "0.000",
                "CIV5_FC_RECORD_SEAT0_ONLY": "1",
                "CIV5_FC_SEED": str(case["seed"]),
                "CIV5_FC_AUDIT_PATH": str(aud),
            }}
            if case["opp_handicap"] != "HANDICAP_PRINCE":
                benv["CIV5_VARIANT_MASK"] = "1"
                benv["CIV5_NN_OPPONENT_HANDICAP"] = case["opp_handicap"]
                benv["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
            else:
                benv["CIV5_NN_MASK"] = "0"
            benv.update(extra_env)
            branches.append({{
                "branch_id": f"{{cid}}__{{arm_name}}",
                "turns": sim_turns,
                "game_seed": int(case["seed"]),
                "reseed": False,
                "summary": str(sc),
                "events": str(ev),
                "audit_path": str(aud),
                "env": benv,
            }})
            meta.append((arm_name, sc, ev, aud))

        manifest = {{
            "schema_version": 1,
            "save_id": cid,
            "save_path": str(snap_path),
            "parallel": PER_GRP_PAR,
            "db_mode": "private_copy",
            "parent_weights": WEIGHTS,
            "parent_opp_weights": "",
            "branches": branches,
        }}
        mpath = gdir / "cow_manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        penv = base_env_for_case(case)
        cmd = [
            BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
            "--map", case["map"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE", "--players", "6",
            "--turns", str(sim_turns), "--seed", str(case["seed"]),
            "--load-save", str(snap_path),
            "--fork-branches", str(mpath),
            "--fork-parallel", str(PER_GRP_PAR),
        ]
        pr = subprocess.run(cmd, env=penv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1200)
        grp_wall = round(time.monotonic() - t0, 2)

        out_rows = []
        for arm_name, sc, ev, aud in meta:
            e0 = fc_eval.parse_events_csv(ev, seat=0) if ev.is_file() else {{}}
            s0 = fc_eval.parse_summary_csv(sc, seat=0) if sc.is_file() else {{}}
            a0 = fc_eval.parse_audit_json(aud, stdout_text="", seat=0) if aud.is_file() else {{"cp_leak": -1}}

            off = bool(e0.get("official_ended", False))
            winner = int(e0.get("winner", -1))
            vtype = str(e0.get("victory_type", "CUTOFF")).upper()
            if (not off) and int(s0.get("summary_winner", -1)) >= 0:
                off = True
                winner = int(s0["summary_winner"])
                vtype = "TIME" if int(s0.get("end_turn", 0)) >= 330 else "OFFICIAL"

            won = bool(off and winner == 0)
            nt = bool(won and ("TIME" not in vtype.upper()))
            snaps = s0.get("snapshots", {{}})
            term = snaps.get("terminal", {{}})
            term_alive = bool(term.get("alive", False))
            cap_lost = bool(h["pre_cap_lost"] or e0.get("cap_lost", False) or (not term_alive))
            t200_sci = float(snaps.get("t200", {{}}).get("sci", 0.0) or 0.0)
            t150_sci = float(snaps.get("t150", {{}}).get("sci", 0.0) or 0.0)
            t100_mil = int(snaps.get("t100", {{}}).get("military_units", 0) or 0)
            t100_cit = int(snaps.get("t100", {{}}).get("cities", 0) or 0)
            post_bkr = int(s0.get("bankrupt_turns", 0) or 0)
            post_cl = int(e0.get("cities_lost", 0) or 0)
            total_bkr = int(h["pre_bankrupt_turns"]) + post_bkr
            total_cl = int(h["pre_cities_lost"]) + post_cl
            end_turn = int(e0.get("end_turn", s0.get("end_turn", 0)) or 0)
            cp_leak = int(a0.get("cp_leak", -1))
            rc_branch = 0 if (pr.returncode == 0 and sc.is_file() and ev.is_file() and aud.is_file()) else (int(pr.returncode) if pr.returncode != 0 else 2)

            out_rows.append({{
                "case_id": cid,
                "seed": int(case["seed"]),
                "difficulty": case["difficulty"],
                "map": case["map"],
                "save_t": save_t,
                "cohort": case["cohort"],
                "source": case["source"],
                "arm": arm_name,
                "rc": rc_branch,
                "cp_leak": cp_leak,
                "orders_neural": int(a0.get("orders_neural", 0) or 0),
                "official_ended": off,
                "winner": winner,
                "victory_type": vtype,
                "official_win": won,
                "non_time_win": nt,
                "cap_lost": cap_lost,
                "term_alive": term_alive,
                "end_turn": end_turn,
                "t100_cities": t100_cit,
                "t100_mil_units": t100_mil,
                "t150_sci": t150_sci,
                "t200_sci": t200_sci,
                "bankrupt_turns": total_bkr,
                "post_bankrupt_turns": post_bkr,
                "cities_lost": total_cl,
                "post_cities_lost": post_cl,
                "cities_captured": int(e0.get("cities_captured", 0) or 0),
                "score": int(term.get("score", 0) or 0),
                "vts_score": round(float(s0.get("zero_wonder_vts", 0.0) or 0.0), 4),
                "group_wall_s": grp_wall,
                "alive_at_save": h["alive_at_save"],
            }})
        return out_rows
    finally:
        shutil.rmtree(gdir, ignore_errors=True)

t_f0 = time.monotonic()
branch_rows = []
with concurrent.futures.ThreadPoolExecutor(max_workers=OUTER_WORKERS) as ex:
    for chunk in ex.map(run_cow_case, CASES):
        branch_rows.extend(chunk)
print(f"[shard {shard_idx}] Forked {{len(branch_rows)}} branches across {{len(CASES)}} saves in {{time.monotonic()-t_f0:.1f}}s", file=sys.stderr, flush=True)

shutil.rmtree(SHM_ROOT, ignore_errors=True)
shutil.rmtree(SAVE_ROOT, ignore_errors=True)
print("__JSON_RESULT__" + json.dumps({{"harvest": harvest_rows, "branches": branch_rows}}))
"""
        r = _ssh_py_stdin(vm["ip"], py_code, timeout=2400)
        if r.stderr:
            for ln in r.stderr.strip().splitlines()[-6:]:
                _log(f"  ({vm['name']}) {ln}")
        if r.returncode != 0:
            raise RuntimeError(f"causal shard {shard_idx} on {vm['name']} rc={r.returncode}: {r.stderr[-600:]}")
        for line in reversed(r.stdout.splitlines()):
            if line.startswith("__JSON_RESULT__"):
                payload = json.loads(line[len("__JSON_RESULT__"):])
                return payload["harvest"], payload["branches"]
        raise RuntimeError(f"causal shard {shard_idx} missing __JSON_RESULT__")

    all_harvest: List[Dict[str, Any]] = []
    all_branches: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(vms)) as ex:
        futs = [ex.submit(_run_vm_causal_shard, vms[i], i, shards[i]) for i in range(len(vms))]
        for fut in concurrent.futures.as_completed(futs):
            h_rows, b_rows = fut.result()
            all_harvest.extend(h_rows)
            all_branches.extend(b_rows)

    all_harvest.sort(key=lambda r: (r["cohort"], r["difficulty"], r["map"], r["seed"]))
    all_branches.sort(key=lambda r: (r["cohort"], r["difficulty"], r["map"], r["seed"], r["arm"]))

    with open(OUT_CAUSAL_DIR / "save_harvest.jsonl", "w", encoding="utf-8") as fh:
        for r in all_harvest:
            fh.write(json.dumps(r) + "\n")
    with open(OUT_CAUSAL_DIR / "all_branches.jsonl", "w", encoding="utf-8") as fh:
        for r in all_branches:
            fh.write(json.dumps(r) + "\n")

    wall_s = round(time.monotonic() - t_phase2, 2)
    _log(f"[Phase 2 DONE in {wall_s:.1f}s] Harvested {len(all_harvest)} saves, ran {len(all_branches)} forked branches.")
    return {"wall_s": wall_s, "harvest": all_harvest, "branches": all_branches}


# ============================================================================
# Statistical Analysis & Report Generation
# ============================================================================
def _paired_ci95(diffs: List[float]) -> Tuple[float, float, float]:
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = statistics.mean(diffs)
    if n < 2:
        return m, m, m
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    half = 1.96 * se
    return m, m - half, m + half


def analyze_causal_matrix(
    harvest_rows: List[Dict[str, Any]],
    branch_rows: List[Dict[str, Any]],
    bal36_summary: Optional[Dict[str, Any]],
    meta_timing: Dict[str, Any],
) -> Dict[str, Any]:
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in branch_rows:
        by_case[r["case_id"]][r["arm"]] = r

    primary_case_ids = sorted(
        cid for cid, arms in by_case.items()
        if "CTRL" in arms and arms["CTRL"]["cohort"] == "primary"
    )
    excluded_ctrl_wins = []
    excluded_dead_at_save = []
    verified_loss_ids: List[str] = []
    for cid in primary_case_ids:
        ctrl = by_case[cid]["CTRL"]
        if not ctrl["alive_at_save"]:
            excluded_dead_at_save.append(cid)
        elif ctrl["official_win"]:
            excluded_ctrl_wins.append(cid)
        else:
            verified_loss_ids.append(cid)

    def _compute_paired_table(case_ids: List[str], arm_list: Sequence[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n_cases": len(case_ids), "arms": {}}
        if not case_ids:
            return out

        ctrl_rows = [by_case[cid]["CTRL"] for cid in case_ids if "CTRL" in by_case[cid]]
        out["ctrl_baseline"] = {
            "n": len(ctrl_rows),
            "cap_lost_n": sum(1 for r in ctrl_rows if r["cap_lost"]),
            "cap_lost_pct": round(100.0 * sum(1 for r in ctrl_rows if r["cap_lost"]) / max(1, len(ctrl_rows)), 1),
            "cap_saved_pct": round(100.0 * sum(1 for r in ctrl_rows if not r["cap_lost"]) / max(1, len(ctrl_rows)), 1),
            "official_win_pct": round(100.0 * sum(1 for r in ctrl_rows if r["official_win"]) / max(1, len(ctrl_rows)), 1),
            "non_time_win_pct": round(100.0 * sum(1 for r in ctrl_rows if r["non_time_win"]) / max(1, len(ctrl_rows)), 1),
            "t200_sci_mean": round(statistics.mean(float(r["t200_sci"]) for r in ctrl_rows), 1),
            "bkr_mean": round(statistics.mean(float(r["bankrupt_turns"]) for r in ctrl_rows), 1),
            "cities_lost_mean": round(statistics.mean(float(r["cities_lost"]) for r in ctrl_rows), 2),
            "end_turn_mean": round(statistics.mean(float(r["end_turn"]) for r in ctrl_rows), 1),
            "total_cp_leak": sum(max(0, int(r["cp_leak"])) for r in ctrl_rows),
            "nonzero_rc": sum(1 for r in ctrl_rows if int(r["rc"]) != 0),
        }

        for arm in arm_list:
            pairs = [
                (by_case[cid]["CTRL"], by_case[cid][arm])
                for cid in case_ids
                if "CTRL" in by_case[cid] and arm in by_case[cid]
            ]
            if not pairs:
                continue
            n = len(pairs)
            d_cap_saved = [(0 if t["cap_lost"] else 1) - (0 if c["cap_lost"] else 1) for c, t in pairs]
            d_win_flip = [(1 if t["official_win"] else 0) - (1 if c["official_win"] else 0) for c, t in pairs]
            d_nt_win = [(1 if t["non_time_win"] else 0) - (1 if c["non_time_win"] else 0) for c, t in pairs]
            d_t200_sci = [float(t["t200_sci"]) - float(c["t200_sci"]) for c, t in pairs]
            d_bkr = [float(t["bankrupt_turns"]) - float(c["bankrupt_turns"]) for c, t in pairs]
            d_cl = [float(t["cities_lost"]) - float(c["cities_lost"]) for c, t in pairs]
            d_end_t = [float(t["end_turn"]) - float(c["end_turn"]) for c, t in pairs]

            ctrl_capl_pairs = [(c, t) for c, t in pairs if c["cap_lost"]]
            rescued_pairs = [(c, t) for c, t in ctrl_capl_pairs if not t["cap_lost"]]
            rescued_to_win = sum(1 for _, t in rescued_pairs if t["official_win"])
            rescued_to_nt = sum(1 for _, t in rescued_pairs if t["non_time_win"])
            regressed_capl = sum(1 for c, t in pairs if (not c["cap_lost"]) and t["cap_lost"])

            diverged = sum(
                1 for c, t in pairs
                if (t["end_turn"] != c["end_turn"] or t["t200_sci"] != c["t200_sci"] or
                    t["cities_lost"] != c["cities_lost"] or t["score"] != c["score"] or
                    t["bankrupt_turns"] != c["bankrupt_turns"])
            )

            cs_m, cs_lo, cs_hi = _paired_ci95([100.0 * x for x in d_cap_saved])
            wf_m, wf_lo, wf_hi = _paired_ci95([100.0 * x for x in d_win_flip])
            nt_m, nt_lo, nt_hi = _paired_ci95([100.0 * x for x in d_nt_win])
            sc_m, sc_lo, sc_hi = _paired_ci95(d_t200_sci)

            out["arms"][arm] = {
                "n_pairs": n,
                "ctrl_cap_lost_n": len(ctrl_capl_pairs),
                "caps_rescued_n": len(rescued_pairs),
                "caps_regressed_n": regressed_capl,
                "net_caps_saved": len(rescued_pairs) - regressed_capl,
                "cap_rescue_rate_given_ctrl_capl_pct": round(
                    100.0 * len(rescued_pairs) / max(1, len(ctrl_capl_pairs)), 1
                ),
                "delta_cap_saved_pp": round(cs_m, 1),
                "delta_cap_saved_ci95": [round(cs_lo, 1), round(cs_hi, 1)],
                "win_flips_n": sum(1 for c, t in pairs if (not c["official_win"]) and t["official_win"]),
                "delta_win_flip_pp": round(wf_m, 1),
                "delta_win_flip_ci95": [round(wf_lo, 1), round(wf_hi, 1)],
                "non_time_win_flips_n": sum(1 for c, t in pairs if (not c["non_time_win"]) and t["non_time_win"]),
                "delta_non_time_win_pp": round(nt_m, 1),
                "rescued_to_official_win_n": rescued_to_win,
                "rescued_to_official_win_pct": round(
                    100.0 * rescued_to_win / max(1, len(rescued_pairs)), 1
                ) if rescued_pairs else None,
                "rescued_to_non_time_win_n": rescued_to_nt,
                "delta_t200_sci": round(sc_m, 1),
                "delta_t200_sci_ci95": [round(sc_lo, 1), round(sc_hi, 1)],
                "delta_bankrupt_turns": round(statistics.mean(d_bkr), 1),
                "delta_cities_lost": round(statistics.mean(d_cl), 2),
                "delta_end_turn": round(statistics.mean(d_end_t), 1),
                "diverged_from_ctrl_n": diverged,
                "diverged_from_ctrl_pct": round(100.0 * diverged / n, 1),
                "total_cp_leak": sum(max(0, int(t["cp_leak"])) for _, t in pairs),
                "nonzero_rc": sum(1 for _, t in pairs if int(t["rc"]) != 0),
                "mean_t200_sci": round(statistics.mean(float(t["t200_sci"]) for _, t in pairs), 1),
                "mean_bankrupt_turns": round(statistics.mean(float(t["bankrupt_turns"]) for _, t in pairs), 1),
                "mean_cities_lost": round(statistics.mean(float(t["cities_lost"]) for _, t in pairs), 2),
            }
        return out

    main_arms = ("I1_MIL_PROD_15T", "I2_REPOS_DEF_15T", "I3_TACTICAL_SUB", "I4_SCRIPT_SCI_DEF")
    all_arms_plus_i12 = (*main_arms, "I12_BUY_AND_REPOS_15T")

    overall_primary = _compute_paired_table(verified_loss_ids, main_arms)

    by_diff: Dict[str, Any] = {}
    for diff in ("king", "emperor", "deity"):
        ids = [cid for cid in verified_loss_ids if by_case[cid]["CTRL"]["difficulty"] == diff]
        by_diff[diff] = _compute_paired_table(ids, main_arms)

    by_diff_map: Dict[str, Any] = {}
    for diff in ("king", "emperor", "deity"):
        for mp in MAPS:
            ids = [
                cid for cid in verified_loss_ids
                if by_case[cid]["CTRL"]["difficulty"] == diff and by_case[cid]["CTRL"]["map"] == mp
            ]
            if ids:
                by_diff_map[f"{diff}_{mp.replace('.lua', '')}"] = _compute_paired_table(ids, main_arms)

    t40_ids = sorted(
        cid for cid, arms in by_case.items()
        if "CTRL" in arms and arms["CTRL"]["cohort"] == "horizon_t40" and not arms["CTRL"]["official_win"]
    )
    t40_seeds = {by_case[cid]["CTRL"]["seed"] for cid in t40_ids}
    matched_t70_ids = sorted(
        cid for cid in verified_loss_ids
        if by_case[cid]["CTRL"]["difficulty"] == "king"
        and by_case[cid]["CTRL"]["map"] == "Pangaea.lua"
        and by_case[cid]["CTRL"]["seed"] in t40_seeds
    )
    horizon_comparison = {
        "matched_kp_seeds": sorted(t40_seeds),
        "t40": _compute_paired_table(t40_ids, all_arms_plus_i12),
        "t70": _compute_paired_table(matched_t70_ids, all_arms_plus_i12),
    }

    kp_tbl = by_diff_map.get("king_Pangaea", {})
    kp_i1 = kp_tbl.get("arms", {}).get("I1_MIL_PROD_15T", {})
    kp_i2 = kp_tbl.get("arms", {}).get("I2_REPOS_DEF_15T", {})
    kp_i3 = kp_tbl.get("arms", {}).get("I3_TACTICAL_SUB", {})
    kp_i4 = kp_tbl.get("arms", {}).get("I4_SCRIPT_SCI_DEF", {})

    i1_resc = int(kp_i1.get("caps_rescued_n", 0) or 0)
    i3_resc = int(kp_i3.get("caps_rescued_n", 0) or 0)
    h1_ratio = (float(i3_resc) / float(i1_resc)) if i1_resc > 0 else (float("inf") if i3_resc > 0 else 0.0)
    h1_supported = bool(i3_resc >= max(2, 2 * i1_resc))

    all_kp_rescued = 0
    all_kp_rescued_wins = 0
    kp_ids = [cid for cid in verified_loss_ids if by_case[cid]["CTRL"]["difficulty"] == "king" and by_case[cid]["CTRL"]["map"] == "Pangaea.lua"]
    for cid in kp_ids:
        c = by_case[cid]["CTRL"]
        if not c["cap_lost"]:
            continue
        for arm in main_arms:
            t = by_case[cid].get(arm)
            if t and not t["cap_lost"]:
                all_kp_rescued += 1
                if t["official_win"]:
                    all_kp_rescued_wins += 1

    hypotheses = {
        "H1_tactical_ge_2x_mil_prod_on_KP": {
            "question": "Does tactical combat (I3) rescue >=2x as many King Pangaea capitals as military build/buy (I1)?",
            "kp_n_losses": kp_tbl.get("n_cases", 0),
            "kp_ctrl_cap_lost_n": kp_tbl.get("ctrl_baseline", {}).get("cap_lost_n", 0),
            "I1_caps_rescued": i1_resc,
            "I2_caps_rescued": int(kp_i2.get("caps_rescued_n", 0) or 0),
            "I3_caps_rescued": i3_resc,
            "I4_caps_rescued": int(kp_i4.get("caps_rescued_n", 0) or 0),
            "ratio_I3_over_I1": None if math.isinf(h1_ratio) else round(h1_ratio, 2),
            "ratio_is_inf": math.isinf(h1_ratio),
            "verdict": "CONFIRMED" if h1_supported else "FALSIFIED",
        },
        "H2_kp_cap_rescue_to_win_conversion": {
            "question": "When capitals ARE causally rescued on King Pangaea, what % convert to Official Wins vs stalling out?",
            "I3_rescued_n": kp_i3.get("caps_rescued_n", 0),
            "I3_rescued_to_official_win_n": kp_i3.get("rescued_to_official_win_n", 0),
            "I3_conversion_pct": kp_i3.get("rescued_to_official_win_pct"),
            "I3_rescued_to_non_time_win_n": kp_i3.get("rescued_to_non_time_win_n", 0),
            "pooled_all_arms_rescued_n": all_kp_rescued,
            "pooled_all_arms_official_wins_n": all_kp_rescued_wins,
            "pooled_conversion_pct": round(100.0 * all_kp_rescued_wins / max(1, all_kp_rescued), 1) if all_kp_rescued else None,
        },
    }

    pure_neural_arms = {"CTRL", "I1_MIL_PROD_15T", "I2_REPOS_DEF_15T", "I4_SCRIPT_SCI_DEF", "I12_BUY_AND_REPOS_15T"}
    pure_rows = [r for r in branch_rows if r["arm"] in pure_neural_arms]
    tact_rows = [r for r in branch_rows if r["arm"] == "I3_TACTICAL_SUB"]
    integrity = {
        "harvest_total": len(harvest_rows),
        "harvest_ok": sum(1 for r in harvest_rows if r["rc"] == 0 and r["snap_exists"]),
        "harvest_cp_leak": sum(max(0, int(r["cp_leak"])) for r in harvest_rows),
        "branches_total": len(branch_rows),
        "branches_nonzero_rc": sum(1 for r in branch_rows if int(r["rc"]) != 0),
        "pure_neural_branches_n": len(pure_rows),
        "pure_neural_total_cp_leak": sum(max(0, int(r["cp_leak"])) for r in pure_rows),
        "tactical_sub_branches_n": len(tact_rows),
        "tactical_sub_total_cp_leak": sum(max(0, int(r["cp_leak"])) for r in tact_rows),
        "primary_candidates_n": len(primary_case_ids),
        "verified_real_losses_n": len(verified_loss_ids),
        "excluded_ctrl_wins": excluded_ctrl_wins,
        "excluded_dead_at_save": excluded_dead_at_save,
    }

    return {
        "tag": "cf_causal_50loss_v1",
        "checkpoint": str(CKPT_S16M_V3),
        "binary": str(LOCAL_V25_BIN),
        "engine_sha256": EXPECTED_V25_SHA256,
        "engine_env": dict(V25_PINNED_ENV),
        "timing_and_cost": meta_timing,
        "integrity": integrity,
        "hypotheses": hypotheses,
        "overall_primary": overall_primary,
        "by_difficulty": by_diff,
        "by_difficulty_map": by_diff_map,
        "horizon_t40_vs_t70_kp12": horizon_comparison,
        "balanced36_armD_cache_summary": bal36_summary,
    }


def write_causal_report_md(summary: Dict[str, Any], out_path: Path) -> None:
    integ = summary["integrity"]
    tc = summary["timing_and_cost"]
    h1 = summary["hypotheses"]["H1_tactical_ge_2x_mil_prod_on_KP"]
    h2 = summary["hypotheses"]["H2_kp_cap_rescue_to_win_conversion"]
    bal = summary.get("balanced36_armD_cache_summary") or {}
    vms_str = ", ".join(tc["vms_used"])

    lines: List[str] = []
    lines.append("# Counterfactual Causal Matrix (`cf_causal_50loss_v1`) & Balanced 36-Seed `v25` Arm D Cache")
    lines.append("")
    lines.append(f"- **Primary Checkpoint (Run 1)**: `{summary['checkpoint']}` (`s16m_v3`)")
    lines.append(f"- **Binary**: `{summary['binary']}` (`sha256={summary['engine_sha256'][:16]}...`)")
    lines.append(
        f"- **Verified Real Losses**: **{integ['verified_real_losses_n']}** primary losses "
        f"(excluded CTRL wins: {len(integ['excluded_ctrl_wins'])}, dead at save: {len(integ['excluded_dead_at_save'])}) "
        f"+ 12 King Pangaea `T40` horizon saves"
    )
    lines.append(
        f"- **Audit Integrity**: `rc!=0` = **{integ['branches_nonzero_rc']}/{integ['branches_total']}**, "
        f"pure-neural/script `cp_leak` = **{integ['pure_neural_total_cp_leak']}** across {integ['pure_neural_branches_n']} branches, "
        f"`I3_TACTICAL_SUB` `cp_leak` = **{integ['tactical_sub_total_cp_leak']}** across {integ['tactical_sub_branches_n']} branches"
    )
    lines.append(
        f"- **Wall Time & Spot Cost**: Total wall `{tc['total_wall_s']:.1f}s` "
        f"(Run 2 bal36: `{tc.get('phase1_wall_s', 0):.1f}s`, Run 1 causal: `{tc.get('phase2_wall_s', 0):.1f}s`), "
        f"estimated GCP Spot cost **`${tc['estimated_spot_cost_usd']:.3f}`** on `{vms_str}`"
    )
    lines.append("")

    lines.append("## Falsifiable Hypotheses")
    ratio_str = "inf" if h1["ratio_is_inf"] else str(h1["ratio_I3_over_I1"])
    lines.append(f"1. **H1 (`I3_TACTICAL_SUB` >= 2x `I1_MIL_PROD_15T` capital rescues on King Pangaea)**: **{h1['verdict']}**")
    lines.append(f"   - King Pangaea CTRL capital losses: `{h1['kp_ctrl_cap_lost_n']}/{h1['kp_n_losses']}`")
    lines.append(
        f"   - Capitals rescued: `I1_MIL_PROD_15T` = **{h1['I1_caps_rescued']}**, `I2_REPOS_DEF_15T` = **{h1['I2_caps_rescued']}**, "
        f"`I3_TACTICAL_SUB` = **{h1['I3_caps_rescued']}**, `I4_SCRIPT_SCI_DEF` = **{h1['I4_caps_rescued']}** (ratio `I3/I1 = {ratio_str}x`)"
    )
    lines.append("2. **H2 (Win conversion rate once a King Pangaea capital IS causally rescued)**:")
    lines.append(
        f"   - Under `I3_TACTICAL_SUB`: **{h2['I3_rescued_to_official_win_n']}/{h2['I3_rescued_n']}** "
        f"(`{h2['I3_conversion_pct']}%` Official Win, `{h2['I3_rescued_to_non_time_win_n']}` Non-Time Win)"
    )
    lines.append(
        f"   - Pooled across all 4 arms: **{h2['pooled_all_arms_official_wins_n']}/{h2['pooled_all_arms_rescued_n']}** "
        f"(`{h2['pooled_conversion_pct']}%` Official Win)"
    )
    lines.append("")

    def _emit_table(title: str, tbl: Dict[str, Any]) -> None:
        lines.append(f"### {title} (`N={tbl.get('n_cases', 0)}` verified losses)")
        cb = tbl.get("ctrl_baseline", {})
        if cb:
            lines.append(
                f"CTRL baseline: CapL `{cb['cap_lost_n']}/{cb['n']} ({cb['cap_lost_pct']}%)`, "
                f"OffWin `{cb['official_win_pct']}%`, T200Sci `{cb['t200_sci_mean']}`, "
                f"BkrT `{cb['bkr_mean']}`, CitiesLost `{cb['cities_lost_mean']}`, EndT `{cb['end_turn_mean']}`."
            )
        lines.append("")
        lines.append("| Intervention | N | CapRescued (of CTRL CapL) | ΔCapSaved (95% CI) | ΔWinFlip (95% CI) | ΔNonTimeWin | Rescued→Win% | ΔT200Sci | ΔBkrT | ΔCitiesLost | Diverged% | cp_leak | rc!=0 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm_name, a in (tbl.get("arms") or {}).items():
            r2w = f"{a['rescued_to_official_win_pct']}%" if a["rescued_to_official_win_pct"] is not None else "—"
            cs_ci = a["delta_cap_saved_ci95"]
            wf_ci = a["delta_win_flip_ci95"]
            lines.append(
                f"| `{arm_name}` | {a['n_pairs']} | {a['caps_rescued_n']}/{a['ctrl_cap_lost_n']} ({a['cap_rescue_rate_given_ctrl_capl_pct']}%) | "
                f"{a['delta_cap_saved_pp']:+.1f}pp [{cs_ci[0]:+.1f}, {cs_ci[1]:+.1f}] | "
                f"{a['delta_win_flip_pp']:+.1f}pp [{wf_ci[0]:+.1f}, {wf_ci[1]:+.1f}] | "
                f"{a['delta_non_time_win_pp']:+.1f}pp | {r2w} | "
                f"{a['delta_t200_sci']:+.1f} | {a['delta_bankrupt_turns']:+.1f} | {a['delta_cities_lost']:+.2f} | "
                f"{a['diverged_from_ctrl_pct']}% | {a['total_cp_leak']} | {a['nonzero_rc']} |"
            )
        lines.append("")

    lines.append("## Overall Primary Paired Causal Attribution")
    _emit_table("All Verified Real Losses (King Pangaea + Emperor P/C + Deity P/C/A)", summary["overall_primary"])

    lines.append("## Breakdown by Difficulty")
    for diff in ("king", "emperor", "deity"):
        if diff in summary["by_difficulty"]:
            _emit_table(diff.capitalize(), summary["by_difficulty"][diff])

    lines.append("## Breakdown by Difficulty × Map")
    for k, tbl in summary["by_difficulty_map"].items():
        _emit_table(k, tbl)

    lines.append("## Intervention Horizon Comparison (`T40` vs `T70`) + `I1+I2` Synergy on 12 King Pangaea Losses")
    hc = summary["horizon_t40_vs_t70_kp12"]
    _emit_table("King Pangaea 12-Seed Subset @ T40 Checkpoint", hc["t40"])
    _emit_table("Same King Pangaea 12-Seed Subset @ T70 Checkpoint", hc["t70"])

    if bal:
        lines.append("## Run 2: Balanced 36-Seed `v25` Arm D Screen Cache (`930101..930136`)")
        lines.append(
            f"- Output: `{bal['output_jsonl']}` (`{bal['total_games']}` games, "
            f"`cp_leak={bal['total_cp_leak']}`, `rc!=0={bal['nonzero_rc']}`, wall `{bal['wall_s']}s`)"
        )
        lines.append("")
        lines.append("| Difficulty | N | OffWin% | NonTime% | CapL% | Apollo | T200Sci | BkrT | VTS | T100 Cities | cp_leak |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for d in ("prince", "king"):
            bd = bal["by_difficulty"][d]
            lines.append(
                f"| {d.capitalize()} | {bd['n']} | **{bd['official_win_pct']}%** ({bd['official_wins']}/{bd['n']}) | "
                f"{bd['non_time_win_pct']}% ({bd['non_time_wins']}) | {bd['cap_lost_pct']}% | {bd['apollo_done']} | "
                f"{bd['t200_sci_mean']} | {bd['bkr_mean']} | {bd['vts_mean']} | {bd['t100_cities_mean']} | {bd['total_cp_leak']} |"
            )
        lines.append("")
        lines.append("### Per-Map Breakdown (Balanced 36-Seed Arm D Cache)")
        lines.append("| Slice | N | OffWin% | NonTime% | CapL% | T200Sci | BkrT | VTS |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in bal["by_difficulty_map"].items():
            lines.append(
                f"| `{k}` | {v['n']} | {v['official_win_pct']}% ({v['official_wins']}/{v['n']}) | "
                f"{v['non_time_win_pct']}% | {v['cap_lost_pct']}% | {v['t200_sci_mean']} | {v['bkr_mean']} | {v['vts_mean']} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Engineer D: 50-Loss Causal Matrix + Balanced 36-Seed Arm D Cache")
    parser.add_argument("--num-vms", type=int, default=2, help="Number of Spot CPU VMs to claim from allowed 6-VM pool")
    parser.add_argument("--skip-bal36", action="store_true", help="Skip Run 2 if already completed")
    parser.add_argument("--skip-causal", action="store_true", help="Skip Run 1 if already completed")
    args = parser.parse_args()

    t_start = time.monotonic()
    vms = claim_and_prepare_vms(target_count=args.num_vms)
    bal36_summary: Optional[Dict[str, Any]] = None
    phase1_wall = 0.0
    phase2_wall = 0.0

    try:
        if not args.skip_bal36:
            bal36_summary = run_balanced36_armd_cache(vms)
            phase1_wall = float(bal36_summary["wall_s"])
        elif OUT_BAL36_SUMMARY.is_file():
            bal36_summary = json.loads(OUT_BAL36_SUMMARY.read_text(encoding="utf-8"))
            phase1_wall = float(bal36_summary.get("wall_s", 0.0))

        if not args.skip_causal:
            p2 = run_cf_causal_matrix(vms)
            phase2_wall = float(p2["wall_s"])
            phase2_session_wall = round(time.monotonic() - t_start, 2)
            total_wall = round(phase2_session_wall + (phase1_wall if args.skip_bal36 else 0.0), 2)
            total_rate_hr = sum(float(v["rate_hr"]) for v in vms)
            est_cost = round(((phase2_session_wall + (phase1_wall + 80.0 if args.skip_bal36 else 0.0)) / 3600.0) * total_rate_hr, 4)
            meta_timing = {
                "total_wall_s": total_wall,
                "phase1_wall_s": phase1_wall,
                "phase2_wall_s": phase2_wall,
                "vms_used": [v["name"] for v in vms],
                "total_vcpus": sum(int(v["vcpus"]) for v in vms),
                "combined_spot_rate_usd_hr": round(total_rate_hr, 2),
                "estimated_spot_cost_usd": est_cost,
            }
            summary = analyze_causal_matrix(p2["harvest"], p2["branches"], bal36_summary, meta_timing)
            (OUT_CAUSAL_DIR / "causal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            write_causal_report_md(summary, OUT_CAUSAL_DIR / "causal_report.md")
            _log(f"=== ALL DONE | wall={total_wall:.1f}s | est_spot_cost=${est_cost:.3f} ===")
            _log(f"Report: {OUT_CAUSAL_DIR / 'causal_report.md'}")
            _log(f"Summary JSON: {OUT_CAUSAL_DIR / 'causal_summary.json'}")
            _log(f"Balanced 36-seed cache: {OUT_BAL36_JSONL}")
    finally:
        cleanup_and_release_vms(vms)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
