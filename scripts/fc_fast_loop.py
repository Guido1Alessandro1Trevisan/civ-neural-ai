#!/usr/bin/env python3
"""Super-fast <=10-minute experiment loop (cached Arm D bank + warm CPU workers + ledger screens/hr).

Commands:
  1) batch-train: Train 1..N variants back-to-back in ONE A100 boot (~2 min/model, ~$0.09).
  2) cached-screen: Screen 1..N variants on 18 held-out maps (899101..899106: 6 Prince + 6 King + 6 Deity)
     against 100% CACHED Arm D results (same binary/db/lua/RNG, cp_leak=0) on warm Spot VM(s) (~2.5 min!),
     reporting Guido's 3 counts (bankruptcy imp/wors, capitals gained/lost, official wins gained/lost),
     ADVANCE/DROP/MORE_EVIDENCE verdict, and logging screens/hr to runs/lab_velocity_ledger.jsonl.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import re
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

import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import run_native_32plan_pilot_live as live  # noqa: E402

BINARY = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v23-avx2"
LOCAL_BINARY = REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v23-avx2"
BINARY_DEB12 = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v23-deb12-avx2"
LOCAL_BINARY_DEB12 = REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v23-deb12-avx2"
BINARY_V24 = "/home/guido/civ/runs/bin/civ5-headless-fc-pure-v24-avx2"
LOCAL_BINARY_V24 = REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v24-avx2"
BINARY_V25 = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25-avx2"
LOCAL_BINARY_V25 = REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v25-avx2"
BINARY_V25_2 = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25_2-avx2"
LOCAL_BINARY_V25_2 = REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v25_2-avx2"
BINARY_V25_3 = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25_3-avx2"
LOCAL_BINARY_V25_3 = REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v25_3-avx2"
EXPECTED_V25_SHA256 = "5437b5b5c281b5709c7dd69618c3e14a6b3442316e1883f29e10c7ddb20b530f"
ARM_D = REPO_ROOT / "runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc"
CACHED_ARMD_JSONL = REPO_ROOT / "runs/fast_screens/v23_armD_exact_cache_899401_899418.jsonl"
CACHED_ARMD_V23IFACE1_JSONL = REPO_ROOT / "runs/fast_screens/v23iface1_armD_exact_cache_899401_899418.jsonl"
CACHED_ARMD_V24_EMA15_RIVALOBS_JSONL = REPO_ROOT / "runs/fast_screens/v24_ema15_rivalobs_armD_exact_cache_899401_899418.jsonl"
CACHED_ARMD_V25_NAVAL_ECON_JSONL = REPO_ROOT / "runs/fast_screens/v25_naval_econ_armD_exact_cache_899401_899418.jsonl"
CACHED_ARMD_V25_BALANCED36_JSONL = REPO_ROOT / "runs/fast_screens/v25_armD_balanced36_cache.jsonl"
LEDGER_JSONL = REPO_ROOT / "runs/lab_velocity_ledger.jsonl"

VM_ZONES: Dict[str, str] = {
    "civ5-rl-train-1": "us-central1-a",
    "civ5-rl-exp2": "us-east1-b",
    "civ5-rl-exp4": "us-east4-a",
    "civ5-rl-big-w2": "us-west2-a",
    "civ5-rl-big-w4": "us-west4-a",
    "civ5-rl-big-e5": "us-east5-a",
    "civ5-rl-big-s1": "us-south1-a",
    "civ5-rl-exp3": "us-central1-b",
    "civ5-rl-big-c1": "us-central1-c",
    "civ5-rl-big-e1": "us-east1-c",
    "civ5-rl-big-e4": "us-east4-b",
    "civ5-rl-big-w4n": "us-west4-b",
    "civ5-rl-big-e5n": "us-east5-b",
    "civ5-rl-big-s1n": "us-south1-b",
}


def _ssh(ip: str, cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-n", "-i", live.SSH_KEY, "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=12", f"guido@{ip}", cmd],
        check=check,
        text=True,
    )


def _scp_to(local: Path, ip: str, remote: str) -> None:
    subprocess.run(
        ["scp", "-q", "-i", live.SSH_KEY, "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no", str(local), f"guido@{ip}:{remote}"],
        check=True,
    )


def _scp_from(ip: str, remote: str, local: Path) -> None:
    subprocess.run(
        ["scp", "-q", "-i", live.SSH_KEY, "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no", f"guido@{ip}:{remote}", str(local)],
        check=True,
    )


def _parse_glibc_version(ldd_output: str, os_release: str = "") -> Tuple[int, int]:
    """Parse (major, minor) glibc version from `ldd --version` (fallback: /etc/os-release)."""
    first_line = next((ln.strip() for ln in (ldd_output or "").splitlines() if ln.strip()), "")
    m = re.search(r"(\d+)\.(\d+)\s*$", first_line)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m2 = re.search(r"GLIBC[^0-9]*(\d+)\.(\d+)", first_line, re.IGNORECASE)
    if m2:
        return (int(m2.group(1)), int(m2.group(2)))
    os_low = (os_release or "").lower()
    if "debian" in os_low and ("version_id=\"12\"" in os_low or "bookworm" in os_low):
        return (2, 36)
    return (2, 39)


def _select_v23_binary_for_vm(ip: str) -> Tuple[Path, str, Tuple[int, int]]:
    """Detect remote VM glibc/OS and choose v23-deb12 (glibc < 2.39) vs Ubuntu v23 (glibc >= 2.39)."""
    r = subprocess.run(
        [
            "ssh", "-n", "-i", live.SSH_KEY,
            "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=12",
            f"guido@{ip}",
            "ldd --version 2>&1 | head -n 1; echo ---OS---; cat /etc/os-release 2>/dev/null || true",
        ],
        capture_output=True, text=True, check=False,
    )
    ldd_part, _, os_part = (r.stdout or "").partition("---OS---")
    ver = _parse_glibc_version(ldd_part, os_part)
    if ver < (2, 39):
        return (LOCAL_BINARY_DEB12, BINARY_DEB12, ver)
    return (LOCAL_BINARY, BINARY, ver)


def _ensure_remote_binary(
    name: str,
    ip: str,
    primary_remote: str,
    local_bin: Path,
    expected_sha: str,
    fallback_dirs: Tuple[str, ...] = ("/home/guido/civ5-work/bin", "$HOME/civ5_bin"),
) -> str:
    """Verify or atomically stage `local_bin` on `ip` with exact SHA256 verification."""
    candidates: List[str] = [primary_remote]
    for d in fallback_dirs:
        p = f"{d.rstrip('/')}/{local_bin.name}"
        if p not in candidates:
            candidates.append(p)

    # 1. Reuse any existing verified executable on the VM (zero SCP overhead).
    for cand in candidates:
        r = subprocess.run(
            [
                "ssh", "-n", "-i", live.SSH_KEY,
                "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=12",
                f"guido@{ip}",
                f'P={cand}; if [ -x "$P" ]; then sha256sum "$P" | awk \'{{print $1}}\'; fi',
            ],
            capture_output=True, text=True, check=False,
        )
        if r.returncode == 0 and r.stdout.strip() == expected_sha:
            r_abs = subprocess.run(
                [
                    "ssh", "-n", "-i", live.SSH_KEY,
                    "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=12",
                    f"guido@{ip}",
                    f'P={cand}; echo "$P"',
                ],
                capture_output=True, text=True, check=False,
            )
            return r_abs.stdout.strip() or cand

    # 2. Stage to first writable persistent path and verify exact SHA256.
    stage_order = [c for c in candidates if c != primary_remote] + [primary_remote]
    for cand in stage_order:
        r_dir = subprocess.run(
            [
                "ssh", "-n", "-i", live.SSH_KEY,
                "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=12",
                f"guido@{ip}",
                f'P={cand}; D=$(dirname "$P"); mkdir -p "$D" && [ -w "$D" ] && echo "$P"',
            ],
            capture_output=True, text=True, check=False,
        )
        resolved = r_dir.stdout.strip()
        if r_dir.returncode != 0 or not resolved:
            continue
        tmp_remote = f"{resolved}.tmp.{os.getpid()}"
        try:
            _scp_to(local_bin, ip, tmp_remote)
            r_mv = subprocess.run(
                [
                    "ssh", "-n", "-i", live.SSH_KEY,
                    "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=12",
                    f"guido@{ip}",
                    f'chmod +x "{tmp_remote}" && mv -f "{tmp_remote}" "{resolved}" && sha256sum "{resolved}" | awk \'{{print $1}}\'',
                ],
                capture_output=True, text=True, check=False,
            )
            if r_mv.returncode == 0 and r_mv.stdout.strip() == expected_sha:
                print(f"[cached-screen] {name} staged verified {local_bin.name} -> {resolved} (sha={expected_sha[:12]})", flush=True)
                return resolved
        except Exception:
            pass
    return ""


def _ensure_vm_ready(
    name: str,
    zone: str,
    run_id: str,
    use_v24: bool = False,
    use_v25: bool = False,
    use_v25_2: bool = False,
    use_v25_3: bool = False,
    binary_override: str = "",
) -> Dict[str, Any]:
    """Start VM if needed, ensure matching binary + scripts exist, return connection info."""
    acct = fleet._gcloud_auth_args()
    r = subprocess.run(["gcloud", "compute", "instances", "describe", name, f"--zone={zone}", "--format=value(status,networkInterfaces[0].accessConfigs[0].natIP)", *acct], capture_output=True, text=True)
    parts = r.stdout.strip().split()
    status = parts[0] if parts else ""
    if status != "RUNNING":
        subprocess.run(["gcloud", "compute", "instances", "start", name, f"--zone={zone}", "--quiet", *acct], check=True, capture_output=True)
    ip = ""
    for _ in range(40):
        r2 = subprocess.run(["gcloud", "compute", "instances", "describe", name, f"--zone={zone}", "--format=value(status,networkInterfaces[0].accessConfigs[0].natIP)", *acct], capture_output=True, text=True)
        p2 = r2.stdout.strip().split()
        ip = p2[1] if len(p2) >= 2 else ""
        if ip and _ssh(ip, "echo ok >/dev/null", check=False).returncode == 0:
            break
        time.sleep(2)
    if not ip:
        raise RuntimeError(f"VM {name} failed to acquire SSH IP")
    rr = f"/tmp/fc_fast_{run_id}"
    _ssh(ip, f"mkdir -p {rr}/scripts {rr}/weights /home/guido/civ5-work/bin")
    if binary_override:
        local_custom = Path(binary_override).expanduser().resolve()
        if not local_custom.is_file():
            raise FileNotFoundError(f"Missing --binary {local_custom}")
        custom_sha = hashlib.sha256(local_custom.read_bytes()).hexdigest()
        remote_bin = _ensure_remote_binary(
            name,
            ip,
            f"/home/guido/civ5-work/bin/{local_custom.name}",
            local_custom,
            custom_sha,
            fallback_dirs=("/home/guido/civ5-work/bin", "$HOME/civ5_bin"),
        )
        if not remote_bin:
            raise RuntimeError(f"VM {name} failed to stage verified binary {local_custom.name}")
        glibc_str = "universal"
    elif use_v25_3:
        if not LOCAL_BINARY_V25_3.is_file():
            raise FileNotFoundError(f"Missing {LOCAL_BINARY_V25_3}")
        v25_3_sha = hashlib.sha256(LOCAL_BINARY_V25_3.read_bytes()).hexdigest()
        remote_bin = _ensure_remote_binary(
            name,
            ip,
            BINARY_V25_3,
            LOCAL_BINARY_V25_3,
            v25_3_sha,
            fallback_dirs=("/home/guido/civ5-work/bin", "$HOME/civ5_bin"),
        )
        if not remote_bin:
            raise RuntimeError(f"VM {name} failed to stage verified v25_3 binary {LOCAL_BINARY_V25_3.name}")
        glibc_str = "universal"
    elif use_v25_2:
        if not LOCAL_BINARY_V25_2.is_file():
            raise FileNotFoundError(f"Missing {LOCAL_BINARY_V25_2}")
        v25_2_sha = hashlib.sha256(LOCAL_BINARY_V25_2.read_bytes()).hexdigest()
        remote_bin = _ensure_remote_binary(
            name,
            ip,
            BINARY_V25_2,
            LOCAL_BINARY_V25_2,
            v25_2_sha,
            fallback_dirs=("/home/guido/civ5-work/bin", "$HOME/civ5_bin"),
        )
        if not remote_bin:
            raise RuntimeError(f"VM {name} failed to stage verified v25_2 binary {LOCAL_BINARY_V25_2.name}")
        glibc_str = "universal"
    elif use_v25:
        if not LOCAL_BINARY_V25.is_file():
            raise FileNotFoundError(f"Missing {LOCAL_BINARY_V25}")
        v25_sha = hashlib.sha256(LOCAL_BINARY_V25.read_bytes()).hexdigest()
        remote_bin = _ensure_remote_binary(
            name,
            ip,
            BINARY_V25,
            LOCAL_BINARY_V25,
            v25_sha,
            fallback_dirs=("/home/guido/civ5-work/bin", "$HOME/civ5_bin"),
        )
        if not remote_bin:
            raise RuntimeError(f"VM {name} failed to stage verified v25 binary {LOCAL_BINARY_V25.name}")
        glibc_str = "universal"
    elif use_v24:
        if not LOCAL_BINARY_V24.is_file():
            raise FileNotFoundError(f"Missing {LOCAL_BINARY_V24}")
        v24_sha = hashlib.sha256(LOCAL_BINARY_V24.read_bytes()).hexdigest()
        remote_bin = _ensure_remote_binary(
            name,
            ip,
            BINARY_V24,
            LOCAL_BINARY_V24,
            v24_sha,
            fallback_dirs=("/home/guido/civ5-work/bin", "$HOME/civ5_bin"),
        )
        if not remote_bin:
            raise RuntimeError(f"VM {name} failed to stage verified v24 binary {LOCAL_BINARY_V24.name}")
        glibc_str = "universal"
    else:
        local_bin, remote_bin, glibc_ver = _select_v23_binary_for_vm(ip)
        if _ssh(ip, f"test -x {remote_bin}", check=False).returncode != 0:
            if not local_bin.is_file():
                raise FileNotFoundError(f"Missing {local_bin} (for remote glibc {glibc_ver[0]}.{glibc_ver[1]})")
            _scp_to(local_bin, ip, remote_bin)
            _ssh(ip, f"chmod +x {remote_bin}")
        glibc_str = f"{glibc_ver[0]}.{glibc_ver[1]}"
    fleet._scp_to([REPO_ROOT / "scripts/fc_eval.py"], ip, f"{rr}/scripts/")
    return {"name": name, "zone": zone, "ip": ip, "remote_root": rr, "binary": remote_bin, "glibc": glibc_str}


def extract_sub_kl_12(metrics: Dict[str, Any]) -> Any:
    """Extract SUB 12 (SUB_DIPLOMACY_PROACTIVE) policy drift from train metrics dict."""
    le = metrics.get("last_epoch", metrics) or {}
    ov = metrics.get("offline_val") or {}
    vdr = ov.get("val_policy_drift_by_subsystem") or le.get("policy_drift_by_subsystem") or {}
    if isinstance(vdr, dict):
        if "12" in vdr and vdr["12"] is not None:
            return vdr["12"]
        if 12 in vdr and vdr[12] is not None:
            return vdr[12]
    for cand in (ov.get("val_sub_kl_12"), ov.get("sub_kl_12"), le.get("sub_kl_12")):
        if cand is not None:
            return cand
    return None


DOW_RATE_KILL_THRESHOLD: float = 0.12
PRINCE_DOW_RATE_KILL_THRESHOLD: float = 0.15


def evaluate_cached_screen_verdict(
    *,
    n_maps: int,
    failed: int,
    leaks: int,
    net_wins: int,
    net_caps: int,
    peace_mean_dbkr: float,
    deity_mean_dsci: float,
    dow_rate: float = 0.0,
    prince_dow_rate: float = 0.0,
    prince_net_wins: int = 0,
) -> Tuple[str, str]:
    """Classify a cached-screen candidate into `(verdict, reason)`.

    Kill-switches & guards (Track 2K/2L):
      - Crash -> `ERROR_CRASH(...)`
      - `cp_leak > 0` -> `DROP` (`CP_LEAK`)
      - `dow_rate > 0.12` or `prince_dow_rate > 0.15` -> `DROP` (`SUICIDE_DOW_EXPLOSION`), NEVER enqueued.
      - `ADVANCE` requires `prince_net_wins >= 0` (no Prince regression vs cached Arm D)
        in addition to positive overall net wins / strong King+Deity signal; otherwise `MORE_EVIDENCE`
        (`PRINCE_REGRESSION_GUARD`).
    """
    if failed > 0:
        return f"ERROR_CRASH({failed}/{n_maps})", "RUNTIME_FAILURE"
    if leaks > 0:
        return "DROP", "CP_LEAK"
    if (float(dow_rate) > DOW_RATE_KILL_THRESHOLD) or (float(prince_dow_rate) > PRINCE_DOW_RATE_KILL_THRESHOLD):
        return "DROP", "SUICIDE_DOW_EXPLOSION"
    passes_advance = (
        ((net_wins >= 2) and (peace_mean_dbkr <= 30.0) and (deity_mean_dsci >= 0.0))
        or ((net_wins >= 1) and (peace_mean_dbkr <= 10.0) and (deity_mean_dsci >= 30.0))
    )
    if passes_advance:
        if int(prince_net_wins) >= 0:
            return "ADVANCE", "PASSED_SCREEN_GATES"
        return "MORE_EVIDENCE", "PRINCE_REGRESSION_GUARD"
    if (
        (net_wins >= 2)
        or (net_wins >= 1 and deity_mean_dsci >= 25.0)
        or (deity_mean_dsci >= 50.0 and net_caps >= 4)
    ):
        # High-upside candidate (wins or strong Deity breakthrough) — never hard-DROP on noisy bkr alone; confirm on full 12-18 seeds!
        return "MORE_EVIDENCE", "HIGH_UPSIDE_CONFIRM"
    if net_wins < 0 or peace_mean_dbkr > 30.0 or deity_mean_dsci < -20.0:
        return "DROP", "NEGATIVE_SIGNAL"
    return "MORE_EVIDENCE", "INCONCLUSIVE"


def summarize_cached_screen_candidate(
    tag: str,
    sub: List[Dict[str, Any]],
    cached: Dict[Tuple[str, int], Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Aggregate per-game rows for one candidate against cached Arm D and assign screen verdict."""
    leaks = sum(max(0, int(r.get("leak", 0))) for r in sub)
    failed = sum(1 for r in sub if int(r.get("rc", 0)) != 0 or int(r.get("leak", -1)) < 0)
    bkr_imp = bkr_wors = cap_gained = cap_lost_new = win_gained = win_lost = nt_wins = apollo_done_n = 0
    seat_dows_total = dow_games = prince_dow_games = prince_n = prince_wins = base_prince_wins = 0
    prince_t100_vals: List[float] = []
    peace_dbkr: List[int] = []
    deity_sci_d: List[float] = []
    vts_deltas: List[float] = []

    for r in sub:
        ref = cached[(r["diff"], r["seed"])]
        db = int(r["bkr"]) - int(ref["bankrupt_turns"])
        # Apples-to-apples survival vs v22-cached baseline (v23 orig_cap=1 catches non-fatal cap losses v22 missed!)
        ref_dead = bool(ref["cap_lost"] or (not ref.get("snapshots", {}).get("terminal", {}).get("alive", True)))
        cand_dead = bool(r["cap_lost"] or (not r.get("alive", True)))
        if (not ref_dead) and (not cand_dead):
            if db < 0:
                bkr_imp += 1
            elif db > 0:
                bkr_wors += 1
            if r["diff"] in ("prince", "king"):
                peace_dbkr.append(db)
        if r["diff"] == "deity":
            deity_sci_d.append(float(r["t200_sci"]) - float(ref.get("t200_sci", 0.0)))
        if ref_dead and not cand_dead:
            cap_gained += 1
        elif (not ref_dead) and cand_dead:
            cap_lost_new += 1
        if (not ref["official_win"]) and r["won"]:
            win_gained += 1
        elif ref["official_win"] and (not r["won"]):
            win_lost += 1
        if r["nt"]:
            nt_wins += 1
        if r.get("apollo_done"):
            apollo_done_n += 1
        dows_i = max(0, int(r.get("seat_dows", 0) or 0))
        seat_dows_total += dows_i
        if dows_i > 0:
            dow_games += 1
        if r["diff"] == "prince":
            prince_n += 1
            if dows_i > 0:
                prince_dow_games += 1
            if r.get("t100_c") is not None:
                prince_t100_vals.append(float(r["t100_c"]))
            if r["won"]:
                prince_wins += 1
            if ref["official_win"]:
                base_prince_wins += 1
        ref_vts = ref.get("zero_wonder_vts", ref.get("vts_score"))
        if ref_vts is not None and r.get("vts_score") is not None:
            vts_deltas.append(float(r["vts_score"]) - float(ref_vts))

    net_wins = win_gained - win_lost
    net_caps = cap_gained - cap_lost_new
    peace_mean_dbkr = round(sum(peace_dbkr) / max(1, len(peace_dbkr)), 1)
    deity_mean_dsci = round(sum(deity_sci_d) / max(1, len(deity_sci_d)), 1)
    dow_rate = round(dow_games / float(len(sub)), 4) if sub else 0.0
    prince_dow_rate = round(prince_dow_games / float(prince_n), 4) if prince_n > 0 else 0.0
    prince_t100_c = round(sum(prince_t100_vals) / float(len(prince_t100_vals)), 2) if prince_t100_vals else None
    prince_net_wins = prince_wins - base_prince_wins

    verdict, verdict_reason = evaluate_cached_screen_verdict(
        n_maps=len(sub),
        failed=failed,
        leaks=leaks,
        net_wins=net_wins,
        net_caps=net_caps,
        peace_mean_dbkr=peace_mean_dbkr,
        deity_mean_dsci=deity_mean_dsci,
        dow_rate=dow_rate,
        prince_dow_rate=prince_dow_rate,
        prince_net_wins=prince_net_wins,
    )

    rec: Dict[str, Any] = {
        "candidate": tag,
        "n_maps": len(sub),
        "cp_leak": leaks,
        "bankruptcy_improved_vs_worsened": f"+{bkr_imp}/-{bkr_wors}",
        "peaceful_mean_delta_bkr": peace_mean_dbkr,
        "capitals_gained_vs_lost": f"+{cap_gained}/-{cap_lost_new}",
        "official_wins_gained_vs_lost": f"+{win_gained}/-{win_lost}",
        "non_time_wins": nt_wins,
        "apollo_done": apollo_done_n,
        "seat_dows_total": seat_dows_total,
        "dow_rate": dow_rate,
        "prince_dow_rate": prince_dow_rate,
        "prince_t100_c": prince_t100_c,
        "prince_wins": prince_wins,
        "base_prince_wins": base_prince_wins,
        "prince_net_wins": prince_net_wins,
        "mean_vts_score": round(sum(float(r.get("vts_score", 0.0) or 0.0) for r in sub) / max(1, len(sub)), 4),
        "mean_delta_vts": (round(sum(vts_deltas) / len(vts_deltas), 4) if vts_deltas else None),
        "deity_mean_delta_t200_sci": deity_mean_dsci,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
    }
    counts: Dict[str, int] = {
        "bankruptcy_improved": bkr_imp,
        "bankruptcy_worsened": bkr_wors,
        "capitals_gained": cap_gained,
        "capitals_lost": cap_lost_new,
        "official_wins_gained": win_gained,
        "official_wins_lost": win_lost,
        "non_time_wins": nt_wins,
        "seat_dows_total": seat_dows_total,
        "dow_games": dow_games,
        "prince_wins": prince_wins,
        "base_prince_wins": base_prince_wins,
        "prince_net_wins": prince_net_wins,
    }
    return rec, counts


def cmd_batch_train(args: argparse.Namespace) -> int:
    specs: List[Dict[str, Any]] = json.loads(Path(args.specs_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_fp = open("/tmp/civ5_gpu_a100.lock", "w")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        t0 = time.monotonic()
        vm, zone, ip, mtype = live.GPU_VM, live.GPU_ZONE, live.GPU_IP, ""
        try:
            for mt in ("a2-highgpu-1g", "a2-highgpu-2g", "a2-highgpu-4g"):
                subprocess.run(["gcloud", "compute", "instances", "set-machine-type", vm, f"--zone={zone}", f"--machine-type={mt}", f"--project={live.GCP_PROJECT}", "--quiet"], capture_output=True)
                if subprocess.run(["gcloud", "compute", "instances", "start", vm, f"--zone={zone}", f"--project={live.GCP_PROJECT}", "--quiet"], capture_output=True).returncode == 0:
                    mtype = mt
                    break
            if not mtype:
                raise RuntimeError("A100 stocked out")
            for _ in range(50):
                if _ssh(ip, "nvidia-smi -L >/dev/null", check=False).returncode == 0:
                    break
                time.sleep(3)
            rdir = f"/dev/shm/fast_{int(time.time())}"
            _ssh(ip, f"mkdir -p {rdir}")
            # Sync latest trainer + depth expander + 4-Brain Council RL/PLAN modules to GPU VM
            _scp_to(REPO_ROOT / "scripts/fc_real_bnw_rl.py", ip, "/home/guido/civ/scripts/fc_real_bnw_rl.py")
            _scp_to(REPO_ROOT / "scripts/fc_depth_expansion.py", ip, "/home/guido/civ/scripts/fc_depth_expansion.py")
            for _rel in (
                "src/civ_ai/civ5/training/rl_methodology_fixes.py",
                "src/civ_ai/civ5/models/recurrent_plan.py",
                "src/civ_ai/civ5/models/pure_civformer.py",
            ):
                _lp = REPO_ROOT / _rel
                if _lp.is_file():
                    _scp_to(_lp, ip, f"/home/guido/civ/{_rel}")
            uploaded: Dict[str, str] = {}

            def _up(local_p: str, tag: str) -> str:
                lp = str(Path(local_p).resolve())
                if lp not in uploaded:
                    rp = f"{rdir}/{tag}_{Path(lp).name}"
                    _scp_to(Path(lp), ip, rp)
                    uploaded[lp] = rp
                return uploaded[lp]

            results = []
            for idx, sp in enumerate(specs):
                name = sp["name"]
                local_cvfc = out_dir / f"{name}.cvfc"
                local_mj = out_dir / f"{name}_metrics.json"
                if local_cvfc.is_file() and local_mj.is_file():
                    print(f"[fast-train] ({idx+1}/{len(specs)}) {name} CACHED (skipping).", flush=True)
                    ts = time.monotonic()
                else:
                    r_init = _up(sp.get("init_cvfc", str(ARM_D)), "w")
                    r_ref = _up(sp.get("ref_cvfc", str(ARM_D)), "w")
                    r_batch = _up(sp["batch_npz"], f"b{idx}")
                    r_space_bank = (
                        _up(sp["space_bank"], "sb")
                        if sp.get("space_bank")
                        else "/home/guido/civ/data/space_closing_demos_v2/space_v2_train.npz"
                    )
                    r_preserve_bank = (
                        _up(sp["preserve_bank"], "pb")
                        if sp.get("preserve_bank")
                        else "/home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz"
                    )
                    extra = sp.get("extra_args", "")
                    expand_stack = sp.get("expand_stack", "")
                    if expand_stack:
                        r_exp = f"{rdir}/{name}_init_{expand_stack}.cvfc"
                        _ssh(
                            ip,
                            f"set -euo pipefail && cd /home/guido/civ && PYTHONPATH=src:scripts python3 scripts/fc_depth_expansion.py expand "
                            f"--base-cvfc {r_init} --out-cvfc {r_exp} --target-stack {expand_stack} --init-seed {sp.get('seed', 101 + idx)}",
                        )
                        r_init = r_exp
                        r_ref = r_exp
                    r_out = f"{rdir}/{name}.cvfc"
                    r_mj = f"{rdir}/{name}_metrics.json"
                    train_cmd = (
                        f"set -euo pipefail && cd /home/guido/civ && "
                        f"export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1 || true) && "
                        f"export PATH=\"$HOME/.local/bin:$CUDA_HOME/bin:$PATH\" && "
                        f"CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 -u scripts/fc_real_bnw_rl.py train "
                        f"--init-cvfc {r_init} --ref-cvfc {r_ref} --rl-batch {r_batch} "
                        f"--preserve-bank {r_preserve_bank} "
                        f"--space-bank {r_space_bank} "
                        f"--seed {sp.get('seed', 101 + idx)} --run-id {name} "
                        f"--out-cvfc {r_out} --metrics-json {r_mj} {extra}"
                    )
                    ts = time.monotonic()
                    print(f"[fast-train] ({idx+1}/{len(specs)}) {name}...", flush=True)
                    _ssh(ip, train_cmd)
                    _scp_from(ip, r_out, local_cvfc)
                    _scp_from(ip, r_mj, local_mj)
                m = json.loads(local_mj.read_text(encoding="utf-8"))
                le = m.get("last_epoch", m)
                ov = m.get("offline_val") or {}
                vdr = ov.get("val_policy_drift_by_subsystem") or le.get("policy_drift_by_subsystem") or {}
                results.append({
                    "name": name,
                    "cvfc": str(out_dir / f"{name}.cvfc"),
                    "sec": round(time.monotonic() - ts, 1),
                    "approx_kl": le.get("approx_kl"),
                    "ev": le.get("explained_variance"),
                    "cap_auroc": ov.get("val_cap_risk_20t_auroc") or le.get("cap_risk_20t_auroc"),
                    "cf_loss": ov.get("val_cf_rank_loss") or le.get("cf_rank_loss"),
                    "space_ce": ov.get("val_space_ce") or le.get("space_ce"),
                    "max_sub_kl": ov.get("val_max_sub_kl"),
                    "sub_kl_12": extract_sub_kl_12(m),
                    "sub_kl_1_8_5_14": {k: vdr.get(str(k), vdr.get(k)) for k in (1, 8, 5, 14)},
                })
            usd = round(((time.monotonic() - t0) / 3600.0) * live.SPOT_GPU_USD_PER_HR.get(mtype, 1.35), 4)
            summary = {"wall_s": round(time.monotonic() - t0, 1), "gpu_usd": usd, "models": results}
            (out_dir / "batch_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(summary, indent=2), flush=True)
        finally:
            subprocess.run(["gcloud", "compute", "instances", "stop", vm, f"--zone={zone}", f"--project={live.GCP_PROJECT}", "--quiet"], capture_output=True)
            print(f"[fast-train] {vm} STOPPED ($0.00/hr).", flush=True)
    finally:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        lock_fp.close()
    return 0


def _select_cached_armd_path(
    v23_interface: bool = False,
    use_v24: bool = False,
    use_v25: bool = False,
    use_v25_2: bool = False,
    use_v25_3: bool = False,
    balanced36: bool = False,
    cache_override: str = "",
) -> Path:
    if cache_override:
        return Path(cache_override).expanduser().resolve()
    if balanced36 or use_v25_2 or use_v25_3:
        return CACHED_ARMD_V25_BALANCED36_JSONL
    if use_v25:
        return CACHED_ARMD_V25_NAVAL_ECON_JSONL
    if use_v24:
        return CACHED_ARMD_V24_EMA15_RIVALOBS_JSONL
    if v23_interface:
        return CACHED_ARMD_V23IFACE1_JSONL
    return CACHED_ARMD_JSONL


def _load_cached_armd(
    seed_start: int,
    n_seeds: int,
    diffs: List[str],
    v23_interface: bool = False,
    use_v24: bool = False,
    use_v25: bool = False,
    use_v25_2: bool = False,
    use_v25_3: bool = False,
    balanced36: bool = False,
    cache_override: str = "",
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    end = seed_start + n_seeds - 1
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    cache_path = _select_cached_armd_path(
        v23_interface=v23_interface,
        use_v24=use_v24,
        use_v25=use_v25,
        use_v25_2=use_v25_2,
        use_v25_3=use_v25_3,
        balanced36=balanced36,
        cache_override=cache_override,
    )
    with open(cache_path, "r", encoding="utf-8") as fp:
        for line in fp:
            r = json.loads(line)
            if r.get("arm") == "champion" and r.get("difficulty") in diffs and seed_start <= int(r.get("seed", 0)) <= end:
                out[(r["difficulty"], int(r["seed"]))] = r
    return out


def _append_screen_ledger(entry: Dict[str, Any]) -> None:
    LEDGER_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER_JSONL, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(entry) + "\n")


def _compute_velocity_rates() -> Dict[str, Any]:
    if not LEDGER_JSONL.is_file():
        return {"completed_screens": 0, "screens_per_hr": 0.0, "completed_virgin_evals": 0, "virgin_evals_per_hr": 0.0}
    rows = [json.loads(l) for l in LEDGER_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    screens = [r for r in rows if r.get("record_type") == "fast_screen"]
    virgins = [r for r in rows if r.get("record_type") != "fast_screen" and r.get("panel_id", "").startswith("virgin_")]
    # Honest wall-clock rate over the last 2 hours (never self-flattering active-only division)
    now_ts = time.time()
    recent_screens = []
    for r in screens:
        ts_s = r.get("timestamp_utc", "")
        try:
            dt = datetime.fromisoformat(ts_s.replace("Z", "+00:00")).timestamp()
            if now_ts - dt <= 7200.0:
                recent_screens.append(dt)
        except Exception:
            pass
    if len(recent_screens) >= 2:
        span_hr = max((now_ts - min(recent_screens)) / 3600.0, 1.0 / 6.0)
        s_rate = round(len(recent_screens) / span_hr, 2)
    elif len(recent_screens) == 1:
        s_rate = round(1.0 / max((now_ts - recent_screens[0]) / 3600.0, 1.0 / 6.0), 2)
    else:
        s_rate = 0.0
    v_min = sum(float(r.get("wall_minutes", 0.0) or 0.0) for r in virgins)
    return {
        "completed_screens": len(screens),
        "screens_last_2h": len(recent_screens),
        "screens_per_hr": s_rate,
        "completed_virgin_evals": len(virgins),
        "virgin_evals_per_hr": round(len(virgins) / max(v_min / 60.0, 1e-6), 2) if virgins else 0.0,
    }


def cmd_cached_screen(args: argparse.Namespace) -> int:
    """Fast 18-game held-out screen against 100% CACHED Arm D (zero Arm D re-runs!)."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = [Path(p).resolve() for p in args.candidates]
    diffs = [d.strip() for d in args.difficulties.split(",") if d.strip()]
    use_v25_2 = bool(getattr(args, "v25_2", False))
    use_v25_3 = bool(getattr(args, "v25_3", False))
    balanced36 = bool(getattr(args, "balanced36", False))
    binary_override = str(getattr(args, "binary", "") or "").strip()
    cache_override = str(getattr(args, "cache", "") or "").strip()
    v25_naval_econ = bool(getattr(args, "v25_naval_econ", False)) or use_v25_2 or use_v25_3
    v24_ema = float(getattr(args, "v24_ema", 0.0) or 0.0)
    if v25_naval_econ and v24_ema <= 0.0:
        v24_ema = 0.15
    v24_rival_obs = bool(getattr(args, "v24_rival_obs", False)) or v25_naval_econ
    use_v24 = (v24_ema > 0.0) or v24_rival_obs or v25_naval_econ
    eff_seed_start = int(args.seed_start)
    eff_n_seeds = int(args.n_seeds)
    if (balanced36 or use_v25_2 or use_v25_3) and not cache_override and eff_seed_start == 899401 and eff_n_seeds == 18:
        eff_seed_start = 930101
        eff_n_seeds = 36
    cached = _load_cached_armd(
        eff_seed_start,
        eff_n_seeds,
        diffs,
        v23_interface=bool(args.v23_interface) or use_v24,
        use_v24=use_v24,
        use_v25=v25_naval_econ,
        use_v25_2=use_v25_2,
        use_v25_3=use_v25_3,
        balanced36=balanced36,
        cache_override=cache_override,
    )
    if not cached:
        cache_p = _select_cached_armd_path(
            v23_interface=bool(args.v23_interface) or use_v24,
            use_v24=use_v24,
            use_v25=v25_naval_econ,
            use_v25_2=use_v25_2,
            use_v25_3=use_v25_3,
            balanced36=balanced36,
            cache_override=cache_override,
        )
        raise RuntimeError(f"No cached Arm D rows found in {cache_p} for {eff_seed_start}..{eff_seed_start + eff_n_seeds - 1}")
    vm_names = [v.strip() for v in args.vms.split(",") if v.strip()]
    target_vms = [(n, VM_ZONES[n]) for n in vm_names]
    run_id = f"cscr_{int(time.time())}"
    started: List[Tuple[str, str]] = []
    ready: List[Dict[str, Any]] = []
    t0 = time.monotonic()
    try:
        started.extend(target_vms)
        def _try_ready(nz: Tuple[str, str]) -> Any:
            try:
                return _ensure_vm_ready(
                    nz[0],
                    nz[1],
                    run_id,
                    use_v24=use_v24,
                    use_v25=v25_naval_econ,
                    use_v25_2=use_v25_2,
                    use_v25_3=use_v25_3,
                    binary_override=binary_override,
                )
            except Exception as exc:
                print(f"[cached-screen] WARN: VM {nz[0]} ({nz[1]}) unavailable: {exc}", flush=True)
                return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_vms)) as ex:
            ready = [vm for vm in ex.map(_try_ready, target_vms) if vm is not None]
        if not ready:
            raise RuntimeError(f"All requested VMs failed to boot: {vm_names}")
        print(f"[cached-screen] Ready VMs ({len(ready)}/{len(target_vms)}): {[v['name'] for v in ready]}", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ready)) as ex:
            list(ex.map(lambda vm: fleet._scp_to(cands, vm["ip"], f"{vm['remote_root']}/weights/"), ready))

        hmap = {"prince": "HANDICAP_PRINCE", "king": "HANDICAP_KING", "emperor": "HANDICAP_EMPEROR", "deity": "HANDICAP_DEITY"}
        jobs = []
        for c in cands:
            for (d, sd), ref in sorted(cached.items()):
                jobs.append({"tag": c.stem, "w": c.name, "diff": d, "handicap": hmap[d], "seed": sd, "map": ref["map"]})

        def _run_shard_on_vm(vm: Dict[str, Any], shard_jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            ip, rr, vm_bin = vm["ip"], vm["remote_root"], vm.get("binary", BINARY)
            py = f"""
import concurrent.futures, json, os, shutil, subprocess, sys
from pathlib import Path
RR = Path({rr!r}); sys.path.insert(0, str(RR/"scripts"))
import fc_eval
BIN = {vm_bin!r}; DB = "/home/guido/civ5-work/data/equal.db"; LUA = Path("/home/guido/civ5-work/data/lua")
lf = []
for s in ("1-base","2-expansion1","3-expansion2","4-maps","5-community-patch"):
    if (LUA/s).is_dir(): lf += ["--scripts", str(LUA/s)]
JOBS = {shard_jobs!r}; TURNS = {int(args.turns)}
_LPT = {{"deity": 0, "immortal": 1, "emperor": 2, "king": 3, "prince": 4}}
JOBS.sort(key=lambda _j: (_LPT.get(_j["diff"], 5), _j["seed"]))

def one(idx):
    j = JOBS[idx]
    d = Path(f"/dev/shm/cscr_{{idx}}_{{j['seed']}}")
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    shutil.copyfile(DB, d/"equal.db")
    sc, ev, aud, fct1 = d/"s.csv", d/"e.csv", d/"a.json", d/"g.fct1"
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"; env["MIMALLOC_PURGE_DELAY"] = "-1"
    env.update({{
        "CIV5_FULL_CONTROL_MASK":"1","CIV5_FC_WEIGHTS":str(RR/"weights"/j["w"]),
        "CIV5_FC_FEAT_SCHEMA":"2","CIV5_FC_TEMP":"0.0","CIV5_FC_STRICT_AUDIT":"1",
        "CIV5_STOP_ON_SEAT0_DEAD":"1",
        "CIV5_FC_AUDIT_PATH":str(aud),"CIV5_FC_SEED":str(j["seed"]),
        "CIV5_FC_FCT1_PATH":str(fct1),"CIV5_FC_RECORD_SEAT0_ONLY":"1",
    }})
    if {bool(args.v23_interface) or use_v24!r}:
        env["CIV5_FC_V23_INTERFACE"] = "1"
    if {v24_ema > 0.0!r}:
        env["CIV5_FC_V24_PLAN_PERSIST"] = "1"
        env["CIV5_FC_V24_PLAN_EMA"] = {f"{v24_ema:g}"!r}
    if {v24_rival_obs!r}:
        env["CIV5_FC_V24_RIVAL_OBS"] = "1"
    if {v25_naval_econ!r}:
        env["CIV5_FC_V25_NAVAL_ECON"] = "1"
    if {use_v25_2 or use_v25_3!r}:
        env["CIV5_FC_V25_SAFE_EMERG_SS"] = "0"
    if j["handicap"] != "HANDICAP_PRINCE":
        env.update({{"CIV5_VARIANT_MASK":"1","CIV5_NN_OPPONENT_HANDICAP":j["handicap"],"CIV5_NN_OPPONENT_HANDICAP_PCT":"100"}})
    else:
        env["CIV5_NN_MASK"] = "0"
    cmd = [BIN,"--db",str(d/"equal.db"),"--text-db","","--logs","",*lf,"--map",j["map"],"--size","WORLDSIZE_SMALL","--speed","GAMESPEED_QUICK","--handicap","HANDICAP_PRINCE","--players","6","--turns",str(TURNS),"--seed",str(j["seed"]),"--summary",str(sc),"--events",str(ev)]
    out_txt = ""
    try:
        pr = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=660)
        rc = pr.returncode; out_txt = (pr.stdout or "") + "\\n" + (pr.stderr or "")
    except subprocess.TimeoutExpired: rc = 124
    e = fc_eval.parse_events_csv(ev, seat=0) if ev.is_file() else {{}}
    s0 = fc_eval.parse_summary_csv(sc, seat=0) if sc.is_file() else {{}}
    a0 = fc_eval.parse_audit_json(aud, stdout_text=out_txt, seat=0)
    f0 = fc_eval.parse_fct1_space_funnel(fct1, seat=0) if fct1.is_file() else {{}}
    leak = int(a0.get("cp_leak", -1))
    off = bool(e.get("official_ended", False)); winner = int(e.get("winner", -1)); vtype = str(e.get("victory_type", "CUTOFF"))
    m_go = fc_eval._GAME_OVER_RE.search(out_txt)
    if m_go:
        off = True; winner = int(m_go.group(2)); vtype = fc_eval.VICTORY_ID_TO_NAME.get(int(m_go.group(3)), f"VT_{{m_go.group(3)}}")
    elif (not off) and int(s0.get("summary_winner", -1)) >= 0:
        off = True; winner = int(s0["summary_winner"]); vtype = "TIME" if int(s0.get("end_turn", 0)) >= 330 else "OFFICIAL"
    won = bool(off and winner == 0); nt = bool(won and ("TIME" not in vtype.upper()))
    snaps = s0.get("snapshots", {{}})
    term_alive = bool(snaps.get("terminal", {{}}).get("alive", False))
    cap_lost = bool(e.get("cap_lost", False) or (not term_alive))
    t200_sci = float(snaps.get("t200", {{}}).get("sci", 0) or 0)
    t100_c = int(snaps.get("t100", {{}}).get("cities", 0) or 0)
    seat_dows = int(e.get("seat_dows", 0) or 0)
    vts_score = round(float(s0.get("zero_wonder_vts", 0.0) or 0.0), 4)
    apollo_done = bool((f0.get("apollo_done_turn") is not None) or (won and vtype.upper() == "SPACE"))
    shutil.rmtree(d, ignore_errors=True)
    return {{"tag":j["tag"],"diff":j["diff"],"seed":j["seed"],"rc":rc,"leak":leak,"won":won,"nt":nt,"vtype":vtype,"alive":term_alive,"cap_lost":cap_lost,"bkr":int(s0.get("bankrupt_turns",0)),"t200_sci":t200_sci,"t100_c":t100_c,"seat_dows":seat_dows,"vts_score":vts_score,"apollo_done":apollo_done}}

_mw = max(96, min(116, os.cpu_count() or 96))
with concurrent.futures.ThreadPoolExecutor(max_workers=_mw) as ex:
    rows = list(ex.map(one, range(len(JOBS))))
print(json.dumps(rows))
"""
            txt = live._run_ssh_python(ip, py)
            return json.loads(txt.strip().splitlines()[-1])

        all_rows: List[Dict[str, Any]] = []
        pending_jobs: List[Dict[str, Any]] = list(jobs)
        live_vms: List[Dict[str, Any]] = list(ready)
        for attempt in range(2):
            if not pending_jobs or not live_vms:
                break
            shards = [pending_jobs[i::len(live_vms)] for i in range(len(live_vms))]
            next_live: List[Dict[str, Any]] = []
            next_pending: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(live_vms)) as ex:
                fut_map = {
                    ex.submit(_run_shard_on_vm, live_vms[vi], shards[vi]): (live_vms[vi], shards[vi])
                    for vi in range(len(live_vms))
                    if shards[vi]
                }
                for fut, (vm, sjobs) in fut_map.items():
                    try:
                        srows = fut.result()
                        all_rows.extend(srows)
                        next_live.append(vm)
                        print(f"[cached-screen] {vm['name']} completed {len(srows)} games (attempt {attempt + 1}).", flush=True)
                    except Exception as exc:
                        print(f"[cached-screen] WARN: {vm['name']} failed ({len(sjobs)} games, attempt {attempt + 1}): {exc}", flush=True)
                        next_pending.extend(sjobs)
            pending_jobs = next_pending
            live_vms = next_live
            if pending_jobs and live_vms:
                print(f"[cached-screen] Redistributing {len(pending_jobs)} missing games across {len(live_vms)} surviving warm VMs...", flush=True)
        if pending_jobs:
            raise RuntimeError(f"{len(pending_jobs)} screen games remained incomplete after retry across surviving VMs")
    finally:
        if started and not args.keep_warm:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(started)) as ex:
                list(ex.map(lambda nz: fleet._stop_vm(nz[0], nz[1]), started))
            print(f"[cached-screen] Stopped {len(started)} VMs ($0.00/hr).", flush=True)

    active_local_bin = (
        Path(binary_override).expanduser().resolve()
        if binary_override
        else (LOCAL_BINARY_V25_3 if use_v25_3 else (LOCAL_BINARY_V25_2 if use_v25_2 else (LOCAL_BINARY_V25 if v25_naval_econ else (LOCAL_BINARY_V24 if use_v24 else LOCAL_BINARY))))
    )
    bin_sha = hashlib.sha256(active_local_bin.read_bytes()).hexdigest() if active_local_bin.is_file() else "unknown"
    wall_s = round(time.monotonic() - t0, 1)
    cpu_usd = round((wall_s * len(started) / 3600.0) * live.SPOT_CPU_128_USD_PER_HR, 4)
    results = []
    for c in cands:
        tag = c.stem
        sub = [r for r in all_rows if r["tag"] == tag]
        rec, counts = summarize_cached_screen_candidate(tag, sub, cached)
        verdict = rec["verdict"]
        verdict_reason = rec["verdict_reason"]
        leaks = int(rec["cp_leak"])
        peace_mean_dbkr = float(rec["peaceful_mean_delta_bkr"])
        deity_mean_dsci = float(rec["deity_mean_delta_t200_sci"])
        nt_wins = int(rec["non_time_wins"])
        dow_pct = round(100.0 * float(rec["dow_rate"]), 1)
        p_dow_pct = round(100.0 * float(rec["prince_dow_rate"]), 1)
        p_t100_str = f"{rec['prince_t100_c']:.2f}" if rec.get("prince_t100_c") is not None else "n/a"
        results.append(rec)
        u_wins = {}
        for d_key, d_name in (("prince", "Prince"), ("king", "King"), ("emperor", "Emperor"), ("immortal", "Immortal"), ("deity", "Deity")):
            ds = [r for r in sub if r["diff"] == d_key]
            u_wins[d_name] = {
                "n_games": len(ds),
                "official_non_time_wins": sum(1 for r in ds if r["nt"]),
                "official_time_wins": sum(1 for r in ds if r["won"] and not r["nt"]),
                "unfinished_t360": 0,
                "cp_leak": sum(max(0, r["leak"]) for r in ds),
            }
        if verdict == "ADVANCE":
            enq_res = subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/fc_lab_coord.py"), "enqueue",
                    "--id", f"{args.screen_prefix}_{tag}",
                    "--checkpoint", str(c),
                    "--engine-sha", bin_sha,
                    "--panel", f"fast_screen_{eff_seed_start}_{eff_seed_start + eff_n_seeds - 1}",
                    "--state", "queued_virgin",
                    "--owner", "track1",
                    "--metrics-json", json.dumps(rec),
                    "--note", (
                        f"ADVANCE bkr={rec['bankruptcy_improved_vs_worsened']} (peace={peace_mean_dbkr:+.1f}T) "
                        f"caps={rec['capitals_gained_vs_lost']} wins={rec['official_wins_gained_vs_lost']} "
                        f"P_wins={rec['prince_wins']}/{rec['base_prince_wins']} ({rec['prince_net_wins']:+d}) "
                        f"P_T100C={p_t100_str} dow={dow_pct:.1f}% (P={p_dow_pct:.1f}%) deity_dSci={deity_mean_dsci:+.1f}"
                    ),
                ],
                capture_output=True,
                text=True,
            )
            rec["enqueue_rc"] = int(enq_res.returncode)
            if enq_res.returncode != 0:
                err_txt = (enq_res.stderr or enq_res.stdout or "").strip()[:300]
                rec["enqueue_error"] = err_txt
                print(
                    f"[cached-screen] WARN: fc_lab_coord.py enqueue failed for {tag} (rc={enq_res.returncode}): {err_txt}",
                    file=sys.stderr,
                    flush=True,
                )
        _append_screen_ledger({
            "record_type": "fast_screen",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "wave_id": f"{args.screen_prefix}_{tag}",
            "candidate": tag,
            "parent_champion": "cf_trade_plus_sci_safe_c6",
            "wall_minutes": round((wall_s + float(args.train_wall_s)) / 60.0 / max(1, len(cands)), 2),
            "compute_usd": round((cpu_usd + float(args.train_usd)) / max(1, len(cands)), 4),
            "confirmed_improvement": False,
            "replicated": False,
            "replication_seed": None,
            "paired_virgin_gate_passed": False,
            "holm_bonferroni_passed": False,
            "raw_p_value": None,
            "adjusted_p_value": None,
            "alpha": 0.05,
            "control_runs_reused": len(sub),
            "false_negative_audits": 0,
            "total_cp_leak": leaks,
            "panel_id": f"fast_screen_cached_armD_{eff_seed_start}_{eff_seed_start + eff_n_seeds - 1}",
            "binary_sha256": bin_sha,
            "notes": (
                f"FAST_SCREEN [{verdict}:{verdict_reason}] bkr={rec['bankruptcy_improved_vs_worsened']} "
                f"(peace_dBkr={rec['peaceful_mean_delta_bkr']:+.1f}T), caps={rec['capitals_gained_vs_lost']}, "
                f"wins={rec['official_wins_gained_vs_lost']} (NT={nt_wins}), "
                f"P_wins={rec['prince_wins']}/{rec['base_prince_wins']} ({rec['prince_net_wins']:+d}, T100C={p_t100_str}), "
                f"dow={dow_pct:.1f}% (P={p_dow_pct:.1f}%), deity_dSci={rec['deity_mean_delta_t200_sci']:+.1f}"
            ),
            "unassisted_official_wins": u_wins,
            "counts": counts,
            "verdict": verdict,
            "verdict_reason": verdict_reason,
        })

    rates = _compute_velocity_rates()
    rep = {"wall_s": wall_s, "cpu_usd": cpu_usd, "control_runs_reused": len(all_rows), "results": results, "velocity": rates}
    (out_dir / "all_rows.jsonl").write_text("\n".join(json.dumps(r) for r in all_rows) + "\n", encoding="utf-8")
    (out_dir / "cached_screen_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    bt = sub.add_parser("batch-train")
    bt.add_argument("--specs-json", required=True)
    bt.add_argument("--out-dir", required=True)
    cs = sub.add_parser("cached-screen")
    cs.add_argument("--candidates", nargs="+", required=True)
    cs.add_argument("--difficulties", default="prince,king,deity")
    cs.add_argument("--seed-start", type=int, default=899401)
    cs.add_argument("--n-seeds", type=int, default=18)
    cs.add_argument("--turns", type=int, default=360)
    cs.add_argument("--v23-interface", action="store_true", help="Enable CIV5_FC_V23_INTERFACE=1 (Scientist/Tenet/GS fixes)")
    cs.add_argument("--v24-ema", type=float, default=0.0, help="Enable v24 binary + CIV5_FC_V24_PLAN_PERSIST=1 & CIV5_FC_V24_PLAN_EMA=<val>")
    cs.add_argument("--v24-rival-obs", action="store_true", help="Enable v24 binary + CIV5_FC_V24_RIVAL_OBS=1")
    cs.add_argument("--v25-naval-econ", action="store_true", help="Enable v25 binary + CIV5_FC_V25_NAVAL_ECON=1 (alongside V23_INTERFACE=1, V24_PLAN_PERSIST=1, V24_PLAN_EMA=0.15, V24_RIVAL_OBS=1) + v25 exact Arm D cache")
    cs.add_argument("--v25-2", dest="v25_2", action="store_true", help="Enable v25_2 binary + v25 env flags + default balanced36 cache (v25_armD_balanced36_cache.jsonl)")
    cs.add_argument("--v25-3", dest="v25_3", action="store_true", help="Enable v25_3 X-Ray binary + v25_2 env flags (SAFE_EMERG_SS=0) + default balanced36 cache")
    cs.add_argument("--balanced36", action="store_true", help="Default to v25_armD_balanced36_cache.jsonl (seeds 930101..930136)")
    cs.add_argument("--binary", default="", help="Optional explicit local engine binary path to stage and verify via SHA256")
    cs.add_argument("--cache", default="", help="Optional explicit cached Arm D JSONL path")
    cs.add_argument("--vms", default="civ5-rl-exp2")
    cs.add_argument("--keep-warm", action="store_true")
    cs.add_argument("--screen-prefix", default="fs")
    cs.add_argument("--train-wall-s", type=float, default=0.0)
    cs.add_argument("--train-usd", type=float, default=0.0)
    cs.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    return cmd_batch_train(args) if args.cmd == "batch-train" else cmd_cached_screen(args)


if __name__ == "__main__":
    raise SystemExit(main())
