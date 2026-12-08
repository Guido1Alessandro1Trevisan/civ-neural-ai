#!/usr/bin/env python3
"""Parallel Multi-VM Real-BNW Fleet Evaluator (`scripts/fc_eval_fleet.py`).

Shards any `scripts/fc_eval.py` evaluation (`fishtest`, `sealed`, `gpu_transfer`)
across our multi-region `n2d-highcpu-128` Spot CPU fleet (`384-768+ vCPUs`) so a
full 108-216 game 360-turn unmodified C++ BNW evaluation finishes in ~2 minutes
for the exact same ~$0.05-$0.08 compute cost, with unconditional auto-stop on
every started VM.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_lab_coord  # noqa: E402

# All 14 provisioned Spot CPU VMs (~1,568 vCPUs total: 7x 128-vCPU + 7x 96-vCPU)
DEFAULT_FLEET: Tuple[Tuple[str, str], ...] = (
    ("civ5-rl-train-1", "us-central1-a"),
    ("civ5-rl-exp2", "us-east1-b"),
    ("civ5-rl-exp4", "us-east4-a"),
    ("civ5-rl-big-w2", "us-west2-a"),
    ("civ5-rl-big-w4", "us-west4-a"),
    ("civ5-rl-big-e5", "us-east5-a"),
    ("civ5-rl-big-s1", "us-south1-a"),
    ("civ5-rl-exp3", "us-central1-b"),
    ("civ5-rl-big-c1", "us-central1-c"),
    ("civ5-rl-big-e1", "us-east1-c"),
    ("civ5-rl-big-e4", "us-east4-b"),
    ("civ5-rl-big-w4n", "us-west4-b"),
    ("civ5-rl-big-e5n", "us-east5-b"),
    ("civ5-rl-big-s1n", "us-south1-b"),
)

GCP_ACCOUNT = os.environ.get("CIV5_GCP_ACCOUNT", "")
GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
DEFAULT_BIN = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2"
DEFAULT_DB = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = "/home/guido/civ5-work/data/lua"
DEFAULT_CLAIMS_DIR = REPO_ROOT / "runs" / "claims"

GCLOUD_START_TIMEOUT_SEC: float = 180.0
GCLOUD_DESCRIBE_TIMEOUT_SEC: float = 60.0
GCLOUD_STOP_TIMEOUT_SEC: float = 180.0
SSH_PREP_TIMEOUT_SEC: float = 120.0
SCP_TIMEOUT_SEC: float = 120.0
SHARD_EVAL_TIMEOUT_SEC: float = 1800.0


@contextlib.contextmanager
def _termination_signal_guard(label: str = "fleet") -> Iterator[None]:
    """Install SIGTERM + SIGHUP handlers that raise SystemExit so `finally:` VM teardown always runs.

    Restores previous handlers cleanly on exit. Safe to call from non-main threads (no-op).
    Ignores duplicate termination signals once teardown has already been triggered.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    sigs = [s for s in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)) if s is not None]
    prev_handlers: Dict[int, Any] = {}
    triggered = {"done": False}

    def _handle_signal(signum: int, _frame: Any) -> None:
        try:
            sig_name = signal.Signals(signum).name
        except Exception:
            sig_name = str(signum)
        if triggered["done"]:
            print(f"[{label}] Ignoring duplicate {sig_name} while VM teardown is in progress.", flush=True)
            return
        triggered["done"] = True
        print(f"[{label}] Caught {sig_name} (signum={signum}); raising SystemExit for clean VM teardown.", flush=True)
        raise SystemExit(128 + int(signum))

    for sig in sigs:
        prev_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _handle_signal)
    try:
        yield
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:
                pass


def _gcloud_auth_args() -> List[str]:
    args = [f"--project={GCP_PROJECT}"]
    if GCP_ACCOUNT:
        args.append(f"--account={GCP_ACCOUNT}")
    return args


def _ssh_base(ip: str) -> List[str]:
    return [
        "ssh",
        "-n",
        "-i",
        SSH_KEY,
        "-o",
        "BatchMode=yes",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        f"guido@{ip}",
    ]


def _scp_to(
    local_paths: Sequence[Path],
    ip: str,
    remote_dir: str,
    *,
    timeout: float = SCP_TIMEOUT_SEC,
) -> None:
    cmd = [
        "scp",
        "-q",
        "-i",
        SSH_KEY,
        "-o",
        "BatchMode=yes",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        *[str(p) for p in local_paths],
        f"guido@{ip}:{remote_dir}",
    ]
    subprocess.run(cmd, check=True, timeout=timeout)


def _scp_from(
    ip: str,
    remote_path: str,
    local_path: Path,
    *,
    timeout: float = SCP_TIMEOUT_SEC,
) -> None:
    cmd = [
        "scp",
        "-q",
        "-i",
        SSH_KEY,
        "-o",
        "BatchMode=yes",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        f"guido@{ip}:{remote_path}",
        str(local_path),
    ]
    subprocess.run(cmd, check=True, timeout=timeout)


def _start_and_prepare_vm(
    name: str,
    zone: str,
    *,
    binary: str,
    checkpoint: Path,
    champion: Optional[Path],
    run_id: str,
) -> Optional[Dict[str, Any]]:
    t0 = time.monotonic()
    acct_args = _gcloud_auth_args()
    try:
        r = subprocess.run(
            ["gcloud", "compute", "instances", "start", name, f"--zone={zone}", *acct_args, "--quiet"],
            capture_output=True,
            text=True,
            timeout=GCLOUD_START_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        print(
            f"[fleet] {name} ({zone}) timed out starting after {GCLOUD_START_TIMEOUT_SEC:.0f}s.",
            flush=True,
        )
        return None
    if r.returncode != 0:
        print(f"[fleet] {name} ({zone}) failed to start (Spot stockout?): {r.stderr.strip()[:160]}", flush=True)
        return None

    ip = ""
    for _ in range(35):
        try:
            d = subprocess.run(
                [
                    "gcloud",
                    "compute",
                    "instances",
                    "describe",
                    name,
                    f"--zone={zone}",
                    *acct_args,
                    "--format=value(networkInterfaces[0].accessConfigs[0].natIP)",
                ],
                capture_output=True,
                text=True,
                timeout=GCLOUD_DESCRIBE_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired:
            time.sleep(3)
            continue
        ip = d.stdout.strip()
        if ip:
            local_bin = REPO_ROOT / "runs" / "bin" / Path(binary).name
            expected_sha = ""
            if local_bin.is_file():
                import hashlib
                expected_sha = hashlib.sha256(local_bin.read_bytes()).hexdigest()
            chk_cmd = (
                f"if [ -x {binary} ]; then sha256sum {binary} | awk '{{print $1}}'; else echo NEED_BIN; fi"
            )
            try:
                chk = subprocess.run(
                    [*_ssh_base(ip), chk_cmd],
                    capture_output=True,
                    text=True,
                    timeout=SSH_PREP_TIMEOUT_SEC,
                )
            except subprocess.TimeoutExpired:
                time.sleep(3)
                continue
            rem_out = chk.stdout.strip()
            if chk.returncode == 0 and rem_out != "NEED_BIN" and (not expected_sha or rem_out == expected_sha):
                break
            elif chk.returncode == 0 and local_bin.is_file():
                reason = "missing" if rem_out == "NEED_BIN" else f"stale sha ({rem_out[:12]} != {expected_sha[:12]})"
                print(f"[fleet] {name} uploading verified binary {local_bin.name} ({reason})...", flush=True)
                subprocess.run(
                    [*_ssh_base(ip), f"mkdir -p {Path(binary).parent}"],
                    check=True,
                    timeout=SSH_PREP_TIMEOUT_SEC,
                )
                _scp_to([local_bin], ip, binary, timeout=SCP_TIMEOUT_SEC)
                subprocess.run(
                    [*_ssh_base(ip), f"chmod +x {binary}"],
                    check=True,
                    timeout=SSH_PREP_TIMEOUT_SEC,
                )
                break
            elif chk.returncode == 0:
                print(f"[fleet] {name} missing binary {binary}; skipping.", flush=True)
                return {"name": name, "zone": zone, "ip": ip, "usable": False}
        time.sleep(3)
    else:
        print(f"[fleet] {name} SSH timeout after boot.", flush=True)
        return {"name": name, "zone": zone, "ip": ip, "usable": False}

    remote_root = f"/tmp/fc_fleet_{run_id}"
    subprocess.run(
        [
            *_ssh_base(ip),
            f"mkdir -p {remote_root}/scripts {remote_root}/src/civ_ai/civ5/eval {remote_root}/weights {remote_root}/out && "
            f"touch {remote_root}/src/civ_ai/__init__.py {remote_root}/src/civ_ai/civ5/__init__.py {remote_root}/src/civ_ai/civ5/eval/__init__.py",
        ],
        check=True,
        timeout=SSH_PREP_TIMEOUT_SEC,
    )
    _scp_to([REPO_ROOT / "scripts" / "fc_eval.py"], ip, f"{remote_root}/scripts/fc_eval.py", timeout=SCP_TIMEOUT_SEC)
    _scp_to(
        [REPO_ROOT / "src" / "civ_ai" / "civ5" / "eval" / "stats_ci.py"],
        ip,
        f"{remote_root}/src/civ_ai/civ5/eval/stats_ci.py",
        timeout=SCP_TIMEOUT_SEC,
    )

    weights = [checkpoint]
    if champion is not None:
        weights.append(champion)
    _scp_to(weights, ip, f"{remote_root}/weights/", timeout=SCP_TIMEOUT_SEC)
    print(f"[fleet] {name} ({zone}, {ip}) ready in {time.monotonic() - t0:.1f}s", flush=True)
    return {"name": name, "zone": zone, "ip": ip, "remote_root": remote_root, "usable": True}


def _stop_vm(
    name: str,
    zone: str,
    *,
    timeout: float = GCLOUD_STOP_TIMEOUT_SEC,
    retries: int = 1,
    retry_delay_sec: float = 2.0,
) -> bool:
    """Stop a Spot VM with explicit timeout and one retry on transient failure.

    Returns True ONLY if `gcloud compute instances stop` exited with returncode 0.
    """
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "stop",
        name,
        f"--zone={zone}",
        *_gcloud_auth_args(),
        "--quiet",
    ]
    attempts = max(1, int(retries) + 1)
    last_err = ""
    for attempt in range(1, attempts + 1):
        try:
            r = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if r.returncode == 0:
                return True
            last_err = f"rc={r.returncode}: {(r.stderr or r.stdout or '').strip()[:240]}"
        except subprocess.TimeoutExpired:
            last_err = f"timeout after {timeout:.0f}s"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < attempts:
            print(
                f"[fleet] WARN: stop {name} ({zone}) attempt {attempt}/{attempts} failed ({last_err}); retrying...",
                flush=True,
            )
            if retry_delay_sec > 0:
                time.sleep(retry_delay_sec)
    print(
        f"[fleet] WARNING: FAILED to stop {name} ({zone}) after {attempts} attempt(s) ({last_err}). "
        "VM MAY STILL BE RUNNING — NOT marking $0.00/hr!",
        flush=True,
    )
    return False


def select_and_claim_vms(
    *,
    fleet: Sequence[Tuple[str, str]] = DEFAULT_FLEET,
    vms: int,
    fleet_offset: int = 0,
    use_claims: bool = False,
    claims_dir: Path = DEFAULT_CLAIMS_DIR,
    claim_owner: str = "",
    claim_ttl_sec: float = 3600.0,
    pid: Optional[int] = None,
    note: str = "",
    now_ts: Optional[float] = None,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], str]:
    """Select target VMs from `fleet`, optionally acquiring atomic `fc_lab_coord` leases.

    When `use_claims=True`, wraps from `fleet_offset` across `fleet`, skipping any VM
    already leased by another track, and returns ONLY VMs successfully claimed so the
    caller never starts or stops VMs owned by another track.
    Returns `(target_vms, claimed_vms, effective_owner)`.
    """
    if not fleet:
        return [], [], claim_owner
    off = max(0, min(int(fleet_offset), len(fleet) - 1))
    desired = max(1, min(int(vms), len(fleet)))
    if not use_claims:
        target = list(fleet[off : off + max(1, min(int(vms), len(fleet) - off))])
        return target, [], claim_owner

    effective_owner = claim_owner or f"fc_eval_fleet:{os.getpid()}"
    ordered = list(fleet[off:]) + list(fleet[:off])
    claimed: List[Tuple[str, str]] = []
    for name, zone in ordered:
        ok = fc_lab_coord.claim_resource(
            claims_dir,
            name,
            owner=effective_owner,
            ttl_sec=claim_ttl_sec,
            pid=(os.getpid() if pid is None else pid),
            note=note,
            now_ts=now_ts,
        )
        if ok:
            claimed.append((name, zone))
            if len(claimed) >= desired:
                break
        else:
            print(f"[fleet] Skipping {name} ({zone}) — already claimed by another track.", flush=True)
    return list(claimed), claimed, effective_owner


def release_vm_claims(
    claimed_vms: Sequence[Tuple[str, str]],
    *,
    claims_dir: Path,
    owner: str,
) -> List[str]:
    """Release only the VM leases owned by `owner`."""
    released: List[str] = []
    for name, _zone in claimed_vms:
        if fc_lab_coord.release_claim(claims_dir, name, owner=owner):
            released.append(name)
    return released


def renew_vm_claims(
    claimed_vms: Sequence[Tuple[str, str]],
    *,
    claims_dir: Path,
    owner: str,
    ttl_sec: float = 3600.0,
    pid: Optional[int] = None,
    note: str = "",
    now_ts: Optional[float] = None,
) -> List[str]:
    """Renew active VM leases owned by `owner` during long multi-shard runs.

    Uses `fc_lab_coord.renew_claim` when available; otherwise refreshes the claim
    file atomically if still owned by `owner` (or re-acquires via `claim_resource`
    if missing/expired).
    """
    renewed: List[str] = []
    if not claimed_vms:
        return renewed
    eff_pid = os.getpid() if pid is None else pid
    has_renew = hasattr(fc_lab_coord, "renew_claim")
    for name, _zone in claimed_vms:
        ok = False
        if has_renew:
            try:
                ok = bool(
                    fc_lab_coord.renew_claim(
                        claims_dir,
                        name,
                        owner=owner,
                        ttl_sec=ttl_sec,
                        now_ts=now_ts,
                    )
                )
            except TypeError:
                try:
                    ok = bool(
                        fc_lab_coord.renew_claim(
                            claims_dir,
                            name,
                            owner=owner,
                            ttl_sec=ttl_sec,
                        )
                    )
                except Exception:
                    ok = False
            except Exception:
                ok = False
        else:
            safe = fc_lab_coord._safe_resource_name(name)
            claim_path = Path(claims_dir) / f"{safe}.json"
            eff_now = time.time() if now_ts is None else float(now_ts)
            if claim_path.exists():
                try:
                    data = json.loads(claim_path.read_text(encoding="utf-8"))
                    if data.get("owner") == owner:
                        data["pid"] = eff_pid
                        data["expires_ts"] = eff_now + max(60.0, float(ttl_sec))
                        if note:
                            data["note"] = note
                        tmp_path = Path(claims_dir) / f".{safe}.{os.getpid()}.{threading.get_ident()}.tmp"
                        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                        os.replace(str(tmp_path), str(claim_path))
                        ok = True
                except Exception:
                    ok = False
            if not ok:
                try:
                    ok = bool(
                        fc_lab_coord.claim_resource(
                            claims_dir,
                            name,
                            owner=owner,
                            ttl_sec=ttl_sec,
                            pid=eff_pid,
                            note=note,
                            now_ts=now_ts,
                        )
                    )
                except Exception:
                    ok = False
        if ok:
            renewed.append(name)
    return renewed


@contextlib.contextmanager
def _claim_heartbeat(
    claimed_vms: Sequence[Tuple[str, str]],
    *,
    claims_dir: Path,
    owner: str,
    ttl_sec: float = 3600.0,
    note: str = "",
) -> Iterator[None]:
    """Background lease renewal loop for long multi-shard runs; stops cleanly before teardown."""
    if not claimed_vms:
        yield
        return
    interval = min(300.0, max(30.0, float(ttl_sec) / 3.0))
    stop_ev = threading.Event()

    def _loop() -> None:
        while not stop_ev.wait(interval):
            try:
                renew_vm_claims(
                    claimed_vms,
                    claims_dir=claims_dir,
                    owner=owner,
                    ttl_sec=ttl_sec,
                    note=note,
                )
            except Exception:
                pass

    t = threading.Thread(target=_loop, name="fc-claim-heartbeat", daemon=True)
    t.start()
    try:
        yield
    finally:
        stop_ev.set()
        t.join(timeout=5.0)


def _stop_vms_checked(vms: Sequence[Tuple[str, str]]) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Stop VMs in parallel and return `(stopped_ok, failed_stops)`."""
    if not vms:
        return [], []

    def _call_stop(nz: Tuple[str, str]) -> Tuple[Tuple[str, str], bool]:
        name, zone = nz
        try:
            res = _stop_vm(name, zone)
            return nz, (res is not False)
        except Exception as exc:
            print(f"[fleet] WARNING: stop {name} ({zone}) raised {type(exc).__name__}: {exc}", flush=True)
            return nz, False

    stopped_ok: List[Tuple[str, str]] = []
    failed_stops: List[Tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(vms)) as ex:
        for nz, ok in ex.map(_call_stop, vms):
            if ok:
                stopped_ok.append(nz)
            else:
                failed_stops.append(nz)
    return stopped_ok, failed_stops


def partition_seeds(seed_start: int, n_seeds: int, n_shards: int, align: int = 3) -> List[Tuple[int, int]]:
    """Split `[seed_start, seed_start + n_seeds)` into `<= n_shards` contiguous chunks,
    aligned to `align` (default 3 maps) whenever possible so every shard preserves exact
    Pangaea/Continents/Archipelago rotation."""
    if n_seeds <= 0 or n_shards <= 0:
        return []
    n_shards = min(n_shards, n_seeds)
    if align > 1 and n_seeds % align == 0 and (n_seeds // align) >= n_shards:
        blocks = n_seeds // align
        base_b = blocks // n_shards
        rem_b = blocks % n_shards
        chunks: List[Tuple[int, int]] = []
        cur = seed_start
        for i in range(n_shards):
            cnt = (base_b + (1 if i < rem_b else 0)) * align
            chunks.append((cur, cnt))
            cur += cnt
        return chunks
    base = n_seeds // n_shards
    rem = n_seeds % n_shards
    chunks = []
    cur = seed_start
    for i in range(n_shards):
        cnt = base + (1 if i < rem else 0)
        chunks.append((cur, cnt))
        cur += cnt
    return chunks


def _run_shard(
    vm: Dict[str, Any],
    *,
    shard_idx: int,
    seed_start: int,
    n_seeds: int,
    args: argparse.Namespace,
    checkpoint_name: str,
    champion_name: Optional[str],
    out_dir: Path,
) -> Path:
    ip = vm["ip"]
    rr = vm["remote_root"]
    cmd_parts = [
        f"PYTHONPATH={rr}/src python3 {rr}/scripts/fc_eval.py",
        f"--mode {args.mode}",
        f"--binary {args.binary}",
        f"--db-path {args.db_path}",
        f"--lua-root {args.lua_root}",
        f"--checkpoint {rr}/weights/{checkpoint_name}",
        f"--tag {args.tag}_s{shard_idx}",
        f"--difficulties {args.difficulties}",
        f"--maps {args.maps}",
        f"--seed-start {seed_start}",
        f"--n-seeds {n_seeds}",
        f"--turns {args.turns}",
        f"--temp {args.temp}",
        f"--feat-schema {args.feat_schema}",
        f"--workers {args.workers_per_vm}",
        f"--work-dir /tmp/fc_fleet_work_{shard_idx}",
        f"--out-dir {rr}/out",
        "--shard-only",
    ]
    if champion_name:
        cmd_parts.append(f"--champion {rr}/weights/{champion_name}")
    if args.mirror_seats:
        cmd_parts.append("--mirror-seats")
    if args.fast or args.no_record_fct1:
        cmd_parts.append("--no-record-fct1")
    if args.sealed:
        cmd_parts.append("--sealed")
    remote_cmd = "set -euo pipefail && " + " ".join(cmd_parts)
    t0 = time.monotonic()
    r = subprocess.run(
        [*_ssh_base(ip), remote_cmd],
        capture_output=True,
        text=True,
        timeout=SHARD_EVAL_TIMEOUT_SEC,
    )
    if r.returncode != 0:
        print(f"[fleet] shard {shard_idx} ({vm['name']}) FAILED rc={r.returncode}:\n{r.stderr[-800:]}\n{r.stdout[-800:]}", flush=True)
        raise RuntimeError(f"Shard {shard_idx} failed on {vm['name']}")
    local_jsonl = out_dir / f"shard_{shard_idx}_games.jsonl"
    _scp_from(ip, f"{rr}/out/eval_games.jsonl", local_jsonl, timeout=SCP_TIMEOUT_SEC)
    print(
        f"[fleet] shard {shard_idx} ({vm['name']}, seeds {seed_start}..{seed_start + n_seeds - 1}) done in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return local_jsonl


def merge_and_summarize(
    shard_jsonls: Sequence[Path],
    *,
    out_dir: Path,
    args: argparse.Namespace,
    wall_s: float,
    fleet_used: Sequence[str],
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for p in shard_jsonls:
        with open(p, "r", encoding="utf-8") as fp:
            for line in fp:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))

    games_jsonl = out_dir / "eval_games.jsonl"
    with open(games_jsonl, "w", encoding="utf-8") as fp:
        for r in rows:
            fp.write(json.dumps(r, separators=(",", ":")) + "\n")

    import fc_eval

    cand_cp_rows = [r for r in rows if r.get("arm") == "challenger"]
    champ_cp_rows = [r for r in rows if r.get("arm") == "champion"]
    cand_summary = fc_eval.summarize_arm_rows(cand_cp_rows)
    champ_summary = fc_eval.summarize_arm_rows(champ_cp_rows) if champ_cp_rows else {}
    failure_modes = fc_eval.cluster_failure_modes(cand_cp_rows)
    gate = fc_eval.evaluate_promotion_gate(
        cand_cp_rows,
        champ_cp_rows if champ_cp_rows else None,
        gate_metric=args.gate_metric,
        target_difficulty=(args.target_difficulty or None),
    )

    h2h_summary = None
    if args.mode == "fishtest":
        h2h_cand = [r for r in rows if r.get("arm") == "h2h_challenger"]
        h2h_champ = [r for r in rows if r.get("arm") == "h2h_champion"]
        h2h_summary = fc_eval.summarize_fishtest_h2h(h2h_cand, h2h_champ)

    payload: Dict[str, Any] = {
        "mode": args.mode,
        "tag": args.tag,
        "wall_s": round(wall_s, 1),
        "fleet_vms": list(fleet_used),
        "total_games": len(rows),
        "challenger_summary": cand_summary,
        "champion_summary": champ_summary,
        "failure_modes": failure_modes,
        "promotion_gate": gate,
        "fishtest_h2h": h2h_summary,
        "games_jsonl": str(games_jsonl),
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== FC_EVAL_FLEET [{args.mode}] {args.tag} ({len(rows)} games across {len(fleet_used)} VMs in {wall_s:.1f}s) ===")
    print("| arm | diff | N | OffWin% (95% Wilson) | NonTime% | VTS_Rk1% | T100_C/W | T200_Sci | BankrT | Apollo/SS_Add/Launch | cp_leak |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm_lbl, summ in (("challenger", cand_summary), ("champion", champ_summary)):
        for diff, d in summ.items():
            wlo, whi = d["official_win_wilson_ci95"]
            print(
                f"| {arm_lbl:10s} | {diff:6s} | {d['n']:2d} | {d['official_win_pct']:5.1f}% [{wlo:4.1f},{whi:4.1f}] | "
                f"{d['non_time_win_pct']:5.1f}% | {d['vts_rank1_pct']:5.1f}% | "
                f"{d['mean_t100_cities']:.2f}/{d['mean_t100_workers']:.1f} | {d['mean_t200_sci']:5.1f} | "
                f"{d['mean_bankrupt_turns']:5.1f} | "
                f"{d['apollo_done_count']}/{d['ss_parts_added_mean']:.1f}/{d['ss_launched_count']} | "
                f"{d['total_cp_leak']} |"
            )
    if h2h_summary is not None:
        print(
            f"\n=== FISHTEST H2H === pairs={h2h_summary['n_pairs']} W/L/D={h2h_summary['paired_wld']} "
            f"elo={h2h_summary['elo_delta']:+.1f} mcnemar_p={h2h_summary['mcnemar_p']:.4f}"
        )
    print(
        f"=== PROMOTION GATE === VERDICT={gate['verdict']} deity_milestone={gate.get('deity_milestone', 'NONE')} "
        f"reasons={gate['reasons']}"
    )
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Parallel Multi-VM Real-BNW Fleet Evaluator (~2 min for 108-216 games)")
    ap.add_argument("--mode", choices=("sealed", "fishtest", "gpu_transfer"), default="fishtest")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--champion", default="")
    ap.add_argument("--tag", default="challenger")
    ap.add_argument("--difficulties", default="prince,king")
    ap.add_argument("--maps", default="Pangaea.lua,Continents.lua,Archipelago.lua")
    ap.add_argument("--mirror-seats", action="store_true")
    ap.add_argument("--seed-start", type=int, default=810001)
    ap.add_argument("--n-seeds", type=int, default=18)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--feat-schema", type=int, default=2)
    ap.add_argument("--vms", type=int, default=3, help="Number of 128-vCPU Spot VMs to run in parallel (default 3 = 384 vCPUs)")
    ap.add_argument("--fleet-offset", type=int, default=0, help="Starting index into DEFAULT_FLEET (for disjoint parallel evals)")
    ap.add_argument("--workers-per-vm", type=int, default=96)
    ap.add_argument("--binary", default=DEFAULT_BIN)
    ap.add_argument("--db-path", default=DEFAULT_DB)
    ap.add_argument("--lua-root", default=DEFAULT_LUA)
    ap.add_argument("--fast", action="store_true", help="Skip .fct1 trace recording for ~20%% faster screening")
    ap.add_argument("--no-record-fct1", action="store_true")
    ap.add_argument("--sealed", action="store_true")
    ap.add_argument("--gate-metric", choices=("non_time_win", "official_win"), default="non_time_win")
    ap.add_argument("--target-difficulty", default="")
    ap.add_argument("--strict-zero-leak", action="store_true")
    ap.add_argument("--use-claims", action="store_true", help="Acquire atomic VM leases via fc_lab_coord before booting VMs (auto-enabled when --claims-dir exists)")
    ap.add_argument("--no-claims", action="store_true", help="Disable atomic VM lease claiming even if --claims-dir exists")
    ap.add_argument("--claims-dir", type=Path, default=DEFAULT_CLAIMS_DIR, help="Directory for atomic VM claim files")
    ap.add_argument("--claim-owner", default="", help="Owner identifier for VM lease files (implies --use-claims)")
    ap.add_argument("--claim-ttl", type=float, default=3600.0, help="Lease TTL in seconds for claimed VMs (default 3600)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)
    champ = Path(args.champion) if args.champion else None
    run_id = f"{int(time.time())}_{os.getpid()}"
    use_claims = (not args.no_claims) and bool(args.use_claims or args.claim_owner or args.claims_dir.is_dir())
    claim_owner = args.claim_owner or f"fc_eval_fleet:{args.tag}:{os.getpid()}"
    target_vms, claimed_vms, claim_owner = select_and_claim_vms(
        fleet=DEFAULT_FLEET,
        vms=args.vms,
        fleet_offset=args.fleet_offset,
        use_claims=use_claims,
        claims_dir=args.claims_dir,
        claim_owner=claim_owner,
        claim_ttl_sec=args.claim_ttl,
        pid=os.getpid(),
        note=f"fc_eval_fleet:{args.tag}",
    )
    if use_claims and not target_vms:
        raise RuntimeError(f"No unclaimed Spot CPU VMs available in {args.claims_dir}!")
    started_vms: List[Tuple[str, str]] = list(target_vms)

    t0 = time.monotonic()
    with _termination_signal_guard("fleet"):
        try:
            with _claim_heartbeat(
                claimed_vms,
                claims_dir=args.claims_dir,
                owner=claim_owner,
                ttl_sec=args.claim_ttl,
                note=f"fc_eval_fleet:{args.tag}",
            ):
                print(f"[fleet] Booting {len(target_vms)} x 128-vCPU Spot VMs in parallel...", flush=True)
                ready_vms: List[Dict[str, Any]] = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_vms)) as ex:
                    futs = {
                        ex.submit(
                            _start_and_prepare_vm,
                            name,
                            zone,
                            binary=args.binary,
                            checkpoint=ckpt,
                            champion=champ,
                            run_id=run_id,
                        ): (name, zone)
                        for name, zone in target_vms
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        name, zone = futs[fut]
                        try:
                            res = fut.result()
                        except Exception as exc:
                            print(f"[fleet] WARN: {name} ({zone}) prep failed ({exc}); continuing with remaining VMs.", flush=True)
                            res = None
                        if res is not None and res.get("usable"):
                            ready_vms.append(res)

                if not ready_vms:
                    raise RuntimeError("No Spot CPU VMs came online with the target binary!")

                if claimed_vms:
                    renew_vm_claims(
                        claimed_vms,
                        claims_dir=args.claims_dir,
                        owner=claim_owner,
                        ttl_sec=args.claim_ttl,
                        note=f"fc_eval_fleet:{args.tag}",
                    )

                chunks = partition_seeds(args.seed_start, args.n_seeds, len(ready_vms), align=3)
                print(f"[fleet] Sharding {args.n_seeds} seeds across {len(chunks)} VMs: {chunks}", flush=True)
                shard_jsonls: List[Path] = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as ex:
                    futs = [
                        ex.submit(
                            _run_shard,
                            ready_vms[i],
                            shard_idx=i,
                            seed_start=s0,
                            n_seeds=cnt,
                            args=args,
                            checkpoint_name=ckpt.name,
                            champion_name=(champ.name if champ else None),
                            out_dir=out_dir,
                        )
                        for i, (s0, cnt) in enumerate(chunks)
                    ]
                    for fut in concurrent.futures.as_completed(futs):
                        shard_jsonls.append(fut.result())
                        if claimed_vms:
                            renew_vm_claims(
                                claimed_vms,
                                claims_dir=args.claims_dir,
                                owner=claim_owner,
                                ttl_sec=args.claim_ttl,
                                note=f"fc_eval_fleet:{args.tag}",
                            )

                wall_s = time.monotonic() - t0
                payload = merge_and_summarize(
                    sorted(shard_jsonls),
                    out_dir=out_dir,
                    args=args,
                    wall_s=wall_s,
                    fleet_used=[v["name"] for v in ready_vms[: len(chunks)]],
                )
                if args.strict_zero_leak and not payload["promotion_gate"]["checks"].get("cp_leak_zero", False):
                    return 2
                return 0
        finally:
            failed_stop_names: Set[str] = set()
            try:
                if started_vms:
                    print(f"[fleet] Unconditionally stopping {len(started_vms)} Spot CPU VMs...", flush=True)
                    stopped_ok, failed_stops = _stop_vms_checked(started_vms)
                    failed_stop_names = {n for n, _z in failed_stops}
                    if not failed_stops:
                        print("[fleet] All started Spot CPU VMs STOPPED ($0.00/hr).", flush=True)
                    else:
                        print(
                            f"[fleet] WARNING: {len(failed_stops)}/{len(started_vms)} Spot CPU VM(s) FAILED to stop "
                            f"({sorted(failed_stop_names)}); NOT reporting $0.00/hr and retaining their claims!",
                            flush=True,
                        )
            finally:
                if claimed_vms:
                    releasable = [(n, z) for n, z in claimed_vms if n not in failed_stop_names]
                    retained = [n for n, _z in claimed_vms if n in failed_stop_names]
                    released = release_vm_claims(releasable, claims_dir=args.claims_dir, owner=claim_owner)
                    print(
                        f"[fleet] Released {len(released)}/{len(claimed_vms)} VM claim(s) for owner={claim_owner}"
                        + (f" (retained failed-stop claims: {retained})" if retained else "")
                        + ".",
                        flush=True,
                    )


if __name__ == "__main__":
    raise SystemExit(main())
