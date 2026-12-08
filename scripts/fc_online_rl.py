#!/usr/bin/env python3
"""Continuous Async Online RL Engine (`scripts/fc_online_rl.py`).

Production-ready Continuous Async Online RL controller designed for `civ5-controller`,
our 14 Spot CPU VMs (`n2d-highcpu-128` / `n2d-highcpu-96`), and warm GPU learners
(`civ5-rl-learner` A100 / `civ5-rl-gpu-v2` L4):

  - **Strictly Zero-PyTorch at module import time:** `import fc_online_rl` works with
    `sys.modules['torch'] = None` (pure stdlib + `fc_lab_coord`). `torch` is imported
    lazily ONLY inside `run_local_gpu_learner_step` when invoked locally on a GPU host.
  - **Multi-lineage support:** `--lineage-id`, `--mode {curriculum_ladder,selfplay_league,bold_escape}`,
    disjoint VM/GPU leases via `fc_lab_coord.py`, atomic checkpoint manifest & hot-reload.
  - **Persistent actor-worker fleet:** Claims/renews Spot CPU VM leases via `fc_lab_coord.py`,
    skips & backfills stocked-out VMs from the 14-VM pool, caps workers to physical cores
    (zero-SMT speed), and hot-reloads the latest `.cvfc` atomically on every new game start
    (zero cold-boot per iteration).
  - **Bi-Directional Curriculum Auto-Ramp (`CurriculumScheduler`):** Starts on `prince/king`
    (60/40), promotes to `king/emperor` (Prince WR >= 65%, King WR >= 15%) and `emperor/deity`
    (King WR >= 45%, Emperor WR >= 25%), and demotes on forgetting (`emperor_deity -> king_emperor`
    if King WR < 10% or Prince WR < 50%; `king_emperor -> prince_king` if Prince WR < 50%),
    while ALWAYS preserving >= 20% peaceful Prince/Archipelago mix (`prior_004`) via full
    `to_mix_spec_json()`.
  - **Rolling Frontier VGS Hook (`should_trigger_frontier_vgs`):** Periodically triggers
    `scripts/fc_value_guided_search.py` on the CURRENT frontier checkpoint `pi_k`
    (never frozen `Arm D`) every `--vgs-every` (default 10) iterations.
  - **Moving-Anchor Inner Advancement + 9 Hard Kill-Switches + Rollback Circuit Breaker:**
    Advances `anchor = pi_{k-1}` automatically every 5-8 min update (`target_kl=0.025`,
    `--sub12-kl-mult 4.0`, `gamma=0.9985`) UNLESS rolling online telemetry trips a hard
    kill-switch (`cp_leak > 0`, `dow_rate > 0.10`, `bankrupt_turns_delta > +15.0`,
    `t100_cities < 3.5`, `val_max_sub_kl > 0.15`, `cum_kl_from_pi0 > 0.35`,
    `policy_entropy < 0.25`, `prince_wr_drop_pp > 8.0`, or `archipelago_wr_ratio < 0.70`),
    in which case it auto-rolls back to `pi_{k-1}` in 1 step; `>= 3` consecutive rollbacks
    trip `HALTED_ROLLBACK_CIRCUIT_BREAKER` and log an escalation alert.
  - **Decoupled Outer Certification + Plateau Escalation (`evaluate_outer_plateau`):**
    Enqueues `pi_k` into `runs/candidates.jsonl` for an async `N=36` Virgin Gate every
    `--outer-gate-every` (default 15) iterations or on `>= +35` `T200_Sci` / `>= +10pp` WR jump;
    detects proxy reward hacking (`FREEZE_SHAPING_AND_COUNCIL`) and capacity saturation
    (auto-enqueues a `d=256` Gate-0 probe).
  - **Hard Safety:** `SIGTERM`/`SIGHUP` handler + unconditional `finally:` stopping all
    started VMs + releasing `fc_lab_coord` leases + `$250` budget cap / `$20` reserve floor +
    shared `runs/budget_state.json` + `runs/BUDGET_HALT.lock` enforced before every cycle.
"""
from __future__ import annotations

import argparse
from collections import deque
import concurrent.futures
import contextlib
import dataclasses
import datetime
import hashlib
import json
import math
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_lab_coord  # noqa: E402


# ============================================================================
# Canonical Constants & Fleet Inventory
# ============================================================================

DEFAULT_BINARY = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v24-avx2"
DEFAULT_DB = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = "/home/guido/civ5-work/data/lua"
DEFAULT_CLAIMS_DIR = REPO_ROOT / "runs" / "claims"
DEFAULT_QUEUE_PATH = REPO_ROOT / "runs" / "candidates.jsonl"
DEFAULT_LEDGER_PATH = REPO_ROOT / "runs" / "lab_velocity_ledger.jsonl"
DEFAULT_BUDGET_STATE_PATH = REPO_ROOT / "runs" / "budget_state.json"
DEFAULT_BUDGET_HALT_LOCK_PATH = REPO_ROOT / "runs" / "BUDGET_HALT.lock"
DEFAULT_WORK_ROOT = REPO_ROOT / "runs" / "online_rl"
DEFAULT_BASELINE_ID = "cf_trade_plus_sci_safe_c6"

VALID_MODES: Tuple[str, ...] = ("curriculum_ladder", "selfplay_league", "bold_escape")
VALID_TRAINER_BACKENDS: Tuple[str, ...] = ("fast_single_process", "real_bnw_rl")

GCP_ACCOUNT = os.environ.get("CIV5_GCP_ACCOUNT", "")
GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")

GCLOUD_START_TIMEOUT_SEC = 180.0
GCLOUD_DESCRIBE_TIMEOUT_SEC = 60.0
GCLOUD_STOP_TIMEOUT_SEC = 180.0
GCLOUD_TEARDOWN_MAX_WORKERS = 2
SSH_TIMEOUT_SEC = 120.0
SSH_CLEANUP_TIMEOUT_SEC = 15.0
SCP_TIMEOUT_SEC = 120.0
SSH_COLLECT_TIMEOUT_SEC = 600.0
SSH_TRAIN_TIMEOUT_SEC = 900.0
VGS_TIMEOUT_SEC = 600.0

DEFAULT_OOM_SCORE_ADJ_PATH = Path("/proc/self/oom_score_adj")
DEFAULT_WORKER_OOM_SCORE_ADJ = 1000
PROTECTED_ARTIFACT_NAMES: Tuple[str, ...] = (
    "manifest.json",
    "telemetry.json",
    "metrics.json",
)

DEFAULT_TOTAL_BUDGET_USD = 250.0
DEFAULT_BUDGET_RESERVE_USD = 20.0
DEFAULT_CPU_VM_HOURLY_USD = 0.58
DEFAULT_GPU_VM_HOURLY_USD = 3.67
DEFAULT_MAX_CONSECUTIVE_ROLLBACKS = 3

# Frozen Arm D patterns that frontier VGS must NEVER silently target once pi_k advances.
FROZEN_ARM_D_MARKERS: Tuple[str, ...] = (
    "cf_trade_plus_sci_safe_c6",
    "arm_d",
    "armd_frozen",
)


@dataclasses.dataclass(frozen=True)
class VMNode:
    """Provisioned GCP VM specification with physical-core zero-SMT cap."""

    name: str
    zone: str
    vcpus: int = 128
    threads_per_core: int = 2
    hourly_usd: float = DEFAULT_CPU_VM_HOURLY_USD
    kind: str = "cpu"  # "cpu" | "gpu"
    machine_type: str = ""

    @property
    def physical_cores(self) -> int:
        return compute_physical_worker_cap(self.vcpus, threads_per_core=self.threads_per_core)


# All 14 provisioned Spot CPU VMs (~1,568 vCPUs total: 7x n2d-highcpu-128 + 7x n2d-highcpu-96)
DEFAULT_CPU_FLEET: Tuple[VMNode, ...] = (
    VMNode("civ5-rl-train-1", "us-central1-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-exp2", "us-east1-b", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-exp4", "us-east4-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-w2", "us-west2-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-w4", "us-west4-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-e5", "us-east5-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-s1", "us-south1-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-exp3", "us-central1-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2d-highcpu-96"),
    VMNode("civ5-rl-big-c1", "us-central1-c", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2d-highcpu-96"),
    VMNode("civ5-rl-big-e1", "us-east1-c", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2d-highcpu-96"),
    VMNode("civ5-rl-big-e4", "us-east4-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2d-highcpu-96"),
    VMNode("civ5-rl-big-w4n", "us-west4-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2d-highcpu-96"),
    VMNode("civ5-rl-big-e5n", "us-east5-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2d-highcpu-96"),
    VMNode("civ5-rl-big-s1n", "us-south1-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2d-highcpu-96"),
)

DEFAULT_GPU_VMS: Dict[str, VMNode] = {
    "civ5-rl-learner": VMNode(
        "civ5-rl-learner",
        "us-central1-a",
        vcpus=12,
        threads_per_core=2,
        hourly_usd=3.67,
        kind="gpu",
        machine_type="a2-highgpu-1g",
    ),
    "civ5-rl-gpu-v2": VMNode(
        "civ5-rl-gpu-v2",
        "us-central1-b",
        vcpus=16,
        threads_per_core=2,
        hourly_usd=0.35,
        kind="gpu",
        machine_type="g2-standard-16",
    ),
}

CPU_FLEET_BY_NAME: Dict[str, VMNode] = {vm.name: vm for vm in DEFAULT_CPU_FLEET}


# ============================================================================
# Atomic File Utilities & Signal Teardown Guard
# ============================================================================

def utc_now_iso() -> str:
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def sha256_file_short(path: Path) -> str:
    if not path or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON via same-dir temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            json.dump(dict(payload), fh, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        if tmp_name:
            try:
                Path(tmp_name).unlink()
            except OSError:
                pass
        raise


def copy_file_atomic(src: Path, dst: Path) -> None:
    """Atomically publish a checkpoint binary to `dst` via temp copy + fsync + os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(dst.parent),
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as out_fh:
            tmp_name = out_fh.name
            with src.open("rb") as in_fh:
                shutil.copyfileobj(in_fh, out_fh, length=1 << 20)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp_name, str(dst))
    except Exception:
        if tmp_name:
            try:
                Path(tmp_name).unlink()
            except OSError:
                pass
        raise


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), separators=(",", ":")) + "\n")
        fh.flush()


def apply_worker_oom_score_adj(
    score: int = DEFAULT_WORKER_OOM_SCORE_ADJ,
    *,
    proc_path: Union[str, Path] = DEFAULT_OOM_SCORE_ADJ_PATH,
) -> bool:
    """Best-effort zero-sudo OOM shield: set Linux `/proc/self/oom_score_adj` (default 1000).

    Raising `oom_score_adj` (0 -> +1000) requires no sudo on Linux and ensures heavy local
    batch-merge workers always die before `agy` or `harness-watchdog`. Non-fatal on macOS
    or any `OSError`. Returns True if written, False otherwise.
    """
    clamped = max(-1000, min(1000, int(score)))
    try:
        Path(proc_path).write_text(f"{clamped}\n", encoding="utf-8")
        return True
    except OSError:
        return False


def _is_deletable_npz_path(path: Union[str, Path]) -> bool:
    """Strict safety guard: only allow `.npz` files to be unlinked; NEVER `.cvfc` or JSON metadata."""
    raw = str(path or "").strip()
    if not raw:
        return False
    name = Path(raw).name.lower()
    if not name or name == ".npz":
        return False
    if name in PROTECTED_ARTIFACT_NAMES or name.endswith(".cvfc"):
        return False
    return name.endswith(".npz")


def is_valid_npz_file(path: Union[str, Path]) -> bool:
    """Return True iff `path` exists, is non-empty, and is a readable ZIP/`.npz` archive with >= 1 entry."""
    p = Path(path)
    try:
        if not p.is_file() or p.stat().st_size <= 0:
            return False
        with zipfile.ZipFile(p, "r") as zf:
            return len(zf.namelist()) > 0
    except (OSError, zipfile.BadZipFile):
        return False


def is_valid_cvfc_file(path: Union[str, Path]) -> bool:
    """Return True iff `path` exists as a regular non-empty file."""
    p = Path(path)
    try:
        return p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def cleanup_remote_actor_batch(
    vm_ip: str,
    remote_batch_path: str,
    local_validated_path: Union[str, Path],
    *,
    run_cmd_fn: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    timeout: float = SSH_CLEANUP_TIMEOUT_SEC,
) -> bool:
    """Tier-1 cleanup: delete a remote CPU actor VM's `batch.npz` via SSH ONLY after local pull & validation.

    Never deletes non-`.npz` files (`.cvfc`, `manifest.json`, `telemetry.json`, `metrics.json`) and
    never deletes remote source if `local_validated_path` fails `.npz` validation.
    """
    ip = str(vm_ip or "").strip()
    remote_str = str(remote_batch_path or "").strip()
    if not ip or not _is_deletable_npz_path(remote_str):
        return False
    if not is_valid_npz_file(local_validated_path):
        return False

    runner = run_cmd_fn or subprocess.run
    ssh_cmd = [*_ssh_base(ip), f"rm -f -- {shlex.quote(remote_str)}"]
    try:
        proc = runner(
            ssh_cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout),
        )
        return int(getattr(proc, "returncode", 1)) == 0
    except Exception:
        return False


def cleanup_merged_controller_shards(
    merged_batch_path: Union[str, Path],
    shard_paths: Sequence[Union[str, Path]],
) -> List[Path]:
    """Tier-2 cleanup: unlink constituent controller `shard_*.npz` files ONLY after merged `batch.npz` validates.

    Never deletes `merged_batch_path` itself or any non-`.npz` file (`.cvfc`, `manifest.json`,
    `telemetry.json`, `metrics.json`). Returns the list of unlinked shard paths.
    """
    merged = Path(merged_batch_path)
    if not _is_deletable_npz_path(merged) or not is_valid_npz_file(merged):
        return []
    try:
        merged_resolved = merged.resolve()
    except OSError:
        merged_resolved = merged

    removed: List[Path] = []
    for raw in shard_paths:
        p = Path(raw)
        if not _is_deletable_npz_path(p):
            continue
        try:
            if p.resolve() == merged_resolved:
                continue
        except OSError:
            if p == merged:
                continue
        try:
            if p.is_file():
                p.unlink()
                removed.append(p)
        except OSError:
            continue
    return removed


def cleanup_post_train_batches(
    verified_cvfc_path: Union[str, Path],
    *,
    gpu_ip: Optional[str] = None,
    remote_gpu_batch_paths: Optional[Union[str, Sequence[str]]] = None,
    controller_batch_path: Optional[Union[str, Path]] = None,
    controller_work_dir: Optional[Union[str, Path]] = None,
    keep_last_batches: int = 0,
    run_cmd_fn: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    timeout: float = SSH_CLEANUP_TIMEOUT_SEC,
) -> Dict[str, Any]:
    """Tier-3 cleanup: after `pi_XXXX.cvfc` is pulled & verified non-empty, delete GPU + controller `.npz` batches.

    Deletes remote GPU `train_iter_XXXX/batch.npz` via SSH (`rm -f -- ...`) AND unlinks controller
    `iter_XXXX/batch.npz` (keeping at most `keep_last_batches` newest controller batches, default `0`).
    Never deletes `.cvfc`, `manifest.json`, `telemetry.json`, or `metrics.json`, and does NOTHING if
    `verified_cvfc_path` is missing or empty.
    """
    if not is_valid_cvfc_file(verified_cvfc_path):
        return {
            "verified": False,
            "remote_deleted": [],
            "local_deleted": [],
            "local_kept": [],
        }

    # 1. Remote GPU batch cleanup via SSH
    remote_candidates: List[str] = []
    if isinstance(remote_gpu_batch_paths, str):
        raw_items: Sequence[str] = [tok.strip() for tok in remote_gpu_batch_paths.split(",")]
    elif remote_gpu_batch_paths is not None:
        raw_items = [str(x).strip() for x in remote_gpu_batch_paths]
    else:
        raw_items = ()
    for item in raw_items:
        if item and _is_deletable_npz_path(item) and item not in remote_candidates:
            remote_candidates.append(item)

    remote_deleted: List[str] = []
    eff_gpu_ip = str(gpu_ip or "").strip()
    if eff_gpu_ip and remote_candidates:
        runner = run_cmd_fn or subprocess.run
        quoted = " ".join(shlex.quote(p) for p in remote_candidates)
        ssh_cmd = [*_ssh_base(eff_gpu_ip), f"rm -f -- {quoted}"]
        try:
            proc = runner(
                ssh_cmd,
                capture_output=True,
                text=True,
                timeout=float(timeout),
            )
            if int(getattr(proc, "returncode", 1)) == 0:
                remote_deleted.extend(remote_candidates)
        except Exception:
            pass

    # 2. Controller `.npz` batch cleanup (respecting `--keep-last-batches`, default 0)
    keep_n = max(0, int(keep_last_batches))
    scan_root: Optional[Path] = None
    if controller_work_dir is not None:
        scan_root = Path(controller_work_dir)
    elif controller_batch_path is not None:
        cb = Path(controller_batch_path)
        if cb.parent.name.startswith("iter_"):
            scan_root = cb.parent.parent

    seen_resolved: Dict[Path, Path] = {}
    if scan_root is not None and scan_root.is_dir():
        for cand in sorted(scan_root.glob("iter_*/batch.npz")):
            if _is_deletable_npz_path(cand) and cand.is_file():
                try:
                    key = cand.resolve()
                except OSError:
                    key = cand
                seen_resolved[key] = cand
    if controller_batch_path is not None:
        cb = Path(controller_batch_path)
        if _is_deletable_npz_path(cb) and cb.is_file():
            try:
                key = cb.resolve()
            except OSError:
                key = cb
            seen_resolved[key] = cb

    ordered_local = sorted(
        seen_resolved.values(),
        key=lambda p: (p.parent.name, p.name, str(p)),
    )
    if keep_n <= 0:
        to_keep: List[Path] = []
        to_delete: List[Path] = ordered_local
    else:
        to_keep = ordered_local[-keep_n:]
        to_delete = ordered_local[:-keep_n]

    local_deleted: List[str] = []
    for p in to_delete:
        if not _is_deletable_npz_path(p):
            continue
        try:
            if p.is_file():
                p.unlink()
                local_deleted.append(str(p))
        except OSError:
            continue

    return {
        "verified": True,
        "remote_deleted": remote_deleted,
        "local_deleted": local_deleted,
        "local_kept": [str(p) for p in to_keep],
    }


@contextlib.contextmanager
def termination_signal_guard(
    label: str = "fc_online_rl",
    stop_event: Optional[threading.Event] = None,
) -> Iterator[None]:
    """Install SIGTERM + SIGHUP handlers raising SystemExit so `finally:` VM teardown always runs."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    sigs = [
        s
        for s in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None))
        if s is not None
    ]
    prev_handlers: Dict[int, Any] = {}
    triggered = {"done": False}

    def _handle(signum: int, _frame: Any) -> None:
        try:
            sig_name = signal.Signals(signum).name
        except Exception:
            sig_name = str(signum)
        if stop_event is not None:
            stop_event.set()
        if triggered["done"]:
            print(f"[{label}] Ignoring duplicate {sig_name} during teardown.", flush=True)
            return
        triggered["done"] = True
        print(
            f"[{label}] Caught {sig_name} (signum={signum}); triggering clean VM/lease teardown.",
            flush=True,
        )
        raise SystemExit(128 + int(signum))

    for sig in sigs:
        prev_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _handle)
    try:
        yield
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:
                pass


# ============================================================================
# Physical-Core Worker Cap (Zero-SMT Speed)
# ============================================================================

def compute_physical_worker_cap(
    vcpus: int,
    *,
    threads_per_core: int = 2,
    reserve_cores: int = 0,
    max_override: Optional[int] = None,
) -> int:
    """Cap actor workers strictly to physical CPU cores to eliminate SMT contention."""
    v = max(1, int(vcpus))
    tpc = max(1, int(threads_per_core))
    phys = max(1, v // tpc)
    cap = max(1, phys - max(0, int(reserve_cores)))
    if max_override is not None and int(max_override) > 0:
        cap = min(cap, int(max_override))
    return cap


def parse_lscpu_physical_cores(lscpu_output: str, fallback_vcpus: int = 128) -> int:
    """Parse `lscpu` output for exact physical core count (Sockets * Cores/socket)."""
    cores_per_socket: Optional[int] = None
    sockets: Optional[int] = None
    cpus: Optional[int] = None
    threads_per_core: Optional[int] = None
    for line in lscpu_output.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip().lower()
        val = v.strip()
        try:
            if key == "core(s) per socket":
                cores_per_socket = int(val)
            elif key == "socket(s)":
                sockets = int(val)
            elif key == "cpu(s)":
                cpus = int(val)
            elif key == "thread(s) per core":
                threads_per_core = int(val)
        except ValueError:
            continue
    if cores_per_socket and sockets:
        return max(1, cores_per_socket * sockets)
    if cpus:
        return compute_physical_worker_cap(cpus, threads_per_core=threads_per_core or 2)
    return compute_physical_worker_cap(fallback_vcpus, threads_per_core=2)


# ============================================================================
# Budget Guard ($250 Cap / $20 Reserve Floor + Shared budget_state & HALT lock)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class BudgetStatus:
    total_budget_usd: float
    reserve_floor_usd: float
    ledger_spend_usd: float
    session_spend_usd: float
    total_spend_usd: float
    remaining_usd: float
    can_continue: bool
    reason: str = ""
    shared_budget_spend_usd: float = 0.0
    halt_lock_present: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def read_ledger_spend_usd(ledger_path: Path) -> float:
    """Sum cumulative compute spend from `runs/lab_velocity_ledger.jsonl`."""
    if not ledger_path or not ledger_path.exists():
        return 0.0
    total = 0.0
    for raw in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        cost = rec.get("compute_usd", rec.get("actual_usd", rec.get("cost_usd", 0.0)))
        try:
            c_val = float(cost or 0.0)
        except (TypeError, ValueError):
            c_val = 0.0
        if math.isfinite(c_val) and c_val > 0.0:
            total += c_val
    return total


def read_shared_budget_state(budget_state_path: Path) -> Tuple[float, bool, str]:
    """Read shared `runs/budget_state.json` spend and optional halted flag."""
    if not budget_state_path or not budget_state_path.exists():
        return 0.0, False, ""
    try:
        data = json.loads(budget_state_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return 0.0, False, ""
    if not isinstance(data, dict):
        return 0.0, False, ""

    spend = 0.0
    for key in ("total_spend_usd", "spent_usd", "cumulative_spend_usd", "spend_usd", "compute_usd"):
        raw = data.get(key)
        if raw is not None:
            try:
                val = float(raw)
                if math.isfinite(val) and val > spend:
                    spend = val
            except (TypeError, ValueError):
                pass
    halted = bool(data.get("halted") or data.get("budget_halted") or data.get("halt"))
    note = str(data.get("reason", data.get("halt_reason", "")) or "").strip()[:200]
    return spend, halted, note


def check_budget_guard(
    ledger_path: Path,
    *,
    total_budget_usd: float = DEFAULT_TOTAL_BUDGET_USD,
    reserve_floor_usd: float = DEFAULT_BUDGET_RESERVE_USD,
    session_spend_usd: float = 0.0,
    budget_state_path: Optional[Path] = None,
    halt_lock_path: Optional[Path] = None,
) -> BudgetStatus:
    """Enforce hard `$250` cap, `$20` reserve floor, `budget_state.json`, and `BUDGET_HALT.lock`."""
    base_dir = Path(ledger_path).parent if ledger_path else REPO_ROOT / "runs"
    eff_budget_state = Path(budget_state_path) if budget_state_path is not None else (base_dir / "budget_state.json")
    eff_halt_lock = Path(halt_lock_path) if halt_lock_path is not None else (base_dir / "BUDGET_HALT.lock")

    ledger_spend = read_ledger_spend_usd(ledger_path)
    shared_spend, shared_halted, shared_note = read_shared_budget_state(eff_budget_state)
    effective_base_spend = max(ledger_spend, shared_spend)
    sess = max(0.0, float(session_spend_usd))
    total_spend = effective_base_spend + sess
    remaining = float(total_budget_usd) - total_spend

    if eff_halt_lock.exists():
        lock_note = ""
        try:
            lock_note = eff_halt_lock.read_text(encoding="utf-8", errors="replace").strip()[:200]
        except OSError:
            pass
        detail = f": {lock_note}" if lock_note else ""
        return BudgetStatus(
            total_budget_usd=float(total_budget_usd),
            reserve_floor_usd=float(reserve_floor_usd),
            ledger_spend_usd=round(effective_base_spend, 4),
            session_spend_usd=round(sess, 4),
            total_spend_usd=round(total_spend, 4),
            remaining_usd=round(remaining, 4),
            can_continue=False,
            reason=f"budget_halt_lock_present({eff_halt_lock.name}){detail}",
            shared_budget_spend_usd=round(shared_spend, 4),
            halt_lock_present=True,
        )

    if shared_halted:
        return BudgetStatus(
            total_budget_usd=float(total_budget_usd),
            reserve_floor_usd=float(reserve_floor_usd),
            ledger_spend_usd=round(effective_base_spend, 4),
            session_spend_usd=round(sess, 4),
            total_spend_usd=round(total_spend, 4),
            remaining_usd=round(remaining, 4),
            can_continue=False,
            reason=f"budget_state_halted({shared_note or 'halted'})",
            shared_budget_spend_usd=round(shared_spend, 4),
            halt_lock_present=False,
        )

    if remaining <= float(reserve_floor_usd) + 1e-9:
        return BudgetStatus(
            total_budget_usd=float(total_budget_usd),
            reserve_floor_usd=float(reserve_floor_usd),
            ledger_spend_usd=round(effective_base_spend, 4),
            session_spend_usd=round(sess, 4),
            total_spend_usd=round(total_spend, 4),
            remaining_usd=round(remaining, 4),
            can_continue=False,
            reason=(
                f"budget_reserve_floor_reached: remaining=${remaining:.2f} "
                f"<= reserve=${reserve_floor_usd:.2f} (spent=${total_spend:.2f}/${total_budget_usd:.2f})"
            ),
            shared_budget_spend_usd=round(shared_spend, 4),
            halt_lock_present=False,
        )
    return BudgetStatus(
        total_budget_usd=float(total_budget_usd),
        reserve_floor_usd=float(reserve_floor_usd),
        ledger_spend_usd=round(effective_base_spend, 4),
        session_spend_usd=round(sess, 4),
        total_spend_usd=round(total_spend, 4),
        remaining_usd=round(remaining, 4),
        can_continue=True,
        reason="ok",
        shared_budget_spend_usd=round(shared_spend, 4),
        halt_lock_present=False,
    )


# ============================================================================
# Curriculum Auto-Ramp (`CurriculumScheduler`, preserving `prior_004`)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class CurriculumMix:
    """Normalized difficulty + map + peaceful Archipelago preservation mix."""

    stage: str  # "prince_king" | "king_emperor" | "emperor_deity"
    difficulty_weights: Dict[str, float]
    map_weights: Dict[str, float]
    peaceful_archipelago_share: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "difficulty_weights": {k: round(v, 4) for k, v in self.difficulty_weights.items()},
            "map_weights": {k: round(v, 4) for k, v in self.map_weights.items()},
            "peaceful_archipelago_share": round(self.peaceful_archipelago_share, 4),
            "peaceful_anchor": {
                "share": round(self.peaceful_archipelago_share, 4),
                "difficulty": "prince",
                "map_script": "Archipelago",
                "prior_tag": "prior_004",
            },
        }

    def to_mix_spec_json(self) -> str:
        """Serialize full `(difficulty_weights, map_weights, peaceful_anchor)` spec for actors."""
        spec = {
            "stage": self.stage,
            "difficulty_weights": {k: round(v, 4) for k, v in self.difficulty_weights.items()},
            "map_weights": {k: round(v, 4) for k, v in self.map_weights.items()},
            "peaceful_anchor": {
                "share": round(self.peaceful_archipelago_share, 4),
                "difficulty": "prince",
                "map_script": "Archipelago",
                "prior_tag": "prior_004",
            },
            "peaceful_archipelago_share": round(self.peaceful_archipelago_share, 4),
        }
        return json.dumps(spec, sort_keys=True, separators=(",", ":"))

    def to_mix_string(self, total_games: int = 60) -> str:
        """Convert normalized difficulty weights into integer `diff:N,...` counts."""
        n = max(1, int(total_games))
        keys = ("prince", "king", "emperor", "deity")
        raw = {k: float(self.difficulty_weights.get(k, 0.0)) * n for k in keys}
        counts = {k: int(math.floor(raw[k])) for k in keys}
        # Guarantee peaceful Prince floor gets at least ceil(n * peaceful_archipelago_share) when n >= 5
        min_prince = int(math.ceil(n * self.peaceful_archipelago_share - 1e-9)) if n >= 5 else 1
        if counts["prince"] < min_prince:
            counts["prince"] = min(n, min_prince)
        rem = n - sum(counts.values())
        if rem > 0:
            order = sorted(keys, key=lambda k: raw[k] - math.floor(raw[k]), reverse=True)
            for k in order:
                if rem <= 0:
                    break
                if self.difficulty_weights.get(k, 0.0) > 0.0:
                    counts[k] += 1
                    rem -= 1
        elif rem < 0:
            order = sorted(
                [k for k in keys if k != "prince"],
                key=lambda k: counts[k],
                reverse=True,
            )
            for k in order:
                while rem < 0 and counts[k] > 0:
                    counts[k] -= 1
                    rem += 1
        return ",".join(f"{k}:{counts[k]}" for k in keys if counts[k] > 0)


class CurriculumScheduler:
    """Automatic difficulty curriculum with guaranteed >= 20% peaceful Prince/Archipelago floor.

    Stage progression:
      1. `prince_king`   : 60% Prince / 40% King (includes >= 20% peaceful Prince/Archipelago)
      2. `king_emperor`  : shifts when rolling Prince WR >= 65% and King WR >= 15%
                           -> 20% peaceful Prince/Archipelago + 48% King + 32% Emperor
      3. `emperor_deity` : shifts when rolling King WR >= 45% and Emperor WR >= 25%
                           -> 20% peaceful Prince/Archipelago + 40% Emperor + 40% Deity

    Map diversity (`prior_004`) keeps balanced Pangaea / Continents / Archipelago weights
    with Archipelago >= 0.34 (>= 0.20 peaceful Prince/Archipelago floor always enforced).
    """

    STAGE_ORDER: Tuple[str, ...] = ("prince_king", "king_emperor", "emperor_deity")

    STAGE_TARGET_WEIGHTS: Dict[str, Dict[str, float]] = {
        "prince_king": {"prince": 0.60, "king": 0.40, "emperor": 0.00, "deity": 0.00},
        "king_emperor": {"prince": 0.20, "king": 0.48, "emperor": 0.32, "deity": 0.00},
        "emperor_deity": {"prince": 0.20, "king": 0.00, "emperor": 0.40, "deity": 0.40},
    }

    DEFAULT_MAP_WEIGHTS: Dict[str, float] = {
        "Pangaea": 0.33,
        "Continents": 0.33,
        "Archipelago": 0.34,
    }

    def __init__(
        self,
        *,
        peaceful_archipelago_floor: float = 0.20,
        prince_to_ke_wr: float = 0.65,
        king_to_ke_wr: float = 0.15,
        king_to_ed_wr: float = 0.45,
        emperor_to_ed_wr: float = 0.25,
        demote_prince_wr: float = 0.50,
        demote_king_wr: float = 0.10,
        smooth_alpha: float = 1.0,
        window_size: int = 40,
        initial_stage: str = "prince_king",
    ) -> None:
        if initial_stage not in self.STAGE_ORDER:
            raise ValueError(f"Unknown curriculum stage: {initial_stage!r}")
        floor = max(0.20, min(0.50, float(peaceful_archipelago_floor)))
        self.peaceful_archipelago_floor = floor
        self.prince_to_ke_wr = float(prince_to_ke_wr)
        self.king_to_ke_wr = float(king_to_ke_wr)
        self.king_to_ed_wr = float(king_to_ed_wr)
        self.emperor_to_ed_wr = float(emperor_to_ed_wr)
        self.demote_prince_wr = float(demote_prince_wr)
        self.demote_king_wr = float(demote_king_wr)
        self.smooth_alpha = max(0.05, min(1.0, float(smooth_alpha)))
        self.window_size = max(5, int(window_size))

        self.stage: str = initial_stage
        self._weights: Dict[str, float] = self._target_weights_for_stage(initial_stage)
        self._history: Dict[str, Deque[int]] = {
            d: deque(maxlen=self.window_size) for d in ("prince", "king", "emperor", "deity")
        }
        self._transitions: List[Dict[str, Any]] = []

    def _target_weights_for_stage(self, stage: str) -> Dict[str, float]:
        base = dict(self.STAGE_TARGET_WEIGHTS[stage])
        return self._enforce_peaceful_floor(base)

    def _enforce_peaceful_floor(self, weights: Mapping[str, float]) -> Dict[str, float]:
        keys = ("prince", "king", "emperor", "deity")
        out = {k: max(0.0, float(weights.get(k, 0.0))) for k in keys}
        total = sum(out.values())
        if total <= 0.0:
            out = dict(self.STAGE_TARGET_WEIGHTS["prince_king"])
            total = sum(out.values())
        out = {k: v / total for k, v in out.items()}

        if out["prince"] < self.peaceful_archipelago_floor:
            deficit = self.peaceful_archipelago_floor - out["prince"]
            non_prince = sum(out[k] for k in keys if k != "prince")
            out["prince"] = self.peaceful_archipelago_floor
            if non_prince > 0.0:
                scale = max(0.0, 1.0 - self.peaceful_archipelago_floor) / non_prince
                for k in keys:
                    if k != "prince":
                        out[k] *= scale
            else:
                out["prince"] = 1.0
        # Final exact normalization while preserving floor
        s = sum(out.values())
        if s > 0.0:
            out = {k: v / s for k, v in out.items()}
        if out["prince"] < self.peaceful_archipelago_floor:
            out["prince"] = self.peaceful_archipelago_floor
        return out

    def current_mix(self) -> CurriculumMix:
        w = self._enforce_peaceful_floor(self._weights)
        map_w = dict(self.DEFAULT_MAP_WEIGHTS)
        if map_w["Archipelago"] < self.peaceful_archipelago_floor:
            map_w["Archipelago"] = self.peaceful_archipelago_floor
            rem = 1.0 - map_w["Archipelago"]
            map_w["Pangaea"] = rem / 2.0
            map_w["Continents"] = rem / 2.0
        return CurriculumMix(
            stage=self.stage,
            difficulty_weights=w,
            map_weights=map_w,
            peaceful_archipelago_share=self.peaceful_archipelago_floor,
        )

    def record_game_result(self, difficulty: str, won: bool) -> None:
        d = str(difficulty).strip().lower()
        if d in self._history:
            self._history[d].append(1 if won else 0)

    def rolling_win_rates(self) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        for d, buf in self._history.items():
            out[d] = (sum(buf) / len(buf)) if buf else None
        return out

    def to_mix_spec_json(self) -> str:
        """Return full JSON mix spec `(difficulty_weights, map_weights, peaceful_anchor)`."""
        return self.current_mix().to_mix_spec_json()

    def update(
        self,
        *,
        prince_wr: Optional[float] = None,
        king_wr: Optional[float] = None,
        emperor_wr: Optional[float] = None,
        deity_wr: Optional[float] = None,
        iteration: Optional[int] = None,
    ) -> CurriculumMix:
        """Evaluate bi-directional stage promotion & demotion thresholds and blend toward target mix.

        Promotions:
          - `prince_king -> king_emperor`: `prince_wr >= 0.65` AND `king_wr >= 0.15`
          - `king_emperor -> emperor_deity`: `king_wr >= 0.45` AND `emperor_wr >= 0.25`
        Demotions (preventing peaceful Prince / King forgetting):
          - `emperor_deity -> king_emperor`: `king_wr < 0.10` OR `prince_wr < 0.50`
          - `king_emperor -> prince_king`: `prince_wr < 0.50`
        """
        hist_wr = self.rolling_win_rates()
        p_wr = hist_wr["prince"] if prince_wr is None else float(prince_wr)
        k_wr = hist_wr["king"] if king_wr is None else float(king_wr)
        e_wr = hist_wr["emperor"] if emperor_wr is None else float(emperor_wr)

        prev_stage = self.stage
        direction = ""
        if self.stage == "prince_king":
            if (
                p_wr is not None
                and k_wr is not None
                and p_wr >= self.prince_to_ke_wr - 1e-9
                and k_wr >= self.king_to_ke_wr - 1e-9
            ):
                self.stage = "king_emperor"
                direction = "promote"
        elif self.stage == "king_emperor":
            if p_wr is not None and p_wr < self.demote_prince_wr - 1e-9:
                self.stage = "prince_king"
                direction = "demote"
            elif (
                k_wr is not None
                and e_wr is not None
                and k_wr >= self.king_to_ed_wr - 1e-9
                and e_wr >= self.emperor_to_ed_wr - 1e-9
            ):
                self.stage = "emperor_deity"
                direction = "promote"
        elif self.stage == "emperor_deity":
            if (k_wr is not None and k_wr < self.demote_king_wr - 1e-9) or (
                p_wr is not None and p_wr < self.demote_prince_wr - 1e-9
            ):
                self.stage = "king_emperor"
                direction = "demote"

        if self.stage != prev_stage:
            self._transitions.append(
                {
                    "iteration": iteration,
                    "direction": direction,
                    "from_stage": prev_stage,
                    "to_stage": self.stage,
                    "prince_wr": p_wr,
                    "king_wr": k_wr,
                    "emperor_wr": e_wr,
                    "deity_wr": deity_wr,
                    "ts": utc_now_iso(),
                }
            )

        target = self._target_weights_for_stage(self.stage)
        a = self.smooth_alpha
        blended = {
            k: (1.0 - a) * self._weights.get(k, 0.0) + a * target.get(k, 0.0)
            for k in ("prince", "king", "emperor", "deity")
        }
        self._weights = self._enforce_peaceful_floor(blended)
        return self.current_mix()

    def sample_game_spec(self, rng: Optional[random.Random] = None) -> Dict[str, Any]:
        """Sample a single game configuration honoring both difficulty mix and >=20% peaceful Archipelago."""
        r = rng or random
        mix = self.current_mix()
        u = r.random()
        if u < mix.peaceful_archipelago_share:
            return {
                "difficulty": "prince",
                "map_script": "Archipelago",
                "peaceful_anchor": True,
                "prior_tag": "prior_004",
            }
        # Rescale remaining (1 - floor) across remaining difficulty shares
        rem_weights = dict(mix.difficulty_weights)
        rem_weights["prince"] = max(0.0, rem_weights["prince"] - mix.peaceful_archipelago_share)
        total_rem = sum(rem_weights.values())
        pick = r.random() * max(1e-9, total_rem)
        acc = 0.0
        chosen_diff = "prince"
        for d in ("prince", "king", "emperor", "deity"):
            acc += rem_weights[d]
            if pick <= acc:
                chosen_diff = d
                break

        m_pick = r.random()
        m_acc = 0.0
        chosen_map = "Archipelago"
        for m_name, m_w in mix.map_weights.items():
            m_acc += m_w
            if m_pick <= m_acc:
                chosen_map = m_name
                break
        return {
            "difficulty": chosen_diff,
            "map_script": chosen_map,
            "peaceful_anchor": False,
            "prior_tag": "prior_004" if chosen_map == "Archipelago" else "",
        }

    def to_state_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "weights": dict(self._weights),
            "peaceful_archipelago_floor": self.peaceful_archipelago_floor,
            "transitions": list(self._transitions),
        }

    @classmethod
    def from_state_dict(cls, data: Mapping[str, Any], **kwargs: Any) -> "CurriculumScheduler":
        sched = cls(
            initial_stage=str(data.get("stage", "prince_king")),
            peaceful_archipelago_floor=float(data.get("peaceful_archipelago_floor", 0.20)),
            **kwargs,
        )
        if isinstance(data.get("weights"), Mapping):
            sched._weights = sched._enforce_peaceful_floor(data["weights"])
        if isinstance(data.get("transitions"), list):
            sched._transitions = list(data["transitions"])
        return sched


# ============================================================================
# Instant Inner Kill-Switches (`evaluate_inner_kill_switch`)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class KillSwitchThresholds:
    max_cp_leak: int = 0
    max_dow_rate: float = 0.10
    max_bankrupt_turns_delta: float = 15.0
    min_t100_cities: float = 3.5
    max_val_sub_kl: float = 0.15
    max_cum_kl_from_pi0: float = 0.35
    min_policy_entropy: float = 0.25
    max_prince_wr_drop_pp: float = 8.0
    min_archipelago_wr_ratio: float = 0.70


@dataclasses.dataclass(frozen=True)
class OnlineTelemetry:
    """Rolling online actor + learner validation metrics for one update cycle."""

    decisions: int = 0
    games_completed: int = 0
    cp_leak: int = 0
    dow_rate: float = 0.0
    bankrupt_turns_delta: float = 0.0
    t100_cities: float = 4.0
    val_max_sub_kl: float = 0.0
    cum_kl_from_pi0: Optional[float] = None
    policy_entropy: Optional[float] = None
    prince_wr_drop_pp: Optional[float] = None
    archipelago_wr_ratio: Optional[float] = None
    rolling_t200_sci: Optional[float] = None
    rolling_wr: Optional[float] = None
    prince_wr: Optional[float] = None
    baseline_prince_wr: Optional[float] = None
    king_wr: Optional[float] = None
    emperor_wr: Optional[float] = None
    deity_wr: Optional[float] = None
    archipelago_wr: Optional[float] = None
    baseline_archipelago_wr: Optional[float] = None
    bankrupt_turns: Optional[float] = None
    baseline_bankrupt_turns: Optional[float] = None
    val_loss: Optional[float] = None
    extra: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class KillSwitchResult:
    tripped: bool
    action: str  # "advance" | "rollback"
    reasons: Tuple[str, ...]
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tripped": self.tripped,
            "action": self.action,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
        }


def _extract_metric(
    telemetry: Union[OnlineTelemetry, Mapping[str, Any]],
    key: str,
    default: Any = None,
) -> Any:
    if isinstance(telemetry, Mapping):
        return telemetry.get(key, default)
    return getattr(telemetry, key, default)


def evaluate_inner_kill_switch(
    telemetry: Union[OnlineTelemetry, Mapping[str, Any]],
    *,
    thresholds: KillSwitchThresholds = KillSwitchThresholds(),
    baseline_bankrupt_turns: Optional[float] = None,
    baseline_prince_wr: Optional[float] = None,
    baseline_archipelago_wr: Optional[float] = None,
) -> KillSwitchResult:
    """Evaluate hard online kill-switches for moving-anchor advancement vs 1-step rollback.

    Trips immediately on ANY of:
      - `cp_leak > 0`
      - `dow_rate > 0.10`
      - `bankrupt_turns_delta > +15.0`
      - `t100_cities < 3.5`
      - `val_max_sub_kl > 0.15`
      - `cum_kl_from_pi0 > 0.35` (cumulative drift ceiling from certified `pi_0`)
      - `policy_entropy < 0.25` (entropy collapse floor)
      - `prince_wr_drop_pp > 8.0` (peaceful Prince forgetting guard)
      - `archipelago_wr_ratio < 0.70` (`prior_004` naval/Archipelago diversity guard)
      - any non-finite (NaN / Inf) telemetry metric
    """
    reasons: List[str] = []
    snapshot: Dict[str, Any] = {}

    cp_leak_raw = _extract_metric(telemetry, "cp_leak", 0)
    if cp_leak_raw is not None:
        cp_leak = int(cp_leak_raw)
        snapshot["cp_leak"] = cp_leak
        if cp_leak > thresholds.max_cp_leak:
            reasons.append(f"cp_leak({cp_leak}>{thresholds.max_cp_leak})")

    dow_raw = _extract_metric(telemetry, "dow_rate", None)
    if dow_raw is not None:
        dow_rate = float(dow_raw)
        snapshot["dow_rate"] = dow_rate
        if not math.isfinite(dow_rate):
            reasons.append("non_finite_dow_rate")
        elif dow_rate > thresholds.max_dow_rate:
            reasons.append(f"dow_rate({dow_rate:.4f}>{thresholds.max_dow_rate:.2f})")

    bkr_delta_raw = _extract_metric(telemetry, "bankrupt_turns_delta", None)
    if bkr_delta_raw is None:
        bkr_cur = _extract_metric(telemetry, "bankrupt_turns", None)
        bkr_base = (
            baseline_bankrupt_turns
            if baseline_bankrupt_turns is not None
            else _extract_metric(telemetry, "baseline_bankrupt_turns", None)
        )
        if bkr_cur is not None and bkr_base is not None:
            bkr_delta_raw = float(bkr_cur) - float(bkr_base)
    if bkr_delta_raw is not None:
        bkr_delta = float(bkr_delta_raw)
        snapshot["bankrupt_turns_delta"] = bkr_delta
        if not math.isfinite(bkr_delta):
            reasons.append("non_finite_bankrupt_turns_delta")
        elif bkr_delta > thresholds.max_bankrupt_turns_delta:
            reasons.append(
                f"bankrupt_turns_delta(+{bkr_delta:.2f}>+{thresholds.max_bankrupt_turns_delta:.1f})"
            )

    t100_raw = _extract_metric(telemetry, "t100_cities", None)
    if t100_raw is not None:
        t100_cities = float(t100_raw)
        snapshot["t100_cities"] = t100_cities
        if not math.isfinite(t100_cities):
            reasons.append("non_finite_t100_cities")
        elif t100_cities < thresholds.min_t100_cities:
            reasons.append(f"t100_cities({t100_cities:.2f}<{thresholds.min_t100_cities:.2f})")

    kl_raw = _extract_metric(telemetry, "val_max_sub_kl", None)
    if kl_raw is not None:
        val_max_sub_kl = float(kl_raw)
        snapshot["val_max_sub_kl"] = val_max_sub_kl
        if not math.isfinite(val_max_sub_kl):
            reasons.append("non_finite_val_max_sub_kl")
        elif val_max_sub_kl > thresholds.max_val_sub_kl:
            reasons.append(
                f"val_max_sub_kl({val_max_sub_kl:.4f}>{thresholds.max_val_sub_kl:.2f})"
            )

    cum_kl_raw = _extract_metric(telemetry, "cum_kl_from_pi0", None)
    if cum_kl_raw is not None:
        cum_kl = float(cum_kl_raw)
        snapshot["cum_kl_from_pi0"] = cum_kl
        if not math.isfinite(cum_kl):
            reasons.append("non_finite_cum_kl_from_pi0")
        elif cum_kl > thresholds.max_cum_kl_from_pi0:
            reasons.append(
                f"cum_kl_from_pi0({cum_kl:.4f}>{thresholds.max_cum_kl_from_pi0:.2f})"
            )

    ent_raw = _extract_metric(telemetry, "policy_entropy", None)
    if ent_raw is not None:
        ent = float(ent_raw)
        snapshot["policy_entropy"] = ent
        if not math.isfinite(ent):
            reasons.append("non_finite_policy_entropy")
        elif ent < thresholds.min_policy_entropy:
            reasons.append(
                f"policy_entropy({ent:.4f}<{thresholds.min_policy_entropy:.2f})"
            )

    prince_drop_raw = _extract_metric(telemetry, "prince_wr_drop_pp", None)
    if prince_drop_raw is None:
        p_cur = _extract_metric(telemetry, "prince_wr", None)
        p_base = (
            baseline_prince_wr
            if baseline_prince_wr is not None
            else _extract_metric(telemetry, "baseline_prince_wr", None)
        )
        if p_cur is not None and p_base is not None:
            prince_drop_raw = (float(p_base) - float(p_cur)) * 100.0
    if prince_drop_raw is not None:
        prince_drop = float(prince_drop_raw)
        snapshot["prince_wr_drop_pp"] = prince_drop
        if not math.isfinite(prince_drop):
            reasons.append("non_finite_prince_wr_drop_pp")
        elif prince_drop > thresholds.max_prince_wr_drop_pp:
            reasons.append(
                f"prince_wr_drop_pp({prince_drop:.2f}pp>{thresholds.max_prince_wr_drop_pp:.1f}pp)"
            )

    arch_ratio_raw = _extract_metric(telemetry, "archipelago_wr_ratio", None)
    if arch_ratio_raw is None:
        a_cur = _extract_metric(telemetry, "archipelago_wr", None)
        a_base = (
            baseline_archipelago_wr
            if baseline_archipelago_wr is not None
            else _extract_metric(telemetry, "baseline_archipelago_wr", None)
        )
        if a_cur is not None and a_base is not None and float(a_base) > 0.0:
            arch_ratio_raw = float(a_cur) / float(a_base)
    if arch_ratio_raw is not None:
        arch_ratio = float(arch_ratio_raw)
        snapshot["archipelago_wr_ratio"] = arch_ratio
        if not math.isfinite(arch_ratio):
            reasons.append("non_finite_archipelago_wr_ratio")
        elif arch_ratio < thresholds.min_archipelago_wr_ratio:
            reasons.append(
                f"archipelago_wr_ratio({arch_ratio:.4f}<{thresholds.min_archipelago_wr_ratio:.2f})"
            )

    tripped = bool(reasons)
    return KillSwitchResult(
        tripped=tripped,
        action="rollback" if tripped else "advance",
        reasons=tuple(reasons),
        metrics=snapshot,
    )


# ============================================================================
# Rolling Frontier VGS Hook (`should_trigger_frontier_vgs`)
# ============================================================================

def is_frozen_arm_d_checkpoint(checkpoint_path: Union[str, Path]) -> bool:
    name = Path(checkpoint_path).name.lower()
    return any(marker in name for marker in FROZEN_ARM_D_MARKERS)


def should_trigger_frontier_vgs(
    iteration: int,
    *,
    vgs_every: int = 10,
    last_vgs_iteration: int = 0,
    rolled_back: bool = False,
) -> bool:
    """Return True when rolling Value-Guided Search should fire on current frontier `pi_k`."""
    if rolled_back:
        return False
    it = int(iteration)
    every = int(vgs_every)
    last_it = int(last_vgs_iteration)
    if it <= 0 or every <= 0 or it <= last_it:
        return False
    return (it - last_it) >= every


def build_frontier_vgs_command(
    frontier_cvfc: Path,
    *,
    trajectory_input: Path,
    out_json: Path,
    python_exe: str = sys.executable,
    top_k: int = 3,
    window: int = 10,
    min_gap_turns: int = 15,
    allow_frozen_arm_d: bool = False,
) -> List[str]:
    """Construct `fc_value_guided_search.py` command strictly targeting frontier `pi_k` (never frozen Arm D)."""
    ckpt = Path(frontier_cvfc)
    if not allow_frozen_arm_d and is_frozen_arm_d_checkpoint(ckpt):
        raise ValueError(
            f"Frontier VGS must run on current frontier pi_k, NOT frozen Arm D checkpoint ({ckpt.name})"
        )
    return [
        python_exe,
        str(SCRIPTS_DIR / "fc_value_guided_search.py"),
        "turning-points",
        "--input",
        str(trajectory_input),
        "--checkpoint",
        str(ckpt),
        "--top-k",
        str(int(top_k)),
        "--window",
        str(int(window)),
        "--min-gap-turns",
        str(int(min_gap_turns)),
        "--out-json",
        str(out_json),
    ]


# ============================================================================
# Decoupled Outer Certification (`should_trigger_outer_gate`)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class OuterGateDecision:
    should_trigger: bool
    reasons: Tuple[str, ...]
    delta_t200_sci: float = 0.0
    delta_wr_pp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "should_trigger": self.should_trigger,
            "reasons": list(self.reasons),
            "delta_t200_sci": round(self.delta_t200_sci, 3),
            "delta_wr_pp": round(self.delta_wr_pp, 3),
        }


def should_trigger_outer_gate(
    iteration: int,
    *,
    outer_gate_every: int = 15,
    last_gate_iteration: int = 0,
    rolling_t200_sci: Optional[float] = None,
    baseline_t200_sci: Optional[float] = None,
    rolling_wr: Optional[float] = None,
    baseline_wr: Optional[float] = None,
    sci_jump_threshold: float = 35.0,
    wr_jump_pp_threshold: float = 10.0,
    rolled_back: bool = False,
) -> OuterGateDecision:
    """Decide whether `pi_k` should be enqueued for an async N=36 Virgin Gate.

    Fires ONLY when:
      1. `(iteration - last_gate_iteration) >= outer_gate_every` (default 15), OR
      2. Rolling online `T200_Sci` jumps `>= +35.0` vs last gated baseline, OR
      3. Rolling online WR jumps `>= +10.0pp` (`+0.10`) vs last gated baseline.
    Never fires on rolled-back steps or micro-steps below thresholds.
    """
    if rolled_back or int(iteration) <= 0:
        return OuterGateDecision(False, ())

    reasons: List[str] = []
    it = int(iteration)
    every = int(outer_gate_every)
    last_it = int(last_gate_iteration)
    if every > 0 and it > last_it and (it - last_it) >= every:
        reasons.append(f"cadence_every_{every}(iter={it})")

    delta_sci = 0.0
    if rolling_t200_sci is not None and baseline_t200_sci is not None:
        delta_sci = float(rolling_t200_sci) - float(baseline_t200_sci)
        if math.isfinite(delta_sci) and delta_sci >= float(sci_jump_threshold) - 1e-9:
            reasons.append(f"t200_sci_jump(+{delta_sci:.1f}>=+{sci_jump_threshold:.1f})")

    delta_wr_pp = 0.0
    if rolling_wr is not None and baseline_wr is not None:
        delta_wr_pp = (float(rolling_wr) - float(baseline_wr)) * 100.0
        if math.isfinite(delta_wr_pp) and delta_wr_pp >= float(wr_jump_pp_threshold) - 1e-9:
            reasons.append(f"wr_jump(+{delta_wr_pp:.1f}pp>=+{wr_jump_pp_threshold:.1f}pp)")

    return OuterGateDecision(
        should_trigger=bool(reasons),
        reasons=tuple(reasons),
        delta_t200_sci=delta_sci,
        delta_wr_pp=delta_wr_pp,
    )


def _compute_linear_slope(values: Sequence[float]) -> Optional[float]:
    """Compute least-squares slope per step over a sequence of finite floats."""
    pts = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(pts)
    if n < 2:
        return None
    x_mean = (n - 1) / 2.0
    y_mean = sum(pts) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom <= 0.0:
        return 0.0
    num = sum((i - x_mean) * (pts[i] - y_mean) for i in range(n))
    return num / denom


def evaluate_outer_plateau(
    manifest: Mapping[str, Any],
    *,
    queue_path: Optional[Path] = None,
    auto_enqueue: bool = True,
) -> str:
    """Detect outer-gate proxy reward hacking and `d=128 -> d=256` capacity saturation.

    Returns:
      - `"FREEZE_SHAPING_AND_COUNCIL"` when proxy reward hacking is detected:
        `rolling_t200_sci_delta >= +20` while `outer_gate_net_wins <= 0` across `>= 2`
        consecutive outer gates.
      - `"ESCALATE_CAPACITY_D256"` when capacity saturation is detected:
        `accepted_updates >= 20` with flat `val_loss_slope > -1e-4` and
        `outer_gate_fail_streak >= 2`. Auto-enqueues a `d=256` Gate-0 probe in
        `runs/candidates.jsonl` (when `auto_enqueue=True`).
      - `"OK"` otherwise.
    """
    raw_gates = manifest.get("outer_gate_results")
    gate_list: List[Mapping[str, Any]] = (
        [g for g in raw_gates if isinstance(g, Mapping)] if isinstance(raw_gates, list) else []
    )

    # 1. Proxy reward hacking check: rolling_t200_sci_delta >= +20 while net_wins <= 0 across >= 2 consecutive gates
    hacking_detected = False
    if len(gate_list) >= 2:
        last_two = gate_list[-2:]
        all_hacking = True
        for g in last_two:
            sci_d = g.get(
                "rolling_t200_sci_delta",
                g.get("delta_t200_sci", manifest.get("rolling_t200_sci_delta")),
            )
            net_w = g.get("outer_gate_net_wins", g.get("net_wins"))
            if sci_d is None or net_w is None:
                all_hacking = False
                break
            if not (float(sci_d) >= 20.0 - 1e-9 and float(net_w) <= 0.0 + 1e-9):
                all_hacking = False
                break
        if all_hacking:
            hacking_detected = True

    if not hacking_detected:
        top_sci_delta = manifest.get("rolling_t200_sci_delta")
        top_net_wins = manifest.get("outer_gate_net_wins")
        streak_raw = manifest.get(
            "outer_gate_fail_streak",
            manifest.get(
                "outer_gate_no_win_streak",
                manifest.get("consecutive_outer_gates", 0),
            ),
        )
        if top_sci_delta is not None and top_net_wins is not None and int(streak_raw or 0) >= 2:
            if float(top_sci_delta) >= 20.0 - 1e-9 and float(top_net_wins) <= 0.0 + 1e-9:
                hacking_detected = True

    if hacking_detected:
        return "FREEZE_SHAPING_AND_COUNCIL"

    # 2. Capacity saturation check: accepted_updates >= 20, val_loss_slope > -1e-4, outer_gate_fail_streak >= 2
    accepted_updates = int(
        manifest.get("accepted_updates", manifest.get("accepted_steps", 0)) or 0
    )
    slope_raw = manifest.get("val_loss_slope")
    if slope_raw is None and isinstance(manifest.get("val_losses"), list):
        slope_raw = _compute_linear_slope(manifest["val_losses"])
    val_loss_slope: Optional[float] = None
    if slope_raw is not None:
        try:
            s_val = float(slope_raw)
            if math.isfinite(s_val):
                val_loss_slope = s_val
        except (TypeError, ValueError):
            val_loss_slope = None

    fail_streak = manifest.get("outer_gate_fail_streak")
    if fail_streak is None and gate_list:
        streak_cnt = 0
        for g in reversed(gate_list):
            nw = g.get("outer_gate_net_wins", g.get("net_wins"))
            promoted = g.get("promoted")
            passed = g.get("passed")
            failed = (
                (nw is not None and float(nw) <= 0.0 + 1e-9)
                or (promoted is False)
                or (passed is False)
            )
            if failed:
                streak_cnt += 1
            else:
                break
        fail_streak = streak_cnt
    fail_streak_int = int(fail_streak or 0)

    if accepted_updates >= 20 and val_loss_slope is not None and val_loss_slope > -1e-4 and fail_streak_int >= 2:
        if auto_enqueue:
            q_path = (
                Path(queue_path)
                if queue_path is not None
                else (Path(manifest["queue_path"]) if manifest.get("queue_path") else DEFAULT_QUEUE_PATH)
            )
            lineage_id = str(manifest.get("lineage_id", "online_rl"))
            cand_id = f"{lineage_id}_d256_gate0_probe"
            existing = fc_lab_coord.get_latest_candidates(q_path)
            if cand_id not in existing:
                fc_lab_coord.enqueue_candidate(
                    q_path,
                    candidate_id=cand_id,
                    checkpoint_path=str(manifest.get("current_cvfc", manifest.get("init_cvfc", ""))),
                    engine_sha256=str(manifest.get("engine_sha256", "v24_unverified")),
                    baseline_id=str(manifest.get("baseline_id", DEFAULT_BASELINE_ID)),
                    seed_panel="gate0_d256_probe",
                    state="queued_virgin",
                    owner=f"online_rl:{lineage_id}",
                    mechanism_tag="capacity_escalation_d256_gate0",
                    screen_metrics={
                        "d_model": 256,
                        "from_d_model": 128,
                        "accepted_updates": accepted_updates,
                        "val_loss_slope": round(val_loss_slope, 8),
                        "outer_gate_fail_streak": fail_streak_int,
                    },
                    note=(
                        f"Auto-enqueued d=128 -> d=256 Gate-0 probe after capacity saturation "
                        f"(accepted_updates={accepted_updates}, val_loss_slope={val_loss_slope:.6g}, "
                        f"outer_gate_fail_streak={fail_streak_int})"
                    ),
                )
        return "ESCALATE_CAPACITY_D256"

    return "OK"


# ============================================================================
# Persistent Actor Hot-Reload Tracker (Zero Cold-Boot Per Iteration)
# ============================================================================

@dataclasses.dataclass
class HotReloadState:
    version: int
    cvfc_path: str
    sha256: str
    curriculum_mix: Dict[str, Any] = dataclasses.field(default_factory=dict)
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class HotReloadTracker:
    """Lightweight atomic pointer reader checked by persistent actor workers before every new game."""

    def __init__(self, pointer_path: Path) -> None:
        self.pointer_path = Path(pointer_path)
        self.current_version: int = -1
        self.current_sha256: str = ""
        self.current_cvfc: Optional[Path] = None
        self.current_mix: Dict[str, Any] = {}
        self.reload_count: int = 0

    def check_and_reload(self) -> bool:
        """Atomically detect and adopt updated `.cvfc` without restarting the worker process."""
        if not self.pointer_path.exists():
            return False
        try:
            data = json.loads(self.pointer_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        ver = int(data.get("version", -1))
        sha = str(data.get("sha256", ""))
        cvfc_str = str(data.get("cvfc_path", ""))
        if not cvfc_str:
            return False
        if ver != self.current_version or sha != self.current_sha256 or str(self.current_cvfc or "") != cvfc_str:
            self.current_version = ver
            self.current_sha256 = sha
            self.current_cvfc = Path(cvfc_str)
            self.current_mix = dict(data.get("curriculum_mix", {}))
            self.reload_count += 1
            return True
        return False


def publish_hot_reload_pointer(
    work_dir: Path,
    *,
    source_cvfc: Path,
    version: int,
    curriculum_mix: Mapping[str, Any],
    sha256: Optional[str] = None,
) -> HotReloadState:
    """Atomically publish `latest.cvfc` + `latest.json` for zero-cold-boot actor workers."""
    hot_dir = work_dir / "hot_reload"
    hot_dir.mkdir(parents=True, exist_ok=True)
    latest_cvfc = hot_dir / "latest.cvfc"
    src = Path(source_cvfc)
    if src.is_file() and src.resolve() != latest_cvfc.resolve():
        copy_file_atomic(src, latest_cvfc)
        eff_cvfc = latest_cvfc
        eff_sha = sha256 or sha256_file_short(latest_cvfc)
    else:
        eff_cvfc = src
        eff_sha = sha256 or sha256_file_short(src)

    state = HotReloadState(
        version=int(version),
        cvfc_path=str(eff_cvfc),
        sha256=eff_sha,
        curriculum_mix=dict(curriculum_mix),
        updated_at=utc_now_iso(),
    )
    write_json_atomic(hot_dir / "latest.json", state.to_dict())
    return state


# ============================================================================
# Spot CPU Fleet & GPU Lease Manager (fc_lab_coord + Stockout Backfill)
# ============================================================================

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


def _default_vm_start(vm: VMNode) -> Tuple[bool, str, str]:
    """Start a GCP VM via gcloud and resolve its external IP. Returns (ok, ip, err)."""
    acct_args = _gcloud_auth_args()
    try:
        r = subprocess.run(
            ["gcloud", "compute", "instances", "start", vm.name, f"--zone={vm.zone}", *acct_args, "--quiet"],
            capture_output=True,
            text=True,
            timeout=GCLOUD_START_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return False, "", f"start_timeout({GCLOUD_START_TIMEOUT_SEC:.0f}s)"
    except Exception as exc:
        return False, "", f"{type(exc).__name__}: {exc}"
    if r.returncode != 0:
        return False, "", (r.stderr or r.stdout or "").strip()[:200]

    for _ in range(30):
        try:
            d = subprocess.run(
                [
                    "gcloud",
                    "compute",
                    "instances",
                    "describe",
                    vm.name,
                    f"--zone={vm.zone}",
                    *acct_args,
                    "--format=value(networkInterfaces[0].accessConfigs[0].natIP)",
                ],
                capture_output=True,
                text=True,
                timeout=GCLOUD_DESCRIBE_TIMEOUT_SEC,
            )
            ip = d.stdout.strip()
            if ip:
                return True, ip, ""
        except subprocess.TimeoutExpired:
            pass
        time.sleep(3)
    return False, "", "describe_ip_timeout"


def _default_vm_stop(vm: VMNode) -> bool:
    """Stop a GCP VM with explicit timeout and 1 retry."""
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "stop",
        vm.name,
        f"--zone={vm.zone}",
        *_gcloud_auth_args(),
        "--quiet",
    ]
    for attempt in range(2):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=GCLOUD_STOP_TIMEOUT_SEC)
            if r.returncode == 0:
                return True
        except Exception:
            pass
        if attempt == 0:
            time.sleep(2.0)
    return False


def build_burst_gpu_create_cmd(
    name: str,
    zone: str,
    *,
    machine_type: str = "g2-standard-16",
    accelerator: str = "type=nvidia-l4,count=1",
    image_family: str = "pytorch-latest-gpu",
    image_project: str = "deeplearning-platform-release",
    boot_disk_size_gb: int = 100,
    boot_disk_type: str = "pd-balanced",
    provisioning_model: str = "SPOT",
    labels: Optional[Mapping[str, str]] = None,
    extra_args: Sequence[str] = (),
) -> List[str]:
    """Build a safe disposable burst GPU `gcloud compute instances create` command.

    Always enforces:
      - `--instance-termination-action=DELETE` (preempted burst VMs self-delete; zero leaked disks)
      - `--boot-disk-auto-delete` (boot disk auto-deletes with the instance)
      - `--labels=civ5-managed=burst` (tag for burst lifecycle auditing/cleanup)
    """
    vm_name = str(name or "").strip()
    vm_zone = str(zone or "").strip()
    if not vm_name or not vm_zone:
        raise ValueError("Burst GPU VM name and zone must both be non-empty.")

    merged_labels: Dict[str, str] = {"civ5-managed": "burst"}
    if labels:
        for k, v in labels.items():
            ks = str(k).strip()
            vs = str(v).strip()
            if ks:
                merged_labels[ks] = vs
    merged_labels["civ5-managed"] = "burst"
    labels_arg = ",".join(f"{k}={merged_labels[k]}" for k in sorted(merged_labels.keys()))

    cmd: List[str] = [
        "gcloud",
        "compute",
        "instances",
        "create",
        vm_name,
        f"--zone={vm_zone}",
        *_gcloud_auth_args(),
        f"--machine-type={machine_type}",
        f"--provisioning-model={provisioning_model}",
        "--instance-termination-action=DELETE",
        "--boot-disk-auto-delete",
        f"--boot-disk-size={max(20, int(boot_disk_size_gb))}GB",
        f"--boot-disk-type={boot_disk_type}",
        f"--labels={labels_arg}",
    ]
    if accelerator:
        cmd.append(f"--accelerator={accelerator}")
        cmd.append("--maintenance-policy=TERMINATE")
    if image_family:
        cmd.append(f"--image-family={image_family}")
    if image_project:
        cmd.append(f"--image-project={image_project}")
    cmd.extend(str(a) for a in extra_args if str(a).strip())
    cmd.append("--quiet")
    return cmd


def create_burst_gpu_vm_claimed(
    name: str,
    zone: str,
    *,
    owner: str,
    claims_dir: Path = DEFAULT_CLAIMS_DIR,
    lease_ttl_sec: float = 1800.0,
    pid: Optional[int] = None,
    note: str = "",
    run_cmd_fn: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    timeout: float = GCLOUD_START_TIMEOUT_SEC,
    **create_kwargs: Any,
) -> Tuple[bool, str]:
    """Claim-before-create burst GPU launcher enforcing atomic lease + auto-delete flags.

    Acquires an `fc_lab_coord` lease BEFORE invoking `gcloud compute instances create`
    and releases the claim immediately if creation fails.
    """
    ok_claim = fc_lab_coord.claim_resource(
        claims_dir,
        name,
        owner=owner,
        ttl_sec=max(120.0, float(lease_ttl_sec)),
        pid=os.getpid() if pid is None else int(pid),
        note=note or f"burst_gpu:{owner}",
    )
    if not ok_claim:
        return False, f"claim_denied({name})"

    cmd = build_burst_gpu_create_cmd(name, zone, **create_kwargs)
    runner = run_cmd_fn or subprocess.run
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=float(timeout))
        if int(getattr(proc, "returncode", 1)) == 0:
            return True, ""
        err = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "").strip()[:240]
        fc_lab_coord.release_claim(claims_dir, name, owner=owner)
        return False, err or f"rc={getattr(proc, 'returncode', 1)}"
    except Exception as exc:
        fc_lab_coord.release_claim(claims_dir, name, owner=owner)
        return False, f"{type(exc).__name__}: {exc}"


def parse_cpu_vm_spec(
    spec: Union[int, str, Sequence[str]],
    fleet: Sequence[VMNode] = DEFAULT_CPU_FLEET,
) -> Tuple[int, List[VMNode]]:
    """Parse `--cpu-vms` as either a count (`'4'`) or comma-separated VM names."""
    by_name = {vm.name: vm for vm in fleet}
    if isinstance(spec, int):
        count = max(0, min(spec, len(fleet)))
        return count, list(fleet)
    if isinstance(spec, str):
        s = spec.strip()
        if not s:
            return 0, list(fleet)
        if s.isdigit():
            count = max(0, min(int(s), len(fleet)))
            return count, list(fleet)
        names = [p.strip() for p in s.split(",") if p.strip()]
    else:
        names = [str(p).strip() for p in spec if str(p).strip()]

    preferred: List[VMNode] = []
    seen = set()
    for raw in names:
        if ":" in raw:
            nm, zn = raw.split(":", 1)
            node = by_name.get(nm) or VMNode(nm, zn)
        else:
            node = by_name.get(raw) or VMNode(raw, "us-central1-a")
        if node.name not in seen:
            preferred.append(node)
            seen.add(node.name)
    # Append remaining fleet nodes as automatic backfill pool
    backfill = [vm for vm in fleet if vm.name not in seen]
    return len(preferred), preferred + backfill


def parse_gpu_vm_spec(spec: str) -> Optional[VMNode]:
    s = str(spec or "").strip()
    if not s or s.lower() in ("none", "local"):
        return None
    if ":" in s:
        name, zone = s.split(":", 1)
        base = DEFAULT_GPU_VMS.get(name)
        if base is not None:
            return dataclasses.replace(base, zone=zone)
        return VMNode(name=name, zone=zone, vcpus=12, threads_per_core=2, hourly_usd=DEFAULT_GPU_VM_HOURLY_USD, kind="gpu")
    if s in DEFAULT_GPU_VMS:
        return DEFAULT_GPU_VMS[s]
    return VMNode(name=s, zone="us-central1-a", vcpus=12, threads_per_core=2, hourly_usd=DEFAULT_GPU_VM_HOURLY_USD, kind="gpu")


VMStartFn = Callable[[VMNode], Tuple[bool, str, str]]
VMStopFn = Callable[[VMNode], bool]


class SpotFleetManager:
    """Manages atomic `fc_lab_coord` leases, Spot stockout backfill, and unconditional VM teardown."""

    def __init__(
        self,
        *,
        owner: str,
        claims_dir: Path = DEFAULT_CLAIMS_DIR,
        lease_ttl_sec: float = 1800.0,
        pid: Optional[int] = None,
        vm_start_fn: Optional[VMStartFn] = None,
        vm_stop_fn: Optional[VMStopFn] = None,
        dry_run: bool = False,
    ) -> None:
        self.owner = owner
        self.claims_dir = Path(claims_dir)
        self.lease_ttl_sec = max(120.0, float(lease_ttl_sec))
        self.pid = os.getpid() if pid is None else int(pid)
        self.vm_start_fn: VMStartFn = vm_start_fn or _default_vm_start
        self.vm_stop_fn: VMStopFn = vm_stop_fn or _default_vm_stop
        self.dry_run = bool(dry_run)

        self.active_cpu_vms: Dict[str, Dict[str, Any]] = {}
        self.active_gpu_vm: Optional[Dict[str, Any]] = None
        self.claimed_nodes: Dict[str, VMNode] = {}
        self.started_nodes: Dict[str, VMNode] = {}
        self.stocked_out: List[str] = []
        self.stopped_vms: List[str] = []
        self.released_claims: List[str] = []

    def acquire_and_start_cpu_fleet(
        self,
        desired_count: int,
        candidate_pool: Sequence[VMNode],
        *,
        note: str = "",
    ) -> List[Dict[str, Any]]:
        """Claim and boot `desired_count` Spot CPU VMs, automatically backfilling stockouts."""
        if desired_count <= 0:
            return []
        for vm in candidate_pool:
            if len(self.active_cpu_vms) >= desired_count:
                break
            if vm.name in self.active_cpu_vms:
                continue
            ok_claim = fc_lab_coord.claim_resource(
                self.claims_dir,
                vm.name,
                owner=self.owner,
                ttl_sec=self.lease_ttl_sec,
                pid=self.pid,
                note=note or f"online_rl_cpu:{self.owner}",
            )
            if not ok_claim:
                continue
            self.claimed_nodes[vm.name] = vm

            if self.dry_run:
                info = {
                    "node": vm,
                    "name": vm.name,
                    "zone": vm.zone,
                    "ip": "127.0.0.1",
                    "worker_cap": vm.physical_cores,
                    "started_ts": time.time(),
                }
                self.active_cpu_vms[vm.name] = info
                self.started_nodes[vm.name] = vm
                continue

            ok_start, ip, err = self.vm_start_fn(vm)
            if not ok_start:
                self.stocked_out.append(f"{vm.name}:{err or 'stockout'}")
                fc_lab_coord.release_claim(self.claims_dir, vm.name, owner=self.owner)
                self.claimed_nodes.pop(vm.name, None)
                continue

            self.started_nodes[vm.name] = vm
            info = {
                "node": vm,
                "name": vm.name,
                "zone": vm.zone,
                "ip": ip,
                "worker_cap": vm.physical_cores,
                "started_ts": time.time(),
            }
            self.active_cpu_vms[vm.name] = info

        return list(self.active_cpu_vms.values())

    def acquire_and_start_gpu(self, gpu_vm: Optional[VMNode], *, note: str = "") -> Optional[Dict[str, Any]]:
        """Claim and boot the lineage's warm GPU learner VM."""
        if gpu_vm is None:
            return None
        ok_claim = fc_lab_coord.claim_resource(
            self.claims_dir,
            gpu_vm.name,
            owner=self.owner,
            ttl_sec=self.lease_ttl_sec,
            pid=self.pid,
            note=note or f"online_rl_gpu:{self.owner}",
        )
        if not ok_claim:
            raise RuntimeError(f"GPU VM {gpu_vm.name!r} is already claimed by another track.")
        self.claimed_nodes[gpu_vm.name] = gpu_vm

        if self.dry_run:
            self.started_nodes[gpu_vm.name] = gpu_vm
            self.active_gpu_vm = {
                "node": gpu_vm,
                "name": gpu_vm.name,
                "zone": gpu_vm.zone,
                "ip": "127.0.0.1",
                "started_ts": time.time(),
            }
            return self.active_gpu_vm

        ok_start, ip, err = self.vm_start_fn(gpu_vm)
        if not ok_start:
            fc_lab_coord.release_claim(self.claims_dir, gpu_vm.name, owner=self.owner)
            self.claimed_nodes.pop(gpu_vm.name, None)
            raise RuntimeError(f"Failed to start GPU VM {gpu_vm.name} ({gpu_vm.zone}): {err}")

        self.started_nodes[gpu_vm.name] = gpu_vm
        self.active_gpu_vm = {
            "node": gpu_vm,
            "name": gpu_vm.name,
            "zone": gpu_vm.zone,
            "ip": ip,
            "started_ts": time.time(),
        }
        return self.active_gpu_vm

    def renew_all_leases(self) -> List[str]:
        """Renew every active CPU & GPU lease owned by this lineage."""
        renewed: List[str] = []
        for name in list(self.claimed_nodes.keys()):
            ok = fc_lab_coord.renew_claim(
                self.claims_dir,
                name,
                owner=self.owner,
                ttl_sec=self.lease_ttl_sec,
            )
            if ok:
                renewed.append(name)
        return renewed

    def hourly_burn_rate_usd(self) -> float:
        rate = sum(info["node"].hourly_usd for info in self.active_cpu_vms.values())
        if self.active_gpu_vm is not None:
            rate += self.active_gpu_vm["node"].hourly_usd
        return rate

    def stop_and_release_all(self) -> Dict[str, Any]:
        """Unconditionally stop all started VMs and release all owned `fc_lab_coord` leases."""
        stop_errors: List[str] = []
        nodes_to_stop = list(self.started_nodes.values())
        if nodes_to_stop and not self.dry_run:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(GCLOUD_TEARDOWN_MAX_WORKERS, len(nodes_to_stop))
            ) as ex:
                fut_map = {ex.submit(self.vm_stop_fn, vm): vm for vm in nodes_to_stop}
                for fut, vm in fut_map.items():
                    try:
                        ok = bool(fut.result())
                        if ok:
                            self.stopped_vms.append(vm.name)
                        else:
                            stop_errors.append(f"{vm.name}:stop_returned_false")
                    except Exception as exc:
                        stop_errors.append(f"{vm.name}:{type(exc).__name__}:{exc}")
        elif nodes_to_stop and self.dry_run:
            for vm in nodes_to_stop:
                self.stopped_vms.append(vm.name)

        self.started_nodes.clear()
        self.active_cpu_vms.clear()
        self.active_gpu_vm = None

        for name in list(self.claimed_nodes.keys()):
            try:
                if fc_lab_coord.release_claim(self.claims_dir, name, owner=self.owner):
                    self.released_claims.append(name)
            except Exception as exc:
                stop_errors.append(f"release:{name}:{exc}")
            finally:
                self.claimed_nodes.pop(name, None)

        return {
            "stopped_vms": list(self.stopped_vms),
            "released_claims": list(self.released_claims),
            "errors": stop_errors,
        }


# ============================================================================
# GPU Learner Command Builder & Lazy Local PyTorch Helper
# ============================================================================

def build_fast_gpu_triage_command(
    *,
    init_cvfc: Path,
    anchor_cvfc: Path,
    rl_batch: str,
    out_dir: Path,
    sub12_kl_mult: float = 4.0,
    preset: str = "fast_8",
    top_k: int = 1,
    python_exe: str = "python3",
    script_path: str = "/home/guido/civ/scripts/fc_gpu_batch_triage.py",
) -> List[str]:
    """Build warm single-process GPU batch triage command (`--fast-single-process --anchor-mode moving_prev`)."""
    return [
        python_exe,
        script_path,
        "--fast-single-process",
        "--anchor-mode",
        "moving_prev",
        "--init-cvfc",
        str(init_cvfc),
        "--ref-cvfc",
        str(anchor_cvfc),
        "--prev-cvfc",
        str(anchor_cvfc),
        "--rl-batch",
        str(rl_batch),
        "--out-dir",
        str(out_dir),
        "--preset",
        str(preset),
        "--top-k",
        str(int(top_k)),
        "--sub12-kl-mult",
        f"{float(sub12_kl_mult):.6g}",
    ]


def build_gpu_learner_command(
    *,
    init_cvfc: Path,
    anchor_cvfc: Path,
    rl_batch: str,
    out_cvfc: Path,
    metrics_json: Path,
    target_kl: float = 0.025,
    sub12_kl_mult: float = 4.0,
    gamma: float = 0.9985,
    lr: float = 2e-5,
    epochs: int = 3,
    mode: str = "curriculum_ladder",
    python_exe: str = sys.executable,
    script_path: Optional[str] = None,
) -> List[str]:
    """Build moving-anchor online RL update command (`anchor = pi_{k-1}`)."""
    ent_coef = 0.008 if mode == "bold_escape" else 0.005
    return [
        python_exe,
        script_path or str(SCRIPTS_DIR / "fc_real_bnw_rl.py"),
        "train",
        "--init-cvfc",
        str(init_cvfc),
        "--ref-cvfc",
        str(anchor_cvfc),
        "--rl-batch",
        str(rl_batch),
        "--loss",
        "cispo",
        "--adaptive-kl",
        "--target-kl",
        f"{float(target_kl):.6g}",
        "--sub12-kl-mult",
        f"{float(sub12_kl_mult):.6g}",
        "--gamma-turn",
        f"{float(gamma):.6g}",
        "--ema-kl-coef",
        "0.25",
        "--use-behavior-logp",
        "--epochs",
        str(int(epochs)),
        "--lr",
        f"{float(lr):.6g}",
        "--ent-coef",
        f"{ent_coef:.6g}",
        "--out-cvfc",
        str(out_cvfc),
        "--metrics-json",
        str(metrics_json),
    ]


def build_learner_env(
    *,
    sub12_kl_mult: float = 4.0,
    gamma: float = 0.9985,
    target_kl: float = 0.025,
    lineage_id: str = "",
    iteration: int = 0,
) -> Dict[str, str]:
    """Environment contract carrying moving-anchor & SUB-12 KL lock hyperparams."""
    return {
        "CIV5_SUB12_KL_MULT": f"{float(sub12_kl_mult):.6g}",
        "CIV5_GAMMA_TURN": f"{float(gamma):.6g}",
        "CIV5_TARGET_KL": f"{float(target_kl):.6g}",
        "CIV5_ONLINE_LINEAGE_ID": str(lineage_id),
        "CIV5_ONLINE_ITERATION": str(int(iteration)),
    }


def build_remote_actor_daemon_command(
    *,
    binary: str,
    hot_reload_dir: str,
    out_dir: str,
    worker_cap: int,
    mode: str,
    lineage_id: str,
    db_path: str = DEFAULT_DB,
    lua_path: str = DEFAULT_LUA,
    mix_spec_json: Optional[str] = None,
) -> str:
    """Build shell command launching persistent physical-core-capped hot-reload actor loop on a Spot VM."""
    mix_env = f"CIV5_MIX_SPEC_JSON={shlex.quote(mix_spec_json)} " if mix_spec_json else ""
    return (
        f"mkdir -p {shlex.quote(hot_reload_dir)} {shlex.quote(out_dir)} && "
        f"CIV5_FC_BINARY={shlex.quote(binary)} "
        f"CIV5_FC_DB={shlex.quote(db_path)} "
        f"CIV5_FC_LUA={shlex.quote(lua_path)} "
        f"CIV5_ACTOR_WORKERS={int(worker_cap)} "
        f"CIV5_HOT_RELOAD_DIR={shlex.quote(hot_reload_dir)} "
        f"CIV5_ONLINE_MODE={shlex.quote(mode)} "
        f"CIV5_ONLINE_LINEAGE={shlex.quote(lineage_id)} "
        f"{mix_env}"
        f"OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        f"python3 -u /home/guido/civ/scripts/run_fc_rl_production.py --mode actor "
        f"--workers {int(worker_cap)} --binary {shlex.quote(binary)}"
    )


def run_local_gpu_learner_step(
    *,
    init_cvfc: Path,
    anchor_cvfc: Path,
    out_cvfc: Path,
    target_kl: float = 0.025,
    sub12_kl_mult: float = 4.0,
    gamma: float = 0.9985,
) -> Dict[str, Any]:
    """Lazily import PyTorch ONLY when running an in-process local GPU learner step."""
    import torch  # noqa: PLC0415  (intentional lazy import; zero-torch at module import!)

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    return {
        "device": dev,
        "torch_version": getattr(torch, "__version__", "unknown"),
        "init_cvfc": str(init_cvfc),
        "anchor_cvfc": str(anchor_cvfc),
        "out_cvfc": str(out_cvfc),
        "target_kl": float(target_kl),
        "sub12_kl_mult": float(sub12_kl_mult),
        "gamma": float(gamma),
    }


# ============================================================================
# Continuous Async Online RL Engine (`OnlineRLLineage`)
# ============================================================================

@dataclasses.dataclass
class OnlineRLConfig:
    lineage_id: str = "lineage_01"
    mode: str = "curriculum_ladder"
    cpu_vms: str = "4"
    gpu_vm: str = "civ5-rl-learner"
    binary: str = DEFAULT_BINARY
    init_cvfc: str = ""
    baseline_id: str = DEFAULT_BASELINE_ID
    update_interval_sec: float = 360.0
    min_decisions_per_update: int = 250_000
    outer_gate_every: int = 15
    vgs_every: int = 10
    target_kl: float = 0.025
    sub12_kl_mult: float = 4.0
    gamma: float = 0.9985
    total_budget_usd: float = DEFAULT_TOTAL_BUDGET_USD
    budget_reserve_usd: float = DEFAULT_BUDGET_RESERVE_USD
    lease_ttl_sec: float = 1800.0
    claims_dir: Path = DEFAULT_CLAIMS_DIR
    queue_path: Path = DEFAULT_QUEUE_PATH
    ledger_path: Path = DEFAULT_LEDGER_PATH
    budget_state_path: Optional[Path] = None
    halt_lock_path: Optional[Path] = None
    work_dir: Optional[Path] = None
    max_iterations: int = 0
    dry_run: bool = False
    sci_jump_threshold: float = 35.0
    wr_jump_pp_threshold: float = 10.0
    max_consecutive_rollbacks: int = DEFAULT_MAX_CONSECUTIVE_ROLLBACKS
    trainer_backend: str = "fast_single_process"  # "fast_single_process" | "real_bnw_rl"
    remote_work_root: str = "/home/guido/civ5-work/online_rl"
    remote_repo_dir: str = "/home/guido/civ"
    keep_last_batches: int = 0

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Invalid mode {self.mode!r}; expected one of {VALID_MODES}")
        if self.trainer_backend not in VALID_TRAINER_BACKENDS:
            raise ValueError(
                f"Invalid trainer_backend {self.trainer_backend!r}; expected one of {VALID_TRAINER_BACKENDS}"
            )
        self.claims_dir = Path(self.claims_dir)
        self.queue_path = Path(self.queue_path)
        self.ledger_path = Path(self.ledger_path)
        if self.budget_state_path is not None:
            self.budget_state_path = Path(self.budget_state_path)
        if self.halt_lock_path is not None:
            self.halt_lock_path = Path(self.halt_lock_path)
        if self.work_dir is None:
            self.work_dir = DEFAULT_WORK_ROOT / self.lineage_id
        else:
            self.work_dir = Path(self.work_dir)
        self.max_consecutive_rollbacks = max(1, int(self.max_consecutive_rollbacks))
        self.keep_last_batches = max(0, int(self.keep_last_batches))


# Injectable hooks for clean production wiring AND deterministic unit testing
CollectBatchFn = Callable[[int, Path, CurriculumMix], OnlineTelemetry]
TrainStepFn = Callable[[int, Path, Path, Path, OnlineTelemetry, OnlineRLConfig], Tuple[Path, OnlineTelemetry]]
FrontierVGSFn = Callable[[int, Path, OnlineRLConfig], Dict[str, Any]]
RunCmdFn = Callable[..., subprocess.CompletedProcess]


def _parse_last_json_object(text: str) -> Dict[str, Any]:
    """Extract the last valid JSON dict from stdout (handles log lines before JSON payload)."""
    s = (text or "").strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for line in reversed(s.splitlines()):
        cand = line.strip()
        if not cand.startswith("{"):
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return {}


class OnlineRLLineage:
    """Orchestrates one continuous async online RL lineage with moving anchor & hard safety."""

    def __init__(
        self,
        config: OnlineRLConfig,
        *,
        fleet: Optional[SpotFleetManager] = None,
        curriculum: Optional[CurriculumScheduler] = None,
        thresholds: KillSwitchThresholds = KillSwitchThresholds(),
        collect_batch_fn: Optional[CollectBatchFn] = None,
        train_step_fn: Optional[TrainStepFn] = None,
        vgs_fn: Optional[FrontierVGSFn] = None,
        run_cmd_fn: Optional[RunCmdFn] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.work_dir = Path(config.work_dir)  # type: ignore[arg-type]
        self.checkpoints_dir = self.work_dir / "checkpoints"
        self.manifest_path = self.work_dir / "manifest.json"
        self.iterations_log_path = self.work_dir / "iterations.jsonl"
        self.alerts_log_path = self.work_dir / "alerts.jsonl"
        self.thresholds = thresholds

        self.owner = f"online_rl:{config.lineage_id}"
        self.fleet = fleet or SpotFleetManager(
            owner=self.owner,
            claims_dir=config.claims_dir,
            lease_ttl_sec=config.lease_ttl_sec,
            dry_run=config.dry_run,
        )
        self.curriculum = curriculum or CurriculumScheduler()
        self.collect_batch_fn = collect_batch_fn
        self.train_step_fn = train_step_fn
        self.vgs_fn = vgs_fn
        self.run_cmd_fn: RunCmdFn = run_cmd_fn or subprocess.run
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn

        self.stop_event = threading.Event()

        # Core moving-anchor lineage state
        init_path = Path(config.init_cvfc) if config.init_cvfc else (self.checkpoints_dir / "pi_0000.cvfc")
        self.init_cvfc: Path = init_path
        self.current_cvfc: Path = init_path
        self.anchor_cvfc: Path = init_path  # Moving anchor pi_{k-1} for next update
        self.prev_cvfc: Optional[Path] = None

        self.iteration: int = 0
        self.accepted_steps: int = 0
        self.rollbacks: int = 0
        self.consecutive_rollbacks: int = 0
        self.last_vgs_iteration: int = 0
        self.last_gate_iteration: int = 0
        self.baseline_t200_sci: Optional[float] = None
        self.baseline_wr: Optional[float] = None
        self.baseline_bankrupt_turns: Optional[float] = None
        self.baseline_prince_wr: Optional[float] = None
        self.baseline_archipelago_wr: Optional[float] = None

        self.session_spend_usd: float = 0.0
        self._last_spend_clock: Optional[float] = None
        self.status: str = "initialized"
        self.halt_reason: str = ""
        self.engine_sha256: str = sha256_file_short(Path(config.binary)) or "v24_unverified"
        self.history: List[Dict[str, Any]] = []
        self.vgs_runs: List[Dict[str, Any]] = []
        self.outer_gates_enqueued: List[Dict[str, Any]] = []
        self.outer_gate_results: List[Dict[str, Any]] = []
        self.val_losses: List[float] = []
        self.escalation_alerts: List[Dict[str, Any]] = []
        self.league_pool: List[str] = [str(init_path)]

    def _accrue_session_spend(self) -> float:
        now = self.clock_fn()
        if self._last_spend_clock is not None:
            dt_hr = max(0.0, (now - self._last_spend_clock) / 3600.0)
            self.session_spend_usd += dt_hr * self.fleet.hourly_burn_rate_usd()
        self._last_spend_clock = now
        return self.session_spend_usd

    def _log_escalation_alert(self, kind: str, message: str, details: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        alert = {
            "ts": utc_now_iso(),
            "lineage_id": self.config.lineage_id,
            "iteration": self.iteration,
            "kind": kind,
            "message": message,
            "details": dict(details or {}),
        }
        self.escalation_alerts.append(alert)
        append_jsonl(self.alerts_log_path, alert)
        print(f"[ESCALATION:{self.config.lineage_id}] {kind}: {message}", flush=True)
        return alert

    def build_manifest(self) -> Dict[str, Any]:
        val_loss_slope = _compute_linear_slope(self.val_losses[-10:]) if len(self.val_losses) >= 2 else None
        return {
            "lineage_id": self.config.lineage_id,
            "mode": self.config.mode,
            "status": self.status,
            "halt_reason": self.halt_reason,
            "iteration": self.iteration,
            "accepted_steps": self.accepted_steps,
            "accepted_updates": self.accepted_steps,
            "rollbacks": self.rollbacks,
            "consecutive_rollbacks": self.consecutive_rollbacks,
            "max_consecutive_rollbacks": self.config.max_consecutive_rollbacks,
            "init_cvfc": str(self.init_cvfc),
            "current_cvfc": str(self.current_cvfc),
            "current_sha256": sha256_file_short(self.current_cvfc),
            "anchor_cvfc": str(self.anchor_cvfc),
            "anchor_sha256": sha256_file_short(self.anchor_cvfc),
            "prev_cvfc": str(self.prev_cvfc) if self.prev_cvfc is not None else None,
            "engine_binary": self.config.binary,
            "engine_sha256": self.engine_sha256,
            "baseline_id": self.config.baseline_id,
            "queue_path": str(self.config.queue_path),
            "hyperparams": {
                "target_kl": self.config.target_kl,
                "sub12_kl_mult": self.config.sub12_kl_mult,
                "gamma": self.config.gamma,
                "update_interval_sec": self.config.update_interval_sec,
                "min_decisions_per_update": self.config.min_decisions_per_update,
                "outer_gate_every": self.config.outer_gate_every,
                "vgs_every": self.config.vgs_every,
                "trainer_backend": self.config.trainer_backend,
                "keep_last_batches": self.config.keep_last_batches,
            },
            "curriculum": self.curriculum.current_mix().to_dict(),
            "curriculum_mix_spec_json": self.curriculum.to_mix_spec_json(),
            "curriculum_state": self.curriculum.to_state_dict(),
            "last_vgs_iteration": self.last_vgs_iteration,
            "last_gate_iteration": self.last_gate_iteration,
            "baseline_t200_sci": self.baseline_t200_sci,
            "baseline_wr": self.baseline_wr,
            "baseline_prince_wr": self.baseline_prince_wr,
            "baseline_archipelago_wr": self.baseline_archipelago_wr,
            "val_losses": list(self.val_losses[-20:]),
            "val_loss_slope": val_loss_slope,
            "session_spend_usd": round(self.session_spend_usd, 4),
            "active_cpu_vms": [
                {"name": v["name"], "zone": v["zone"], "worker_cap": v["worker_cap"]}
                for v in self.fleet.active_cpu_vms.values()
            ],
            "active_gpu_vm": (
                {"name": self.fleet.active_gpu_vm["name"], "zone": self.fleet.active_gpu_vm["zone"]}
                if self.fleet.active_gpu_vm
                else None
            ),
            "outer_gates_enqueued": len(self.outer_gates_enqueued),
            "outer_gate_results": list(self.outer_gate_results[-20:]),
            "vgs_runs": len(self.vgs_runs),
            "escalation_alerts": list(self.escalation_alerts[-20:]),
            "league_pool": list(self.league_pool[-16:]),
            "history": self.history[-50:],
            "updated_at": utc_now_iso(),
        }

    def save_manifest_atomic(self) -> Dict[str, Any]:
        payload = self.build_manifest()
        write_json_atomic(self.manifest_path, payload)
        return payload

    def _publish_hot_reload(self) -> HotReloadState:
        return publish_hot_reload_pointer(
            self.work_dir,
            source_cvfc=self.current_cvfc,
            version=self.accepted_steps,
            curriculum_mix=self.curriculum.current_mix().to_dict(),
        )

    def _default_collect_batch(
        self,
        iteration: int,
        current_cvfc: Path,
        mix: CurriculumMix,
    ) -> OnlineTelemetry:
        if self.config.dry_run:
            return OnlineTelemetry(
                decisions=self.config.min_decisions_per_update,
                games_completed=64,
                cp_leak=0,
                dow_rate=0.02,
                bankrupt_turns_delta=0.0,
                t100_cities=4.2,
                val_max_sub_kl=0.03,
                cum_kl_from_pi0=min(0.15, 0.005 * iteration),
                policy_entropy=0.85,
                prince_wr_drop_pp=0.0,
                archipelago_wr_ratio=1.0,
                rolling_t200_sci=85.0 + iteration * 2.0,
                rolling_wr=min(0.95, 0.50 + iteration * 0.01),
                prince_wr=min(0.95, 0.55 + iteration * 0.03),
                king_wr=min(0.90, 0.10 + iteration * 0.02),
                emperor_wr=min(0.80, 0.05 + iteration * 0.01),
            )

        if not self.fleet.active_cpu_vms:
            raise RuntimeError("No active CPU actor VMs available for live batch collection.")

        mix_spec_json = mix.to_mix_spec_json()
        remote_dir = f"{self.config.remote_work_root}/{self.config.lineage_id}/iter_{iteration:04d}"
        vm_records: List[Dict[str, Any]] = []
        errors: List[str] = []

        for vm_name, info in self.fleet.active_cpu_vms.items():
            ip = str(info.get("ip", "")).strip()
            worker_cap = int(info.get("worker_cap", 48))
            if not ip:
                errors.append(f"{vm_name}:missing_ip")
                continue
            remote_cmd = (
                f"mkdir -p {shlex.quote(remote_dir)} && "
                f"CIV5_FC_BINARY={shlex.quote(self.config.binary)} "
                f"CIV5_ACTOR_WORKERS={worker_cap} "
                f"CIV5_MIX_SPEC_JSON={shlex.quote(mix_spec_json)} "
                f"CIV5_CUR_CVFC={shlex.quote(str(current_cvfc))} "
                f"CIV5_ONLINE_LINEAGE={shlex.quote(self.config.lineage_id)} "
                f"CIV5_ONLINE_ITER={int(iteration)} "
                f"OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
                f"python3 -u {shlex.quote(self.config.remote_repo_dir)}/scripts/run_fc_rl_production.py "
                f"--mode collect-batch --workers {worker_cap} "
                f"--binary {shlex.quote(self.config.binary)} "
                f"--out-dir {shlex.quote(remote_dir)} "
                f"--mix-spec-json {shlex.quote(mix_spec_json)}"
            )
            ssh_cmd = [*_ssh_base(ip), remote_cmd]
            try:
                proc = self.run_cmd_fn(
                    ssh_cmd,
                    capture_output=True,
                    text=True,
                    timeout=SSH_COLLECT_TIMEOUT_SEC,
                )
            except subprocess.TimeoutExpired:
                errors.append(f"{vm_name}:ssh_collect_timeout({SSH_COLLECT_TIMEOUT_SEC:.0f}s)")
                continue
            except Exception as exc:
                errors.append(f"{vm_name}:{type(exc).__name__}:{exc}")
                continue
            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout or "").strip()[:200]
                errors.append(f"{vm_name}:rc={proc.returncode}:{err_tail}")
                continue
            parsed = _parse_last_json_object(proc.stdout)
            if parsed:
                parsed.setdefault("vm_name", vm_name)
                if parsed.get("rl_batch") and parsed.get("local_shard_path"):
                    cleanup_remote_actor_batch(
                        ip,
                        str(parsed["rl_batch"]),
                        Path(str(parsed["local_shard_path"])),
                        run_cmd_fn=self.run_cmd_fn,
                    )
                vm_records.append(parsed)
            else:
                errors.append(f"{vm_name}:empty_or_non_json_telemetry")

        if not vm_records:
            raise RuntimeError(
                f"Live batch collection failed across all CPU VMs ({len(errors)} errors): {'; '.join(errors[:4])}"
            )

        local_shards = [
            Path(str(r["local_shard_path"]))
            for r in vm_records
            if r.get("local_shard_path")
        ]
        controller_iter_batch = self.work_dir / f"iter_{iteration:04d}" / "batch.npz"
        if local_shards and controller_iter_batch.is_file():
            cleanup_merged_controller_shards(controller_iter_batch, local_shards)

        def _weighted_mean(key: str, default: Optional[float] = None) -> Optional[float]:
            num = 0.0
            den = 0.0
            for rec in vm_records:
                val = rec.get(key)
                if val is None:
                    continue
                try:
                    fv = float(val)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fv):
                    return fv
                w = max(1.0, float(rec.get("games_completed", rec.get("decisions", 1)) or 1.0))
                num += fv * w
                den += w
            return (num / den) if den > 0.0 else default

        total_decisions = sum(int(r.get("decisions", 0) or 0) for r in vm_records)
        total_games = sum(int(r.get("games_completed", 0) or 0) for r in vm_records)
        max_cp_leak = max(int(r.get("cp_leak", 0) or 0) for r in vm_records)
        rl_batches = [str(r["rl_batch"]) for r in vm_records if r.get("rl_batch")]

        return OnlineTelemetry(
            decisions=total_decisions,
            games_completed=total_games,
            cp_leak=max_cp_leak,
            dow_rate=float(_weighted_mean("dow_rate", 0.0) or 0.0),
            bankrupt_turns_delta=float(_weighted_mean("bankrupt_turns_delta", 0.0) or 0.0),
            t100_cities=float(_weighted_mean("t100_cities", 4.0) or 4.0),
            val_max_sub_kl=float(_weighted_mean("val_max_sub_kl", 0.0) or 0.0),
            cum_kl_from_pi0=_weighted_mean("cum_kl_from_pi0"),
            policy_entropy=_weighted_mean("policy_entropy"),
            prince_wr_drop_pp=_weighted_mean("prince_wr_drop_pp"),
            archipelago_wr_ratio=_weighted_mean("archipelago_wr_ratio"),
            rolling_t200_sci=_weighted_mean("rolling_t200_sci"),
            rolling_wr=_weighted_mean("rolling_wr"),
            prince_wr=_weighted_mean("prince_wr"),
            king_wr=_weighted_mean("king_wr"),
            emperor_wr=_weighted_mean("emperor_wr"),
            deity_wr=_weighted_mean("deity_wr"),
            archipelago_wr=_weighted_mean("archipelago_wr"),
            bankrupt_turns=_weighted_mean("bankrupt_turns"),
            extra={
                "rl_batches": rl_batches,
                "rl_batch": ",".join(rl_batches),
                "vm_count": len(vm_records),
                "errors": errors,
                "mix_spec_json": mix_spec_json,
            },
        )

    def _default_train_step(
        self,
        iteration: int,
        init_cvfc: Path,
        anchor_cvfc: Path,
        out_cvfc: Path,
        telemetry: OnlineTelemetry,
        config: OnlineRLConfig,
    ) -> Tuple[Path, OnlineTelemetry]:
        if config.dry_run:
            out_cvfc.parent.mkdir(parents=True, exist_ok=True)
            content = (
                f"CVFC_DRYRUN lineage={config.lineage_id} iter={iteration} "
                f"init={init_cvfc.name} anchor={anchor_cvfc.name} "
                f"kl={config.target_kl} sub12={config.sub12_kl_mult} gamma={config.gamma}\n"
            ).encode("utf-8")
            tmp_path = out_cvfc.with_suffix(".cvfc.tmp")
            tmp_path.write_bytes(content)
            os.replace(str(tmp_path), str(out_cvfc))
            return out_cvfc, telemetry

        if self.fleet.active_gpu_vm is None:
            raise RuntimeError("No active GPU VM claimed for live train step.")
        gpu_ip = str(self.fleet.active_gpu_vm.get("ip", "")).strip()
        gpu_name = str(self.fleet.active_gpu_vm.get("name", config.gpu_vm))
        if not gpu_ip:
            raise RuntimeError(f"Active GPU VM {gpu_name!r} has no IP address for SSH dispatch.")

        rl_batch = str(
            telemetry.extra.get("rl_batch")
            or ",".join(telemetry.extra.get("rl_batches", []))
            or f"{config.remote_work_root}/{config.lineage_id}/iter_{iteration:04d}/batch.npz"
        )
        remote_iter_dir = Path(f"{config.remote_work_root}/{config.lineage_id}/train_iter_{iteration:04d}")
        remote_metrics = remote_iter_dir / "metrics.json"
        remote_out_cvfc = remote_iter_dir / out_cvfc.name

        if config.trainer_backend == "fast_single_process":
            train_argv = build_fast_gpu_triage_command(
                init_cvfc=init_cvfc,
                anchor_cvfc=anchor_cvfc,
                rl_batch=rl_batch,
                out_dir=remote_iter_dir,
                sub12_kl_mult=config.sub12_kl_mult,
                python_exe="python3",
                script_path=f"{config.remote_repo_dir}/scripts/fc_gpu_batch_triage.py",
            )
        else:
            train_argv = build_gpu_learner_command(
                init_cvfc=init_cvfc,
                anchor_cvfc=anchor_cvfc,
                rl_batch=rl_batch,
                out_cvfc=remote_out_cvfc,
                metrics_json=remote_metrics,
                target_kl=config.target_kl,
                sub12_kl_mult=config.sub12_kl_mult,
                gamma=config.gamma,
                mode=config.mode,
                python_exe="python3",
                script_path=f"{config.remote_repo_dir}/scripts/fc_real_bnw_rl.py",
            )

        env_vars = build_learner_env(
            sub12_kl_mult=config.sub12_kl_mult,
            gamma=config.gamma,
            target_kl=config.target_kl,
            lineage_id=config.lineage_id,
            iteration=iteration,
        )
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_vars.items())
        remote_cmd = (
            f"mkdir -p {shlex.quote(str(remote_iter_dir))} && "
            f"{env_prefix} " + " ".join(shlex.quote(arg) for arg in train_argv)
        )
        ssh_cmd = [*_ssh_base(gpu_ip), remote_cmd]
        try:
            proc = self.run_cmd_fn(
                ssh_cmd,
                capture_output=True,
                text=True,
                timeout=SSH_TRAIN_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"GPU train step timed out on {gpu_name} after {SSH_TRAIN_TIMEOUT_SEC:.0f}s"
            ) from exc

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[:300]
            raise RuntimeError(
                f"GPU train step failed on {gpu_name} (rc={proc.returncode}): {err_tail}"
            )

        parsed = _parse_last_json_object(proc.stdout)
        produced = Path(str(parsed.get("out_cvfc") or parsed.get("top_cvfc") or out_cvfc))
        remote_gpu_batches: List[str] = [str(remote_iter_dir / "batch.npz")]
        for tok in rl_batch.split(","):
            t = tok.strip()
            if t and t not in remote_gpu_batches:
                remote_gpu_batches.append(t)
        post_train_cleanup = cleanup_post_train_batches(
            produced,
            gpu_ip=gpu_ip,
            remote_gpu_batch_paths=remote_gpu_batches,
            controller_batch_path=self.work_dir / f"iter_{iteration:04d}" / "batch.npz",
            controller_work_dir=self.work_dir,
            keep_last_batches=config.keep_last_batches,
            run_cmd_fn=self.run_cmd_fn,
        )
        updated_fields: Dict[str, Any] = {}
        for k in (
            "val_max_sub_kl",
            "cum_kl_from_pi0",
            "policy_entropy",
            "val_loss",
            "prince_wr_drop_pp",
            "archipelago_wr_ratio",
        ):
            if k in parsed and parsed[k] is not None:
                updated_fields[k] = float(parsed[k])
        merged_extra = dict(telemetry.extra)
        merged_extra["train_backend"] = config.trainer_backend
        merged_extra["gpu_vm"] = gpu_name
        merged_extra["train_metrics"] = parsed
        merged_extra["post_train_cleanup"] = post_train_cleanup
        updated_fields["extra"] = merged_extra
        post_tel = dataclasses.replace(telemetry, **updated_fields)
        return produced, post_tel

    def _default_frontier_vgs(
        self,
        iteration: int,
        frontier_cvfc: Path,
        config: OnlineRLConfig,
    ) -> Dict[str, Any]:
        out_json = self.work_dir / "vgs" / f"vgs_iter_{iteration:04d}.json"
        traj_path = self.work_dir / "vgs" / f"frontier_iter_{iteration:04d}.fct1.gz"
        cmd = build_frontier_vgs_command(
            frontier_cvfc,
            trajectory_input=traj_path,
            out_json=out_json,
            allow_frozen_arm_d=(self.accepted_steps == 0),
        )
        rec: Dict[str, Any] = {
            "iteration": iteration,
            "frontier_cvfc": str(frontier_cvfc),
            "command": cmd,
            "out_json": str(out_json),
            "dry_run": config.dry_run,
            "ts": utc_now_iso(),
        }
        if config.dry_run:
            rec["ok"] = True
            return rec

        out_json.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = self.run_cmd_fn(
                cmd,
                capture_output=True,
                text=True,
                timeout=VGS_TIMEOUT_SEC,
            )
            rec["returncode"] = int(proc.returncode)
            rec["ok"] = proc.returncode == 0
            rec["stdout_tail"] = (proc.stdout or "")[-300:]
            rec["stderr_tail"] = (proc.stderr or "")[-300:]
            if out_json.is_file():
                try:
                    rec["result"] = json.loads(out_json.read_text(encoding="utf-8"))
                except Exception:
                    pass
        except subprocess.TimeoutExpired:
            rec["returncode"] = -1
            rec["ok"] = False
            rec["error"] = f"vgs_timeout({VGS_TIMEOUT_SEC:.0f}s)"
        return rec

    def run_single_iteration(self) -> Dict[str, Any]:
        """Execute one complete moving-anchor online RL iteration (collect -> train -> kill-switch -> VGS/outer-gate)."""
        next_iter = self.iteration + 1
        step_init_cvfc = self.current_cvfc
        step_anchor_cvfc = self.anchor_cvfc
        cand_cvfc = self.checkpoints_dir / f"pi_{next_iter:04d}.cvfc"
        mix_before = self.curriculum.current_mix()

        # 1. Collect actor telemetry / decisions from persistent workers
        collector = self.collect_batch_fn or self._default_collect_batch
        collected_tel = collector(next_iter, step_init_cvfc, mix_before)
        if collected_tel.decisions < self.config.min_decisions_per_update:
            return {
                "iteration": next_iter,
                "status": "waiting_for_decisions",
                "decisions": collected_tel.decisions,
                "min_decisions_per_update": self.config.min_decisions_per_update,
            }

        # 2. Run moving-anchor learner step on GPU (anchor = pi_{k-1})
        trainer = self.train_step_fn or self._default_train_step
        produced_cvfc, post_tel = trainer(
            next_iter,
            step_init_cvfc,
            step_anchor_cvfc,
            cand_cvfc,
            collected_tel,
            self.config,
        )

        # 3. Evaluate hard inner kill-switches
        ks = evaluate_inner_kill_switch(
            post_tel,
            thresholds=self.thresholds,
            baseline_bankrupt_turns=self.baseline_bankrupt_turns,
            baseline_prince_wr=self.baseline_prince_wr,
            baseline_archipelago_wr=self.baseline_archipelago_wr,
        )

        self.iteration = next_iter
        rolled_back = ks.tripped
        circuit_breaker_tripped = False

        if rolled_back:
            # Instant 1-step rollback to pi_{k-1}: anchor & current DO NOT advance!
            self.rollbacks += 1
            self.consecutive_rollbacks += 1
            resulting_cvfc = step_init_cvfc
            # Ensure hot-reload pointer remains pinned to safe pi_{k-1}
            self._publish_hot_reload()
            decision_label = "rollback"

            if self.consecutive_rollbacks >= self.config.max_consecutive_rollbacks:
                circuit_breaker_tripped = True
                self.status = "HALTED_ROLLBACK_CIRCUIT_BREAKER"
                self.halt_reason = (
                    f"consecutive_rollbacks_circuit_breaker("
                    f"{self.consecutive_rollbacks}>={self.config.max_consecutive_rollbacks})"
                )
                self._log_escalation_alert(
                    "HALTED_ROLLBACK_CIRCUIT_BREAKER",
                    (
                        f"Lineage {self.config.lineage_id} halted cleanly after "
                        f"{self.consecutive_rollbacks} consecutive inner rollbacks "
                        f"(last reasons: {', '.join(ks.reasons)})."
                    ),
                    details={
                        "consecutive_rollbacks": self.consecutive_rollbacks,
                        "max_consecutive_rollbacks": self.config.max_consecutive_rollbacks,
                        "current_cvfc": str(self.current_cvfc),
                        "kill_switch_reasons": list(ks.reasons),
                    },
                )
        else:
            # Moving-anchor inner advancement: pi_{k-1} -> pi_k, next anchor = pi_k
            self.consecutive_rollbacks = 0
            self.prev_cvfc = step_init_cvfc
            self.current_cvfc = Path(produced_cvfc)
            self.anchor_cvfc = Path(produced_cvfc)
            self.accepted_steps += 1
            if post_tel.val_loss is not None and math.isfinite(float(post_tel.val_loss)):
                self.val_losses.append(float(post_tel.val_loss))
            if str(self.current_cvfc) not in self.league_pool:
                self.league_pool.append(str(self.current_cvfc))
            resulting_cvfc = self.current_cvfc
            decision_label = "advance"

            # Establish baselines on first accepted iteration if unset
            if self.baseline_t200_sci is None and post_tel.rolling_t200_sci is not None:
                self.baseline_t200_sci = float(post_tel.rolling_t200_sci)
            if self.baseline_wr is None and post_tel.rolling_wr is not None:
                self.baseline_wr = float(post_tel.rolling_wr)
            if self.baseline_bankrupt_turns is None and post_tel.bankrupt_turns is not None:
                self.baseline_bankrupt_turns = float(post_tel.bankrupt_turns)
            if self.baseline_prince_wr is None and post_tel.prince_wr is not None:
                self.baseline_prince_wr = float(post_tel.prince_wr)
            if self.baseline_archipelago_wr is None and post_tel.archipelago_wr is not None:
                self.baseline_archipelago_wr = float(post_tel.archipelago_wr)

            # Update bi-directional curriculum auto-ramp (preserving >= 20% peaceful Prince/Archipelago floor)
            self.curriculum.update(
                prince_wr=post_tel.prince_wr,
                king_wr=post_tel.king_wr,
                emperor_wr=post_tel.emperor_wr,
                deity_wr=post_tel.deity_wr,
                iteration=next_iter,
            )

            # Atomically hot-reload new frontier checkpoint pi_k to persistent actor fleet
            self._publish_hot_reload()

        # 4. Rolling Frontier VGS hook (strictly on current frontier pi_k, never frozen Arm D)
        vgs_record: Optional[Dict[str, Any]] = None
        if should_trigger_frontier_vgs(
            next_iter,
            vgs_every=self.config.vgs_every,
            last_vgs_iteration=self.last_vgs_iteration,
            rolled_back=rolled_back,
        ):
            vgs_runner = self.vgs_fn or self._default_frontier_vgs
            vgs_record = vgs_runner(next_iter, self.current_cvfc, self.config)
            self.last_vgs_iteration = next_iter
            self.vgs_runs.append(vgs_record)

        # 5. Decoupled Outer Certification (N=36 Virgin Gate via fc_lab_coord)
        gate_decision = should_trigger_outer_gate(
            next_iter,
            outer_gate_every=self.config.outer_gate_every,
            last_gate_iteration=self.last_gate_iteration,
            rolling_t200_sci=post_tel.rolling_t200_sci,
            baseline_t200_sci=self.baseline_t200_sci,
            rolling_wr=post_tel.rolling_wr,
            baseline_wr=self.baseline_wr,
            sci_jump_threshold=self.config.sci_jump_threshold,
            wr_jump_pp_threshold=self.config.wr_jump_pp_threshold,
            rolled_back=rolled_back,
        )
        enqueued_gate: Optional[Dict[str, Any]] = None
        if gate_decision.should_trigger:
            cand_id = f"{self.config.lineage_id}_pi{next_iter:04d}"
            enqueued_gate = fc_lab_coord.enqueue_candidate(
                self.config.queue_path,
                candidate_id=cand_id,
                checkpoint_path=str(self.current_cvfc),
                engine_sha256=self.engine_sha256,
                baseline_id=self.config.baseline_id,
                seed_panel="virgin_n36",
                state="queued_virgin",
                owner=self.owner,
                mechanism_tag=f"online_rl_{self.config.mode}",
                screen_metrics={
                    "iteration": next_iter,
                    "accepted_steps": self.accepted_steps,
                    "n_games_target": 36,
                    "curriculum_stage": self.curriculum.stage,
                    "rolling_t200_sci": post_tel.rolling_t200_sci,
                    "rolling_wr": post_tel.rolling_wr,
                    "delta_t200_sci": gate_decision.delta_t200_sci,
                    "delta_wr_pp": gate_decision.delta_wr_pp,
                    "trigger_reasons": list(gate_decision.reasons),
                },
                note=f"Auto-enqueued by {self.config.lineage_id} ({', '.join(gate_decision.reasons)})",
            )
            self.last_gate_iteration = next_iter
            if post_tel.rolling_t200_sci is not None:
                self.baseline_t200_sci = float(post_tel.rolling_t200_sci)
            if post_tel.rolling_wr is not None:
                self.baseline_wr = float(post_tel.rolling_wr)
            self.outer_gates_enqueued.append(enqueued_gate)

        record: Dict[str, Any] = {
            "iteration": next_iter,
            "lineage_id": self.config.lineage_id,
            "mode": self.config.mode,
            "decision": decision_label,
            "rolled_back": rolled_back,
            "consecutive_rollbacks": self.consecutive_rollbacks,
            "circuit_breaker_tripped": circuit_breaker_tripped,
            "init_cvfc": str(step_init_cvfc),
            "anchor_used_cvfc": str(step_anchor_cvfc),
            "candidate_cvfc": str(produced_cvfc),
            "resulting_cvfc": str(resulting_cvfc),
            "next_anchor_cvfc": str(self.anchor_cvfc),
            "kill_switch": ks.to_dict(),
            "telemetry": post_tel.to_dict(),
            "curriculum": self.curriculum.current_mix().to_dict(),
            "vgs_triggered": vgs_record is not None,
            "vgs_frontier_cvfc": str(vgs_record.get("frontier_cvfc", "")) if vgs_record else "",
            "outer_gate_triggered": gate_decision.should_trigger,
            "outer_gate_decision": gate_decision.to_dict(),
            "outer_gate_candidate_id": enqueued_gate["candidate_id"] if enqueued_gate else "",
            "ts": utc_now_iso(),
        }
        self.history.append(record)
        append_jsonl(self.iterations_log_path, record)
        self.save_manifest_atomic()
        return record

    def _check_budget(self) -> BudgetStatus:
        return check_budget_guard(
            self.config.ledger_path,
            total_budget_usd=self.config.total_budget_usd,
            reserve_floor_usd=self.config.budget_reserve_usd,
            session_spend_usd=self.session_spend_usd,
            budget_state_path=self.config.budget_state_path,
            halt_lock_path=self.config.halt_lock_path,
        )

    def run(self) -> Dict[str, Any]:
        """Run the continuous async online RL loop with hard signal, budget, and `finally:` VM safety."""
        apply_worker_oom_score_adj()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.status = "starting"
        self.save_manifest_atomic()

        teardown_summary: Dict[str, Any] = {}
        try:
            with termination_signal_guard(label=self.owner, stop_event=self.stop_event):
                # 1. Pre-flight budget guard BEFORE claiming/starting any VMs
                pre_budget = self._check_budget()
                if not pre_budget.can_continue:
                    self.status = "budget_halted"
                    self.halt_reason = pre_budget.reason
                    self.save_manifest_atomic()
                    return {
                        "status": self.status,
                        "halt_reason": self.halt_reason,
                        "budget": pre_budget.to_dict(),
                        "iterations": self.iteration,
                        "accepted_steps": self.accepted_steps,
                        "rollbacks": self.rollbacks,
                        "consecutive_rollbacks": self.consecutive_rollbacks,
                    }

                # 2. Claim & start Spot CPU fleet + warm GPU VM
                cpu_count, cpu_pool = parse_cpu_vm_spec(self.config.cpu_vms)
                if cpu_count > 0:
                    self.fleet.acquire_and_start_cpu_fleet(
                        cpu_count,
                        cpu_pool,
                        note=f"{self.config.lineage_id}:{self.config.mode}",
                    )
                gpu_node = parse_gpu_vm_spec(self.config.gpu_vm)
                if gpu_node is not None:
                    self.fleet.acquire_and_start_gpu(
                        gpu_node,
                        note=f"{self.config.lineage_id}:{self.config.mode}",
                    )

                self._last_spend_clock = self.clock_fn()
                self._publish_hot_reload()
                self.status = "running"
                self.save_manifest_atomic()

                # 3. Continuous update loop
                while not self.stop_event.is_set():
                    if self.config.max_iterations > 0 and self.iteration >= self.config.max_iterations:
                        self.status = "completed"
                        self.halt_reason = f"max_iterations_reached({self.config.max_iterations})"
                        break

                    # Hard budget cap / $20 reserve floor / BUDGET_HALT.lock check BEFORE every update cycle
                    self._accrue_session_spend()
                    budget = self._check_budget()
                    if not budget.can_continue:
                        self.status = "budget_halted"
                        self.halt_reason = budget.reason
                        break

                    # Renew all active CPU/GPU leases via fc_lab_coord
                    self.fleet.renew_all_leases()

                    # Execute one online RL update cycle
                    step_res = self.run_single_iteration()
                    if step_res.get("circuit_breaker_tripped") or self.status == "HALTED_ROLLBACK_CIRCUIT_BREAKER":
                        break
                    if step_res.get("status") == "waiting_for_decisions":
                        wait_s = min(30.0, max(0.0, float(self.config.update_interval_sec) / 12.0))
                        if wait_s > 0.0:
                            self.sleep_fn(wait_s)
                        continue

                if self.status == "running":
                    self.status = "stopped"
                    if not self.halt_reason:
                        self.halt_reason = "stop_requested"

        except KeyboardInterrupt:
            self.status = "interrupted"
            self.halt_reason = "keyboard_interrupt"
        except SystemExit as exc:
            self.status = "terminated"
            self.halt_reason = f"signal_exit({exc.code})"
        except Exception as exc:
            self.status = "error"
            self.halt_reason = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            # UNCONDITIONAL VM teardown + lease release
            self._accrue_session_spend()
            teardown_summary = self.fleet.stop_and_release_all()
            self.save_manifest_atomic()

        final_budget = self._check_budget()
        return {
            "lineage_id": self.config.lineage_id,
            "mode": self.config.mode,
            "status": self.status,
            "halt_reason": self.halt_reason,
            "iterations": self.iteration,
            "accepted_steps": self.accepted_steps,
            "rollbacks": self.rollbacks,
            "consecutive_rollbacks": self.consecutive_rollbacks,
            "current_cvfc": str(self.current_cvfc),
            "anchor_cvfc": str(self.anchor_cvfc),
            "curriculum": self.curriculum.current_mix().to_dict(),
            "vgs_runs": len(self.vgs_runs),
            "outer_gates_enqueued": len(self.outer_gates_enqueued),
            "escalation_alerts": list(self.escalation_alerts),
            "budget": final_budget.to_dict(),
            "teardown": teardown_summary,
        }


# ============================================================================
# CLI Helpers (`plan` / `status` / `run`)
# ============================================================================

def build_lineage_plan(config: OnlineRLConfig) -> Dict[str, Any]:
    """Build a non-mutating inspection plan for a continuous online RL lineage."""
    cpu_count, cpu_pool = parse_cpu_vm_spec(config.cpu_vms)
    gpu_node = parse_gpu_vm_spec(config.gpu_vm)
    active_claims = fc_lab_coord.list_active_claims(config.claims_dir, purge_expired=False)
    unclaimed_pool = [vm for vm in cpu_pool if vm.name not in active_claims]
    selected_cpu = unclaimed_pool[:cpu_count]
    budget = check_budget_guard(
        config.ledger_path,
        total_budget_usd=config.total_budget_usd,
        reserve_floor_usd=config.budget_reserve_usd,
        budget_state_path=config.budget_state_path,
        halt_lock_path=config.halt_lock_path,
    )
    sched = CurriculumScheduler()
    est_hourly = sum(vm.hourly_usd for vm in selected_cpu) + (gpu_node.hourly_usd if gpu_node else 0.0)
    return {
        "lineage_id": config.lineage_id,
        "mode": config.mode,
        "binary": config.binary,
        "init_cvfc": config.init_cvfc,
        "cpu_requested": cpu_count,
        "cpu_selected": [
            {
                "name": vm.name,
                "zone": vm.zone,
                "machine_type": vm.machine_type,
                "vcpus": vm.vcpus,
                "physical_worker_cap": vm.physical_cores,
                "hourly_usd": vm.hourly_usd,
            }
            for vm in selected_cpu
        ],
        "total_physical_workers": sum(vm.physical_cores for vm in selected_cpu),
        "gpu_vm": (
            {
                "name": gpu_node.name,
                "zone": gpu_node.zone,
                "machine_type": gpu_node.machine_type,
                "vcpus": gpu_node.vcpus,
                "hourly_usd": gpu_node.hourly_usd,
                "already_claimed": gpu_node.name in active_claims,
            }
            if gpu_node
            else None
        ),
        "estimated_hourly_usd": round(est_hourly, 4),
        "update_interval_sec": config.update_interval_sec,
        "min_decisions_per_update": config.min_decisions_per_update,
        "hyperparams": {
            "target_kl": config.target_kl,
            "sub12_kl_mult": config.sub12_kl_mult,
            "gamma": config.gamma,
            "vgs_every": config.vgs_every,
            "outer_gate_every": config.outer_gate_every,
        },
        "initial_curriculum": sched.current_mix().to_dict(),
        "kill_switch_thresholds": dataclasses.asdict(KillSwitchThresholds()),
        "budget": budget.to_dict(),
    }


def read_lineage_status(config: OnlineRLConfig) -> Dict[str, Any]:
    """Read durable manifest, active leases, promotion queue, and budget status."""
    work_dir = Path(config.work_dir)  # type: ignore[arg-type]
    manifest_path = work_dir / "manifest.json"
    manifest: Optional[Dict[str, Any]] = None
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None

    owner = f"online_rl:{config.lineage_id}"
    active_claims = fc_lab_coord.list_active_claims(config.claims_dir, purge_expired=False)
    owned_claims = {k: v for k, v in active_claims.items() if v.get("owner") == owner}
    queue_summary = fc_lab_coord.summarize_candidate_queue(config.queue_path, auto_requeue_stale=False)
    budget = check_budget_guard(
        config.ledger_path,
        total_budget_usd=config.total_budget_usd,
        reserve_floor_usd=config.budget_reserve_usd,
        budget_state_path=config.budget_state_path,
        halt_lock_path=config.halt_lock_path,
    )
    return {
        "lineage_id": config.lineage_id,
        "manifest_exists": manifest is not None,
        "manifest": manifest,
        "owned_claims": owned_claims,
        "promotion_queue": {
            "total": queue_summary["total"],
            "queued_count": len(queue_summary["queued"]),
            "running_count": len(queue_summary["running"]),
            "promoted_count": len(queue_summary["promoted"]),
            "rejected_count": len(queue_summary["rejected"]),
        },
        "budget": budget.to_dict(),
    }


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lineage-id", default="lineage_01")
    parser.add_argument("--mode", choices=VALID_MODES, default="curriculum_ladder")
    parser.add_argument(
        "--cpu-vms",
        default="4",
        help="Number of Spot CPU VMs or comma-separated VM names from the 14-VM fleet",
    )
    parser.add_argument(
        "--gpu-vm",
        default="civ5-rl-learner",
        help="Warm GPU learner VM (e.g. civ5-rl-learner, civ5-rl-gpu-v2, or 'none')",
    )
    parser.add_argument("--binary", default=DEFAULT_BINARY)
    parser.add_argument("--init-cvfc", default="")
    parser.add_argument("--baseline-id", default=DEFAULT_BASELINE_ID)
    parser.add_argument("--update-interval-sec", type=float, default=360.0)
    parser.add_argument("--min-decisions-per-update", type=int, default=250_000)
    parser.add_argument("--outer-gate-every", type=int, default=15)
    parser.add_argument("--vgs-every", type=int, default=10)
    parser.add_argument("--target-kl", type=float, default=0.025)
    parser.add_argument("--sub12-kl-mult", type=float, default=4.0)
    parser.add_argument("--gamma", type=float, default=0.9985)
    parser.add_argument("--total-budget-usd", type=float, default=DEFAULT_TOTAL_BUDGET_USD)
    parser.add_argument("--budget-reserve-usd", type=float, default=DEFAULT_BUDGET_RESERVE_USD)
    parser.add_argument("--claims-dir", type=Path, default=DEFAULT_CLAIMS_DIR)
    parser.add_argument("--queue-path", type=Path, default=DEFAULT_QUEUE_PATH)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--budget-state-path", type=Path, default=None)
    parser.add_argument("--halt-lock-path", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument(
        "--trainer-backend",
        choices=VALID_TRAINER_BACKENDS,
        default="fast_single_process",
        help="GPU learner backend over SSH: fast_single_process (fc_gpu_batch_triage.py) or real_bnw_rl",
    )
    parser.add_argument(
        "--max-consecutive-rollbacks",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_ROLLBACKS,
        help="Halt lineage with HALTED_ROLLBACK_CIRCUIT_BREAKER after N consecutive rollbacks",
    )
    parser.add_argument(
        "--keep-last-batches",
        type=int,
        default=0,
        help="Number of verified controller iter_XXXX/batch.npz files to retain after GPU train (default 0)",
    )


def _config_from_args(args: argparse.Namespace) -> OnlineRLConfig:
    return OnlineRLConfig(
        lineage_id=args.lineage_id,
        mode=args.mode,
        cpu_vms=args.cpu_vms,
        gpu_vm=args.gpu_vm,
        binary=args.binary,
        init_cvfc=args.init_cvfc,
        baseline_id=args.baseline_id,
        update_interval_sec=args.update_interval_sec,
        min_decisions_per_update=args.min_decisions_per_update,
        outer_gate_every=args.outer_gate_every,
        vgs_every=args.vgs_every,
        target_kl=args.target_kl,
        sub12_kl_mult=args.sub12_kl_mult,
        gamma=args.gamma,
        total_budget_usd=args.total_budget_usd,
        budget_reserve_usd=args.budget_reserve_usd,
        claims_dir=args.claims_dir,
        queue_path=args.queue_path,
        ledger_path=args.ledger_path,
        budget_state_path=args.budget_state_path,
        halt_lock_path=args.halt_lock_path,
        work_dir=args.work_dir,
        max_iterations=int(getattr(args, "max_iterations", 0) or 0),
        dry_run=bool(getattr(args, "dry_run", False)),
        max_consecutive_rollbacks=int(args.max_consecutive_rollbacks),
        trainer_backend=str(args.trainer_backend),
        keep_last_batches=max(0, int(getattr(args, "keep_last_batches", 0) or 0)),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Continuous Async Online RL Engine (moving-anchor + kill-switches + curriculum + VGS)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run continuous async online RL loop for a lineage")
    _add_common_args(p_run)
    p_run.add_argument("--max-iterations", type=int, default=0, help="Stop after N updates (0 = continuous)")
    p_run.add_argument("--dry-run", action="store_true", help="Simulate fleet & updates locally without GCP")

    p_status = sub.add_parser("status", help="Inspect lineage manifest, claims, queue, and budget")
    _add_common_args(p_status)

    p_plan = sub.add_parser("plan", help="Preview VM selection, worker caps, curriculum, and budget")
    _add_common_args(p_plan)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    apply_worker_oom_score_adj()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    cfg = _config_from_args(args)

    if args.cmd == "plan":
        print(json.dumps(build_lineage_plan(cfg), indent=2))
        return 0
    if args.cmd == "status":
        print(json.dumps(read_lineage_status(cfg), indent=2))
        return 0
    if args.cmd == "run":
        lineage = OnlineRLLineage(cfg)
        result = lineage.run()
        print(json.dumps(result, indent=2))
        return 0 if result.get("status") in ("completed", "budget_halted", "stopped") else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
