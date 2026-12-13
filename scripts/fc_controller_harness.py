#!/usr/bin/env python3
"""Pure Infrastructure Guard for civ5-controller (Zero LLM calls, Zero mid-flight interrupts).

Keeps ONLY the five rock-solid infra guard rails:
  1. Single-source budget enforcement (`total_budget_usd=1350.0`, `reserve_floor_usd=20.0`,
     `runs/budget_state.json`, `runs/BUDGET_HALT.lock`, auto-teardown VMs on halt).
  2. Orphan VM reaper (stops unclaimed RUNNING workers / deletes unclaimed burst VMs after
     grace window; NEVER touches `civ5-controller`).
  3. Stale/dead-PID `flock` lease cleanup in `runs/claims/` + stale gate requeue.
  4. Disk / shard pruner (`prune_stale_online_rl_shards`).
  5. Crash-only restart: restarts `agy` pointing to `runs/HANDOFF.md` ONLY when dead/exited.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_lab_coord import list_active_claims, purge_stale_claims, read_jsonl, summarize_candidate_queue, write_json_atomic

MANAGED_WORKER_PREFIXES: Tuple[str, ...] = ("civ5-rl-", "fc-rl-spot-", "civ5-burst-")
CONTROLLER_VM_NAME = "civ5-controller"
SHELL_COMMANDS = {"bash", "zsh", "sh", "dash", "fish"}


_DETECTED_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONTROLLER_FALLBACK_ROOT = Path("/home/guido/civ")
REPO_ROOT = (
    _DETECTED_REPO_ROOT
    if (_DETECTED_REPO_ROOT / "scripts").is_dir()
    else (_CONTROLLER_FALLBACK_ROOT if _CONTROLLER_FALLBACK_ROOT.is_dir() else _DETECTED_REPO_ROOT)
)


@dataclasses.dataclass
class HarnessConfig:
    repo_dir: Path = REPO_ROOT
    ledger_path: Path = REPO_ROOT / "runs" / "lab_velocity_ledger.jsonl"
    experiments_path: Optional[Path] = None
    claims_dir: Path = REPO_ROOT / "runs" / "claims"
    queue_path: Path = REPO_ROOT / "runs" / "candidates.jsonl"
    state_path: Path = REPO_ROOT / "runs" / "harness_watchdog_state.json"
    decisions_path: Path = REPO_ROOT / "runs" / "harness_decisions.jsonl"
    budget_state_path: Optional[Path] = None
    budget_halt_lock_path: Optional[Path] = None
    handoff_path: Optional[Path] = None
    tmux_session: str = "civ"
    gcp_project: str = "reinforcenow"
    gcp_account: str = ""
    poll_interval_sec: int = 300
    total_budget_usd: float = 1350.0
    reserve_floor_usd: float = 20.0
    cpu_vm_hourly_usd: float = 0.52
    gpu_vm_hourly_usd: float = 0.85
    controller_and_disks_hourly_usd: float = 0.29
    orphan_vm_min_polls: int = 2
    orphan_vm_grace_min: float = 9.0
    auto_revive: bool = True
    auto_revive_cooldown_min: float = 15.0

    def __post_init__(self) -> None:
        runs = self.claims_dir.parent
        self.experiments_path = self.experiments_path or (runs / "experiments.jsonl")
        self.budget_state_path = self.budget_state_path or (self.state_path.parent / "budget_state.json")
        self.budget_halt_lock_path = self.budget_halt_lock_path or (runs / "BUDGET_HALT.lock")
        self.handoff_path = self.handoff_path or (runs / "HANDOFF.md")


def _is_managed_worker_vm(name: str) -> bool:
    return bool(name) and name != CONTROLLER_VM_NAME and name.startswith(MANAGED_WORKER_PREFIXES)

def _is_disposable_burst_vm(name: str) -> bool:
    low = name.lower()
    return _is_managed_worker_vm(name) and (("-burst-" in low) or low.startswith("fc-rl-spot-"))

VM_SKU_SPOT_USD_PER_HR: Dict[str, float] = {
    "a2-highgpu-1g": 1.10,
    "g2-standard-16": 0.45,
    "g2-standard-8": 0.30,
    "n2d-highcpu-128": 0.58,
    "n2-highcpu-128": 0.58,
    "n2d-highcpu-96": 0.44,
    "n2-highcpu-96": 0.44,
    "n2d-highcpu-64": 0.29,
    "t2d-standard-60": 0.36,
    "c2-standard-60": 0.36,
    "c2d-highcpu-56": 0.34,
}


def _is_gpu_worker_vm(name: str, machine_type: str = "") -> bool:
    nm, mt = str(name or "").lower(), str(machine_type or "").lower().rsplit("/", 1)[-1]
    return (
        "a2-highgpu-1g" in mt
        or mt.startswith(("a2-", "g2-standard-", "g2-"))
        or "a100" in mt
        or "l4" in mt
        or "learner" in nm
        or "gpu" in nm
    )


def _has_active_rl_cpu_claim(claims: Mapping[str, Any]) -> bool:
    """Return True if any active non-GPU claim belongs to an `online_rl` or `arch_factorial` run."""
    for res_name, info in claims.items():
        if not isinstance(info, Mapping):
            continue
        if _is_gpu_worker_vm(str(res_name)):
            continue
        owner = str(info.get("owner", "") or "").lower()
        note = str(info.get("note", "") or "").lower()
        if ("online_rl" in owner) or ("online_rl" in note) or ("arch_factorial" in owner) or ("arch_factorial" in note):
            return True
    return False


def vm_hourly_rate_usd(name: str, machine_type: str = "", *, cpu_fallback: float = 0.52, gpu_fallback: float = 0.85) -> float:
    nm, mt = str(name or "").lower(), str(machine_type or "").lower().rsplit("/", 1)[-1]
    if mt in VM_SKU_SPOT_USD_PER_HR:
        return VM_SKU_SPOT_USD_PER_HR[mt]
    if "a2-highgpu-1g" in mt or "a100" in mt or "a100" in nm:
        return 1.10
    if mt.startswith("g2-standard-") or "l4" in mt or "l4" in nm or "gpu-v2" in nm:
        return 0.45
    if "n2d-highcpu-128" in mt or "n2-highcpu-128" in mt:
        return 0.58
    if "n2-highcpu-96" in mt or "n2d-highcpu-96" in mt:
        return 0.44
    if "n2d-highcpu-64" in mt:
        return 0.29
    if "t2d-standard-60" in mt or "c2-standard-60" in mt:
        return 0.36
    if "c2d-highcpu-56" in mt:
        return 0.34
    return float(gpu_fallback) if _is_gpu_worker_vm(nm, mt) else float(cpu_fallback)

def _run_cmd(cmd: Sequence[str], timeout: int = 25) -> Tuple[int, str, str]:
    try:
        res = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout, check=False)
        return res.returncode, res.stdout or "", res.stderr or ""
    except (subprocess.TimeoutExpired, OSError) as exc:
        return 124, "", str(exc)

def _load_json(path: Path) -> Dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}

def _log_event(decisions_path: Path, event: str, **fields: Any) -> None:
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    with decisions_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": fields.pop("ts", time.time()), "event": event, **fields}) + "\n")

def _read_logged_spend_usd(*paths: Optional[Path]) -> float:
    best = 0.0
    for path in paths:
        if not (path and path.is_file()):
            continue
        tot = sum(next((max(0.0, float(r[k])) for k in ("compute_usd", "actual_usd", "cost_usd", "est_usd") if r.get(k) is not None and float(r[k]) > 0.0), 0.0) for r in read_jsonl(path))
        best = max(best, tot)
    return round(best, 4)

def compute_effective_spend(logged_spend_usd: float, state: Dict[str, Any]) -> float:
    logged = max(0.0, float(logged_spend_usd or 0.0))
    return round(max(logged + max(0.0, float(state.get("unlogged_burn_since_ledger_update", 0.0) or 0.0)), max(0.0, float(state.get("estimated_live_burn_usd", 0.0) or 0.0))), 4)


def accumulate_live_burn(vms: Sequence[Dict[str, str]], logged_spend_usd: float, now_ts: float, state: Dict[str, Any], cfg: HarnessConfig) -> float:
    prev_burn, prev_logged, curr_logged = max(0.0, float(state.get("estimated_live_burn_usd", 0.0) or 0.0)), state.get("last_ledger_spend_usd"), max(0.0, float(logged_spend_usd or 0.0))
    delta_burn = 0.0
    if state.get("last_poll_ts") is not None:
        dt_hr = max(0.0, float(now_ts) - float(state["last_poll_ts"])) / 3600.0
        hourly = max(0.0, float(cfg.controller_and_disks_hourly_usd)) + sum(
            vm_hourly_rate_usd(vm["name"], vm.get("machineType", ""), cpu_fallback=cfg.cpu_vm_hourly_usd, gpu_fallback=cfg.gpu_vm_hourly_usd)
            for vm in vms if str(vm.get("status", "")).upper() == "RUNNING" and _is_managed_worker_vm(str(vm.get("name", "")))
        )
        delta_burn = hourly * dt_hr
    prev_unlogged = max(0.0, float(state.get("unlogged_burn_since_ledger_update", 0.0) or 0.0))
    if prev_logged is None:
        state["last_ledger_spend_usd"], unlogged = curr_logged, prev_unlogged + delta_burn
    elif curr_logged > float(prev_logged) + 1e-9:
        state["last_ledger_spend_usd"], unlogged = curr_logged, max(0.0, prev_unlogged + delta_burn - (curr_logged - float(prev_logged)))
    else:
        unlogged = prev_unlogged + delta_burn
    state["unlogged_burn_since_ledger_update"], state["estimated_live_burn_usd"] = round(unlogged, 6), round(prev_burn + delta_burn, 6)
    return state["estimated_live_burn_usd"]


def _gcloud_cmd(cfg: HarnessConfig, *args: str) -> List[str]:
    return ["gcloud", "compute", "instances", *args, f"--project={cfg.gcp_project}"] + ([f"--account={cfg.gcp_account}"] if cfg.gcp_account else [])

def list_gcp_vms(cfg: HarnessConfig) -> Optional[List[Dict[str, str]]]:
    rc, out, _ = _run_cmd(_gcloud_cmd(cfg, "list", "--format=json(name,zone,machineType,status)"), timeout=25)
    if rc != 0:
        return None
    if not out.strip():
        return []
    try:
        rows = json.loads(out)
    except json.JSONDecodeError:
        return None
    if not isinstance(rows, list):
        return None
    return [
        {
            "name": str(v.get("name", "")),
            "zone": str(v.get("zone", "")).rsplit("/", 1)[-1],
            "machineType": str(v.get("machineType", "")).rsplit("/", 1)[-1],
            "status": str(v.get("status", "")).upper(),
        }
        for v in rows
        if isinstance(v, dict) and _is_managed_worker_vm(str(v.get("name", "")))
    ]

def stop_gcp_worker_vm(cfg: HarnessConfig, name: str, zone: Optional[str] = None) -> bool:
    return bool(_is_managed_worker_vm(name) and zone and _run_cmd(_gcloud_cmd(cfg, "stop", name, f"--zone={zone}", "--quiet"), timeout=120)[0] == 0)

def delete_gcp_worker_vm(cfg: HarnessConfig, name: str, zone: Optional[str] = None) -> bool:
    if not (_is_disposable_burst_vm(name) and zone):
        return False
    rc, _, err = _run_cmd(_gcloud_cmd(cfg, "delete", name, f"--zone={zone}", "--quiet"), timeout=180)
    return rc == 0 or "not found" in err.lower()


def _has_live_claim_for_vm(claims_dir: Path, vm_name: str, now_ts: float) -> bool:
    """Re-read `runs/claims/<vm>.json` live from disk immediately before stopping/deleting a VM."""
    return vm_name in list_active_claims(claims_dir, now_ts=now_ts, purge_expired=False)


def _load_warm_vm_expiries(runs_dir: Path) -> Dict[str, float]:
    """Read optional `runs/warm_vms.json` warm-pool TTL hints (`{vm_name: warm_until_ts}`)."""
    path = runs_dir / "warm_vms.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, float] = {}
    for vm_name, info in raw.items():
        if isinstance(vm_name, str) and isinstance(info, Mapping):
            try:
                out[vm_name] = float(info.get("warm_until_ts", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
    return out


def _clear_warm_vm_entries(runs_dir: Path, vm_names: Sequence[str]) -> None:
    if not vm_names:
        return
    path = runs_dir / "warm_vms.json"
    if not path.is_file():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return
        changed = False
        for nm in vm_names:
            if nm in raw:
                raw.pop(nm, None)
                changed = True
        if changed:
            write_json_atomic(path, raw)
    except (OSError, json.JSONDecodeError):
        pass


def reap_orphan_vms(
    vms: Sequence[Dict[str, str]], active_claims: Dict[str, Dict[str, Any]], now_ts: float, state: Dict[str, Any], cfg: HarnessConfig, *,
    force_all: bool = False, dry_run: bool = False,
    stop_vm_fn: Optional[Callable[[HarnessConfig, str, Optional[str]], bool]] = None,
    delete_vm_fn: Optional[Callable[[HarnessConfig, str, Optional[str]], bool]] = None,
) -> List[str]:
    stopper, deleter = stop_vm_fn or stop_gcp_worker_vm, delete_vm_fn or delete_gcp_worker_vm
    since_map: Dict[str, float] = state.setdefault("unclaimed_running_since", {})
    polls_map: Dict[str, int] = state.setdefault("unclaimed_running_polls", {})
    warm_expiries = _load_warm_vm_expiries(cfg.claims_dir.parent)
    rl_cpu_claim_active = _has_active_rl_cpu_claim(active_claims)
    running_unclaimed = {
        v["name"]
        for v in vms
        if _is_managed_worker_vm(v["name"])
        and v["status"] == "RUNNING"
        and v["name"] not in active_claims
        and not (rl_cpu_claim_active and _is_gpu_worker_vm(v["name"], v.get("machineType", "")))
    }
    for tracked in list(since_map):
        if tracked not in running_unclaimed:
            since_map.pop(tracked, None)
            polls_map.pop(tracked, None)
    reaped: List[str] = []
    grace_sec = cfg.orphan_vm_grace_min * 60.0
    if force_all:
        force_targets: List[Tuple[str, Optional[str], bool]] = []
        for vm in vms:
            name, zone, status = vm["name"], vm.get("zone") or None, vm["status"]
            if not _is_managed_worker_vm(name):
                continue
            is_burst = _is_disposable_burst_vm(name)
            if (status == "RUNNING" or (is_burst and status == "TERMINATED" and name not in active_claims and not _has_live_claim_for_vm(cfg.claims_dir, name, now_ts))) and not dry_run:
                force_targets.append((name, zone, is_burst))
        if force_targets:
            def _act_force(item: Tuple[str, Optional[str], bool]) -> Optional[str]:
                nm, zn, burst = item
                ok = deleter(cfg, nm, zn) if burst else stopper(cfg, nm, zn)
                return nm if ok else None

            if len(force_targets) == 1:
                res_nm = _act_force(force_targets[0])
                if res_nm:
                    reaped.append(res_nm)
            else:
                with ThreadPoolExecutor(max_workers=min(6, len(force_targets))) as ex:
                    for res_nm in ex.map(_act_force, force_targets):
                        if res_nm:
                            reaped.append(res_nm)
        return reaped

    for vm in vms:
        name, zone, status = vm["name"], vm.get("zone") or None, vm["status"]
        if not _is_managed_worker_vm(name):
            continue
        is_burst = _is_disposable_burst_vm(name)
        is_gpu = _is_gpu_worker_vm(name, vm.get("machineType", ""))
        if name in active_claims:
            continue
        if status == "TERMINATED" and is_burst and not dry_run:
            if _has_live_claim_for_vm(cfg.claims_dir, name, now_ts):
                _log_event(cfg.decisions_path, "SKIP_REAP_FRESH_CLAIM", ts=now_ts, vm=name)
                continue
            if deleter(cfg, name, zone):
                reaped.append(name)
                _log_event(cfg.decisions_path, "DELETE_TERMINATED_BURST", ts=now_ts, vm=name)
        elif status == "RUNNING":
            if is_gpu and rl_cpu_claim_active:
                since_map.pop(name, None)
                polls_map.pop(name, None)
                continue
            warm_until = warm_expiries.get(name)
            if warm_until is not None and now_ts < warm_until:
                since_map.pop(name, None)
                polls_map.pop(name, None)
                continue
            warm_expired = warm_until is not None and now_ts >= warm_until
            since_map.setdefault(name, now_ts)
            polls_map[name] = int(polls_map.get(name, 0)) + 1
            elapsed = now_ts - float(since_map[name])
            should_reap = warm_expired or (polls_map[name] >= cfg.orphan_vm_min_polls and elapsed >= grace_sec)
            if should_reap and not dry_run:
                # Re-read live claims from disk immediately before stopping/deleting a VM
                fresh_claims = list_active_claims(cfg.claims_dir, now_ts=now_ts, purge_expired=False)
                if name in fresh_claims:
                    since_map.pop(name, None)
                    polls_map.pop(name, None)
                    _log_event(cfg.decisions_path, "SKIP_REAP_FRESH_CLAIM", ts=now_ts, vm=name)
                    continue
                if is_gpu and _has_active_rl_cpu_claim(fresh_claims):
                    since_map.pop(name, None)
                    polls_map.pop(name, None)
                    _log_event(cfg.decisions_path, "SKIP_REAP_WARM_GPU", ts=now_ts, vm=name)
                    continue
                if deleter(cfg, name, zone) if is_burst else stopper(cfg, name, zone):
                    reaped.append(name)
                    since_map.pop(name, None)
                    polls_map.pop(name, None)
                    if warm_until is not None:
                        _clear_warm_vm_entries(cfg.claims_dir.parent, [name])
                    _log_event(
                        cfg.decisions_path,
                        "REAP_EXPIRED_WARM_VM" if warm_expired else "REAP_ORPHAN_VM",
                        ts=now_ts,
                        vm=name,
                        elapsed_sec=round(elapsed, 1),
                    )
    return reaped


def prune_stale_online_rl_shards(runs_dir: Path, *, min_free_gb: float = 60.0, max_age_sec: float = 900.0, fast_screens_max_age_sec: float = 172800.0, now_ts: Optional[float] = None, free_gb_override: Optional[float] = None) -> Dict[str, Any]:
    now = time.time() if now_ts is None else float(now_ts)
    try:
        free_gb = float(free_gb_override) if free_gb_override is not None else shutil.disk_usage(str(runs_dir if runs_dir.exists() else runs_dir.parent)).free / (1024.0 ** 3)
    except OSError:
        return {"free_gb": None, "pruned_files": 0, "freed_mb": 0.0}
    if free_gb >= float(min_free_gb):
        return {"free_gb": round(free_gb, 2), "pruned_files": 0, "freed_mb": 0.0}
    eff_rl_age = max(float(max_age_sec), 1800.0)
    scan_specs: List[Tuple[Path, Tuple[str, ...], float]] = [
        (runs_dir / "online_rl", (".fct1", ".fct1.zst", ".npz"), eff_rl_age),
        (runs_dir / "fast_screens", (".npz",), float(fast_screens_max_age_sec)),
    ]
    if runs_dir.is_dir():
        for fac_dir in sorted(runs_dir.glob("arch_factorial*")):
            train_sub = fac_dir / "train"
            if train_sub.is_dir():
                scan_specs.append((train_sub, (".fct1", ".fct1.zst", ".npz"), eff_rl_age))
    targets: List[Tuple[float, Path]] = []
    for subdir, exts, age in scan_specs:
        if subdir.is_dir():
            cutoff = now - max(60.0, float(age))
            for p in subdir.rglob("*"):
                if "stream_staging" in p.parts:
                    continue
                if p.is_file() and p.name.lower().endswith(exts):
                    try:
                        st = p.stat()
                        if st.st_mtime <= cutoff:
                            targets.append((st.st_mtime, p))
                    except OSError:
                        pass
    pruned, freed = 0, 0
    for _, fp in sorted(targets):
        try:
            freed += fp.stat().st_size
            fp.unlink()
            pruned += 1
        except OSError:
            pass
    return {"free_gb": round(free_gb, 2), "pruned_files": pruned, "freed_mb": round(freed / (1024.0 ** 2), 2)}

def is_controller_process_alive(tmux_session: str) -> bool:
    """Return True iff tmux session exists with a live non-shell process or live child under shell (NEVER scrapes spinners)."""
    if _run_cmd(["tmux", "has-session", "-t", tmux_session], timeout=10)[0] != 0:
        return False
    rc, out, _ = _run_cmd(["tmux", "list-panes", "-t", tmux_session, "-F", "#{pane_dead} #{pane_current_command} #{pane_pid}"], timeout=10)
    if rc != 0:
        return False
    for line in out.splitlines():
        parts = line.strip().split()
        if len(parts) < 2 or parts[0] != "0":
            continue
        if parts[1].lower() not in SHELL_COMMANDS:
            return True
        if len(parts) >= 3 and parts[2].isdigit():
            c_rc, c_out, _ = _run_cmd(["pgrep", "-P", parts[2]], timeout=10)
            if c_rc == 0 and c_out.strip():
                return True
    return False

def restart_dead_controller(cfg: HarnessConfig) -> bool:
    """Crash-only restart of `agy` pointing to canonical `runs/HANDOFF.md`."""
    agy_bin = shutil.which("agy") or "/home/guido/.local/bin/agy"
    if not Path(agy_bin).exists():
        return False
    _run_cmd(["tmux", "kill-session", "-t", cfg.tmux_session], timeout=10)
    boot = f"Controller restarted after crash. Read {cfg.handoff_path}, docs/research_program.md, and runs/BOARD.md to resume."
    return _run_cmd(["tmux", "new-session", "-d", "-s", cfg.tmux_session, "-c", str(cfg.repo_dir), f"{agy_bin} --dangerously-skip-permissions {json.dumps(boot)}"], timeout=15)[0] == 0


def run_once(
    cfg: HarnessConfig, *, dry_run: bool = False, now_ts: Optional[float] = None,
    list_vms_fn: Optional[Callable[[HarnessConfig], Optional[List[Dict[str, str]]]]] = None,
    stop_vm_fn: Optional[Callable[[HarnessConfig, str, Optional[str]], bool]] = None,
    delete_vm_fn: Optional[Callable[[HarnessConfig, str, Optional[str]], bool]] = None,
    alive_fn: Optional[Callable[[str], bool]] = None, restart_fn: Optional[Callable[[HarnessConfig], bool]] = None,
    free_gb_override: Optional[float] = None,
) -> Dict[str, Any]:
    now_ts = time.time() if now_ts is None else float(now_ts)
    state = _load_json(cfg.state_path)
    purged_claims = [] if dry_run else purge_stale_claims(cfg.claims_dir, now_ts=now_ts)
    active_claims = list_active_claims(cfg.claims_dir, now_ts=now_ts, purge_expired=not dry_run)
    queue_summary = summarize_candidate_queue(cfg.queue_path, now_ts=now_ts, auto_requeue_stale=not dry_run)

    vms = (list_vms_fn or list_gcp_vms)(cfg)
    logged_spend = _read_logged_spend_usd(cfg.ledger_path, cfg.experiments_path)
    if vms is not None:
        accumulate_live_burn(vms, logged_spend, now_ts, state, cfg)
    elif not dry_run:
        _log_event(cfg.decisions_path, "LIST_VMS_FAILED", ts=now_ts)
    effective_spend = compute_effective_spend(logged_spend, state)
    remaining_budget = round(cfg.total_budget_usd - effective_spend, 4)
    budget_halted = remaining_budget <= cfg.reserve_floor_usd
    budget_payload = {
        "ts": now_ts, "total_budget_usd": cfg.total_budget_usd, "reserve_floor_usd": cfg.reserve_floor_usd,
        "ledger_spend_usd": logged_spend, "effective_spend_usd": effective_spend,
        "remaining_budget_usd": remaining_budget, "budget_halted": budget_halted,
    }
    if not dry_run and cfg.budget_state_path is not None:
        write_json_atomic(cfg.budget_state_path, budget_payload)

    # Bug 5b: write BUDGET_HALT.lock FIRST, before force-reaping VMs, so no new claims can sneak in mid-teardown
    if budget_halted and not dry_run and cfg.budget_halt_lock_path is not None:
        write_json_atomic(cfg.budget_halt_lock_path, {**budget_payload, "reason": "BUDGET_RESERVE_FLOOR_REACHED", "force_stopped_vms": []})

    # Bug 5a: when list_gcp_vms fails (vms is None), skip orphan reaping to preserve orphan tracking & last-known spend
    reaped_vms = (
        reap_orphan_vms(vms, active_claims, now_ts, state, cfg, force_all=budget_halted, dry_run=dry_run, stop_vm_fn=stop_vm_fn, delete_vm_fn=delete_vm_fn)
        if vms is not None
        else []
    )
    if budget_halted and not dry_run and cfg.budget_halt_lock_path is not None:
        write_json_atomic(cfg.budget_halt_lock_path, {**budget_payload, "reason": "BUDGET_RESERVE_FLOOR_REACHED", "force_stopped_vms": reaped_vms})
        _log_event(cfg.decisions_path, "BUDGET_HALT", ts=now_ts, remaining_usd=remaining_budget, force_stopped_vms=reaped_vms)

    disk_prune = {"free_gb": free_gb_override, "pruned_files": 0, "freed_mb": 0.0}
    if not dry_run:
        disk_prune = prune_stale_online_rl_shards(cfg.claims_dir.parent, now_ts=now_ts, free_gb_override=free_gb_override)
        if disk_prune.get("pruned_files", 0) > 0:
            _log_event(cfg.decisions_path, "DISK_PRUNE", ts=now_ts, **disk_prune)

    controller_alive = (alive_fn or is_controller_process_alive)(cfg.tmux_session) if cfg.auto_revive else True
    restarted = False
    if cfg.auto_revive and not controller_alive and not budget_halted and not dry_run and (now_ts - float(state.get("last_restart_ts", 0.0) or 0.0)) >= cfg.auto_revive_cooldown_min * 60.0:
        restarted = (restart_fn or restart_dead_controller)(cfg)
        if restarted:
            state["last_restart_ts"] = now_ts
        _log_event(cfg.decisions_path, "CRASH_RESTART", ts=now_ts, restarted=restarted)

    if vms is not None:
        state["last_poll_ts"] = now_ts
    if not dry_run:
        write_json_atomic(cfg.state_path, state)
    return {
        "ts": now_ts, "budget": budget_payload, "budget_halted": budget_halted, "purged_claims": purged_claims,
        "active_claims": len(active_claims), "requeued_gates": queue_summary["requeued"], "reaped_vms": reaped_vms,
        "vms_list_ok": vms is not None, "disk_prune": disk_prune, "controller_alive": controller_alive, "restarted": restarted,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pure Infrastructure Guard for civ5-controller")
    for flag, kw in (("--once", {"action": "store_true"}), ("--dry-run", {"action": "store_true"}), ("--no-auto-revive", {"action": "store_true"}), ("--poll-sec", {"type": int, "default": 300}), ("--tmux-session", {"default": "civ"}), ("--budget-usd", {"type": float, "default": 1350.0}), ("--reserve-floor-usd", {"type": float, "default": 20.0}), ("--repo-dir", {"type": Path, "default": REPO_ROOT}), ("--ledger", {"type": Path, "default": REPO_ROOT / "runs" / "lab_velocity_ledger.jsonl"}), ("--claims-dir", {"type": Path, "default": REPO_ROOT / "runs" / "claims"}), ("--queue-path", {"type": Path, "default": REPO_ROOT / "runs" / "candidates.jsonl"}), ("--state", {"type": Path, "default": REPO_ROOT / "runs" / "harness_watchdog_state.json"}), ("--decisions", {"type": Path, "default": REPO_ROOT / "runs" / "harness_decisions.jsonl"})):
        ap.add_argument(flag, **kw)
    a = ap.parse_args(argv)
    cfg = HarnessConfig(repo_dir=a.repo_dir, ledger_path=a.ledger, claims_dir=a.claims_dir, queue_path=a.queue_path, state_path=a.state, decisions_path=a.decisions, tmux_session=a.tmux_session, poll_interval_sec=a.poll_sec, total_budget_usd=a.budget_usd, reserve_floor_usd=a.reserve_floor_usd, auto_revive=not a.no_auto_revive)
    while True:
        try:
            print(f"[infra-guard] {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {json.dumps(run_once(cfg, dry_run=a.dry_run))}", flush=True)
        except Exception as exc:
            print(f"[infra-guard] ERROR: {exc}", file=sys.stderr, flush=True)
        if a.once:
            return 0
        time.sleep(max(30, cfg.poll_interval_sec))


if __name__ == "__main__":
    raise SystemExit(main())
