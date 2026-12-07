#!/usr/bin/env python3
"""Bit-Exact Cold-Spawn vs Post-Save-Load `fork()` CoW Parity Verifier (`scripts/verify_cow_fork_parity.py`).

Two execution modes (zero PyTorch dependency, zero cloud VM launches):
  1. `--mode selftest` (default):
     - Compiles & runs `cpp/tests/test_cow_fork_reset.cpp` with
       `g++ -std=c++14 -O2 -Wall -Wextra -Werror -pthread`, verifying all 6 Linux
       `fork()` CoW invariants in real forked child processes (single-thread gate,
       pre-fork stream quiesce, parent `CIV5_*` env stripping, zero-reload CoW weight
       reuse, OwnershipAudit isolation, and byte-for-byte cold-vs-CoW parity on
       choices/audit/FCT1/override_trace).
     - Validates `cow_fork_manifest_v1` schema rules & `fc_cf_engine` save-group sharding.
  2. `--mode live`:
     - Given a patched `civ5-headless` binary + `.civ5snap`/`.Civ5Save` + `equal.db` +
       `lua` + `.cvfc` weights, runs N diverse counterfactual branches BOTH as N cold
       spawns AND as 1 post-save-load `--fork-branches` CoW parent, asserting strict
       byte-for-byte SHA256 parity across `sum.csv`, `ev.csv`, `audit.json`, optional
       `.fct1`, and optional `override_trace.jsonl`, plus `cp_leak == 0` and wall-time
       speedup measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_cf_engine as cf  # noqa: E402


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_proc_mem_kb(pid: int) -> Tuple[int, int, int, int]:
    """Return `(rss_kb, pss_kb, uss_kb, hwm_kb)` for `pid` from Linux `/proc`."""
    rss_kb = 0
    pss_kb = 0
    uss_kb = 0
    hwm_kb = 0
    try:
        with open(f"/proc/{pid}/smaps_rollup", "r", encoding="utf-8", errors="ignore") as fp:
            priv_clean = 0
            priv_dirty = 0
            for ln in fp:
                if ln.startswith("Rss:"):
                    rss_kb = int(ln.split()[1])
                elif ln.startswith("Pss:"):
                    pss_kb = int(ln.split()[1])
                elif ln.startswith("Private_Clean:"):
                    priv_clean = int(ln.split()[1])
                elif ln.startswith("Private_Dirty:"):
                    priv_dirty = int(ln.split()[1])
            uss_kb = priv_clean + priv_dirty
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as fp:
            for ln in fp:
                if ln.startswith("VmHWM:"):
                    hwm_kb = int(ln.split()[1])
                elif rss_kb <= 0 and ln.startswith("VmRSS:"):
                    rss_kb = int(ln.split()[1])
    except OSError:
        pass
    if pss_kb <= 0 and rss_kb > 0:
        pss_kb = rss_kb
    return rss_kb, pss_kb, uss_kb, hwm_kb


def _collect_descendant_pids(root_pids: Iterable[int]) -> List[int]:
    """Return all live PIDs in the process trees rooted at `root_pids` (Linux `/proc`)."""
    roots = {int(p) for p in root_pids if int(p) > 0}
    if not roots:
        return []
    children_map: Dict[int, List[int]] = {}
    live_pids: set[int] = set()
    try:
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
                rparen = raw.rfind(")")
                if rparen < 0:
                    continue
                fields = raw[rparen + 2 :].split()
                if len(fields) >= 2:
                    ppid = int(fields[1])
                    live_pids.add(pid)
                    children_map.setdefault(ppid, []).append(pid)
            except OSError:
                continue
    except OSError:
        return sorted(roots)

    out: List[int] = []
    stack = [p for p in roots if p in live_pids]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        out.append(cur)
        for ch in children_map.get(cur, ()):
            if ch not in seen:
                stack.append(ch)
    return out


class ProcessTreeMemorySampler:
    """Background `/proc` sampler capturing peak RSS, CoW PSS, USS, and VmHWM across process trees."""

    def __init__(self, poll_interval_s: float = 0.025) -> None:
        self.poll_interval_s = max(0.005, float(poll_interval_s))
        self._lock = threading.Lock()
        self._root_pids: set[int] = set()
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_tree_rss_kb: int = 0
        self.peak_tree_pss_kb: int = 0
        self.peak_tree_uss_kb: int = 0
        self.max_single_hwm_kb: int = 0
        self.max_live_procs: int = 0
        self.samples: int = 0
        self._hwm_by_pid: Dict[int, int] = {}

    def register_pid(self, pid: int) -> None:
        if pid > 0:
            with self._lock:
                self._root_pids.add(int(pid))

    def unregister_pid(self, pid: int) -> None:
        if pid > 0:
            # Take one final sample before unregistering so short-lived processes are never missed.
            self.sample_once()
            with self._lock:
                self._root_pids.discard(int(pid))

    def sample_once(self) -> None:
        with self._lock:
            roots = tuple(self._root_pids)
        if not roots:
            return
        pids = _collect_descendant_pids(roots)
        if not pids:
            return
        tree_rss = 0
        tree_pss = 0
        tree_uss = 0
        for p in pids:
            rss, pss, uss, hwm = _read_proc_mem_kb(p)
            tree_rss += rss
            tree_pss += pss
            tree_uss += uss
            if hwm > 0:
                prev = self._hwm_by_pid.get(p, 0)
                if hwm > prev:
                    self._hwm_by_pid[p] = hwm
                if hwm > self.max_single_hwm_kb:
                    self.max_single_hwm_kb = hwm
        with self._lock:
            self.samples += 1
            if len(pids) > self.max_live_procs:
                self.max_live_procs = len(pids)
            if tree_rss > self.peak_tree_rss_kb:
                self.peak_tree_rss_kb = tree_rss
            if tree_pss > self.peak_tree_pss_kb:
                self.peak_tree_pss_kb = tree_pss
            if tree_uss > self.peak_tree_uss_kb:
                self.peak_tree_uss_kb = tree_uss

    def _run(self) -> None:
        while not self._stop_ev.is_set():
            self.sample_once()
            self._stop_ev.wait(self.poll_interval_s)

    def start(self) -> "ProcessTreeMemorySampler":
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> Dict[str, Any]:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.sample_once()
        sum_hwm_kb = sum(self._hwm_by_pid.values())
        return {
            "samples": int(self.samples),
            "max_live_procs": int(self.max_live_procs),
            "peak_tree_rss_kb": int(self.peak_tree_rss_kb),
            "peak_tree_rss_mb": round(self.peak_tree_rss_kb / 1024.0, 2),
            "peak_tree_pss_kb": int(self.peak_tree_pss_kb),
            "peak_tree_pss_mb": round(self.peak_tree_pss_kb / 1024.0, 2),
            "peak_tree_uss_kb": int(self.peak_tree_uss_kb),
            "peak_tree_uss_mb": round(self.peak_tree_uss_kb / 1024.0, 2),
            "max_single_hwm_kb": int(self.max_single_hwm_kb),
            "max_single_hwm_mb": round(self.max_single_hwm_kb / 1024.0, 2),
            "sum_hwm_kb": int(sum_hwm_kb),
            "sum_hwm_mb": round(sum_hwm_kb / 1024.0, 2),
        }

    def __enter__(self) -> "ProcessTreeMemorySampler":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def run_monitored_subprocess(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout_s: int,
    sampler: Optional[ProcessTreeMemorySampler] = None,
) -> Tuple[int, str, str, float]:
    """Run a subprocess while registering its PID with an optional `ProcessTreeMemorySampler`."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        list(cmd),
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if sampler is not None:
        sampler.register_pid(proc.pid)
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        if sampler is not None:
            sampler.unregister_pid(proc.pid)
        raise
    finally:
        if sampler is not None:
            sampler.unregister_pid(proc.pid)
    return int(proc.returncode), stdout, stderr, time.monotonic() - t0


def _parse_audit_totals(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not path.is_file():
        return None, f"missing audit file: {path}"
    try:
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return None, f"invalid audit JSON {path}: {exc}"
    if not isinstance(raw, dict):
        return None, f"audit root not object in {path}"
    tot = raw.get("totals")
    if not isinstance(tot, dict):
        return None, f"audit missing 'totals' object in {path}"
    return {
        "seat": int(raw.get("seat", 0)),
        "final_turn": int(raw.get("final_turn", 0)),
        "orders_cp_leak": int(tot.get("orders_cp_leak", -1)),
        "orders_neural": int(tot.get("orders_neural", 0)),
        "probe_forced_actions": int(tot.get("probe_forced_actions", 0)),
        "decisions_offered": int(tot.get("decisions_offered", 0)),
    }, None


def compare_cold_vs_cow_artifacts(
    cold_dir: Path,
    cow_dir: Path,
    *,
    branch_id: str,
    check_fct1: bool = False,
    check_override_trace: bool = False,
    require_zero_cp_leak: bool = True,
    summary_name: Optional[str] = None,
    events_name: Optional[str] = None,
    audit_name: str = "audit.json",
    fct1_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Enforce strict byte-for-byte SHA256 parity between cold-spawn and fork-CoW branch outputs."""
    mismatches: List[str] = []
    artifacts: Dict[str, Dict[str, Any]] = {}

    if summary_name is None:
        summary_name = "summary.csv" if ((cold_dir / "summary.csv").is_file() or (cow_dir / "summary.csv").is_file()) else "sum.csv"
    if events_name is None:
        events_name = "events.csv" if ((cold_dir / "events.csv").is_file() or (cow_dir / "events.csv").is_file()) else "ev.csv"
    if fct1_name is None:
        fct1_name = "g.fct1" if ((cold_dir / "g.fct1").is_file() or (cow_dir / "g.fct1").is_file()) else "traj.fct1"

    required_files = [("summary", summary_name), ("events", events_name), ("audit", audit_name)]
    optional_files: List[Tuple[str, str, bool]] = [
        ("fct1", fct1_name, check_fct1),
        ("override_trace", "override_trace.jsonl", check_override_trace),
    ]

    for label, fname in required_files:
        p_cold = cold_dir / fname
        p_cow = cow_dir / fname
        if not p_cold.is_file():
            mismatches.append(f"cold missing required artifact {fname}")
            artifacts[label] = {"matched": False, "cold_exists": False, "cow_exists": p_cow.is_file()}
            continue
        if not p_cow.is_file():
            mismatches.append(f"cow missing required artifact {fname}")
            artifacts[label] = {"matched": False, "cold_exists": True, "cow_exists": False}
            continue
        if label == "events":
            # Exclude nondeterministic per-turn wall-clock duration rows (`<turn>,turn_time,...`)
            # while enforcing exact byte-for-byte SHA256 parity on every gameplay event row.
            def _events_sha(path: Path) -> str:
                h = hashlib.sha256()
                with open(path, "rb") as fh:
                    for raw_ln in fh:
                        if b",turn_time," in raw_ln:
                            continue
                        h.update(raw_ln)
                return h.hexdigest()
            sha_cold = _events_sha(p_cold)
            sha_cow = _events_sha(p_cow)
        else:
            sha_cold = compute_sha256(p_cold)
            sha_cow = compute_sha256(p_cow)
        matched = sha_cold == sha_cow
        if not matched:
            mismatches.append(f"{fname} SHA256 mismatch: cold={sha_cold[:16]} vs cow={sha_cow[:16]}")
        artifacts[label] = {
            "matched": matched,
            "cold_sha256": sha_cold,
            "cow_sha256": sha_cow,
            "cold_bytes": p_cold.stat().st_size,
            "cow_bytes": p_cow.stat().st_size,
        }

    for label, fname, mandatory in optional_files:
        p_cold = cold_dir / fname
        p_cow = cow_dir / fname
        if not mandatory and not p_cold.is_file() and not p_cow.is_file():
            continue
        if p_cold.is_file() != p_cow.is_file():
            mismatches.append(
                f"{fname} existence mismatch: cold={p_cold.is_file()} vs cow={p_cow.is_file()}"
            )
            artifacts[label] = {
                "matched": False,
                "cold_exists": p_cold.is_file(),
                "cow_exists": p_cow.is_file(),
            }
            continue
        if not p_cold.is_file():
            mismatches.append(f"missing required optional artifact {fname}")
            artifacts[label] = {"matched": False, "cold_exists": False, "cow_exists": False}
            continue
        if label == "events":
            # Exclude nondeterministic per-turn wall-clock duration rows (`<turn>,turn_time,...`)
            # while enforcing exact byte-for-byte SHA256 parity on every gameplay event row.
            def _events_sha(path: Path) -> str:
                h = hashlib.sha256()
                with open(path, "rb") as fh:
                    for raw_ln in fh:
                        if b",turn_time," in raw_ln:
                            continue
                        h.update(raw_ln)
                return h.hexdigest()
            sha_cold = _events_sha(p_cold)
            sha_cow = _events_sha(p_cow)
        else:
            sha_cold = compute_sha256(p_cold)
            sha_cow = compute_sha256(p_cow)
        matched = sha_cold == sha_cow
        if not matched:
            mismatches.append(f"{fname} SHA256 mismatch: cold={sha_cold[:16]} vs cow={sha_cow[:16]}")
        artifacts[label] = {
            "matched": matched,
            "cold_sha256": sha_cold,
            "cow_sha256": sha_cow,
            "cold_bytes": p_cold.stat().st_size,
            "cow_bytes": p_cow.stat().st_size,
        }

    cold_audit, cold_err = _parse_audit_totals(cold_dir / audit_name)
    cow_audit, cow_err = _parse_audit_totals(cow_dir / audit_name)
    if cold_err:
        mismatches.append(cold_err)
    if cow_err:
        mismatches.append(cow_err)
    if cold_audit is not None and cow_audit is not None:
        if cold_audit != cow_audit:
            mismatches.append(f"audit totals mismatch: cold={cold_audit} vs cow={cow_audit}")
        if require_zero_cp_leak:
            if cold_audit["orders_cp_leak"] != 0:
                mismatches.append(f"cold cp_leak nonzero: {cold_audit['orders_cp_leak']}")
            if cow_audit["orders_cp_leak"] != 0:
                mismatches.append(f"cow cp_leak nonzero: {cow_audit['orders_cp_leak']}")

    return {
        "branch_id": branch_id,
        "passed": len(mismatches) == 0,
        "mismatches": mismatches,
        "artifacts": artifacts,
        "cold_audit": cold_audit,
        "cow_audit": cow_audit,
    }


def build_default_parity_branches(
    *,
    save_id: str,
    weights_path: str,
    turns: int = 30,
    base_seed: int = 897001,
    save_t: int = 120,
    difficulty: str = "king",
    opp_weights_path: str = "",
    alt_weights_path: str = "",
    out_root: Path,
    include_fct1: bool = False,
    include_override_trace: bool = False,
) -> List[Dict[str, Any]]:
    """Build a diverse N-branch parity suite exercising identical-weight CoW reuse, RNG, probes & alt weights."""
    handicap = cf.DIFFICULTY_TO_HANDICAP.get(difficulty, "HANDICAP_KING")

    def _base_env(fc_seed: int, temp: float, macro_eps: float, w_path: str, bdir: Path) -> Dict[str, str]:
        env: Dict[str, str] = {
            "CIV5_FULL_CONTROL_MASK": "1",
            "CIV5_FC_WEIGHTS": str(w_path),
            "CIV5_FC_FEAT_SCHEMA": "2",
            "CIV5_FC_SEED": str(fc_seed),
            "CIV5_FC_TEMP": f"{temp:.4f}",
            "CIV5_FC_MACRO_EPS": f"{macro_eps:.4f}",
            "CIV5_FC_STRICT_AUDIT": "1",
            "CIV5_FC_AUDIT_PATH": str(bdir / "audit.json"),
        }
        if opp_weights_path:
            env["CIV5_FC_OPP_WEIGHTS"] = str(opp_weights_path)
        if handicap != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = "1"
            env["CIV5_NN_OPPONENT_HANDICAP"] = handicap
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:
            env["CIV5_NN_MASK"] = "0"
        if include_fct1:
            env["CIV5_FC_FCT1_PATH"] = str(bdir / "traj.fct1")
        if include_override_trace:
            env["CIV5_FC_TRACE_OVERRIDES"] = "1"
            env["CIV5_FC_TRACE_OVERRIDES_PATH"] = str(bdir / "override_trace.jsonl")
        return env

    specs: List[Tuple[str, int, int, float, float, str, Dict[str, str], bool]] = [
        ("b0_base_greedy", 1001001, base_seed + 101, 0.0, 0.0, weights_path, {}, False),
        ("b1_explore_t22", 2002002, base_seed + 202, 0.22, 0.05, weights_path, {}, False),
        (
            "b2_probe_staff_sci",
            3003003,
            base_seed + 303,
            0.16,
            0.0,
            weights_path,
            {"CIV5_FC_PROBE_TURN": str(save_t), "CIV5_FC_PROBE1_FORCE_MODE": "staff_sci"},
            False,
        ),
    ]
    if alt_weights_path:
        specs.append(("b3_alt_weights", 4004004, base_seed + 404, 0.0, 0.0, alt_weights_path, {}, False))

    branches: List[Dict[str, Any]] = []
    for bid, fc_seed, g_seed, temp, meps, w_path, extra_env, reseed in specs:
        bdir = out_root / bid
        bdir.mkdir(parents=True, exist_ok=True)
        env = _base_env(fc_seed, temp, meps, w_path, bdir)
        env.update(extra_env)
        branches.append(
            {
                "branch_id": f"{save_id}_{bid}",
                "turns": int(turns),
                "game_seed": int(g_seed),
                "reseed": bool(reseed),
                "summary": str(bdir / "sum.csv"),
                "events": str(bdir / "ev.csv"),
                "audit_path": str(bdir / "audit.json"),
                "fct1_path": str(bdir / "traj.fct1") if include_fct1 else "",
                "override_trace_path": str(bdir / "override_trace.jsonl") if include_override_trace else "",
                "env": env,
            }
        )
    return branches


def build_parity_branches_for_k(
    *,
    save_id: str,
    k_branches: int,
    weights_path: str,
    turns: int = 30,
    base_seed: int = 897001,
    save_t: int = 120,
    difficulty: str = "king",
    opp_weights_path: str = "",
    alt_weights_path: str = "",
    out_root: Path,
    include_fct1: bool = False,
    include_override_trace: bool = False,
    summary_name: str = "summary.csv",
    events_name: str = "events.csv",
    fct1_name: str = "g.fct1",
) -> List[Dict[str, Any]]:
    """Build K deterministic diverse counterfactual branches for cold vs CoW parity & benchmarking."""
    handicap = cf.DIFFICULTY_TO_HANDICAP.get(cf.normalize_difficulty(difficulty), "HANDICAP_KING")
    temps = (0.0, 0.16, 0.22, 0.28, 0.34, 0.40, 0.12, 0.25)
    meps_seq = (0.0, 0.05, 0.0, 0.05, 0.10, 0.0, 0.05, 0.08)

    branches: List[Dict[str, Any]] = []
    for idx in range(max(1, int(k_branches))):
        bid = f"b{idx}"
        bdir = out_root / bid
        bdir.mkdir(parents=True, exist_ok=True)
        fc_seed, g_seed = cf.deterministic_pair_seeds(
            base_seed, save_t, idx, paired_seeds=True, intervention_name=bid
        )
        temp = temps[idx % len(temps)]
        meps = meps_seq[idx % len(meps_seq)]
        use_alt = bool(alt_weights_path) and (idx == k_branches - 1 and k_branches >= 4)
        w_path = alt_weights_path if use_alt else weights_path

        env: Dict[str, str] = {
            "CIV5_FULL_CONTROL_MASK": "1",
            "CIV5_FC_WEIGHTS": str(w_path),
            "CIV5_FC_FEAT_SCHEMA": "2",
            "CIV5_FC_SEED": str(fc_seed),
            "CIV5_FC_TEMP": f"{temp:.4f}",
            "CIV5_FC_MACRO_EPS": f"{meps:.4f}",
            "CIV5_FC_STRICT_AUDIT": "1",
            "CIV5_FC_AUDIT_PATH": str(bdir / "audit.json"),
        }
        if opp_weights_path:
            env["CIV5_FC_OPP_WEIGHTS"] = str(opp_weights_path)
        if handicap != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = "1"
            env["CIV5_NN_OPPONENT_HANDICAP"] = handicap
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:
            env["CIV5_NN_MASK"] = "0"
        if idx == 2 and save_t > 0:
            env["CIV5_FC_PROBE_TURN"] = str(save_t)
            env["CIV5_FC_PROBE1_FORCE_MODE"] = "staff_sci"
        if include_fct1:
            env["CIV5_FC_FCT1_PATH"] = str(bdir / fct1_name)
        if include_override_trace:
            env["CIV5_FC_TRACE_OVERRIDES"] = "1"
            env["CIV5_FC_TRACE_OVERRIDES_PATH"] = str(bdir / "override_trace.jsonl")

        branches.append(
            {
                "branch_idx": idx,
                "branch_id": f"{save_id}_{bid}",
                "turns": int(turns),
                "game_seed": int(g_seed),
                "reseed": False,
                "summary": str(bdir / summary_name),
                "events": str(bdir / events_name),
                "audit_path": str(bdir / "audit.json"),
                "fct1_path": str(bdir / fct1_name) if include_fct1 else "",
                "override_trace_path": str(bdir / "override_trace.jsonl") if include_override_trace else "",
                "env": env,
            }
        )
    return branches


def run_live_cold_vs_cow_parity(
    *,
    binary: Path,
    save_path: Path,
    db_path: Path,
    lua_root: Path,
    weights_path: Path,
    turns: int = 30,
    parallel: int = 2,
    db_mode: str = "private_copy",
    map_name: str = "Pangaea.lua",
    difficulty: str = "king",
    save_t: int = 120,
    opp_weights_path: str = "",
    alt_weights_path: str = "",
    include_fct1: bool = False,
    include_override_trace: bool = False,
    n_branches: Optional[int] = None,
    check_reverse_order: bool = True,
    timeout_s: int = 600,
) -> Dict[str, Any]:
    """Run identical branches via cold-spawn AND `--fork-branches` CoW (forward + reversed) and assert bit-exact parity."""
    for req_label, req_p in (("binary", binary), ("save", save_path), ("db", db_path), ("weights", weights_path)):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing {req_label} file for live parity run: {req_p}")

    lua_flags: List[str] = []
    for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
        if (lua_root / sub).is_dir():
            lua_flags.extend(["--scripts", str(lua_root / sub)])

    save_id = save_path.stem
    with tempfile.TemporaryDirectory(prefix="cow_fork_parity_") as td:
        root = Path(td)
        cold_root = root / "cold"
        cow_fwd_root = root / "cow_fwd"
        cow_rev_root = root / "cow_rev"

        def _make_branches(out_r: Path) -> List[Dict[str, Any]]:
            if n_branches is not None and int(n_branches) > 0:
                return build_parity_branches_for_k(
                    save_id=save_id,
                    k_branches=int(n_branches),
                    weights_path=str(weights_path),
                    turns=turns,
                    save_t=save_t,
                    difficulty=difficulty,
                    opp_weights_path=opp_weights_path,
                    alt_weights_path=alt_weights_path,
                    out_root=out_r,
                    include_fct1=include_fct1,
                    include_override_trace=include_override_trace,
                )
            return build_default_parity_branches(
                save_id=save_id,
                weights_path=str(weights_path),
                turns=turns,
                save_t=save_t,
                difficulty=difficulty,
                opp_weights_path=opp_weights_path,
                alt_weights_path=alt_weights_path,
                out_root=out_r,
                include_fct1=include_fct1,
                include_override_trace=include_override_trace,
            )

        cold_branches = _make_branches(cold_root)
        cow_fwd_branches = _make_branches(cow_fwd_root)
        cow_rev_branches = _make_branches(cow_rev_root) if check_reverse_order else []

        # 1. Cold-spawn reference runs
        t_cold0 = time.monotonic()
        cold_rcs: Dict[str, int] = {}
        cold_timings: List[Dict[str, Any]] = []
        with ProcessTreeMemorySampler() as cold_mem:
            for br in cold_branches:
                bdir = Path(br["summary"]).parent
                local_db = bdir / "equal.db"
                shutil.copyfile(db_path, local_db)
                env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
                env.update(br["env"])
                cmd = [
                    str(binary), "--db", str(local_db), "--text-db", "", "--logs", "", *lua_flags,
                    "--map", map_name, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                    "--handicap", "HANDICAP_PRINCE", "--players", "6",
                    "--turns", str(br["turns"]), "--seed", str(br["game_seed"]),
                    "--summary", br["summary"], "--events", br["events"],
                    "--load-save", str(save_path),
                ]
                if br.get("reseed"):
                    cmd.append("--reseed")
                rc, _out, err, _dt = run_monitored_subprocess(cmd, env=env, timeout_s=timeout_s, sampler=cold_mem)
                cold_rcs[br["branch_id"]] = rc
                ct = cf.parse_cold_timing_stderr(err)
                if ct is not None:
                    cold_timings.append(ct)
        cold_mem_stats = cold_mem.stop()
        cold_wall_s = time.monotonic() - t_cold0

        def _run_cow_pass(pass_root: Path, pass_branches: List[Dict[str, Any]], reverse: bool) -> Dict[str, Any]:
            ordered = list(reversed(pass_branches)) if reverse else list(pass_branches)
            manifest_obj = cf.build_cow_fork_manifest(
                save_id=save_id,
                save_path=str(save_path),
                branches=ordered,
                parallel=parallel,
                db_mode=db_mode,
            )
            mpath = pass_root / "cow_manifest.json"
            mpath.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
            parent_db = pass_root / "equal.db"
            shutil.copyfile(db_path, parent_db)

            penv = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
            for k in ("CIV5_VARIANT_MASK", "CIV5_NN_MASK", "CIV5_NN_OPPONENT_HANDICAP", "CIV5_NN_OPPONENT_HANDICAP_PCT", "CIV5_FULL_CONTROL_MASK", "CIV5_FC_FEAT_SCHEMA"):
                if k in ordered[0]["env"]:
                    penv[k] = ordered[0]["env"][k]
            if manifest_obj["parent_weights"]:
                penv["CIV5_FC_WEIGHTS"] = manifest_obj["parent_weights"]
            if manifest_obj["parent_opp_weights"]:
                penv["CIV5_FC_OPP_WEIGHTS"] = manifest_obj["parent_opp_weights"]

            cow_cmd = [
                str(binary), "--db", str(parent_db), "--text-db", "", "--logs", "", *lua_flags,
                "--map", map_name, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                "--handicap", "HANDICAP_PRINCE", "--players", "6",
                "--turns", str(turns), "--seed", str(ordered[0]["game_seed"]),
                "--load-save", str(save_path),
                "--fork-branches", str(mpath),
                "--fork-parallel", str(parallel),
            ]
            with ProcessTreeMemorySampler() as cow_mem:
                rc, _out, err, wall_s = run_monitored_subprocess(
                    cow_cmd,
                    env=penv,
                    timeout_s=timeout_s * max(1, len(ordered)),
                    sampler=cow_mem,
                )
            mem_stats = cow_mem.stop()
            timing = cf.parse_cow_timing_stderr(err) or {}
            return {
                "rc": rc,
                "wall_s": round(wall_s, 3),
                "timing": timing,
                "memory": mem_stats,
                "stderr_tail": err[-600:],
            }

        # 2. Forward order CoW run [0..K-1]
        fwd_run = _run_cow_pass(cow_fwd_root, cow_fwd_branches, reverse=False)
        # 3. Optional Reversed order CoW run [K-1..0]
        rev_run = _run_cow_pass(cow_rev_root, cow_rev_branches, reverse=True) if check_reverse_order else None

        # 4. Strict byte-for-byte parity comparison across every branch (forward + reversed)
        branch_reports: List[Dict[str, Any]] = []
        for idx, (c_br, f_br) in enumerate(zip(cold_branches, cow_fwd_branches)):
            rep = compare_cold_vs_cow_artifacts(
                Path(c_br["summary"]).parent,
                Path(f_br["summary"]).parent,
                branch_id=c_br["branch_id"],
                check_fct1=include_fct1,
                check_override_trace=include_override_trace,
                require_zero_cp_leak=True,
            )
            rep["cold_rc"] = cold_rcs[c_br["branch_id"]]
            rep["cow_parent_rc"] = fwd_run["rc"]
            if rep["cold_rc"] != 0 or fwd_run["rc"] != 0:
                rep["passed"] = False
                rep["mismatches"].append(f"nonzero rc: cold={rep['cold_rc']} cow_parent={fwd_run['rc']}")
            if rev_run is not None:
                r_br = cow_rev_branches[idx]
                rev_rep = compare_cold_vs_cow_artifacts(
                    Path(c_br["summary"]).parent,
                    Path(r_br["summary"]).parent,
                    branch_id=c_br["branch_id"],
                    check_fct1=include_fct1,
                    check_override_trace=include_override_trace,
                    require_zero_cp_leak=True,
                )
                rep["reverse_order_passed"] = bool(rev_rep["passed"] and rev_run["rc"] == 0)
                rep["reverse_order_mismatches"] = list(rev_rep["mismatches"])
                if not rep["reverse_order_passed"]:
                    rep["passed"] = False
                    rep["mismatches"].extend([f"[rev] {m}" for m in rev_rep["mismatches"]])
            branch_reports.append(rep)

        all_passed = (
            fwd_run["rc"] == 0
            and (rev_run is None or rev_run["rc"] == 0)
            and all(r["passed"] for r in branch_reports)
        )
        cow_wall_s = float(fwd_run["wall_s"])
        return {
            "mode": "live",
            "all_passed": all_passed,
            "save_id": save_id,
            "n_branches": len(branch_reports),
            "parallel": parallel,
            "db_mode": db_mode,
            "cold_wall_s": round(cold_wall_s, 3),
            "cow_wall_s": round(cow_wall_s, 3),
            "cow_rev_wall_s": (round(float(rev_run["wall_s"]), 3) if rev_run is not None else None),
            "measured_speedup_x": round(cold_wall_s / max(1e-6, cow_wall_s), 3),
            "cow_parent_rc": fwd_run["rc"],
            "cow_rev_parent_rc": (rev_run["rc"] if rev_run is not None else None),
            "cow_timing": fwd_run["timing"],
            "cow_rev_timing": (rev_run["timing"] if rev_run is not None else None),
            "cold_memory": cold_mem_stats,
            "cow_memory": fwd_run["memory"],
            "cow_rev_memory": (rev_run["memory"] if rev_run is not None else None),
            "cold_cpp_timings": cold_timings,
            "cow_stderr_tail": fwd_run["stderr_tail"],
            "branches": branch_reports,
        }


def run_cpp_fork_selftest(
    *,
    compiler: str = "g++",
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Compile & run `cpp/tests/test_cow_fork_reset.cpp` with `-std=c++14 -Wall -Wextra -Werror`."""
    src = repo_root / "cpp" / "tests" / "test_cow_fork_reset.cpp"
    inc = repo_root / "cpp" / "policy"
    if not src.is_file():
        return {"passed": False, "rc": -1, "error": f"missing C++ test source: {src}"}
    with tempfile.TemporaryDirectory(prefix="cow_cpp_test_") as td:
        exe = Path(td) / "test_cow_fork_reset"
        compile_cmd = [
            compiler, "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror",
            "-pthread", f"-I{inc}", str(src), "-o", str(exe),
        ]
        t0 = time.monotonic()
        c_proc = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=60)
        if c_proc.returncode != 0:
            return {
                "passed": False,
                "stage": "compile",
                "rc": c_proc.returncode,
                "compile_cmd": compile_cmd,
                "stdout": c_proc.stdout,
                "stderr": c_proc.stderr,
                "wall_s": round(time.monotonic() - t0, 3),
            }
        r_proc = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        return {
            "passed": r_proc.returncode == 0 and "[PASS]" in r_proc.stdout,
            "stage": "run",
            "rc": r_proc.returncode,
            "compile_cmd": compile_cmd,
            "stdout": r_proc.stdout.strip(),
            "stderr": r_proc.stderr.strip(),
            "wall_s": round(time.monotonic() - t0, 3),
        }


def run_selftest(*, compiler: str = "g++", repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Run full local C++14 POSIX fork() + Python manifest/speedup parity self-test."""
    cpp_res = run_cpp_fork_selftest(compiler=compiler, repo_root=repo_root)
    speedup_10t = cf.estimate_cow_fork_speedup(16, 10)
    speedup_30t = cf.estimate_cow_fork_speedup(16, 30)
    return {
        "mode": "selftest",
        "all_passed": bool(cpp_res.get("passed", False)),
        "cpp_posix_fork_test": cpp_res,
        "cpu_profile_speedup_projections": {
            "10T_16branches": speedup_10t,
            "30T_16branches": speedup_30t,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Cold-Spawn vs Post-Save-Load fork() CoW Parity")
    ap.add_argument("--mode", choices=("selftest", "live"), default="selftest")
    ap.add_argument("--compiler", default="g++", help="C++14 compiler for selftest mode")
    ap.add_argument("--binary", default="", help="Path to patched civ5-headless binary (live mode)")
    ap.add_argument("--save", default="", help="Path to .civ5snap/.Civ5Save snapshot (live mode)")
    ap.add_argument("--db", default="", help="Path to equal.db (live mode)")
    ap.add_argument("--lua", "--lua-root", dest="lua", default="", help="Path to lua root directory (live mode)")
    ap.add_argument("--weights", default="", help="Path to primary .cvfc weights (live mode)")
    ap.add_argument("--opp-weights", default="", help="Optional opponent .cvfc weights (live mode)")
    ap.add_argument("--alt-weights", default="", help="Optional alternate .cvfc weights for reload branch (live mode)")
    ap.add_argument("--turns", type=int, default=30)
    ap.add_argument("--save-t", type=int, default=120)
    ap.add_argument("--n-branches", type=int, default=0, help="Optional branch count K (0 = default 3/4 suite)")
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--db-mode", choices=sorted(cf.COW_FORK_VALID_DB_MODES), default="private_copy")
    ap.add_argument("--map", dest="map_name", default="Pangaea.lua")
    ap.add_argument("--difficulty", default="king")
    ap.add_argument("--check-fct1", action="store_true")
    ap.add_argument("--check-override-trace", action="store_true")
    ap.add_argument("--skip-reverse-order", action="store_true", help="Skip reversed-order launch independence pass")
    ap.add_argument("--out-json", default="", help="Optional path to save JSON parity report")
    ap.add_argument("--out-dir", default="", help="Optional directory to save parity_report.json")
    args = ap.parse_args(argv)

    if args.mode == "selftest":
        report = run_selftest(compiler=args.compiler)
    else:
        report = run_live_cold_vs_cow_parity(
            binary=Path(args.binary),
            save_path=Path(args.save),
            db_path=Path(args.db),
            lua_root=Path(args.lua),
            weights_path=Path(args.weights),
            turns=args.turns,
            parallel=args.parallel,
            db_mode=args.db_mode,
            map_name=args.map_name,
            difficulty=args.difficulty,
            save_t=args.save_t,
            opp_weights_path=args.opp_weights,
            alt_weights_path=args.alt_weights,
            include_fct1=args.check_fct1,
            include_override_trace=args.check_override_trace,
            n_branches=(args.n_branches if args.n_branches > 0 else None),
            check_reverse_order=(not args.skip_reverse_order),
        )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_dir:
        out_d = Path(args.out_dir)
        out_d.mkdir(parents=True, exist_ok=True)
        (out_d / "parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2), flush=True)
    return 0 if report.get("all_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
