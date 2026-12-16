#!/usr/bin/env python3
"""Deterministic Cloud Research Director Supervisor for civ5-controller.

Runs independently of any laptop or interactive tmux session (intended for OS cron
every 10-15 minutes with exclusive flock). Responsibilities:
  1. Single-director mutual exclusion via `flock` (`runs/director_supervisor.lock`).
  2. Budget safety: refuses to dispatch research turns if `runs/BUDGET_HALT.lock` exists.
  3. Structured trigger detection (zero spinner scraping):
     - Newly finished / halted / quarantined online RL waves (`runs/online_rl/*/manifest.json`)
     - Newly logged open bugs in `runs/scientific_registry.db`
     - Idle fleet with remaining budget (no active training wave)
     - Periodic rotating 8-surface adversarial audit (every `--audit-interval-hours`)
  4. Authorized multi-provider CLI failover (`agy` -> `claude` -> `codex`) with bounded
     timeouts, persistent state (`runs/director_state.json`), and safe fallback if all
     providers are unavailable (never disrupts running validated training or infra guard).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fc_council_runner as council  # noqa: E402
from fc_lab_coord import list_active_claims, write_json_atomic  # noqa: E402
import fc_lab_memory as lab_mem  # noqa: E402
import fc_specialist_analysts as specialists  # noqa: E402

_DETECTED_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONTROLLER_FALLBACK_ROOT = Path("/home/guido/civ")
REPO_ROOT = (
    _DETECTED_REPO_ROOT
    if (_DETECTED_REPO_ROOT / "scripts").is_dir()
    else (_CONTROLLER_FALLBACK_ROOT if _CONTROLLER_FALLBACK_ROOT.is_dir() else _DETECTED_REPO_ROOT)
)

ROTATING_AUDIT_SURFACES: Tuple[str, ...] = council.BUG_AUDIT_SURFACES
METHOD_ROI_FAMILIES: Tuple[str, ...] = council.METHOD_ROI_FAMILIES
HYPERBAND_RUNG_PROTOCOL: str = council.HYPERBAND_RUNG_PROTOCOL
classify_method_family = council.classify_method_family
compute_method_roi_ledger = council.compute_method_roi_ledger
format_method_roi_and_hyperband_block = council.format_method_roi_and_hyperband_block

PROVIDER_FAILURE_MARKERS: Tuple[str, ...] = (
    "individual quota reached",
    "quota exceeded",
    "rate limit exceeded",
    "too many requests",
    "authentication required",
    "not logged in",
    "please log in",
    "invalid api key",
)

DEFAULT_PROVIDERS: Tuple[str, ...] = ("agy", "claude", "codex")


@dataclasses.dataclass
class DirectorConfig:
    repo_dir: Path = REPO_ROOT
    runs_dir: Optional[Path] = None
    registry_db: Optional[Path] = None
    handoff_path: Optional[Path] = None
    state_path: Optional[Path] = None
    lock_path: Optional[Path] = None
    logs_dir: Optional[Path] = None
    budget_halt_lock_path: Optional[Path] = None
    budget_state_path: Optional[Path] = None
    providers: Tuple[str, ...] = DEFAULT_PROVIDERS
    turn_timeout_sec: int = 1800
    provider_cooldown_sec: float = 3600.0
    audit_interval_hours: float = 4.0
    scientific_council_interval_sec: float = 7200.0
    active_manifest_stale_sec: float = 2700.0
    max_finished_age_hours: float = 24.0
    min_dispatch_cooldown_sec: float = 120.0
    enable_councils: bool = True
    async_councils: bool = True
    enable_specialists: bool = True

    def __post_init__(self) -> None:
        self.runs_dir = self.runs_dir or (self.repo_dir / "runs")
        self.registry_db = self.registry_db or (self.runs_dir / "scientific_registry.db")
        self.handoff_path = self.handoff_path or (self.runs_dir / "HANDOFF.md")
        self.state_path = self.state_path or (self.runs_dir / "director_state.json")
        self.lock_path = self.lock_path or (self.runs_dir / "director_supervisor.lock")
        self.logs_dir = self.logs_dir or (self.runs_dir / "director_logs")
        self.budget_halt_lock_path = self.budget_halt_lock_path or (self.runs_dir / "BUDGET_HALT.lock")
        self.budget_state_path = self.budget_state_path or (self.runs_dir / "budget_state.json")


STRUCTURAL_LEAP_ISLANDS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "bm1_prewar_critic_router_search",
        "benchmark": "BM1",
        "budget_cap_usd": 60.0,
        "summary": "Pre-war arb1226 cap_risk_50t/20t 3-tier FoW router (Green=champ, Amber=defensive override 30-50T pre-DOW, Red=TACTICS=6) + optional Gate-S0 ($12, >62% pairwise) selective piKL/Gumbel search",
        "kill_criterion": "Cap loss drop <10pp or flat Imm WR at $23 screen; halt search if Gate-S0 pairwise acc <0.62.",
    },
    {
        "id": "bm2_fresh_init_v18_capacity_distill",
        "benchmark": "BM2",
        "budget_cap_usd": 60.0,
        "summary": "Fresh-init wider/deeper PureCivFormer (d_model=192 or +1 block 5W+2A, v18 d_world_in=32) kickstarted from critic-gated dual teacher (arb1186/1195 when cap_risk_50t>0.35 else champ), KL beta 0.50->0.02",
        "kill_criterion": "Abort d_model=192 at $25 (iter 10) if Emp WR <28% or Deity cap-loss drop <12pp without holding SS parts within -5; fall back to 5W+2A.",
    },
    {
        "id": "bm2_dapo_refreset_pbrs_online_rl",
        "benchmark": "BM2",
        "budget_cap_usd": 45.0,
        "summary": "DAPO Clip-Higher (0.16/0.30) + Dr.GRPO (no std div) + dynamic sampling + periodic KL reference resets (every 5 promoted iters) + clipped policy-invariant arb1226 PBRS",
        "kill_criterion": "Halt at $20 (8 iters) if t100_cities <2.6, Deity cap-loss drop <10pp, or Imm WR drops >4pp.",
    },
    {
        "id": "v18_multi_victory_culture_diplo",
        "benchmark": "BM1+BM2",
        "budget_cap_usd": 35.0,
        "summary": "Certify v18b Mode-B (d_world_in=32 FoW-legal Culture/Tourism + uncapped CS-gift Diplomacy) to break 98-100% Science lock-in",
        "kill_criterion": "Halt if non-Science attempts remain <15% or Mode-B parity/FoW cert stays blocked >2 focused turns.",
    },
    {
        "id": "bm2_plan_macro_32plan_rollouts",
        "benchmark": "BM2",
        "budget_cap_usd": 35.0,
        "summary": "Explicit [PLAN] macro-conditioned rollouts (4-City Science / Anti-DoW Defense / Diplo CS-Gift / Culture) or Native 32-Plan macro discovery",
        "kill_criterion": "Halt at $15 (6 iters) if 4-City mode fails t100_cities >3.2 at >=baseline Imm WR.",
    },
)


def _is_live_promotion_resolution(record: Mapping[str, Any]) -> bool:
    """Return True ONLY on a genuine live closed-loop PROMOTE (never an offline proxy pass)."""
    return council._is_live_promotion_event(record)


def infer_basin_id(
    tag: str,
    hypothesis: str = "",
    cmd: str = "",
    *,
    explicit_basin: Optional[str] = None,
) -> str:
    """Fingerprint an experiment's structural basin: `(arch_sig, parent_lineage, engine_ver, victory_mode)`."""
    if explicit_basin and str(explicit_basin).strip():
        return str(explicit_basin).strip()
    blob = f"{tag} {hypothesis} {cmd}".lower()
    if any(tok in blob for tok in ("d192", "d_model=192", "d_model_192", "wider")):
        arch = "d192_wider"
    elif any(tok in blob for tok in ("5w2a", "depth_expansion", "plus1_block", "+1 block", "world_layers=5")):
        arch = "5w2a_d128"
    elif any(tok in blob for tok in ("prewar", "critic_router", "risk_router", "gumbel", "pikl", "tactsearch", "bm1_router")):
        arch = "bm1_router_search"
    elif any(tok in blob for tok in ("native_32plan", "32_plan", "32plan", "plan_macro", "plan_conditioned")):
        arch = "plan32_macro"
    else:
        arch = "2.19m_d128"

    if any(tok in blob for tok in ("fresh_init", "kickstart", "scratch_student")):
        lineage = "fresh_init"
    elif any(tok in blob for tok in ("dapo", "clip_higher", "ref_reset", "pbrs")):
        lineage = "dapo_reset"
    elif arch == "bm1_router_search":
        lineage = "arb1226_router"
    elif arch == "plan32_macro":
        lineage = "macro_plan"
    else:
        lineage = "tight_awr_perm"

    engine = "v18" if any(tok in blob for tok in ("v18", "d32", "d_world_in=32", "multi_victory")) else "v17"
    if engine == "v18" or any(tok in blob for tok in ("culture", "tourism", "multi_victory", "diplo_win", "domination")):
        victory = "multi"
    else:
        victory = "science"
    return f"{arch}:{lineage}:{engine}:{victory}"


def infer_job_tier(
    job: Mapping[str, Any],
    *,
    tag: str = "",
    hypothesis: str = "",
    cmd: str = "",
) -> str:
    """Classify a job as `LEAP` (changes >=1 structural axis) or `EXPLOIT` (local tweak in current basin)."""
    explicit = str(job.get("tier") or "").strip().upper()
    # Neither a version in a filename nor a self-assigned tier/basin is a change.
    if explicit == "EXPLOIT":
        return "EXPLOIT"
    evidence = " ".join(str(v or "") for v in (
        tag or job.get("tag"), job.get("id"), hypothesis or job.get("hypothesis"), cmd or job.get("cmd")
    )).lower()
    if re.search(r"(?:lr|learning[ _-]rate)[ _-]only", evidence):
        return "EXPLOIT"
    basin = infer_basin_id(evidence.replace("v18", ""))
    return "EXPLOIT" if basin == "2.19m_d128:tight_awr_perm:v17:science" else "LEAP"


def _is_proxy_motivated_job(tag: str, hypothesis: str = "", cmd: str = "") -> bool:
    blob = f"{tag} {hypothesis} {cmd}".lower()
    return any(tok in blob for tok in ("cppo", "critic_awr", "offline_exit", "causal_gate", "delta_mid", "sub12", "ta040", "terminal_alpha", "proxy", "holdout_causal"))


def compute_basin_ledger(
    runs_dir: Path,
    *,
    max_runs_without_promote: int = 6,
    max_spend_without_promote_usd: float = 20.0,
) -> Dict[str, Any]:
    """Track non-promoted runs & spend per structural `basin_id`.

    Counters reset ONLY on a genuine live closed-loop `PROMOTE` (never an offline proxy pass).
    Any basin exceeding `max_runs_without_promote` or `max_spend_without_promote_usd` is auto-retired
    for `EXPLOIT` jobs; only a `LEAP` changing >=1 structural axis opens a new basin.
    """
    predicts, resolves = _load_prediction_ledger(runs_dir)
    basins: Dict[str, Dict[str, Any]] = {}
    for r in resolves:
        pid = str(r.get("pred_id") or "")
        pred = predicts.get(pid) or {}
        tag = str(r.get("tag") or pred.get("tag") or "")
        hyp = str(pred.get("hypothesis") or r.get("hypothesis") or "")
        explicit_b = r.get("basin_id") or pred.get("basin_id")
        bid = infer_basin_id(tag, hyp, explicit_basin=str(explicit_b) if explicit_b else None)
        entry = basins.setdefault(
            bid,
            {
                "basin_id": bid,
                "runs_since_promote": 0,
                "spend_since_promote_usd": 0.0,
                "total_runs": 0,
                "live_promotions": 0,
                "retired": False,
            },
        )
        entry["total_runs"] += 1
        cost = max(0.0, float(r.get("actual_cost_usd") or 0.0))
        if _is_live_promotion_resolution(r):
            entry["live_promotions"] += 1
            entry["runs_since_promote"] = 0
            entry["spend_since_promote_usd"] = 0.0
        elif r.get("confounded") is not True:
            entry["runs_since_promote"] += 1
            entry["spend_since_promote_usd"] = round(float(entry["spend_since_promote_usd"]) + cost, 2)

    retired_basins: List[str] = []
    for bid, entry in basins.items():
        if (
            int(entry["runs_since_promote"]) >= int(max_runs_without_promote)
            or float(entry["spend_since_promote_usd"]) >= float(max_spend_without_promote_usd)
        ):
            entry["retired"] = True
            retired_basins.append(bid)
    return {
        "basins": basins,
        "retired_basins": sorted(retired_basins),
        "max_runs_without_promote": int(max_runs_without_promote),
        "max_spend_without_promote_usd": float(max_spend_without_promote_usd),
    }


def compute_o2_proxy_circuit_breaker(runs_dir: Path, *, recent_window: int = 12) -> Dict[str, Any]:
    """Offline-to-Live (O2) Goodhart Circuit Breaker.

    Tracks consecutive high-proxy / <=0pp live flops across recent resolved predictions.
    Quarantines offline proxies after >=2 consecutive live flops so proxy seduction cannot
    hijack cloud budget until a live paired transfer test re-validates the proxy.
    """
    predicts, resolves = _load_prediction_ledger(runs_dir)
    window = resolves[-max(1, int(recent_window)) :]
    consecutive_proxy_flops = 0
    proxy_evals = 0
    proxy_agreements = 0
    flop_tags: List[str] = []
    for r in reversed(window):
        if r.get("confounded") is True:
            continue
        pid = str(r.get("pred_id") or "")
        pred = predicts.get(pid) or {}
        tag = str(r.get("tag") or pred.get("tag") or "")
        hyp = str(pred.get("hypothesis") or r.get("hypothesis") or "")
        obs = str(r.get("observed_metric") or "")
        is_proxy_run = _is_proxy_motivated_job(tag, hyp, obs)
        if not is_proxy_run:
            continue
        # Judge the result, never the proposed screen or a method name like CPPO.
        live = r.get("live_eval")
        if live is None:
            live = bool(re.search(
                r"\blive[ _-](?:eval|screen|pairs?|games?)\b|\d+\s*(?:pairs?|pp)\b|"
                r"\b(?:emperor|immortal|deity|king)\s+\d+/\d+", obs, re.I
            )) and not re.search(r"\b(?:offline|holdout|screen only)\b", obs, re.I)
        if live is not True:
            continue
        proxy_evals += 1
        live_ok = _is_live_promotion_resolution(r) or (r.get("succeeded") is True and "falsified" not in obs.lower())
        if live_ok:
            proxy_agreements += 1
            break
        consecutive_proxy_flops += 1
        flop_tags.append(tag or pid)
    o2_corr = round(proxy_agreements / float(proxy_evals), 3) if proxy_evals > 0 else None
    quarantined = bool(consecutive_proxy_flops >= 2 or (proxy_evals >= 4 and (o2_corr or 0.0) < 0.30))
    return {
        "proxy_quarantined": quarantined,
        "consecutive_proxy_flops": consecutive_proxy_flops,
        "proxy_live_evals": proxy_evals,
        "o2_sign_agreement": o2_corr,
        "recent_flop_tags": flop_tags[:4],
        "quarantine_cost_cap_usd": 2.0,
    }


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        if path.is_file():
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                return obj
    except (OSError, json.JSONDecodeError):
        pass
    return {}


_RETRYABLE_BLOCKS = {
    "blocked_basin_retired", "blocked_proxy_quarantined", "blocked_leap_quota",
    "blocked_cost", "blocked_confirmation",
}
_UNSETTLED = {"launched", "running", "exited_unknown"}


def _reconcile_queue_job(job: Dict[str, Any]) -> None:
    # A detached child can publish a late result. Never release its commitment
    # or retry the job just because the wrapper PID disappeared.
    result = job.get("queue_rc")
    try:
        rc = Path(result).read_text().strip() if result else ""
    except (OSError, UnicodeError):
        rc = ""
    if rc.isascii() and rc.isdecimal():
        job.update(status="completed" if rc == "0" else "failed", exit_code=rc)
        try:
            job["finished_ts"] = Path(result).stat().st_mtime
        except OSError:
            job["finished_ts"] = time.time()
    elif job.get("pid") and job.get("status") != "exited_unknown":
        try:
            os.kill(int(job["pid"]), 0)
        except ProcessLookupError:
            job.update(status="exited_unknown")
        except (PermissionError, ValueError):
            pass


def _queue_history(
    jobs: List[Dict[str, Any]],
    predictions: Mapping[str, Dict[str, Any]],
    resolved: Mapping[str, Dict[str, Any]],
    snapshot_ts: Optional[float],
) -> Tuple[Decimal, List[Tuple[str, Decimal]]]:
    """Reconcile all jobs before admission, even launches below a pending row."""
    reserved = Decimal(0)
    history: List[Tuple[str, Decimal]] = []
    for job in sorted(jobs, key=lambda j: float(j.get("launched_ts") or 0)):
        status = str(job.get("status") or "").lower()
        if status in _UNSETTLED:
            _reconcile_queue_job(job)
            status = job["status"].lower()
        if status not in _UNSETTLED and status not in ("completed", "failed"):
            continue

        pred_id = str(job.get("pred_id") or "").strip()
        pred = predictions.get(pred_id, {})
        actual = job.get("actual_cost_usd")
        if actual is None:
            actual = resolved.get(pred_id, {}).get("actual_cost_usd")
        # Aggregate VM burn has no per-job attribution. Keep the full estimate
        # until the wrapper settles and the controller refreshes its balance.
        pending = status in _UNSETTLED or (
            snapshot_ts is not None and float(job.get("finished_ts") or 0) > snapshot_ts
        )
        try:
            if status not in _UNSETTLED and actual is not None:
                cost = lab_mem.usd_amount(actual)
            else:
                cost = lab_mem.estimated_cost_usd(job, pred, {"est_cost_usd": job.get("reserved_cost_usd")})
        except ValueError:
            if pending:
                reserved = Decimal("Infinity")  # no admission alongside unpriced work
            cost = Decimal(0)  # missing historical costs cannot earn LEAP dollars
        if pending:
            reserved += cost
        if job.get("tier") != "CONFIRM":
            tier = infer_job_tier(job, tag=str(pred.get("tag") or ""), hypothesis=str(pred.get("hypothesis") or ""))
            history.append((tier, cost))
    return reserved, history


def _frozen_confirmation(job: Mapping[str, Any], repo_dir: Path) -> bool:
    """Only a paired evaluator on a pinned checkpoint can skip exploration guards."""
    cmd = str(job.get("cmd") or "")
    if any(c in cmd for c in ";&|$`<>\n"):
        return False
    try:
        args = shlex.split(cmd)
        if args and Path(args[0]).name in ("python", "python3"):
            args.pop(0)
        if not args or (repo_dir / args[0]).resolve() not in {
            (repo_dir / "scripts" / name).resolve() for name in ("fc_eval.py", "fc_eval_fleet.py")
        }:
            return False
        if any(arg.startswith(("--checkpoint=", "--champion=")) for arg in args):
            return False
        if args.count("--checkpoint") != 1 or args.count("--champion") != 1:
            return False
        candidate = repo_dir / args[args.index("--checkpoint") + 1]
        champion = repo_dir / args[args.index("--champion") + 1]
        return (champion.is_file() and not candidate.samefile(champion)
                and hashlib.sha256(candidate.read_bytes()).hexdigest() == job.get("checkpoint_sha256"))
    except (OSError, IndexError, ValueError):
        return False


def _quota_allows_exploit(history: List[Tuple[str, Decimal]], estimate: Decimal) -> bool:
    """Require a LEAP in each adjacent pair and >= half the last four jobs' dollars."""
    if not history:
        return estimate == 0  # allow a local prerequisite before the first paid track
    if history[-1][0] != "LEAP":
        return False
    tail = history[-3:] + [("EXPLOIT", estimate)]
    leaps = [cost for tier, cost in tail if tier == "LEAP"]
    return len(leaps) * 2 >= len(tail) and sum(leaps) * 2 >= sum(cost for _, cost in tail)


def dispatch_ready_queue_jobs(
    runs_dir: Path,
    repo_dir: Path,
    budget_state: Mapping[str, Any],
    *,
    budget_halt_lock_path: Path,
    reserve_guard_usd: float = 20.0,
    now_ts: Optional[float] = None,
    spawner: Optional[Callable[[str, Path, Path], int]] = None,
) -> List[Dict[str, Any]]:
    """Deterministically launch ready preregistered jobs from `runs/exp_queue.jsonl` without waiting on LLM turns.

    Fail-closed on BUDGET_HALT.lock, hard reserve floor (`reserve_guard_usd=20.0`), missing `pred_id`,
    or unmet `depends_on` artifact/rc files. Uses an independent flock (`runs/exp_queue.lock`) so queued jobs
    dispatch in <100ms even while a 30-min Director turn holds `director_supervisor.lock`.
    """
    queue_path = runs_dir / "exp_queue.jsonl"
    if not queue_path.is_file():
        return []
    if budget_halt_lock_path.is_file() or bool(budget_state.get("budget_halted")):
        return []
    now = time.time() if now_ts is None else float(now_ts)
    try:
        available = lab_mem.usd_amount(budget_state.get("remaining_budget_usd"))
        snapshot_ts = budget_state.get("ts")
        if snapshot_ts is not None:
            snapshot_ts = float(lab_mem.usd_amount(snapshot_ts))
        floor = max(Decimal(20), lab_mem.usd_amount(reserve_guard_usd),
                    lab_mem.usd_amount(budget_state.get("reserve_floor_usd", 20)))
    except ValueError:
        return []

    basin_ledger = compute_basin_ledger(runs_dir)
    retired_basins = set(basin_ledger.get("retired_basins") or [])
    o2_breaker = compute_o2_proxy_circuit_breaker(runs_dir)
    proxy_quarantined = bool(o2_breaker.get("proxy_quarantined"))
    predicts_map, resolutions = _load_prediction_ledger(runs_dir)
    resolved = {r["pred_id"]: r for r in resolutions}

    lock_path = runs_dir / "exp_queue.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    launched: List[Dict[str, Any]] = []
    with lock_path.open("a+", encoding="utf-8") as lfh:
        try:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return []
        try:
            try:
                jobs = [json.loads(line) for line in queue_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
            except json.JSONDecodeError:
                return []  # Never discard a partially written reservation.
            if not all(isinstance(job, dict) for job in jobs):
                return []

            def save_queue() -> None:
                tmp = queue_path.with_suffix(".jsonl.tmp")
                tmp.write_text("".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs), encoding="utf-8")
                tmp.replace(queue_path)

            original = [dict(j) for j in jobs]
            reserved, history = _queue_history(jobs, predicts_map, resolved, snapshot_ts)
            available -= reserved

            for job in jobs:
                status = str(job.get("status") or "queued").lower()
                if status in _RETRYABLE_BLOCKS:
                    job["status"] = "queued"
                    job.pop("blocked_reason", None)
                elif status != "queued":
                    continue
                jid = str(job.get("id") or "").strip()
                pred_id = str(job.get("pred_id") or "").strip()
                cmd = str(job.get("cmd") or "").strip()
                if not (jid and pred_id and cmd):
                    continue
                deps = [str(d).strip() for d in (job.get("depends_on") or []) if str(d).strip()]
                deps_ok = True
                for dep in deps:
                    dp = Path(dep) if Path(dep).is_absolute() else (repo_dir / dep)
                    if not dp.exists():
                        deps_ok = False
                        break
                    if dp.suffix == ".rc":
                        try:
                            if dp.read_text(encoding="utf-8").strip() != "0":
                                job["status"] = "blocked_dep_nonzero"
                                job["blocked_dep"] = dep
                                deps_ok = False
                                break
                        except OSError:
                            deps_ok = False
                            break
                if not deps_ok:
                    continue

                pred_rec = predicts_map.get(pred_id, {})
                try:
                    estimate = lab_mem.estimated_cost_usd(job, pred_rec)
                    min_budget = lab_mem.usd_amount(job.get("min_budget_usd", 0))
                except ValueError as exc:
                    job.update(status="blocked_cost", blocked_reason=str(exc))
                    continue
                j_tag = str(pred_rec.get("tag") or job.get("tag") or jid)
                j_hyp = str(pred_rec.get("hypothesis") or job.get("hypothesis") or "")
                inferred = infer_basin_id(f"{jid} {j_tag}", j_hyp, cmd)
                j_basin = str(pred_rec.get("basin_id") or job.get("basin_id") or inferred).strip() or inferred
                j_tier = infer_job_tier(job, tag=j_tag, hypothesis=j_hyp, cmd=cmd)
                confirmation = str(job.get("tier") or "").upper() in ("CONFIRM", "CONFIRMATION")
                if confirmation or job.get("confirmation") is True or (
                    job.get("bypass_basin_retire") and job.get("checkpoint_sha256")
                ):
                    if not _frozen_confirmation(job, repo_dir):
                        job.update(status="blocked_confirmation", blocked_reason="Require paired eval and matching checkpoint_sha256")
                        continue
                    j_tier = "CONFIRM"
                # An unverified queue label cannot rename a retired basin.
                retired = next((bid for bid in (j_basin, inferred) if bid in retired_basins), None)
                if j_tier != "CONFIRM" and retired:
                    job.update(status="blocked_basin_retired", blocked_reason=f"Basin {retired!r} retired without live PROMOTE")
                    continue
                if (proxy_quarantined and _is_proxy_motivated_job(f"{jid} {j_tag}", j_hyp, cmd)
                        and estimate > lab_mem.usd_amount(o2_breaker["quarantine_cost_cap_usd"])):
                    job.update(status="blocked_proxy_quarantined", blocked_reason="O2 quarantine caps proxy retries at $2")
                    continue
                if j_tier == "EXPLOIT" and not _quota_allows_exploit(history, estimate):
                    job.update(status="blocked_leap_quota", blocked_reason="Require one LEAP per pair and at least 50% LEAP spend")
                    continue
                if available < min_budget or available - estimate < floor:
                    continue
                if budget_halt_lock_path.exists() or (runs_dir / "BUDGET_HALT.lock").exists():
                    break

                log_rel = str(job.get("log_path") or f"runs/queue_logs/{jid}.log")
                log_p = Path(log_rel) if Path(log_rel).is_absolute() else (repo_dir / log_rel)
                log_p.parent.mkdir(parents=True, exist_ok=True)
                if spawner is None:
                    result = (log_p.parent / f".queue-{time.time_ns()}.rc").resolve()
                    job["queue_rc"] = str(result)
                # Publish the commitment under flock BEFORE spawning. A crash
                # after fork leaves an unresolved job with a recoverable rc.
                available -= estimate
                job.update(status="exited_unknown", reserved_cost_usd=float(estimate), tier=j_tier,
                           basin_id=j_basin, launched_ts=round(now, 3),
                           launched_ts_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)))
                save_queue()
                if spawner is not None:
                    pid = int(spawner(cmd, repo_dir, log_p))
                else:
                    with log_p.open("a", encoding="utf-8") as out_fh:
                        proc = subprocess.Popen(
                            ["bash", "-c", 'bash -lc "$1"; rc=$?; echo "$rc" > "$2.tmp"; '
                             'mv "$2.tmp" "$2"; exit "$rc"', "queue", cmd, str(result)],
                            cwd=str(repo_dir),
                            stdin=subprocess.DEVNULL,
                            stdout=out_fh,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        pid = int(proc.pid)
                job.update(status="launched", pid=pid)
                if j_tier != "CONFIRM":
                    history.append((j_tier, estimate))
                launched.append({"id": jid, "pred_id": pred_id, "pid": pid, "log_path": str(log_p),
                                 "basin_id": j_basin, "tier": j_tier})

            if jobs != original:
                save_queue()
        finally:
            try:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
    return launched


def scan_online_rl_waves(
    runs_dir: Path,
    *,
    now_ts: float,
    stale_sec: float = 2700.0,
    max_finished_age_hours: float = 24.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Report manifest waves and live fleet owners, including detached experiments."""
    active: List[Dict[str, Any]] = []
    finished: List[Dict[str, Any]] = []
    rl_root = runs_dir / "online_rl"
    claims = list_active_claims(runs_dir / "claims", now_ts=now_ts, purge_expired=False)
    active_claim_text = " ".join(
        f"{c.get('owner', '')} {c.get('note', '')}" for c in claims.values() if isinstance(c, Mapping)
    )
    for mp in sorted(rl_root.glob("*/manifest.json")):
        m = _load_json(mp)
        if not m:
            continue
        lid = str(m.get("lineage_id") or mp.parent.name)
        status = str(m.get("status") or "unknown").lower()
        it = int(m.get("iteration") or 0)
        acc = int(m.get("accepted_steps") or 0)
        rb = int(m.get("rollbacks") or 0)
        spend = round(float(m.get("session_spend_usd") or 0.0), 2)
        try:
            mtime = mp.stat().st_mtime
        except OSError:
            mtime = 0.0
        rec = {
            "lineage_id": lid,
            "status": status,
            "iteration": it,
            "accepted_steps": acc,
            "rollbacks": rb,
            "spend_usd": spend,
            "halt_reason": str(m.get("halt_reason") or ""),
            "engine_sha256": str(m.get("engine_sha256") or "")[:16],
            "manifest_path": str(mp),
            "sig": f"{lid}:{status}:{it}:{acc}",
            "age_sec": round(max(0.0, now_ts - mtime), 1),
        }
        has_claim = lid in active_claim_text
        if status == "running" and (has_claim or (now_ts - mtime) <= stale_sec):
            active.append(rec)
        elif (
            status in ("completed", "halted", "quarantined", "failed")
            or (status == "running" and not has_claim and (now_ts - mtime) > stale_sec)
        ) and (now_ts - mtime) <= (max_finished_age_hours * 3600.0):
            finished.append(rec)
    # ES, fleet evaluations and standalone learners can hold many VM leases
    # without ever writing a manifest. Expiry alone says nothing about success.
    represented = {name for w in active for name in (w["lineage_id"], f"online_rl:{w['lineage_id']}")}
    owners = Counter(str(c.get("owner") or resource) for resource, c in claims.items())
    for owner, count in sorted(owners.items()):
        if owner not in represented:
            active.append({"lineage_id": owner, "status": "claimed", "claim_count": count})
    return active, finished


def scan_active_gpu_waves(
    runs_dir: Path,
    *,
    now_ts: float,
) -> List[str]:
    """Return sorted active claim owners currently holding Spot GPU resources."""
    claims = list_active_claims(runs_dir / "claims", now_ts=now_ts, purge_expired=False)
    gpu_owners = set()
    for resource, claim in claims.items():
        rlow = str(resource).lower()
        if rlow == "gpu" or rlow.startswith(("civ5-rl-learner", "civ5-rl-gpu")):
            owner = str(claim.get("owner") or resource)
            if owner:
                gpu_owners.add(owner)
    return sorted(gpu_owners)


def scan_exp_queue_events(
    runs_dir: Path,
    *,
    now_ts: float,
    max_age_hours: float = 24.0,
) -> List[Dict[str, Any]]:
    """Detect newly failed, blocked, exited_unknown, or terminal-completed `runs/exp_queue.jsonl` jobs."""
    qpath = runs_dir / "exp_queue.jsonl"
    if not qpath.is_file():
        return []
    try:
        q_mtime = qpath.stat().st_mtime
        raw_lines = [ln for ln in qpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return []
    jobs: List[Dict[str, Any]] = []
    for ln in raw_lines:
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                jobs.append(obj)
        except json.JSONDecodeError:
            continue
    queued_dep_text = " ".join(
        str(d)
        for j in jobs
        if str(j.get("status") or "queued").lower() == "queued"
        for d in (j.get("depends_on") or [])
    )
    events: List[Dict[str, Any]] = []
    cutoff_sec = float(max_age_hours) * 3600.0
    for j in jobs:
        status = str(j.get("status") or "queued").lower()
        if status not in ("failed", "blocked_dep_nonzero", "exited_unknown", "completed", *_RETRYABLE_BLOCKS):
            continue
        jid = str(j.get("id") or "").strip()
        if not jid:
            continue
        ts_ref = float(j.get("launched_ts") or q_mtime)
        if cutoff_sec > 0 and (now_ts - ts_ref) > cutoff_sec:
            continue
        if status == "completed":
            # Only wake Director on terminal completed jobs (no queued downstream job waiting on this step).
            log_rel = str(j.get("log_path") or "")
            run_stem = Path(log_rel).parent.name if log_rel else ""
            has_queued_child = bool(
                (jid and jid in queued_dep_text)
                or (run_stem and run_stem not in ("", "runs", "queue_logs") and run_stem in queued_dep_text)
            )
            if has_queued_child:
                continue
        ec = j.get("exit_code")
        bdep = j.get("blocked_dep")
        events.append({
            "id": jid,
            "pred_id": str(j.get("pred_id") or ""),
            "status": status,
            "exit_code": str(ec) if ec is not None else "",
            "blocked_dep": str(bdep or ""),
            "blocked_reason": str(j.get("blocked_reason") or ""),
            "sig": f"{jid}:{status}:{ec if ec is not None else (bdep or '')}",
        })
    return events


def scan_open_bugs(registry_db: Path) -> List[Dict[str, Any]]:
    """Read open bugs from `runs/scientific_registry.db` (zero side effects)."""
    if not registry_db.is_file():
        return []
    try:
        conn = sqlite3.connect(str(registry_db), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT id, title, severity, category, reproducer, ts_utc FROM bugs "
                "WHERE lower(coalesce(status, 'open')) = 'open' ORDER BY id ASC LIMIT 25"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
    except sqlite3.Error:
        return []


def order_providers_by_health(
    providers: Sequence[str],
    provider_cooldowns: Mapping[str, float],
    now_ts: float,
) -> List[str]:
    """Order CLI providers with healthy ones first and recently timed-out/failed ones demoted to the back.

    Preserves configured order among healthy providers; demoted providers are ordered by earliest
    cooldown expiry so even if all providers recently failed we still try every one (never deadlocks).
    """
    healthy: List[str] = []
    demoted: List[Tuple[float, int, str]] = []
    for idx, p in enumerate(providers):
        until = float(provider_cooldowns.get(p, 0.0) or 0.0)
        if until > now_ts:
            demoted.append((until, idx, p))
        else:
            healthy.append(p)
    demoted.sort(key=lambda item: (item[0], item[1]))
    return healthy + [p for _, _, p in demoted]


def resolve_provider_command(provider: str, prompt: str, *, timeout_sec: int) -> Optional[List[str]]:
    """Build the non-interactive headless command for an authorized CLI provider."""
    p = provider.strip().lower()
    if p == "agy":
        exe = shutil.which("agy") or ("/home/guido/.local/bin/agy" if Path("/home/guido/.local/bin/agy").is_file() else None)
        if not exe:
            return None
        return [exe, "-p", prompt, "--dangerously-skip-permissions", "--print-timeout", f"{int(timeout_sec)}s"]
    if p == "claude":
        exe = shutil.which("claude")
        if not exe:
            return None
        return [exe, "-p", prompt, "--dangerously-skip-permissions"]
    if p == "codex":
        exe = shutil.which("codex")
        if not exe:
            return None
        return [exe, "exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", prompt]
    return None


def _output_indicates_provider_failure(stdout: str, stderr: str) -> Optional[str]:
    low = f"{stdout}\n{stderr}".lower()
    for marker in PROVIDER_FAILURE_MARKERS:
        if marker in low:
            return marker
    return None


def default_provider_runner(
    provider: str,
    prompt: str,
    cwd: Path,
    timeout_sec: int,
    log_path: Path,
) -> Tuple[bool, str]:
    """Execute one bounded stateless director turn via an authorized CLI provider."""
    cmd = resolve_provider_command(provider, prompt, timeout_sec=timeout_sec)
    if not cmd:
        return False, f"binary_not_found:{provider}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '/usr/local/bin:/usr/bin:/bin')}"
    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        out, err = proc.communicate(timeout=timeout_sec)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            try:
                out, err = proc.communicate(timeout=5)
            except Exception:
                out, err = "", ""
            log_path.write_text(f"CMD: {cmd}\nRC: TIMEOUT({timeout_sec}s)\n--- STDOUT ---\n{out}\n--- STDERR ---\n{err}\n", encoding="utf-8")
        return False, f"timeout:{timeout_sec}s"
    except OSError as exc:
        return False, f"os_error:{exc}"
    out = out or ""
    err = err or ""
    log_path.write_text(f"CMD: {cmd}\nRC: {rc}\n--- STDOUT ---\n{out}\n--- STDERR ---\n{err}\n", encoding="utf-8")
    marker = _output_indicates_provider_failure(out, err)
    if rc != 0:
        return False, f"rc={rc}" + (f":{marker}" if marker else "")
    if marker:
        return False, f"provider_error:{marker}"
    if not out.strip():
        return False, "empty_output"
    return True, "ok"


def _experiment_mentions_deity(row: Mapping[str, Any]) -> bool:
    """Return True if an `experiments` row actually evaluated on Deity (ignoring fitness names like v4_deity_balanced)."""
    diff_col = str(row.get("difficulty") or "").strip().lower()
    if "deity" in diff_col:
        return True
    cfg_diff = ""
    cfg_raw = str(row.get("config_json") or "")
    if cfg_raw:
        try:
            cfg_obj = json.loads(cfg_raw)
            if isinstance(cfg_obj, Mapping):
                cfg_diff = " ".join(
                    str(cfg_obj.get(k) or "")
                    for k in ("difficulty", "difficulties", "target_difficulty", "difficulty_mix")
                ).strip().lower()
                if "deity" in cfg_diff:
                    return True
        except (ValueError, TypeError):
            pass
    # If structured difficulty explicitly names a non-Deity difficulty (e.g. emperor/immortal/king),
    # do NOT let incidental tag/notes text (like "v4_deity_balanced" or "post_deity_emp") reset staleness.
    if diff_col or cfg_diff:
        return False
    tag_clean = str(row.get("tag") or "").lower().replace("deity_balanced", "").replace("deity_tempo", "")
    return "deity" in tag_clean


def summarize_progress_self_awareness(registry_db: Path) -> Dict[str, Any]:
    """Compute objective playing-strength stagnation & Dev-Deity staleness metrics from `scientific_registry.db`."""
    base_out: Dict[str, Any] = {
        "stagnation_alarm": False,
        "consecutive_no_promote": 0,
        "best_fresh_king_wr_pct": None,
        "exps_since_dev_deity": 0,
        "dev_deity_stale": False,
        "total_experiments_checked": 0,
        "last_dev_deity_tag": None,
    }
    if not registry_db.is_file():
        return base_out
    out: Dict[str, Any] = dict(base_out)
    try:
        plan = lab_mem.propose_next_experiments(registry_db)
        out["cohort_stagnation_detected"] = bool(plan.get("stagnation_detected"))
        out["consecutive_flat_waves"] = int(plan.get("consecutive_flat_waves") or 0)
    except Exception:
        out["cohort_stagnation_detected"] = False
        out["consecutive_flat_waves"] = 0
    try:
        conn = sqlite3.connect(str(registry_db), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT tag, win_rate_pct, cap_lost_frac, combat_kd, verdict, config_json FROM experiments "
                "WHERE win_rate_pct IS NOT NULL ORDER BY id DESC"
            )
            rows = [dict(row) for row in rows if lab_mem._is_comparable_production_wave(dict(row))][:20]
            consec_np = 0
            streak_open = True
            excluded_non_promo = 0
            best_wr_all: Optional[float] = None
            best_wr_powered: Optional[float] = None
            best_wr_powered_n: Optional[int] = None
            for r in rows:
                wr = float(r["win_rate_pct"])
                if best_wr_all is None or wr > best_wr_all:
                    best_wr_all = wr
                n_games: Optional[int] = None
                try:
                    cfg_obj = json.loads(str(r["config_json"] or "{}"))
                    if isinstance(cfg_obj, dict) and cfg_obj.get("total_games") is not None:
                        n_games = int(cfg_obj["total_games"])
                except (ValueError, TypeError):
                    n_games = None
                if n_games is not None and n_games >= 100:
                    if best_wr_powered is None or wr > best_wr_powered:
                        best_wr_powered = wr
                        best_wr_powered_n = n_games
                if streak_open:
                    verdict_u = str(r["verdict"] or "").strip().upper()
                    pg_reasons = lab_mem._experiment_promotion_gate_reasons(r)
                    # Bug #207: standalone baseline/eval arms (NO_CHAMPION_BASELINE) and non-promotion
                    # diagnostics (PASS_SCREEN, TESTED) are incapable of receiving PROMOTE and must
                    # not inflate consecutive_no_promote.
                    if "NO_CHAMPION_BASELINE" in pg_reasons or verdict_u in ("PASS_SCREEN", "TESTED"):
                        excluded_non_promo += 1
                    elif verdict_u != "PROMOTE":
                        consec_np += 1
                    else:
                        streak_open = False
            out["consecutive_no_promote"] = consec_np
            out["excluded_non_promotion_evals"] = excluded_non_promo
            chosen_best = best_wr_powered if best_wr_powered is not None else best_wr_all
            out["best_recent_wr_pct"] = round(chosen_best, 2) if chosen_best is not None else None
            if best_wr_powered_n is not None:
                out["best_recent_wr_n_games"] = best_wr_powered_n
            if best_wr_all is not None and best_wr_powered is not None and best_wr_all > best_wr_powered:
                out["best_screen_wr_pct"] = round(best_wr_all, 2)
            out["recent_evals_checked"] = len(rows)
            if consec_np >= 3 or out["cohort_stagnation_detected"]:
                out["stagnation_alarm"] = True

            # Dev-Deity staleness tracker: count recent experiments since last eval mentioning `deity`
            cols = {
                str(c["name"]).lower()
                for c in conn.execute("PRAGMA table_info(experiments)").fetchall()
            }
            total_row = conn.execute("SELECT COUNT(*) AS n FROM experiments").fetchone()
            total_exps = int(total_row["n"]) if total_row is not None else 0
            diff_sel = ", difficulty" if "difficulty" in cols else ""
            recent_exps = conn.execute(
                f"SELECT id, tag, config_json, notes, win_rate_pct, verdict{diff_sel} FROM experiments ORDER BY id DESC LIMIT 200"
            ).fetchall()
            exps_since_deity = 0
            last_deity_tag: Optional[str] = None
            for er in recent_exps:
                erd = dict(er)
                if (lab_mem._is_comparable_production_wave(erd)
                        and str(erd.get("verdict") or "").upper() not in
                        {"", "PENDING", "QUEUED", "RUNNING", "TERMINATED", "FAILED", "ABORTED"}
                        and not lab_mem._parse_exp_config(erd).get("sealed")
                        and _experiment_mentions_deity(erd)):
                    last_deity_tag = str(erd.get("tag") or "") or None
                    break
                exps_since_deity += 1
            out["exps_since_dev_deity"] = min(200, exps_since_deity)
            out["total_experiments_checked"] = total_exps
            out["last_dev_deity_tag"] = last_deity_tag
            out["dev_deity_stale"] = bool(total_exps >= 15 and exps_since_deity >= 15)
        finally:
            conn.close()
    except sqlite3.Error:
        pass
    return out


def _is_serial_single_arm_eval_job(job: Mapping[str, Any]) -> bool:
    """Return True if a queued/pending `exp_queue.jsonl` entry looks like a serial single-arm eval."""
    cmd = str(job.get("cmd") or "").strip()
    cmd_low = cmd.lower()
    jid_low = str(job.get("id") or "").strip().lower()
    if not cmd_low:
        return False
    is_eval = (
        "fc_eval_fleet" in cmd_low
        or "fc_eval.py" in cmd_low
        or "--champion" in cmd_low
        or (
            "eval" in jid_low
            and any(tok in cmd_low for tok in ("--checkpoint", "--challenger", "--mode", "eval_"))
        )
    )
    if not is_eval:
        return False
    # Exclude already-bundled shared-baseline / multi-challenger panels
    if any(
        tok in cmd_low
        for tok in (
            "--challengers",
            "--multi-arm",
            "--shared-baseline",
            "multi_challenger",
            "--extra-challenger",
        )
    ):
        return False
    ckpts = job.get("checkpoints")
    if isinstance(ckpts, Sequence) and not isinstance(ckpts, (str, bytes)) and len(ckpts) >= 2:
        return False
    return True


def summarize_lab_efficiency_telemetry(
    runs_dir: Path,
    budget_state: Optional[Mapping[str, Any]] = None,
    *,
    now_ts: Optional[float] = None,
    registry_db: Optional[Path] = None,
) -> Dict[str, Any]:
    """Deterministically audit the lab's speed & dollar efficiency every cycle.

    Checks:
      1. Queued/pending serial single-arm evals in `runs/exp_queue.jsonl` (`queued_serial_eval_count` >= 2
         triggers `redundant_baseline_bundle_recommended=True` to merge into ONE shared-baseline panel).
      2. Logged prediction cost sum (`actual_cost_usd` / `resolved_cost_usd`) vs `effective_spend_usd` drift.
      3. Recent throughput (`avg_eval_wall_s` from recent `eval_summary.json`, warm-VM usage, GPU utilization).
    """
    now = time.time() if now_ts is None else float(now_ts)
    bs = dict(budget_state or {})

    # 1. Audit runs/exp_queue.jsonl for queued serial single-arm evals & warm-VM flag usage
    queued_total = 0
    queued_serial_eval_ids: List[str] = []
    warm_vm_checked = 0
    warm_vm_jobs = 0
    qpath = runs_dir / "exp_queue.jsonl"
    if qpath.is_file():
        try:
            raw_lines = [ln for ln in qpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except OSError:
            raw_lines = []
        queue_objs: List[Dict[str, Any]] = []
        for ln in raw_lines:
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    queue_objs.append(obj)
            except json.JSONDecodeError:
                continue
        for job in queue_objs:
            status = str(job.get("status") or "queued").strip().lower()
            if status in ("queued", "pending"):
                queued_total += 1
                if _is_serial_single_arm_eval_job(job):
                    queued_serial_eval_ids.append(str(job.get("id") or f"queued_{queued_total}"))
        for job in queue_objs[-30:]:
            cmd = str(job.get("cmd") or "")
            if not cmd:
                continue
            warm_vm_checked += 1
            m_warm = re.search(r"--keep-warm-sec(?:=|\s+)(\d+)", cmd)
            if m_warm and int(m_warm.group(1)) > 0:
                warm_vm_jobs += 1

    queued_serial_eval_count = len(queued_serial_eval_ids)
    redundant_bundle = bool(queued_serial_eval_count >= 2)
    est_savings_usd = round(max(0, queued_serial_eval_count - 1) * 14.0, 2) if redundant_bundle else 0.0
    warm_vm_usage_pct: Optional[float] = (
        round(100.0 * warm_vm_jobs / warm_vm_checked, 1) if warm_vm_checked > 0 else None
    )

    # 2. Cost drift audit: logged prediction costs vs actual effective_spend_usd
    _predicts, resolves = _load_prediction_ledger(runs_dir)
    logged_costs: List[float] = []
    for r in resolves:
        cval = r.get("actual_cost_usd")
        if cval is None:
            cval = r.get("resolved_cost_usd")
        if cval is not None:
            try:
                logged_costs.append(float(cval))
            except (TypeError, ValueError):
                pass
    logged_pred_cost = round(sum(logged_costs), 2)
    eff_spend_raw = bs.get("effective_spend_usd")
    if eff_spend_raw is None:
        eff_spend_raw = bs.get("spent_usd")
    eff_spend: Optional[float] = None
    if eff_spend_raw is not None:
        try:
            eff_spend = round(float(eff_spend_raw), 2)
        except (TypeError, ValueError):
            eff_spend = None
    cost_drift_usd: Optional[float] = None
    cost_drift_pct: Optional[float] = None
    if eff_spend is not None and logged_costs:
        cost_drift_usd = round(eff_spend - logged_pred_cost, 2)
        cost_drift_pct = round(100.0 * cost_drift_usd / max(1.0, abs(eff_spend)), 1)

    # 3. Recent eval throughput (`avg_eval_wall_s`) & live GPU/CPU claim utilization
    eval_summary_paths: List[Path] = []
    if runs_dir.is_dir():
        for pattern in ("*/eval_summary.json", "*/*/eval_summary.json"):
            try:
                eval_summary_paths.extend(runs_dir.glob(pattern))
            except OSError:
                pass
    eval_summary_paths.sort(
        key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
        reverse=True,
    )
    eval_walls: List[float] = []
    for sp in eval_summary_paths[:20]:
        s = _load_json(sp)
        ws = s.get("wall_s")
        if isinstance(ws, (int, float)) and not isinstance(ws, bool) and float(ws) > 0.0:
            eval_walls.append(float(ws))
    avg_eval_wall_s: Optional[float] = (
        round(sum(eval_walls) / len(eval_walls), 1) if eval_walls else None
    )

    gpu_waves = scan_active_gpu_waves(runs_dir, now_ts=now)
    claims = list_active_claims(runs_dir / "claims", now_ts=now, purge_expired=False)
    active_gpu_tracks = len(gpu_waves)
    gpu_capacity = max(2, active_gpu_tracks)
    gpu_utilization_pct = round(100.0 * active_gpu_tracks / gpu_capacity, 1)
    active_cpu_claims = sum(
        1
        for res in claims
        if not (str(res).lower() == "gpu" or str(res).lower().startswith(("civ5-rl-learner", "civ5-rl-gpu")))
    )

    # 4. Primary operational North-Star metric: time & dollars since last verified PROMOTE
    hours_since_last_promotion: Optional[float] = None
    last_promo_tag: Optional[str] = None
    db_p = registry_db or (runs_dir / "scientific_registry.db")
    if db_p.is_file():
        try:
            conn = sqlite3.connect(str(db_p), timeout=3.0)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(
                    "SELECT tag, ts_utc, config_json FROM experiments "
                    "WHERE UPPER(COALESCE(verdict, '')) = 'PROMOTE' ORDER BY id DESC"
                )
                # An edited board verdict can contradict the recorded evaluation.
                row = next((r for r in rows if str(lab_mem._parse_exp_config(dict(r)).get(
                    "verdict", "PROMOTE")).upper() == "PROMOTE"), None)
                if row is not None:
                    last_promo_tag = str(row["tag"] or "")
                    ts_raw = row["ts_utc"]
                    if isinstance(ts_raw, (int, float)) and float(ts_raw) > 0:
                        hours_since_last_promotion = round(max(0.0, (now - float(ts_raw)) / 3600.0), 2)
                    elif isinstance(ts_raw, str) and ts_raw.strip():
                        try:
                            import datetime as _dt
                            dt_obj = _dt.datetime.fromisoformat(ts_raw.strip().replace("Z", "+00:00"))
                            if dt_obj.tzinfo is None:
                                dt_obj = dt_obj.replace(tzinfo=_dt.timezone.utc)
                            hours_since_last_promotion = round(max(0.0, (now - dt_obj.timestamp()) / 3600.0), 2)
                        except ValueError:
                            pass
            finally:
                conn.close()
        except sqlite3.Error:
            pass
    spend_since_promotion = 0.0
    for r in reversed(resolves):
        if _is_live_promotion_resolution(r):
            break
        spend_since_promotion += float(r.get("actual_cost_usd") or 0.0)
    spend_since_last_success_usd = 0.0
    for r in reversed(resolves):
        if r.get("succeeded") is True:
            break
        spend_since_last_success_usd += float(r.get("actual_cost_usd") or 0.0)
    spend_since_last_success_usd = round(spend_since_last_success_usd, 2)

    return {
        "queued_total": queued_total,
        "queued_serial_eval_count": queued_serial_eval_count,
        "queued_serial_eval_ids": queued_serial_eval_ids[:10],
        "redundant_baseline_bundle_recommended": redundant_bundle,
        "estimated_bundle_savings_usd": est_savings_usd,
        "logged_prediction_cost_usd": logged_pred_cost,
        "logged_prediction_cost_count": len(logged_costs),
        "effective_spend_usd": eff_spend,
        "cost_drift_usd": cost_drift_usd,
        "cost_drift_pct": cost_drift_pct,
        "recent_eval_wall_samples": len(eval_walls),
        "avg_eval_wall_s": avg_eval_wall_s,
        "warm_vm_jobs_recent": warm_vm_jobs,
        "warm_vm_jobs_checked": warm_vm_checked,
        "warm_vm_usage_pct": warm_vm_usage_pct,
        "active_gpu_tracks": active_gpu_tracks,
        "gpu_utilization_pct": gpu_utilization_pct,
        "active_cpu_claims": active_cpu_claims,
        "last_promotion_tag": last_promo_tag,
        "hours_since_last_promotion": hours_since_last_promotion,
        "spend_since_last_success_usd": spend_since_last_success_usd,
        "spend_since_last_live_promote_usd": round(spend_since_promotion, 2),
    }


def _load_unread_council_dossiers(runs_dir: Path, *, since_ts: float = 0.0, limit: int = 2) -> List[Dict[str, Any]]:
    """Read recently completed background Council JSON dossiers in <1ms without blocking Director turns."""
    out_dir = runs_dir / "council_reports"
    if not out_dir.is_dir():
        return []
    found: List[Tuple[float, Dict[str, Any]]] = []
    for p in out_dir.glob("*.json"):
        try:
            mt = p.stat().st_mtime
        except OSError:
            continue
        if mt <= since_ts:
            continue
        obj = _load_json(p)
        if obj and isinstance(obj, dict) and obj.get("kind"):
            found.append((mt, obj))
    found.sort(key=lambda x: x[0], reverse=True)
    return [obj for _, obj in found[:max(1, int(limit))]]


def _spawn_async_council(
    *,
    kind: str,
    repo_dir: Path,
    runs_dir: Path,
    registry_db: Path,
    cycle_idx: int,
    context_summary: str,
    surface: Optional[str],
) -> Optional[int]:
    """Launch an advisory Council in a detached background process so it NEVER blocks Director turns."""
    ctx_dir = runs_dir / "council_reports"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    ctx_file = ctx_dir / f".async_ctx_{kind}_{int(time.time())}.json"
    write_json_atomic(
        ctx_file,
        {
            "kind": kind,
            "repo_dir": str(repo_dir),
            "runs_dir": str(runs_dir),
            "registry_db": str(registry_db),
            "cycle_idx": int(cycle_idx),
            "context_summary": str(context_summary),
            "surface": surface,
        },
    )
    runner_code = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
        "import fc_council_runner as c; "
        f"p = Path({str(ctx_file)!r}); cfg = json.loads(p.read_text(encoding='utf-8')); "
        "c.run_two_stage_council(kind=cfg['kind'], repo_dir=Path(cfg['repo_dir']), "
        "runs_dir=Path(cfg['runs_dir']), registry_db=Path(cfg['registry_db']), "
        "cycle_idx=int(cfg['cycle_idx']), context_summary=cfg['context_summary'], surface=cfg['surface']); "
        "p.unlink(missing_ok=True)"
    )
    log_p = ctx_dir / f"async_{kind}.log"
    try:
        with log_p.open("a", encoding="utf-8") as fh:
            proc = subprocess.Popen(
                [sys.executable, "-c", runner_code],
                cwd=str(repo_dir),
                stdin=subprocess.DEVNULL,
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            return int(proc.pid)
    except OSError:
        return None


_ACTIVE_ONLINE_WAVE_MARKERS: Tuple[str, ...] = (
    "fc_es_policy_opt",
    "fc_p0ceil",
    "receding",
    "guided",
    "online_rl",
)


def _has_active_online_wave(active_waves: Sequence[Mapping[str, Any]]) -> bool:
    """Return True if any active wave/claim represents an active online ES, search, or RL track."""
    for w in active_waves:
        if not isinstance(w, Mapping):
            continue
        blob = " ".join(str(w.get(k) or "") for k in ("lineage_id", "owner", "id", "tag", "note")).lower()
        if any(tok in blob for tok in _ACTIVE_ONLINE_WAVE_MARKERS):
            return True
    return False


def _is_online_optimization_prediction(tag: str, hypothesis: str = "") -> bool:
    """Return True iff a prediction represents true online trajectory-generating optimization
    (ES, Guided ES, Curriculum ES, Online RL, or Search/Expert Iteration) rather than offline
    KL-leashed shard recycling or static ensemble/MoE re-routing."""
    fam = classify_method_family(tag, hypothesis)
    t = str(tag or "").strip().lower()
    h = str(hypothesis or "").strip().lower()
    blob = f"{t} {h}"
    if fam in ("es", "guided_es", "deity_curriculum"):
        return True
    has_exit_tok = bool(re.search(r"(?:^|[_\-\s])exit(?:[_\-\d]|$)", t))
    if fam == "critic_search" and (
        has_exit_tok
        or any(
            tok in blob
            for tok in ("ismcts", "mcts", "tactsearch", "receding", "portfolio", "expert_iter", "search", "lookahead", "counterfactual_branch")
        )
    ) and "surgical" not in t and "offline" not in t:
        return True
    if "online_rl" in blob or "online_ppo" in blob:
        return True
    return False


def _classify_prediction_paradigm(tag: str) -> str:
    """Bucket a prediction tag into its coarse research paradigm family for plateau diversity telemetry."""
    t = str(tag or "").strip().lower()
    has_exit_tok = bool(re.search(r"(?:^|[_\-\s])exit(?:[_\-\d]|$)", t))
    has_moe_tok = bool(re.search(r"(?:^|[_\-\s])moe(?:[_\-\d]|$)", t))
    has_es_tok = bool(re.search(r"(?:^|[_\-\s])es(?:[_\-\d]|$)", t))
    if (
        any(tok in t for tok in ("guided_es", "guided-es", "ges_", "surrogate_es", "critic_guided_es", "grad_guided_es", "guided_lora", "guided_trunk"))
        or ("guided" in t and not has_exit_tok and not any(tok in t for tok in ("search", "mcts", "receding")))
    ):
        return "guided_es"
    if has_es_tok or any(tok in t for tok in ("_es", "crn_es", "lmmes", "lm_ma_es", "cma_es", "trunk_lora", "bridge_v", "head_v", "1wave_es", "policy_opt", "es_climb")):
        return "es"
    if any(tok in t for tok in ("distill", "dagger", "surgical", "kickstart")):
        return "distill_dagger"
    if has_exit_tok or any(tok in t for tok in ("ismcts", "mcts", "value_critic", "critic_search", "counterfactual", "tactsearch", "receding", "portfolio")):
        return "critic_search"
    if any(tok in t for tok in ("ppo", "cppo", "cispo", "awr", "grpo", "bptt", "online_rl", "option_preference")):
        return "rl_ppo_awr"
    if has_moe_tok or any(tok in t for tok in ("ens2", "ens3", "ens4", "ensemble", "soup")):
        return "ensemble"
    return "other"


def _load_prediction_ledger(runs_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Load `runs/research_predictions.jsonl` (and optional `runs/predictions.jsonl`) into PREDICT map + RESOLVE list."""
    predicts: Dict[str, Dict[str, Any]] = {}
    resolves: List[Dict[str, Any]] = []
    seen_resolve_ids: set[str] = set()
    for fname in ("research_predictions.jsonl", "predictions.jsonl"):
        p = runs_dir / fname
        if not p.is_file():
            continue
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for ln in lines:
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            ev = str(obj.get("event") or "").upper()
            pid = str(obj.get("pred_id") or "").strip()
            if not pid:
                continue
            if ev == "PREDICT":
                predicts[pid] = obj
            elif ev == "RESOLVE":
                if pid not in seen_resolve_ids:
                    seen_resolve_ids.add(pid)
                    resolves.append(obj)
    return predicts, resolves


def scan_high_signal_near_misses(
    runs_dir: Path,
    *,
    now_ts: Optional[float] = None,
    max_age_hours: float = 48.0,
    recent_window: int = 12,
) -> List[Dict[str, Any]]:
    """Catch stranded high-signal near-misses so the autonomous lab follows up instead of dropping them.

    Detects:
      1. Recent `runs/*/summary.json` runs with clean positive causal signal (`null_clean=True`,
         `delta >= 0.002`) that missed only KL/cert thresholds, or value-critic runs that beat
         ranking/AUROC thresholds while missing only `n_mixed_val_openings < 20`.
      2. Recent `CONFOUNDED` resolved predictions (e.g. cert-blocked record-pop checkpoints or
         null-control bugs) that have no follow-up prediction yet.
    """
    now = time.time() if now_ts is None else float(now_ts)
    cutoff_sec = float(max_age_hours) * 3600.0
    o2_breaker = compute_o2_proxy_circuit_breaker(runs_dir, recent_window=recent_window)
    suppress_offline_causal = bool(o2_breaker.get("proxy_quarantined"))
    near_misses: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()

    # 1. Inspect recent structured summary.json files in runs/*
    try:
        summary_paths = sorted(
            runs_dir.glob("*/summary.json"),
            key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
            reverse=True,
        )
    except OSError:
        summary_paths = []

    for sp in summary_paths[:40]:
        try:
            mtime = sp.stat().st_mtime
        except OSError:
            continue
        if cutoff_sec > 0 and (now - mtime) > cutoff_sec:
            continue
        s = _load_json(sp)
        if not s:
            continue
        rname = sp.parent.name
        cg = s.get("causal_gate")
        if isinstance(cg, Mapping) and not suppress_offline_causal:
            null_clean = cg.get("null_clean") is True
            d_all = float(cg.get("delta_all") or 0.0)
            d_mid = float(cg.get("delta_mid") or 0.0)
            pass_gate = cg.get("pass_causal_gate") is True
            real_cert = s.get("real_certified")
            if null_clean and max(d_all, d_mid) >= 0.002 and (not pass_gate or real_cert is False):
                key = f"causal:{rname}"
                if key not in seen_keys:
                    seen_keys.add(key)
                    near_misses.append({
                        "kind": "causal_signal_kl_or_cert_miss",
                        "run_dir": rname,
                        "delta_all": round(d_all, 6),
                        "delta_mid": round(d_mid, 6),
                        "kl_real": cg.get("kl_real"),
                        "real_certified": real_cert,
                        "action_hint": "Positive unconfounded causal signal missed only KL/cert bar: tighten KL or cert-recheck before retiring.",
                    })
        # Check critic gate missed solely on holdout mixed-opening sample count
        arm_dicts: List[Tuple[str, Mapping[str, Any]]] = []
        if "pass_critic_search_gate" in s:
            arm_dicts.append((rname, s))
        arms = s.get("arms")
        if isinstance(arms, Mapping):
            for aname, aval in arms.items():
                if isinstance(aval, Mapping):
                    arm_dicts.append((f"{rname}/{aname}", aval))
        for label, ad in arm_dicts:
            if ad.get("pass_critic_search_gate") is False:
                w_acc = float(ad.get("within_acc") or ad.get("t100_199_within_acc") or 0.0)
                auroc = float(ad.get("pooled_auroc") or ad.get("auroc") or 0.0)
                n_mix = ad.get("n_mixed_val_openings")
                if n_mix is not None and int(n_mix) < 20 and w_acc >= 0.65 and auroc >= 0.70:
                    key = f"critic_n:{label}"
                    if key not in seen_keys:
                        seen_keys.add(key)
                        near_misses.append({
                            "kind": "critic_gate_sample_count_miss",
                            "run_dir": label,
                            "within_acc": round(w_acc, 4),
                            "auroc": round(auroc, 4),
                            "n_mixed_val_openings": int(n_mix),
                            "action_hint": "Critic cleared quality metrics and missed only holdout n_mixed>=20: reserve >=5 holdout shards.",
                        })

    # 2. Recent confounded predictions from research_predictions.jsonl / predictions.jsonl
    predicts, resolves = _load_prediction_ledger(runs_dir)
    resolved_ids = {str(r.get("pred_id") or "") for r in resolves}
    pending_records = [p for pid, p in predicts.items() if pid not in resolved_ids]
    recent_resolves = resolves[-max(1, int(recent_window)) :]
    for idx_rev, r in enumerate(reversed(recent_resolves)):
        if r.get("confounded") is True and r.get("succeeded") is False:
            pid = str(r.get("pred_id") or "")
            tag = str(r.get("tag") or "")
            # Skip if a newer prediction or resolution already references this pred_id or tag
            later_resolves = recent_resolves[len(recent_resolves) - idx_rev :]
            later_blob = " ".join(
                f"{x.get('pred_id', '')} {x.get('tag', '')} {x.get('hypothesis', '')} {x.get('observed_metric', '')}"
                for x in (*later_resolves, *pending_records)
            ).lower()
            if (pid and pid.lower() in later_blob) or (tag and tag.lower() in later_blob):
                continue
            key = f"conf:{pid}"
            if key not in seen_keys:
                seen_keys.add(key)
                near_misses.append({
                    "kind": "confounded_unresolved_followup",
                    "pred_id": pid,
                    "tag": tag,
                    "actual_cost_usd": r.get("actual_cost_usd"),
                    "observed_metric": str(r.get("observed_metric") or "")[:180],
                    "action_hint": "Confounded run never cleanly tested or cert-blocked: verify $0 local salvage/re-cert or clean unconfounded rerun before abandoning.",
                })
        if len(near_misses) >= 5:
            break

    return near_misses[:5]


def summarize_plateau_telemetry(
    runs_dir: Path,
    *,
    progress_awareness: Optional[Mapping[str, Any]] = None,
    handoff_path: Optional[Path] = None,
    recent_window: int = 12,
    now_ts: Optional[float] = None,
    active_waves: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    """Compute live multi-run plateau telemetry from predictions ledger, HANDOFF.md, and DB progress."""
    pa = dict(progress_awareness or {})
    predicts, resolves = _load_prediction_ledger(runs_dir)
    resolved_ids = {str(r.get("pred_id") or "") for r in resolves}
    pending = [p for pid, p in predicts.items() if pid not in resolved_ids]

    preds_since_success = 0
    spend_since_success = 0.0
    preds_since_live_promote = 0
    spend_since_live_promote = 0.0
    live_promo_open = True
    falsified_streak = 0
    confounded_streak = 0
    falsified_open = True
    confounded_open = True
    for r in reversed(resolves):
        ok = r.get("succeeded") is True
        conf = r.get("confounded") is True
        cost_r = float(r.get("actual_cost_usd") or 0.0)
        if live_promo_open:
            if _is_live_promotion_resolution(r):
                live_promo_open = False
            else:
                preds_since_live_promote += 1
                spend_since_live_promote += cost_r
        if ok:
            break
        preds_since_success += 1
        spend_since_success += cost_r
        if falsified_open:
            if not conf:
                falsified_streak += 1
            else:
                falsified_open = False
        if confounded_open:
            if conf:
                confounded_streak += 1
            else:
                confounded_open = False
    # Continue counting live-promotion streak past non-promoting offline proxy passes
    if live_promo_open and preds_since_live_promote < len(resolves):
        for r in reversed(resolves[: len(resolves) - preds_since_live_promote]):
            if _is_live_promotion_resolution(r):
                break
            preds_since_live_promote += 1
            spend_since_live_promote += float(r.get("actual_cost_usd") or 0.0)

    win_res = resolves[-max(1, int(recent_window)) :]
    win_succeeded = sum(1 for r in win_res if r.get("succeeded") is True)
    win_confounded = sum(1 for r in win_res if r.get("confounded") is True)
    win_falsified = sum(1 for r in win_res if r.get("succeeded") is False and r.get("confounded") is not True)
    win_spend = round(sum(float(r.get("actual_cost_usd") or 0.0) for r in win_res), 2)

    paradigm_counts: Counter[str] = Counter()
    exp_arms = 0
    online_opt_count = 0
    window_items: List[Tuple[str, Optional[Mapping[str, Any]]]] = [
        (str(r.get("tag") or ""), predicts.get(str(r.get("pred_id") or ""))) for r in win_res
    ]
    for p in pending[-4:]:
        window_items.append((str(p.get("tag") or ""), p))
    for tag, pred_rec in window_items:
        paradigm_counts[_classify_prediction_paradigm(tag)] += 1
        hyp = str((pred_rec or {}).get("hypothesis") or "")
        if _is_online_optimization_prediction(tag, hyp):
            online_opt_count += 1
        if pred_rec and pred_rec.get("exploration_arm") is True:
            exp_arms += 1

    total_p = sum(paradigm_counts.values())
    dom_paradigm: Optional[str] = None
    dom_share = 0.0
    if paradigm_counts:
        dom_paradigm, dom_cnt = paradigm_counts.most_common(1)[0]
        dom_share = round(dom_cnt / max(1, total_p), 3)
    online_opt_share = round(online_opt_count / max(1, len(window_items)), 3) if window_items else 0.0
    offline_or_ens_share = round(1.0 - online_opt_share, 3) if window_items else 0.0

    db_no_promote = int(pa.get("consecutive_no_promote") or 0)
    runs_since_last_promotion = max(db_no_promote, preds_since_live_promote)
    active_online_wave = _has_active_online_wave(active_waves)
    online_starvation_alarm = bool(
        len(window_items) >= 6
        and online_opt_share < 0.20
        and runs_since_last_promotion >= 4
        and not active_online_wave
    )

    handoff_headline = ""
    hp = handoff_path or (runs_dir / "HANDOFF.md")
    if hp.is_file():
        try:
            for ln in hp.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if s.startswith("## ") and "supersedes" in s.lower():
                    handoff_headline = s[:160]
                    break
            if not handoff_headline:
                for ln in hp.read_text(encoding="utf-8").splitlines():
                    s = ln.strip()
                    if s.startswith("## "):
                        handoff_headline = s[:160]
                        break
        except OSError:
            pass

    basin_ledger = compute_basin_ledger(runs_dir)
    o2_breaker = compute_o2_proxy_circuit_breaker(runs_dir, recent_window=recent_window)
    near_misses = scan_high_signal_near_misses(runs_dir, now_ts=now_ts, recent_window=recent_window)
    pivot_required = bool(
        runs_since_last_promotion >= 5
        or preds_since_success >= 4
        or preds_since_live_promote >= 6
        or bool(basin_ledger.get("retired_basins"))
        or bool(o2_breaker.get("proxy_quarantined"))
        or confounded_streak >= 2
        or online_starvation_alarm
        or (dom_share >= 0.45 and preds_since_success >= 3)
        or bool(pa.get("stagnation_alarm"))
    )

    return {
        "total_resolved_predictions": len(resolves),
        "pending_predictions": len(pending),
        "runs_since_last_promotion": runs_since_last_promotion,
        "predictions_since_last_success": preds_since_success,
        "predictions_since_last_live_promote": preds_since_live_promote,
        "recent_falsified_streak": falsified_streak,
        "recent_confounded_streak": confounded_streak,
        "spend_since_last_success_usd": round(spend_since_success, 2),
        "spend_since_last_live_promote_usd": round(spend_since_live_promote, 2),
        "retired_basins": list(basin_ledger.get("retired_basins") or []),
        "basin_ledger": basin_ledger.get("basins") or {},
        "o2_proxy_breaker": o2_breaker,
        "proxy_quarantined": bool(o2_breaker.get("proxy_quarantined")),
        "recent_window_n": len(win_res),
        "recent_window_succeeded": win_succeeded,
        "recent_window_falsified": win_falsified,
        "recent_window_confounded": win_confounded,
        "recent_window_spend_usd": win_spend,
        "active_paradigm_counts": dict(sorted(paradigm_counts.items())),
        "dominant_paradigm": dom_paradigm,
        "dominant_paradigm_share": dom_share,
        "recent_online_opt_share": online_opt_share,
        "recent_offline_or_ensemble_share": offline_or_ens_share,
        "active_online_wave": active_online_wave,
        "online_starvation_alarm": online_starvation_alarm,
        "exploration_share_recent": round(exp_arms / max(1, len(window_items)), 3) if window_items else 0.0,
        "handoff_headline": handoff_headline,
        "high_signal_near_misses": near_misses,
        "plateau_pivot_required": pivot_required,
    }


def build_director_prompt(
    cfg: DirectorConfig,
    *,
    reasons: Sequence[str],
    active_waves: Sequence[Dict[str, Any]],
    newly_finished: Sequence[Dict[str, Any]],
    new_bugs: Sequence[Dict[str, Any]],
    audit_surface: Optional[str],
    budget_state: Mapping[str, Any],
    council_dossiers: Sequence[Mapping[str, Any]] = (),
    progress_awareness: Optional[Mapping[str, Any]] = None,
    specialist_digest: str = "",
    researcher_calibration: Optional[Mapping[str, Any]] = None,
    plateau_telemetry: Optional[Mapping[str, Any]] = None,
    method_roi_ledger: Optional[Mapping[str, Any]] = None,
    lab_efficiency: Optional[Mapping[str, Any]] = None,
    new_queue_events: Sequence[Dict[str, Any]] = (),
    finished_gpu_waves: Sequence[str] = (),
) -> str:
    pa = dict(progress_awareness or {})
    pt = dict(plateau_telemetry or {})
    le = (
        dict(lab_efficiency)
        if lab_efficiency is not None
        else (
            summarize_lab_efficiency_telemetry(cfg.runs_dir, budget_state)
            if cfg.runs_dir is not None
            else {}
        )
    )
    eff_roi = (
        dict(method_roi_ledger)
        if method_roi_ledger is not None
        else (compute_method_roi_ledger(cfg.runs_dir) if cfg.runs_dir is not None else compute_method_roi_ledger(cfg.repo_dir / "runs"))
    )
    lines = [
        "You are the autonomous Cloud Research Director (Stage-3 Empirical Arbitration & Strategic Methodology Authority) on civ5-controller for CivRL.",
        "OBJECTIVE (Owner-Owned): Build the strongest legitimate vanilla-BNW Civ V AI to consistently beat Deity under strict FoW. "
        "Track TWO benchmarks separately: (1) strongest unrestricted legitimate agent (hybrid/search/planning/ES/RL all authorized) "
        "and (2) strongest search-free neural agent (PureCivFormer).",
        f"PRIMARY OPERATIONAL METRIC: time & dollars per verified playing-strength improvement "
        f"(hours_since_last_promo={le.get('hours_since_last_promotion')}, logged_spend_since_last_promo=${pt.get('spend_since_last_live_promote_usd', le.get('spend_since_last_live_promote_usd', 'unknown'))}). "
        "Every experiment and process must justify itself against this metric.",
        "FULL STRATEGIC AUTONOMY (Director-Owned): Abandon stagnant configs, replace algorithms/architectures/curricula, challenge prior methods via controlled experiments, "
        "and invest in high-leverage paradigms (Continuous Expert Iteration, FoW-safe ISMCTS/planning, credit-assignment RL, Guided ES, non-Space victories). "
        "Escalate ONLY fundamental objectives, hard constraints (BNW/FoW/untouched panels), or new budget.",
        f"Read docs/LAB_BOOK.md, docs/RESEARCH_TASTE.md, docs/STRATEGY_REGISTRY.jsonl, {cfg.handoff_path}, AGENTS.md, and docs/LEARNING_INTEGRITY_PLAYBOOK.md first.",
        "",
    ]
    alerts: List[str] = []
    if pa.get("stagnation_alarm"):
        alerts.append(
            f"!!! PROGRESS SELF-AWARENESS ALARM: {pa.get('consecutive_no_promote', 0)} consecutive non-promoted evals "
            f"(best_recent_wr={pa.get('best_recent_wr_pct')}%, flat_waves={pa.get('consecutive_flat_waves', 0)}). "
            "Engineering/proxy shifts are NOT playing-strength progress: stop cheap variations of stalled configs and pivot to structurally different paradigms per Retire-Config-Not-Family Rule."
        )
    if pt.get("online_starvation_alarm"):
        alerts.append(
            f"!!! HARD ONLINE-EXPLORATION STARVATION ALARM: online_opt={int(round(100 * float(pt.get('recent_online_opt_share') or 0.0)))}% (<20%), "
            f"offline/ens={int(round(100 * float(pt.get('recent_offline_or_ensemble_share') or 0.0)))}%, runs_since_promo={pt.get('runs_since_last_promotion', 0)}. "
            "Launch an ONLINE trajectory-generating arm (Guided ES / Curriculum ES, Online RL, or FoW-pure Search-to-Student ExIt) before any more offline/ensemble sweeps."
        )
    degraded_councils = [
        d for d in council_dossiers
        if isinstance(d, Mapping) and (
            d.get("error") or (isinstance(d.get("council_health"), Mapping) and d["council_health"].get("degraded"))
        )
    ]
    if degraded_councils:
        alerts.append(
            f"!!! P0 COUNCIL SELF-HEAL ALERT ({len(degraded_councils)} degraded): "
            f"{json.dumps([{'kind': d.get('kind'), 'health': d.get('council_health'), 'error': d.get('error')} for d in degraded_councils], sort_keys=True)} — "
            "fix provider/CLI/timeout failures in `scripts/fc_council_runner.py`."
        )
    if le.get("redundant_baseline_bundle_recommended") or pa.get("dev_deity_stale"):
        eff_notes: List[str] = []
        if le.get("redundant_baseline_bundle_recommended"):
            eff_notes.append(
                f"REDUNDANT SERIAL EVALS ({le.get('queued_serial_eval_count', 0)}: {le.get('queued_serial_eval_ids', [])}): "
                f"merge into ONE shared-baseline multi-challenger panel (saves ~${float(le.get('estimated_bundle_savings_usd') or 14.0):.0f}+)."
            )
        if pa.get("dev_deity_stale"):
            eff_notes.append(
                f"DEV-DEITY CADENCE STALE ({pa.get('exps_since_dev_deity', 0)} exps since last Deity eval): "
                "run non-sealed Dev-Deity check (seeds != 900001..900036) before more Emperor/Immortal tweaks."
            )
        if le.get("cost_drift_usd") is not None:
            eff_notes.append(
                f"cost_drift=${float(le.get('cost_drift_usd')):+.2f} ({le.get('cost_drift_pct')}%)."
            )
        if le.get("avg_eval_wall_s") is not None:
            eff_notes.append(
                f"eval_wall={le.get('avg_eval_wall_s')}s, warm_vm={le.get('warm_vm_usage_pct')}%, gpu_util={le.get('gpu_utilization_pct')}%."
            )
        alerts.append("!!! SELF-OPTIMIZING EFFICIENCY & BUNDLING MONITOR !!! " + " ".join(eff_notes))
    if pt.get("plateau_pivot_required"):
        alerts.append(
            f"!!! ANTI-PLATEAU PIVOT RULE ACTIVE (QUEUE-ENFORCED): runs_since_promo={pt.get('runs_since_last_promotion', 0)}, "
            f"preds_since_ok={pt.get('predictions_since_last_success', 0)}, fals_streak={pt.get('recent_falsified_streak', 0)}, "
            f"conf_streak={pt.get('recent_confounded_streak', 0)}, spend_since_promo=${pt.get('spend_since_last_live_promote_usd', pt.get('spend_since_last_success_usd', 0.0))}, "
            f"retired_basins={pt.get('retired_basins', [])}, proxy_quarantined={pt.get('proxy_quarantined', False)}, "
            f"dom={pt.get('dominant_paradigm')}({int(round(100 * float(pt.get('dominant_paradigm_share') or 0.0)))}%). "
            "dispatch_ready_queue_jobs() HARD-BLOCKS EXPLOIT tweaks on retired basins and caps quarantined proxy retries at <=$2. "
            "Tag every exp_queue.jsonl job with `basin_id` and `tier: LEAP|EXPLOIT` and pivot onto the 5 Structural-Leap Islands below."
        )
    if alerts:
        lines.extend(alerts)
        lines.append("")
    lines.append("=== 5 STRUCTURAL-LEAP ISLANDS (MANDATORY >=50% SPEND & >=1 OF EVERY 2 TRACKS) ===")
    for isl in STRUCTURAL_LEAP_ISLANDS:
        lines.append(
            f"  - [{isl['benchmark']}] {isl['id']} (cap ${isl['budget_cap_usd']:.0f}): {isl['summary']} | Kill: {isl['kill_criterion']}"
        )
    lines.append("")
    lines.extend([
        format_method_roi_and_hyperband_block(
            eff_roi,
            plateau_pivot_required=bool(pt.get("plateau_pivot_required")),
        ),
        "",
    ])
    near_misses = list(pt.get("high_signal_near_misses") or [])
    if near_misses:
        lines.extend([
            f"HIGH-SIGNAL NEAR-MISSES TO FOLLOW UP ({len(near_misses)}): "
            f"{json.dumps(near_misses, sort_keys=True)}",
            "",
        ])
    lines.extend([
        f"TRIGGER REASONS: {', '.join(reasons)}",
        f"PROGRESS SELF-AWARENESS: {json.dumps(pa, sort_keys=True)}",
    ])
    if pt:
        lines.append(f"PLATEAU TELEMETRY: {json.dumps(pt, sort_keys=True)}")
    if le:
        lines.append(f"LAB EFFICIENCY TELEMETRY: {json.dumps(le, sort_keys=True)}")
    lines.extend([
        f"BUDGET STATE: remaining=${budget_state.get('remaining_budget_usd', 'unknown')} / cap=${budget_state.get('total_budget_usd', 1550.0)} (reserve=${budget_state.get('reserve_floor_usd', 20.0)})",
        f"ACTIVE WAVES ({len(active_waves)}): {json.dumps(list(active_waves), sort_keys=True)}",
        f"NEWLY FINISHED WAVES ({len(newly_finished)}): {json.dumps(list(newly_finished), sort_keys=True)}",
        f"NEW OPEN BUGS ({len(new_bugs)}): {json.dumps(list(new_bugs), sort_keys=True)}",
    ])
    if new_queue_events:
        lines.append(f"NEW QUEUE EVENTS ({len(new_queue_events)}): {json.dumps(list(new_queue_events), sort_keys=True)}")
    if finished_gpu_waves:
        lines.append(f"FINISHED GPU TRACKS (A100s NOW IDLE): {json.dumps(list(finished_gpu_waves), sort_keys=True)}")
    if researcher_calibration:
        lines.append(
            f"RESEARCHER SELF-SCORECARD: {json.dumps(dict(researcher_calibration), sort_keys=True)}"
        )
    if audit_surface:
        lines.append(f"PRIORITY AUDIT SURFACE: {audit_surface}")
    if specialist_digest and specialist_digest.strip():
        lines.append("")
        lines.append(specialist_digest.strip())
    if council_dossiers:
        lines.append("")
        lines.append("COUNCIL DOSSIERS (Stage-1 independent + Stage-2 cross-exam):")
        for d in council_dossiers:
            lines.append(
                f"  - [{d.get('kind')}] report={d.get('report_path')} surface={d.get('surface')} "
                f"seats={json.dumps(d.get('seats', []))} batch_audit={json.dumps(d.get('batch_distribution_audit', {}), sort_keys=True)}"
            )
            for role, txt in (d.get("stage2_cross_exam") or {}).items():
                if txt:
                    lines.append(f"    Stage-2 ({role}): {str(txt)[:1200]}")
    lines.extend([
        "",
        "STAGE-3 REQUIRED ACTIONS & GUARDS:",
        "1. Verify & Log: NEVER accept Council consensus as proof — reproduce suspected bugs via executable test before logging CONFIRMED_BUG in runs/scientific_registry.db. "
        "Pre-register runs >=$0.50 via `python3 scripts/fc_lab_memory.py --predict ...` and resolve via `--resolve-prediction ...`. "
        "Weigh Seat-2 challenges, reserve ~10% exploration budget, log BNW/AI findings in docs/STRATEGY_REGISTRY.jsonl, and avoid adding harness infra unless bottleneck-proven.",
        "Queue costs must be explicit (expected_cost_usd or est_cost_usd). For a frozen confirmation use tier=CONFIRM, "
        "checkpoint_sha256 and a direct paired fc_eval_fleet.py or fc_eval.py command with --checkpoint and --champion. "
        "Confirmations consume budget but are separate from exploration quotas.",
        "2. Eval & Cadence: Screen finished waves on matched Emperor+Immortal Dev Panel (escalate promising arms to n >= 100 paired games) and run non-sealed Dev-Deity checks (seeds != 900001..900036) when `dev_deity_stale=True`, on >=+5pp Emperor/Immortal lift, or pre-promotion. "
        "Run Rung-0 causal triage (`scripts/fc_causal_loss_triage.py`) ONCE per new champion (NOT every turn). Triage flagged `HIGH-SIGNAL NEAR-MISSES` before abandoning.",
        "3. HIGH-VELOCITY PARALLEL THROUGHPUT (ZERO TWEAK SPAM): Idle Spot VMs cost $0 — NEVER launch a retired-basin tweak just to fill slots. "
        "Allocate >=50% of spend and >=1 of every 2 active tracks to the 5 Structural-Leap Islands via `setsid nohup` + `runs/claims/` and `runs/exp_queue.jsonl` (tagged with `basin_id` & `tier: LEAP|EXPLOIT`; exit cleanly in <10 min). "
        "For multi-gen ES climbs, pass `--keep-warm-sec 240` on gens 1..N-1 (`0` on final gen), `--pair-chunks 0`, `--max-invalid-seeds-per-pair 1..2`, and wire `fc_es_policy_opt.decide_es_step_action()`: "
        "2-gen smoke gate on unproven scopes only, 2-consecutive-declining-gen rollback & sigma damping, and skip `final_eval.sh` when `recommend_skip_final_eval` is True. "
        "Verify code fixes via `make verify` + Gate 0/1, commit & push `origin main`.",
        "4. Hard Limits & Anti-Hype Rule (Owner-Owned): $1,550 cap / $20 hard floor (former $262 scaling reserve UNLOCKED by owner — full remaining balance down to the $20 floor is authorized). "
        "NEVER claim breakthrough/promotion from p >= 0.05, interim slices, or offline proxies: require closed-loop PROMOTE (exact McNemar p < 0.05, paired CI_lo > 0, n >= 100 paired games, cp_leak == 0) plus non-sealed Dev-Deity check. "
        "Enforce vanilla BNW, zero cheating, local FoW cert (`passed: true`) before cloud launch, untouched promotion (`970001..970072`) & sealed Deity (`900001..900036`) panels. "
        "Append concise learnings to docs/LAB_BOOK.md and keep runs/HANDOFF.md under 150 lines (rolling summary, NOT append-only!).",
    ])
    return "\n".join(lines)


def run_cycle(
    cfg: DirectorConfig,
    *,
    now_ts: Optional[float] = None,
    dry_run: bool = False,
    provider_runner: Optional[Callable[[str, str, Path, int, Path], Tuple[bool, str]]] = None,
    council_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    specialist_runner: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    now = time.time() if now_ts is None else float(now_ts)
    assert cfg.runs_dir and cfg.state_path and cfg.lock_path and cfg.logs_dir
    assert cfg.budget_halt_lock_path and cfg.budget_state_path and cfg.registry_db
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)

    lock_fh = cfg.lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "locked_another_director_active", "ts": now, "dispatched": False}

        state = _load_json(cfg.state_path)
        budget_state = _load_json(cfg.budget_state_path)
        if cfg.budget_halt_lock_path.is_file() or bool(budget_state.get("budget_halted")):
            state.update({"status": "budget_halted", "last_poll_ts": now, "pid": os.getpid()})
            if not dry_run:
                write_json_atomic(cfg.state_path, state)
            return {"status": "budget_halted", "ts": now, "dispatched": False}

        launched_queue_jobs: List[Dict[str, Any]] = []
        if not dry_run and (cfg.runs_dir / "exp_queue.jsonl").is_file():
            launched_queue_jobs = dispatch_ready_queue_jobs(
                cfg.runs_dir,
                cfg.repo_dir,
                budget_state,
                budget_halt_lock_path=cfg.budget_halt_lock_path,
                now_ts=now,
            )

        active_waves, finished_waves = scan_online_rl_waves(
            cfg.runs_dir,
            now_ts=now,
            stale_sec=cfg.active_manifest_stale_sec,
            max_finished_age_hours=cfg.max_finished_age_hours,
        )
        for lj in launched_queue_jobs:
            active_waves.append({"lineage_id": f"exp_queue:{lj['id']}", "status": "launched", "pid": lj["pid"]})
        handled_waves = set(state.get("handled_waves") or [])
        newly_finished = [w for w in finished_waves if w["sig"] not in handled_waves]

        current_gpu_waves = scan_active_gpu_waves(cfg.runs_dir, now_ts=now)
        prev_gpu_waves = set(state.get("active_gpu_waves") or [])
        finished_gpu_waves = sorted(prev_gpu_waves - set(current_gpu_waves))

        queue_events = scan_exp_queue_events(
            cfg.runs_dir,
            now_ts=now,
            max_age_hours=cfg.max_finished_age_hours,
        )
        handled_queue_jobs = set(state.get("handled_queue_jobs") or [])
        new_queue_events = [e for e in queue_events if e["sig"] not in handled_queue_jobs]

        open_bugs = scan_open_bugs(cfg.registry_db)
        handled_bugs = set(int(x) for x in (state.get("handled_bugs") or []))
        new_bugs = [b for b in open_bugs if int(b["id"]) not in handled_bugs]

        last_audit_ts = float(state.get("last_audit_ts") or 0.0)
        audit_due = (now - last_audit_ts) >= (cfg.audit_interval_hours * 3600.0)
        audit_cursor = int(state.get("audit_cursor") or 0)
        audit_surface: Optional[str] = None
        if audit_due or new_bugs:
            if cfg.registry_db.is_file():
                audit_surface, _ = lab_mem.pick_least_audited_surface(
                    ROTATING_AUDIT_SURFACES, council_kind="bug_hunting", db_path=cfg.registry_db
                )
            else:
                audit_surface = ROTATING_AUDIT_SURFACES[audit_cursor % len(ROTATING_AUDIT_SURFACES)]

        reasons: List[str] = []
        if newly_finished:
            reasons.append(f"finished_waves:{len(newly_finished)}")
        if new_queue_events:
            reasons.append(f"queue_events:{len(new_queue_events)}")
        if finished_gpu_waves:
            reasons.append(f"gpu_track_finished:{len(finished_gpu_waves)}")
        if new_bugs:
            reasons.append(f"new_open_bugs:{len(new_bugs)}")
        if not active_waves:
            reasons.append("fleet_idle_no_active_wave")
        if audit_due:
            reasons.append(f"rotating_audit:{audit_cursor % len(ROTATING_AUDIT_SURFACES)}")

        last_dispatch_ts = float(state.get("last_dispatch_ts") or 0.0)
        cooldown_active = (now - last_dispatch_ts) < cfg.min_dispatch_cooldown_sec
        urgent_trigger = bool(newly_finished or new_bugs or new_queue_events or finished_gpu_waves)
        if not reasons or (cooldown_active and not urgent_trigger):
            state.update(
                {
                    "status": "idle_waves_running" if active_waves else "cooldown_wait",
                    "last_poll_ts": now,
                    "pid": os.getpid(),
                    "active_waves": [w["lineage_id"] for w in active_waves],
                    "active_gpu_waves": current_gpu_waves,
                }
            )
            if not dry_run:
                write_json_atomic(cfg.state_path, state)
            return {
                "status": state["status"],
                "ts": now,
                "dispatched": False,
                "active_waves": [w["lineage_id"] for w in active_waves],
                "active_gpu_waves": current_gpu_waves,
                "launched_queue_jobs": launched_queue_jobs,
                "reasons": reasons,
            }

        last_sci_council_ts = float(state.get("last_sci_council_ts") or 0.0)
        sci_council_due = (now - last_sci_council_ts) >= float(cfg.scientific_council_interval_sec)
        councils_to_run: List[str] = []
        if cfg.enable_councils:
            if audit_due or new_bugs:
                councils_to_run.append("bug_hunting")
            if sci_council_due and (newly_finished or not active_waves):
                councils_to_run.append("scientific_research")

        if dry_run:
            return {
                "status": "dry_run_would_dispatch",
                "ts": now,
                "dispatched": False,
                "reasons": reasons,
                "audit_surface": audit_surface,
                "councils_to_run": councils_to_run,
                "specialists_enabled": cfg.enable_specialists,
                "providers": list(cfg.providers),
            }

        progress_awareness = summarize_progress_self_awareness(cfg.registry_db)
        plateau_telemetry = summarize_plateau_telemetry(
            cfg.runs_dir,
            progress_awareness=progress_awareness,
            handoff_path=cfg.handoff_path,
            now_ts=now,
            active_waves=active_waves,
        )
        lab_efficiency = summarize_lab_efficiency_telemetry(
            cfg.runs_dir,
            budget_state,
            now_ts=now,
            registry_db=cfg.registry_db,
        )
        method_roi_ledger = compute_method_roi_ledger(cfg.runs_dir)
        researcher_calibration = lab_mem.summarize_researcher_calibration(db_path=cfg.registry_db)
        council_cycle_idx = int(state.get("council_cycle_idx") or 0)
        specialist_result: Dict[str, Any] = {}
        specialist_digest = ""
        if cfg.enable_specialists:
            s_fn = specialist_runner or specialists.run_due_specialists
            try:
                specialist_result = s_fn(
                    repo_dir=cfg.repo_dir,
                    runs_dir=cfg.runs_dir,
                    registry_db=cfg.registry_db,
                    cycle_idx=council_cycle_idx,
                    now_ts=now,
                )
                specialist_digest = str(specialist_result.get("compact_digest") or "").strip()
            except Exception as exc:
                specialist_result = {"ran": [], "skipped": [], "error": f"{type(exc).__name__}:{exc}"}

        council_dossiers: List[Dict[str, Any]] = []
        async_councils_spawned: List[str] = []
        if councils_to_run:
            c_fn = council_runner or council.run_two_stage_council
            spec_ctx = f" specialist_analysts={specialist_digest};" if specialist_digest else ""
            ctx_summary = (
                f"reasons={reasons}; progress_awareness={json.dumps(progress_awareness, sort_keys=True)}; "
                f"plateau_telemetry={json.dumps(plateau_telemetry, sort_keys=True)}; "
                f"lab_efficiency={json.dumps(lab_efficiency, sort_keys=True)}; "
                f"method_roi_top={json.dumps(method_roi_ledger.get('top_recommended_families', []), sort_keys=True)}; "
                f"researcher_calibration={json.dumps(dict(researcher_calibration or {}), sort_keys=True)}; "
                f"budget_remaining=${budget_state.get('remaining_budget_usd', 'unknown')}; "
                f"active_waves={[w['lineage_id'] for w in active_waves]}; "
                f"newly_finished={[w['sig'] for w in newly_finished]}; "
                f"new_queue_events={[e['sig'] for e in new_queue_events]}; "
                f"finished_gpu_waves={finished_gpu_waves}; "
                f"new_bugs={[(b['id'], b['severity'], b['title']) for b in new_bugs]};{spec_ctx} "
                f"READ docs/LAB_BOOK.md, docs/RESEARCH_TASTE.md, and docs/STRATEGY_REGISTRY.jsonl FIRST to avoid repeating documented dead ends and build on calibrated priors."
            )
            if cfg.async_councils and council_runner is None:
                # Non-blocking background advisor: read already-completed dossiers in <1ms and spawn
                # exception-only background reviews without ever delaying the Director turn.
                last_read_ts = float(state.get("last_read_council_ts") or 0.0)
                council_dossiers.extend(_load_unread_council_dossiers(cfg.runs_dir, since_ts=last_read_ts))
                exception_trigger = bool(
                    plateau_telemetry.get("plateau_pivot_required")
                    or int(plateau_telemetry.get("recent_falsified_streak") or 0) >= 3
                    or int(plateau_telemetry.get("recent_confounded_streak") or 0) >= 2
                    or new_bugs
                    or lab_efficiency.get("redundant_baseline_bundle_recommended")
                    or progress_awareness.get("dev_deity_stale")
                )
                if exception_trigger:
                    for c_kind in councils_to_run:
                        pid = _spawn_async_council(
                            kind=c_kind,
                            repo_dir=cfg.repo_dir,
                            runs_dir=cfg.runs_dir,
                            registry_db=cfg.registry_db,
                            cycle_idx=council_cycle_idx,
                            context_summary=ctx_summary,
                            surface=audit_surface if c_kind == "bug_hunting" else None,
                        )
                        if pid is not None:
                            async_councils_spawned.append(f"{c_kind}:{pid}")
            else:
                def _run_one_council(c_kind: str) -> Dict[str, Any]:
                    try:
                        return c_fn(
                            kind=c_kind,
                            repo_dir=cfg.repo_dir,
                            runs_dir=cfg.runs_dir,
                            registry_db=cfg.registry_db,
                            cycle_idx=council_cycle_idx,
                            context_summary=ctx_summary,
                            surface=audit_surface if c_kind == "bug_hunting" else None,
                        )
                    except Exception as exc:
                        return {"kind": c_kind, "error": f"{type(exc).__name__}:{exc}"}

                if len(councils_to_run) == 1:
                    council_dossiers.append(_run_one_council(councils_to_run[0]))
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(councils_to_run)) as ex:
                        council_dossiers.extend(ex.map(_run_one_council, councils_to_run))
        elif cfg.enable_councils and cfg.async_councils and council_runner is None:
            last_read_ts = float(state.get("last_read_council_ts") or 0.0)
            council_dossiers.extend(_load_unread_council_dossiers(cfg.runs_dir, since_ts=last_read_ts))

        prompt = build_director_prompt(
            cfg,
            reasons=reasons,
            active_waves=active_waves,
            newly_finished=newly_finished,
            new_bugs=new_bugs,
            audit_surface=audit_surface,
            budget_state=budget_state,
            council_dossiers=council_dossiers,
            progress_awareness=progress_awareness,
            specialist_digest=specialist_digest,
            researcher_calibration=researcher_calibration,
            plateau_telemetry=plateau_telemetry,
            method_roi_ledger=method_roi_ledger,
            lab_efficiency=lab_efficiency,
            new_queue_events=new_queue_events,
            finished_gpu_waves=finished_gpu_waves,
        )

        cooldowns: Dict[str, float] = {
            str(k): float(v)
            for k, v in (state.get("provider_cooldowns") or {}).items()
            if isinstance(v, (int, float))
        }
        ordered_providers = order_providers_by_health(cfg.providers, cooldowns, now)

        runner = provider_runner or default_provider_runner
        attempts: List[Dict[str, str]] = []
        chosen_provider: Optional[str] = None
        for prov in ordered_providers:
            log_p = cfg.logs_dir / f"{int(now)}_{prov}.log"
            ok, detail = runner(prov, prompt, cfg.repo_dir, cfg.turn_timeout_sec, log_p)
            attempts.append({"provider": prov, "ok": str(ok), "detail": detail, "log": str(log_p)})
            if ok:
                cooldowns.pop(prov, None)
                chosen_provider = prov
                break
            if cfg.provider_cooldown_sec > 0:
                cooldowns[prov] = now + float(cfg.provider_cooldown_sec)
        # Prune expired cooldown entries
        state["provider_cooldowns"] = {k: round(v, 1) for k, v in cooldowns.items() if v > now}

        state["last_poll_ts"] = now
        state["last_dispatch_ts"] = now
        state["pid"] = os.getpid()
        state["last_attempts"] = attempts
        state["last_reasons"] = reasons
        state["active_waves"] = [w["lineage_id"] for w in active_waves]
        if chosen_provider is not None:
            state["status"] = "dispatched_ok"
            state["active_provider"] = chosen_provider
            state["last_success_ts"] = now
            state["consecutive_failures"] = 0
            state["active_gpu_waves"] = current_gpu_waves
            state["handled_waves"] = sorted(handled_waves | {w["sig"] for w in newly_finished})[-200:]
            state["handled_queue_jobs"] = sorted(handled_queue_jobs | {e["sig"] for e in new_queue_events})[-200:]
            state["handled_bugs"] = sorted(handled_bugs | {int(b["id"]) for b in new_bugs})[-200:]
            if council_dossiers:
                state["last_read_council_ts"] = now
            if councils_to_run:
                state["council_cycle_idx"] = council_cycle_idx + 1
                if "scientific_research" in councils_to_run:
                    state["last_sci_council_ts"] = now
                state["last_council_reports"] = [
                    str(d.get("report_path") or d.get("error") or "") for d in council_dossiers
                ]
                if async_councils_spawned:
                    state["last_async_councils_spawned"] = async_councils_spawned
                any_degraded = any(
                    bool(d.get("error")) or bool((d.get("council_health") or {}).get("degraded"))
                    for d in council_dossiers
                    if isinstance(d, Mapping)
                )
                state["consecutive_council_degraded"] = (
                    int(state.get("consecutive_council_degraded") or 0) + 1 if any_degraded else 0
                )
            if cfg.enable_specialists:
                state["last_specialist_ran"] = list(specialist_result.get("ran") or [])
                state["last_specialist_digest_path"] = str(specialist_result.get("digest_path") or "")
            if audit_due:
                state["last_audit_ts"] = now
                state["audit_cursor"] = audit_cursor + 1
        else:
            state["status"] = "all_providers_exhausted_safe_mode"
            state["consecutive_failures"] = int(state.get("consecutive_failures") or 0) + 1
            if not finished_gpu_waves:
                state["active_gpu_waves"] = current_gpu_waves

        write_json_atomic(cfg.state_path, state)
        return {
            "status": state["status"],
            "ts": now,
            "dispatched": chosen_provider is not None,
            "provider": chosen_provider,
            "reasons": reasons,
            "councils": [d.get("kind") for d in council_dossiers],
            "specialists_ran": list(specialist_result.get("ran") or []),
            "launched_queue_jobs": launched_queue_jobs,
            "new_queue_events": [e["sig"] for e in new_queue_events],
            "finished_gpu_waves": finished_gpu_waves,
            "plateau_pivot_required": bool(plateau_telemetry.get("plateau_pivot_required")),
            "dev_deity_stale": bool(progress_awareness.get("dev_deity_stale")),
            "redundant_baseline_bundle_recommended": bool(lab_efficiency.get("redundant_baseline_bundle_recommended")),
            "near_misses": len(plateau_telemetry.get("high_signal_near_misses") or []),
            "attempts": attempts,
        }
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        lock_fh.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic Cloud Research Director Supervisor")
    ap.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    ap.add_argument("--providers", default=",".join(DEFAULT_PROVIDERS))
    ap.add_argument("--turn-timeout-sec", type=int, default=1800)
    ap.add_argument("--audit-interval-hours", type=float, default=4.0)
    ap.add_argument("--sci-council-interval-min", type=float, default=120.0)
    ap.add_argument("--cooldown-sec", type=float, default=120.0)
    ap.add_argument("--skip-councils", action="store_true")
    ap.add_argument("--skip-specialists", action="store_true")
    ap.add_argument("--dispatch-queue-only", action="store_true", help="Deterministically dispatch ready runs/exp_queue.jsonl jobs without running LLM councils/director")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed-existing", action="store_true", help="Mark currently finished waves/bugs handled without dispatching")
    a = ap.parse_args(argv)
    provs = tuple(p.strip() for p in str(a.providers).split(",") if p.strip())
    cfg = DirectorConfig(
        repo_dir=a.repo_dir,
        providers=provs or DEFAULT_PROVIDERS,
        turn_timeout_sec=a.turn_timeout_sec,
        audit_interval_hours=a.audit_interval_hours,
        scientific_council_interval_sec=max(0.0, float(a.sci_council_interval_min) * 60.0),
        min_dispatch_cooldown_sec=a.cooldown_sec,
        enable_councils=not a.skip_councils,
        enable_specialists=not a.skip_specialists,
    )
    if a.dispatch_queue_only:
        assert cfg.runs_dir and cfg.budget_state_path and cfg.budget_halt_lock_path
        bstate = _load_json(cfg.budget_state_path)
        launched = dispatch_ready_queue_jobs(
            cfg.runs_dir,
            cfg.repo_dir,
            bstate,
            budget_halt_lock_path=cfg.budget_halt_lock_path,
        )
        if launched:
            print(f"[exp-queue] {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} launched={json.dumps(launched)}", flush=True)
        return 0
    if a.seed_existing:
        now = time.time()
        assert cfg.runs_dir and cfg.state_path and cfg.registry_db
        _, fin = scan_online_rl_waves(cfg.runs_dir, now_ts=now, stale_sec=cfg.active_manifest_stale_sec, max_finished_age_hours=cfg.max_finished_age_hours)
        qev = scan_exp_queue_events(cfg.runs_dir, now_ts=now, max_age_hours=cfg.max_finished_age_hours)
        bugs = scan_open_bugs(cfg.registry_db)
        st = _load_json(cfg.state_path)
        st["handled_waves"] = sorted(set(st.get("handled_waves") or []) | {w["sig"] for w in fin})[-200:]
        st["handled_queue_jobs"] = sorted(set(st.get("handled_queue_jobs") or []) | {e["sig"] for e in qev})[-200:]
        st["handled_bugs"] = sorted(set(int(x) for x in (st.get("handled_bugs") or [])) | {int(b["id"]) for b in bugs})[-200:]
        st["active_gpu_waves"] = scan_active_gpu_waves(cfg.runs_dir, now_ts=now)
        st.setdefault("last_audit_ts", now)
        st["status"] = "seeded"
        st["last_poll_ts"] = now
        write_json_atomic(cfg.state_path, st)
        print(f"[director-supervisor] seeded handled_waves={len(st['handled_waves'])} handled_bugs={len(st['handled_bugs'])}", flush=True)
        return 0
    res = run_cycle(cfg, dry_run=a.dry_run)
    print(f"[director-supervisor] {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {json.dumps(res)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
