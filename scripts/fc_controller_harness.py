#!/usr/bin/env python3
"""Code-enforced Self-Driving Breakthrough Harness Watchdog for civ5-controller.

Integrates the 3 unanimous Claude + Codex multi-agent coordination upgrades:
  1. Atomic VM/GPU leases (`runs/claims/<vm>.json` via `fc_lab_coord.py`) —
     purges expired/dead-PID leases and counts ONLY truly unclaimed VMs as idle.
  2. Durable Candidate Promotion Queue (`runs/candidates.jsonl`) — compaction-
     proof handoff (`queued_virgin -> running_virgin -> queued_rep2 -> promoted`)
     with `PROMOTION_QUEUE_IDLE` priority dispatch and interrupt suppression
     while any virgin/replication gate is actively running.
  3. Strict Gate Accounting & Event-Driven Cross-Model Council — requires
     explicit gate types (`virgin_gate`/`replication_gate`) deduplicated by
     `(candidate, wave_id)`, triggers Codex (+ Claude if installed) + Forensics
     immediately when a virgin gate fails (with a 90-min backstop), and never
     lets shell tasks or uncategorized rows trigger false alarms.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_lab_coord import format_taste_memory_brief, list_active_claims, summarize_candidate_queue
from fc_taste import compute_taste_stats, format_taste_digest, write_taste_scorecard_md

EXPLICIT_GATE_TYPES = {"virgin_gate", "replication_gate"}
NON_GATE_TYPES = {"fast_screen", "screen", "gpu_triage", "diagnostic", "harvest", "ablation"}
COUNCIL_TRIGGER_KINDS = {"COUNCIL_ON_GATE_FAIL", "COUNCIL_BACKSTOP", "PLATEAU_BREAKER"}
MANAGED_WORKER_PREFIX = "civ5-rl-"
CONTROLLER_VM_NAME = "civ5-controller"


@dataclasses.dataclass
class HarnessConfig:
    repo_dir: Path = Path("/home/guido/civ")
    ledger_path: Path = Path("/home/guido/civ/runs/lab_velocity_ledger.jsonl")
    claims_dir: Path = Path("/home/guido/civ/runs/claims")
    queue_path: Path = Path("/home/guido/civ/runs/candidates.jsonl")
    outcomes_path: Optional[Path] = None
    scorecard_md_path: Optional[Path] = None
    hypotheses_path: Path = Path("/home/guido/civ/experiments/hypotheses.jsonl")
    state_path: Path = Path("/home/guido/civ/runs/harness_watchdog_state.json")
    decisions_path: Path = Path("/home/guido/civ/runs/harness_decisions.jsonl")
    tmux_session: str = "civ"
    gcp_account: str = ""
    gcp_project: str = "reinforcenow"
    poll_interval_sec: int = 300  # 5 min heartbeat
    idle_nudge_min: float = 5.0
    plateau_min: float = 120.0
    plateau_zero_promo_waves: int = 3
    council_failed_gates_threshold: int = 3
    council_backstop_min: float = 120.0
    min_active_subagents: int = 4
    min_unclaimed_idle_vms: int = 6
    alarm_cooldown_min: float = 25.0
    budget_reserve_usd: float = 20.0
    total_budget_usd: float = 250.0
    cpu_vm_hourly_usd: float = 0.65
    gpu_vm_hourly_usd: float = 3.67
    frozen_pane_min: float = 30.0
    frozen_pane_with_gate_min: float = 60.0
    orphan_vm_min_polls: int = 2
    orphan_vm_grace_min: float = 9.0
    council_attempt_cooldown_min: float = 45.0
    auto_revive_cooldown_min: float = 15.0

    def __post_init__(self) -> None:
        if self.outcomes_path is None:
            self.outcomes_path = self.queue_path.parent / "taste_outcomes.jsonl"
        if self.scorecard_md_path is None:
            self.scorecard_md_path = self.queue_path.parent / "taste_scorecard.md"


@dataclasses.dataclass
class LabSnapshot:
    now_ts: float
    total_virgin_gates: int
    failed_virgin_gates: int
    recent_zero_promo_streak: int
    minutes_since_last_promotion: Optional[float]
    screens_per_hr: float
    virgin_evals_per_hr: float
    total_spend_usd: float
    running_cpu_vms: List[str]
    terminated_cpu_vms: List[str]
    unclaimed_idle_vms: List[str]
    active_claims: Dict[str, Dict[str, Any]]
    running_gpu_vms: List[str]
    queued_candidates: List[Dict[str, Any]]
    running_gates: List[Dict[str, Any]]
    active_subagents: int
    active_tasks: int
    controller_idle_at_prompt: bool
    has_queued_messages: bool
    pane_tail: str = ""


def _classify_ledger_row(rec: Dict[str, Any]) -> str:
    """Strictly classify ledger rows so diagnostics/triage never inflate virgin gate streaks."""
    kind = str(rec.get("record_type", rec.get("kind", ""))).strip().lower()
    if kind in EXPLICIT_GATE_TYPES:
        return kind
    if kind in NON_GATE_TYPES:
        return kind
    wid = str(rec.get("wave_id", "")).strip().lower()
    panel = str(rec.get("panel_id", "")).strip().lower()
    if bool(rec.get("is_fast_screen")) or wid.startswith(("fs", "s0", "fast_", "screen_")):
        return "fast_screen"
    if "triage" in wid or "ablation" in wid:
        return "gpu_triage"
    # Legacy completed virgin gate records carry panel_id starting with virgin_ or explicit wave prefix
    if panel.startswith("virgin_") or wid.startswith(("virgin_gate_", "phasec12_", "wave3_", "wave4_", "wave5_")):
        return "virgin_gate"
    return "diagnostic"


def parse_ledger(ledger_path: Path, now_ts: Optional[float] = None) -> Dict[str, Any]:
    """Read runs/lab_velocity_ledger.jsonl with strict gate typing & deduplication."""
    now_ts = time.time() if now_ts is None else now_ts
    if not ledger_path.exists():
        return {
            "total_virgin_gates": 0,
            "failed_virgin_gates": 0,
            "recent_zero_promo_streak": 0,
            "minutes_since_last_promotion": None,
            "screens_per_hr": 0.0,
            "virgin_evals_per_hr": 0.0,
            "total_spend_usd": 0.0,
        }

    records: List[Dict[str, Any]] = []
    for raw in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            records.append(json.loads(raw))
        except json.JSONDecodeError:
            continue

    total_spend = 0.0
    dedup_gates: Dict[Tuple[str, str], Dict[str, Any]] = {}
    gate_order: List[Tuple[str, str]] = []
    fast_screens: List[Dict[str, Any]] = []
    last_promo_ts: Optional[float] = None
    first_ts: Optional[float] = None

    for rec in records:
        cost = float(rec.get("compute_usd", rec.get("actual_usd", rec.get("cost_usd", 0.0))) or 0.0)
        total_spend += max(0.0, cost)
        ts = _extract_timestamp(rec)
        if ts is not None:
            first_ts = ts if first_ts is None else min(first_ts, ts)

        cls = _classify_ledger_row(rec)
        if cls == "fast_screen":
            fast_screens.append(rec)
        elif cls in EXPLICIT_GATE_TYPES:
            key = (str(rec.get("candidate", "")), str(rec.get("wave_id", "")))
            if key not in dedup_gates:
                gate_order.append(key)
            dedup_gates[key] = rec
            if bool(rec.get("confirmed_improvement")) or bool(rec.get("promoted")):
                if ts is not None:
                    last_promo_ts = ts if last_promo_ts is None else max(last_promo_ts, ts)

    virgin_gates = [dedup_gates[k] for k in gate_order]
    failed_gates = sum(
        1 for r in virgin_gates
        if not (bool(r.get("confirmed_improvement")) or bool(r.get("promoted")))
    )

    streak = 0
    for rec in reversed(virgin_gates):
        if bool(rec.get("confirmed_improvement")) or bool(rec.get("promoted")):
            break
        streak += 1

    window_sec = 7200.0
    recent_screens = [r for r in fast_screens if (_extract_timestamp(r) or 0.0) >= now_ts - window_sec]
    recent_virgins = [r for r in virgin_gates if (_extract_timestamp(r) or 0.0) >= now_ts - window_sec]

    elapsed_hr = max(0.5, min(2.0, (now_ts - first_ts) / 3600.0)) if first_ts is not None else 1.0
    screens_per_hr = len(recent_screens) / elapsed_hr
    virgin_evals_per_hr = len(recent_virgins) / elapsed_hr

    if last_promo_ts is not None:
        mins_since_promo: Optional[float] = max(0.0, (now_ts - last_promo_ts) / 60.0)
    elif first_ts is not None and virgin_gates:
        mins_since_promo = max(0.0, (now_ts - first_ts) / 60.0)
    else:
        mins_since_promo = None

    return {
        "total_virgin_gates": len(virgin_gates),
        "failed_virgin_gates": failed_gates,
        "recent_zero_promo_streak": streak,
        "minutes_since_last_promotion": mins_since_promo,
        "screens_per_hr": round(screens_per_hr, 2),
        "virgin_evals_per_hr": round(virgin_evals_per_hr, 2),
        "total_spend_usd": round(total_spend, 4),
    }


def _extract_timestamp(rec: Dict[str, Any]) -> Optional[float]:
    for key in ("timestamp_unix", "finished_ts", "ts", "created_ts"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and val > 1_000_000_000:
            return float(val)
    for key in ("timestamp_utc", "timestamp", "created_at", "finished_at"):
        val = rec.get(key)
        if isinstance(val, str) and len(val) >= 19:
            try:
                from datetime import datetime, timezone

                s = val.replace("Z", "+00:00")
                dt = datetime.fromisoformat(s)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.timestamp()
            except ValueError:
                continue
    return None


def parse_tmux_status(pane_text: str) -> Dict[str, Any]:
    """Infer subagent/task count, idle state, and queued-message state from tmux pane."""
    sub_m = re.search(r"(\d+)\s+subagent\(s\)", pane_text)
    task_m = re.search(r"(\d+)\s+task\(s\)", pane_text)
    active_subagents = int(sub_m.group(1)) if sub_m else 0
    active_tasks = int(task_m.group(1)) if task_m else 0
    has_queued = "Press up to edit queued messages" in pane_text or "alt+m to send immediately" in pane_text
    is_working = (
        "esc to cancel" in pane_text
        or any(ch in pane_text[-600:] for ch in ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", "⣾", "⣽", "⣻", "⢿", "⡿", "⣟", "⣯", "⣷"))
    )
    idle_at_prompt = (not is_working) and (not has_queued) and (active_subagents == 0) and (active_tasks == 0)
    return {
        "active_subagents": active_subagents,
        "active_tasks": active_tasks,
        "controller_idle_at_prompt": idle_at_prompt,
        "has_queued_messages": has_queued,
        "is_working": is_working,
    }


def _is_managed_worker_vm(name: str) -> bool:
    """Strictly restrict VM management to CivRL workers (`civ5-rl-*`), never controller or non-civ VMs."""
    return bool(name) and name.startswith(MANAGED_WORKER_PREFIX) and name != CONTROLLER_VM_NAME


def _load_state(state_path: Path) -> Dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_state_atomic(state_path: Path, state: Dict[str, Any]) -> None:
    """Persist watchdog state atomically via same-directory temp file + os.replace."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(state_path.parent),
            prefix=f".{state_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            json.dump(state, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(state_path))
    except Exception:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def _append_decision(decisions_path: Path, record: Dict[str, Any]) -> None:
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    with decisions_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def compute_effective_spend(ledger_spend_usd: float, state: Dict[str, Any]) -> float:
    """Effective spend is max(ledger_spend, accumulated estimated_live_burn_usd)."""
    est_burn = float(state.get("estimated_live_burn_usd", 0.0) or 0.0)
    return max(float(ledger_spend_usd or 0.0), est_burn)


def accumulate_live_burn(snap: LabSnapshot, state: Dict[str, Any], cfg: HarnessConfig) -> float:
    """Estimate incremental live VM/GPU burn since last poll and accumulate into state."""
    prev_burn = float(state.get("estimated_live_burn_usd", 0.0) or 0.0)
    last_poll_ts = state.get("last_poll_ts")
    if last_poll_ts is not None:
        dt_sec = max(0.0, float(snap.now_ts) - float(last_poll_ts))
        dt_hr = dt_sec / 3600.0
        hourly_rate = (
            len(snap.running_cpu_vms) * cfg.cpu_vm_hourly_usd
            + len(snap.running_gpu_vms) * cfg.gpu_vm_hourly_usd
        )
        new_burn = round(prev_burn + hourly_rate * dt_hr, 6)
    else:
        new_burn = round(prev_burn, 6)
    state["estimated_live_burn_usd"] = new_burn
    return new_burn


def _safe_mtime(path: Path) -> float:
    try:
        return float(path.stat().st_mtime) if path.exists() else 0.0
    except OSError:
        return 0.0


def compute_progress_signature(snap: LabSnapshot, cfg: HarnessConfig) -> str:
    """Progress signature = sha256(pane_tail) + max_mtime(ledger, queue, decisions)."""
    pane_hash = hashlib.sha256((snap.pane_tail or "").encode("utf-8", errors="replace")).hexdigest()[:16]
    max_mtime = max(
        _safe_mtime(cfg.ledger_path),
        _safe_mtime(cfg.queue_path),
        _safe_mtime(cfg.decisions_path),
    )
    return f"{pane_hash}:{max_mtime:.3f}"


def evaluate_triggers(
    snap: LabSnapshot,
    state: Dict[str, Any],
    cfg: HarnessConfig,
) -> List[Dict[str, Any]]:
    """Pure decision engine implementing queue-first dispatch and event-driven council."""
    triggers: List[Dict[str, Any]] = []
    effective_spend = compute_effective_spend(snap.total_spend_usd, state)
    remaining_budget = cfg.total_budget_usd - effective_spend
    if remaining_budget <= cfg.budget_reserve_usd:
        return []  # Respect hard budget floor — never push new compute spend

    last_fired: Dict[str, float] = state.get("last_fired", {})
    cooldown_sec = cfg.alarm_cooldown_min * 60.0
    gate_running = len(snap.running_gates) > 0

    def can_fire(name: str, custom_cooldown_sec: Optional[float] = None) -> bool:
        cd = cooldown_sec if custom_cooldown_sec is None else custom_cooldown_sec
        return (snap.now_ts - float(last_fired.get(name, 0.0))) >= cd

    # 1. Idle prompt guard (controller stopped completely)
    idle_since = state.get("idle_since_ts")
    if snap.controller_idle_at_prompt:
        if idle_since is not None and (snap.now_ts - float(idle_since)) >= cfg.idle_nudge_min * 60.0:
            if can_fire("IDLE_NUDGE", custom_cooldown_sec=10 * 60.0):
                triggers.append({
                    "kind": "IDLE_NUDGE",
                    "priority": 1,
                    "reason": f"Controller sat idle at prompt for {(snap.now_ts - float(idle_since))/60.0:.1f} min with ${remaining_budget:.1f} remaining.",
                })

    # 2. Promotion-Queue Priority Alarm (replaces blind VELOCITY_ALARM — get winners promoted!)
    if snap.queued_candidates and not gate_running and can_fire("PROMOTION_QUEUE_IDLE", custom_cooldown_sec=15 * 60.0):
        top_cands = [str(c.get("candidate_id")) for c in snap.queued_candidates[:3]]
        triggers.append({
            "kind": "PROMOTION_QUEUE_IDLE",
            "priority": 2,
            "reason": (
                f"{len(snap.queued_candidates)} fast-screen winner(s) waiting in runs/candidates.jsonl "
                f"({top_cands}) while 0 virgin/replication gates are running. Give Track 6 first claim on freed VMs!"
            ),
        })

    # 3. Diagnostic-Only Council & Plateau-Breaker (SUPPRESSED while a virgin/replication gate is in flight!)
    # Most candidates should lose; only fire the 3-model council when >=3 new gates fail (screen->virgin disconnect)
    # or on the 120-minute diagnostic backstop. Guarded by COUNCIL_ATTEMPT cooldown so failed injects never spam peers.
    council_attempt_ready = can_fire(
        "COUNCIL_ATTEMPT",
        custom_cooldown_sec=cfg.council_attempt_cooldown_min * 60.0,
    )
    if not gate_running and council_attempt_ready:
        last_audited_failed = int(state.get("last_audited_failed_gates", 0) or 0)
        new_failed_gates = snap.failed_virgin_gates - last_audited_failed
        screen_disconnect = new_failed_gates >= cfg.council_failed_gates_threshold

        plateau_hit = (
            snap.recent_zero_promo_streak >= cfg.plateau_zero_promo_waves
            and (
                snap.minutes_since_last_promotion is None
                or snap.minutes_since_last_promotion >= cfg.plateau_min
            )
        )
        if screen_disconnect and plateau_hit and can_fire("PLATEAU_BREAKER", custom_cooldown_sec=60 * 60.0):
            triggers.append({
                "kind": "PLATEAU_BREAKER",
                "priority": 3,
                "reason": (
                    f"{new_failed_gates} consecutive screen winners failed virgin gates since last audit "
                    f"(streak={snap.recent_zero_promo_streak}, {snap.minutes_since_last_promotion or 0.0:.0f} min without promotion). "
                    "Diagnose screen->virgin disconnect & recurring gameplay failure."
                ),
            })
        elif screen_disconnect and can_fire("COUNCIL_ON_GATE_FAIL", custom_cooldown_sec=45 * 60.0):
            triggers.append({
                "kind": "COUNCIL_ON_GATE_FAIL",
                "priority": 3,
                "reason": (
                    f"{new_failed_gates} virgin gates failed since last audit ({last_audited_failed}->{snap.failed_virgin_gates}). "
                    "Triggering diagnostic 3-model council."
                ),
            })
        elif can_fire("COUNCIL_BACKSTOP", custom_cooldown_sec=cfg.council_backstop_min * 60.0):
            triggers.append({
                "kind": "COUNCIL_BACKSTOP",
                "priority": 4,
                "reason": f"{cfg.council_backstop_min:.0f}-minute diagnostic council backstop.",
            })

    # 4. Claim-aware Underutilization alarm (counts real subagents + truly unclaimed idle VMs only)
    if (
        snap.active_subagents < cfg.min_active_subagents
        and len(snap.unclaimed_idle_vms) >= cfg.min_unclaimed_idle_vms
        and can_fire("UNDERUTILIZATION")
    ):
        triggers.append({
            "kind": "UNDERUTILIZATION",
            "priority": 5,
            "reason": (
                f"Only {snap.active_subagents} active research subagent(s) (target >= {cfg.min_active_subagents}) "
                f"while {len(snap.unclaimed_idle_vms)} UNCLAIMED Spot CPU VMs sit idle "
                f"(active leases={len(snap.active_claims)}, tasks={snap.active_tasks})."
            ),
        })

    triggers.sort(key=lambda x: x["priority"])
    return triggers


def run_external_peer_critique(
    snap: LabSnapshot,
    triggers: Sequence[Dict[str, Any]],
    cfg: HarnessConfig,
    timeout_sec: int = 90,
    taste_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Invoke available cross-model CLI peers (codex, claude) read-only for independent critique."""
    critique_dir = cfg.repo_dir / "runs" / "council_critiques"
    critique_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime(snap.now_ts))
    taste_digest = format_taste_digest(cfg.outcomes_path, cfg.hypotheses_path, stats=taste_stats)
    taste_brief = format_taste_memory_brief(cfg.hypotheses_path)
    taste_section = (
        f" Empirical Taste Scorecard: {taste_digest}. Priors/Dead-Ends: {taste_brief}."
        if (taste_digest or taste_brief)
        else ""
    )
    prompt = (
        "You are an independent adversarial Red-Team Reviewer auditing the Civ5 RL lab. "
        f"Live metrics: virgin_gates={snap.total_virgin_gates}, failed_gates={snap.failed_virgin_gates}, "
        f"zero_promo_streak={snap.recent_zero_promo_streak}, screens_per_hr={snap.screens_per_hr:.2f}, "
        f"virgin_evals_per_hr={snap.virgin_evals_per_hr:.2f}, spend_usd={snap.total_spend_usd:.2f}, "
        f"cpu_vms={len(snap.running_cpu_vms)}run/{len(snap.unclaimed_idle_vms)}unclaimed_idle, "
        f"queued_candidates={len(snap.queued_candidates)}, running_gates={len(snap.running_gates)}, "
        f"active={snap.active_subagents}sub/{snap.active_tasks}task, triggers={[t['kind'] for t in triggers]}. "
        "Inspect runs/lab_velocity_dashboard.md, runs/candidates.jsonl, experiments/hypotheses.jsonl, and docs/controller_harness.md if present (read-only)."
        f"{taste_section} "
        "Give EXACTLY 3 concise, brutal bullet challenges (<=25 words each): "
        "(1) Unmeasured forecast to test cheaply, (2) #1 promotion-funnel or wall-clock bottleneck, "
        "(3) Clean structural AI/RL/architecture change to break the Elo plateau."
    )
    outputs: Dict[str, str] = {}

    if shutil.which("codex"):
        try:
            res = subprocess.run(
                ["codex", "exec", "--skip-git-repo-check", "--sandbox", "read-only", prompt],
                cwd=str(cfg.repo_dir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            txt = (res.stdout or "").strip()
            if res.returncode == 0 and txt:
                out_file = critique_dir / f"{ts_tag}_codex.md"
                out_file.write_text(txt, encoding="utf-8")
                outputs["codex"] = str(out_file)
        except Exception:
            pass

    if shutil.which("claude"):
        try:
            res = subprocess.run(
                ["claude", "-p", "--permission-mode", "plan", "--allowedTools", "Read,Glob,Grep", "--", prompt],
                cwd=str(cfg.repo_dir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            txt = (res.stdout or "").strip()
            if res.returncode == 0 and txt:
                out_file = critique_dir / f"{ts_tag}_claude.md"
                out_file.write_text(txt, encoding="utf-8")
                outputs["claude"] = str(out_file)
        except Exception:
            pass

    return outputs


def format_intervention_message(
    triggers: Sequence[Dict[str, Any]],
    snap: LabSnapshot,
    cfg: HarnessConfig,
    peer_files: Optional[Dict[str, str]] = None,
    taste_stats: Optional[Dict[str, Any]] = None,
) -> str:
    """Build ONE compact single-line tmux prompt combining active triggers."""
    kinds = "+".join(t["kind"] for t in triggers)
    reasons = " | ".join(f"{t['kind']}: {t['reason']}" for t in triggers)
    needs_council = any(t["kind"] in COUNCIL_TRIGGER_KINDS for t in triggers)
    peer_note = ""
    if peer_files:
        peer_list = ", ".join(f"{k}={v}" for k, v in sorted(peer_files.items()))
        peer_note = f" READ EXTERNAL PEER CRITIQUE(S) FIRST: {peer_list} — answer every point with ACCEPT or FALSIFIED(measured). "

    if needs_council:
        action_tail = (
            f"{peer_note}Run focused Event-Driven Audit (all Model='inherit' -> Gemini 4 Neon high): "
            "spawn 2 lean read-only subagents — (1) Bug/Signal & Per-Loss Forensics Analyst on the latest failed gate, "
            "(2) SOTA/Velocity Scout — plus act on the external Codex critique. "
            "Claim VMs via scripts/fc_lab_coord.py claim, enqueue winners in runs/candidates.jsonl, log decisions in runs/harness_decisions.jsonl!"
        )
    elif any(t["kind"] == "PROMOTION_QUEUE_IDLE" for t in triggers):
        action_tail = (
            "Track 6 MUST claim freed VMs (scripts/fc_lab_coord.py claim) and immediately launch the top queued candidate "
            "from runs/candidates.jsonl (transition -> running_virgin or running_rep2, pinning exact engine_sha256 for both sides)!"
        )
    else:
        action_tail = (
            "Replenish per docs/controller_harness.md (all subagents Model='inherit' -> Gemini 4 Neon high; "
            "claim VMs via scripts/fc_lab_coord.py claim; enqueue screen winners in runs/candidates.jsonl; keep Track 6 virgin gates prioritized)."
        )

    taste_digest = format_taste_digest(cfg.outcomes_path, cfg.hypotheses_path, stats=taste_stats)
    taste_part = f" | {taste_digest}" if taste_digest else ""
    return (
        f"[HARNESS WATCHDOG {kinds}] Fleet={len(snap.running_cpu_vms)}run/{len(snap.unclaimed_idle_vms)}unclaimed_idle CPU, "
        f"{len(snap.running_gpu_vms)} GPU, leases={len(snap.active_claims)} | "
        f"Queue={len(snap.queued_candidates)}wait/{len(snap.running_gates)}running | "
        f"Active={snap.active_subagents}sub/{snap.active_tasks}task | "
        f"Screens/hr={snap.screens_per_hr:.1f}, ZeroPromoStreak={snap.recent_zero_promo_streak}{taste_part} | "
        f"{reasons} || {action_tail}"
    )


def _run_cmd(cmd: Sequence[str], timeout: int = 20) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return res.stdout or ""
    except subprocess.TimeoutExpired:
        print(
            f"[harness-watchdog] WARN: command timed out after {timeout}s: {' '.join(str(c) for c in cmd)}",
            file=sys.stderr,
            flush=True,
        )
        return ""
    except OSError as exc:
        print(
            f"[harness-watchdog] WARN: command failed ({exc}): {' '.join(str(c) for c in cmd)}",
            file=sys.stderr,
            flush=True,
        )
        return ""


def collect_live_snapshot(cfg: HarnessConfig) -> LabSnapshot:
    now_ts = time.time()
    ledger = parse_ledger(cfg.ledger_path, now_ts=now_ts)
    claims = list_active_claims(cfg.claims_dir, now_ts=now_ts, purge_expired=True)
    queue_summary = summarize_candidate_queue(cfg.queue_path)
    pane_text = _run_cmd(["tmux", "capture-pane", "-t", cfg.tmux_session, "-p", "-S", "-45"])
    tmux_info = parse_tmux_status(pane_text)

    gcloud_cmd = [
        "gcloud", "compute", "instances", "list",
        f"--project={cfg.gcp_project}",
        "--format=json(name,machineType,status)",
    ]
    if cfg.gcp_account:
        gcloud_cmd.insert(4, f"--account={cfg.gcp_account}")
    vm_json_raw = _run_cmd(gcloud_cmd, timeout=25)
    running_cpu: List[str] = []
    terminated_cpu: List[str] = []
    running_gpu: List[str] = []
    try:
        vms = json.loads(vm_json_raw) if vm_json_raw.strip() else []
    except json.JSONDecodeError:
        vms = []
    for vm in vms:
        name = str(vm.get("name", ""))
        if not _is_managed_worker_vm(name):
            continue
        mtype = str(vm.get("machineType", "")).rsplit("/", 1)[-1]
        status = str(vm.get("status", ""))
        is_gpu = mtype.startswith(("a2-", "g2-")) or "learner" in name or "gpu" in name
        if is_gpu:
            if status == "RUNNING":
                running_gpu.append(name)
        else:
            if status == "RUNNING":
                running_cpu.append(name)
            elif status == "TERMINATED":
                terminated_cpu.append(name)

    unclaimed_idle = [v for v in terminated_cpu if v not in claims]

    return LabSnapshot(
        now_ts=now_ts,
        total_virgin_gates=ledger["total_virgin_gates"],
        failed_virgin_gates=ledger["failed_virgin_gates"],
        recent_zero_promo_streak=ledger["recent_zero_promo_streak"],
        minutes_since_last_promotion=ledger["minutes_since_last_promotion"],
        screens_per_hr=ledger["screens_per_hr"],
        virgin_evals_per_hr=ledger["virgin_evals_per_hr"],
        total_spend_usd=ledger["total_spend_usd"],
        running_cpu_vms=running_cpu,
        terminated_cpu_vms=terminated_cpu,
        unclaimed_idle_vms=unclaimed_idle,
        active_claims=claims,
        running_gpu_vms=running_gpu,
        queued_candidates=queue_summary["queued"],
        running_gates=queue_summary["running"],
        active_subagents=tmux_info["active_subagents"],
        active_tasks=tmux_info["active_tasks"],
        controller_idle_at_prompt=tmux_info["controller_idle_at_prompt"],
        has_queued_messages=tmux_info["has_queued_messages"],
        pane_tail=pane_text[-400:],
    )


def inject_tmux_message(tmux_session: str, message: str, timeout: int = 10) -> None:
    """Safely inject a message into tmux using a temp file and dedicated `-b watchdog` buffer."""
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="fc_harness_watchdog_msg_",
            suffix=".txt",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(message)
            fh.flush()
        subprocess.run(["tmux", "load-buffer", "-b", "watchdog", tmp_path], timeout=timeout, check=True)
        subprocess.run(["tmux", "paste-buffer", "-b", "watchdog", "-t", tmux_session], timeout=timeout, check=True)
        time.sleep(0.8)
        subprocess.run(["tmux", "send-keys", "-t", tmux_session, "Enter"], timeout=timeout, check=True)
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def tmux_session_alive(tmux_session: str) -> bool:
    try:
        res = subprocess.run(["tmux", "has-session", "-t", tmux_session], capture_output=True, timeout=10, check=False)
        return res.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def send_tmux_escape(tmux_session: str) -> bool:
    try:
        res = subprocess.run(["tmux", "send-keys", "-t", tmux_session, "Escape"], capture_output=True, timeout=10, check=False)
        return res.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def kill_tmux_session(tmux_session: str) -> bool:
    try:
        res = subprocess.run(["tmux", "kill-session", "-t", tmux_session], capture_output=True, timeout=10, check=False)
        return res.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def _lookup_vm_zone(cfg: HarnessConfig, name: str) -> Optional[str]:
    gcloud_cmd = [
        "gcloud", "compute", "instances", "list",
        f"--project={cfg.gcp_project}",
        f"--filter=name={name}",
        "--format=json(name,zone)",
    ]
    if cfg.gcp_account:
        gcloud_cmd.insert(4, f"--account={cfg.gcp_account}")
    raw = _run_cmd(gcloud_cmd, timeout=25)
    try:
        vms = json.loads(raw) if raw.strip() else []
    except json.JSONDecodeError:
        return None
    for vm in vms:
        if str(vm.get("name", "")) == name:
            zone = str(vm.get("zone", "")).rsplit("/", 1)[-1]
            if zone:
                return zone
    return None


def stop_gcp_worker_vm(cfg: HarnessConfig, name: str, zone: Optional[str] = None) -> bool:
    """Stop a single managed `civ5-rl-*` VM, check gcloud exit code, and verify it stopped."""
    if not _is_managed_worker_vm(name):
        return False
    resolved_zone = zone or _lookup_vm_zone(cfg, name)
    if not resolved_zone:
        print(f"[harness-watchdog] WARN: could not resolve zone for VM {name}", file=sys.stderr, flush=True)
        return False
    stop_cmd = [
        "gcloud", "compute", "instances", "stop", name,
        f"--zone={resolved_zone}",
        f"--project={cfg.gcp_project}",
        "--quiet",
    ]
    if cfg.gcp_account:
        stop_cmd.insert(5, f"--account={cfg.gcp_account}")
    try:
        res = subprocess.run(stop_cmd, capture_output=True, text=True, timeout=120, check=False)
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"[harness-watchdog] WARN: failed stopping {name}: {exc}", file=sys.stderr, flush=True)
        return False
    if res.returncode != 0:
        err = (res.stderr or "").strip()
        print(
            f"[harness-watchdog] WARN: gcloud stop {name} failed (rc={res.returncode}): {err}",
            file=sys.stderr,
            flush=True,
        )
        return False
    verify_cmd = [
        "gcloud", "compute", "instances", "describe", name,
        f"--zone={resolved_zone}",
        f"--project={cfg.gcp_project}",
        "--format=value(status)",
    ]
    if cfg.gcp_account:
        verify_cmd.insert(5, f"--account={cfg.gcp_account}")
    status = _run_cmd(verify_cmd, timeout=25).strip().upper()
    if status in {"TERMINATED", "STOPPING", "STOPPED"}:
        return True
    print(
        f"[harness-watchdog] WARN: stop verification for {name} returned status={status!r}",
        file=sys.stderr,
        flush=True,
    )
    return False


def stop_unclaimed_running_workers(
    cfg: HarnessConfig,
    stop_vm_fn: Optional[Callable[[HarnessConfig, str, Optional[str]], bool]] = None,
) -> List[str]:
    """Stop any running managed `civ5-rl-*` worker VMs that have no live claim."""
    claims = list_active_claims(cfg.claims_dir, purge_expired=True)
    gcloud_cmd = [
        "gcloud", "compute", "instances", "list",
        f"--project={cfg.gcp_project}",
        "--filter=status=RUNNING",
        "--format=json(name,zone)",
    ]
    if cfg.gcp_account:
        gcloud_cmd.insert(4, f"--account={cfg.gcp_account}")
    raw = _run_cmd(gcloud_cmd, timeout=25)
    stopped: List[str] = []
    try:
        vms = json.loads(raw) if raw.strip() else []
    except json.JSONDecodeError:
        vms = []
    stopper = stop_vm_fn or stop_gcp_worker_vm
    for vm in vms:
        name = str(vm.get("name", ""))
        zone = str(vm.get("zone", "")).rsplit("/", 1)[-1]
        if not _is_managed_worker_vm(name) or name in claims:
            continue
        if stopper(cfg, name, zone or None):
            stopped.append(name)
    return stopped


def reap_live_orphan_vms(
    snap: LabSnapshot,
    state: Dict[str, Any],
    cfg: HarnessConfig,
    *,
    dry_run: bool = False,
    stop_vm_fn: Optional[Callable[[HarnessConfig, str], bool]] = None,
) -> List[str]:
    """Reap managed `civ5-rl-*` VMs running unclaimed for >=2 polls (>=9 min) even while `civ` is alive."""
    seen: set = set()
    running_managed: List[str] = []
    for name in list(snap.running_cpu_vms) + list(snap.running_gpu_vms):
        if _is_managed_worker_vm(name) and name not in seen:
            seen.add(name)
            running_managed.append(name)

    unclaimed_running = [name for name in running_managed if name not in snap.active_claims]
    unclaimed_set = set(unclaimed_running)

    since_map: Dict[str, float] = state.setdefault("unclaimed_running_since", {})
    polls_map: Dict[str, int] = state.setdefault("unclaimed_running_polls", {})

    for tracked in list(since_map.keys()):
        if tracked not in unclaimed_set or not _is_managed_worker_vm(tracked):
            since_map.pop(tracked, None)
            polls_map.pop(tracked, None)
    for tracked in list(polls_map.keys()):
        if tracked not in unclaimed_set or not _is_managed_worker_vm(tracked):
            polls_map.pop(tracked, None)

    stopped: List[str] = []
    grace_sec = cfg.orphan_vm_grace_min * 60.0
    stopper = stop_vm_fn or (lambda c, n: stop_gcp_worker_vm(c, n))

    for vm in unclaimed_running:
        if vm not in since_map:
            since_map[vm] = float(snap.now_ts)
            polls_map[vm] = 1
        else:
            polls_map[vm] = int(polls_map.get(vm, 1)) + 1

        elapsed_sec = float(snap.now_ts) - float(since_map[vm])
        if polls_map[vm] >= cfg.orphan_vm_min_polls and elapsed_sec >= grace_sec:
            if not dry_run:
                if stopper(cfg, vm):
                    stopped.append(vm)
                    since_map.pop(vm, None)
                    polls_map.pop(vm, None)
                    _append_decision(cfg.decisions_path, {
                        "ts": snap.now_ts,
                        "event": "WATCHDOG_REAP_LIVE_ORPHAN",
                        "vm": vm,
                        "unclaimed_sec": round(elapsed_sec, 1),
                    })
    return stopped


def _pane_has_agy_prompt(pane_text: str) -> bool:
    for line in pane_text.splitlines():
        stripped = line.lstrip()
        if stripped == ">" or stripped.startswith("> "):
            return True
    return False


def _pane_has_modal_or_splash(pane_text: str) -> bool:
    low = pane_text.lower()
    if not low.strip():
        return False
    markers = (
        "press esc",
        "esc to dismiss",
        "esc to close",
        "welcome",
        "what's new",
        "release notes",
        "trust this",
        "continue",
        "modal",
    )
    return any(m in low for m in markers)


def revive_tmux_civ_session(
    cfg: HarnessConfig,
    ready_timeout_sec: float = 30.0,
    poll_interval_sec: float = 1.0,
) -> bool:
    """Automatically restart the autonomous agy civ session and wait up to 30s for `>` prompt."""
    agy_bin = shutil.which("agy") or "/home/guido/.local/bin/agy"
    if not Path(agy_bin).exists():
        return False
    try:
        res = subprocess.run(
            ["tmux", "new-session", "-d", "-s", cfg.tmux_session, "-c", str(cfg.repo_dir), f"{agy_bin} --dangerously-skip-permissions"],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"[harness-watchdog] WARN: tmux new-session failed: {exc}", file=sys.stderr, flush=True)
        return False
    if res.returncode != 0:
        return False

    start_mono = time.monotonic()
    deadline = start_mono + max(0.0, float(ready_timeout_sec))
    esc_sent = 0
    prompt_ready = False
    while True:
        pane = _run_cmd(["tmux", "capture-pane", "-t", cfg.tmux_session, "-p", "-S", "-45"], timeout=10)
        if _pane_has_agy_prompt(pane):
            prompt_ready = True
            break
        if esc_sent < 2 and pane.strip():
            if _pane_has_modal_or_splash(pane) or (time.monotonic() - start_mono) >= 8.0:
                send_tmux_escape(cfg.tmux_session)
                esc_sent += 1
        if time.monotonic() >= deadline:
            break
        time.sleep(min(poll_interval_sec, max(0.0, deadline - time.monotonic())))

    if not prompt_ready:
        print(
            f"[harness-watchdog] WARN: agy prompt '>' did not appear within {ready_timeout_sec:.0f}s in session {cfg.tmux_session!r}",
            file=sys.stderr,
            flush=True,
        )
        return False

    resume_prompt = (
        "/goal Auto-revived by harness-watchdog after previous session exited unexpectedly. "
        "Read ~/REMOTE_HANDOFF.md, docs/controller_harness.md, runs/taste_scorecard.md, "
        "runs/candidates.jsonl, and experiments/hypotheses.jsonl immediately. "
        "Resume the highest-priority in-flight work (screen/virgin-gate any ready checkpoints, "
        "drain queued promotions first, keep 4-6 parallel tracks on Model='inherit' -> Gemini 4 Neon high, "
        "atomic fc_lab_coord.py VM claims, unconditional finally: VM auto-stop, and $20 budget reserve floor)."
    )
    try:
        inject_tmux_message(cfg.tmux_session, resume_prompt)
    except Exception as exc:
        print(f"[harness-watchdog] WARN: failed to inject resume prompt after revive: {exc}", file=sys.stderr, flush=True)
        return False
    return True


def _build_snapshot_summary(
    snap: LabSnapshot,
    taste_stats: Dict[str, Any],
    state: Dict[str, Any],
    effective_spend: float,
    stopped_orphans: Sequence[str],
) -> Dict[str, Any]:
    return {
        "screens_per_hr": snap.screens_per_hr,
        "virgin_evals_per_hr": snap.virgin_evals_per_hr,
        "total_virgin_gates": snap.total_virgin_gates,
        "failed_virgin_gates": snap.failed_virgin_gates,
        "zero_promo_streak": snap.recent_zero_promo_streak,
        "taste_outcomes": taste_stats["n_outcomes"],
        "taste_brier_skill": taste_stats["brier_skill_score"],
        "estimated_live_burn_usd": round(float(state.get("estimated_live_burn_usd", 0.0) or 0.0), 4),
        "effective_spend_usd": round(effective_spend, 4),
        "running_cpu_vms": len(snap.running_cpu_vms),
        "unclaimed_idle_vms": len(snap.unclaimed_idle_vms),
        "active_claims": len(snap.active_claims),
        "running_gpu_vms": len(snap.running_gpu_vms),
        "queued_candidates": len(snap.queued_candidates),
        "running_gates": len(snap.running_gates),
        "active_subagents": snap.active_subagents,
        "active_tasks": snap.active_tasks,
        "idle_at_prompt": snap.controller_idle_at_prompt,
        "stopped_orphans": list(stopped_orphans),
    }


def run_once(
    cfg: HarnessConfig,
    dry_run: bool = False,
    snapshot_fn: Optional[Callable[[HarnessConfig], LabSnapshot]] = None,
    inject_fn: Optional[Callable[[str, str], None]] = None,
    peer_critique_fn: Optional[Callable[[LabSnapshot, Sequence[Dict[str, Any]], HarnessConfig], Dict[str, str]]] = None,
    session_alive_fn: Optional[Callable[[str], bool]] = None,
    revive_fn: Optional[Callable[[HarnessConfig], bool]] = None,
    cleanup_orphans_fn: Optional[Callable[[HarnessConfig], List[str]]] = None,
    stop_vm_fn: Optional[Callable[[HarnessConfig, str], bool]] = None,
    send_esc_fn: Optional[Callable[[str], bool]] = None,
    kill_session_fn: Optional[Callable[[str], bool]] = None,
) -> Dict[str, Any]:
    if not dry_run and snapshot_fn is None:
        alive = (session_alive_fn or tmux_session_alive)(cfg.tmux_session)
        if not alive:
            # Never spam Claude/Codex on a dead session; ALWAYS clean orphan VMs even at budget floor,
            # and auto-revive only if budget > reserve floor and outside 15-min cooldown.
            now_ts = time.time()
            st = _load_state(cfg.state_path)
            last_revive = float(st.get("last_fired", {}).get("AUTO_REVIVE", 0.0) or 0.0)
            stopped_orphans = (cleanup_orphans_fn or stop_unclaimed_running_workers)(cfg)
            ledger_now = parse_ledger(cfg.ledger_path, now_ts=now_ts)
            effective_spend = compute_effective_spend(ledger_now["total_spend_usd"], st)
            remaining_budget = cfg.total_budget_usd - effective_spend
            budget_blocked = remaining_budget <= cfg.budget_reserve_usd
            revived = False
            if (not budget_blocked) and (now_ts - last_revive) >= cfg.auto_revive_cooldown_min * 60.0:
                revived = (revive_fn or revive_tmux_civ_session)(cfg)
                if revived:
                    st.setdefault("last_fired", {})["AUTO_REVIVE"] = now_ts
                    st["frozen_esc_sent"] = False
                    st["last_progress_ts"] = now_ts
                    st.pop("last_progress_sig", None)
                    st.pop("idle_since_ts", None)
                    _save_state_atomic(cfg.state_path, st)
                    _append_decision(cfg.decisions_path, {
                        "ts": now_ts,
                        "event": "WATCHDOG_AUTO_REVIVE",
                        "stopped_orphans": stopped_orphans,
                        "revived": revived,
                        "effective_spend_usd": round(effective_spend, 4),
                    })
            elif budget_blocked:
                _append_decision(cfg.decisions_path, {
                    "ts": now_ts,
                    "event": "WATCHDOG_AUTO_REVIVE_BLOCKED_BUDGET",
                    "stopped_orphans": stopped_orphans,
                    "effective_spend_usd": round(effective_spend, 4),
                    "remaining_budget_usd": round(remaining_budget, 4),
                })
            triggers_out: List[Dict[str, Any]] = (
                [{
                    "kind": "AUTO_REVIVE",
                    "priority": 0,
                    "reason": (
                        f"Tmux session {cfg.tmux_session!r} missing; stopped {len(stopped_orphans)} "
                        "orphan worker(s) and auto-revived session."
                    ),
                }]
                if revived
                else []
            )
            return {
                "triggers": triggers_out,
                "injected": revived,
                "skipped_queued": False,
                "session_missing": True,
                "budget_blocked": budget_blocked,
                "stopped_orphans": stopped_orphans,
                "message": "",
                "snapshot": {
                    "tmux_session_alive": False,
                    "revived": revived,
                    "budget_blocked": budget_blocked,
                    "effective_spend_usd": round(effective_spend, 4),
                    "stopped_orphans": stopped_orphans,
                },
            }

    snap = (snapshot_fn or collect_live_snapshot)(cfg)
    # Capture progress signature BEFORE any watchdog-owned writes to decisions_path
    progress_sig = compute_progress_signature(snap, cfg)
    state = _load_state(cfg.state_path)
    accumulate_live_burn(snap, state, cfg)
    effective_spend = compute_effective_spend(snap.total_spend_usd, state)
    remaining_budget = cfg.total_budget_usd - effective_spend
    budget_blocked = remaining_budget <= cfg.budget_reserve_usd

    # Always reap unclaimed running civ5-rl-* orphan VMs even while civ is alive or budget is exhausted
    stopped_orphans = reap_live_orphan_vms(snap, state, cfg, dry_run=dry_run, stop_vm_fn=stop_vm_fn)
    wrote_decision = bool(stopped_orphans)

    # Compute empirical taste stats ONCE per heartbeat and reuse cleanly across digest/scorecard/snapshot
    taste_stats = compute_taste_stats(cfg.outcomes_path)

    # Alive-but-frozen civ session detector (30 min default, 60 min while running_gates > 0)
    if "last_progress_sig" not in state or state.get("last_progress_sig") != progress_sig:
        state["last_progress_sig"] = progress_sig
        state["last_progress_ts"] = snap.now_ts
        state["frozen_esc_sent"] = False
    else:
        freeze_limit_sec = (
            cfg.frozen_pane_with_gate_min * 60.0
            if len(snap.running_gates) > 0
            else cfg.frozen_pane_min * 60.0
        )
        frozen_elapsed_sec = snap.now_ts - float(state.get("last_progress_ts", snap.now_ts))
        if frozen_elapsed_sec > freeze_limit_sec:
            if not bool(state.get("frozen_esc_sent", False)):
                esc_trigger = [{
                    "kind": "FROZEN_ESC",
                    "priority": 0,
                    "reason": (
                        f"Session {cfg.tmux_session!r} pane & lab files unchanged for "
                        f"{frozen_elapsed_sec / 60.0:.1f} min; sending Escape to dismiss stuck modal."
                    ),
                }]
                if not dry_run:
                    (send_esc_fn or send_tmux_escape)(cfg.tmux_session)
                    state["frozen_esc_sent"] = True
                    _append_decision(cfg.decisions_path, {
                        "ts": snap.now_ts,
                        "event": "WATCHDOG_FROZEN_ESC",
                        "frozen_min": round(frozen_elapsed_sec / 60.0, 1),
                        "running_gates": len(snap.running_gates),
                    })
                    # Refresh signature for our own decisions write WITHOUT resetting last_progress_ts
                    state["last_progress_sig"] = compute_progress_signature(snap, cfg)
                    write_taste_scorecard_md(cfg.outcomes_path, cfg.hypotheses_path, cfg.scorecard_md_path, stats=taste_stats)
                state["last_poll_ts"] = snap.now_ts
                state["last_snapshot"] = _build_snapshot_summary(snap, taste_stats, state, effective_spend, stopped_orphans)
                if not dry_run:
                    _save_state_atomic(cfg.state_path, state)
                return {
                    "triggers": esc_trigger,
                    "injected": not dry_run,
                    "skipped_queued": False,
                    "frozen_action": "esc_sent",
                    "stopped_orphans": stopped_orphans,
                    "budget_blocked": budget_blocked,
                    "message": "",
                    "snapshot": state["last_snapshot"],
                }

            # Still frozen on next poll after Escape -> cleanly kill civ, stop unclaimed workers, and revive (if budget allows)
            revived = False
            last_revive = float(state.get("last_fired", {}).get("AUTO_REVIVE", 0.0) or 0.0)
            if not dry_run:
                (kill_session_fn or kill_tmux_session)(cfg.tmux_session)
                extra_stopped = (cleanup_orphans_fn or stop_unclaimed_running_workers)(cfg)
                for vm in extra_stopped:
                    if vm not in stopped_orphans:
                        stopped_orphans.append(vm)
                if (not budget_blocked) and (snap.now_ts - last_revive) >= cfg.auto_revive_cooldown_min * 60.0:
                    revived = (revive_fn or revive_tmux_civ_session)(cfg)
                    if revived:
                        state.setdefault("last_fired", {})["AUTO_REVIVE"] = snap.now_ts
                        state["frozen_esc_sent"] = False
                        state["last_progress_ts"] = snap.now_ts
                        state.pop("last_progress_sig", None)
                        state.pop("idle_since_ts", None)
                    else:
                        state["frozen_esc_sent"] = False
                else:
                    state["frozen_esc_sent"] = False
                _append_decision(cfg.decisions_path, {
                    "ts": snap.now_ts,
                    "event": "WATCHDOG_FROZEN_REVIVE",
                    "frozen_min": round(frozen_elapsed_sec / 60.0, 1),
                    "stopped_orphans": stopped_orphans,
                    "revived": revived,
                    "budget_blocked": budget_blocked,
                    "effective_spend_usd": round(effective_spend, 4),
                })
                write_taste_scorecard_md(cfg.outcomes_path, cfg.hypotheses_path, cfg.scorecard_md_path, stats=taste_stats)
            state["last_poll_ts"] = snap.now_ts
            state["last_snapshot"] = _build_snapshot_summary(snap, taste_stats, state, effective_spend, stopped_orphans)
            if not dry_run:
                _save_state_atomic(cfg.state_path, state)
            frozen_triggers: List[Dict[str, Any]] = (
                [{
                    "kind": "AUTO_REVIVE",
                    "priority": 0,
                    "reason": (
                        f"Frozen session {cfg.tmux_session!r} unchanged for {frozen_elapsed_sec / 60.0:.1f} min "
                        "after Escape; killed, stopped unclaimed workers, and revived."
                    ),
                }]
                if revived
                else []
            )
            return {
                "triggers": frozen_triggers,
                "injected": revived,
                "skipped_queued": False,
                "frozen_action": "revived" if revived else ("killed_budget_blocked" if budget_blocked else "killed_no_revive"),
                "stopped_orphans": stopped_orphans,
                "budget_blocked": budget_blocked,
                "message": "",
                "snapshot": state["last_snapshot"],
            }

    if snap.controller_idle_at_prompt:
        state.setdefault("idle_since_ts", snap.now_ts)
    else:
        state.pop("idle_since_ts", None)

    triggers = evaluate_triggers(snap, state, cfg)
    injected = False
    inject_error: Optional[str] = None
    msg = ""
    peer_files: Dict[str, str] = {}

    if triggers and not snap.has_queued_messages:
        needs_council = any(t["kind"] in COUNCIL_TRIGGER_KINDS for t in triggers)
        if needs_council and not dry_run:
            # Persist COUNCIL_ATTEMPT BEFORE calling Claude/Codex or tmux inject so any failure can NEVER spam peers!
            state.setdefault("last_fired", {})["COUNCIL_ATTEMPT"] = snap.now_ts
            _save_state_atomic(cfg.state_path, state)
            try:
                if peer_critique_fn is None:
                    peer_files = run_external_peer_critique(snap, triggers, cfg, taste_stats=taste_stats)
                else:
                    peer_files = peer_critique_fn(snap, triggers, cfg)
            except Exception as exc:
                print(f"[harness-watchdog] WARN: peer critique failed: {exc}", file=sys.stderr, flush=True)
                peer_files = {}
        msg = format_intervention_message(triggers, snap, cfg, peer_files=peer_files, taste_stats=taste_stats)
        if not dry_run:
            try:
                (inject_fn or inject_tmux_message)(cfg.tmux_session, msg)
                injected = True
            except Exception as exc:
                inject_error = str(exc)
                print(f"[harness-watchdog] WARN: tmux inject failed: {exc}", file=sys.stderr, flush=True)
                _append_decision(cfg.decisions_path, {
                    "ts": snap.now_ts,
                    "event": "WATCHDOG_INJECT_ERROR",
                    "triggers": [t["kind"] for t in triggers],
                    "peer_critiques": peer_files,
                    "error": inject_error,
                })
                wrote_decision = True
            if injected:
                last_fired = state.setdefault("last_fired", {})
                for t in triggers:
                    last_fired[t["kind"]] = snap.now_ts
                if needs_council:
                    state["last_audited_failed_gates"] = snap.failed_virgin_gates
                    last_fired["COUNCIL_BACKSTOP"] = snap.now_ts
                _append_decision(cfg.decisions_path, {
                    "ts": snap.now_ts,
                    "event": "WATCHDOG_TRIGGER",
                    "triggers": [t["kind"] for t in triggers],
                    "peer_critiques": peer_files,
                    "screens_per_hr": snap.screens_per_hr,
                    "zero_promo_streak": snap.recent_zero_promo_streak,
                    "queued_candidates": len(snap.queued_candidates),
                    "running_gates": len(snap.running_gates),
                    "running_cpu_vms": len(snap.running_cpu_vms),
                    "unclaimed_idle_vms": len(snap.unclaimed_idle_vms),
                    "active_claims": len(snap.active_claims),
                    "message": msg,
                })
                wrote_decision = True

    if not dry_run:
        write_taste_scorecard_md(cfg.outcomes_path, cfg.hypotheses_path, cfg.scorecard_md_path, stats=taste_stats)
        if wrote_decision:
            # Do not let watchdog-owned decision appends mask an unchanged/frozen civ session
            state["last_progress_sig"] = compute_progress_signature(snap, cfg)

    state["last_poll_ts"] = snap.now_ts
    state["last_snapshot"] = _build_snapshot_summary(snap, taste_stats, state, effective_spend, stopped_orphans)
    if not dry_run:
        _save_state_atomic(cfg.state_path, state)

    result: Dict[str, Any] = {
        "triggers": triggers,
        "injected": injected,
        "skipped_queued": bool(triggers and snap.has_queued_messages),
        "stopped_orphans": stopped_orphans,
        "budget_blocked": budget_blocked,
        "message": msg,
        "snapshot": state["last_snapshot"],
    }
    if inject_error is not None:
        result["inject_error"] = inject_error
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Code-enforced Civ5-Controller Breakthrough Harness Watchdog")
    ap.add_argument("--once", action="store_true", help="Run one heartbeat check and exit")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate triggers without injecting into tmux or writing state")
    ap.add_argument("--poll-sec", type=int, default=300, help="Seconds between watchdog heartbeats (default 300)")
    ap.add_argument("--tmux-session", default="civ", help="Target tmux session name")
    ap.add_argument("--ledger", type=Path, default=Path("/home/guido/civ/runs/lab_velocity_ledger.jsonl"))
    ap.add_argument("--claims-dir", type=Path, default=Path("/home/guido/civ/runs/claims"))
    ap.add_argument("--queue-path", type=Path, default=Path("/home/guido/civ/runs/candidates.jsonl"))
    ap.add_argument("--state", type=Path, default=Path("/home/guido/civ/runs/harness_watchdog_state.json"))
    ap.add_argument("--decisions", type=Path, default=Path("/home/guido/civ/runs/harness_decisions.jsonl"))
    ap.add_argument("--seed-backstop-now", action="store_true", help="Initialize council backstop timer to now (+90 min)")
    args = ap.parse_args(argv)

    cfg = HarnessConfig(
        ledger_path=args.ledger,
        claims_dir=args.claims_dir,
        queue_path=args.queue_path,
        state_path=args.state,
        decisions_path=args.decisions,
        tmux_session=args.tmux_session,
        poll_interval_sec=args.poll_sec,
    )

    if args.seed_backstop_now and not args.dry_run:
        st = _load_state(cfg.state_path)
        ledger_now = parse_ledger(cfg.ledger_path)
        st.setdefault("last_fired", {})["COUNCIL_BACKSTOP"] = time.time()
        st["last_audited_failed_gates"] = ledger_now["failed_virgin_gates"]
        _save_state_atomic(cfg.state_path, st)
        print(
            f"[harness-watchdog] Seeded backstop (+90m) & last_audited_failed_gates={ledger_now['failed_virgin_gates']}.",
            flush=True,
        )

    while True:
        try:
            res = run_once(cfg, dry_run=args.dry_run)
            print(
                f"[harness-watchdog] {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                f"triggers={[t['kind'] for t in res['triggers']]} injected={res['injected']} "
                f"snap={json.dumps(res['snapshot'])}",
                flush=True,
            )
            if args.dry_run and res["message"]:
                print(f"[harness-watchdog][dry-run msg] {res['message']}", flush=True)
        except Exception as exc:
            print(f"[harness-watchdog] ERROR: {exc}", file=sys.stderr, flush=True)
        if args.once:
            return 0
        time.sleep(max(30, cfg.poll_interval_sec))


if __name__ == "__main__":
    raise SystemExit(main())
