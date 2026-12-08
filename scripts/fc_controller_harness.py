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
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_lab_coord import format_taste_memory_brief, list_active_claims, summarize_candidate_queue
from fc_taste import compute_taste_stats, format_taste_digest, write_taste_scorecard_md

EXPLICIT_GATE_TYPES = {"virgin_gate", "replication_gate"}
NON_GATE_TYPES = {"fast_screen", "screen", "gpu_triage", "diagnostic", "harvest", "ablation"}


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


def evaluate_triggers(
    snap: LabSnapshot,
    state: Dict[str, Any],
    cfg: HarnessConfig,
) -> List[Dict[str, Any]]:
    """Pure decision engine implementing queue-first dispatch and event-driven council."""
    triggers: List[Dict[str, Any]] = []
    remaining_budget = cfg.total_budget_usd - snap.total_spend_usd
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
    # or on the 120-minute diagnostic backstop.
    if not gate_running:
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
) -> Dict[str, str]:
    """Invoke available cross-model CLI peers (codex, claude) read-only for independent critique."""
    critique_dir = cfg.repo_dir / "runs" / "council_critiques"
    critique_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime(snap.now_ts))
    taste_digest = format_taste_digest(cfg.outcomes_path, cfg.hypotheses_path)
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
) -> str:
    """Build ONE compact single-line tmux prompt combining active triggers."""
    kinds = "+".join(t["kind"] for t in triggers)
    reasons = " | ".join(f"{t['kind']}: {t['reason']}" for t in triggers)
    needs_council = any(t["kind"] in {"COUNCIL_ON_GATE_FAIL", "COUNCIL_BACKSTOP", "PLATEAU_BREAKER"} for t in triggers)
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

    taste_digest = format_taste_digest(cfg.outcomes_path, cfg.hypotheses_path)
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
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    return res.stdout or ""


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
        if name == "civ5-controller":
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


def inject_tmux_message(tmux_session: str, message: str) -> None:
    tmp = Path("/tmp/fc_harness_watchdog_msg.txt")
    tmp.write_text(message, encoding="utf-8")
    subprocess.run(["tmux", "load-buffer", str(tmp)], check=True)
    subprocess.run(["tmux", "paste-buffer", "-t", tmux_session], check=True)
    time.sleep(0.8)
    subprocess.run(["tmux", "send-keys", "-t", tmux_session, "Enter"], check=True)


def tmux_session_alive(tmux_session: str) -> bool:
    res = subprocess.run(["tmux", "has-session", "-t", tmux_session], capture_output=True, check=False)
    return res.returncode == 0


def stop_unclaimed_running_workers(cfg: HarnessConfig) -> List[str]:
    """Stop any running worker VMs that have no live claim when the civ session has died."""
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
    for vm in vms:
        name = str(vm.get("name", ""))
        zone = str(vm.get("zone", "")).rsplit("/", 1)[-1]
        if not name or name == "civ5-controller" or name in claims:
            continue
        stop_cmd = ["gcloud", "compute", "instances", "stop", name, f"--zone={zone}", f"--project={cfg.gcp_project}", "--quiet"]
        if cfg.gcp_account:
            stop_cmd.insert(5, f"--account={cfg.gcp_account}")
        subprocess.run(stop_cmd, capture_output=True, timeout=120, check=False)
        stopped.append(name)
    return stopped


def revive_tmux_civ_session(cfg: HarnessConfig) -> bool:
    """Automatically restart the autonomous agy civ session after an unexpected crash."""
    agy_bin = shutil.which("agy") or "/home/guido/.local/bin/agy"
    if not Path(agy_bin).exists():
        return False
    res = subprocess.run(
        ["tmux", "new-session", "-d", "-s", cfg.tmux_session, "-c", str(cfg.repo_dir), f"{agy_bin} --dangerously-skip-permissions"],
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        return False
    time.sleep(5.0)
    resume_prompt = (
        "/goal Auto-revived by harness-watchdog after previous session exited unexpectedly. "
        "Read ~/REMOTE_HANDOFF.md, docs/controller_harness.md, runs/taste_scorecard.md, "
        "runs/candidates.jsonl, and experiments/hypotheses.jsonl immediately. "
        "Resume the highest-priority in-flight work (screen/virgin-gate any ready checkpoints, "
        "drain queued promotions first, keep 4-6 parallel tracks on Model='inherit' -> Gemini 4 Neon high, "
        "atomic fc_lab_coord.py VM claims, unconditional finally: VM auto-stop, and $20 budget reserve floor)."
    )
    inject_tmux_message(cfg.tmux_session, resume_prompt)
    return True


def run_once(
    cfg: HarnessConfig,
    dry_run: bool = False,
    snapshot_fn: Optional[Callable[[HarnessConfig], LabSnapshot]] = None,
    inject_fn: Optional[Callable[[str, str], None]] = None,
    peer_critique_fn: Optional[Callable[[LabSnapshot, Sequence[Dict[str, Any]], HarnessConfig], Dict[str, str]]] = None,
    session_alive_fn: Optional[Callable[[str], bool]] = None,
    revive_fn: Optional[Callable[[HarnessConfig], bool]] = None,
    cleanup_orphans_fn: Optional[Callable[[HarnessConfig], List[str]]] = None,
) -> Dict[str, Any]:
    if not dry_run and snapshot_fn is None:
        alive = (session_alive_fn or tmux_session_alive)(cfg.tmux_session)
        if not alive:
            # Never spam Claude/Codex on a dead session; clean orphan VMs & auto-revive (max 1x / 15 min)
            now_ts = time.time()
            st: Dict[str, Any] = {}
            if cfg.state_path.exists():
                try:
                    st = json.loads(cfg.state_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    st = {}
            last_revive = float(st.get("last_fired", {}).get("AUTO_REVIVE", 0.0) or 0.0)
            stopped_orphans = (cleanup_orphans_fn or stop_unclaimed_running_workers)(cfg)
            revived = False
            if (now_ts - last_revive) >= 15 * 60.0:
                revived = (revive_fn or revive_tmux_civ_session)(cfg)
                if revived:
                    st.setdefault("last_fired", {})["AUTO_REVIVE"] = now_ts
                    cfg.state_path.parent.mkdir(parents=True, exist_ok=True)
                    cfg.state_path.write_text(json.dumps(st, indent=2), encoding="utf-8")
                    cfg.decisions_path.parent.mkdir(parents=True, exist_ok=True)
                    with cfg.decisions_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({
                            "ts": now_ts,
                            "event": "WATCHDOG_AUTO_REVIVE",
                            "stopped_orphans": stopped_orphans,
                            "revived": revived,
                        }) + "\n")
            return {
                "triggers": ["AUTO_REVIVE"] if revived else [],
                "injected": revived,
                "skipped_queued": False,
                "session_missing": True,
                "stopped_orphans": stopped_orphans,
                "message": "",
                "snapshot": {"tmux_session_alive": False, "revived": revived, "stopped_orphans": stopped_orphans},
            }
    snap = (snapshot_fn or collect_live_snapshot)(cfg)
    state: Dict[str, Any] = {}
    if cfg.state_path.exists():
        try:
            state = json.loads(cfg.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}

    if snap.controller_idle_at_prompt:
        state.setdefault("idle_since_ts", snap.now_ts)
    else:
        state.pop("idle_since_ts", None)

    triggers = evaluate_triggers(snap, state, cfg)
    injected = False
    msg = ""
    peer_files: Dict[str, str] = {}

    if triggers and not snap.has_queued_messages:
        needs_council = any(t["kind"] in {"COUNCIL_ON_GATE_FAIL", "COUNCIL_BACKSTOP", "PLATEAU_BREAKER"} for t in triggers)
        if needs_council and not dry_run:
            peer_files = (peer_critique_fn or run_external_peer_critique)(snap, triggers, cfg)
        msg = format_intervention_message(triggers, snap, cfg, peer_files=peer_files)
        if not dry_run:
            (inject_fn or inject_tmux_message)(cfg.tmux_session, msg)
            injected = True
            last_fired = state.setdefault("last_fired", {})
            for t in triggers:
                last_fired[t["kind"]] = snap.now_ts
            if needs_council:
                state["last_audited_failed_gates"] = snap.failed_virgin_gates
                last_fired["COUNCIL_BACKSTOP"] = snap.now_ts
            cfg.decisions_path.parent.mkdir(parents=True, exist_ok=True)
            with cfg.decisions_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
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
                }) + "\n")

    taste_stats = compute_taste_stats(cfg.outcomes_path)
    if not dry_run:
        write_taste_scorecard_md(cfg.outcomes_path, cfg.hypotheses_path, cfg.scorecard_md_path)
    state["last_poll_ts"] = snap.now_ts
    state["last_snapshot"] = {
        "screens_per_hr": snap.screens_per_hr,
        "virgin_evals_per_hr": snap.virgin_evals_per_hr,
        "total_virgin_gates": snap.total_virgin_gates,
        "failed_virgin_gates": snap.failed_virgin_gates,
        "zero_promo_streak": snap.recent_zero_promo_streak,
        "taste_outcomes": taste_stats["n_outcomes"],
        "taste_brier_skill": taste_stats["brier_skill_score"],
        "running_cpu_vms": len(snap.running_cpu_vms),
        "unclaimed_idle_vms": len(snap.unclaimed_idle_vms),
        "active_claims": len(snap.active_claims),
        "running_gpu_vms": len(snap.running_gpu_vms),
        "queued_candidates": len(snap.queued_candidates),
        "running_gates": len(snap.running_gates),
        "active_subagents": snap.active_subagents,
        "active_tasks": snap.active_tasks,
        "idle_at_prompt": snap.controller_idle_at_prompt,
    }
    if not dry_run:
        cfg.state_path.parent.mkdir(parents=True, exist_ok=True)
        cfg.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    return {
        "triggers": triggers,
        "injected": injected,
        "skipped_queued": bool(triggers and snap.has_queued_messages),
        "message": msg,
        "snapshot": state["last_snapshot"],
    }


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
        st: Dict[str, Any] = {}
        if cfg.state_path.exists():
            try:
                st = json.loads(cfg.state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                st = {}
        ledger_now = parse_ledger(cfg.ledger_path)
        st.setdefault("last_fired", {})["COUNCIL_BACKSTOP"] = time.time()
        st["last_audited_failed_gates"] = ledger_now["failed_virgin_gates"]
        cfg.state_path.parent.mkdir(parents=True, exist_ok=True)
        cfg.state_path.write_text(json.dumps(st, indent=2), encoding="utf-8")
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
